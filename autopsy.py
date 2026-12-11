"""
autopsy.py — Part 6: audit every historical outcome at the OHLC level.

Reconstructs each signal's decision state from the journal's own OHLC (the tape
the engine saw), classifies the outcome into the master prompt's loss taxonomy
(Part 6.2), and mines the winners for repeatable behaviour (Part 6.3).

No hindsight rewrites: everything about the DECISION is computed from bars at or
before the signal bar.  Forward excursion is used only to label the outcome,
which is what the prompt allows.

Usage:
    python autopsy.py              # taxonomy + winning library
    python autopsy.py --list SL    # per-trade detail for one outcome
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

import play_probe as P
from fast_parity import simulate

LEDGER = 8


def _fwd(df, i, direction, entry, stop, tp, n=32):
    """Forward excursions and the sequence, in ATR, for labelling only."""
    C = df["close"].to_numpy(float)
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    a = float(df["atr"].iloc[i]) or 1.0
    s = 1 if direction == "LONG" else -1
    end = min(len(df), i + n + 1)
    mfe = mae = 0.0
    for j in range(i + 1, end):
        mfe = max(mfe, (H[j] - entry) * s / a)
        mae = max(mae, (entry - L[j]) * s / a)
    return mfe, mae


def classify(rec, df, i):
    from trading_engine.scenario import read as scread
    from trading_engine.micro_structure import continuation_stage, vol_texture
    from trading_engine.entry_intel import fill_probability

    sig = rec["signal"]
    d = str(sig["direction"]).upper()
    s = 1 if d == "LONG" else -1
    a = float(df["atr"].iloc[i]) or 1.0
    close = float(df["close"].iloc[i])
    e, sl, tp = float(sig["entry"]), float(sig["sl"]), float(sig["tp"])
    sim = simulate(i, d, e, sl, tp, df["high"].to_numpy(float),
                   df["low"].to_numpy(float), df["close"].to_numpy(float), LEDGER)
    out = sim["outcome"]
    x = (close - e) * s / a                      # retrace distance of the quote
    risk = abs(e - sl) / a
    fp = fill_probability(df, i, d, e)
    sc = scread(df, i, d)
    stage = continuation_stage(df, i, d)
    tex = vol_texture(df, i)
    mfe, mae = _fwd(df, i, d, e, sl, tp)

    tags = []
    if out == "MISSED":
        # the target reached without the entry, on a quote the tape was not
        # going to offer -> the missed shallow/deep continuation case
        if x >= 0.6:
            tags.append("missed_shallow_continuation" if x < 1.2
                        else "missed_deeper_continuation")
        if fp < 0.30:
            tags.append("low_fill_probability_quote")
        if str(sc.get("family")) in ("IMPULSE_NO_RETEST", "SWEEP_CONTINUATION"):
            tags.append("misread_momentum_no_retest")
    elif out == "SL":
        held = sim.get("bars_held", 0)
        gain_before = mfe
        if sim.get("fill_delay", 0) == 0 and held <= 3 and gain_before < 0.5:
            tags.append("premature_entry")
        if risk < 0.8:
            tags.append("unnecessary_stop_exposure")
        if fp >= 0.75 and risk < 0.9 and mfe < risk:
            tags.append("correct_dir_poor_entry")
        # did price reach the target later, after stopping us?  that is the
        # "direction right, execution wrong" signature
        if mfe >= abs(tp - e) / a:
            tags.append("direction_correct_entry_wrong")
        if str(sc.get("sweep_against")):
            tags.append("sweep_not_anticipated")
        if stage in ("IMPULSE_EXHAUSTION", "FALSE_IMPULSE"):
            tags.append("misread_continuation_exhaustion")
        if tex["two_sided"]:
            tags.append("two_sided_instability")
    elif out == "TP":
        if fp >= 0.75 and x <= 0.6:
            tags.append("good_shallow_entry")
        if stage in ("MICRO_BASE_CONTINUATION", "SHALLOW_PULLBACK"):
            tags.append("base_or_shallow_pullback")
    if not tags:
        tags.append("genuine_adverse_or_normal")
    return dict(t=rec["t"][:16], path=str(sig.get("path", "")), dir=d, out=out,
                x=round(x, 2), risk=round(risk, 2), fp=round(fp, 2),
                fam=str(sc.get("family")), stage=stage, tex=tex["kind"],
                mfe=round(mfe, 2), mae=round(mae, 2),
                bars=sim.get("bars_held", 0), tags=tags)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=None, help="outcome to detail (SL/TP/MISSED)")
    ap.add_argument("--dirs", nargs="*", default=list(P.FINAL_DIRS))
    args = ap.parse_args()

    recs_by_day = P.load(tuple(args.dirs))
    rows = []
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = P.build(recs)
        for i, r in enumerate(recs):
            if r.get("signal"):
                rows.append(classify(r, df, i))

    print(f"tapes: {', '.join(args.dirs)}  ({len(rows)} signals)\n")
    print("## OUTCOMES")
    for o, n in Counter(r["out"] for r in rows).most_common():
        print(f"   {o:7s} {n}")

    print("\n## LOSS TAXONOMY (Part 6.2) — tags across non-TP outcomes")
    tags = Counter()
    for r in rows:
        if r["out"] == "TP":
            continue
        for t in r["tags"]:
            tags[t] += 1
    for t, n in tags.most_common():
        print(f"   {t:38s} {n}")

    print("\n## WINNING-BEHAVIOUR LIBRARY (Part 6.3) — TP signals")
    w = [r for r in rows if r["out"] == "TP"]
    if w:
        print(f"   n={len(w)}  mean fillP {np.mean([r['fp'] for r in w]):.2f}  "
              f"mean x {np.mean([r['x'] for r in w]):+.2f} ATR  "
              f"mean risk {np.mean([r['risk'] for r in w]):.2f} ATR")
        for key in ("fam", "stage", "tex"):
            print(f"   by {key}:")
            for v, n in Counter(str(r[key]) for r in w).most_common(6):
                print(f"      {v:26s} {n}")

    print("\n## ACROSS FILLS — entry distance x, risk and fill probability")
    for bucket, lo, hi in (("x<0.3", 0.0, 0.3), ("0.3-0.6", 0.3, 0.6),
                           ("0.6-1.0", 0.6, 1.0), ("x>1.0", 1.0, 9.9)):
        sel = [r for r in rows if lo <= r["x"] < hi]
        fills = [r for r in sel if r["out"] in ("TP", "SL")]
        wins = [r for r in fills if r["out"] == "TP"]
        miss = [r for r in sel if r["out"] == "MISSED"]
        if sel:
            print(f"   {bucket:8s} n={len(sel):2d} fills={len(fills):2d} "
                  f"WR={100 * len(wins) / max(len(fills), 1):5.1f}% "
                  f"missed={len(miss):2d}")

    if args.list:
        print(f"\n## DETAIL — {args.list}")
        for r in sorted([x for x in rows if x["out"] == args.list], key=lambda z: z["t"]):
            print(f"   {r['t']} {r['path'][:20]:20s} {r['dir']:5s} x={r['x']:+.2f} "
                  f"risk={r['risk']:.2f} fillP={r['fp']:.2f} mfe={r['mfe']:+.2f} "
                  f"mae={r['mae']:+.2f} | {r['fam']}/{r['stage']} -> {','.join(r['tags'])}")


if __name__ == "__main__":
    main()
