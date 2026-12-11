"""
direction_audit.py — was the DIRECTION right, measured on my own forward window.

The journal's own `fwd.next4h_*` collapses near the end of a tape: for the last
bars `gidx+1 >= n_day`, so hi/lo fall back to the signal bar's own high/low and
the "truth" becomes the candle's shape.  That artefact is what made hours 20-23
look like a 0% direction window and made a bullish HTF look fatal.  This audit
computes its own symmetric truth instead:

    fav = the excursion from the signal close in the traded direction over the
          next N bars;  adv = the excursion the other way
    direction right  <=>  fav > adv        (N = 8 bars = the ledger window)

Requiring at least 6 forward bars keeps every sample comparable, and no signal
depends on where the tape happens to stop.

Usage:
    python direction_audit.py            # every cut
    python direction_audit.py --wrong    # list the wrong ones
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import pandas as pd

import play_probe as P

HORIZON = 8
MIN_FWD = 6


def load_all():
    out = []
    for f in sorted(glob.glob("results/*/*.journal.jsonl")):
        recs = [json.loads(l) for l in open(f)]
        recs.sort(key=lambda r: r["t"])
        out.append((f.split("/")[1], recs))
    return out


def own_truth(H, L, C, i, d, n=HORIZON):
    """(right, signed edge in ATR) over the next n bars, symmetric."""
    j1 = min(len(H), i + 1 + n)
    if j1 - (i + 1) < MIN_FWD:
        return None
    hi = float(H[i + 1:j1].max())
    lo = float(L[i + 1:j1].min())
    c = float(C[i])
    fav, adv = (hi - c, c - lo) if d == "LONG" else (c - lo, hi - c)
    return fav > adv, fav - adv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrong", action="store_true")
    args = ap.parse_args()

    from trading_engine.scenario import read as scread
    from trading_engine.micro_structure import continuation_stage

    rows, skipped = [], 0
    for src, recs in load_all():
        df = P.build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        for i, r in enumerate(recs):
            if not r.get("signal"):
                continue
            d = str(r["signal"].get("direction", "")).upper()
            if d not in ("LONG", "SHORT"):
                continue
            t = own_truth(H, L, C, i, d)
            if t is None:
                skipped += 1
                continue
            ok, edge = t
            sig = r["signal"]
            rl, rs = r.get("read_long") or {}, r.get("read_short") or {}
            mine, other = (rl, rs) if d == "LONG" else (rs, rl)
            sc = scread(df, i, d)
            a = float(df["atr"].iloc[i]) or 1.0
            med = float(r.get("htf_median") or 0.5)
            f = dict(
                src=src, path=str(sig.get("path", "")), dir=d, edge=edge, ok=ok,
                hour=int(str(r["t"])[11:13]),
                q=float(mine.get("quality") or 0.0),
                q_other=float(other.get("quality") or 0.0),
                q_edge=float(mine.get("quality") or 0.0) - float(other.get("quality") or 0.0),
                h4=str(mine.get("h4_direction", "")),
                h4_strength=float(mine.get("h4_strength") or 0.0),
                scenario=str(mine.get("scenario", "")),
                regime=str(r.get("regime", "")), sub=str(r.get("sub", "")),
                mkt_mode=str(r.get("mkt_mode", "")),
                dir_bias=float(r.get("dir_bias") or 0.5),
                htf_median=med,
                htf_side=("with" if (med > 0.5) == (d == "LONG") else "against"),
                lvl_mine=(float(mine.get("room_r") or 0.0)),
                lvl_bar=int(bool(mine.get("location_better"))),
                edge_bar=int(bool(mine.get("at_range_edge"))),
                sw_for=int(bool(sc.get("sweep_for"))),
                sw_against=int(bool(sc.get("sweep_against"))),
                sw_both=int(bool(sc.get("sweep_for")) and bool(sc.get("sweep_against"))),
                stage=continuation_stage(df, i, d),
                fam=str(sc.get("family", "")),
                imp=float(sc.get("impulse_continuation") or 0.0),
                ext=float(mine.get("extension_atr") or 0.0),
                exec_kind=str(sig.get("exec_kind", "")),
                outcome=str(r.get("outcome", "")),
            )
            rows.append(f)

    def rep(label, g):
        if not g:
            print(f"   {label:34s} -")
            return
        o = sum(1 for r in g if r["ok"])
        e = sum(r["edge"] for r in g)
        print(f"   {label:34s} n {len(g):3d}  right {100 * o / len(g):5.1f}%  "
              f"edge {e:+7.2f} ATR")

    print(f"signals {len(rows)} (skipped {skipped} without {MIN_FWD} forward bars); "
          f"truth = my own {HORIZON}-bar symmetric excursion")
    o = sum(1 for r in rows if r["ok"])
    print(f"DIRECTION RIGHT {o}/{len(rows)} = {100 * o / len(rows):.1f}%\n")

    print("## by path")
    for p in sorted({r["path"] for r in rows}):
        rep(p, [r for r in rows if r["path"] == p])

    print("\n## the engine's own two-sided read")
    rep("read agrees (quality edge >0.05)", [r for r in rows if r["q_edge"] > 0.05])
    rep("read flat", [r for r in rows if abs(r["q_edge"]) <= 0.05])
    rep("read disagrees", [r for r in rows if r["q_edge"] < -0.05])
    for k in ("LONG", "SHORT", "NEUTRAL"):
        rep(f"h4_direction {k}", [r for r in rows if r["h4"] == k])
    rep("h4 strength >=0.6", [r for r in rows if r["h4_strength"] >= 0.6])

    print("\n## context")
    for k in sorted({r["mkt_mode"] for r in rows}):
        rep(f"mkt_mode {k}", [r for r in rows if r["mkt_mode"] == k])
    rep("with htf_median side", [r for r in rows if r["htf_side"] == "with"])
    rep("against htf_median side", [r for r in rows if r["htf_side"] == "against"])
    for lo, hi, lab in ((0, .3, "dir_bias <0.3"), (.3, .45, "0.3-0.45"),
                        (.45, .55, "0.45-0.55"), (.55, .7, "0.55-0.7"), (.7, 1.1, ">0.7")):
        rep(lab, [r for r in rows if lo <= r["dir_bias"] < hi])

    print("\n## the scenario read's own sweep verdict")
    rep("sweep_for (liquidity taken for us)", [r for r in rows if r["sw_for"] and not r["sw_against"]])
    rep("sweep_against", [r for r in rows if r["sw_against"] and not r["sw_for"]])
    rep("no sweep read", [r for r in rows if not r["sw_for"] and not r["sw_against"]])
    rep("sweep_against >=2 ATR extension", [r for r in rows if r["sw_against"] and r["ext"] >= 2.0])

    print("\n## location / extension")
    rep("location_better", [r for r in rows if r["lvl_bar"]])
    rep("at_range_edge", [r for r in rows if r["edge_bar"]])
    rep("extension >=2 ATR", [r for r in rows if r["ext"] >= 2.0])
    rep("extension 1-2 ATR", [r for r in rows if 1.0 <= r["ext"] < 2.0])
    rep("extension <1 ATR", [r for r in rows if r["ext"] < 1.0])

    print("\n## hour (UTC)")
    for lo, hi in ((0, 6), (6, 8), (8, 12), (12, 17), (17, 20), (20, 24)):
        rep(f"{lo:02d}-{hi:02d}", [r for r in rows if lo <= r["hour"] < hi])

    print("\n## exec kind")
    for k in ("MARKET", "LIMIT", "STOP"):
        rep(k, [r for r in rows if r["exec_kind"] == k])

    print("\n## combinations worth a conversion")
    rep("sweep_against & h4 agrees with signal",
        [r for r in rows if r["sw_against"] and r["h4"] == r["dir"]])
    rep("sweep_against & h4 does NOT agree",
        [r for r in rows if r["sw_against"] and r["h4"] != r["dir"]])
    rep("read disagrees & sweep_against", [r for r in rows if r["q_edge"] < -0.05 and r["sw_against"]])
    rep("extension <1 ATR & mid-range", [r for r in rows if r["ext"] < 1.0])
    rep("M5_TREND_CONT & sweep_against", [r for r in rows if r["path"] == "M5_TREND_CONT" and r["sw_against"]])

    if args.wrong:
        print("\n## WRONG-DIRECTION SIGNALS")
        for r in sorted([r for r in rows if not r["ok"]], key=lambda r: r["edge"]):
            print(f"   {r['path'][:22]:22s} {r['dir']:5s} edge {r['edge']:+5.2f} "
                  f"q {r['q']:.2f}/{r['q_other']:.2f} h4 {r['h4'][:5]:5s}({r['h4_strength']:.2f}) "
                  f"htf {r['htf_side']:7s} bias {r['dir_bias']:.2f} {r['mkt_mode']:10s} "
                  f"sw {r['sw_for']}{r['sw_against']} ext {r['ext']:.2f} "
                  f"{r['stage'][:16]:16s} {r['fam'][:16]:16s} h{r['hour']:02d}")


if __name__ == "__main__":
    main()
