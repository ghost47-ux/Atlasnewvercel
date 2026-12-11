"""
gen_probe.py — targeted replay of the opportunity generator and the unfilled
retrace converter on the journal tapes.

A *targeted replay*, not a full-day engine run.  It rebuilds the exact 15M tape
the engine decided on (the journal's own OHLC/ATR, which is the tape the run
saw) and asks three questions:

  1. On bars where the engine produced NO signal, does the generator produce a
     causal candidate, and what would it honestly have done?
  2. On the retrace-side LIMITs that never filled, what does the structural
     conversion do versus leaving them resting?
  3. Does any function read a bar after the decision bar? (prefix invariance)

Honest fill model is fast_parity.simulate: MARKET at the signal close,
LIMIT/STOP only when a LATER bar trades the level, TP before fill = MISSED,
SL before a STOP trigger = MISSED, SL beats TP inside a bar, TP never on the
fill bar, 8-bar ledger window.

Usage:
    python gen_probe.py                 # final set
    python gen_probe.py --all           # every results dir, deduped
    python gen_probe.py --named         # the two named cases only
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import pandas as pd

FINAL_DIRS = ("results/p0_week", "results/oos_base",
              "results/sept_base", "results/nov12_13_base")
LEDGER = 8
DEDUP_BARS = 8


def load(dirs) -> dict:
    recs_by_day = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            for line in open(f):
                r = json.loads(line)
                recs_by_day[r["t"][:10]].append(r)
    for day in recs_by_day:
        recs_by_day[day].sort(key=lambda r: r["t"])
    return recs_by_day


def build(recs) -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r["atr"] for r in recs],
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })


def _agg(rows, side):
    fills = [r for r in rows if r[f"{side}_out"] in ("TP", "SL")]
    wins = [r for r in fills if r[f"{side}_out"] == "TP"]
    pnl = sum(r[f"{side}_pnl"] for r in rows)
    return len(fills), (100.0 * len(wins) / len(fills) if fills else 0.0), pnl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dirs", nargs="*", default=None)
    ap.add_argument("--named", action="store_true")
    args = ap.parse_args()

    from fast_parity import simulate
    from trading_engine import opportunity_gen as G
    from trading_engine.opportunity_gen import convert_unfilled
    from trading_engine.opportunity import _final_rr_gate
    from trading_engine.micro_structure import continuation_stage, vol_texture

    dirs = args.dirs or (sorted(d for d in glob.glob("results/*") if os.path.isdir(d))
                         if args.all else list(FINAL_DIRS))
    recs_by_day = load(dirs)
    print(f"tapes: {', '.join(dirs)}  ({len(recs_by_day)} days)")

    gen_rows, conv_rows = [], []
    named = {"2026-11-16T17:30", "2026-11-16T17:45", "2026-11-16T18:00",
             "2026-11-18T17:00", "2026-11-18T17:15", "2026-11-18T17:30",
             "2026-11-18T17:45"}

    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        sig_bars = {i for i, r in enumerate(recs) if r.get("signal")}
        last_gen = {}

        for i, r in enumerate(recs):
            a = G._atr(df, i)
            t = r["t"]

            if args.named and t[:16] in named:
                d = G._bias(df, i)
                pv = G._pivots(df, i)
                print(f"\n## NAMED {t} close={C[i]:.2f} atr={a:.2f} "
                      f"bias={d} regime={r.get('regime','')}")
                print(f"   stage={continuation_stage(df, i, d or 'LONG')} "
                      f"texture={vol_texture(df, i)['kind']} "
                      f"bos={G._bos(df, i, d, pv) if d else None}")
                for c in G.anchors(df, i, d or "LONG"):
                    print(f"   anchor {c['kind']:18s} entry={c['entry']:.2f} "
                          f"inv={c['invalidation']:.2f} dist={c['dist_atr']:.2f} "
                          f"age={c['bars_since']} retrace={c['on_retrace_side']}")
                g = G.generate(df, i, r.get("regime", ""), r.get("sub", ""))
                print(f"   generated: {None if g is None else {k: g[k] for k in ('direction','entry_price','stop_loss','take_profit','setup_path','execution_type','structural_rr','gen_note')}}")
                if g is not None:
                    s = simulate(i, g["direction"], g["entry_price"],
                                 g["stop_loss"], g["take_profit"], H, L, C, LEDGER)
                    print(f"   honest: {s['outcome']} pnl={s['pnl']} "
                          f"fill={s.get('fill_delay')}b")
                continue

            # 1. generator on empty bars (deduped the way regime_arm does)
            if not args.named and i not in sig_bars:
                g = G.generate(df, i, r.get("regime", ""), r.get("sub", ""))
                if g is not None:
                    g = _final_rr_gate(dict(g), df, None)
                if g is not None:
                    d = g["direction"]
                    if any(abs(i - j) < DEDUP_BARS for j in last_gen.get(d, [])):
                        g = None
                    if g is not None and any(0 <= i - j < DEDUP_BARS for j in sig_bars):
                        g = None            # the engine already took this leg
                if g is not None:
                    s = simulate(i, g["direction"], g["entry_price"],
                                 g["stop_loss"], g["take_profit"], H, L, C, LEDGER)
                    last_gen.setdefault(g["direction"], []).append(i)
                    gen_rows.append(dict(t=t, day=day, path=g["setup_path"],
                                         dir=g["direction"], stage=continuation_stage(df, i, g["direction"]),
                                         out=s["outcome"], pnl=s["pnl"],
                                         e=g["entry_price"], sl=g["stop_loss"],
                                         tp=g["take_profit"], rr=g["structural_rr"],
                                         note=g.get("gen_note", "")))

            # 2. converter on the existing retrace-side LIMITs
            sig = r.get("signal")
            if sig and not args.named:
                d = str(sig["direction"]).upper()
                old_e, old_sl, old_tp = (float(sig["entry"]), float(sig["sl"]),
                                         float(sig["tp"]))
                old = simulate(i, d, old_e, old_sl, old_tp, H, L, C, LEDGER)
                pseudo = dict(direction=d, entry_price=old_e, stop_loss=old_sl,
                              take_profit=old_tp,
                              execution_type=sig.get("exec_kind", "LIMIT"),
                              setup_path=sig.get("path", ""))
                new_tr = G.convert_unfilled(dict(pseudo), df, i)
                changed = (new_tr is not None
                           and (round(float(new_tr["entry_price"]), 2) != round(old_e, 2)
                                or round(float(new_tr["stop_loss"]), 2) != round(old_sl, 2)))
                new = (simulate(i, d, float(new_tr["entry_price"]),
                                float(new_tr["stop_loss"]),
                                float(new_tr["take_profit"]), H, L, C, LEDGER)
                       if changed else old)
                conv_rows.append(dict(t=t, day=day, path=sig["path"], dir=d,
                                      old_kind=old["exec_kind"], changed=changed,
                                      old_out=old["outcome"], old_pnl=old["pnl"],
                                      new_out=new["outcome"], new_pnl=new["pnl"],
                                      note=str(new_tr.get("variant", "")) if changed else ""))

    if not args.named:
        print(f"\n## GENERATOR — {len(gen_rows)} candidates on bars with no signal")
        for label, sel in (("ALL", gen_rows),):
            rows = sel
            fills = [r for r in rows if r["out"] in ("TP", "SL")]
            wins = [r for r in fills if r["out"] == "TP"]
            print(f"   {label}: {len(rows)} signals  fills {len(fills)}  "
                  f"WR {100*len(wins)/max(len(fills),1):5.1f}%  "
                  f"pnl {sum(r['pnl'] for r in rows):+8.2f}  "
                  f"exits {dict(Counter(r['out'] for r in rows))}")
        byp = defaultdict(list)
        for r in gen_rows:
            byp[r["path"]].append(r)
        for p, rows in sorted(byp.items()):
            fills = [r for r in rows if r["out"] in ("TP", "SL")]
            wins = [r for r in fills if r["out"] == "TP"]
            print(f"     {p:22s} n={len(rows):3d} fills={len(fills):3d} "
                  f"WR {100*len(wins)/max(len(fills),1):5.1f}% "
                  f"pnl {sum(r['pnl'] for r in rows):+8.2f}")
        print("   samples:")
        for r in gen_rows[:24]:
            print(f"   {r['t'][:16]} {r['path'][:20]:20s} {r['dir']:5s} "
                  f"e={r['e']:.2f} sl={r['sl']:.2f} tp={r['tp']:.2f} "
                  f"rr={r['rr']:.1f} -> {r['out']:6s} {r['pnl']:+7.2f} | {r['note']}")

        print(f"\n## UNFILLED CONVERTER — {len(conv_rows)} signals")
        ch = [r for r in conv_rows if r["changed"]]
        for label, rows in (("ALL", conv_rows), ("CHANGED", ch)):
            for side in ("old", "new"):
                n, w, p = _agg(rows, side)
                print(f"   {label:8s} {side:3s}: fills {n:3d}  WR {w:5.1f}%  pnl {p:+9.2f}")
        print(f"   changed cases:")
        for r in sorted(ch, key=lambda x: x["t"]):
            print(f"   {r['t'][:16]} {r['path'][:18]:18s} {r['dir']:5s} "
                  f"{r['old_out']:6s}({r['old_pnl']:+7.2f}) -> "
                  f"{r['new_out']:6s}({r['new_pnl']:+7.2f}) | {r['note']}")

    if not args.named:
        # 4. COMBINED — the live interaction: a signal whose geometry fails the
        # noise-floor band is dropped, the selector then reaches the empty
        # branch on that bar, and the generator is offered it.  This is the
        # "replace bad geometry, keep the frequency" measurement.
        print("\n## COMBINED — risk band 0.80-2.00 ATR, generator on dropped/empty bars")
        comb = []
        for day in sorted(recs_by_day):
            recs = recs_by_day[day]
            df = build(recs)
            H = df["high"].to_numpy(float)
            L = df["low"].to_numpy(float)
            C = df["close"].to_numpy(float)
            sig_bars = {i for i, r in enumerate(recs) if r.get("signal")}
            last = {}
            for i, r in enumerate(recs):
                a = G._atr(df, i)
                sig = r.get("signal")
                mode, s = "", None
                if sig:
                    d = sig["direction"]
                    e, sl, tp = float(sig["entry"]), float(sig["sl"]), float(sig["tp"])
                    # the live chain runs the unfilled converter first
                    conv = convert_unfilled(
                        dict(direction=d, entry_price=e, stop_loss=sl,
                             take_profit=tp,
                             execution_type=sig.get("exec_kind", "LIMIT"),
                             setup_path=sig.get("path", "")), df, i)
                    if conv is not None:
                        e = float(conv["entry_price"])
                        sl = float(conv["stop_loss"])
                        tp = float(conv["take_profit"])
                    if 0.80 * a <= abs(e - sl) <= 2.00 * a:
                        s = simulate(i, d, e, sl, tp, H, L, C, LEDGER)
                        mode = "engine_kept"
                    else:
                        mode = "engine_dropped"
                if mode in ("", "engine_dropped"):
                    g = G.generate(df, i, r.get("regime", ""), r.get("sub", ""))
                    if g is not None:
                        g = _final_rr_gate(dict(g), df, None)
                    if g is not None:
                        if any(abs(i - j) < DEDUP_BARS for j in last.get(g["direction"], [])):
                            g = None
                        elif mode == "" and any(0 <= i - j < DEDUP_BARS for j in sig_bars):
                            g = None
                    if g is not None:
                        last.setdefault(g["direction"], []).append(i)
                        s = simulate(i, g["direction"], g["entry_price"],
                                     g["stop_loss"], g["take_profit"], H, L, C, LEDGER)
                        mode = "generated"
                    else:
                        mode, s = "empty", dict(outcome=None, pnl=0.0)
                if s is not None:
                    comb.append(dict(t=r["t"], mode=mode, out=s["outcome"], pnl=s["pnl"]))
        base = []
        for day in sorted(recs_by_day):
            recs = recs_by_day[day]
            df = build(recs)
            H = df["high"].to_numpy(float)
            L = df["low"].to_numpy(float)
            C = df["close"].to_numpy(float)
            for i, r in enumerate(recs):
                sig = r.get("signal")
                if sig:
                    s = simulate(i, sig["direction"], float(sig["entry"]),
                                 float(sig["sl"]), float(sig["tp"]), H, L, C, LEDGER)
                    base.append(dict(out=s["outcome"], pnl=s["pnl"]))
        def _rep(label, rows):
            fills = [r for r in rows if r["out"] in ("TP", "SL")]
            wins = [r for r in fills if r["out"] == "TP"]
            print(f"   {label:26s} signals {len(rows):3d}  fills {len(fills):3d}  "
                  f"WR {100*len(wins)/max(len(fills),1):5.1f}% "
                  f"({len(wins)}/{len(fills)})  pnl {sum(r['pnl'] for r in rows):+9.2f}")
        _rep("BASELINE engine", base)
        _rep("COMBINED band+generator", comb)
        for m in ("engine_kept", "generated"):
            _rep(m, [r for r in comb if r["mode"] == m])

    # 3. prefix invariance / no lookahead
    print("\n## NO-LOOKAHEAD (prefix invariance)")
    bad = 0
    checked = 0
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = build(recs)
        for i in range(30, len(df), 7):
            full = G.generate(df, i)
            pref = df.iloc[:i + 1].reset_index(drop=True)
            pre = G.generate(pref, len(pref) - 1)
            checked += 1
            key = lambda t: None if t is None else (
                t["direction"], round(t["entry_price"], 2),
                round(t["stop_loss"], 2), round(t["take_profit"], 2),
                t["setup_path"])
            if key(full) != key(pre):
                bad += 1
                if bad <= 5:
                    print(f"   LEAK {day} bar {i}: full={key(full)} prefix={key(pre)}")
    print(f"   {checked - bad}/{checked} bars identical  ({'PASS' if bad == 0 else 'FAIL'})")


if __name__ == "__main__":
    main()