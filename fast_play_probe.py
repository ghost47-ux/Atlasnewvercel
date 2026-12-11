"""fast_play_probe.py — a lean per-path play-layer probe.

For every signal in the journal tapes it rebuilds the day's 15M frame from the
journal's own OHLC/ATR, feeds the engine's OWN trade through `path_plays.play`
(and optionally `_final_geometry`), and scores both with the honest fill model
(fast_parity.simulate).  No full engine run.

  python3 fast_play_probe.py [--dirs results/nov16_20 results/unseen_oct]
                             [--final-geometry] [--path AV_SWEEP] [--list]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

LEDGER = 8


def build_df(recs):
    a = np.array([r.get("atr") or 1.0 for r in recs], dtype=float)
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": a,
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })


def to_trade(sig):
    t = dict(sig)
    t["entry_price"] = float(sig.get("entry"))
    t["stop_loss"] = float(sig.get("sl"))
    t["take_profit"] = float(sig.get("tp"))
    t["direction"] = str(sig.get("direction", "")).upper()
    # the gear layer keys off setup_path, not the journal's short `path`
    t["setup_path"] = str(sig.get("path") or sig.get("setup_path") or "")
    return t


def run(dirs, want_path, use_fg, verbose):
    from fast_parity import simulate
    from trading_engine.path_plays import play

    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            recs = [json.loads(l) for l in open(f)]
            for i, r in enumerate(recs):
                sig = r.get("signal")
                if not sig or sig.get("pnl") is None:
                    continue
                path = str(sig.get("path"))
                if want_path and path != want_path:
                    continue
                df = build_df(recs)
                H = df["high"].to_numpy(float)
                L = df["low"].to_numpy(float)
                C = df["close"].to_numpy(float)
                base = to_trade(sig)
                o_base = simulate(i, base["direction"], base["entry_price"],
                                  base["stop_loss"], base["take_profit"], H, L, C, LEDGER)
                try:
                    played = play(dict(base), df, i, None)
                except Exception as exc:
                    played = dict(base)
                    played["_err"] = type(exc).__name__
                if played is None:
                    o_play = dict(o_base, outcome="STANDDOWN", pnl=0.0, r_multiple=0.0)
                else:
                    tr = played if isinstance(played, dict) else base
                    o_play = simulate(
                        i, str(tr.get("direction", base["direction"])),
                        float(tr.get("entry_price", base["entry_price"])),
                        float(tr.get("stop_loss", base["stop_loss"])),
                        float(tr.get("take_profit", base["take_profit"])),
                        H, L, C, LEDGER)
                rows.append((path, base["direction"], o_base, o_play,
                             played.get("path_play") if isinstance(played, dict) else None))
    return rows


def agg(rows, key):
    g = defaultdict(lambda: [0, 0, 0.0])
    for path, d, ob, op, note in rows:
        o = ob if key == "base" else op
        if o["outcome"] == "MISSED":
            continue
        g[path][0] += 1
        g[path][1] += 1 if o["pnl"] > 0 else 0
        g[path][2] += o["pnl"]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=["results/nov16_20", "results/unseen_oct"])
    ap.add_argument("--path", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--show-changes", action="store_true")
    args = ap.parse_args()

    rows = run(args.dirs, args.path, False, False)
    if args.list and not args.show_changes:
        pass
    gb, gp = agg(rows, "base"), agg(rows, "play")
    print(f"signals: {len(rows)}")
    print(f"{'path':26s} {'n':>3s} | {'base WR':>8s} {'base pnl':>9s} | "
          f"{'play WR':>8s} {'play pnl':>9s} | delta")
    tp_b = tp_p = 0.0
    for p in sorted(set(list(gb) + list(gp)), key=lambda x: -(gb.get(x, [0])[0])):
        b = gb.get(p, [0, 0, 0.0]); q = gp.get(p, [0, 0, 0.0])
        bwr = 100 * b[1] / max(1, b[0]); qwr = 100 * q[1] / max(1, q[0])
        tp_b += b[2]; tp_p += q[2]
        print(f"{p:26s} {b[0]:3d} | {bwr:7.1f}% {b[2]:+9.2f} | "
              f"{qwr:7.1f}% {q[2]:+9.2f} | {q[2]-b[2]:+8.2f}")
    print(f"{'TOTAL':26s}     | {'':7s}  {tp_b:+9.2f} | {'':7s}  {tp_p:+9.2f} | "
          f"{tp_p-tp_b:+8.2f}")
    if args.show_changes:
        print("\n-- every trade the play layer rewrote --")
        for path, d, ob, op, note in rows:
            if note:
                print(f"  {path:22s} {d:5s} base {ob['outcome']}/{ob['pnl']:+.2f} "
                      f"-> {op['outcome']}/{op['pnl']:+.2f}  | {note}")


if __name__ == "__main__":
    main()
