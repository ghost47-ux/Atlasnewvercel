"""path_diag.py — why does the gear decline to act on this signal?

Prints, for the chosen path(s), the scenario stage, the read family, the sweep
flags, retrace depth, extension and the distance of the order from the market --
then says which branch of `play()` (if any) rewrote it and why.

Usage: python3 path_diag.py [--dirs ...] [--path AV_SWEEP]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from fast_play_probe import build_df, to_trade


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=["results/nov16_20", "results/unseen_oct"])
    ap.add_argument("--path", default=None)
    args = ap.parse_args()

    from trading_engine.path_plays import play, GEARS, CONTINUATION_PATHS, \
        SWEEP_PATHS, RANGE_PATHS
    from trading_engine.micro_structure import continuation_stage, describe
    from trading_engine import scenario as SC

    for d in args.dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            recs = [json.loads(l) for l in open(f)]
            for i, r in enumerate(recs):
                sig = r.get("signal")
                if not sig or sig.get("pnl") is None:
                    continue
                path = str(sig.get("path"))
                if args.path and path != args.path:
                    continue
                df = build_df(recs)
                tr = to_trade(sig)
                d_ = tr["direction"]
                a = float(df["atr"].iloc[i]) or 1.0
                close = float(df["close"].iloc[i])
                e = tr["entry_price"]
                x = (close - e) * (1 if d_ == "LONG" else -1) / a
                try:
                    stage = continuation_stage(df, i, d_)
                except Exception as exc:
                    stage = f"ERR:{type(exc).__name__}"
                sc = SC.read(df, i, d_)
                try:
                    played = play(dict(tr), df, i, None)
                    note = played.get("path_play") if isinstance(played, dict) else "STANDDOWN"
                except Exception as exc:
                    note = f"EXC {type(exc).__name__}"
                fam = sc.get("family")
                b = float(sig["entry"]); sl = float(sig["sl"])
                risk = abs(b - sl) / a
                print(f"{r['t'][:16]} {path:22s} {d_:5s} pnl {sig['pnl']:+7.2f} "
                      f"| fam={fam:18s} stage={stage:22s} sweep={sc.get('sweep_against')}/{sc.get('sweep_for')} "
                      f"retr={sc.get('retrace_frac')} risk={risk:.2f}atr x={x:+.2f}atr "
                      f"geared={'Y' if path in GEARS else 'N'}")
                print(f"    -> {note if note else 'unchanged (path_play not set)'}")


if __name__ == "__main__":
    main()
