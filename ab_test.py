"""
ab_test.py — A/B a POST-SELECTION change against a finished journal.

Some changes (the entry-price correction) cannot alter WHICH setup the selector
picks: they only move the quote after the decision. For those, re-running the
engine is unnecessary — this replays the same decisions through the real engine
function and re-simulates both arms with the same honest fill model.

Anything that changes SELECTION (story state, tiering, scoring) must be measured
with a full fast_parity run instead; this script refuses to pretend otherwise.

Usage:
    python ab_test.py --dir results/nov16_20 [--label-note "..."]
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from fast_parity import simulate
from trading_engine.opportunity import _reprice_unreachable_retest


def load_tape():
    d = pd.read_csv("cache/recent/XAUUSD_15min.csv")
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
    d = d.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
    return d


def arm(recs, tape, apply_reprice: bool, ledger: int = 8):
    rows = []
    H = tape["high"].to_numpy(float)
    L = tape["low"].to_numpy(float)
    C = tape["close"].to_numpy(float)
    for r in recs:
        sig = r.get("signal")
        if not sig:
            continue
        t = pd.Timestamp(r["t"])
        m = np.flatnonzero((tape["datetime"] == t).to_numpy())
        if len(m) == 0:
            continue
        i = int(m[0])
        end = int(np.flatnonzero((tape["datetime"].dt.date == t.date()).to_numpy())[-1]) + 1
        trade = dict(sig["trade"])
        if apply_reprice:
            one = pd.DataFrame({"high": [r["h"]], "low": [r["l"]], "close": [r["c"]]})
            trade = _reprice_unreachable_retest(trade, one, 0)
        o = simulate(i, trade["direction"], float(trade["entry_price"]),
                     float(trade["stop_loss"]), float(trade["take_profit"]),
                     H[:end], L[:end], C[:end], ledger)
        risk = abs(float(trade["entry_price"]) - float(trade["stop_loss"]))
        o["R"] = round(o["pnl"] / risk, 2) if risk > 0 and o["outcome"] != "MISSED" else 0.0
        o["path"] = sig["path"]
        o["entry_changed"] = round(float(trade["entry_price"]) - float(sig["trade"]["entry_price"]), 2)
        o["t"] = r["t"]
        rows.append(o)
    return rows


def stats(rows):
    filled = [r for r in rows if r["outcome"] != "MISSED"]
    wins = [r for r in filled if r["pnl"] > 0]
    eq = np.concatenate([[0.0], np.cumsum([r["R"] for r in filled])]) if filled else np.array([0.0])
    dd = float((np.maximum.accumulate(eq) - eq).max())
    return dict(n=len(rows), filled=len(filled),
                wr=round(100 * len(wins) / len(filled), 1) if filled else 0.0,
                pnl=round(sum(r["pnl"] for r in filled), 2),
                R=round(sum(r["R"] for r in filled), 2),
                dd_R=round(dd, 2),
                missed=len(rows) - len(filled))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/nov16_20")
    ap.add_argument("--ledger", type=int, default=8)
    args = ap.parse_args()

    tape = load_tape()
    recs = []
    for f in sorted(glob.glob(f"{args.dir}/*.journal.jsonl")):
        recs += [json.loads(x) for x in open(f)]

    base = arm(recs, tape, False, args.ledger)
    treat = arm(recs, tape, True, args.ledger)

    b, t = stats(base), stats(treat)
    changed = [x for x in treat if abs(x["entry_changed"]) > 0.001]
    print(f"\nA/B over {args.dir}  ({len(recs)} decision bars)")
    print(f"{'':22s}{'signals':>8s}{'filled':>7s}{'WR':>7s}{'PnL':>10s}{'R':>8s}{'DD(R)':>8s}")
    for name, s in (("baseline", b), ("P0 reprice", t)):
        print(f"{name:22s}{s['n']:>8d}{s['filled']:>7d}{s['wr']:>6.1f}%"
              f"{s['pnl']:>+10.2f}{s['R']:>+8.2f}{s['dd_R']:>8.2f}")
    print(f"\nentries changed: {len(changed)}")
    for x in sorted(changed, key=lambda r: r["t"]):
        bm = next((r for r in base if r["t"] == x["t"]), None)
        print(f"  {x['t'][5:16]} {x['path']:<21} moved {x['entry_changed']:+7.2f}  "
              f"{bm['outcome']:<5}{bm['R']:+6.2f}R -> {x['outcome']:<5}{x['R']:+6.2f}R "
              f"({x['R'] - bm['R']:+.2f}R)")

    print("\nby path (baseline -> P0):")
    paths = sorted({r["path"] for r in base})
    print(f"  {'path':<22}{'n':>4s}{'WR b':>7s}{'WR p0':>7s}{'PnL b':>9s}{'PnL p0':>9s}{'DD b':>7s}{'DD p0':>7s}")
    for p in paths:
        sb = stats([r for r in base if r["path"] == p])
        st = stats([r for r in treat if r["path"] == p])
        print(f"  {p:<22}{sb['n']:>4d}{sb['wr']:>6.1f}%{st['wr']:>6.1f}%"
              f"{sb['pnl']:>+9.2f}{st['pnl']:>+9.2f}{sb['dd_R']:>7.2f}{st['dd_R']:>7.2f}")


if __name__ == "__main__":
    main()
