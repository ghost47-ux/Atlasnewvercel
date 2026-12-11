"""pa_gen_probe.py — measure the causal "no named setup, but the tape offers a
finished continuation" generator on every bar of every tape, honestly.

The audit's missed-displacement scan found real opportunity on 15 bars the
engine never emitted.  The first generator implementation fired on 72 and lost
money, so what matters is which *admission conditions* separate those 15 from
the other 57.  This probe sweeps candidate admission sets over all 918 bars and
prints fills / WR / PnL / per-day for each, so the shipped rule is the one the
tape supports, not the one that flatters the sample.

  python3 pa_gen_probe.py [--dirs D ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LEDGER = 8
DIRS = ("results/nov16_20", "results/unseen_oct", "results/sept_base")
SPACING = 5          # one trade per 5 bars per direction (same move, once)


def build_df(recs) -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r.get("atr") or 1.0 for r in recs],
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })


def load(dirs):
    days = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            recs = [json.loads(line) for line in open(f)]
            if recs:
                days[os.path.basename(f).replace(".journal.jsonl", "")] = recs
    return dict(sorted(days.items()))


# ── admission sets under test ───────────────────────────────────────────────
def adm_broad(pb, ex, a):
    return (pb["state"] in ("PAUSING", "REJECTING", "COMPLETE_UNCONFIRMED")
            and pb["completion"] >= 0.55 and pb["leg"]["size_atr"] >= 1.5)


def adm_complete(pb, ex, a):
    return (pb["state"] == "COMPLETE_UNCONFIRMED"
            and pb["completion"] >= 0.55 and pb["leg"]["size_atr"] >= 1.5)


def adm_complete_060(pb, ex, a):
    return (pb["state"] == "COMPLETE_UNCONFIRMED"
            and pb["completion"] >= 0.60 and pb["counters"] >= 2
            and pb["leg"]["size_atr"] >= 1.5)


def adm_complete_live(pb, ex, a):
    """The reclaim has just printed: the counter-leg's extreme is behind price
    and the completion is fresh, not a stale state from six bars ago."""
    if pb["state"] != "COMPLETE_UNCONFIRMED" or pb["completion"] < 0.55:
        return False
    if pb["leg"]["size_atr"] < 1.5 or pb["counters"] < 2:
        return False
    return bool(pb["reclaim"] and pb["bars"] <= 6)


def adm_complete_healthy(pb, ex, a):
    if not adm_complete_060(pb, ex, a):
        return False
    return ex.get("state") not in ("EXHAUSTION",)


def adm_complete_decay(pb, ex, a):
    """The counter-move spent its force: the second half of its bodies is at
    most DECEL of the first.  A reclaim made while the counter-move is still
    accelerating is the counter-move taking a breath, not the leg resuming."""
    if not adm_complete_060(pb, ex, a):
        return False
    return pb["decel"] <= 1.00


ADM = {
    "broad(3 states)": adm_broad,
    "complete>=.55": adm_complete,
    "complete>=.60": adm_complete_060,
    "complete+live": adm_complete_live,
    "complete+healthy": adm_complete_healthy,
    "complete+decay": adm_complete_decay,
}


def gen(pb, ex, df, i, a, entry_mode="market"):
    """Build the order the tape supports, or None."""
    from trading_engine.opportunity_gen import _clearance
    d = pb["leg"]["direction"]
    s = 1 if d == "LONG" else -1
    close = float(df["close"].iloc[i])
    lg = pb["leg"]
    entry = close
    if entry_mode == "shelf":
        sh = pb.get("shelf")
        if sh is None:
            return None
        entry = float(sh)
        if (close - entry) * s <= 0.05 * a:
            return None
    ce = float(pb.get("counter_extreme", lg["origin"]))
    clear = max(_clearance(df, i, a), 0.30 * a)
    stop = (min(ce, entry) - clear) if s > 0 else (max(ce, entry) + clear)
    risk = abs(entry - stop)
    if not (0.35 * a <= risk <= 2.20 * a):
        return None
    span = abs(lg["extreme"] - lg["origin"])
    tp = float(lg["extreme"])
    if (tp - entry) * s / risk < 1.2:
        tp = float(lg["extreme"]) + s * 0.5 * span
    if (tp - entry) * s / risk < 1.2:
        return None
    return d, entry, stop, tp


def run(dirs, entry_mode="market"):
    from fast_parity import simulate
    from trading_engine.price_action import pullback as pb_read, exhaustion as ex_read

    days = load(dirs)
    out = defaultdict(lambda: defaultdict(list))
    for day, recs in days.items():
        df = build_df(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        atr = df["atr"].to_numpy(float)
        sig = {i for i, r in enumerate(recs) if r.get("signal")}
        for name, fn in ADM.items():
            last = {}
            for i in range(12, len(recs) - 1):
                for d in ("LONG", "SHORT"):
                    if d in last and i - last[d] < SPACING:
                        continue
                    if any(abs(i - k) <= 3 for k in sig):
                        continue
                    a = float(atr[i]) or 1.0
                    # the read is per direction: pullback() takes the thesis side
                    pb = pb_read(df, i, d)
                    if not pb or pb.get("leg") is None:
                        continue
                    ex = ex_read(df, i, d)
                    if not fn(pb, ex, a):
                        continue
                    g = gen(pb, ex, df, i, a, entry_mode)
                    if g is None:
                        continue
                    dd, e, sl, tp = g
                    o = simulate(i, dd, e, sl, tp, H, L, C, LEDGER)
                    if o["outcome"] == "MISSED":
                        continue
                    last[d] = i
                    out[name][day].append(dict(t=recs[i]["t"], out=o["outcome"],
                                               pnl=o["pnl"], rr=abs(tp - e) / abs(e - sl),
                                               state=pb["state"]))
    return out


def report(out):
    for name in ADM:
        rows = [r for d in out[name].values() for r in d]
        res = [r for r in rows if r["out"] in ("TP", "SL")]
        win = [r for r in res if r["out"] == "TP"]
        print(f"\n== {name}: n {len(rows)}  TP {len(win)}/{len(res)} "
              f"({100 * len(win) / max(1, len(res)):.1f}%)  pnl "
              f"{sum(r['pnl'] for r in rows):+.2f}")
        for day in sorted(out[name]):
            dr = out[name][day]
            res = [r for r in dr if r["out"] in ("TP", "SL")]
            win = [r for r in res if r["out"] == "TP"]
            print(f"   {day}  n {len(dr):2d}  WR {100 * len(win) / max(1, len(res)):5.1f}%"
                  f"  pnl {sum(r['pnl'] for r in dr):+8.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=list(DIRS))
    ap.add_argument("--entry", default="market", choices=("market", "shelf"))
    args = ap.parse_args()
    report(run(args.dirs, args.entry))


if __name__ == "__main__":
    main()
