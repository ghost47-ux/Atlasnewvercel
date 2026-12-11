"""pa_census.py — do real alternatives coexist at the decision bar?

For every signal bar in the journal tapes this collects the independent
expressions available at that same bar -- the path's own play, the re-entry
conversion, the pause-break conversion, the structure-side conversion and a
pullback-completion candidate built from `price_action` -- and scores each with
the honest fill model.  The point is the directive's Phase 5 question:

    Is the selector taking the first path that returns, or is it choosing
    among genuinely coexisting opportunities?

It reports how often >= 2 viable candidates existed, how the chosen one ranked
against the best available (an oracle bound, labelled as such), and which
conversions were worth more than the order the path shipped.

  python3 pa_census.py [--dirs D ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

LEDGER = 8


def build_df(recs):
    import pandas as pd
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r.get("atr") or 1.0 for r in recs],
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })


def to_trade(sig):
    t = dict(sig)
    t["entry_price"] = float(sig["entry"])
    t["stop_loss"] = float(sig["sl"])
    t["take_profit"] = float(sig["tp"])
    t["direction"] = str(sig["direction"]).upper()
    t["setup_path"] = str(sig.get("path") or sig.get("setup_path") or "")
    return t


def pullback_candidate(df, i, d):
    """The pullback-completion expression of the same thesis, from the read."""
    from trading_engine.price_action import pullback, _atr
    pb = pullback(df, i, d)
    if not pb or pb["state"] not in ("PAUSING", "REJECTING",
                                     "COMPLETE_UNCONFIRMED"):
        return None
    if pb["completion"] < 0.55 or not pb.get("leg"):
        return None
    lg = pb["leg"]
    if lg["size_atr"] < 1.5:
        return None
    s = 1 if d == "LONG" else -1
    a = _atr(df, i)
    close = float(df["close"].iloc[i])
    entry = float(pb["shelf"]) if pb["state"] == "PAUSING" else close
    ce = float(pb.get("counter_extreme", lg["origin"]))
    stop = (min(ce, entry) - 0.30 * a) if s > 0 else (max(ce, entry) + 0.30 * a)
    risk = abs(entry - stop)
    if not (0.35 * a <= risk <= 2.2 * a):
        return None
    span = abs(lg["extreme"] - lg["origin"])
    tp = float(lg["extreme"])
    if (tp - entry) * s / risk < 1.2:
        tp = float(lg["extreme"]) + s * 0.5 * span
    if (tp - entry) * s / risk < 1.2:
        return None
    return dict(direction=d, entry_price=round(entry, 2),
                stop_loss=round(stop, 2), take_profit=round(tp, 2),
                setup_path="PULLBACK_COMPLETION")


def alternatives(df, i, base):
    from trading_engine.path_plays import (_reentry_play, _pause_play,
                                           _structure_play, play)
    out = {}
    try:
        out["CHOSEN"] = play(dict(base), df, i, None)
    except Exception:
        out["CHOSEN"] = base
    for name, fn in (("REENTRY", lambda: _reentry_play(df, i, None)),
                     ("PAUSE_BREAK", lambda: _pause_play(base, df, i)),
                     ("STRUCTURE_SIDE", lambda: _structure_play(
                         base, df, i))):
        try:
            out[name] = fn()
        except Exception:
            out[name] = None
    out["PULLBACK_COMPLETION"] = pullback_candidate(df, i, base["direction"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=["results/nov16_20", "results/unseen_oct",
                             "results/sept_base"])
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fast_parity import simulate

    stats = Counter()
    per_kind = defaultdict(lambda: [0, 0.0])
    deltas = []
    for d in args.dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            recs = [json.loads(line) for line in open(f)]
            df = build_df(recs)
            H = df["high"].to_numpy(float)
            L = df["low"].to_numpy(float)
            C = df["close"].to_numpy(float)
            for i, r in enumerate(recs):
                sig = r.get("signal")
                if not sig or sig.get("pnl") is None:
                    continue
                base = to_trade(sig)
                alts = alternatives(df, i, base)
                scored = {}
                for name, t in alts.items():
                    if not isinstance(t, dict):
                        continue
                    try:
                        o = simulate(i, str(t["direction"]).upper(),
                                     float(t["entry_price"]),
                                     float(t["stop_loss"]),
                                     float(t["take_profit"]), H, L, C, LEDGER)
                    except Exception:
                        continue
                    if o["outcome"] == "MISSED":
                        continue
                    scored[name] = (float(o["pnl"]), o["outcome"])
                stats["signals"] += 1
                if len(scored) >= 2:
                    stats["multi"] += 1
                for name, (p, _o) in scored.items():
                    per_kind[name][0] += 1
                    per_kind[name][1] += p
                if "CHOSEN" in scored:
                    best = max(scored.items(), key=lambda kv: kv[1][0])
                    if best[0] != "CHOSEN":
                        stats["chosen_not_best"] += 1
                        deltas.append(best[1][0] - scored["CHOSEN"][0])
                    stats["chosen_best"] += 1 if best[0] == "CHOSEN" else 0

    print(f"signal bars: {stats['signals']}")
    print(f"bars with >= 2 viable independent candidates: {stats['multi']} "
          f"({100 * stats['multi'] / max(1, stats['signals']):.0f}%)")
    print(f"chosen was the best available: {stats['chosen_best']} / "
          f"{stats['signals']}")
    if deltas:
        import numpy as np
        print(f"oracle headroom (sum of best-minus-chosen, fills only): "
              f"{sum(deltas):+.2f} over {len(deltas)} bars, "
              f"median {np.median(deltas):+.2f}")
    print("\nper conversion (fills, pnl if it had been taken):")
    for k, (n, p) in sorted(per_kind.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:22s} n {n:3d}  pnl {p:+8.2f}")


if __name__ == "__main__":
    main()
