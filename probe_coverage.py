"""Quick coverage probe for the pre-emptive fresh-OCL candidate.

This does not run the full selector; it measures how many distinct fresh-OCL
limits the new layer can offer and how they would have resolved under the
canonical simulator.  It is a sanity check, not a replacement for the full
chain replay.
"""
import argparse, json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

from fast_parity import simulate
from trading_engine.level_geometry import build_candidate


def atr(df, n=14):
    h, l, c = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    out = np.zeros(len(df))
    out[1:] = pd.Series(tr).rolling(n, min_periods=1).mean().to_numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", default=[])
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--out", default="probe_out/coverage_scan.json")
    ap.add_argument("--regime", default="RANGE")
    args = ap.parse_args()
    df = pd.read_csv("probe_data/q4_2026/XAUUSD_15min.csv")
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df["atr"] = atr(df)
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    days = args.days or sorted({str(d)[:10] for d in df["datetime"]})
    H, L, C = (df[x].to_numpy(float) for x in ("high", "low", "close"))
    rows, seen = [], set()
    for i in range(30, len(df) - 1, max(1, args.step)):
        day = str(df["datetime"].iloc[i])[:10]
        if day not in days:
            continue
        reg = args.regime
        if reg.upper() == "AUTO":
            _c = float(df["close"].iloc[i])
            _e20 = float(df["ema20"].iloc[i])
            _e50 = float(df["ema50"].iloc[i])
            reg = ("TRENDING_UP" if _c > _e50 and _e20 > _e50 else
                   "TRENDING_DOWN" if _c < _e50 and _e20 < _e50 else "RANGE")
        tr = build_candidate(df, i, reg, "")
        if not tr:
            continue
        key = (day, tr["direction"], round(float(tr["entry_price"]), 1),
               round(float(tr["stop_loss"]), 1), round(float(tr["take_profit"]), 1))
        if key in seen:
            continue
        seen.add(key)
        r = simulate(i, tr["direction"], float(tr["entry_price"]),
                     float(tr["stop_loss"]), float(tr["take_profit"]),
                     H, L, C, ledger_window=96, kind="LIMIT")
        rows.append({"day": day, "bar_idx": int(i),
                     "bar_time": str(df["datetime"].iloc[i]),
                     "direction": tr["direction"],
                     "entry": tr["entry_price"], "sl": tr["stop_loss"],
                     "tp": tr["take_profit"], "outcome": r.get("outcome"),
                     "pnl": r.get("pnl"), "reason": r.get("reason"),
                     "dist": tr.get("level_dist_atr"),
                     "age": tr.get("level_age"),
                     "width": tr.get("level_width_atr"),
                     "conf": tr.get("level_confluence"),
                     "rr": tr.get("structural_rr")})
    stats = defaultdict(lambda: Counter())
    for r in rows:
        s = stats[r["day"]]
        s["signals"] += 1
        s[r["outcome"] or "UNKNOWN"] += 1
        if r["pnl"] is not None:
            s["pnl"] += float(r["pnl"])
    out = {"rows": rows,
           "by_day": {d: dict(c) for d, c in sorted(stats.items())},
           "total": dict(Counter(r["outcome"] or "UNKNOWN" for r in rows)),
           "days": len(days)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"total": out["total"], "by_day": out["by_day"],
                      "days": len(days)}, indent=2))


if __name__ == "__main__":
    main()