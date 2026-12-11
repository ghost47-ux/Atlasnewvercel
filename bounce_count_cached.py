"""bounce_count_cached.py — research tool only.

Runs the same honest bounce-count method as `_count_5r_bounces_ORIG_sep18.py`
(pivot extreme -> reclaim-close entry -> 0.5 ATR structural buffer -> MFE until
SL is hit first), but on the cached CSVs we actually have, so we can see how
many >=1R / >=3R / >=5R opportunities each day offered the market.

This is a COVERAGE measurement.  Its logic is NOT to be replicated into the
engine.

Usage: python3 bounce_count_cached.py
"""
from __future__ import annotations

import glob
import numpy as np
import pandas as pd

CORPORA = {
    "recent(Nov)": "cache/recent/XAUUSD_15min.csv",
    "sept": "cache/sept/XAUUSD_15min.csv",
    "unseen_oct": "cache/unseen_oct/XAUUSD_15min.csv",
}
HORIZON = 24          # 6h on 15M
DEDUP = 8


def atr(df, i, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1))))
    return float(tr.iloc[max(0, i - n):i + 1].mean())


def scan(df):
    lo = df["low"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    days = sorted({str(x)[:10] for x in df["datetime"]})
    per_day = {d: [] for d in days}
    used = []
    n = len(df)
    for i in range(20, n - 1 - HORIZON):
        a = atr(df, i)
        if a <= 0:
            continue
        for side in ("LONG", "SHORT"):
            j = i
            piv = (lo[j] <= lo[j - 1] and lo[j] <= lo[j + 1]) if side == "LONG" \
                else (hi[j] >= hi[j - 1] and hi[j] >= hi[j + 1])
            if not piv:
                continue
            if any(u[0] == side and abs(u[1] - i) < DEDUP for u in used):
                continue
            ext = lo[j] if side == "LONG" else hi[j]
            sl = ext - 0.5 * a if side == "LONG" else ext + 0.5 * a
            entry = cl[j + 1]
            risk = abs(entry - sl)
            if risk < 0.2 * a:
                continue
            m = min(n - 1, j + 1 + HORIZON)
            mae = 0.0
            mfe = 0.0
            died = False
            for k in range(j + 2, m + 1):
                if side == "LONG":
                    adv, fav = entry - lo[k], hi[k] - entry
                else:
                    adv, fav = hi[k] - entry, entry - lo[k]
                mae = max(mae, adv)
                if mae >= risk:
                    died = True
                    break
                mfe = max(mfe, fav)
            if died or mfe <= 0:
                continue
            used.append((side, i))
            day = str(df["datetime"].iloc[j])[:10]
            per_day.setdefault(day, []).append((side, mfe / risk))
    return per_day


def main():
    tot = 0
    for label, path in CORPORA.items():
        try:
            df = pd.read_csv(path)
        except OSError:
            print(f"{label}: missing {path}")
            continue
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.sort_values("datetime").reset_index(drop=True)
        per = scan(df)
        print(f"\n=== {label}  ({path})")
        print(f"{'day':12s} {'bounces':>8s} {'>=1R':>6s} {'>=3R':>6s} {'>=5R':>6s}")
        for d in sorted(per):
            v = per[d]
            if not v:
                continue
            n1 = sum(1 for _, r in v if r >= 1)
            n3 = sum(1 for _, r in v if r >= 3)
            n5 = sum(1 for _, r in v if r >= 5)
            tot += n1
            print(f"{d:12s} {len(v):8d} {n1:6d} {n3:6d} {n5:6d}")
    print(f"\ntotal >=1R bounce opportunities across cached days: {tot}")


if __name__ == "__main__":
    main()
