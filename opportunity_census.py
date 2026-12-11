"""opportunity_census.py — research tool only.

The bounce counter measures ONE family of opportunity: a pivot reversal
(swing extreme -> reclaim -> bounce).  It does not measure the other, larger
family: clean directional DISPLACEMENT (a leg that extends with low overlap and
shallow pullbacks).  A trader capitalises on both.

This census counts, per day, both families from the cached 15M tape:

  REVERSAL BOUNCE — as the bounce tool: pivot extreme, reclaim-close entry,
      0.5 ATR structural buffer, MFE until the SL is hit first.
  DISPLACEMENT LEG — a directional run of >= `LEG_ATR` net ATR within
      `LEG_BARS` bars whose efficiency (net travel / gross travel) is
      >= `EFF_MIN`, and whose deepest counter-retrace along the way is
      <= `RETRACE_MAX` of the leg.  Entry at the leg's continuation point
      (the close of the bar where the run qualifies), stop 0.5 ATR behind the
      last internal pullback low/high, target = extended by the run; measured
      as the further travel available (MFE) until the stop is hit.

Research only.  Its logic is NOT replicated into the engine.

Usage: python3 opportunity_census.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CORPORA = {
    "recent(Nov)": "cache/recent/XAUUSD_15min.csv",
    "sept": "cache/sept/XAUUSD_15min.csv",
    "unseen_oct": "cache/unseen_oct/XAUUSD_15min.csv",
}
LEG_ATR = 2.0        # a leg is real travel, not noise
LEG_BARS = 8         # ...over a working window
EFF_MIN = 0.45       # net / gross -- directional, not chopping
RETRACE_MAX = 0.55   # deepest counter-move allowed inside the leg
DEDUP = 10
HORIZON = 16


def atr_arr(df, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1))))
    return tr.rolling(n, min_periods=3).mean().to_numpy(float)


def scan(df):
    a = atr_arr(df)
    o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float); c = df["close"].to_numpy(float)
    days = sorted({str(x)[:10] for x in df["datetime"]})
    out = {d: {"legs": 0, "leg_r": [], "bounce": 0, "bounce_r": []} for d in days}
    last_leg = -99
    n = len(df)
    for i in range(20, n - 1 - HORIZON):
        at = a[i]
        if not np.isfinite(at) or at <= 0:
            continue
        # ── displacement leg ending at i ──────────────────────────────────
        j0 = i - LEG_BARS
        if j0 >= 0 and (i - last_leg) >= DEDUP:
            seg = c[j0:i + 1]
            net = seg[-1] - seg[0]
            gross = float(np.abs(np.diff(seg)).sum())
            eff = abs(net) / gross if gross > 0 else 0.0
            if abs(net) >= LEG_ATR * at and eff >= EFF_MIN:
                side = "LONG" if net > 0 else "SHORT"
                # deepest COUNTER-retrace inside the leg: for a LONG, the
                # largest drop from the running high so far; for a SHORT, the
                # largest rally from the running low so far.
                deepest = 0.0
                if side == "LONG":
                    run_hi = h[j0]
                    for k in range(j0, i + 1):
                        run_hi = max(run_hi, h[k])
                        deepest = max(deepest, run_hi - l[k])
                    sl = run_lo_ = l[j0:i + 1].min() - 0.5 * at
                else:
                    run_lo = l[j0]
                    for k in range(j0, i + 1):
                        run_lo = min(run_lo, l[k])
                        deepest = max(deepest, h[k] - run_lo)
                    sl = h[j0:i + 1].max() + 0.5 * at
                retr = deepest / abs(net) if net else 9
                entry = c[i]
                if retr <= RETRACE_MAX:
                    risk = abs(entry - sl)
                    if risk >= 0.2 * at:
                        mae = 0.0; mfe = 0.0; died = False
                        for k in range(i + 1, min(n, i + 1 + HORIZON)):
                            if side == "LONG":
                                adv, fav = entry - l[k], h[k] - entry
                            else:
                                adv, fav = h[k] - entry, entry - l[k]
                            mae = max(mae, adv)
                            if mae >= risk:
                                died = True; break
                            mfe = max(mfe, fav)
                        if not died and mfe > 0:
                            last_leg = i
                            day = str(df["datetime"].iloc[i])[:10]
                            out[day]["legs"] += 1
                            out[day]["leg_r"].append(mfe / risk)
        # ── reversal bounce (same method as the bounce tool) ──────────────
        for side in ("LONG", "SHORT"):
            piv = (l[i] <= l[i - 1] and l[i] <= l[i + 1]) if side == "LONG" \
                else (h[i] >= h[i - 1] and h[i] >= h[i + 1])
            if not piv:
                continue
            ext = l[i] if side == "LONG" else h[i]
            sl = ext - 0.5 * at if side == "LONG" else ext + 0.5 * at
            entry = c[i + 1]
            risk = abs(entry - sl)
            if risk < 0.2 * at:
                continue
            mae = 0.0; mfe = 0.0; died = False
            for k in range(i + 2, min(n, i + 1 + HORIZON)):
                if side == "LONG":
                    adv, fav = entry - l[k], h[k] - entry
                else:
                    adv, fav = h[k] - entry, entry - l[k]
                mae = max(mae, adv)
                if mae >= risk:
                    died = True; break
                mfe = max(mfe, fav)
            if died or mfe <= 0:
                continue
            day = str(df["datetime"].iloc[i])[:10]
            out[day]["bounce"] += 1
            out[day]["bounce_r"].append(mfe / risk)
    return out


def main():
    tot_l = tot_b = 0
    for label, path in CORPORA.items():
        try:
            df = pd.read_csv(path)
        except OSError:
            print(f"{label}: missing {path}")
            continue
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        df = df.sort_values("datetime").reset_index(drop=True)
        out = scan(df)
        print(f"\n=== {label}")
        print(f"{'day':12s} {'legs':>5s} {'leg>=1R':>8s} {'bounce':>7s} {'bo>=1R':>7s}")
        for d in sorted(out):
            v = out[d]
            if v["legs"] == 0 and v["bounce"] == 0:
                continue
            l1 = sum(1 for r in v["leg_r"] if r >= 1)
            b1 = sum(1 for r in v["bounce_r"] if r >= 1)
            tot_l += l1; tot_b += b1
            print(f"{d:12s} {v['legs']:5d} {l1:8d} {v['bounce']:7d} {b1:7d}")
    print(f"\n>=1R opportunities across cached days: displacement legs {tot_l}, "
          f"reversal bounces {tot_b}, TOTAL {tot_l + tot_b}")


if __name__ == "__main__":
    main()
