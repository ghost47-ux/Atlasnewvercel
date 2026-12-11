"""BOUNCE BENCHMARK — Sep 18, 2026 (honest count, demo-method).

Same method as atlassignals-demo-bot/_count_5r_bounces.py:
  * pivot extreme (swing low/high) confirmed at bar j (j-1, j, j+1) —
    knowable ONLY at j+1's close: no lookahead in any real-time use,
  * ENTRY = reclaim close (bar after extreme),
  * SL = beyond extreme by 0.5 ATR buffer (structural),
  * MAE/MFE over horizon measured ONLY from bars AFTER entry,
  * a bounce that hits -1R (SL) before MFE is DIED — not counted,
  * dedup: one bounce per 8 bars per side.

Same-day replay honesty note: this measures what WAS available, i.e. what a
trader watching with perfect pivot reads could have taken. It does NOT
re-derive the engine's decisions at each cycle — that's the coverage table's
job (which path claimed what, and why not).
"""
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DATA = {
    "15M": "cache/sep18_15m.csv",
    "1H":  "cache/sep18_1h.csv",
    "5M":  "cache/sep18_5m.csv",
}
DAY = "2026-09-18"
HORIZON = {"15M": 24, "1H": 24, "5M": 48}


def load(tf):
    df = pd.read_csv(DATA[tf])
    df.columns = [c.lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df.sort_values("datetime").reset_index(drop=True)


def atr(df, i, n=14):
    h, l, c = df["high"], df["low"], df["close"]
    tr = np.maximum(h - l, np.maximum(abs(h - c.shift(1)), abs(l - c.shift(1))))
    return float(tr.iloc[max(0, i - n):i + 1].mean())


def scan_day(df, day, tf):
    out = []
    idx = [i for i in range(len(df)) if str(df["datetime"].iloc[i])[:10] == day]
    if not idx:
        return out
    start, end = idx[0], idx[-1]
    last_i = min(len(df) - 2, end + HORIZON[tf])
    used = []
    for i in range(max(20, start), min(last_i, len(df) - 1) - HORIZON[tf]):
        a = atr(df, i)
        if a <= 0:
            continue
        lo = df["low"].to_numpy(float)
        hi = df["high"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        for side in ("LONG", "SHORT"):
            piv = None
            j = i
            if side == "LONG":
                if lo[j] <= lo[j - 1] and lo[j] <= lo[j + 1]:
                    piv = j
            else:
                if hi[j] >= hi[j - 1] and hi[j] >= hi[j + 1]:
                    piv = j
            if piv is None:
                continue
            if any(u[0] == side and abs(u[1] - i) < 8 for u in used):
                continue
            ext = lo[piv] if side == "LONG" else hi[piv]
            buf = 0.5 * a
            sl = ext - buf if side == "LONG" else ext + buf
            entry = cl[piv + 1] if piv + 1 <= i else cl[i]
            risk = abs(entry - sl)
            if risk < 0.2 * a:
                continue
            m = min(len(df) - 1, piv + 1 + HORIZON[tf])
            seg_h = hi[piv + 2:m + 1]
            seg_l = lo[piv + 2:m + 1]
            if len(seg_h) == 0:
                continue
            mae_first = 0.0
            died = False
            mfe = 0.0
            for k in range(len(seg_h)):
                if side == "LONG":
                    adv = entry - seg_l[k]
                    fav = seg_h[k] - entry
                else:
                    adv = seg_h[k] - entry
                    fav = entry - seg_l[k]
                mae_first = max(mae_first, adv)
                if mae_first >= risk:
                    died = True
                    break
                mfe = max(mfe, fav)
            if died or mfe <= 0:
                continue
            used.append((side, i))
            out.append(dict(
                time=str(df["datetime"].iloc[piv]), side=side,
                entry=round(entry, 2), sl=round(sl, 2),
                risk=round(risk, 2), mfe=round(mfe, 2),
                r=round(mfe / risk, 2)))
    return out


print("=" * 78)
print(f"BOUNCE BENCHMARK — {DAY} (honest count, demo-method)")
print("=" * 78)
results = {}
for tf in ("15M", "1H", "5M"):
    df = load(tf)
    b = scan_day(df, DAY, tf)
    results[tf] = b
    n5 = [x for x in b if x["r"] >= 5]
    n3 = [x for x in b if 3 <= x["r"] < 5]
    print(f"\n--- {tf}: {len(b)} live bounces (SL not hit first) | >=5R: {len(n5)} | 3-5R: {len(n3)} ---")
    for x in sorted(b, key=lambda t: -t["r"]):
        flag = "5R+" if x["r"] >= 5 else ("3R+" if x["r"] >= 3 else "   ")
        print(f"  {flag} {x['time'][11:16]} {x['side']:5s} "
              f"entry={x['entry']:8.2f} risk={x['risk']:5.2f} "
              f"MFE={x['mfe']:6.2f}  R={x['r']:5.2f}")
