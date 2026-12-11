"""Calibrate round-2b gates: mean20, run counts, cpos for loss + winner bars."""
import warnings; warnings.filterwarnings('ignore')
import os; os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
import sys; sys.stdout.reconfigure(encoding='utf-8')
import polars as pl
import pandas as pd

df = pl.read_csv("cache/sep9_15m.csv", separator=";").to_pandas()
df.columns = [c.lower() for c in df.columns]
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)
TARGET = pd.Timestamp('2026-09-09')
sub = df[(df['datetime'] >= TARGET - pd.Timedelta(days=3)) &
         (df['datetime'] < TARGET + pd.Timedelta(days=1))].reset_index(drop=True)

BARS = [(303, "LONG", 4377.15), (369, "SHORT", 4395.10), (375, "SHORT", 4402.13),
        (304, "LONG", 4373.40), (320, "SHORT", 4406.51), (356, "LONG", 4414.34),
        (376, "SHORT", 4403.69)]

for bar, d, e in BARS:
    o = float(sub['open'].iloc[bar]); c = float(sub['close'].iloc[bar])
    h = float(sub['high'].iloc[bar]); l = float(sub['low'].iloc[bar])
    rng = h - l; cpos = (c - l) / max(rng, 1e-9)
    w0 = max(0, bar - 19)
    mean20 = sum(float(sub['high'].iloc[j]) - float(sub['low'].iloc[j]) for j in range(w0, bar)) / max(1, bar - w0)
    mean5 = sum(float(sub['high'].iloc[j]) - float(sub['low'].iloc[j]) for j in range(bar-4, bar+1)) / 5
    sgn = 1.0 if d == "LONG" else -1.0
    ran = sum(1 for j in range(max(0, bar-5), bar+1)
              if (float(sub['close'].iloc[j]) - float(sub['open'].iloc[j]))*sgn > 0)
    # expansion bar within last 4 bars (excluding trigger)
    exp4 = any((float(sub['high'].iloc[j]) - float(sub['low'].iloc[j])) >= 1.3*mean20
               for j in range(max(0, bar-4), bar))
    ext = max(float(sub['high'].iloc[j]) for j in range(bar-3, bar)) if d == "LONG" \
        else min(float(sub['low'].iloc[j]) for j in range(bar-3, bar))
    far = abs(e - ext) > 1.2*max(rng, 1e-9)
    print(f"bar {bar:3d} {d:5s} rng={rng:5.2f} cpos={cpos:.2f} mean20={mean20:5.2f} "
          f"mean5={mean5:4.2f} m5/m20={mean5/mean20:.2f} ran={ran} exp4={exp4} far={far}")
