"""Replicate FIX I2 at CRT loss bar 347."""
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

i = 347
direction = "LONG"
cA = float(sub['close'].iloc[i]); lA = float(sub['low'].iloc[i]); hA = float(sub['high'].iloc[i])
cB = float(sub['close'].iloc[i-1]); lB = float(sub['low'].iloc[i-1])
rngA = max(hA - lA, 1e-9); rngB = max(float(sub['high'].iloc[i-1]) - lB, 1e-9)
cposA = (cA - lA) / rngA; cposB = (cB - lB) / rngB
print(f"bar {i}: cpos={cposA:.3f}  bar {i-1}: cpos={cposB:.3f}")
shut = direction == "LONG" and cposA <= 0.15 and cposB <= 0.15
print(f"shut_against = {shut}")
w0 = max(0, i - 16)
hi16 = max(float(sub['high'].iloc[j]) for j in range(w0, i+1))
lo16 = min(float(sub['low'].iloc[j]) for j in range(w0, i+1))
band = hi16 - lo16
pos = (cA - lo16) / band
print(f"hi16={hi16:.2f} lo16={lo16:.2f} band={band:.2f} pos_in_band={pos:.3f} at_wall(>=0.75)={pos >= 0.75}")
print(f"\n=> I2 condition would {'TRIGGER' if shut and pos >= 0.75 else 'NOT trigger'}")
