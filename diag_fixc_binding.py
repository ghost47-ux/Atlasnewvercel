"""Diagnose FIX C binding: why did 12:45 (#243) and 14:00 (#248) keep v2 geometry?
Prints the gate-relevant columns at those bars."""
import warnings
warnings.filterwarnings("ignore")
import os
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
import sys
sys.stdout.reconfigure(encoding="utf-8")

import trading_engine.config as C
C.DATA_FILE_15MIN = "cache/sep18_15m.csv"
C.DATA_FILE_1H    = "cache/sep18_1h.csv"
C.DATA_FILE_4H    = "cache/sep18_4h.csv"
C.DATA_FILE_5MIN  = "cache/sep18_5m.csv"

from run_parity import load_context
import pandas as pd

df, _ = load_context("2026-09-18", "2026-09-18")
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

cols = ["htf4_bull", "lr_slope_pct", "htf_slope_pct_rank", "narrative"]
cols = [c for c in cols if c in df.columns]

for hhmm in ("12:30", "12:45", "14:00", "17:00", "09:45", "11:45"):
    bar = None
    for i in range(len(df)):
        if str(df["datetime"].iloc[i])[11:16] == hhmm:
            bar = i
    if bar is None:
        print(f"{hhmm}: bar not found")
        continue
    vals = {c: df[c].iloc[bar] for c in cols}
    print(f"{hhmm} bar={bar}: " + "  ".join(
        f"{c}={v!r}" for c, v in vals.items()))

print("\nhtf4_bull column dtype:", df["htf4_bull"].dtype if "htf4_bull" in df.columns else "MISSING")
if "htf4_bull" in df.columns:
    print("htf4_bull NaN count:", int(df["htf4_bull"].isna().sum()), "/", len(df))
    print("htf4_bull value counts:")
    print(df["htf4_bull"].value_counts(dropna=False).head(8))
