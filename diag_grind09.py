"""Diagnose FIX F grind conditions at Sep 18 09:00 (bar 228)."""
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
import numpy as np
import trading_engine.av_sweep as avs

df, _ = load_context("2026-09-18", "2026-09-18")
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

bar = None
for i in range(len(df)):
    if str(df["datetime"].iloc[i])[11:16] == "09:00" and df["datetime"].iloc[i].date() == pd.Timestamp("2026-09-18").date():
        bar = i
if bar is None:
    print("bar not found")
    raise SystemExit

atr = float(df["atr"].iloc[bar])
print(f"bar={bar} atr={atr:.3f}")

o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
l = df["low"].to_numpy(float);  c = df["close"].to_numpy(float)

# Window diagnostics for 6..16 bars
for w in (10, 11, 12, 13, 14):
    gi = bar - w
    glo = float(np.min(l[gi:bar+1]))
    ghi = float(np.max(h[gi:bar+1]))
    span = ghi - glo
    gnet = c[bar] - c[gi]
    cpos = (c[bar] - glo) / max(span, 1e-9)
    print(f"w={w:2d} span={span/atr:.2f}xa net={gnet/atr:+.2f}xa cpos={cpos:.2f} "
          f"ghi={ghi:.2f} hi={h[bar]:.2f} made_new_hi={ghi > h[bar]}")

print("\nLast 14 bars:")
for j in range(bar - 13, bar + 1):
    t = str(df["datetime"].iloc[j])[11:16]
    print(f"  {t} O={o[j]:.2f} H={h[j]:.2f} L={l[j]:.2f} C={c[j]:.2f} "
          f"cpos={(c[j]-l[j])/max(h[j]-l[j],1e-9):.2f} rng={(h[j]-l[j])/atr:.2f}xa")

out = avs.detect_half_leg_climax(df, bar, atr)
print(f"\ndetector result: {out}")
