"""Grind-family discriminator: for each v3 AV/climax trade, where was the
12-bar window extreme relative to the decision bar? Winners vs losers."""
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

df, _ = load_context("2026-09-18", "2026-09-18")
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
l = df["low"].to_numpy(float);  c = df["close"].to_numpy(float)

def bar_at(hhmm):
    for i in range(len(df)):
        if str(df["datetime"].iloc[i])[11:16] == hhmm and str(df["datetime"].iloc[i])[:10] == "2026-09-18":
            return i
    return None

# (time, dir, result)
TRADES = [
    ("00:45", "SHORT", -5.72), ("03:00", "LONG", -5.23), ("05:00", "SHORT", -4.23),
    ("06:45", "SHORT", +19.16), ("09:00", "SHORT", +6.56), ("11:45", "LONG", -10.47),
    ("13:15", "LONG", -5.05), ("17:00", "SHORT", -5.80), ("18:00", "SHORT", +15.06),
    ("09:45", "LONG", -7.10),
]

print(f"{'time':>6} {'dir':>5} {'pnl':>7} | {'g_hi':>8} {'hiBar':>5} {'hi_':>8} {'left':>4} | "
      f"{'g_lo':>8} {'loBar':>5} {'lo_':>8} {'left':>4} | {'gSpan':>5} {'gNet':>5} | {'sesHi_d':>7} {'sesLo_d':>7} {'dayHi_d':>7}")
for hhmm, d, pnl in TRADES:
    i = bar_at(hhmm)
    if i is None:
        continue
    atr = float(df["atr"].iloc[i])
    gi = i - 12
    g_hi = float(np.max(h[gi:i+1])); g_lo = float(np.min(l[gi:i+1]))
    hi_bar = gi + int(np.argmax(h[gi:i+1]))
    lo_bar = gi + int(np.argmin(l[gi:i+1]))
    hi_, lo_ = h[i], l[i]
    hi_left = i - hi_bar          # bars since window high (0 = current bar)
    lo_left = i - lo_bar
    g_span = (g_hi - g_lo) / atr; g_net = (c[i] - c[gi]) / atr
    # session (00:00 onward) and full 96-bar extremes
    day_start = bar_at("00:00")
    ses_hi = float(np.max(h[day_start:i+1])); ses_lo = float(np.min(l[day_start:i+1]))
    w96_hi = float(np.max(h[max(0, i-95):i+1])); w96_lo = float(np.min(l[max(0, i-95):i+1]))
    e = float(df["close"].iloc[i])
    print(f"{hhmm:>6} {d:>5} {pnl:>+7.2f} | {g_hi:8.2f} {hi_bar-i:+5d} {hi_:8.2f} {hi_left:4d} | "
          f"{g_lo:8.2f} {lo_bar-i:+5d} {lo_:8.2f} {lo_left:4d} | {g_span:5.2f} {g_net:+5.2f} | "
          f"{(ses_hi-e)/atr:7.2f} {(e-ses_lo)/atr:7.2f} {(w96_hi-e)/atr:7.2f}")
