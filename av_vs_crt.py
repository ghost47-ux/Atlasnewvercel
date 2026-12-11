"""Check CRT vs A/V sweep coverage on Dec 11."""
import warnings; warnings.filterwarnings('ignore')
import sys, time; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, '.')
import pandas as pd, numpy as np

TARGET_DAY = '2025-12-11'
from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
start_dt = pd.Timestamp(TARGET_DAY) - pd.Timedelta(days=3)
end_dt   = pd.Timestamp(TARGET_DAY) + pd.Timedelta(days=1)

df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
if df['datetime'].dt.tz is not None: df['datetime'] = df['datetime'].dt.tz_localize(None)
df = df[(df['datetime'] >= start_dt) & (df['datetime'] < end_dt)].copy().reset_index(drop=True)
df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
if df_4h['datetime'].dt.tz is not None: df_4h['datetime'] = df_4h['datetime'].dt.tz_localize(None)
df_4h = df_4h[(df_4h['datetime'] >= start_dt - pd.Timedelta(days=10)) & (df_4h['datetime'] < end_dt)].copy().reset_index(drop=True)

from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
from trading_engine.mtf import MultiTimeframeEngine
from trading_engine.backtest import _compute_htf_slope
from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry

df = build_perception(df); df = build_regime(df)
mtf = MultiTimeframeEngine()
tf_p = mtf.preprocess({"4H": df_4h, "1H": df_4h, "15M": df, "5M": pd.DataFrame()})
df = mtf.align_to_primary(df, tf_p)
hs = _compute_htf_slope(df, df_4h)
reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df = build_enhancement(df, df_4h, None, hs, registry=reg)

target_date = pd.Timestamp(TARGET_DAY).date()
day_mask = df['datetime'].dt.date == target_date
day_idxs = df.index[day_mask].tolist()
session_idxs = [i for i in day_idxs if 6 <= df['datetime'].iloc[i].hour < 20]

print(f'Session bars: {len(session_idxs)}')
print(f'CRT active bars: {df.loc[session_idxs, "crt_active"].sum() if "crt_active" in df.columns else "N/A"}')
print(f'CRT event bars: {df.loc[session_idxs, "crt_event"].sum() if "crt_event" in df.columns else "N/A"}')

# Check which bars have CRT active
crt_bars = []
for bar_idx in session_idxs:
    crt = df['crt_active'].iloc[bar_idx] if 'crt_active' in df.columns else False
    if crt:
        crt_bars.append(bar_idx)

print(f'\nCRT active bars: {crt_bars}')
print(f'Non-CRT bars: {[b for b in session_idxs if b not in crt_bars]}')

# Check A/V sweep on non-CRT bars
from trading_engine.av_sweep import update_av_sweep
from trading_engine.state_memory import MarketMemory

mem = MarketMemory()
for bar_idx in session_idxs:
    crt = df['crt_active'].iloc[bar_idx] if 'crt_active' in df.columns else False
    atr = float(df['atr'].iloc[bar_idx]) if 'atr' in df.columns else 5.0
    htf_val = float(hs.iloc[bar_idx])
    
    av_cands = update_av_sweep(df, bar_idx, atr, registry=reg, memory=mem, htf_slope_pct=htf_val)
    
    status = "CRT" if crt else "no-CRT"
    if av_cands:
        print(f'  Bar {bar_idx} [{status}]: A/V candidates={len(av_cands)} best_RR={max(c["rr"] for c in av_cands):.2f}')
    elif bar_idx in session_idxs[::5]:  # show every 5th bar
        print(f'  Bar {bar_idx} [{status}]: no A/V candidates')
