"""Check if A/V sweep throws exception in select_daily_trade."""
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
from trading_engine.state_memory import MarketMemory
from trading_engine.opportunity import select_daily_trade
from trading_engine import utils as U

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

mem = MarketMemory()

# Test on bar 320 (non-CRT, A/V candidate found)
bar_idx = 320
print(f'Testing bar {bar_idx} (non-CRT):')
day_records = [dict(bar_idx=j, bar_time=df['datetime'].iloc[j],
                    main_regime=str(df['main_regime'].iloc[j]),
                    sub_classifier=str(df['sub_classifier'].iloc[j]),
                    regime_score=float(df['regime_score'].iloc[j]),
                    session_label=str(df.get('session_label', pd.Series(['default']*len(df))).iloc[j]))
               for j in session_idxs]

htf_val = float(hs.iloc[bar_idx])

# Manually trace the A/V sweep path
atr_val = float(U.safe_get(df, "atr", bar_idx, 1.0)) or 1.0
print(f'  atr={atr_val:.2f}, htf_slope={htf_val:.3f}')

from trading_engine.av_sweep import update_av_sweep
try:
    av_cands = update_av_sweep(df, bar_idx, atr_val, registry=reg,
                               memory=mem, htf_slope_pct=htf_val)
    print(f'  A/V candidates: {len(av_cands)}')
    for c in av_cands:
        print(f'    {c["direction"]} @ {c["entry_price"]:.2f} RR={c["rr"]:.2f}')
except Exception as e:
    print(f'  A/V sweep ERROR: {e}')
    import traceback
    traceback.print_exc()

# Now run select_daily_trade on this bar
print(f'\n  Running select_daily_trade on bar {bar_idx}...')
try:
    trade = select_daily_trade(
        day_records=day_records, df=df, htf_slope_pct=htf_val,
        analysis_bar_idx=bar_idx, memory=mem, registry=reg)
    if trade:
        print(f'  Trade: {trade["direction"]} @ {trade["entry_price"]:.2f} path={trade.get("setup_path","?")}')
    else:
        print(f'  No trade returned')
except Exception as e:
    print(f'  select_daily_trade ERROR: {e}')
    import traceback
    traceback.print_exc()
