"""Debug why A/V sweep doesn't fire in select_daily_trade."""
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

# Test A/V sweep on non-CRT bars
from trading_engine.av_sweep import update_av_sweep
from trading_engine import utils as U

mem = MarketMemory()
for bar_idx in session_idxs:
    crt = df['crt_active'].iloc[bar_idx] if 'crt_active' in df.columns else False
    if crt:
        continue  # skip CRT bars
    
    atr_val = float(U.safe_get(df, "atr", bar_idx, 1.0)) or 1.0
    htf_val = float(hs.iloc[bar_idx])
    
    try:
        av_cands = update_av_sweep(df, bar_idx, atr_val, registry=reg,
                                   memory=mem, htf_slope_pct=htf_val)
    except Exception as e:
        print(f'Bar {bar_idx}: ERROR: {e}')
        continue
    
    if av_cands:
        for c in av_cands:
            # Check zone-hot
            is_hot = mem.av_zone_hot(c["direction"], c["entry_price"], bar=bar_idx)
            print(f'Bar {bar_idx}: {c["direction"]} @ {c["entry_price"]:.2f} RR={c["rr"]:.2f} zone_hot={is_hot} source={c.get("source","?")}')
    else:
        # Check why no candidates
        from trading_engine.av_sweep import _find_av_levels, _detect_flat_period_av
        av_levels = _find_av_levels(reg, bar_idx)
        flat_cands = _detect_flat_period_av(df, bar_idx, atr_val, registry=reg, htf_slope_pct=htf_val)
        if flat_cands:
            print(f'Bar {bar_idx}: flat_cands={len(flat_cands)} but NOT returned (av_zone_hot?)')
            for fc in flat_cands:
                is_hot = mem.av_zone_hot(fc["direction"], fc["entry_price"], bar=bar_idx)
                print(f'  {fc["direction"]} @ {fc["entry_price"]:.2f} RR={fc["rr"]:.2f} zone_hot={is_hot}')
