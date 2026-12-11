"""Debug CRT structural look-left TP selection."""
import warnings
warnings.filterwarnings('ignore')
import sys, time
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
import pandas as pd, numpy as np

t0 = time.time()
TARGET_DAY = '2025-12-11'

from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
start_dt = pd.Timestamp(TARGET_DAY) - pd.Timedelta(days=3)
end_dt   = pd.Timestamp(TARGET_DAY) + pd.Timedelta(days=1)

df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
if df['datetime'].dt.tz is not None:
    df['datetime'] = df['datetime'].dt.tz_localize(None)
df = df[(df['datetime'] >= start_dt) & (df['datetime'] < end_dt)].copy().reset_index(drop=True)

df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
if df_4h['datetime'].dt.tz is not None:
    df_4h['datetime'] = df_4h['datetime'].dt.tz_localize(None)
df_4h = df_4h[(df_4h['datetime'] >= start_dt - pd.Timedelta(days=10)) & (df_4h['datetime'] < end_dt)].copy().reset_index(drop=True)

df_1h = None
for f in ['attached_assets/cache/XAU_USD_1h_2024-01-01_2026-5-31.csv']:
    try:
        tmp = pd.read_csv(f, parse_dates=['datetime'])
        if tmp['datetime'].dt.tz is not None:
            tmp['datetime'] = tmp['datetime'].dt.tz_localize(None)
        tmp = tmp[(tmp['datetime'] >= start_dt - pd.Timedelta(days=10)) & (tmp['datetime'] < end_dt)].copy().reset_index(drop=True)
        if len(tmp) > 0:
            df_1h = tmp
            break
    except:
        pass

from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
df = build_perception(df)
df = build_regime(df)

from trading_engine.mtf import MultiTimeframeEngine
mtf = MultiTimeframeEngine()
tf_p = mtf.preprocess({"4H": df_4h, "1H": df_1h.copy() if df_1h is not None else df_4h, "15M": df, "5M": pd.DataFrame()})
df = mtf.align_to_primary(df, tf_p)

from trading_engine.backtest import _compute_htf_slope
htf_slope = _compute_htf_slope(df, df_1h if df_1h is not None else df_4h)

from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry
reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df = build_enhancement(df, df_4h, None, htf_slope, registry=reg)

print(f'Pipeline ready: {len(df)} bars ({time.time()-t0:.1f}s)')

# Debug at the CRT bars: 321, 323, 335
for bar_idx in [321, 323, 335]:
    print(f'\n=== BAR {bar_idx} ===')
    print(f'  datetime: {df["datetime"].iloc[bar_idx]}')
    print(f'  open={df["open"].iloc[bar_idx]:.2f} close={df["close"].iloc[bar_idx]:.2f} high={df["high"].iloc[bar_idx]:.2f} low={df["low"].iloc[bar_idx]:.2f}')
    
    # Check what CRT columns are set
    for col in ['crt_event', 'crt_state', 'crt_direction', 'crt_sweep_level', 'crt_entry_level', 'crt_range_lo', 'crt_range_hi', 'crt_target']:
        if col in df.columns:
            val = df[col].iloc[bar_idx]
            print(f'  {col}: {val}')
    
    # Check ATR
    if 'atr_14' in df.columns:
        atr = df['atr_14'].iloc[bar_idx]
        print(f'  ATR: {atr:.2f}')
    elif 'atr' in df.columns:
        atr = df['atr'].iloc[bar_idx]
        print(f'  ATR: {atr:.2f}')
    else:
        print('  ATR: NOT FOUND')
        atr = 5.0  # fallback
    
    # Simulate the look-left TP logic
    i = bar_idx
    entry_price = df['crt_entry_level'].iloc[bar_idx] if 'crt_entry_level' in df.columns else None
    if entry_price is None or pd.isna(entry_price):
        print('  No entry price')
        continue
    
    entry_price = float(entry_price)
    direction = 'SHORT'  # All CRT trades are SHORT on this day
    
    print(f'  entry={entry_price:.2f} direction={direction}')
    
    # Look left at last 10 candles
    _lookback = min(10, i)
    _body_bots = []
    for _k in range(max(0, i - _lookback), i):
        _o = float(df["open"].iloc[_k])
        _c = float(df["close"].iloc[_k])
        _body_bot = min(_o, _c)
        _body_top = max(_o, _c)
        if direction == "SHORT":
            if _body_bot < entry_price and _body_bot > entry_price - 2.0 * atr:
                _body_bots.append(_body_bot)
                print(f'    Candidate from bar {_k}: body_bot={_body_bot:.2f} (range: {entry_price - 2.0*atr:.2f} to {entry_price:.2f})')
        else:
            if _body_top > entry_price and _body_top < entry_price + 2.0 * atr:
                _body_bots.append(_body_top)
                print(f'    Candidate from bar {_k}: body_top={_body_top:.2f}')
    
    if _body_bots:
        _cluster_tp = float(np.max(_body_bots)) if direction == 'SHORT' else float(np.min(_body_bots))
        print(f'  LOOK-LEFT TP: {_cluster_tp:.2f} (dist={abs(_cluster_tp - entry_price):.1f}pts)')
    else:
        print(f'  NO LOOK-LEFT TP found! (lookback={_lookback}, atr={atr:.2f})')
        # Show what's available
        print(f'  Available bodies:')
        for _k in range(max(0, i - _lookback), i):
            _o = float(df["open"].iloc[_k])
            _c = float(df["close"].iloc[_k])
            _body_bot = min(_o, _c)
            _body_top = max(_o, _c)
            in_range = entry_price - 2.0 * atr < _body_bot < entry_price
            print(f'    bar {_k}: bot={_body_bot:.2f} top={_body_top:.2f} in_range={in_range}')
