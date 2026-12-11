"""Diagnostic for CRT bar 357 — trace HTF re-check logic."""
import warnings
warnings.filterwarnings('ignore')
import sys, time
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
import pandas as pd, numpy as np

from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
start, end = '2026-05-10', '2026-05-14'

df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
df = df[(df['datetime'] >= start) & (df['datetime'] < end)].copy().reset_index(drop=True)

df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
df_4h = df_4h[(df_4h['datetime'] >= start) & (df_4h['datetime'] < end)].copy().reset_index(drop=True)

df_1h = None
for f in ['attached_assets/cache/XAU_USD_1h_2024-01-01_2026-5-31.csv']:
    try:
        tmp = pd.read_csv(f, parse_dates=['datetime'])
        tmp = tmp[(tmp['datetime'] >= start) & (tmp['datetime'] < end)].copy().reset_index(drop=True)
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
tf_p = mtf.preprocess({
    "4H": df_4h,
    "1H": df_1h.copy() if df_1h is not None else df_4h,
    "15M": df,
    "5M": pd.DataFrame(),
})
df = mtf.align_to_primary(df, tf_p)

from trading_engine.backtest import _compute_htf_slope
htf_slope = _compute_htf_slope(df, df_1h if df_1h is not None else df_4h)

from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry
reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df = build_enhancement(df, df_4h, None, htf_slope, registry=reg)

# Check key columns at bar 357
i = 357
print(f"=== CRT Diagnostics at bar {i} ===")
print(f"  crt_active: {df['crt_active'].iloc[i]}")
print(f"  crt_state: {df.get('crt_state', pd.Series(['?'])).iloc[i]}")
print(f"  crt_dir: {df.get('crt_dir', pd.Series([0.0])).iloc[i]}")
print(f"  crt_session_htf: {df.get('crt_session_htf', pd.Series([float('nan')])).iloc[i]}")
print(f"  htf_slope (current): {htf_slope.iloc[i]}")
print(f"  crt_origin_bar: {df.get('crt_origin_bar', pd.Series([0.0])).iloc[i]}")
print(f"  crt_bars_active: {df.get('crt_bars_active', pd.Series([0.0])).iloc[i]}")

if 'crt_session_htf' in df.columns:
    shtf = df['crt_session_htf'].iloc[i]
    cur = htf_slope.iloc[i]
    shift = cur - shtf if not pd.isna(shtf) else 0.0
    print(f"  HTF shift: {cur:.4f} - {shtf:.4f} = {shift:.4f}")
    print(f"  Would gate fire (shift < -0.08)? {shift < -0.08}")
    print(f"  Would flip (abs >= 0.20)? {abs(shift) >= 0.20}")
    print(f"  Current candle bearish? {float(df['close'].iloc[i]) < float(df['open'].iloc[i])}")

# Check what happens in baseline path
close = float(df['close'].iloc[i])
open_ = float(df['open'].iloc[i])
print(f"\n  close={close:.2f} open={open_:.2f} bearish={close < open_}")

# Check ALL bars with crt_active
print(f"\n=== CRT active bars ===")
crt_bars = df.index[df.get('crt_active', pd.Series([False]*len(df))).fillna(False)].tolist()
for b in crt_bars[:15]:
    sh = df.get('crt_session_htf', pd.Series([float('nan')])).iloc[b]
    slope = htf_slope.iloc[b]
    shift = slope - sh if not pd.isna(sh) else 0
    d = 'LONG' if float(df.get('crt_dir', pd.Series([0.0])).iloc[b]) > 0 else 'SHORT'
    print(f"  Bar {b}: crt_dir={d} slope={slope:.4f} session_htf={sh:.4f} shift={shift:.4f} state={df.get('crt_state', pd.Series(['?'])).iloc[b]}")

# Check baseline candidates at bar 357
print(f"\n=== Baseline scoring at bar 357 ===")
from trading_engine.scoring import DynamicOpportunityScorer
from trading_engine.zone_engine import ZoneEngine
ze = ZoneEngine(reg)
scorer = DynamicOpportunityScorer(df, sub_classifier='BALANCED_ROTATION',
                                  htf_slope_pct=float(htf_slope.iloc[i]),
                                  main_regime='RANGING', zone_engine=ze)
res = scorer.update(357)
print(f"  score_long={res['score_long']:.4f} score_short={res['score_short']:.4f}")
print(f"  direction={res['direction']} score={res['score']:.4f}")

# Get the detail
candidates = scorer.get_top_candidates(5)
for c in candidates:
    sc, d, idx, det = c
    print(f"  Bar {idx}: dir={d} score={sc:.4f}")
    for k in ['structure_long', 'structure_short', 'rejection_long', 'rejection_short',
              'momentum_long', 'momentum_short', 'long_penalty', 'short_penalty']:
        if k in det:
            print(f"    {k}: {det[k]:.4f}")
