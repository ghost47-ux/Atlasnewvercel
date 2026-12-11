"""Fix MSNR TZ warning and investigate CRT no-fire on holdout days."""
import warnings; warnings.filterwarnings('ignore')
import sys, time; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, '.')
import pandas as pd, numpy as np

# ═══════════════════════════════════════════════════════════════════════════
# FIX MSNR TZ WARNING
# ═══════════════════════════════════════════════════════════════════════════
print("=== FIX MSNR TZ WARNING ===")
with open('trading_engine/enhancement.py', 'r', encoding='utf-8') as f:
    code = f.read()

# The issue: classify_narratives uses pd.to_datetime(df["datetime"], utc=True)
# but the datetime is already tz-naive
old = 'hour = pd.to_datetime(df["datetime"], utc=True).dt.hour.to_numpy()'
new = 'hour = df["datetime"].dt.hour.to_numpy()'
if old in code:
    code = code.replace(old, new, 1)
    print('  OK: Fixed MSNR TZ comparison')
else:
    # Try finding the actual pattern
    import re
    m = re.search(r'hour\s*=\s*pd\.to_datetime\(df\["datetime"\].*?\.dt\.hour', code)
    if m:
        print(f'  Found at {m.start()}: {m.group()[:80]}')
        code = code[:m.start()] + 'hour = df["datetime"].dt.hour.to_numpy()' + code[m.end():]
        print('  OK: Fixed MSNR TZ comparison')
    else:
        print('  SKIP: pattern not found')

with open('trading_engine/enhancement.py', 'w', encoding='utf-8') as f:
    f.write(code)

# ═══════════════════════════════════════════════════════════════════════════
# FIX HTF OPEN BIAS 'out' WARNING
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== FIX HTF OPEN BIAS WARNING ===")
with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    opp_code = f.read()

# Find the section with 'out' variable issue
# The warning says "HTF open bias: name 'out' is not defined"
# This is likely in a try/except block where 'out' is referenced but not defined
import re
# Search for patterns where 'out' is used near htf
matches = list(re.finditer(r'\bout\b', opp_code))
for m in matches:
    ctx = opp_code[max(0,m.start()-200):m.start()+200]
    if 'htf' in ctx.lower() or 'bias' in ctx.lower():
        print(f'  Found "out" near HTF at pos {m.start()}')
        print(f'  Context: ...{ctx[max(0,m.start()-50)-max(0,m.start()-200):m.start()-max(0,m.start()-200)+50]}...')
        break

# ═══════════════════════════════════════════════════════════════════════════
# INVESTIGATE CRT NO-FIRE
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n=== CRT NO-FIRE INVESTIGATION ===")

from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
df_full = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
if df_full['datetime'].dt.tz is not None:
    df_full['datetime'] = df_full['datetime'].dt.tz_localize(None)
df_4h_full = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
if df_4h_full['datetime'].dt.tz is not None:
    df_4h_full['datetime'] = df_4h_full['datetime'].dt.tz_localize(None)

from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
from trading_engine.mtf import MultiTimeframeEngine
from trading_engine.backtest import _compute_htf_slope
from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry

for td in ['2025-08-20', '2025-09-03', '2025-09-22']:
    print(f'\n--- {td} ---')
    s = pd.Timestamp(td) - pd.Timedelta(days=3)
    e = pd.Timestamp(td) + pd.Timedelta(days=1)
    df = df_full[(df_full['datetime'] >= s) & (df_full['datetime'] < e)].copy().reset_index(drop=True)
    df_4h = df_4h_full[(df_4h_full['datetime'] >= s - pd.Timedelta(days=10)) & (df_4h_full['datetime'] < e)].copy().reset_index(drop=True)
    if len(df) < 50: print('  Skip'); continue

    df = build_perception(df)
    df = build_regime(df)
    mtf = MultiTimeframeEngine()
    tf_p = mtf.preprocess({"4H": df_4h, "1H": df_4h, "15M": df, "5M": pd.DataFrame()})
    df = mtf.align_to_primary(df, tf_p)
    hs = _compute_htf_slope(df, df_4h)
    reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
    df = build_enhancement(df, df_4h, None, hs, registry=reg)

    td_date = pd.Timestamp(td).date()
    day_mask = df['datetime'].dt.date == td_date
    day_df = df[day_mask].copy()

    # Check CRT columns
    if 'crt_active' in day_df.columns:
        crt_active = day_df['crt_active'].sum()
        print(f'  CRT active bars: {crt_active}')
    if 'crt_event' in day_df.columns:
        crt_events = day_df['crt_event'].sum()
        print(f'  CRT events: {crt_events}')
    if 'crt_state' in day_df.columns:
        states = day_df['crt_state'].value_counts()
        print(f'  CRT states: {dict(states)}')
    
    # Check sweep detection
    if 'sweep_taken' in day_df.columns:
        sweeps = day_df['sweep_taken'].sum()
        print(f'  Sweep taken: {sweeps}')
    
    # Check leg sweep
    if 'leg_sweep_at' in day_df.columns:
        leg_sweeps = day_df['leg_sweep_at'].apply(lambda x: str(x) != 'nan' and str(x) != '').sum()
        print(f'  Leg sweeps: {leg_sweeps}')
    
    # Check key levels
    if 'crt_key_level' in day_df.columns:
        kl = day_df['crt_key_level'].apply(lambda x: str(x) not in ('', 'nan', 'NONE')).sum()
        print(f'  CRT key levels found: {kl}')
    
    # Check the sweep detector specifically
    from trading_engine.sweep_detector import leg_sweep_at
    _atr = day_df['atr'].to_numpy() if 'atr' in day_df.columns else np.full(len(day_df), 1.0)
    sweep_count = 0
    for idx in range(len(day_df)):
        abs_idx = day_df.index[idx]
        a = _atr[idx]
        if not np.isfinite(a) or a <= 0: continue
        result = leg_sweep_at(df, abs_idx, 0, "LONG", a)
        if result is not None:
            sweep_count += 1
            if sweep_count <= 3:
                print(f'    Sweep @ bar {abs_idx}: {result}')
    print(f'  Total leg sweeps detected: {sweep_count}')

    del df, df_4h, reg

# ═══════════════════════════════════════════════════════════════════════════
# TEST MSNR AFTER FIX
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n=== MSNR AFTER FIX ===")
from trading_engine.enhancement import classify_narratives

for td in ['2025-08-20', '2025-12-11']:
    print(f'\n--- {td} ---')
    s = pd.Timestamp(td) - pd.Timedelta(days=3)
    e = pd.Timestamp(td) + pd.Timedelta(days=1)
    df = df_full[(df_full['datetime'] >= s) & (df_full['datetime'] < e)].copy().reset_index(drop=True)
    if len(df) < 50: continue
    df = build_perception(df)
    df = build_regime(df)
    try:
        df = classify_narratives(df, df_4h_full[(df_4h_full['datetime'] >= s) & (df_4h_full['datetime'] < e)].copy().reset_index(drop=True))
        td_date = pd.Timestamp(td).date()
        day_df = df[df['datetime'].dt.date == td_date].copy()
        if len(day_df) == 0: continue
        print(f'  MSNR narratives: {dict(day_df["narrative"].value_counts())}')
        print(f'  Regime: {dict(day_df["main_regime"].value_counts())}')
        
        # Show alignment
        aligned = 0; total = 0
        for _, row in day_df.iterrows():
            if row['datetime'].hour < 6 or row['datetime'].hour >= 20: continue
            total += 1
            regime = row['main_regime']
            narr = row.get('narrative', 'NEUTRAL')
            if regime.startswith('TRENDING') and narr in ('TREND_CONTINUATION_AFTER_MITIGATION', 'DISTRIBUTION', 'RANGE_EXPANSION'):
                aligned += 1
            elif regime == 'RANGING' and narr in ('LIQUIDITY_ACCUMULATION', 'COMPRESSION_BEFORE_EXPANSION', 'NEUTRAL'):
                aligned += 1
            elif regime == 'TRANSITIONAL':
                aligned += 1  # transitional is always aligned
        print(f'  Regime-MSNR alignment: {aligned}/{total} ({aligned/total*100:.0f}%)' if total else '  No session bars')
    except Exception as ex:
        print(f'  Error: {ex}')

print("\n=== DONE ===")
