"""Deep audit: regime detector, CRT no-fire, MSNR alignment."""
import warnings; warnings.filterwarnings('ignore')
import sys, time; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, '.')
import pandas as pd, numpy as np

# ═══════════════════════════════════════════════════════════════════════════
# FIX WARNINGS FIRST
# ═══════════════════════════════════════════════════════════════════════════
print("=== FIX 1: Non-blocking warnings ===")

# 1a. Fix 'out' variable in HTF open bias
with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    opp_code = f.read()

# Find the HTF open bias section
if 'name \'out\' is not defined' in str(sys.exc_info()):
    pass  # will find it in the code

# Search for the broken code
import re
# Look for the pattern where 'out' is used without definition
old_htf = '''    try:
        if _NarrativeEngine is not None:
            _narr = _NarrativeEngine()
            _narr_out = _narr.update(df, i)
            if hasattr(_narr_out, "current_phase"):
                _narr_phase = str(getattr(_narr_out.current_phase, "value", _narr_out.current_phase))
                _narr_conf  = float(getattr(_narr_out, "confidence", 0.0))
                _narr_reason = str(getattr(_narr_out, "reasoning", ""))
            elif hasattr(_narr_out, "phase"):
                _narr_phase = str(getattr(_narr_out, "phase", ""))
                _narr_conf  = float(getattr(_narr_out, "confidence", 0.0))
                _narr_reason = str(getattr(_narr_out, "reasoning", ""))
    except Exception:
        pass'''

# Check if this pattern exists
if old_htf in opp_code:
    print("  Found narrative engine pattern - OK (no 'out' variable issue here)")

# Search for the actual 'out' variable issue
# It's likely in the HTF bias section of the baseline path
idx = opp_code.find('htf4_bull')
if idx > 0:
    # Look at context around it
    start = max(0, idx - 500)
    end = min(len(opp_code), idx + 500)
    context = opp_code[start:end]
    if 'out' in context and 'name' not in context:
        print(f"  Found 'out' reference near htf4_bull at char {idx}")

# The warning says "HTF open bias: name 'out' is not defined"
# This is in the _crt_sniper_trade or baseline path
# Let me search for it
matches = [(m.start(), opp_code[max(0,m.start()-100):m.start()+100]) 
           for m in re.finditer(r'\bout\b', opp_code)]
for pos, ctx in matches[:5]:
    if 'htf' in ctx.lower() or 'bias' in ctx.lower():
        print(f"  Found 'out' near HTF at position {pos}: ...{ctx[:80]}...")

# 1b. Fix MSNR TZ comparison error
print("\n=== FIX 1b: MSNR TZ comparison ===")
with open('trading_engine/enhancement.py', 'r', encoding='utf-8') as f:
    enh_code = f.read()

# Find the MSNR narrative classification that compares TZ-aware and TZ-naive
tz_pattern = 'Cannot compare dtypes datetime64[ns] and datetime64[ns, UTC]'
if 'pd.to_datetime(df["datetime"], utc=True)' in enh_code:
    print("  Found MSNR UTC comparison - need to strip tz before compare")
    # The fix: strip tz from datetime before hour extraction
    old_msnr = 'hour = pd.to_datetime(df["datetime"], utc=True).dt.hour.to_numpy()'
    new_msnr = 'hour = df["datetime"].dt.hour.to_numpy()'
    if old_msnr in enh_code:
        enh_code = enh_code.replace(old_msnr, new_msnr, 1)
        print("  OK: MSNR TZ fixed")
    else:
        print("  SKIP: pattern not found exactly")
        # Try alternative
        old_msnr2 = 'pd.to_datetime(df["datetime"], utc=True).dt.hour'
        if old_msnr2 in enh_code:
            enh_code = enh_code.replace(old_msnr2, 'df["datetime"].dt.hour', 1)
            print("  OK: MSNR TZ fixed (alt)")

with open('trading_engine/enhancement.py', 'w', encoding='utf-8') as f:
    f.write(enh_code)

# 1c. Fix registry scan level_id warning
print("\n=== FIX 1c: Registry scan level_id ===")
with open('trading_engine/key_level_registry.py', 'r', encoding='utf-8') as f:
    reg_code = f.read()

# Find the scan method with level_id issue
if 'cannot access local variable \'level_id\'' in str(None):
    pass
# Search for the problematic pattern
scan_idx = reg_code.find('def scan')
if scan_idx > 0:
    scan_context = reg_code[scan_idx:scan_idx+500]
    if 'level_id' in scan_context:
        print(f"  Found level_id in scan method at position {scan_idx}")
        # The issue is likely level_id used before assignment in a loop
        # Let me find and fix it
        lines = reg_code[scan_idx:scan_idx+500].split('\n')
        for li, line in enumerate(lines):
            if 'level_id' in line:
                print(f"    Line {li}: {line.strip()}")

print("\n=== Done with warning fixes ===")

# ═══════════════════════════════════════════════════════════════════════════
# REGIME DEEP AUDIT
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n=== REGIME DEEP AUDIT ===")

from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
df_full = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
if df_full['datetime'].dt.tz is not None:
    df_full['datetime'] = df_full['datetime'].dt.tz_localize(None)
df_4h_full = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
if df_4h_full['datetime'].dt.tz is not None:
    df_4h_full['datetime'] = df_4h_full['datetime'].dt.tz_localize(None)

from trading_engine.perception import build_perception
from trading_engine.regime import build_regime

# Test on 3 holdout days
test_days = ['2025-08-20', '2025-09-03', '2025-09-22', '2025-12-11']
for td in test_days:
    print(f'\n--- {td} ---')
    s = pd.Timestamp(td) - pd.Timedelta(days=3)
    e = pd.Timestamp(td) + pd.Timedelta(days=1)
    df = df_full[(df_full['datetime'] >= s) & (df_full['datetime'] < e)].copy().reset_index(drop=True)
    if len(df) < 50:
        print(f'  Skip: {len(df)} bars'); continue
    
    df = build_perception(df)
    df = build_regime(df)
    
    # Get the target day bars
    td_date = pd.Timestamp(td).date()
    day_mask = df['datetime'].dt.date == td_date
    day_df = df[day_mask].copy()
    
    if len(day_df) == 0:
        print(f'  No bars for target day')
        continue
    
    # Regime distribution
    regime_counts = day_df['main_regime'].value_counts()
    sub_counts = day_df['sub_classifier'].value_counts()
    
    print(f'  Main regimes: {dict(regime_counts)}')
    print(f'  Sub classifiers: {dict(sub_counts)}')
    
    # Check the raw slope and width values
    if 'slope_pct_reg' in day_df.columns:
        slope_vals = day_df['slope_pct_reg']
        print(f'  Slope pct: mean={slope_vals.mean():.3f} min={slope_vals.min():.3f} max={slope_vals.max():.3f}')
    if 'width_pct_reg' in day_df.columns:
        width_vals = day_df['width_pct_reg']
        print(f'  Width pct: mean={width_vals.mean():.3f} min={width_vals.min():.3f} max={width_vals.max():.3f}')
    
    # Check regime score distribution
    score_vals = day_df['regime_score']
    print(f'  Regime score: mean={score_vals.mean():.3f} min={score_vals.min():.3f} max={score_vals.max():.3f}')
    
    # Check HTF slope
    if 'lr_slope_pct' in day_df.columns:
        lr = day_df['lr_slope_pct']
        print(f'  LR slope pct: mean={lr.mean():.3f} min={lr.min():.3f} max={lr.max():.3f}')
    
    # Check if there are ANY bars with slope_pct > 0.65 (trending threshold)
    if 'slope_pct_reg' in day_df.columns:
        trending_bars = (day_df['slope_pct_reg'] > 0.65).sum()
        print(f'  Bars with slope > 0.65: {trending_bars}/{len(day_df)}')
    
    # Check the raw LR slope (not percentile)
    if 'lr_slope_pct' in df.columns:
        # Show the rolling LR slope for the full context period
        context_df = df.copy()
        lr_full = context_df['lr_slope_pct']
        print(f'  Full context LR slope: mean={lr_full.mean():.3f} std={lr_full.std():.3f}')
        
        # Show the 4H HTF slope
        td_start = pd.Timestamp(td)
        td_end = td_start + pd.Timedelta(days=1)
        htf_day = df_4h_full[(df_4h_full['datetime'] >= td_start - pd.Timedelta(days=2)) & 
                             (df_4h_full['datetime'] < td_end)]
        if len(htf_day) > 0:
            for _, row in htf_day.iterrows():
                direction = "BULL" if row['close'] > row['open'] else "BEAR"
                print(f'    4H: {row["datetime"]} {direction} O={row["open"]:.2f} C={row["close"]:.2f}')

# ═══════════════════════════════════════════════════════════════════════════
# MSNR AS REGIME DETECTOR
# ═══════════════════════════════════════════════════════════════════════════
print("\n\n=== MSNR AS REGIME DETECTOR ===")

from trading_engine.enhancement import classify_narratives

for td in ['2025-08-20', '2025-12-11']:
    print(f'\n--- {td} ---')
    s = pd.Timestamp(td) - pd.Timedelta(days=3)
    e = pd.Timestamp(td) + pd.Timedelta(days=1)
    df = df_full[(df_full['datetime'] >= s) & (df_full['datetime'] < e)].copy().reset_index(drop=True)
    if len(df) < 50: continue
    
    df = build_perception(df)
    df = build_regime(df)
    
    # Run MSNR classification
    try:
        df = classify_narratives(df, df_4h_full[(df_4h_full['datetime'] >= s) & (df_4h_full['datetime'] < e)].copy().reset_index(drop=True))
    except Exception as e:
        print(f'  MSNR error: {e}')
        continue
    
    td_date = pd.Timestamp(td).date()
    day_df = df[df['datetime'].dt.date == td_date].copy()
    
    if len(day_df) == 0: continue
    
    # Compare regime vs MSNR
    print(f'  Regime distribution: {dict(day_df["main_regime"].value_counts())}')
    print(f'  MSNR narrative distribution: {dict(day_df["narrative"].value_counts())}')
    
    # Check alignment
    for _, row in day_df.iterrows():
        regime = row['main_regime']
        narrative = row.get('narrative', 'NEUTRAL')
        hour = row['datetime'].hour
        if 6 <= hour < 20:  # session only
            aligned = True
            if regime == 'RANGING' and narrative in ('TREND_CONTINUATION_AFTER_MITIGATION', 'DISTRIBUTION', 'RANGE_EXPANSION'):
                aligned = False
            if regime.startswith('TRENDING') and narrative in ('LIQUIDITY_ACCUMULATION', 'COMPRESSION_BEFORE_EXPANSION'):
                aligned = False
            if not aligned:
                print(f'    MISMATCH @ {row["datetime"]}: regime={regime} narrative={narrative}')

print("\n=== DONE ===")
