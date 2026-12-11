"""Update detect_crt to accept registry parameter."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/enhancement.py', 'r', encoding='utf-8') as f:
    code = f.read()

# 1. Update detect_crt signature
old = 'def detect_crt(df: pd.DataFrame, m5: Optional[pd.DataFrame] = None,\n               htf_slope_series: Optional[pd.Series] = None) -> pd.DataFrame:'
new = 'def detect_crt(df: pd.DataFrame, m5: Optional[pd.DataFrame] = None,\n               htf_slope_series: Optional[pd.Series] = None,\n               registry=None) -> pd.DataFrame:'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: detect_crt signature updated')
else:
    print('FAIL: detect_crt signature not found')

# 2. Update key_level_for_sweep calls to pass registry
old = '        _kl_long = key_level_for_sweep(_row, "LONG", a)\n        _kl_short = key_level_for_sweep(_row, "SHORT", a)'
new = '        _kl_long = key_level_for_sweep(_row, "LONG", a, registry=registry)\n        _kl_short = key_level_for_sweep(_row, "SHORT", a, registry=registry)'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: key_level_for_sweep calls updated with registry')
else:
    print('FAIL: key_level_for_sweep calls not found')

# 3. Update build_enhancement to pass registry to detect_crt
old = '            detect_crt(df, m5_df, htf_slope_series)'
new = '            detect_crt(df, m5_df, htf_slope_series, registry=registry)'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: build_enhancement passes registry to detect_crt')
else:
    print('FAIL: build_enhancement call not found')

with open('trading_engine/enhancement.py', 'w', encoding='utf-8') as f:
    f.write(code)
