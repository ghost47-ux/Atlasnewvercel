"""Relax A/V detection minimum requirements."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/key_level_registry.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Relax minimum side from 3 to 2
old = '        min_side = 3  # minimum candles on each side'
new = '        min_side = 2  # minimum candles on each side (relaxed for gold 15M)'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: min_side relaxed to 2')
else:
    print('FAIL: min_side string not found')

# Also relax the left side check - allow 1 opposing close (noise)
old = '                if cl[j] < cl[j + 1] * 1.001:  # allow 0.1% noise\n                    break\n                left_count += 1\n            else:\n                # For V-shape: left side has closes trending DOWN toward trough\n                if cl[j] > cl[j + 1] * 0.999:\n                    break\n                left_count += 1'
new = '                if cl[j] < cl[j + 1] * 0.999:  # allow 0.1% noise (relaxed)\n                    break\n                left_count += 1\n            else:\n                # For V-shape: left side has closes trending DOWN toward trough\n                if cl[j] > cl[j + 1] * 1.001:  # allow 0.1% noise (relaxed)\n                    break\n                left_count += 1'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: left side noise tolerance relaxed')
else:
    print('FAIL: left side string not found')

# Relax right side similarly
old = '                if cl[j] > cl[j - 1] * 1.001:\n                    break\n                right_count += 1\n            else:\n                # For V-shape: right side has closes trending UP from trough\n                if cl[j] < cl[j - 1] * 0.999:\n                    break\n                right_count += 1'
new = '                if cl[j] > cl[j - 1] * 1.001:  # allow noise\n                    break\n                right_count += 1\n            else:\n                # For V-shape: right side has closes trending UP from trough\n                if cl[j] < cl[j - 1] * 0.999:  # allow noise\n                    break\n                right_count += 1'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: right side noise tolerance relaxed')
else:
    print('FAIL: right side string not found')

# Relax body dominance requirement
old = '        if peak_range > 0 and peak_body / peak_range < 0.30:\n            return  # peak candle too weak'
new = '        if peak_range > 0 and peak_body / peak_range < 0.20:\n            return  # peak candle too weak (relaxed from 0.30)'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: body dominance relaxed')
else:
    print('FAIL: body dominance string not found')

# Relax ATR tolerance
old = '        if atr > 0:\n            width_atr = formation_width / atr\n            if width_atr < 0.1 or width_atr > 2.0:\n                return  # formation too narrow or too wide'
new = '        if atr > 0:\n            width_atr = formation_width / atr\n            if width_atr < 0.05 or width_atr > 3.0:\n                return  # formation too narrow or too wide (relaxed)'
if old in code:
    code = code.replace(old, new, 1)
    print('OK: ATR tolerance relaxed')
else:
    print('FAIL: ATR tolerance string not found')

with open('trading_engine/key_level_registry.py', 'w', encoding='utf-8') as f:
    f.write(code)
