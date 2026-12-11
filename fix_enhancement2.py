"""Fix entry model and evidence dimensions in enhancement.py."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/enhancement.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Fix 1: Entry model - use swept boundary
old = '        out["crt_entry_level"][r] = (poi_low + poi_high) / 2.0\n        out["crt_state"][r] = "CSD_CONFIRMED"'
new = '''        # SPEC 4.1: Entry at the ACTUAL swept boundary (wick level),
        # not the generic POI average. This gives tighter invalidation and better RR.
        out["crt_entry_level"][r] = float(level)
        out["crt_state"][r] = "CSD_CONFIRMED"'''
if old in code:
    code = code.replace(old, new, 1)
    print('OK: entry model fixed')
else:
    print('FAIL: entry model string not found')

# Fix 2: Add evidence dimensions
old = '        out["crt_leg_mss"] = np.zeros(n, bool)\n        # ADAPTIVE: rejection reason tracking for instrumentation'
new = '''        out["crt_leg_mss"] = np.zeros(n, bool)
        # SPEC 14: Evidence dimensions for diagnostic JSON output
        out["crt_htf_alignment"] = np.full(n, 0.5)
        out["crt_key_level_quality"] = np.full(n, 0.5)
        out["crt_sweep_quality"] = np.full(n, 0.5)
        out["crt_csd_quality"] = np.full(n, 0.5)
        out["crt_structure_quality"] = np.full(n, 0.5)
        out["crt_rr_quality"] = np.full(n, 0.5)
        out["crt_zone_quality"] = np.full(n, 0.5)
        out["crt_confidence"] = np.full(n, 0.5)
        # ADAPTIVE: rejection reason tracking for instrumentation'''
if old in code:
    code = code.replace(old, new, 1)
    print('OK: evidence dimensions added')
else:
    print('FAIL: evidence dimensions string not found')

with open('trading_engine/enhancement.py', 'w', encoding='utf-8') as f:
    f.write(code)
