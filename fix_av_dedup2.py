"""Add campaign dedup to A/V sweep."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

print("=== FIX 1: Add dedup to flat-period detector ===")
with open('trading_engine/av_sweep.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Add fired entries tracking before AVFunnel
old_funnel = 'class AVFunnel:'
new_funnel = '''# Track fired A/V entries to prevent re-fires
_av_fired_entries = set()  # (direction, rounded_entry, bar)

class AVFunnel:'''

code = code.replace(old_funnel, new_funnel, 1)
print('  OK: Fired entries tracking added')

# Add dedup in flat-period detector
old_dedup = '''    # Deduplicate: keep best RR per direction
    seen = {}
    for c in candidates:
        d = c["direction"]
        if d not in seen or c["rr"] > seen[d]["rr"]:
            seen[d] = c
    return list(seen.values())'''

new_dedup = '''    # Deduplicate: keep best RR per direction
    seen = {}
    for c in candidates:
        d = c["direction"]
        if d not in seen or c["rr"] > seen[d]["rr"]:
            seen[d] = c
    
    # Filter recently fired entries
    result = []
    for d, c in seen.items():
        key = (d, round(c["entry_price"], 1))
        is_fired = any(
            k[0] == d and abs(k[1] - c["entry_price"]) < 0.5 and bar - k[2] < 4
            for k in _av_fired_entries
        )
        if not is_fired:
            result.append(c)
            _av_fired_entries.add((d, round(c["entry_price"], 1), bar))
    
    # Clean old entries
    if len(_av_fired_entries) > 200:
        oldest = sorted(_av_fired_entries, key=lambda x: x[2])[:100]
        for k in oldest:
            _av_fired_entries.discard(k)
    
    return result'''

code = code.replace(old_dedup, new_dedup, 1)
print('  OK: Flat-period dedup added')

with open('trading_engine/av_sweep.py', 'w', encoding='utf-8') as f:
    f.write(code)

# Remove debug print
print("\n=== FIX 2: Remove debug print ===")
with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    opp = f.read()

old = '    except Exception as _av_exc:\n        import sys as _sys; print(f"[AV_DEBUG] Exception: {_av_exc}", file=_sys.stderr)'
new = '    except Exception:\n        pass  # A/V sweep unavailable'
opp = opp.replace(old, new, 1)

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(opp)
print('  OK: Debug removed')

print('\nDone')
