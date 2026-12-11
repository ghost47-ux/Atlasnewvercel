"""Fix priority collision between CRT look-left and level-aligned targets."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Fix Priority 1: was (0, _level_target) — should be (1, _level_target)
# since Priority 0 is now CRT structural look-left
old = '''            if direction == "LONG" and _level_target > entry_price:
                _tp_candidates.append((0, _level_target))
            elif direction == "SHORT" and _level_target < entry_price:
                _tp_candidates.append((0, _level_target))'''
new = '''            if direction == "LONG" and _level_target > entry_price:
                _tp_candidates.append((1, _level_target))
            elif direction == "SHORT" and _level_target < entry_price:
                _tp_candidates.append((1, _level_target))'''

if old in code:
    code = code.replace(old, new, 1)
    print('OK: Priority 1 fixed')
else:
    print('SKIP: already fixed or not found')

# Fix Priority 2: was (1, opp_boundary) — should be (2, ...)
old2 = '''            _tp_candidates.append((1, opp_boundary))'''
new2 = '''            _tp_candidates.append((2, opp_boundary))'''
if old2 in code:
    code = code.replace(old2, new2, 1)
    print('OK: Priority 2 fixed')

# Fix Priority 3: was (2, external_pool) — should be (3, ...)
old3 = '''                        _tp_candidates.append((2, external_pool))'''
new3 = '''                        _tp_candidates.append((3, external_pool))'''
if old3 in code:
    code = code.replace(old3, new3, 1)
    print('OK: Priority 3 fixed')

# Fix Priority 4: was (3, ...) — should be (4, ...)
# Already correct, skip

# Fix Priority 4.5: was (3, _zone_tp) — should be (4, ...) same as HTF
old45 = '''                    if _zone_tp is not None:
                        _tp_candidates.append((3, _zone_tp))'''
new45 = '''                    if _zone_tp is not None:
                        _tp_candidates.append((4, _zone_tp))'''
if old45 in code:
    code = code.replace(old45, new45, 1)
    print('OK: Priority 4.5 fixed')

# Fix Priority 5: was (4, _fvg) — should be (5, ...)
old5 = '''                _tp_candidates.append((4, float(_fvg)))'''
new5 = '''                _tp_candidates.append((5, float(_fvg)))'''
code = code.replace(old5, new5, 2)  # two instances (LONG and SHORT)
print('OK: Priority 5 fixed')

# Fix Priority 6: was (5, _tp_50) — should be (6, ...)
old6 = '''                _tp_candidates.append((5, _tp_50))'''
new6 = '''                _tp_candidates.append((6, _tp_50))'''
code = code.replace(old6, new6, 2)
print('OK: Priority 6 fixed')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)

print('Done')
