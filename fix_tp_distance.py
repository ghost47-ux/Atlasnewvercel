"""Fix CRT structural look-left TP: target bodies that give meaningful RR (~9pts)."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Replace the SHORT look-left: instead of np.max (closest), find nearest body
# that gives at least 1R (i.e., far enough from entry)
old_short = '''                # For SHORT: find the nearest cluster of bullish bodies BELOW entry
                _body_bots = []
                for _k in range(max(0, i - _lookback), i):
                    _o = float(df["open"].iloc[_k])
                    _c = float(df["close"].iloc[_k])
                    _body_bot = min(_o, _c)
                    if _body_bot < entry_price and _body_bot > entry_price - 2.0 * atr:
                        _body_bots.append(_body_bot)
                if _body_bots:
                    _cluster_tp = float(np.max(_body_bots))
                    _tp_candidates.append((0, _cluster_tp))'''

new_short = '''                # For SHORT: find the nearest body BELOW entry that gives >= 1R.
                # Don't target bodies too close (< 1R) — they're noise.
                # Look for bodies at entry_price - sl_dist to entry_price - 2*ATR.
                _body_bots = []
                for _k in range(max(0, i - _lookback), i):
                    _o = float(df["open"].iloc[_k])
                    _c = float(df["close"].iloc[_k])
                    _body_bot = min(_o, _c)
                    _body_top = max(_o, _c)
                    # Include bearish bodies (close < open) as TP targets
                    if _body_bot < entry_price and _body_bot > entry_price - 2.0 * atr:
                        _body_bots.append(_body_bot)
                if _body_bots:
                    # Pick the nearest body that gives >= 1R (entry - sl_dist away)
                    _sl_dist_local = abs(entry_price - sl)
                    _valid = [b for b in _body_bots if (entry_price - b) >= _sl_dist_local * 0.9]
                    if _valid:
                        # Nearest valid body (closest to entry but still >= 1R)
                        _cluster_tp = float(min(_valid, key=lambda b: entry_price - b))
                    else:
                        # No body gives 1R — take the furthest one
                        _cluster_tp = float(min(_body_bots))
                    _tp_candidates.append((0, _cluster_tp))'''

if old_short in code:
    code = code.replace(old_short, new_short, 1)
    print('OK: SHORT look-left TP fixed')
else:
    print('SKIP: SHORT block not found (may already be changed)')

# Similarly fix LONG look-left
old_long = '''                # For LONG: find the nearest cluster of bearish bodies ABOVE entry
                # These are the "targets" — where selling pressure was
                _body_tops = []
                for _k in range(max(0, i - _lookback), i):
                    _o = float(df["open"].iloc[_k])
                    _c = float(df["close"].iloc[_k])
                    _body_top = max(_o, _c)
                    if _body_top > entry_price and _body_top < entry_price + 2.0 * atr:
                        _body_tops.append(_body_top)
                if _body_tops:
                    # Use the nearest body cluster as TP
                    _cluster_tp = float(np.min(_body_tops))
                    _tp_candidates.append((0, _cluster_tp))'''

new_long = '''                # For LONG: find the nearest body ABOVE entry that gives >= 1R.
                _body_tops = []
                for _k in range(max(0, i - _lookback), i):
                    _o = float(df["open"].iloc[_k])
                    _c = float(df["close"].iloc[_k])
                    _body_top = max(_o, _c)
                    if _body_top > entry_price and _body_top < entry_price + 2.0 * atr:
                        _body_tops.append(_body_top)
                if _body_tops:
                    _sl_dist_local = abs(entry_price - sl)
                    _valid = [b for b in _body_tops if (b - entry_price) >= _sl_dist_local * 0.9]
                    if _valid:
                        _cluster_tp = float(min(_valid, key=lambda b: b - entry_price))
                    else:
                        _cluster_tp = float(max(_body_tops))
                    _tp_candidates.append((0, _cluster_tp))'''

if old_long in code:
    code = code.replace(old_long, new_long, 1)
    print('OK: LONG look-left TP fixed')
else:
    print('SKIP: LONG block not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)

print('Done')
