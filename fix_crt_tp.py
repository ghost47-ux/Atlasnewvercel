"""Add structural look-left TP for CRT — target previous candle bodies ~9pts."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Add the structural look-left TP as Priority 0 (highest) for CRT trades
# This targets previous candle bodies ~9pts away, adaptive to ATR

old = '''        _sl_dist = abs(entry_price - sl)
        _tp_candidates = []  # (priority, tp_price) — lower priority = better

        # Priority 1: Level-aligned target (playbook SBR/RBS/QMR)'''

new = '''        _sl_dist = abs(entry_price - sl)
        _tp_candidates = []  # (priority, tp_price) — lower priority = better

        # Priority 0: CRT STRUCTURAL LOOK-LEFT TP (predominant for CRT)
        # GAVE_BACK investigation: MFE peaks at ~9pts but TP is 20pts away.
        # Fix: look left at previous candle bodies for structural targets.
        # Target the closest cluster of opposing candle bodies (~9pts typical).
        # This is adaptive: uses ATR to scale the lookback distance.
        if i >= 5:
            _lookback = min(10, i)  # look at last 10 candles
            if direction == "LONG":
                # For LONG: find the nearest cluster of bearish bodies ABOVE entry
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
                    _tp_candidates.append((0, _cluster_tp))
            else:
                # For SHORT: find the nearest cluster of bullish bodies BELOW entry
                _body_bots = []
                for _k in range(max(0, i - _lookback), i):
                    _o = float(df["open"].iloc[_k])
                    _c = float(df["close"].iloc[_k])
                    _body_bot = min(_o, _c)
                    if _body_bot < entry_price and _body_bot > entry_price - 2.0 * atr:
                        _body_bots.append(_body_bot)
                if _body_bots:
                    _cluster_tp = float(np.max(_body_bots))
                    _tp_candidates.append((0, _cluster_tp))

        # Priority 1: Level-aligned target (playbook SBR/RBS/QMR)'''

if old in code:
    code = code.replace(old, new, 1)
    print('OK: CRT structural look-left TP added as Priority 0')
else:
    print('FAIL: _tp_candidates block not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)
