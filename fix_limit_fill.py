"""Update backtest to simulate LIMIT fills and fix CRT entry timing."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ═══════════════════════════════════════════════════════════════════════════
# 1. FIX CRT ENTRY: When displacement candle, set LIMIT at structure
# ═══════════════════════════════════════════════════════════════════════════
print("=== 1. Fixing CRT entry timing ===")

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Replace the retracement entry check with a smarter one that sets LIMIT
old = '''        # ── RETRACEMENT ENTRY CHECK ──────────────────────────────────────────
        # GAVE_BACK investigation: bot enters during displacement candles (body > 60%)
        # and the move reverses before TP. Better approach: wait for retracement to
        # zone/structure. MFE peaks 2.9 bars and 8.3 pts away on average.
        #
        # If current price is already past the swept boundary (we're chasing),
        # set LIMIT at a retracement level from recent swing structure.
        # This gives tighter SL and better RR.
        _entry_body = abs(float(df["close"].iloc[i]) - float(df["open"].iloc[i]))
        _entry_range = float(df["high"].iloc[i]) - float(df["low"].iloc[i])
        _is_displacement = (_entry_body / _entry_range > 0.60) if _entry_range > 0 else False

        if _is_displacement and i >= 5:
            # We're entering during a strong candle — likely chasing
            # Find a better entry at recent swing structure
            if direction == "LONG":
                # Look for swing lows in the last 10 bars as retracement targets
                _recent_lows = df["low"].iloc[max(0, i-10):i].values
                _swing_low = float(np.min(_recent_lows))
                _retrace_entry = _swing_low + 0.10 * atr  # slightly above swing low
                _retrace_sl = _swing_low - 0.15 * atr  # below swing low
                if _retrace_entry < entry_price and _retrace_entry > _retrace_sl:
                    _retrace_rr = abs(tp - _retrace_entry) / abs(_retrace_entry - _retrace_sl) if abs(_retrace_entry - _retrace_sl) > 0 else 0
                    if _retrace_rr > rr:  # only use if it improves RR
                        entry_price = _retrace_entry
                        sl = _retrace_sl
                        rr = _retrace_rr
            else:
                # Look for swing highs as retracement targets
                _recent_highs = df["high"].iloc[max(0, i-10):i].values
                _swing_high = float(np.max(_recent_highs))
                _retrace_entry = _swing_high - 0.10 * atr
                _retrace_sl = _swing_high + 0.15 * atr
                if _retrace_entry > entry_price and _retrace_sl > _retrace_entry:
                    _retrace_rr = abs(_retrace_entry - tp) / abs(_retrace_sl - _retrace_entry) if abs(_retrace_sl - _retrace_entry) > 0 else 0
                    if _retrace_rr > rr:
                        entry_price = _retrace_entry
                        sl = _retrace_sl
                        rr = _retrace_rr'''

new = '''        # ── RETRACEMENT ENTRY CHECK ──────────────────────────────────────────
        # GAVE_BACK investigation: bot enters during displacement candles (body > 60%)
        # and the move reverses before TP. MFE peaks 2.9 bars and 8.3 pts away.
        #
        # FIX: When entering during displacement, set LIMIT at recent swing structure
        # instead of market. This gives tighter SL and better RR. The backtest
        # simulates LIMIT fills when price reaches the level on subsequent bars.
        _entry_body = abs(float(df["close"].iloc[i]) - float(df["open"].iloc[i]))
        _entry_range = float(df["high"].iloc[i]) - float(df["low"].iloc[i])
        _is_displacement = (_entry_body / _entry_range > 0.55) if _entry_range > 0 else False
        _is_limit_order = False

        if _is_displacement and i >= 5:
            if direction == "LONG":
                # For LONG: find recent swing low as retracement target
                _recent_lows = df["low"].iloc[max(0, i-10):i].values
                _swing_low = float(np.min(_recent_lows))
                _retrace_entry = _swing_low + 0.10 * atr
                _retrace_sl = _swing_low - 0.15 * atr
                if _retrace_entry < entry_price and _retrace_entry > _retrace_sl:
                    _retrace_rr = abs(tp - _retrace_entry) / abs(_retrace_entry - _retrace_sl) if abs(_retrace_entry - _retrace_sl) > 0 else 0
                    if _retrace_rr > rr * 1.2:  # must improve RR by 20%+
                        entry_price = _retrace_entry
                        sl = _retrace_sl
                        rr = _retrace_rr
                        _is_limit_order = True
            else:
                # For SHORT: find recent swing high as retracement target
                _recent_highs = df["high"].iloc[max(0, i-10):i].values
                _swing_high = float(np.max(_recent_highs))
                _retrace_entry = _swing_high - 0.10 * atr
                _retrace_sl = _swing_high + 0.15 * atr
                if _retrace_entry > entry_price and _retrace_sl > _retrace_entry:
                    _retrace_rr = abs(_retrace_entry - tp) / abs(_retrace_sl - _retrace_entry) if abs(_retrace_sl - _retrace_entry) > 0 else 0
                    if _retrace_rr > rr * 1.2:
                        entry_price = _retrace_entry
                        sl = _retrace_sl
                        rr = _retrace_rr
                        _is_limit_order = True'''

if old in code:
    code = code.replace(old, new, 1)
    print('OK: retracement entry check updated')
else:
    print('FAIL: retracement entry block not found')

# Add _is_limit_order to the signal dict
old_signal = '''            crt_key_level_fresh     = bool(row.get("crt_key_level_fresh", False)),'''
new_signal = '''            crt_key_level_fresh     = bool(row.get("crt_key_level_fresh", False)),
            is_limit_order          = _is_limit_order if '_is_limit_order' in dir() else False,'''

if old_signal in code:
    code = code.replace(old_signal, new_signal, 1)
    print('OK: is_limit_order added to signal dict')
else:
    print('FAIL: signal dict key_level_fresh not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)

# ═══════════════════════════════════════════════════════════════════════════
# 2. UPDATE BACKTEST TO SIMULATE LIMIT FILLS
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== 2. Updating backtest to simulate LIMIT fills ===")

with open('micro_bt_fix.py', 'r', encoding='utf-8') as f:
    bt_code = f.read()

# Replace the trade simulation to handle LIMIT orders
old_sim = '''        outcome, bars_held, mfe, mae = 'OPEN', 0, 0.0, 0.0
        for j in range(bar_idx + 1, len(df)):
            bars_held += 1
            bh, bl = df['high'].iloc[j], df['low'].iloc[j]
            if d == 'LONG':
                mfe = max(mfe, (bh - ep) / risk if risk > 0 else 0)
                mae = max(mae, (ep - bl) / risk if risk > 0 else 0)
                if bl <= sl: outcome = 'SL'; break
                if bh >= tp: outcome = 'TP'; break
            else:
                mfe = max(mfe, (ep - bl) / risk if risk > 0 else 0)
                mae = max(mae, (bh - ep) / risk if risk > 0 else 0)
                if bh >= sl: outcome = 'SL'; break
                if bl <= tp: outcome = 'TP'; break
        if outcome == 'OPEN': outcome = 'EOD''''

new_sim = '''        is_limit = trade.get('is_limit_order', False)
        filled = not is_limit  # market orders fill immediately
        actual_entry = ep
        actual_sl = sl
        actual_tp = tp
        actual_risk = risk
        actual_rr = rr

        outcome, bars_held, mfe, mae = 'OPEN', 0, 0.0, 0.0
        for j in range(bar_idx + 1, min(bar_idx + 30, len(df))):
            bars_held += 1
            bh, bl = df['high'].iloc[j], df['low'].iloc[j]

            if not filled:
                # LIMIT order: check if price reaches the entry level
                if d == 'LONG' and bl <= ep:
                    filled = True
                    actual_entry = ep
                    actual_risk = abs(ep - actual_sl)
                    actual_rr = abs(actual_tp - ep) / actual_risk if actual_risk > 0 else 0
                elif d == 'SHORT' and bh >= ep:
                    filled = True
                    actual_entry = ep
                    actual_risk = abs(actual_sl - ep)
                    actual_rr = abs(ep - actual_tp) / actual_risk if actual_risk > 0 else 0
                if not filled and bars_held > 10:
                    outcome = 'MISSED'  # LIMIT not filled within 10 bars
                    break
                continue

            if d == 'LONG':
                mfe = max(mfe, (bh - actual_entry) / actual_risk if actual_risk > 0 else 0)
                mae = max(mae, (actual_entry - bl) / actual_risk if actual_risk > 0 else 0)
                if bl <= actual_sl: outcome = 'SL'; break
                if bh >= actual_tp: outcome = 'TP'; break
            else:
                mfe = max(mfe, (actual_entry - bl) / actual_risk if actual_risk > 0 else 0)
                mae = max(mae, (bh - actual_entry) / actual_risk if actual_risk > 0 else 0)
                if bh >= actual_sl: outcome = 'SL'; break
                if bl <= actual_tp: outcome = 'TP'; break
        if outcome == 'OPEN': outcome = 'EOD'
        ep = actual_entry; sl = actual_sl; tp = actual_tp; risk = actual_risk; rr = actual_rr'''

if old_sim in bt_code:
    bt_code = bt_code.replace(old_sim, new_sim, 1)
    print('OK: backtest LIMIT fill simulation added')
else:
    print('FAIL: backtest simulation block not found')

with open('micro_bt_fix.py', 'w', encoding='utf-8') as f:
    f.write(bt_code)

print("\n=== All fixes applied ===")
