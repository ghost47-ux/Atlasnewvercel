"""Add retracement entry logic — wait for zone/structure before entering."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# After the entry_price is set from crt_entry_level, add a retracement check
# that looks for a better entry at nearby zones or swing structure

old = '''        # LIMIT entry at the wick level (crt_entry_level) — the structural entry
        # per the user's directive ("entry at wick"). This gives better RR because
        # the entry is close to the SL (wick extreme) and far from the TP.
        # The old CRT_RANGE path used MARKET at close which created bad RR.
        entry_price = entry_level_raw if np.isfinite(entry_level_raw) else _close

        # ── HTF RE-CHECK AT ENTRY TIME ──────────────────────────────────────'''

new = '''        # LIMIT entry at the wick level (crt_entry_level) — the structural entry
        # per the user's directive ("entry at wick"). This gives better RR because
        # the entry is close to the SL (wick extreme) and far from the TP.
        # The old CRT_RANGE path used MARKET at close which created bad RR.
        entry_price = entry_level_raw if np.isfinite(entry_level_raw) else _close

        # ── RETRACEMENT ENTRY CHECK ──────────────────────────────────────────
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
                        rr = _retrace_rr

        # ── HTF RE-CHECK AT ENTRY TIME ──────────────────────────────────────'''

if old in code:
    code = code.replace(old, new, 1)
    print('OK: retracement entry check added')
else:
    print('FAIL: entry_price block not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)
