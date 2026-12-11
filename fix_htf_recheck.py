"""Update HTF re-check with spec thresholds."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

old = """        if direction == "LONG" and _htf_shift < -0.08:
            # HTF shifted bearish against our LONG thesis
            if _immediate_bearish and abs(_htf_shift) < 0.20:
                # Moderate shift + LTF opposes → SET LIMIT at retracement
                # Look left: find the nearest structural support below current price
                # Use prev candle wicks and bodies as retracement targets
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price < _close:
                    entry_price = _limit_price
                    # Tag as LIMIT order (not market)
                    _crt_entry_type = "LIMIT_RETRACE"
                # If limit too far, skip (don't chase)
                elif _limit_price is not None and abs(_limit_price - _close) > 1.0 * atr:
                    return None
            elif abs(_htf_shift) >= 0.20:
                # Large shift → HTF thesis flipped. Flip direction + geometry.
                direction = "SHORT"
                cd = -abs(cd)
                entry_price = _close  # market entry in new direction
                _crt_entry_type = "FLIPPED"
                # Flip geometry: sweep_extreme becomes TP direction, opp_boundary becomes SL
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo

        elif direction == "SHORT" and _htf_shift > 0.08:
            # HTF shifted bullish against our SHORT thesis
            if _immediate_bullish and abs(_htf_shift) < 0.20:
                # Moderate shift + LTF opposes → SET LIMIT at retracement
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price > _close:
                    entry_price = _limit_price
                    _crt_entry_type = "LIMIT_RETRACE"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.0 * atr:
                    return None
            elif abs(_htf_shift) >= 0.20:
                # Large shift → Flip
                direction = "LONG"
                cd = abs(cd)
                entry_price = _close
                _crt_entry_type = "FLIPPED"
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo"""

new = """        # SPEC 10.2: HTF re-check at entry time with proper thresholds
        # Shift < 0.08: No change
        # Shift 0.08-0.20: Moderate -> keep direction, set LIMIT at retracement
        # Shift >= 0.20: Large -> flip direction + geometry
        _crt_entry_type = "MARKET"  # default

        if direction == "LONG" and _htf_shift < -0.08:
            if abs(_htf_shift) >= 0.20:
                # Large shift -> HTF thesis flipped. Flip direction + geometry.
                direction = "SHORT"
                cd = -abs(cd)
                entry_price = _close
                _crt_entry_type = "FLIPPED"
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo
            elif _immediate_bearish:
                # Moderate shift + LTF opposes -> SET LIMIT at retracement
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price < _close:
                    entry_price = _limit_price
                    _crt_entry_type = "LIMIT_RETRACE"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.5 * atr:
                    return None  # too far, don't chase

        elif direction == "SHORT" and _htf_shift > 0.08:
            if abs(_htf_shift) >= 0.20:
                direction = "LONG"
                cd = abs(cd)
                entry_price = _close
                _crt_entry_type = "FLIPPED"
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo
            elif _immediate_bullish:
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price > _close:
                    entry_price = _limit_price
                    _crt_entry_type = "LIMIT_RETRACE"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.5 * atr:
                    return None"""

if old in code:
    code = code.replace(old, new, 1)
    print('OK: HTF re-check updated')
else:
    print('FAIL: HTF re-check block not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)
