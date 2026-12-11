"""Add HTF re-check at CRT entry time.

User directive:
- If the original baked direction is correct but immediate LTF move opposes →
  WAIT for retracement by setting a LIMIT at the expected better price
- Use prev candles (wicks and bodies of sequential legs) for retracement level
- If direction is INVALID (HTF flipped) → flip direction + geometry

Spec principle: REFINE, NOT REMOVE. The re-check should DIRECTLY INFLUENCE
the direction taken, not just weaken a score.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find the CRT STALENESS CHECK block and the entry_price assignment
# We need to insert the HTF re-check AFTER the entry_price is assigned
# and BEFORE the SL/TP computation

old_entry = '''        entry_price = entry_level_raw if np.isfinite(entry_level_raw) else _close

        # ── Wick geometry (directive: LIMIT at the average extreme wick of the
        # range, SL just after the wick, TP at the opposite side of the range) ─'''

new_entry = '''        entry_price = entry_level_raw if np.isfinite(entry_level_raw) else _close

        # ── HTF RE-CHECK AT ENTRY TIME ──────────────────────────────────────
        # User directive: If the original baked direction is correct but the
        # immediate LTF move is opposite, WAIT for retracement by setting a
        # LIMIT at a better price derived from prev candles (wicks and bodies
        # of sequential legs — "look left at the charts").
        #
        # If the HTF has shifted against the CRT direction:
        #   - If shift is moderate AND the 15M immediate momentum opposes:
        #     → Keep original direction but set LIMIT below current price
        #       (for LONG) using prev candle structure as retracement target
        #   - If shift is large (HTF flipped):
        #     → Flip direction + geometry entirely
        # This DIRECTLY influences whether we enter at market or wait.
        _crt_origin_bar = int(_crt_origin) if np.isfinite(_crt_origin) else i
        _htf_at_origin = float(htf_slope.iloc[_crt_origin_bar]) if _crt_origin_bar < len(htf_slope) else htf_slope_pct
        _htf_shift = htf_slope_pct - _htf_at_origin  # positive = shifted bullish, negative = shifted bearish

        # Check immediate 15M momentum (last 3 candles)
        if i >= 3:
            _recent_closes = df["close"].iloc[i-2:i+1].values
            _recent_opens = df["open"].iloc[i-2:i+1].values
            _recent_bear_count = sum(1 for o, c in zip(_recent_opens, _recent_closes) if c < o)
            _immediate_bearish = _recent_bear_count >= 2
            _immediate_bullish = _recent_bear_count == 0
        else:
            _immediate_bearish = False
            _immediate_bullish = False

        if direction == "LONG" and _htf_shift < -0.08:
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
                range_lo, range_hi = range_hi, range_lo

        # ── Wick geometry (directive: LIMIT at the average extreme wick of the
        # range, SL just after the wick, TP at the opposite side of the range) ─'''

if old_entry not in content:
    print("ERROR: Could not find entry_price block")
    sys.exit(1)

content = content.replace(old_entry, new_entry, 1)

# Now add the _find_retracement_limit helper function
# Find a good insertion point — before _crt_sniper_trade
helper_func = '''
def _find_retracement_limit(df, i, direction, atr):
    """Find retracement limit price from prev candles (wicks and bodies of sequential legs).
    
    User directive: "Look left in the charts at the wicks and bodies of prev
    sequential legs" to find where price should retrace to.
    
    For LONG: find nearest support below current price
    For SHORT: find nearest resistance above current price
    """
    if i < 5:
        return None
    
    close = float(df["close"].iloc[i])
    
    # Collect recent swing points from the last 10 candles
    candidates = []
    for j in range(max(0, i - 10), i):
        o = float(df["open"].iloc[j])
        h = float(df["high"].iloc[j])
        l = float(df["low"].iloc[j])
        c = float(df["close"].iloc[j])
        body_top = max(o, c)
        body_bot = min(o, c)
        
        if direction == "LONG":
            # Support candidates: wick lows, body bottoms of bullish candles
            candidates.append(l)           # wick low
            candidates.append(body_bot)    # body bottom
            if c > o:  # bullish candle — body bottom is support
                candidates.append(body_bot)
        else:
            # Resistance candidates: wick highs, body tops of bearish candles
            candidates.append(h)           # wick high
            candidates.append(body_top)    # body top
            if c < o:  # bearish candle — body top is resistance
                candidates.append(body_top)
    
    # Also check for swing lows/highs (local pivots)
    for j in range(max(1, i - 8), min(i, len(df) - 1)):
        lo_j = float(df["low"].iloc[j])
        hi_j = float(df["high"].iloc[j])
        if direction == "LONG":
            # Swing low: bar's low is lower than neighbors
            if j > 0 and j < len(df) - 1:
                if lo_j <= float(df["low"].iloc[j-1]) and lo_j <= float(df["low"].iloc[j+1]):
                    candidates.append(lo_j)
        else:
            # Swing high
            if j > 0 and j < len(df) - 1:
                if hi_j >= float(df["high"].iloc[j-1]) and hi_j >= float(df["high"].iloc[j+1]):
                    candidates.append(hi_j)
    
    if not candidates:
        return None
    
    if direction == "LONG":
        # Find nearest support BELOW current price
        supports = [c for c in candidates if c < close - 0.1 * atr]
        if supports:
            return max(supports)  # nearest below
    else:
        # Find nearest resistance ABOVE current price
        resistances = [c for c in candidates if c > close + 0.1 * atr]
        if resistances:
            return min(resistances)  # nearest above
    
    return None

'''

# Insert before _crt_sniper_trade
insert_marker = 'def _crt_sniper_trade(df: pd.DataFrame, i: int, htf_slope_pct: float,'
if insert_marker not in content:
    print("ERROR: Could not find _crt_sniper_trade")
    sys.exit(1)

content = content.replace(insert_marker, helper_func + insert_marker, 1)

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("SUCCESS: HTF re-check + retracement limit logic added to CRT")
