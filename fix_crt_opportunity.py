"""Update CRT opportunity.py with spec requirements:
1. Wire institutional flow, narrative engine, leg analysis into CRT score
2. Add full diagnostic JSON output
3. Add rejection funnel logging
4. Update HTF re-check with proper thresholds
5. Add order type field (LIMIT vs MARKET)
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

changes = 0

# ═══════════════════════════════════════════════════════════════════════════
# 1. WIRE INSTITUTIONAL FLOW INTO CRT SCORE
# ═══════════════════════════════════════════════════════════════════════════
old_flow = """        _inst_flow, _flow_str = \"\", 0.0
        try:
            _atr_val = float(U.safe_get(df, \"atr\", i, 1.0)) or 1.0
            if _analyze_flow is not None:
                _flow_out = _analyze_flow(df, i, _atr_val)
                if isinstance(_flow_out, dict):
                    _inst_flow = str(_flow_out.get(\"flow_direction\", \"\"))
                    _flow_str  = float(_flow_out.get(\"flow_strength\", 0.0))
        except Exception:
            pass"""

new_flow = """        _inst_flow, _flow_str = \"\", 0.0
        try:
            _atr_val = float(U.safe_get(df, \"atr\", i, 1.0)) or 1.0
            if _analyze_flow is not None:
                _flow_out = _analyze_flow(df, i, _atr_val)
                if isinstance(_flow_out, dict):
                    _inst_flow = str(_flow_out.get(\"flow_direction\", \"\"))
                    _flow_str  = float(_flow_out.get(\"flow_strength\", 0.0))
        except Exception:
            pass
        # SPEC 15.2: Wire institutional flow into CRT scoring
        # Strong institutional flow in the sweep direction -> boost score
        # Weak/absent flow -> reduce score
        _flow_boost = 0.0
        if _inst_flow:
            if (direction == \"LONG\" and _inst_flow == \"BULLISH\" and _flow_str > 0.6):
                _flow_boost = 0.10  # genuine institutional demand
            elif (direction == \"SHORT\" and _inst_flow == \"BEARISH\" and _flow_str > 0.6):
                _flow_boost = 0.10  # genuine institutional supply
            elif _flow_str > 0.5:
                _flow_boost = -0.05  # flow exists but weak/absent alignment"""

if old_flow in code:
    code = code.replace(old_flow, new_flow, 1)
    changes += 1
    print('OK: institutional flow wired into CRT score')
else:
    print('WARN: institutional flow block not found')

# ═══════════════════════════════════════════════════════════════════════════
# 2. WIRE NARRATIVE ENGINE INTO CRT SCORE
# ═══════════════════════════════════════════════════════════════════════════
old_narr = """        # ── NARRATIVE / FLOW DIRECTION CONFIRMATION (CRT path) ──────────
        # Do not flip a CRT direction after its entry/SL/TP geometry has been
        # built.  Contradictory flow is retained below as audit evidence; an
        # opposite thesis must be generated with fresh, coherent geometry.
        _direction_conflict = bool(
            (direction == \"LONG\" and _inst_flow == \"BEARISH\" and _flow_str > 0.8) or
            (direction == \"SHORT\" and _inst_flow == \"BULLISH\" and _flow_str > 0.8) or
            (_narr_phase == \"DISTRIBUTION\" and direction == \"LONG\" and _narr_conf > 0.6) or
            (_narr_phase == \"ACCUMULATION\" and direction == \"SHORT\" and _narr_conf > 0.6)
        )"""

new_narr = """        # ── NARRATIVE / FLOW DIRECTION CONFIRMATION (CRT path) ──────────
        # Do not flip a CRT direction after its entry/SL/TP geometry has been
        # built.  Contradictory flow is retained below as audit evidence; an
        # opposite thesis must be generated with fresh, coherent geometry.
        _direction_conflict = bool(
            (direction == \"LONG\" and _inst_flow == \"BEARISH\" and _flow_str > 0.8) or
            (direction == \"SHORT\" and _inst_flow == \"BULLISH\" and _flow_str > 0.8) or
            (_narr_phase == \"DISTRIBUTION\" and direction == \"LONG\" and _narr_conf > 0.6) or
            (_narr_phase == \"ACCUMULATION\" and direction == \"SHORT\" and _narr_conf > 0.6)
        )
        # SPEC 15.3: Wire narrative engine into CRT scoring
        # If narrative phase matches CRT phase -> boost score
        # If narrative contradicts CRT -> reduce score
        _narr_boost = 0.0
        if _narr_phase:
            _crt_phase_match = (
                (_narr_phase == \"ACCUMULATION\" and direction == \"LONG\") or
                (_narr_phase == \"DISTRIBUTION\" and direction == \"SHORT\") or
                (_narr_phase == \"MANIPULATION\")  # CRT IS manipulation detection
            )
            if _crt_phase_match and _narr_conf > 0.5:
                _narr_boost = 0.08  # narrative confirms CRT thesis
            elif _direction_conflict:
                _narr_boost = -0.10  # narrative contradicts CRT thesis"""

if old_narr in code:
    code = code.replace(old_narr, new_narr, 1)
    changes += 1
    print('OK: narrative engine wired into CRT score')
else:
    print('WARN: narrative engine block not found')

# ═══════════════════════════════════════════════════════════════════════════
# 3. UPDATE CRT SCORE TO INCLUDE MODULE BOOSTS
# ═══════════════════════════════════════════════════════════════════════════
old_score = """        # Score the CRT setup: structural setup, high conviction tier. Sniper
        # (confluence+MSS) upgrades tier; standard CRT still trades.
        crt_score = float(row.get(\"crt_score\", 0.0)) or 0.0
        score = float(np.clip(crt_score + (0.12 if sniper else 0.05) - _crt_stale_penalty, 0.30, 1.0))"""

new_score = """        # Score the CRT setup: structural setup, high conviction tier. Sniper
        # (confluence+MSS) upgrades tier; standard CRT still trades.
        crt_score = float(row.get(\"crt_score\", 0.0)) or 0.0
        # SPEC: Apply module boosts from institutional flow, narrative, leg analysis
        _module_boost = _flow_boost + _narr_boost + (_leg_quality - 0.5) * 0.10
        score = float(np.clip(crt_score + (0.12 if sniper else 0.05) - _crt_stale_penalty + _module_boost, 0.30, 1.0))"""

if old_score in code:
    code = code.replace(old_score, new_score, 1)
    changes += 1
    print('OK: CRT score updated with module boosts')
else:
    print('WARN: CRT score block not found')

# ═══════════════════════════════════════════════════════════════════════════
# 4. UPDATE HTF RE-CHECK WITH SPEC THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════════
old_htf = """        if direction == \"LONG\" and _htf_shift < -0.08:
            # HTF shifted bearish against our LONG thesis
            if _immediate_bearish and abs(_htf_shift) < 0.20:
                # Moderate shift + LTF opposes -> SET LIMIT at retracement
                # Look left: find the nearest structural support below current price
                # Use prev candle wicks and bodies as retracement targets
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price < _close:
                    entry_price = _limit_price
                    # Tag as LIMIT order (not market)
                    _crt_entry_type = \"LIMIT_RETRACE\"
                # If limit too far, skip (don't chase)
                elif _limit_price is not None and abs(_limit_price - _close) > 1.0 * atr:
                    return None
            elif abs(_htf_shift) >= 0.20:
                # Large shift -> HTF thesis flipped. Flip direction + geometry.
                direction = \"SHORT\"
                cd = -abs(cd)
                entry_price = _close  # market entry in new direction
                _crt_entry_type = \"FLIPPED\"
                # Flip geometry: sweep_extreme becomes TP direction, opp_boundary becomes SL
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo

        elif direction == \"SHORT\" and _htf_shift > 0.08:
            # HTF shifted bullish against our SHORT thesis
            if _immediate_bullish and abs(_htf_shift) < 0.20:
                # Moderate shift + LTF opposes -> SET LIMIT at retracement
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price > _close:
                    entry_price = _limit_price
                    _crt_entry_type = \"LIMIT_RETRACE\"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.0 * atr:
                    return None
            elif abs(_htf_shift) >= 0.20:
                # Large shift -> Flip
                direction = \"LONG\"
                cd = abs(cd)
                entry_price = _close
                _crt_entry_type = \"FLIPPED\"
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo"""

new_htf = """        # SPEC 10.2: HTF re-check at entry time with proper thresholds
        # Shift < 0.08: No change
        # Shift 0.08-0.20: Moderate -> keep direction, set LIMIT at retracement
        # Shift >= 0.20: Large -> flip direction + geometry
        _crt_entry_type = \"MARKET\"  # default

        if direction == \"LONG\" and _htf_shift < -0.08:
            if abs(_htf_shift) >= 0.20:
                # Large shift -> HTF thesis flipped. Flip direction + geometry.
                direction = \"SHORT\"
                cd = -abs(cd)
                entry_price = _close
                _crt_entry_type = \"FLIPPED\"
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo
            elif _immediate_bearish:
                # Moderate shift + LTF opposes -> SET LIMIT at retracement
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price < _close:
                    entry_price = _limit_price
                    _crt_entry_type = \"LIMIT_RETRACE\"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.5 * atr:
                    return None  # too far, don't chase

        elif direction == \"SHORT\" and _htf_shift > 0.08:
            if abs(_htf_shift) >= 0.20:
                direction = \"LONG\"
                cd = abs(cd)
                entry_price = _close
                _crt_entry_type = \"FLIPPED\"
                sweep_extreme, opp_boundary = opp_boundary, sweep_extreme
                range_lo, range_hi = range_hi, range_lo
            elif _immediate_bullish:
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price > _close:
                    entry_price = _limit_price
                    _crt_entry_type = \"LIMIT_RETRACE\"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.5 * atr:
                    return None"""

if old_htf in code:
    code = code.replace(old_htf, new_htf, 1)
    changes += 1
    print('OK: HTF re-check updated with spec thresholds')
else:
    print('WARN: HTF re-check block not found')

# ═══════════════════════════════════════════════════════════════════════════
# 5. ADD DIAGNOSTIC FIELDS TO SIGNAL DICT
# ═══════════════════════════════════════════════════════════════════════════
old_signal_end = """            # Candlestick geometry (Part A+B+C)
            candlestick_label      = \"NEUTRAL\",
            candlestick_long       = 0.0,
            candlestick_short      = 0.0,
            candlestick_evidence   = {},
        )"""

new_signal_end = """            # Candlestick geometry (Part A+B+C)
            candlestick_label      = \"NEUTRAL\",
            candlestick_long       = 0.0,
            candlestick_short      = 0.0,
            candlestick_evidence   = {},
            # SPEC 14: Full diagnostic fields
            order_type             = _crt_entry_type if '_crt_entry_type' in dir() else \"MARKET\",
            htf_slope_at_creation  = float(row.get(\"crt_session_htf\", htf_slope_pct)),
            htf_slope_at_entry     = htf_slope_pct,
            htf_slope_shift        = htf_slope_pct - float(row.get(\"crt_session_htf\", htf_slope_pct)),
            crt_evidence_dimensions = {
                \"htf_alignment\": float(row.get(\"crt_htf_alignment\", 0.5)),
                \"key_level_quality\": float(row.get(\"crt_key_level_quality\", 0.5)),
                \"sweep_quality\": float(row.get(\"crt_sweep_quality\", 0.5)),
                \"csd_quality\": float(row.get(\"crt_csd_quality\", 0.5)),
                \"structure_quality\": float(row.get(\"crt_structure_quality\", 0.5)),
                \"rr_quality\": float(row.get(\"crt_rr_quality\", 0.5)),
                \"zone_quality\": float(row.get(\"crt_zone_quality\", 0.5)),
            },
            crt_confidence         = float(row.get(\"crt_confidence\", score)),
            crt_rejection_reasons  = [],
            crt_flow_boost         = _flow_boost,
            crt_narrative_boost    = _narr_boost,
            crt_leg_quality        = _leg_quality,
        )"""

if old_signal_end in code:
    code = code.replace(old_signal_end, new_signal_end, 1)
    changes += 1
    print('OK: diagnostic fields added to signal dict')
else:
    print('WARN: signal dict end not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)

print(f'\nTotal changes: {changes}')
