"""Update CRT HTF gate to use slope as primary indicator."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    content = f.read()

old_gate = '''        # ADAPTIVE HTF ALIGNMENT GATE: blocks CRT trades that clearly
        # contradict the 4H trend direction. Uses slope with hysteresis band
        # to avoid the neutral zone (0.40-0.60) where direction is ambiguous.
        # Also checks the most recent 4H candle for local confirmation.
        htf_s = htf_slope_pct
        # Check the most recent 4H candle direction (local, not lagging)
        try:
            if 'mtf_4h_close' in df.columns:
                _h4c = float(df['mtf_4h_close'].iloc[i])
                _h4o = float(df['mtf_4h_open'].iloc[i])
            else:
                _h4c, _h4o = 0, 0
        except Exception:
            _h4c, _h4o = 0, 0
        local_4h_bull = _h4c > _h4o if (_h4c + _h4o) > 0 else (htf_s > 0.50)
        # Slope CLEARLY bearish OR local 4H is bearish = don't go LONG
        if direction == "LONG" and htf_s < 0.40:
            return None
        if direction == "LONG" and not local_4h_bull and htf_s < 0.55:
            return None
        # Slope CLEARLY bullish OR local 4H is bullish = don't go SHORT
        if direction == "SHORT" and htf_s > 0.60:
            return None
        if direction == "SHORT" and local_4h_bull and htf_s > 0.45:
            return None'''

new_gate = '''        # ADAPTIVE HTF ALIGNMENT GATE: uses the rolling slope percentile as
        # primary direction indicator. The 4H candle direction (htf4_bull) is
        # stale within a session (same candle all day). The slope captures the
        # actual momentum shift. Uses hysteresis band to avoid false signals
        # in the neutral zone.
        htf_s = htf_slope_pct
        # Use the htf4_bull column (from raw 4H data, not MTF lagging)
        try:
            _htf4_bull = bool(df['htf4_bull'].iloc[i]) if 'htf4_bull' in df.columns else (htf_s > 0.50)
        except Exception:
            _htf4_bull = htf_s > 0.50
        # LONG blocked when: slope < 0.45 (bearish momentum) OR
        # slope neutral (0.45-0.55) + htf4_bull = False
        if direction == "LONG" and htf_s < 0.45:
            return None
        if direction == "LONG" and not _htf4_bull and htf_s < 0.55:
            return None
        # SHORT blocked when: slope > 0.55 (bullish momentum) OR
        # slope neutral (0.45-0.55) + htf4_bull = True
        if direction == "SHORT" and htf_s > 0.55:
            return None
        if direction == "SHORT" and _htf4_bull and htf_s > 0.45:
            return None'''

if old_gate not in content:
    print("ERROR: old gate not found")
    # Try to find partial
    if 'ADAPTIVE HTF ALIGNMENT GATE' in content:
        print("  Found ADAPTIVE HTF ALIGNMENT GATE header")
    if 'htf_s < 0.40' in content:
        print("  Found old threshold 0.40")
    sys.exit(1)

content = content.replace(old_gate, new_gate, 1)

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("SUCCESS: CRT HTF gate updated to use slope as primary indicator")
