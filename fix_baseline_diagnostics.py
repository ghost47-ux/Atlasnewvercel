"""Add diagnostic fields to baseline trade dict."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Add diagnostic fields to the baseline trade dict
old = '''        # Candlestick geometry (Part A+B+C from Exhaustion Build Prompt)
        candlestick_label      = detail.get("candlestick_label", "NEUTRAL"),
        candlestick_long       = detail.get("candlestick_long", 0.0),
        candlestick_short      = detail.get("candlestick_short", 0.0),
        candlestick_evidence   = detail.get("candlestick_evidence", {}),
    )
    return _baseline_trade'''

new = '''        # Candlestick geometry (Part A+B+C from Exhaustion Build Prompt)
        candlestick_label      = detail.get("candlestick_label", "NEUTRAL"),
        candlestick_long       = detail.get("candlestick_long", 0.0),
        candlestick_short      = detail.get("candlestick_short", 0.0),
        candlestick_evidence   = detail.get("candlestick_evidence", {}),
        # SPEC 14: Diagnostic fields for ALL paths (including CRT_RANGE via baseline)
        order_type             = _setup_path,
        htf_slope_at_creation  = htf_slope_pct,
        htf_slope_at_entry     = htf_slope_pct,
        htf_slope_shift        = 0.0,
        crt_evidence_dimensions = {
            "htf_alignment": float(detail.get("htf_alignment", 0.5)),
            "key_level_quality": float(detail.get("key_level_quality", 0.5)),
            "sweep_quality": float(detail.get("sweep_quality", 0.5)),
            "csd_quality": float(detail.get("csd_quality", 0.5)),
            "structure_quality": float(detail.get("structure_quality", 0.5)),
            "rr_quality": float(detail.get("rr_quality", 0.5)),
            "zone_quality": float(detail.get("zone_quality", 0.5)),
        },
        crt_confidence         = score,
        crt_rejection_reasons  = [],
        crt_flow_boost         = 0.0,
        crt_narrative_boost    = 0.0,
        crt_leg_quality        = _leg_quality,
        crt_key_level_type     = str(detail.get("sweep_type", "")),
        crt_key_level_fresh    = False,
    )
    return _baseline_trade'''

if old in code:
    code = code.replace(old, new, 1)
    print('OK: diagnostic fields added to baseline trade dict')
else:
    print('FAIL: baseline trade dict end not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)
