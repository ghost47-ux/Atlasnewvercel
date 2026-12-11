"""Fix CRT staleness check and formatting issue."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix the broken formatting where comment runs into atr line
old = """        # Per the upgrade spec: 'Regime should reweight evidence rather than\n        # become a universal gate.' Missing HTF alignment weakens the setup;\n        # it does not kill it when other evidence is strong.atr = float(U.safe_get(df, \"atr\", i, 1.0)) or 1.0"""

new = """        # Per the upgrade spec: 'Regime should reweight evidence rather than\n        # become a universal gate.' Missing HTF alignment weakens the setup;\n        # it does not kill it when other evidence is strong.\n\n        # CRT STALENESS CHECK: If the HTF slope has shifted significantly since\n        # the CRT event was created, the original thesis is invalid. Per spec:\n        # 'A stale event whose story died must not trade.' The CRT direction was\n        # baked at creation time — if the market has moved against it, the setup\n        # is no longer valid. Use a shift threshold (not a gate): small shifts\n        # weaken, large shifts kill.\n        _crt_formed_bar = int(row.get(\"crt_formed_bar\", i))\n        if _crt_formed_bar < i and _crt_formed_bar >= 0:\n            _bars_since_formed = i - _crt_formed_bar\n            _htf_at_formed = float(htf_slope.iloc[_crt_formed_bar]) if _crt_formed_bar < len(htf_slope) else htf_slope_pct\n            _htf_shift = abs(htf_slope_pct - _htf_at_formed)\n            # If >8 bars old AND slope shifted >0.15, thesis is stale\n            if _bars_since_formed > 8 and _htf_shift > 0.15:\n                return None\n            # If >15 bars old AND slope shifted >0.08, thesis is stale\n            if _bars_since_formed > 15 and _htf_shift > 0.08:\n                return None\n\n        atr = float(U.safe_get(df, \"atr\", i, 1.0)) or 1.0"""

if old not in content:
    print("ERROR: Could not find old text")
    # Try to find partial
    if 'strong.atr' in content:
        print("  Found 'strong.atr' (broken formatting)")
    sys.exit(1)

content = content.replace(old, new, 1)

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("SUCCESS: CRT staleness check added + formatting fixed")
