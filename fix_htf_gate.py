"""Remove the HTF blocking gate from CRT sniper.

The spec says: 'Regime should reweight evidence rather than become a universal gate.'
The _tradeability_score already applies HTF penalties (lines 153-168 of opportunity.py).
Adding a blocking gate on top of that is redundant and harmful — it kills trades
that the scoring system would correctly rank lower but still take if they're strong enough.

The HTF slope is already blended into momentum via scoring.py line 150-151:
    htf_l = 0.5 + (htf - 0.5)
    htf_s = 0.5 - (htf - 0.5)
This gives HTF context without blocking.

The user's rule: 'REFINE, NOT REMOVE' — gates should improve direction/entry/TP-SL,
not filter out trades.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and remove the HTF blocking gate we added
# It starts with "ADAPTIVE HTF ALIGNMENT GATE" and ends before "atr = float(U.safe_get"
old_gate_start = content.find("# ADAPTIVE HTF ALIGNMENT GATE")
if old_gate_start < 0:
    print("ERROR: Could not find HTF gate block")
    sys.exit(1)

# Find the end of the gate block (the blank line before "atr = float")
atr_line = content.find("atr = float(U.safe_get", old_gate_start)
if atr_line < 0:
    print("ERROR: Could not find atr line after gate")
    sys.exit(1)

# Go back to find the start of the blank line before atr
gate_block = content[old_gate_start:atr_line]
print(f"Found gate block: {len(gate_block)} chars")

# Replace the gate with a comment explaining why it was removed
new_block = """        # HTF CONTEXT (NOT A GATE): The HTF slope is already blended into
        # momentum via scoring.py (htf_l/htf_s). The _tradeability_score
        # applies graduated penalties for contra-HTF trades (lines 153-168).
        # Per the upgrade spec: 'Regime should reweight evidence rather than
        # become a universal gate.' Missing HTF alignment weakens the setup;
        # it does not kill it when other evidence is strong."""

content = content[:old_gate_start] + new_block + content[atr_line:]

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("SUCCESS: HTF blocking gate removed, replaced with scoring-context comment")
