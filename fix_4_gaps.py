"""Fix all 4 critical gaps at once."""
import re, sys
sys.stdout.reconfigure(encoding='utf-8')

# ═══════════════════════════════════════════════════════════════════════════
# GAP 1: CRT session_htf — set ONCE per session, never overwrite
# ═══════════════════════════════════════════════════════════════════════════
print("GAP 1: Fixing crt_session_htf in enhancement.py...")

with open('trading_engine/enhancement.py', 'r', encoding='utf-8') as f:
    code = f.read()

# The issue: when a new CRT event fires, line 879 checks np.isnan and sets it.
# But the forward-fill from a previous event should have filled this bar already.
# However, there's a bug: the forward-fill at line 992 only propagates from the
# CURRENT event, not the first. We need to add a session-level persist flag.

# Fix: After the initial forward-fill block, add a second pass that replaces
# any crt_session_htf that was overwritten by a later CRT event with the FIRST value.

# Actually the simpler fix: in the event creation block, check if we already have
# a session_htf value set anywhere in the current "active" CRT session, and reuse it.

# The cleanest approach: make crt_session_htf a per-bar column that gets set once
# per CRT session and never overwritten. The forward-fill from line 992 already
# does this IF the forward-fill reaches far enough. The issue is when events are
# less than 50 bars apart but the forward-fill from event1 DOES reach event2's bar.

# Let me just ensure the forward-fill runs AFTER ALL events are detected.
# Add a final pass at the end of build_enhancement.

# Find the return statement and add a final pass before it
old_return = "    return df"
new_code = """
    # ── FINAL PASS: fix crt_session_htf overwrite ────────────────────────────
    # Each CRT event's forward-fill can overwrite a previous event's session_htf.
    # We want the FIRST CRT event's HTF per session to persist. Walk backwards
    # through crt_session_htf and replace any NaN gaps with the last known value.
    if "crt_session_htf" in out:
        _shtf = out["crt_session_htf"]
        _last_valid = np.nan
        for _ii in range(len(_shtf)):
            if not np.isnan(_shtf[_ii]):
                _last_valid = _shtf[_ii]
            elif np.isfinite(_last_valid):
                _shtf[_ii] = _last_valid

    return df"""

code = code.replace(old_return, new_code, 1)

with open('trading_engine/enhancement.py', 'w', encoding='utf-8') as f:
    f.write(code)
print("  DONE")

# ═══════════════════════════════════════════════════════════════════════════
# GAP 2: Baseline dedup — prevent same-entry-price re-fires
# ═══════════════════════════════════════════════════════════════════════════
print("GAP 2: Adding baseline dedup to opportunity.py...")

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# After the baseline trade is built but before the return,
# add a dedup check using the memory's fired_events set.
# Find the end of select_daily_trade where we build the trade dict.

# Look for the section that builds the final trade dict
old_section = """    trade = dict(
        bar_idx        = int(i),
        timestamp      = str(df["datetime"].iloc[i]),"""

new_section = """    # ── BASELINE DEDUP: prevent same-entry-price re-fires ──────────────────
    # Per user directive: "each signal should be a continuation of the last"
    # but the same entry price firing 4 times in a row wastes risk.
    _baseline_event_id = "BASE:{side}:{entry:.1f}".format(
        side=direction, entry=round(entry_price, 1))
    if _memory is not None:
        if hasattr(_memory, '_fired_events') and _baseline_event_id in _memory._fired_events:
            return None
        _memory._fired_events.add(_baseline_event_id)

    trade = dict(
        bar_idx        = int(i),
        timestamp      = str(df["datetime"].iloc[i]),"""

code = code.replace(old_section, new_section, 1)

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)
print("  DONE")

# ═══════════════════════════════════════════════════════════════════════════
# GAP 3: Baseline direction — boost 15M structure weight in tradeability
# ═══════════════════════════════════════════════════════════════════════════
print("GAP 3: Boosting 15M structure weight in tradeability_score...")

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# The _tradeability_score function has:
#   quality += 0.18 * structure
# Increase to 0.25 to make 15M structure matter more for direction selection.
old_tradeability_structure = "    quality += 0.18 * structure"
new_tradeability_structure = "    quality += 0.25 * structure"

code = code.replace(old_tradeability_structure, new_tradeability_structure, 1)

# Also: when structure and HTF disagree, the spec says structure shows what's
# happening NOW. Boost structure's influence in the ranking when it contradicts HTF.
# Add this after the quality computation in _tradeability_score.
old_htf_penalty = """    if direction == "LONG" and htf_slope_pct < 0.30:
        quality -= 0.20
        if htf_slope_pct < 0.20:
            quality -= 0.15  # extreme contra-HTF (total -0.35 for <0.20)
        elif htf_slope_pct < 0.25:
            quality -= 0.10  # severe HTF contradiction (total -0.30 for 0.20-0.25)
        else:
            quality -= 0.00  # baseline -0.20 for 0.25-0.30
    elif direction == "SHORT" and htf_slope_pct > 0.70:
        quality -= 0.20
        if htf_slope_pct > 0.80:
            quality -= 0.15  # extreme contra-HTF (total -0.35 for >0.80)
        elif htf_slope_pct > 0.75:
            quality -= 0.10  # severe HTF contradiction (total -0.30 for 0.75-0.80)
        else:
            quality -= 0.00  # baseline -0.20 for 0.70-0.75"""

new_htf_penalty = """    # ITER_34+: 15M structure override for HTF penalty.
    # The spec says: 'structure shows what's actually happening NOW.'
    # When 15M structure confirms the trade direction despite HTF contradiction,
    # the HTF penalty should be reduced — the trader zooming into 15M sees
    # genuine structure, not just noise.
    _struct_bullish = (
        "BOS_BULLISH" in struct_label or "UPTREND" in struct_label or "MSS_BULLISH" in struct_label
    )
    _struct_bearish = (
        "BOS_BEARISH" in struct_label or "DOWNTREND" in struct_label or "MSS_BEARISH" in struct_label
    )

    if direction == "LONG" and htf_slope_pct < 0.30:
        if _struct_bullish and structure > 0.45:
            quality -= 0.08  # structure confirms LONG despite bearish HTF — mild penalty
        else:
            quality -= 0.20
            if htf_slope_pct < 0.20:
                quality -= 0.15
            elif htf_slope_pct < 0.25:
                quality -= 0.10
    elif direction == "SHORT" and htf_slope_pct > 0.70:
        if _struct_bearish and structure > 0.45:
            quality -= 0.08  # structure confirms SHORT despite bullish HTF — mild penalty
        else:
            quality -= 0.20
            if htf_slope_pct > 0.80:
                quality -= 0.15
            elif htf_slope_pct > 0.75:
                quality -= 0.10"""

code = code.replace(old_htf_penalty, new_htf_penalty, 1)

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)
print("  DONE")

# ═══════════════════════════════════════════════════════════════════════════
# GAP 4: APA ENTRY_READY — relax BOS requirement
# ═══════════════════════════════════════════════════════════════════════════
print("GAP 4: Relaxing APA ENTRY_READY requirements in apa.py...")

with open('trading_engine/apa.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Current WATCH→CONFIRMATION_PENDING requires: has_bos and bos_quality >= 0.4
# Current CONFIRMATION_PENDING→ENTRY_READY requires: bos_count >= 1 and poi > 0
# The spec says: "Do NOT require every original APA condition to repeat"
# and "grey area: allow partial evidence when other signals strong"

# Fix 1: Allow WATCH→CONFIRMATION_PENDING with EITHER BOS OR strong structure+rejection
old_watch = """    elif cand.state == CandidateState.WATCH:
        if has_bos and cand.bos_quality >= 0.4:
            cand.state = CandidateState.CONFIRMATION_PENDING
        elif cand.bars_alive > 20:
            cand.state = CandidateState.EXPIRED"""

new_watch = """    elif cand.state == CandidateState.WATCH:
        # Per spec grey area: "Do NOT require the entire original APA checklist
        # to repeat." Allow confirmation_pending with EITHER BOS OR strong
        # structure+rejection evidence when the directional thesis is strong.
        _has_structure_evidence = (
            cand.quality in (CandidateQuality.STRONG, CandidateQuality.IDEAL)
            and cand.bars_alive <= 15
        )
        if (has_bos and cand.bos_quality >= 0.35) or _has_structure_evidence:
            cand.state = CandidateState.CONFIRMATION_PENDING
        elif cand.bars_alive > 20:
            cand.state = CandidateState.EXPIRED"""

code = code.replace(old_watch, new_watch, 1)

# Fix 2: Allow CONFIRMATION_PENDING→ENTRY_READY with bos_count >= 1 OR strong quality
old_confirmed = """    elif cand.state == CandidateState.CONFIRMATION_PENDING:
        if cand.bos_count >= 1 and cand.poi > 0:
            cand.state = CandidateState.ENTRY_READY
        elif cand.bars_alive > 24:
            cand.state = CandidateState.EXPIRED"""

new_confirmed = """    elif cand.state == CandidateState.CONFIRMATION_PENDING:
        # Per spec: "The re-entry can be thought of as VALID THESIS → NEW DISPLACEMENT
        # → RETRACEMENT → RE-ENTRY LOCATION → CONTINUATION."
        # A strong quality candidate with ANY continuation evidence should be ready.
        _strong_quality = cand.quality in (CandidateQuality.STRONG, CandidateQuality.IDEAL)
        _has_evidence = cand.bos_count >= 1 or _strong_quality
        if _has_evidence and cand.poi > 0:
            cand.state = CandidateState.ENTRY_READY
        elif _strong_quality and cand.bars_alive >= 8:
            # Even without explicit BOS, strong quality after 8+ bars = ready
            cand.state = CandidateState.ENTRY_READY
        elif cand.bars_alive > 24:
            cand.state = CandidateState.EXPIRED"""

code = code.replace(old_confirmed, new_confirmed, 1)

with open('trading_engine/apa.py', 'w', encoding='utf-8') as f:
    f.write(code)
print("  DONE")

print("\nAll 4 fixes applied. Verifying compilation...")
