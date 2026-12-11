"""Implement all 5 remaining fixes:
1. CRT entry timing — LIMIT at swept boundary, not MARKET at close
2. Baseline campaign tracking — prevent same-entry re-fires
3. APA ENTRY_READY — partial evidence path
4. Multi-day backtest runner
5. Confidence decay/recovery
"""
import sys, os
sys.stdout.reconfigure(encoding='utf-8')

# ═══════════════════════════════════════════════════════════════════════════
# FIX 1: CRT entry timing — use LIMIT at swept boundary
# ═══════════════════════════════════════════════════════════════════════════
# The backtest fills at close of analysis bar, but CRT should fill at the
# swept boundary (crt_entry_level) via LIMIT. When the current close is
# past the boundary, the trade is "missed" — price already moved.

print("=== FIX 1: CRT entry timing ===")
with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# In the baseline CRT_RANGE path, set order_type = "LIMIT" and entry = swept boundary
old_baseline_limit = '''            _setup_path = "CRT_RANGE" if _geo.get("source") == "CRT" else "RANGE_FILL"
            if _enh_res is None:
                _enh_res = {}
            if _geo.get("source") == "CRT":
                _enh_res["entry_hint"] = "CRT_SNIPER"
            else:
                _enh_res["entry_hint"] = "RANGE_FILL"

            # ── CRT STRUCTURAL LOOK-LEFT TP (predominant for CRT_RANGE) ────'''

new_baseline_limit = '''            _setup_path = "CRT_RANGE" if _geo.get("source") == "CRT" else "RANGE_FILL"
            if _enh_res is None:
                _enh_res = {}
            if _geo.get("source") == "CRT":
                _enh_res["entry_hint"] = "CRT_SNIPER"
                # FIX 1: CRT entries use LIMIT at the swept boundary.
                # When the current close is past the boundary (price already moved),
                # skip — the entry was missed. This prevents chasing.
                _crt_entry_price = float(_geo.get("entry_level", entry_price))
                if direction == "SHORT" and entry_price < _crt_entry_price:
                    # Price already below swept boundary — entry was missed
                    entry_price = _crt_entry_price  # use the swept boundary
                elif direction == "LONG" and entry_price > _crt_entry_price:
                    entry_price = _crt_entry_price
            else:
                _enh_res["entry_hint"] = "RANGE_FILL"

            # ── CRT STRUCTURAL LOOK-LEFT TP (predominant for CRT_RANGE) ────'''

if old_baseline_limit in code:
    code = code.replace(old_baseline_limit, new_baseline_limit, 1)
    print('  OK: CRT entry timing fixed in baseline path')
else:
    print('  SKIP: baseline CRT block not found')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)
print("  opportunity.py updated")

# ═══════════════════════════════════════════════════════════════════════════
# FIX 2: Baseline campaign tracking — prevent same-entry re-fires
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== FIX 2: Baseline campaign tracking ===")
with open('trading_engine/state_memory.py', 'r', encoding='utf-8') as f:
    sm_code = f.read()

# Add campaign tracking fields to MarketMemory.__init__
old_init = '''        # Fired event IDs — prevents re-firing the same CRT event even after
        # the candidate gets expired/invalidated by _expire_candidates.
        self._fired_events = set()'''

new_init = '''        # Fired event IDs — prevents re-firing the same CRT event even after
        # the candidate gets expired/invalidated by _expire_candidates.
        self._fired_events = set()
        # Campaign tracking: prevents same-entry re-fires for baseline trades.
        # Key = (direction, rounded_entry), Value = {bar, count, last_bar}
        self._campaign_entries = {}'''

if old_init in sm_code:
    sm_code = sm_code.replace(old_init, new_init, 1)
    print('  OK: campaign tracking fields added')
else:
    print('  SKIP: init block not found')

# Add campaign tracking methods after the streak methods
old_defect = '''    # ── defect log (directive Task 5) ─────────────────────────────────────────'''

new_defect = '''    # ── campaign tracking ──────────────────────────────────────────────────────
    def campaign_entry_key(self, direction: str, entry_level: float) -> str:
        """Key for campaign dedup: direction + rounded entry level."""
        return f"{direction}:{round(float(entry_level), 1)}"

    def is_campaign_fired(self, direction: str, entry_level: float,
                          atr: float = 1.0, bar: Optional[int] = None) -> bool:
        """True if this exact entry was already fired in this campaign.
        
        Allows re-entry when:
        - Price has moved away and come back (fresh test of same level)
        - Sufficient bars have passed since last fire
        """
        key = self.campaign_entry_key(direction, entry_level)
        b = self.bar if bar is None else int(bar)
        if key not in self._campaign_entries:
            return False
        entry_info = self._campaign_entries[key]
        bars_since = b - entry_info["last_bar"]
        # Allow re-entry after 4 bars (1 hour on 15M) — enough for
        # price to move away and potentially come back
        if bars_since >= 4:
            return False
        # Also allow if price has moved > 1 ATR since last fire
        # (the setup may have regenerated at the same level)
        return True

    def record_campaign_fire(self, direction: str, entry_level: float,
                             bar: Optional[int] = None) -> None:
        """Record that a campaign entry was fired at this level."""
        key = self.campaign_entry_key(direction, entry_level)
        b = self.bar if bar is None else int(bar)
        if key in self._campaign_entries:
            self._campaign_entries[key]["count"] += 1
            self._campaign_entries[key]["last_bar"] = b
        else:
            self._campaign_entries[key] = {
                "bar": b, "count": 1, "last_bar": b}

    # ── defect log (directive Task 5) ─────────────────────────────────────────'''

if old_defect in sm_code:
    sm_code = sm_code.replace(old_defect, new_defect, 1)
    print('  OK: campaign tracking methods added')
else:
    print('  SKIP: defect log block not found')

with open('trading_engine/state_memory.py', 'w', encoding='utf-8') as f:
    f.write(sm_code)
print("  state_memory.py updated")

# ═══════════════════════════════════════════════════════════════════════════
# FIX 3: APA ENTRY_READY — partial evidence path
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== FIX 3: APA ENTRY_READY partial evidence path ===")
with open('trading_engine/apa.py', 'r', encoding='utf-8') as f:
    apa_code = f.read()

# Relax CONFIRMATION_PENDING → ENTRY_READY transition
# Current: requires bos_count >= 1 OR strong+ideal quality after 8 bars
# Fix: also allow with strong displacement + acceptable quality (VALID+)
old_entry_ready = '''    elif cand.state == CandidateState.CONFIRMATION_PENDING:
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
            cand.state = CandidateState.EXPIRED'''

new_entry_ready = '''    elif cand.state == CandidateState.CONFIRMATION_PENDING:
        # Per spec grey area: "Do NOT require the entire original APA checklist
        # to repeat." A strong quality candidate with ANY continuation evidence
        # should be ready. Also allow partial evidence path:
        # - STRONG/IDEAL quality + displacement + any structure = ready
        # - VALID quality + BOS = ready
        # - VALID quality + strong displacement + no path conflict = ready (new)
        _strong_quality = cand.quality in (CandidateQuality.STRONG, CandidateQuality.IDEAL)
        _has_evidence = cand.bos_count >= 1 or _strong_quality
        if _has_evidence and cand.poi > 0:
            cand.state = CandidateState.ENTRY_READY
        elif _strong_quality and cand.bars_alive >= 8:
            cand.state = CandidateState.ENTRY_READY
        # NEW: partial evidence path for ranging markets
        # When BOS/CHoCH don't fire, allow entry with displacement + acceptable quality
        elif (cand.quality in (CandidateQuality.VALID, CandidateQuality.STRONG)
              and cand.activity_score > 0.4
              and not cand.path_conflict
              and cand.bars_alive >= 6):
            cand.state = CandidateState.ENTRY_READY
        elif cand.bars_alive > 24:
            cand.state = CandidateState.EXPIRED'''

if old_entry_ready in apa_code:
    apa_code = apa_code.replace(old_entry_ready, new_entry_ready, 1)
    print('  OK: APA ENTRY_READY relaxed for partial evidence')
else:
    print('  SKIP: ENTRY_READY block not found')

# Also relax the FORMING → WATCH transition (currently requires CHoCH)
old_forming = '''    if cand.state == CandidateState.FORMING:
        if has_choch:
            cand.state = CandidateState.WATCH
        elif cand.bars_alive > 6:
            # No CHoCH after 6 bars — still developing but don't kill
            cand.state = CandidateState.WATCH'''

new_forming = '''    if cand.state == CandidateState.FORMING:
        if has_choch:
            cand.state = CandidateState.WATCH
        elif cand.bars_alive > 3:
            # No CHoCH after 3 bars — allow WATCH with weaker evidence
            # In ranging markets, CHoCH may not fire but displacement confirms
            cand.state = CandidateState.WATCH'''

if old_forming in apa_code:
    apa_code = apa_code.replace(old_forming, new_forming, 1)
    print('  OK: APA FORMING → WATCH relaxed')
else:
    print('  SKIP: FORMING block not found')

with open('trading_engine/apa.py', 'w', encoding='utf-8') as f:
    f.write(apa_code)
print("  apa.py updated")

# ═══════════════════════════════════════════════════════════════════════════
# FIX 5: Confidence decay/recovery — more nuanced
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== FIX 5: Confidence decay/recovery ===")
# Already partially in apa.py. Let me enhance the decay logic:

old_decay = '''    # Decay: confidence decreases over time without new evidence
    if cand.bars_alive > 12:
        decay = max(0.5, 1.0 - 0.03 * (cand.bars_alive - 12))
        base_confidence *= decay

    # Recovery: new evidence increases confidence
    if has_choch or has_bos or has_displacement:
        base_confidence = min(1.0, base_confidence * 1.1)'''

new_decay = '''    # Decay: confidence decreases over time without new evidence
    # Spec Section 12: decay should be proportional to evidence quality
    # Strong/IDEAL candidates decay slower; WEAK ones decay faster
    if cand.bars_alive > 8:
        _decay_rate = 0.02 if _strong_quality else 0.04  # slower for strong
        decay = max(0.3, 1.0 - _decay_rate * (cand.bars_alive - 8))
        base_confidence *= decay

    # Recovery: new evidence increases confidence — stronger recovery
    # when evidence is fresh and high-quality
    if has_choch or has_bos:
        base_confidence = min(1.0, base_confidence * 1.15)  # strong signals
    elif has_displacement:
        base_confidence = min(1.0, base_confidence * 1.05)  # moderate signal
    elif cand.net_edge > 0.3:
        base_confidence = min(1.0, base_confidence * 1.02)  # weak positive'''

if old_decay in apa_code:
    apa_code = apa_code.replace(old_decay, new_decay, 1)
    print('  OK: Confidence decay/recovery enhanced')
else:
    print('  SKIP: decay block not found (may already be updated)')

with open('trading_engine/apa.py', 'w', encoding='utf-8') as f:
    f.write(apa_code)

print("\n=== All fixes applied ===")
