"""Fix A/V sweep: revert zone, target flat periods, refine detection."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

# ═══════════════════════════════════════════════════════════════════════════
# 1. REVERT ZONE WIDTH: 0.40 → 0.30 ATR (first improvement)
# ═══════════════════════════════════════════════════════════════════════════
print("=== FIX 1: Revert zone width to 0.30 ATR ===")
with open('trading_engine/av_sweep.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Revert V-shape zone
code = code.replace(
    '"zone_top": best[1] + 0.40 * atr,\n                "zone_bot": best[1] - 0.40 * atr,\n            }\n    \n    else:',
    '"zone_top": best[1] + 0.30 * atr,\n                "zone_bot": best[1] - 0.30 * atr,\n            }\n    \n    else:'
)
# Revert A-shape zone
code = code.replace(
    '"zone_top": best[1] + 0.40 * atr,\n                "zone_bot": best[1] - 0.40 * atr,\n            }\n    \n    return None',
    '"zone_top": best[1] + 0.30 * atr,\n                "zone_bot": best[1] - 0.30 * atr,\n            }\n    \n    return None'
)
# Revert retest tolerance
code = code.replace('    tol = 0.4 * atr', '    tol = 0.30 * atr')

print('  OK: Zone width reverted to 0.30 ATR')

with open('trading_engine/av_sweep.py', 'w', encoding='utf-8') as f:
    f.write(code)

# ═══════════════════════════════════════════════════════════════════════════
# 2. REMOVE A/V FROM CRT PATH (don't compete)
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== FIX 2: Remove A/V from CRT path ===")
with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    opp_code = f.read()

# Remove the A/V check inside CRT return
old_crt_av = '''        if _crt_signal is not None:
            # Before returning CRT, check if A/V sweep has a better candidate
            try:
                from .av_sweep import update_av_sweep as _av_update
                _atr_val = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
                _av_cands = _av_update(df, i, _atr_val, registry=registry,
                                       memory=memory, htf_slope_pct=htf_slope_pct)
                if _av_cands:
                    _best_av = max(_av_cands, key=lambda c: c.get("rr", 0))
                    _av_rr = _best_av.get("rr", 0)
                    _crt_rr = _crt_signal.get("structural_rr",
                                 _crt_signal.get("rr", 0))
                    # A/V sweep wins only if its RR is significantly better
                    # AND CRT is not a strong setup (score < 0.6)
                    if (_av_rr > _crt_rr * 1.3 and
                            _crt_signal.get("opportunity_score", 0) < 0.6):
                        # A/V sweep is better — use it
                        _av_dir = _best_av["direction"]
                        _av_entry = _best_av["entry_price"]
                        _av_sl = _best_av["sl"]
                        _av_tp = _best_av["tp"]
                        _av_score = 0.5 + _best_av.get("bonus_score", 0)
                        _crt_signal = dict(
                            bar_idx=int(i), bar_time=df["datetime"].iloc[i],
                            direction=_av_dir, entry_price=_av_entry,
                            stop_loss=_av_sl, take_profit=_av_tp,
                            tp_fill_wait=_av_tp, position_size=1,
                            composite=_av_score * 100, abs_composite=_av_score * 100,
                            opportunity_score=_av_score, setup_tier="MEDIUM",
                            setup_scenario="AV_SWEEP",
                            forced_low_confidence=False, degenerate_forced=False,
                            used_structural_tp=True, setup_state="SCORED",
                            setup_quality=int(round(_av_score * 6)),
                            sweep_type="AV_SWEEP", sweep_reclaim=True,
                            main_regime=main_reg, sub_classifier=sub_clf,
                            regime_score=_av_score,
                            setup_path="AV_SWEEP",
                            htf_bias_at_signal=bias_dir,
                            structural_rr=_av_rr,
                            av_original_level=_best_av.get("original_level", 0),
                            av_sweep_price=_best_av.get("sweep_price", 0),
                            av_sweep_depth=_best_av.get("sweep_depth_atr", 0),
                            av_new_level=_best_av.get("new_level", 0),
                            av_rejection_quality=_best_av.get("rejection_quality", 0),
                        )
            except Exception:
                pass
            return _crt_signal'''

new_crt_av = '''        if _crt_signal is not None:
            return _crt_signal'''

if old_crt_av in opp_code:
    opp_code = opp_code.replace(old_crt_av, new_crt_av, 1)
    print('  OK: A/V removed from CRT path')
else:
    print('  SKIP: CRT+AV block not found (may already be reverted)')

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(opp_code)

# ═══════════════════════════════════════════════════════════════════════════
# 3. ADD FLAT-PERIOD DETECTION TO A/V SWEEP
# ═══════════════════════════════════════════════════════════════════════════
print("\n=== FIX 3: Add flat-period A/V detection ===")
# The key insight: during flat periods, A/V levels exist but aren't being swept.
# We need to detect A/V levels that are ALREADY near price (not requiring a new sweep).
# This is the "retest of existing A/V" pattern — simpler than sweep+retest.

with open('trading_engine/av_sweep.py', 'r', encoding='utf-8') as f:
    av_code = f.read()

# Add a flat-period detector function before update_av_sweep
old_update = '''def update_av_sweep(df: pd.DataFrame, bar: int, atr: float,
                    registry=None, memory=None,
                    htf_slope_pct: float = 0.5) -> List[dict]:'''

new_flat_detect = '''def _detect_flat_period_av(df: pd.DataFrame, bar: int, atr: float,
                          registry=None, htf_slope_pct: float = 0.5) -> List[dict]:
    """Detect A/V retest entries during flat periods (no CRT active).
    
    During flat periods, existing A/V levels act as support/resistance.
    When price approaches an A/V level and shows rejection, it's a valid entry.
    
    This is simpler than the full sweep+retest: just A/V proximity + rejection.
    """
    if bar < 3 or bar >= len(df) or registry is None:
        return []
    
    cl = float(df["close"].iloc[bar])
    hi = float(df["high"].iloc[bar])
    lo = float(df["low"].iloc[bar])
    op = float(df["open"].iloc[bar])
    
    candidates = []
    
    for lid, level in registry.levels.items():
        if level.invalidated:
            continue
        if level.lifecycle.value in ("BROKEN", "INVALID"):
            continue
        if level.level_type.value not in ("A", "V"):
            continue
        if level.formed_bar > bar:
            continue
        
        price = level.price
        zone_top = level.zone_top if hasattr(level, 'zone_top') else price + 0.30 * atr
        zone_bot = level.zone_bot if hasattr(level, 'zone_bot') else price - 0.30 * atr
        
        # Check if price is near this level (within 0.5 ATR)
        dist = abs(cl - price)
        if dist > 0.5 * atr:
            continue
        
        # Check for rejection at this level
        body = abs(cl - op)
        rng = max(hi - lo, 1e-9)
        body_ratio = body / rng
        
        if level.level_type.value == "A":
            # A-level = resistance: look for bearish rejection
            # Price touched zone and closed below
            if hi >= zone_bot and cl <= price:
                rejection = (hi - cl) / rng if rng > 0 else 0
                if rejection > 0.3 or body_ratio < 0.4:  # wick rejection or small body
                    # Entry: SHORT at zone
                    entry = price
                    sl = zone_top + 0.15 * atr
                    # Target: next opposing level or swing low
                    tp = _find_next_target(df, bar, "SHORT", entry, atr)
                    if tp and entry > tp:
                        risk = sl - entry
                        reward = entry - tp
                        rr = reward / risk if risk > 0 else 0
                        if rr >= 1.0:
                            candidates.append({
                                "direction": "SHORT",
                                "entry_price": entry,
                                "sl": sl,
                                "tp": tp,
                                "rr": rr,
                                "original_level": price,
                                "original_type": "A",
                                "sweep_price": hi,
                                "sweep_depth_atr": (hi - price) / atr if atr > 0 else 0,
                                "new_level": price,
                                "new_level_type": "A",
                                "rejection_quality": float(np.clip(rejection, 0, 1)),
                                "bonus_score": 0.05 if htf_slope_pct < 0.55 else 0,
                                "source": "FLAT_RETEST",
                            })
        
        elif level.level_type.value == "V":
            # V-level = support: look for bullish rejection
            if lo <= zone_top and cl >= price:
                rejection = (cl - lo) / rng if rng > 0 else 0
                if rejection > 0.3 or body_ratio < 0.4:
                    entry = price
                    sl = zone_bot - 0.15 * atr
                    tp = _find_next_target(df, bar, "LONG", entry, atr)
                    if tp and tp > entry:
                        risk = entry - sl
                        reward = tp - entry
                        rr = reward / risk if risk > 0 else 0
                        if rr >= 1.0:
                            candidates.append({
                                "direction": "LONG",
                                "entry_price": entry,
                                "sl": sl,
                                "tp": tp,
                                "rr": rr,
                                "original_level": price,
                                "original_type": "V",
                                "sweep_price": lo,
                                "sweep_depth_atr": (price - lo) / atr if atr > 0 else 0,
                                "new_level": price,
                                "new_level_type": "V",
                                "rejection_quality": float(np.clip(rejection, 0, 1)),
                                "bonus_score": 0.05 if htf_slope_pct > 0.45 else 0,
                                "source": "FLAT_RETEST",
                            })
    
    # Deduplicate: keep best RR per direction
    seen = {}
    for c in candidates:
        d = c["direction"]
        if d not in seen or c["rr"] > seen[d]["rr"]:
            seen[d] = c
    return list(seen.values())


def update_av_sweep(df: pd.DataFrame, bar: int, atr: float,
                    registry=None, memory=None,
                    htf_slope_pct: float = 0.5) -> List[dict]:'''

if old_update in av_code:
    av_code = av_code.replace(old_update, new_flat_detect, 1)
    print('  OK: Flat-period A/V detector added')
else:
    print('  SKIP: update_av_sweep not found')

# Also update the main update_av_sweep to call the flat detector as fallback
old_fallback = '''    except Exception:
        pass  # A/V sweep unavailable, continue to baseline'''

# Find the end of the main detection loop and add flat-period fallback
old_end = '''        candidates.append(cand.to_dict())
    
    return candidates'''

new_end = '''        candidates.append(cand.to_dict())
    
    # ── Flat-period fallback: if no sweep+retest found, check for A/V retests ──
    if not candidates:
        flat_cands = _detect_flat_period_av(df, bar, atr, registry, htf_slope_pct)
        for fc in flat_cands:
            # Skip if zone-hot (A/V-specific)
            if memory is not None and memory.av_zone_hot(
                    fc["direction"], fc["entry_price"], bar=bar):
                continue
            candidates.append(fc)
    
    return candidates'''

if old_end in av_code:
    av_code = av_code.replace(old_end, new_end, 1)
    print('  OK: Flat-period fallback wired into main update')
else:
    print('  SKIP: main update end not found')

with open('trading_engine/av_sweep.py', 'w', encoding='utf-8') as f:
    f.write(av_code)

print('\n=== All fixes applied ===')
