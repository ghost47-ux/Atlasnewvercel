"""Fix A/V sweep: deduplicate levels, always check flat-period."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/av_sweep.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Fix 1: Deduplicate A/V levels before scanning
old_find = '''def _find_av_levels(registry, bar: int) -> List[Tuple[str, float, float, str]]:
    """Find active A/V levels from the registry.
    
    Returns list of (level_id, price, zone_top, level_type_str).
    """
    if registry is None:
        return []
    
    results = []
    for lid, level in registry.levels.items():
        if level.invalidated:
            continue
        if level.lifecycle.value in ("BROKEN", "INVALID"):
            continue
        if level.level_type.value not in ("A", "V"):
            continue
        # Only use levels formed at or before this bar
        if level.formed_bar > bar:
            continue
        # Only use levels within 3 ATR of current price
        cl = float(level.price)
        results.append((lid, level.price, level.zone_top, level.level_type.value))
    
    # Limit to nearest 10 levels to avoid slow scan
    return results[:10]'''

new_find = '''def _find_av_levels(registry, bar: int) -> List[Tuple[str, float, float, str]]:
    """Find active A/V levels from the registry, deduplicated.
    
    Returns list of (level_id, price, zone_top, level_type_str).
    Deduplicates by price (within 0.1 ATR) — keeps highest quality.
    """
    if registry is None:
        return []
    
    raw = []
    for lid, level in registry.levels.items():
        if level.invalidated:
            continue
        if level.lifecycle.value in ("BROKEN", "INVALID"):
            continue
        if level.level_type.value not in ("A", "V"):
            continue
        if level.formed_bar > bar:
            continue
        raw.append((lid, level.price, level.zone_top, level.level_type.value, level.quality))
    
    # Sort by quality descending
    raw.sort(key=lambda x: x[4], reverse=True)
    
    # Deduplicate: keep one per price cluster (within 0.5 ATR)
    results = []
    seen_prices = []
    for lid, price, zt, lt, q in raw:
        is_dup = any(abs(price - sp) < 0.5 for sp in seen_prices)
        if not is_dup:
            results.append((lid, price, zt, lt))
            seen_prices.append(price)
        if len(results) >= 10:
            break
    
    return results'''

if old_find in code:
    code = code.replace(old_find, new_find, 1)
    print('OK: A/V levels deduplicated')

# Fix 2: Always merge flat-period candidates (not just as fallback)
old_merge = '''    # ── Flat-period fallback: if no sweep+retest found, check for A/V retests ──
    if not candidates:
        flat_cands = _detect_flat_period_av(df, bar, atr, registry, htf_slope_pct)
        for fc in flat_cands:
            # Skip if zone-hot (A/V-specific)
            if memory is not None and memory.av_zone_hot(
                    fc["direction"], fc["entry_price"], bar=bar):
                continue
            candidates.append(fc)'''

new_merge = '''    # ── Always check flat-period A/V retests ──────────────────────────
    flat_cands = _detect_flat_period_av(df, bar, atr, registry, htf_slope_pct)
    for fc in flat_cands:
        # Skip if zone-hot (A/V-specific)
        if memory is not None and memory.av_zone_hot(
                fc["direction"], fc["entry_price"], bar=bar):
            continue
        # Skip if already have a candidate at this entry price
        existing_prices = [c.get("entry_price", 0) for c in candidates]
        if fc["entry_price"] not in existing_prices:
            candidates.append(fc)'''

if old_merge in code:
    code = code.replace(old_merge, new_merge, 1)
    print('OK: Flat-period candidates always merged')

with open('trading_engine/av_sweep.py', 'w', encoding='utf-8') as f:
    f.write(code)

print('Done')
