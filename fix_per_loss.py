"""Per-loss surgical fixes — one targeted change per failure class.

Fix A (#288-class): Sweep ACCEPTANCE guard. A-level swept by a bar that
    closes far beyond the level with a large body = breakout acceptance,
    NOT a sweep-and-reject. Skip opposite-direction setups off that level.
    (A/V spec section 10: distinguish WICK/PENETRATION from ACCEPTANCE.)

Fix B (#339/#353-class): Never enter at a price the market has already left.
    LONG trigger close above zone_top  -> entry becomes a LIMIT at zone_top.
    SHORT trigger close below zone_bot -> entry becomes a LIMIT at zone_bot.
    Capitalizes the pullback into the zone; if price never returns, we
    correctly do not chase.

Fix C (#346/#347/#359-class): Countertrend RANGE_FILL look-left TP.
    When baseline direction contradicts the 4H candle, cap TP at the nearest
    previous candle body in trade direction that gives >= 1R (same discipline
    as CRT look-left TP) instead of the far range boundary.

Fix D (#359-class): News-scale REASSESS. A/V candidates whose trigger bar
    range >= 1.8x ATR are skipped — no structural stop survives a 3.7x ATR
    bar, so the correct action is REASSESS, not fire.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

P_AV = "trading_engine/av_sweep.py"
P_OPP = "trading_engine/opportunity.py"

# ════════════════════════════════════════════════════════════════════════════
# FIX B + D: av_sweep.py — _compute_entry_sl_tp
# ════════════════════════════════════════════════════════════════════════════
src = open(P_AV, encoding="utf-8").read()

old = """    if bar < 0 or bar >= len(df):
        return None
    
    cl = float(df["close"].iloc[bar])
    
    # Entry: at the zone midpoint
    entry = (zone_top + zone_bot) / 2.0"""
new = """    if bar < 0 or bar >= len(df):
        return None
    
    cl = float(df["close"].iloc[bar])
    hi_b = float(df["high"].iloc[bar])
    lo_b = float(df["low"].iloc[bar])
    
    # FIX D — news-scale REASSESS: a trigger bar of 1.8x ATR range is
    # news chaos; no structural stop survives it. Skip (spec section 29).
    if atr > 0 and (hi_b - lo_b) >= 1.8 * atr:
        return None
    
    # Entry: at the zone midpoint
    entry = (zone_top + zone_bot) / 2.0
    
    # FIX B — do not enter at a price the market has already left.
    # LONG with close above zone_top: the retest is over; stage a LIMIT at
    # zone_top so we only participate if price pulls back INTO the zone.
    # Mirror for SHORT below zone_bot. If price never returns, no trade —
    # which is the correct outcome (no chasing).
    if direction == "LONG" and cl > zone_top:
        entry = zone_top
    elif direction == "SHORT" and cl < zone_bot:
        entry = zone_bot"""
assert old in src, "FIX B/D anchor not found in _compute_entry_sl_tp"
src = src.replace(old, new, 1)

# ════════════════════════════════════════════════════════════════════════════
# FIX A: acceptance guard in update_av_sweep (sweep path)
# ════════════════════════════════════════════════════════════════════════════
old = """    for lid, level_price, zone_top, level_type in av_levels:
        # A-level → look for bullish sweep (price breaks above A, rejects)
        # V-level → look for bearish sweep (price breaks below V, rejects)
        
        if level_type == "A":
            direction = "LONG"  # A-sweep → bullish
            sweep_info = _detect_sweep(df, bar, level_price, direction, atr)
        elif level_type == "V":
            direction = "SHORT"  # V-sweep → bearish
            sweep_info = _detect_sweep(df, bar, level_price, direction, atr)
        else:
            continue"""
new = """    for lid, level_price, zone_top, level_type in av_levels:
        # FIX A — sweep ACCEPTANCE guard (A/V spec section 10):
        # A bar that closes beyond the level with a large body near its
        # extreme is breakout ACCEPTANCE, not a sweep-and-reject. Opposite-
        # direction setups off an accepted-through level fight a live leg
        # (Sep 8 loss #288: bar closed 9 pts above the A-level, 91% body,
        # then the bull leg resumed for +24 pts).
        _acc_blocked = False
        for _ab in range(max(0, bar - 2), bar + 1):
            _ao = float(df["open"].iloc[_ab])
            _ac = float(df["close"].iloc[_ab])
            _ah = float(df["high"].iloc[_ab])
            _al = float(df["low"].iloc[_ab])
            _arng = max(_ah - _al, 1e-9)
            _abody = abs(_ac - _ao) / _arng
            _cpos = (_ac - _al) / _arng
            if _abody < 0.60:
                continue
            # Acceptance ABOVE an A-level -> no SHORT off it
            if level_type == "A" and _ac > level_price + 0.30 * atr \\
               and _ac > _ao and _cpos >= 0.70:
                _acc_blocked = True
                break
            # Acceptance BELOW a V-level -> no LONG off it
            if level_type == "V" and _ac < level_price - 0.30 * atr \\
               and _ac < _ao and _cpos <= 0.30:
                _acc_blocked = True
                break
        if _acc_blocked:
            AVFunnel_LOG and None  # no-op keeps lints quiet
            continue
        
        # A-level → look for bullish sweep (price breaks above A, rejects)
        # V-level → look for bearish sweep (price breaks below V, rejects)
        
        if level_type == "A":
            direction = "LONG"  # A-sweep → bullish
            sweep_info = _detect_sweep(df, bar, level_price, direction, atr)
        elif level_type == "V":
            direction = "SHORT"  # V-sweep → bearish
            sweep_info = _detect_sweep(df, bar, level_price, direction, atr)
        else:
            continue"""
assert old in src, "FIX A anchor not found in update_av_sweep"
src = src.replace(old, new, 1)

# ════════════════════════════════════════════════════════════════════════════
# FIX A (flat path): same acceptance check in _detect_flat_period_av
# ════════════════════════════════════════════════════════════════════════════
old = """        # Check if price is near this level (within 0.5 ATR)
        dist = abs(cl - price)
        if dist > 0.5 * atr:
            continue
        """
new = """        # Check if price is near this level (within 0.5 ATR)
        dist = abs(cl - price)
        if dist > 0.5 * atr:
            continue
        
        # FIX A (flat path) — acceptance guard: if recent closes ACCEPTED
        # beyond the level with a large body, the level is broken, not
        # rejected — skip opposite-direction entries off it (loss #288).
        _acc_bad = False
        for _ab in range(max(0, bar - 2), bar + 1):
            _ao = float(df["open"].iloc[_ab])
            _ac = float(df["close"].iloc[_ab])
            _ah = float(df["high"].iloc[_ab])
            _al = float(df["low"].iloc[_ab])
            _arng = max(_ah - _al, 1e-9)
            if abs(_ac - _ao) / _arng < 0.60:
                continue
            _cpos = (_ac - _al) / _arng
            if level.level_type.value == "A" and _ac > price + 0.30 * atr \\
               and _ac > _ao and _cpos >= 0.70:
                _acc_bad = True
                break
            if level.level_type.value == "V" and _ac < price - 0.30 * atr \\
               and _ac < _ao and _cpos <= 0.30:
                _acc_bad = True
                break
        if _acc_bad:
            continue
        """
assert old in src, "FIX A flat-path anchor not found"
src = src.replace(old, new, 1)

open(P_AV, "w", encoding="utf-8", newline="").write(src)
print("av_sweep.py: Fix A + B + D applied")

# ════════════════════════════════════════════════════════════════════════════
# FIX C: opportunity.py — countertrend RANGE_FILL look-left TP
# ════════════════════════════════════════════════════════════════════════════
src = open(P_OPP, encoding="utf-8").read()

old = """                    if _against_htf4:
                        _gb_limit = _find_retracement_limit(df, i, direction, atr)
                        if _gb_limit is not None:
                            if direction == "SHORT" and _gb_limit > entry_price:
                                entry_price = float(_gb_limit)
                                _enh_ctx["entry_mode"] = "GIVEBACK_LIMIT"
                            elif direction == "LONG" and _gb_limit < entry_price:
                                entry_price = float(_gb_limit)
                                _enh_ctx["entry_mode"] = "GIVEBACK_LIMIT"
                except Exception:
                    pass"""
new = """                    if _against_htf4:
                        _gb_limit = _find_retracement_limit(df, i, direction, atr)
                        if _gb_limit is not None:
                            if direction == "SHORT" and _gb_limit > entry_price:
                                entry_price = float(_gb_limit)
                                _enh_ctx["entry_mode"] = "GIVEBACK_LIMIT"
                            elif direction == "LONG" and _gb_limit < entry_price:
                                entry_price = float(_gb_limit)
                                _enh_ctx["entry_mode"] = "GIVEBACK_LIMIT"
                        # FIX C — countertrend look-left TP. A countertrend
                        # trade must take the NEAREST structural body, not the
                        # far range boundary (Sep 8 #346/#347: MFE 4.2-4.7R at
                        # 4407-4408 but TP 4411 was never reached -> full
                        # giveback). Nearest previous body in trade direction
                        # within 2x ATR that gives >= 1R.
                        if np.isfinite(entry_price) and np.isfinite(sl):
                            _risk_gb = abs(entry_price - sl)
                            if _risk_gb > 0.5:
                                _min_d_gb = _risk_gb * 1.0
                                _body_c = []
                                for _kb in range(max(0, i - 10), i):
                                    _ob = float(df["open"].iloc[_kb])
                                    _cb = float(df["close"].iloc[_kb])
                                    if direction == "LONG":
                                        _bt = max(_ob, _cb)
                                        if entry_price < _bt < entry_price + 2.0 * atr:
                                            _body_c.append(_bt)
                                    else:
                                        _bb = min(_ob, _cb)
                                        if entry_price > _bb > entry_price - 2.0 * atr:
                                            _body_c.append(_bb)
                                _valid_c = [
                                    b for b in _body_c
                                    if abs(b - entry_price) >= _min_d_gb
                                ]
                                if _valid_c:
                                    if direction == "LONG":
                                        _gb_tp = float(min(_valid_c, key=lambda b: b - entry_price))
                                    else:
                                        _gb_tp = float(max(_valid_c, key=lambda b: entry_price - b))
                                    # only tighten if it is closer than the current TP
                                    if direction == "LONG" and entry_price < _gb_tp < tp:
                                        tp = _gb_tp
                                        _enh_ctx["tp_mode"] = "COUNTERTREND_LOOKLEFT"
                                    elif direction == "SHORT" and entry_price > _gb_tp > tp:
                                        tp = _gb_tp
                                        _enh_ctx["tp_mode"] = "COUNTERTREND_LOOKLEFT"
                except Exception:
                    pass"""
assert old in src, "FIX C anchor not found in opportunity.py"
src = src.replace(old, new, 1)

open(P_OPP, "w", encoding="utf-8", newline="").write(src)
print("opportunity.py: Fix C applied")

# cleanup: remove the accidental no-op line if AVFunnel_LOG undefined check matters
src = open(P_AV, encoding="utf-8").read()
src = src.replace("            AVFunnel_LOG and None  # no-op keeps lints quiet\n", "")
open(P_AV, "w", encoding="utf-8", newline="").write(src)

# ── verify ──────────────────────────────────────────────────────────────────
import ast
ast.parse(open(P_AV, encoding="utf-8").read())
ast.parse(open(P_OPP, encoding="utf-8").read())
src = open(P_AV, encoding="utf-8").read()
for k in ["news chaos", "price the market has already left", "acceptance guard",
          "acceptance guard: if recent closes ACCEPTED"]:
    assert k in src, "MISSING av: " + k
src = open(P_OPP, encoding="utf-8").read()
assert "COUNTERTREND_LOOKLEFT" in src
from trading_engine.av_sweep import update_av_sweep, _compute_entry_sl_tp
from trading_engine.opportunity import select_daily_trade
print("ALL FIXES VERIFIED — A (acceptance), B (no-chase limits), C (countertrend look-left TP), D (news REASSESS)")
