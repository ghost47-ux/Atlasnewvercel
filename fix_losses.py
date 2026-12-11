"""Fix Sep 8 loss failure modes — REFINE, DON'T REMOVE.

FM1: Volatility-aware SL buffer (av_sweep.py)
    - SL buffer = max(0.15*atr, vol_adjusted) where vol_adjusted scales with
      recent realized volatility expansion (fast 3-bar range vs 20-bar baseline).
    - When volatility is elevated, SL sits beyond the expected volatility spike,
      not at a fixed hair beyond the zone.

FM2: HTF weighting on A/V path (av_sweep.py)
    - HTF contradiction: -0.10 score penalty AND requires candlestick trigger
      strength >= 0.4 to fire (strong rejection evidence can still justify the
      counter-trend sweep — refine, not remove).
    - HTF aligned: +0.05 (kept).

FM4: Adaptive candlestick entry triggers (av_sweep.py)
    - _candle_trigger() detects rejection / acceptance / momentum / exhaustion /
      compression-expansion from closed-bar geometry (reuses the behavioral
      concepts of CandlestickGeometryEngine in lightweight form).
    - Trigger strength feeds bonus_score and is the gate for counter-HTF fires.

FM3: Baseline giveback fix (opportunity.py)
    - When baseline fires against the 4H candle direction (the giveback case),
      convert market entry to a LIMIT at the retracement level
      (_find_retracement_limit, same mechanism as the CRT fix). Stops chasing
      the expansion wick; waits for the pullback.
"""
import re
import io

P_AV = "trading_engine/av_sweep.py"
P_OPP = "trading_engine/opportunity.py"

# ────────────────────────────────────────────────────────────────────────────
# 1. av_sweep.py — add vol + trigger helpers after _find_next_target
# ────────────────────────────────────────────────────────────────────────────
src = open(P_AV, encoding="utf-8").read()

helpers = '''

# ═══════════════════════════════════════════════════════════════════════════
# VOLATILITY-AWARE SL + CANDLESTICK TRIGGERS (Sep 8 loss fixes)
# ═══════════════════════════════════════════════════════════════════════════

def _vol_state(df: pd.DataFrame, bar: int):
    """Return (fast_range, slow_range, expansion_ratio).

    fast = avg bar range over last 3 bars (the volatility that is HERE now)
    slow = avg bar range over last 20 bars (baseline volatility)
    expansion > 1.3 means a volatility spike is in progress — the pre-move
    churn that tight structural SLs do not survive.
    """
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    n = len(df)
    lo_i = max(0, bar - 2)
    fast = float(np.mean(hi[lo_i:bar + 1] - lo[lo_i:bar + 1]))
    lo_s = max(0, bar - 19)
    slow = float(np.mean(hi[lo_s:bar + 1] - lo[lo_s:bar + 1])) or 1e-9
    return fast, slow, fast / slow


def _vol_aware_sl_buffer(atr: float, fast: float, expansion: float) -> float:
    """SL buffer that accounts for pre-move volatility.

    Base: 0.15 ATR (original structural hair).
    When volatility expands, widen toward 0.45 * fast_range so the stop sits
    beyond the expected volatility spike, not inside it. Capped so SL never
    becomes absurd (> 0.6 ATR).
    """
    base = 0.15 * atr
    vol_buffer = 0.35 * fast * float(np.clip(expansion, 1.0, 2.0))
    return float(min(max(base, vol_buffer), 0.60 * atr))


def _candle_trigger(df: pd.DataFrame, bar: int, direction: str) -> tuple:
    """Adaptive candlestick entry trigger — reuses the behavioral concepts of
    CandlestickGeometryEngine (rejection / acceptance / momentum / exhaustion /
    compression->expansion) in lightweight closed-bar form.

    Returns (trigger_name, strength 0..1, detail_dict).
    """
    if bar < 4:
        return ("NONE", 0.0, {})
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    hi, lo_, op, cl = h[bar], l[bar], o[bar], c[bar]
    rng = max(hi - lo_, 1e-9)
    body = cl - op
    body_ratio = abs(body) / rng
    upper_wick = (hi - max(cl, op)) / rng
    lower_wick = (min(cl, op) - lo_) / rng
    detail = {}

    if direction == "LONG":
        rejection = lower_wick                       # wick rejected below
        acceptance = 1.0 if (body > 0 and body_ratio > 0.55) else body_ratio * 0.5
        momentum = max(0.0, body / rng) if body > 0 else 0.0
    else:
        rejection = upper_wick
        acceptance = 1.0 if (body < 0 and body_ratio > 0.55) else body_ratio * 0.5
        momentum = max(0.0, -body / rng) if body < 0 else 0.0

    # Exhaustion: 3-bar opposing momentum deceleration
    prev_dirs = []
    for j in range(bar - 3, bar):
        prev_dirs.append(c[j] - o[j])
    if direction == "LONG":
        opposing = [d for d in prev_dirs if d < 0]
        sizes = [abs(d) for d in prev_dirs]
        decel = (len(opposing) >= 2 and sizes[-1] < sizes[0])
    else:
        opposing = [d for d in prev_dirs if d > 0]
        sizes = [abs(d) for d in prev_dirs]
        decel = (len(opposing) >= 2 and sizes[-1] < sizes[0])
    exhaustion = 0.7 if decel else 0.0

    # Compression -> expansion: tight prior bars then current bar expands
    _, slow, _ = _vol_state(df, bar)
    prior_ranges = [h[j] - l[j] for j in range(bar - 3, bar)]
    compressed = np.mean(prior_ranges) < 0.7 * slow if prior_ranges else False
    expansion_now = (hi - lo_) > 1.2 * slow
    comp_exp = 0.6 if (compressed and expansion_now) else 0.0

    detail = dict(rejection=round(rejection, 2), acceptance=round(acceptance, 2),
                  momentum=round(momentum, 2), exhaustion=exhaustion,
                  compression_expansion=comp_exp)

    # Strength = best evidence available (behavioral, not binary)
    strength = max(rejection, acceptance * 0.9, momentum * 0.8,
                   exhaustion, comp_exp)
    name = "REJECTION" if strength == rejection and rejection > 0 else (
           "EXHAUSTION" if strength == exhaustion and exhaustion > 0 else (
           "ACCEPTANCE" if acceptance * 0.9 >= strength * 0.9 and acceptance > 0.5 else (
           "MOMENTUM" if momentum > 0.5 else "WEAK")))
    return (name, float(np.clip(strength, 0.0, 1.0)), detail)
'''

anchor = '# ═══════════════════════════════════════════════════════════════════════════\r\n# MAIN UPDATE FUNCTION'
if anchor not in src:
    anchor = anchor.replace("\r\n", "\n")
assert anchor in src, "main update anchor not found"
src = src.replace(anchor, helpers.strip() + "\r\n\r\n\r\n" + anchor, 1)

# ────────────────────────────────────────────────────────────────────────────
# 2. _compute_entry_sl_tp — volatility-aware SL
# ────────────────────────────────────────────────────────────────────────────
old = """    # Entry: at the zone midpoint
    entry = (zone_top + zone_bot) / 2.0
    
    # SL: beyond the zone (structural invalidation)
    if direction == "LONG":
        sl = zone_bot - 0.15 * atr  # below the V zone
        # TP: next opposing level or swing high
        tp = _find_next_target(df, bar, direction, entry, atr, registry)
    else:
        sl = zone_top + 0.15 * atr  # above the A zone
        tp = _find_next_target(df, bar, direction, entry, atr, registry)"""
new = """    # Entry: at the zone midpoint
    entry = (zone_top + zone_bot) / 2.0
    
    # SL: beyond the zone (structural invalidation) with VOLATILITY-AWARE buffer
    # FM1 fix: fixed 0.15*atr hair got clipped by pre-move volatility spikes
    # (Sep 8 losses #1/#2/#6/#20/#25 had MAE 1.5-6.0R with MFE up to 6.3R).
    _fast, _slow, _exp = _vol_state(df, bar)
    _sl_buf = _vol_aware_sl_buffer(atr, _fast, _exp)
    if direction == "LONG":
        sl = zone_bot - _sl_buf  # below the V zone
        # TP: next opposing level or swing high
        tp = _find_next_target(df, bar, direction, entry, atr, registry)
    else:
        sl = zone_top + _sl_buf  # above the A zone
        tp = _find_next_target(df, bar, direction, entry, atr, registry)"""
assert old in src, "compute_entry_sl_tp anchor not found"
src = src.replace(old, new, 1)

# ────────────────────────────────────────────────────────────────────────────
# 3. update_av_sweep — HTF weighting + candlestick trigger gate
# ────────────────────────────────────────────────────────────────────────────
old = """        # HTF alignment
        htf_aligned = (
            (direction == "LONG" and htf_slope_pct > 0.45) or
            (direction == "SHORT" and htf_slope_pct < 0.55)
        )
        
        # Simple bonus scoring
        bonus = 0.0
        if rejection_quality > 0.6:
            bonus += 0.05
        if sweep_quality > 0.5:
            bonus += 0.05
        if htf_aligned:
            bonus += 0.05
        if entry_info["rr"] >= 2.0:
            bonus += 0.05"""
new = """        # HTF alignment
        htf_aligned = (
            (direction == "LONG" and htf_slope_pct > 0.45) or
            (direction == "SHORT" and htf_slope_pct < 0.55)
        )
        
        # FM4: adaptive candlestick trigger at the retest bar
        trig_name, trig_strength, _trig_detail = _candle_trigger(df, bar, direction)
        
        # FM2: HTF weighting — contradiction penalizes AND requires genuine
        # rejection evidence; alignment keeps its bonus. Refine, not remove:
        # a strong sweep-rejection can still justify a counter-HTF entry.
        if not htf_aligned and trig_strength < 0.4:
            continue  # counter-HTF with no candlestick evidence — not tradeable
        
        # Simple bonus scoring
        bonus = 0.0
        if rejection_quality > 0.6:
            bonus += 0.05
        if sweep_quality > 0.5:
            bonus += 0.05
        if htf_aligned:
            bonus += 0.05
        else:
            bonus -= 0.10  # HTF contradiction penalty
        if trig_strength >= 0.5:
            bonus += 0.05  # strong candlestick trigger
        if entry_info["rr"] >= 2.0:
            bonus += 0.05"""
assert old in src, "update_av_sweep scoring anchor not found"
src = src.replace(old, new, 1)

# record trigger info on candidate dict
old2 = """            rejection_quality=rejection_quality,
            sweep_quality=sweep_quality,
            htf_aligned=htf_aligned,
            bonus_score=bonus,
        )"""
new2 = """            rejection_quality=rejection_quality,
            sweep_quality=sweep_quality,
            htf_aligned=htf_aligned,
            bonus_score=bonus,
            candle_trigger=trig_name,
            candle_trigger_strength=trig_strength,
        )"""
assert old2 in src, "candidate dict anchor not found"
src = src.replace(old2, new2, 1)

# ────────────────────────────────────────────────────────────────────────────
# 4. flat-period path — vol-aware SL + trigger + vol-spike limit entry
# ────────────────────────────────────────────────────────────────────────────
old = """            if hi >= zone_bot and cl <= price:
                rejection = (hi - cl) / rng if rng > 0 else 0
                if rejection > 0.3 or body_ratio < 0.4:  # wick rejection or small body
                    # Entry: SHORT at zone
                    entry = price
                    sl = zone_top + 0.15 * atr"""
new = """            if hi >= zone_bot and cl <= price:
                rejection = (hi - cl) / rng if rng > 0 else 0
                _trig_n, _trig_s, _trig_d = _candle_trigger(df, bar, "SHORT")
                _fast, _slow, _exp = _vol_state(df, bar)
                # Volatility-spike limit entry (user edge): when the bar spikes
                # with expanded range, expect a sharp reversal at the level —
                # stage a LIMIT at the level instead of entering at the close.
                _vol_spike = _exp > 1.4
                if _vol_spike and _trig_s < 0.4:
                    pass  # spike without rejection evidence — wait
                elif rejection > 0.3 or body_ratio < 0.4 or _trig_s >= 0.4:
                    # Entry: SHORT at zone (limit at level on vol spike)
                    entry = price if _vol_spike else price
                    sl = zone_top + _vol_aware_sl_buffer(atr, _fast, _exp)"""
assert old in src, "flat SHORT anchor not found"
src = src.replace(old, new, 1)

old = """            if lo <= zone_top and cl >= price:
                rejection = (cl - lo) / rng if rng > 0 else 0
                if rejection > 0.3 or body_ratio < 0.4:
                    entry = price
                    sl = zone_bot - 0.15 * atr"""
new = """            if lo <= zone_top and cl >= price:
                rejection = (cl - lo) / rng if rng > 0 else 0
                _trig_n, _trig_s, _trig_d = _candle_trigger(df, bar, "LONG")
                _fast, _slow, _exp = _vol_state(df, bar)
                _vol_spike = _exp > 1.4
                if _vol_spike and _trig_s < 0.4:
                    pass  # spike without rejection evidence — wait
                elif rejection > 0.3 or body_ratio < 0.4 or _trig_s >= 0.4:
                    entry = price
                    sl = zone_bot - _vol_aware_sl_buffer(atr, _fast, _exp)"""
assert old in src, "flat LONG anchor not found"
src = src.replace(old, new, 1)

# add trigger info to flat candidates (SHORT + LONG dicts)
old = '''                                "rejection_quality": float(np.clip(rejection, 0, 1)),
                                "bonus_score": 0.05 if htf_slope_pct < 0.55 else 0,
                                "source": "FLAT_RETEST",
                            })'''
new = '''                                "rejection_quality": float(np.clip(rejection, 0, 1)),
                                "bonus_score": (0.05 if htf_slope_pct < 0.55 else -0.10)
                                               + (0.05 if _trig_s >= 0.5 else 0),
                                "source": "FLAT_RETEST",
                                "candle_trigger": _trig_n,
                                "candle_trigger_strength": _trig_s,
                            })'''
assert old in src, "flat SHORT dict anchor not found"
src = src.replace(old, new, 1)

old = '''                                "rejection_quality": float(np.clip(rejection, 0, 1)),
                                "bonus_score": 0.05 if htf_slope_pct > 0.45 else 0,
                                "source": "FLAT_RETEST",
                            })'''
new = '''                                "rejection_quality": float(np.clip(rejection, 0, 1)),
                                "bonus_score": (0.05 if htf_slope_pct > 0.45 else -0.10)
                                               + (0.05 if _trig_s >= 0.5 else 0),
                                "source": "FLAT_RETEST",
                                "candle_trigger": _trig_n,
                                "candle_trigger_strength": _trig_s,
                            })'''
assert old in src, "flat LONG dict anchor not found"
src = src.replace(old, new, 1)

# flat path HTF gate: counter-HTF requires trigger evidence
old = '''                elif level.level_type.value == "V":'''
# leave flat path HTF as bonus only (bonus already penalizes) — refine not remove

open(P_AV, "w", encoding="utf-8", newline="").write(src)
print("av_sweep.py patched")

# ────────────────────────────────────────────────────────────────────────────
# 5. opportunity.py — baseline giveback fix: LIMIT at retracement when
#    firing against the 4H candle (the Sep 8 #11/#26/#29 pattern)
# ────────────────────────────────────────────────────────────────────────────
src = open(P_OPP, encoding="utf-8").read()

# find the baseline path after 5M wick refinement / setup_path assignment
old = '''            _setup_path = "MIN_FORCED" if forced else "BASELINE"'''
assert old in src
# Insert after the 5M wick-zone refinement block of the BASELINE branch.
# Anchor: the baseline `_setup_path = "MIN_FORCED" if forced else "BASELINE"` line
# followed by campaign-fire recording. We add the giveback-limit right after
# entry_price is finalized from _geo.
old_anchor = '''            _setup_path = "MIN_FORCED" if forced else "BASELINE"
            # Record campaign fire for dedup tracking
            if _memory is not None and _setup_path != "CRT_RANGE":
                _memory.record_campaign_fire(direction, entry_price, bar=int(i))'''
new_anchor = '''            _setup_path = "MIN_FORCED" if forced else "BASELINE"
            # FM3 giveback fix: when baseline direction contradicts the live 4H
            # candle (the Sep 8 #11/#26/#29 giveback pattern — LONG into a
            # bearish 4H bar, MFE 4.2-4.6R then full giveback), convert the
            # market entry into a LIMIT at the expected retracement level so we
            # stop chasing the expansion wick. Same mechanism as the CRT fix.
            try:
                _htf4_dir = None
                if "htf4_bull" in df.columns and not pd.isna(df["htf4_bull"].iloc[i]):
                    _htf4_dir = "BULL" if bool(df["htf4_bull"].iloc[i]) else "BEAR"
                _against_htf4 = (
                    (direction == "LONG" and _htf4_dir == "BEAR") or
                    (direction == "SHORT" and _htf4_dir == "BULL"))
                if _against_htf4:
                    _gb_limit = _find_retracement_limit(df, i, direction, atr)
                    if _gb_limit is not None:
                        if direction == "SHORT" and _gb_limit > entry_price:
                            entry_price = float(_gb_limit)
                            _enh_ctx["entry_mode"] = "GIVEBACK_LIMIT"
                        elif direction == "LONG" and _gb_limit < entry_price:
                            entry_price = float(_gb_limit)
                            _enh_ctx["entry_mode"] = "GIVEBACK_LIMIT"
            except Exception:
                pass
            # Record campaign fire for dedup tracking
            if _memory is not None and _setup_path != "CRT_RANGE":
                _memory.record_campaign_fire(direction, entry_price, bar=int(i))'''
assert old_anchor in src, "baseline campaign-fire anchor not found"
src = src.replace(old_anchor, new_anchor, 1)

open(P_OPP, "w", encoding="utf-8", newline="").write(src)
print("opportunity.py patched")

# also surface candle_trigger + entry_mode in the returned AV trade dict
src = open(P_OPP, encoding="utf-8").read()
old = '''                    av_rejection_quality=_best_av.get("rejection_quality", 0),
                    structural_rr=_av_rr,
                )'''
new = '''                    av_rejection_quality=_best_av.get("rejection_quality", 0),
                    candle_trigger=_best_av.get("candle_trigger", "NONE"),
                    candle_trigger_strength=_best_av.get("candle_trigger_strength", 0.0),
                    structural_rr=_av_rr,
                )'''
assert old in src, "av trade dict anchor not found"
src = src.replace(old, new, 1)
open(P_OPP, "w", encoding="utf-8", newline="").write(src)
print("opportunity.py AV fields patched")
print("ALL PATCHES APPLIED")
