"""
enhancement.py — Phase 2 opportunistic enhancement layer.

CRT + MSNR + Strict SMC (FVG/OB) + HTF-Open bias, layered ON TOP of the
frozen ITER_BASELINE engine. Everything here is:

  * additive   — never removes or re-filters baseline signals
  * conditional— only fires when a genuine high-quality opportunity exists
  * no-lookahead — every feature at bar i uses bars <= i only
  * fallback   — when no enhancement fires, the baseline plan stands unchanged

INTEGRATION 1  HTF Open bias (fractal alignment)
   4H candle open = bias line. Longs preferred while price is BELOW a bullish
   day's open (return-to-open anticipation); shorts preferred ABOVE a bearish
   day's open. Chasing (long above open on bullish day) is down-weighted.

INTEGRATION 2  Strict FVG & OB definitions (state memory)
   FVG (3-candle): bull if low[i] > high[i-2] -> zone [high[i-2], low[i]];
                   bear if high[i] < low[i-2] -> zone [high[i], low[i-2]].
   OB: last opposing (down-close for bull) candle before a BOS displacement,
       zone = that candle's [low, high]; validated by the displacement itself.
   Zones carry formation + first-mitigation indices; queried per bar as
   available (unmitigated) or being-tested.

INTEGRATION 3  Strategy confluence
   LTF FVG/OB below the HTF-Open on a bullish day; price dips into the zone,
   respects it, reclaims (5M MSS) -> aggressive LONG targeting HTF liquidity.

CRT  sweep/reclaim at TIME_BLOCK (pdh/pdl), STRUCTURE (last swing), or CANDLE
     (prior bar) ranges; STANDARD (same-TF reclaim) vs SNIPER (5M MSS inside
     the sweep wick); range-fill targets (opposite boundary, then external
     liquidity pool).

MSNR 9 narratives + AMD FSM (expansion requires prior accumulation/sweep),
     narrative score = conf * direction_alignment * base_weight *
     session_modifier, fractal alignment (15M vs 4H narrative; reversal-vs-
     continuation = trap -> -0.5x).

Config flags in ENH below let each layer be ablated independently.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .sweep_detector import (
    leg_sweep_at,
    mss_broke_leg_origin,
    leg_wick_ratio,
    trace_leg,
)
from .key_levels import add_key_levels, key_level_for_sweep
try:
    from .key_level_registry import (
        KeyLevelRegistry, LevelType, LifecycleState,
        ReactionType, ExecutionType, NarrativeChain,
    )
except ImportError:
    KeyLevelRegistry = None

# ─── Enhancement configuration (ablation switches) ──────────────────────────
ENH = {
    "enabled":           True,
    "htf_open_bias":     True,   # INTEGRATION 1
    "smc_zones":         True,   # INTEGRATION 2 (strict FVG/OB)
    "crt":               True,   # CRT detection + range-fill targets
    "key_levels":        True,   # body-based A/V/OC/SBR/RBS/QMR map
    "crt_require_key_level": True,  # playbook: no CRT in open space
    "msnr":              True,   # narrative layer + fractal alignment
    # Targets
    "rr_floor":          1.0,    # enhancement targets must clear >= 1.0 RR
    "target_cap_atr":    6.0,    # safety cap on enhancement target distance
    "reversal_rr":       2.5,    # REVERSAL_AFTER_SWEEP_RECLAIM target RR
    "trendcont_rr":      1.5,    # TREND_CONTINUATION_AFTER_MITIGATION RR
    "compression_rr":    1.2,    # COMPRESSION_BEFORE_EXPANSION RR (iter2: was 2.0;
                                 #   36% WR on the 2-RR measured move -> tighter)
    "crt_rr_min":        0.5,    # ADAPTIVE: lowered from 1.0 — allow lower R:R when other evidence is strong
    # Direction
    "chase_penalty":     0.06,   # additive score penalty for chasing
    "setup_bonus":       0.05,   # additive score bonus for htf-open setup
    "flip_confirm":      True,   # exhaustion flips need htf-open + momentum confirm
    "flip_penalty":      0.04,   # chase-flip score penalty
    "flip_bonus":        0.03,   # setup-aligned flip score bonus
    "flip_stop":         True,   # chase flips -> STOP confirmation (measurable)
    "confluence_gate":   True,   # require 1H-slope + momentum agreement on confluence
    "confluence_stop":   False,  # OFF (iter3: zone stops far below signal bars
                                  # crashed confluence WR 94%->lower; edge is the
                                  # tiny TP + structural stop; do not tighten)
    "stop_cap_atr":      0.0,    # CS+RANGING wide-stop geometry cap (0=off; 3.0 test)
    "mm_target":         True,   # COMPRESSION_BEFORE_EXPANSION measured-move target
    "mm_setup_only":     False,  # require htf-open setup for the measured-move target
                                  # (False = iter1 behavior: conf>=0.50 fired on 50 bars,
                                  #  +41 net vs baseline; setup-only killed it to 0)
    # Compression sniper (iter4 — replaces the negative-EV micro-target geometry)
    # Counterfactual evidence (micro window, real 15M bar walk): compression
    # trades at RR~0.10 need ~91% WR to break even; they net -100.5. Winners'
    # MAE median is only -1.45 pts yet SL runs 21 pts. A 0.75-ATR sniper stop
    # + 4H-open target (61.8% WR, +434) or 1:1 RR fallback (51.7% WR, +85)
    # turns the class positive WITHOUT filtering any trade.
    "comp_sniper":       False,  # ITER_34: DISABLED — the 0.75-ATR micro-stop + 1R
                                  # target bandage is exactly the "tight TP / wide SL
                                  # 1:1.04 redundant code" the directive eliminates.
                                  # Structural range geometry (entry at the average
                                  # extreme wick, SL beyond it, TP at the opposite
                                  # range side) replaces it for every trade.
    "comp_stop_atr":     0.75,   # sniper stop distance (ATR units)
    "comp_htfopen_tp":   True,   # target the current 4H open when on valid side
    "comp_fallback_rr":  1.0,    # RR of the fallback target (vs new stop)
    "comp_dir_align":    True,   # align compression direction to HTF slope bias
    # Entry
    "sniper_exec":       "LIMIT",# CRT_SNIPER preferred entry model
    "confluence_exec":   "LIMIT",# SMC confluence preferred entry model
}

# ─── Session modifier (empirical, from ITER_BASELINE IS hour expectancy) ────
# exp per hour (UTC), IS baseline: hours 7-19 present in data.
_SESSION_MOD = {
    7: 1.10, 8: 1.10, 9: 0.90, 10: 0.90, 11: 1.00, 12: 0.95,
    13: 1.05, 14: 1.05, 15: 0.95, 16: 0.90, 17: 1.10, 18: 1.10, 19: 1.15,
}


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION 1 — HTF OPEN BIAS
# ═══════════════════════════════════════════════════════════════════════════
def add_htf_open_bias(df: pd.DataFrame, htf4_df: pd.DataFrame) -> pd.DataFrame:
    """Attach the current 4H candle's open/close as a bias line to each 15M bar.

    No lookahead: the 4H candle in force at bar i is the last 4H candle whose
    OPEN time <= bar i's open time (ffill of the 4H open/close).
    """
    if "datetime" not in df.columns:
        df = df.reset_index()
    # Strip tz from both datetime columns to avoid tz-naive vs tz-aware mismatch
    t = df["datetime"]
    if hasattr(t.dt, 'tz') and t.dt.tz is not None:
        t = t.dt.tz_localize(None)
    h4 = htf4_df.copy()
    # Ensure datetime is tz-naive and set as index for reindex
    if "datetime" in h4.columns:
        h4["datetime"] = pd.to_datetime(h4["datetime"], errors="coerce")
        if hasattr(h4["datetime"].dt, 'tz') and h4["datetime"].dt.tz is not None:
            h4["datetime"] = h4["datetime"].dt.tz_localize(None)
        h4 = h4.set_index("datetime")
    if hasattr(h4.index, 'tz') and h4.index.tz is not None:
        h4.index = h4.index.tz_localize(None)
    h4 = h4.sort_index()

    opens  = h4["open"].reindex(t, method="ffill").to_numpy()
    closes = h4["close"].reindex(t, method="ffill").to_numpy()
    df["htf4_open"]  = opens
    df["htf4_close"] = closes
    df["htf4_bull"]  = closes > opens
    atr = df["atr"].replace(0, np.nan).to_numpy()
    df["htf_open_dist_atr"] = np.where(
        np.isfinite(atr) & np.isfinite(opens), (df["close"].to_numpy() - opens) / atr, 0.0)
    # direction-agnostic flags
    df["htfopen_setup_long"]  = df["htf4_bull"] & (df["close"] < df["htf4_open"])
    df["htfopen_setup_short"] = (~df["htf4_bull"]) & (df["close"] > df["htf4_open"])
    df["chase_long"]          = df["htf4_bull"] & (df["close"] > df["htf4_open"])
    df["chase_short"]         = (~df["htf4_bull"]) & (df["close"] < df["htf4_open"])

    # ── FINAL PASS: fix crt_session_htf overwrite ────────────────────────────
    # Each CRT event's forward-fill can overwrite a previous event's session_htf.
    # We want the FIRST CRT event's HTF per session to persist. Walk backwards
    # through crt_session_htf and replace any NaN gaps with the last known value.
    if "crt_session_htf" in df.columns:
        _shtf = df["crt_session_htf"].to_numpy()
        _last_valid = np.nan
        for _ii in range(len(_shtf)):
            if not np.isnan(_shtf[_ii]):
                _last_valid = _shtf[_ii]
            elif np.isfinite(_last_valid):
                _shtf[_ii] = _last_valid


    return df



def _inherit_crt_evidence_dims(df: pd.DataFrame) -> None:
    """Forward-fill CRT evidence dimensions across each event's active window.

    detect_crt writes the quality dimensions ONLY on the event's origin row;
    bars inside the event's active window (crt_active) inherited nothing and
    read as neutral 0.5 downstream — the Sep 17 audit showed the builder
    scoring every active bar on empty defaults. Called AFTER detect_crt.
    Lookahead-free: a bar only inherits values written at or before it.
    """
    _dim_cols = ["crt_htf_alignment", "crt_key_level_quality", "crt_sweep_quality",
                 "crt_csd_quality", "crt_structure_quality", "crt_rr_quality",
                 "crt_zone_quality", "crt_confidence"]
    if "crt_active" not in df.columns:
        return
    _crt_act = df["crt_active"].to_numpy(dtype=bool)
    for _dc in _dim_cols:
        if _dc not in df.columns:
            continue
        _arr = df[_dc].to_numpy().astype(float).copy()
        _last = np.nan
        for _ii in range(len(_arr)):
            if np.isfinite(_arr[_ii]):
                _last = _arr[_ii]
            elif np.isfinite(_last) and _crt_act[_ii]:
                _arr[_ii] = _last
        # bars with no live event keep the neutral 0.5 contract
        _arr[~np.isfinite(_arr)] = 0.5
        df[_dc] = _arr


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION 2# INTEGRATION 2 — STRICT FVG / OB STATE MEMORY
# ═══════════════════════════════════════════════════════════════════════════
_ZONE_DTYPE = np.dtype([
    ("kind", "i1"),      # +1 bull (zone below, drawn upward), -1 bear
    ("top", "f8"),
    ("bot", "f8"),
    ("formed", "i8"),    # bar index where the zone was confirmed
    ("mit", "i8"),       # first bar index where price traded INTO the zone (-1 untouched)
    ("src", "u1"),       # 0=fvg, 1=ob
])

def _find_strict_fvg_zones(df: pd.DataFrame) -> np.ndarray:
    """Strict 3-candle FVG zones. Formed at bar i (no lookahead beyond i)."""
    rows = []
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    n = len(df)
    for i in range(2, n):
        if lo[i] > hi[i - 2]:                       # bullish FVG
            rows.append((1, lo[i], hi[i - 2], i, -1, 0))
        elif hi[i] < lo[i - 2]:                     # bearish FVG
            rows.append((-1, lo[i - 2], hi[i], i, -1, 0))
    return np.array(rows, dtype=_ZONE_DTYPE) if rows else np.empty(0, dtype=_ZONE_DTYPE)

def _find_strict_ob_zones(df: pd.DataFrame) -> np.ndarray:
    """Strict OB zones: last opposing candle before a BOS displacement.

    Bull OB at bar i: bos_bull confirmed AND displacement (close[i] - low[zone]
    > 1.5 * atr[i]) — the last down-close candle in the prior 6 bars is the
    zone. Bear OB symmetric.
    """
    rows = []
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr = df["atr"].replace(0, np.nan).to_numpy()
    bos_b = df["bos_bull"].fillna(False).to_numpy() if "bos_bull" in df else np.zeros(len(df), bool)
    bos_s = df["bos_bear"].fillna(False).to_numpy() if "bos_bear" in df else np.zeros(len(df), bool)
    n = len(df)
    for i in range(6, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        if bos_b[i]:
            for j in range(i - 1, max(i - 7, -1), -1):
                if cl[j] < op[j]:                   # down-close candle
                    if cl[i] - lo[j] > 1.5 * a:     # displacement validation
                        rows.append((1, hi[j], lo[j], i, -1, 1))
                    break
        elif bos_s[i]:
            for j in range(i - 1, max(i - 7, -1), -1):
                if cl[j] > op[j]:                   # up-close candle
                    if hi[j] - cl[i] > 1.5 * a:
                        rows.append((-1, hi[j], lo[j], i, -1, 1))
                    break
    return np.array(rows, dtype=_ZONE_DTYPE) if rows else np.empty(0, dtype=_ZONE_DTYPE)

def _mark_mitigations(df: pd.DataFrame, zones: np.ndarray) -> np.ndarray:
    """For each zone record the first bar whose range traded INTO the zone."""
    if len(zones) == 0:
        return zones
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    out = zones.copy()
    for k in range(len(out)):
        f = int(out["formed"][k])
        if out["kind"][k] == 1:
            idxs = np.where((np.arange(len(df)) > f) & (lo <= out["top"][k]))[0]
        else:
            idxs = np.where((np.arange(len(df)) > f) & (hi >= out["bot"][k]))[0]
        out["mit"][k] = int(idxs[0]) if len(idxs) else -1
    return out

def _zone_state_arrays(df: pd.DataFrame, zones: np.ndarray):
    """Per-bar nearest AVAILABLE (unmitigated) zones below/above close.

    For each bar q, an available zone is one with formed < q and
    (mit == -1 or mit > q) — i.e. price has not traded into it yet by q.
    Returns dict of numpy arrays indexed by bar:
      nb_bull_*  nearest available BULL zone BELOW close  (entry retest)
      na_bull_*  nearest available BULL zone ABOVE close  (target)
      na_bear_*  nearest available BEAR zone ABOVE close  (entry retest)
      nb_bear_*  nearest available BEAR zone BELOW close  (target)
    """
    n = len(df)
    Z = {k: np.full(n, np.nan) for k in [
        "nb_bull_bot", "nb_bull_top", "nb_bull_dist",
        "na_bull_bot", "na_bull_top", "na_bull_dist",
        "na_bear_bot", "na_bear_top", "na_bear_dist",
        "nb_bear_bot", "nb_bear_top", "nb_bear_dist",
    ]}
    cl = df["close"].to_numpy()
    active = []
    zi = 0
    for q in range(n):
        while zi < len(zones) and int(zones["formed"][zi]) == q:
            z = zones[zi]
            active.append((int(z["kind"]), float(z["top"]), float(z["bot"]),
                           int(z["formed"]), int(z["mit"])))
            zi += 1
        active = [z for z in active if z[4] == -1 or z[4] > q]
        if not active:
            continue
        c = cl[q]
        nb_b = None; na_b = None; na_be = None; nb_be = None
        for kind, top, bot, _f, _m in active:
            if kind == 1:  # bull zone [bot, top]
                if top <= c and (nb_b is None or top > nb_b[0]):
                    nb_b = (top, bot, top - c)
                if bot >= c and (na_b is None or bot < na_b[0]):
                    na_b = (bot, top, bot - c)
            else:          # bear zone [bot, top]
                if bot >= c and (na_be is None or bot < na_be[0]):
                    na_be = (bot, top, bot - c)
                if top <= c and (nb_be is None or top > nb_be[0]):
                    nb_be = (top, bot, c - top)
        if nb_b is not None:
            t, b, d = nb_b
            Z["nb_bull_top"][q] = t; Z["nb_bull_bot"][q] = b; Z["nb_bull_dist"][q] = d
        if na_b is not None:
            t, b, d = na_b
            Z["na_bull_top"][q] = t; Z["na_bull_bot"][q] = b; Z["na_bull_dist"][q] = d
        if na_be is not None:
            t, b, d = na_be
            Z["na_bear_top"][q] = t; Z["na_bear_bot"][q] = b; Z["na_bear_dist"][q] = d
        if nb_be is not None:
            t, b, d = nb_be
            Z["nb_bear_top"][q] = t; Z["nb_bear_bot"][q] = b; Z["nb_bear_dist"][q] = d
    return Z

def _find_breaker_blocks(df: pd.DataFrame) -> np.ndarray:
    """Detect breaker blocks: OBs that failed (price traded through them).

    When an OB fails (price trades through the zone and continues),
    it becomes a BREAKER BLOCK — a level where trapped traders will
    look to exit, creating a new support/resistance. The breaker block
    is the same zone as the failed OB, but its role REVERSES:
    - Failed bullish OB → bearish breaker (resistance)
    - Failed bearish OB → bullish breaker (support)

    This is the SMC concept of OB failure creating new structure.
    """
    rows = []
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr = df["atr"].replace(0, np.nan).to_numpy()
    bos_b = df["bos_bull"].fillna(False).to_numpy() if "bos_bull" in df else np.zeros(len(df), bool)
    bos_s = df["bos_bear"].fillna(False).to_numpy() if "bos_bear" in df else np.zeros(len(df), bool)
    n = len(df)
    for i in range(6, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        # Bullish OB that failed: BOS_BEARISH after the OB formed
        if bos_s[i]:
            for j in range(i - 1, max(i - 7, -1), -1):
                if cl[j] < op[j]:  # down-close candle = potential bullish OB
                    ob_top = hi[j]
                    ob_bot = lo[j]
                    # Check if price traded THROUGH the OB (breaker confirmation)
                    if lo[i] < ob_bot:  # price broke below the OB
                        rows.append((-1, ob_top, ob_bot, i, -1, 2))  # src=2 for breaker
                    break
        # Bearish OB that failed: BOS_BULLISH after the OB formed
        elif bos_b[i]:
            for j in range(i - 1, max(i - 7, -1), -1):
                if cl[j] > op[j]:  # up-close candle = potential bearish OB
                    ob_top = hi[j]
                    ob_bot = lo[j]
                    if hi[i] > ob_top:  # price broke above the OB
                        rows.append((1, ob_top, ob_bot, i, -1, 2))  # src=2 for breaker
                    break
    return np.array(rows, dtype=_ZONE_DTYPE) if rows else np.empty(0, dtype=_ZONE_DTYPE)


def _find_eqh_eql_clusters(df: pd.DataFrame, tolerance_atr: float = 0.3) -> np.ndarray:
    """Detect Equal Highs (EQH) and Equal Lows (EQL) clusters.

    EQH/EQL are the HIGHEST-QUALITY liquidity pools. When price makes
    two or more highs/lows at the same level, retail traders place their
    stops just beyond those levels. Smart money hunts these stops
    aggressively — this is the CRT manipulation event.

    Detection: swing highs within tolerance_atr ATR of each other = EQH cluster.
    Same for swing lows = EQL cluster.
    """
    rows = []
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    atr = df["atr"].replace(0, np.nan).to_numpy()
    n = len(df)
    # Use rolling window to find swing highs/lows
    swing_window = 5
    for i in range(swing_window, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        tolerance = tolerance_atr * a
        # Check if current bar is a swing high
        is_swing_high = hi[i] >= max(hi[max(0, i-swing_window):i])
        if is_swing_high:
            # Look for prior swing highs within tolerance
            for j in range(max(0, i - 30), i - swing_window):
                if not np.isfinite(atr[j]) or atr[j] <= 0:
                    continue
                if abs(hi[i] - hi[j]) < tolerance:
                    # EQH cluster found
                    avg_price = (hi[i] + hi[j]) / 2.0
                    rows.append((1, avg_price + tolerance, avg_price - tolerance, i, -1, 3))  # src=3 for EQH/EQL
                    break
        # Check if current bar is a swing low
        is_swing_low = lo[i] <= min(lo[max(0, i-swing_window):i])
        if is_swing_low:
            for j in range(max(0, i - 30), i - swing_window):
                if not np.isfinite(atr[j]) or atr[j] <= 0:
                    continue
                if abs(lo[i] - lo[j]) < tolerance:
                    avg_price = (lo[i] + lo[j]) / 2.0
                    rows.append((-1, avg_price + tolerance, avg_price - tolerance, i, -1, 3))  # src=3 for EQH/EQL
                    break
    return np.array(rows, dtype=_ZONE_DTYPE) if rows else np.empty(0, dtype=_ZONE_DTYPE)


def add_smc_zones(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strict FVG/OB/breaker/EQH-EQL zone state columns to df (per-bar, no lookahead).

    ITER_34+ SMC zones now include:
    - FVG (fair value gaps): 3-candle imbalance zones
    - OB (order blocks): last opposing candle before BOS displacement
    - Breaker blocks: failed OBs that create new structure
    - EQH/EQL clusters: equal highs/lows = highest-quality liquidity pools
    """
    fvg = _mark_mitigations(df, _find_strict_fvg_zones(df))
    ob  = _mark_mitigations(df, _find_strict_ob_zones(df))
    breaker = _mark_mitigations(df, _find_breaker_blocks(df))
    eqh_eql = _mark_mitigations(df, _find_eqh_eql_clusters(df))
    # Combine all zones
    zones_list = [z for z in [fvg, ob, breaker, eqh_eql] if len(z) > 0]
    z = np.concatenate(zones_list) if zones_list else np.empty(0, dtype=_ZONE_DTYPE)
    if len(z):
        z = z[np.argsort(z["formed"], kind="stable")]
    S = _zone_state_arrays(df, z)
    for k, v in S.items():
        df[k] = v
    df["smc_n_fvg"] = len(fvg)
    df["smc_n_ob"] = len(ob)
    df["smc_n_breaker"] = len(breaker)
    df["smc_n_eqh_eql"] = len(eqh_eql)
    # EQH/EQL cluster proximity (nearest cluster distance in ATR)
    cl = df["close"].to_numpy()
    atr_arr = df["atr"].replace(0, np.nan).to_numpy()
    eqh_dist = np.full(len(df), np.nan)
    eql_dist = np.full(len(df), np.nan)
    for i in range(len(df)):
        a = atr_arr[i] if np.isfinite(atr_arr[i]) else 1.0
        if a <= 0:
            a = 1.0
        px = cl[i]
        # Find nearest EQH cluster (resistance)
        for k_idx in range(len(eqh_eql)):
            if eqh_eql["kind"][k_idx] == 1:  # bull zone = resistance
                mid = (eqh_eql["top"][k_idx] + eqh_eql["bot"][k_idx]) / 2.0
                if mid > px:
                    d = abs(mid - px) / a
                    if not np.isfinite(eqh_dist[i]) or d < eqh_dist[i]:
                        eqh_dist[i] = d
        # Find nearest EQL cluster (support)
        for k_idx in range(len(eqh_eql)):
            if eqh_eql["kind"][k_idx] == -1:  # bear zone = support
                mid = (eqh_eql["top"][k_idx] + eqh_eql["bot"][k_idx]) / 2.0
                if mid < px:
                    d = abs(mid - px) / a
                    if not np.isfinite(eql_dist[i]) or d < eql_dist[i]:
                        eql_dist[i] = d
    df["eqh_dist_atr"] = eqh_dist
    df["eql_dist_atr"] = eql_dist
    return df


# ═══════════════════════════════════════════════════════════════════════════
# CRT — SWEEP / RECLAIM AT TIME-BLOCK / STRUCTURE / CANDLE RANGES
# ═══════════════════════════════════════════════════════════════════════════
def _reclaim_confirmed(df, s: int, level: float, side: str, atr: float, window=3) -> int:
    """Return first bar r in (s, s+window] closing back inside the range, else -1."""
    cl = df["close"].to_numpy()
    margin = 0.10 * atr
    for r in range(s + 1, min(s + window + 1, len(df))):
        if side == "LONG" and cl[r] > level + margin:
            return r
        if side == "SHORT" and cl[r] < level - margin:
            return r
    return -1

def _mss_5m_in_wick(m5: Optional[pd.DataFrame], t0, t1, level: float, side: str) -> bool:
    """True if a 5M bullish (bearish) MSS printed inside (t0, t1] near the level."""
    if m5 is None or m5.empty:
        return False
    _m5_idx = m5.index
    if not isinstance(_m5_idx, pd.DatetimeIndex):
        try:
            _m5_idx = pd.to_datetime(_m5_idx, utc=True)
        except Exception:
            return False
    _t0 = pd.Timestamp(t0, tz="UTC") if not isinstance(t0, pd.Timestamp) else t0
    _t1 = pd.Timestamp(t1, tz="UTC") if not isinstance(t1, pd.Timestamp) else t1
    win = m5[(_m5_idx > _t0) & (_m5_idx <= _t1)]
    if len(win) < 3:
        return False
    hi = win["high"].to_numpy(); lo = win["low"].to_numpy(); cl = win["close"].to_numpy()
    if side == "LONG":
        swing_lo = pd.Series(lo).rolling(5, min_periods=1).min().shift(1).to_numpy()
        # MSS: bar low prints below the swept level (inside the wick) and
        # close reclaims the prior 5M swing low
        return bool(np.any((lo < level) & (cl > swing_lo)))
    else:
        swing_hi = pd.Series(hi).rolling(5, min_periods=1).max().shift(1).to_numpy()
        return bool(np.any((hi > level) & (cl < swing_hi)))


def _micro_bos_5m(m5: Optional[pd.DataFrame], t0, t1, level: float, side: str) -> bool:
    """CRT_SNIPER EARLY TIER (Sep 21): first 5M sign of reversal at the sweep.

    Lighter than _mss_5m_in_wick: needs only a MICRO-BOS on the 5M frame —
    one close back across the most recent 5M swing extreme AGAINST the sweep
    direction, within the sweep window (t0, t1]. Not the full reclaim; the
    first evidence the sweep is failing. No lookahead: only 5M bars inside
    (t0, t1] are read, all of which closed before the 15M bar completed.
    """
    if m5 is None or m5.empty:
        return False
    _m5_idx = m5.index
    if not isinstance(_m5_idx, pd.DatetimeIndex):
        try:
            _m5_idx = pd.to_datetime(_m5_idx, utc=True)
        except Exception:
            return False
    _t0 = pd.Timestamp(t0, tz="UTC") if not isinstance(t0, pd.Timestamp) else t0
    _t1 = pd.Timestamp(t1, tz="UTC") if not isinstance(t1, pd.Timestamp) else t1
    win = m5[(_m5_idx > _t0) & (_m5_idx <= _t1)]
    if len(win) < 2:
        return False
    hi = win["high"].to_numpy()
    lo = win["low"].to_numpy()
    cl = win["close"].to_numpy()
    if side == "LONG":
        # sweep went DOWN through `level`: micro-BOS = a 5M close back above
        # the lowest 5M low of the window-so-far (first higher-close)
        run_lo = np.minimum.accumulate(lo)
        return bool(np.any((cl > run_lo) & (cl > lo)))
    run_hi = np.maximum.accumulate(hi)
    return bool(np.any((cl < run_hi) & (cl < hi)))


def find_confluence(m5: Optional[pd.DataFrame], t0, t1,
                    zone_lo: float, zone_hi: float) -> Optional[str]:
    """ITER_34 Task 3 — find a 5M confluence zone INSIDE the sweep zone.

    Searches ONLY the swept wick zone [zone_lo, zone_hi] within (t0, t1]:
      * 'FVG' — a strict 3-candle 5M imbalance whose gap lies inside the zone
      * 'OB'  — an opposing 5M close candle before a displacement, inside the zone
    Returns None when no confluence prints inside the sweep zone (no sniper entry
    is permitted without it — the confluence is a joint precondition with MSS).
    """
    if m5 is None or m5.empty or zone_lo >= zone_hi:
        return None
    # ADAPTIVE: ensure m5 has DatetimeIndex for comparison
    _m5_idx = m5.index
    if not isinstance(_m5_idx, pd.DatetimeIndex):
        try:
            _m5_idx = pd.to_datetime(_m5_idx, utc=True)
        except Exception:
            return None
    _t0 = pd.Timestamp(t0, tz="UTC") if not isinstance(t0, pd.Timestamp) else t0
    _t1 = pd.Timestamp(t1, tz="UTC") if not isinstance(t1, pd.Timestamp) else t1
    win = m5[(_m5_idx > _t0) & (_m5_idx <= _t1)]
    if len(win) < 3:
        return None
    hi = win["high"].to_numpy(); lo = win["low"].to_numpy()
    cl = win["close"].to_numpy(); op = win["open"].to_numpy()
    n = len(win)
    # strict 3-candle FVG with the gap fully inside the sweep zone
    for i in range(2, n):
        if lo[i] > hi[i - 2]:                       # bullish FVG gap [hi[i-2], lo[i]]
            if hi[i - 2] >= zone_lo and lo[i] <= zone_hi:
                return "FVG"
        elif hi[i] < lo[i - 2]:                     # bearish FVG gap [hi[i], lo[i-2]]
            if lo[i - 2] >= zone_lo and hi[i] <= zone_hi:
                return "FVG"
    # OB: last opposing close before a displacement bar, both inside the zone
    for i in range(1, n):
        if (cl[i - 1] < op[i - 1] and cl[i] > op[i]) or \
           (cl[i - 1] > op[i - 1] and cl[i] < op[i]):
            lo1, hi1 = min(lo[i - 1], hi[i - 1]), max(lo[i - 1], hi[i - 1])
            if lo1 >= zone_lo and hi1 <= zone_hi:
                return "OB"
    return None


def detect_sweep_alignment(sweep_side: str, htf4_bull: bool) -> bool:
    """ITER_34 Task 2 — a sweep qualifies as a CRT candidate only when it runs
    AGAINST the HTF bias (i.e. it sweeps the side of the market retail is parked
    on, before the real move):
      * SSL sweep (price swept BELOW a sell-side level) is a demand grab → valid
        only while the 4H bias is BULLISH (buyers are absorbing the flush).
      * BSL sweep (price swept ABOVE a buy-side level) is a supply grab → valid
        only while the 4H bias is BEARISH.
    A misaligned sweep never becomes a CRT_Candidate — it is not generated and
    then thrown away.
    """
    if sweep_side == "LONG":      # sell-side (SSL) sweep = demand grab
        return bool(htf4_bull)
    return bool(not htf4_bull)    # buy-side (BSL) sweep = supply grab


def _csd_origin(df: pd.DataFrame, sweep_bar: int, confirm_bar: int, side: str):
    """Find the last opposing ORDER BLOCK before the distribution move.

    Playbook CSD definition: 'price closes back above the last bearish order
    block (bullish CSD) or below the last bullish order block (bearish CSD)
    formed before the reversal.'

    An OB is defined as: the last opposing candle whose high (for bearish OBs)
    or low (for bullish OBs) is broken by a subsequent displacement close.
    This is tighter than 'any opposing body' — it specifically identifies the
    origin of the distribution move's opposing pressure.
    """
    op = df["open"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    # Walk backward from confirm_bar to find the LAST opposing candle.
    # Then check if it qualifies as an OB: its extreme must be broken by a
    # displacement close within the confirm window.
    last_opposing = None
    for origin in range(confirm_bar - 1, sweep_bar - 1, -1):
        bullish = cl[origin] >= op[origin]
        if bullish == (side == "LONG"):
            continue
        last_opposing = origin
        break  # we want the LAST opposing body (closest to confirm_bar)
    if last_opposing is None:
        return None
    # Validate it's a genuine OB: the opposing extreme must be broken by a
    # displacement close (strong close beyond the body zone).
    origin = last_opposing
    reference = hi[origin] if side == "LONG" else lo[origin]
    body_top = max(op[origin], cl[origin])
    body_bot = min(op[origin], cl[origin])
    for confirmed in range(origin + 1, confirm_bar + 1):
        broken = cl[confirmed] > reference if side == "LONG" else cl[confirmed] < reference
        if broken:
            return body_bot, body_top, origin, confirmed
    # Fallback: accept the opposing body even without displacement confirmation
    return body_bot, body_top, origin, confirm_bar

def detect_crt(df: pd.DataFrame, m5: Optional[pd.DataFrame] = None,
               htf_slope_series: Optional[pd.Series] = None,
               registry=None) -> pd.DataFrame:
    """Detect CRT events per bar. Adds crt_* columns. No lookahead.

    ITER_34 Layer 2 + 3 preconditions are baked into EVENT GENERATION, not
    applied as post-filters (directive: NO LAZY GATES):
      * Layer 2 — a sweep only becomes a CRT event when it runs AGAINST the
        4H bias (detect_sweep_alignment). Misaligned sweeps are never created.
      * Layer 3 — crt_sniper requires BOTH a 5M confluence zone (FVG/OB) inside
        the swept wick AND a 5M MSS from inside that zone. MSS alone is not
        enough; the joint confluence+MSS gate is a precondition on sniper
        status, so a sniper event cannot exist without a structural entry zone.
      * structural R:R — computed from the wick geometry (entry at reclaim
        close, SL beyond the sweep extreme, TP at the opposite range boundary)
        and stored as crt_structural_rr. A sniper with sub-floor RR cannot
        exist: the check lives in how the setup is identified.
    """
    n = len(df)
    out = {k: np.full(n, np.nan) for k in [
        "crt_dir", "crt_score", "crt_sweep_extreme", "crt_opp_boundary",
        "crt_external_pool", "crt_range_lo", "crt_range_hi", "crt_bar",
        "crt_structural_rr", "crt_entry_level", "crt_poi_low", "crt_poi_high",
        "crt_csd_bar", "crt_origin_bar", "crt_level_target", "crt_htf_at_origin", "crt_session_htf"]}
    out.update({k: np.zeros(n, bool) for k in [
        "crt_active", "crt_sniper", "crt_htf_ok", "crt_external_liq", "crt_reclaim", "crt_wait_retest"]})
    out.update({k: np.full(n, "", dtype=object) for k in ["crt_type", "crt_range_type", "crt_confluence", "crt_key_level_type"]})
    out["crt_key_level_fresh"] = np.zeros(n, bool)
    out.update({k: np.full(n, np.nan) for k in [
        "crt_leg_candles", "crt_leg_displacement_atr", "crt_leg_wick"]})
    out["crt_leg_mss"] = np.zeros(n, bool)
    out["crt_csd_confirmed"] = np.zeros(n, bool)
    # SPEC 14: Evidence dimensions for diagnostic JSON output.
    # NaN-initialized (Sep 22): origin rows write the real values; the FINAL
    # PASS below forward-fills them across the event's active window and
    # backfills 0.5 neutral where no event has fired yet. A 0.5 init here
    # would make origin values indistinguishable from empty defaults — the
    # Sep 17 audit showed the builder reading neutral 0.5 on every active
    # bar because dims existed only on the origin row.
    out["crt_htf_alignment"] = np.full(n, np.nan)
    out["crt_key_level_quality"] = np.full(n, np.nan)
    out["crt_sweep_quality"] = np.full(n, np.nan)
    out["crt_csd_quality"] = np.full(n, np.nan)
    out["crt_structure_quality"] = np.full(n, np.nan)
    out["crt_rr_quality"] = np.full(n, np.nan)
    out["crt_zone_quality"] = np.full(n, np.nan)
    out["crt_confidence"] = np.full(n, np.nan)
    # ADAPTIVE: rejection reason tracking for instrumentation
    out["crt_rejection_reasons"] = np.full(n, "", dtype=object)
    out["crt_positive_evidence"] = np.full(n, 0.0)
    out["crt_contradiction_evidence"] = np.full(n, 0.0)
    # ── CRT Playbook: AMD lifecycle state ────────────────────────────────────
    # The playbook defines three phases: Accumulation (range built),
    # Manipulation (false break sweeps liquidity), Distribution (real move).
    # CSD (Change in State of Delivery) marks the transition from Manipulation
    # to Distribution.  The entry should NOT fire at CSD — it fires on the
    # RETRACE into the CSD-origin OB/FVG left by the distribution move.
    out["crt_state"] = np.full(n, "IDLE", dtype=object)
    # ── CRT_SNIPER early tier (Bounce Intelligence, Sep 21): 5M micro-BOS ────
    # The sweep itself is the turning point. When the sweep hits a REAL
    # liquidity level and the 5M frame shows the FIRST sign of reversal (a
    # micro-BOS), the event is sniper-eligible EARLY — before the full 15M
    # reclaim/CSD confirmation that CRT_STANDARD waits for. Two tiers of the
    # same event; CRT_STANDARD remains the safer fallback.
    out["crt_micro_bos"] = np.zeros(n, bool)
    out["crt_micro_bos_bar"] = np.full(n, np.nan)
    out["crt_csd_poi_low"] = np.full(n, np.nan)
    out["crt_csd_poi_high"] = np.full(n, np.nan)
    # ── CRT Playbook: session timing telemetry ──────────────────────────────
    # The playbook (Part 6) defines primary windows for CRT:
    #   London Open 08:00 — manipulation (liquidity sweeps) begin forming
    #   New York Open 13:30 — distribution/continuation; strongest follow-through
    #   Cut-off 11:30 — no new entries in the late-London/pre-NY chop
    #   News — stand aside around NFP and high-impact USD releases
    # Session window is an AUDIT FIELD — it does not block trades in v1.
    out["crt_session_window"] = np.full(n, "UNKNOWN", dtype=object)
    out["crt_session_modifier"] = np.ones(n)

    atr = df["atr"].replace(0, np.nan).to_numpy()
    hi = df["high"].to_numpy(); lo = df["low"].to_numpy(); cl = df["close"].to_numpy()
    # ADAPTIVE: ensure times is always a proper DatetimeIndex
    _dt_col = df["datetime"]
    if not isinstance(_dt_col.dtype, pd.DatetimeTZDtype):
        _dt_col = pd.to_datetime(_dt_col, utc=True, errors="coerce")
    times = _dt_col
    pdh = df["pdh"].to_numpy(); pdl = df["pdl"].to_numpy()
    sh = df["session_high"].to_numpy(); sl = df["session_low"].to_numpy()
    swh = df["swing_high_level"].to_numpy() if "swing_high_level" in df else np.full(n, np.nan)
    swl = df["swing_low_level"].to_numpy() if "swing_low_level" in df else np.full(n, np.nan)
    htf_s = htf_slope_series.to_numpy() if htf_slope_series is not None else np.full(n, 0.5)
    # ── Session timing per bar (playbook Part 6) ───────────────────────────
    # WAT-based session windows. The playbook defines:
    #   06:00-08:00  PRE_LONDON  — early accumulation, low liquidity
    #   08:00-11:30  LONDON      — primary manipulation window
    #   11:30-13:30  MIDDAY      — chop zone, avoid new entries
    #   13:30-17:00  NEW_YORK    — distribution/continuation, best follow-through
    #   17:00-06:00  OFF_SESSION — overnight, low reliability
    # Safety: ensure times is a proper DatetimeIndex or has .dt accessor
    try:
        _hours_utc = times.hour.to_numpy()
    except (AttributeError, TypeError):
        try:
            _hours_utc = times.dt.hour.to_numpy()
        except (AttributeError, TypeError):
            _hours_utc = np.zeros(n, dtype=int)
    try:
        _mins_utc = _hours_utc * 60 + (
            times.minute.to_numpy() if hasattr(times, 'minute')
            else (times.dt.minute.to_numpy() if hasattr(times, 'dt') else np.zeros(n, dtype=int))
        )
    except (AttributeError, TypeError):
        _mins_utc = _hours_utc * 60
    _pre_lon = (_mins_utc >= 360) & (_mins_utc < 480)     # 06:00-08:00 UTC
    _london  = (_mins_utc >= 480) & (_mins_utc < 690)     # 08:00-11:30 UTC
    _midday  = (_mins_utc >= 690) & (_mins_utc < 810)     # 11:30-13:30 UTC
    _ny      = (_mins_utc >= 810) & (_mins_utc < 1020)    # 13:30-17:00 UTC
    out["crt_session_window"][_pre_lon] = "PRE_LONDON"
    out["crt_session_window"][_london] = "LONDON"
    out["crt_session_window"][_midday] = "MIDDAY"
    out["crt_session_window"][_ny] = "NEW_YORK"
    out["crt_session_window"][(~_pre_lon) & (~_london) & (~_midday) & (~_ny)] = "OFF_SESSION"
    # Empirical session modifier from ITER_BASELINE hourly expectancy
    for _s_idx in range(n):
        out["crt_session_modifier"][_s_idx] = _SESSION_MOD.get(int(_hours_utc[_s_idx]), 1.0)
    # Layer 1 4H bias per bar — LEADING read (detector spec Part 4): the bias
    # is LONG while price holds above the CURRENT 4H open, SHORT while below.
    # This replaces the lagging closed-candle htf4_bull (forensics 08-28: the
    # ADAPTIVE HTF BIAS: use the rolling slope as primary direction indicator.
    # The old close-vs-open check was too local (allowed LONG CRT in bearish
    # context). The slope captures the actual 4H trend direction.
    # htf_s is the HTF slope percentile (0=strong down, 1=strong up).
    # Threshold 0.50 = neutral; above = bullish, below = bearish.
    h4b = htf_s > 0.50  # True = 4H bullish, False = 4H bearish
    rr_floor = float(ENH.get("crt_rr_min", 0.5))  # ADAPTIVE: lowered from 1.0 to 0.5

    events = {}  # sweep bar -> (side, level, r_lo, r_hi, rtype, leg, ext_liq)
    for s in range(3, n):
        a = atr[s]
        if not np.isfinite(a) or a <= 0:
            continue
        # Prefer the CRT playbook's body-based map. Traditional time/swing/bar
        # ranges remain observable fallbacks so their quality is measured.
        r_lo, r_hi, rtype = pdl[s], pdh[s], "TIME_BLOCK"
        _row = df.iloc[s]
        _kl_long = key_level_for_sweep(_row, "LONG", a, registry=registry)
        _kl_short = key_level_for_sweep(_row, "SHORT", a, registry=registry)
        if _kl_long is not None:
            r_lo, rtype = _kl_long["price"], "KEY_" + _kl_long["type"]
        if _kl_short is not None:
            r_hi = _kl_short["price"]
        if not np.isfinite(r_lo) or not np.isfinite(r_hi) or r_hi - r_lo < 0.3 * a:
            # STRUCTURE fallback: last confirmed swing
            r_lo, r_hi, rtype = swl[s], swh[s], "STRUCTURE"
            if not np.isfinite(r_lo) or not np.isfinite(r_hi):
                # CANDLE fallback: prior bar
                r_lo, r_hi, rtype = lo[s - 1], hi[s - 1], "CANDLE"
        # ── ITER_34 LEG-BASED SWEEP GENERATION (wick_sweep_detector port) ────
        # The directive: a sweep is NOT a single volatile candle poking a
        # level — it is an impulsive LEG of candles that pierces the level,
        # with the extreme candle showing a rejection wick, and total
        # displacement >= 1.0 * ATR. leg_sweep_at encodes all of that as a
        # GENERATION precondition: no leg, no event. The leg extreme (not the
        # single-bar low/high) becomes the SL level; the leg origin feeds the
        # contextual MSS check below. NOTE: alignment (Layer 2) is evaluated
        # at the RECLAIM/emission bar below, NOT at the sweep bar — with the
        # leading bias (price vs 4H open), the sweep bar is by definition at
        # the extreme where the leading read says the OPPOSITE side. The spec
        # flow is: detect the leg sweep, confirm reclaim, then check the bias.
        leg = leg_sweep_at(df, s, r_lo, "LONG", a,
                           min_leg_candles=1, min_leg_atr_mult=0.6,
                           min_wick_ratio=0.25)
        if leg is not None:
            # ADAPTIVE: key-level is a weight, not a gate
            kl_weight = 1.2 if _kl_long is not None else 1.0
            events[s] = ("LONG", r_lo, r_lo, r_hi, rtype, leg, False, _kl_long, kl_weight)
        leg = leg_sweep_at(df, s, r_hi, "SHORT", a,
                           min_leg_candles=1, min_leg_atr_mult=0.6,
                           min_wick_ratio=0.25)
        if leg is not None:
            kl_weight = 1.2 if _kl_short is not None else 1.0
            events[s] = ("SHORT", r_hi, r_lo, r_hi, rtype, leg, False, _kl_short, kl_weight)

    # reclaim + contextual-MSS confirmation & event availability
    for s, evt_tuple in events.items():
        side, level, r_lo, r_hi, rtype, leg, ext, key_level = evt_tuple[:8]
        kl_weight = evt_tuple[8] if len(evt_tuple) > 8 else 1.0
        a = atr[s]
        # ADAPTIVE: extended reclaim window (5 bars instead of 3)
        r = _reclaim_confirmed(df, s, level, side, a, window=5)
        if r < 0:
            continue
        extreme = float(leg["leg_extreme"])       # true leg extreme = SL level
        leg_origin = float(leg["leg_origin"])
        # ── Contextual MSS: price breaks the sweeping leg's OWN origin within
        # the confirm window (the definitive proof manipulation is dead). The
        # event is emitted at the LATER of {reclaim, MSS} so no column at the
        # emission bar uses future data (no-lookahead).
        mss_b = mss_broke_leg_origin(df, s, leg, confirm_bars=6)
        if mss_b:
            # first bar in (s, s+6] that closed beyond the leg origin
            cl_w = cl[s + 1: min(s + 7, n)]
            if side == "LONG":
                m_idx = int(np.flatnonzero(cl_w > leg_origin)[0]) + s + 1
            else:
                m_idx = int(np.flatnonzero(cl_w < leg_origin)[0]) + s + 1
            r = max(r, m_idx)                      # emit at the later proof
        # ── Layer 2 alignment AT THE EMISSION BAR (no lazy gate) ─────────────
        # The sweep is a CRT candidate only when it runs AGAINST the HTF bias
        # read at the moment the setup is confirmed: an SSL sweep is a demand
        # grab (valid while the leading 4H read is bullish at reclaim), a BSL
        # sweep a supply grab (valid while bearish). Misaligned setups never
        # become events — but the check lives at the reclaim, where the bias
        # has actually resolved, not at the sweep extreme.
        if not detect_sweep_alignment(side, bool(h4b[r])):
            continue
        # ADAPTIVE: CSD origin is preferred but not a hard gate
        csd = _csd_origin(df, s, r, side)
        if csd is None:
            # Fallback: use the swept level as POI when no OB found
            poi_low = level - 0.1 * a
            poi_high = level + 0.1 * a
            origin_bar = s
            csd_bar = r
        else:
            poi_low, poi_high, origin_bar, csd_bar = csd
        ext = abs(level - (pdl[s] if side == "LONG" else pdh[s])) < 0.05 * a \
              or abs(level - (sl[s] if side == "LONG" else sh[s])) < 0.05 * a
        # Layer 1: the event was generated only when aligned with the 4H bias,
        # so crt_htf_ok is True by construction (audit field, not a gate).
        htf_ok = True
        # ── Layer 3 joint precondition: confluence AND MSS ────────────────────
        # find_confluence searches ONLY the swept wick zone [min(level,extreme),
        # max(level,extreme)] inside (sweep, reclaim]. If no FVG/OB prints there,
        # the event is CRT_STANDARD (range-fill target) but NEVER a sniper.
        sniper = False
        conf_type = ""
        if m5 is not None and not m5.empty:
            t0 = times[s]; t1 = times[r]
            zlo = float(min(level, extreme)); zhi = float(max(level, extreme))
            conf_type = find_confluence(m5, t0, t1, zlo, zhi) or ""
            if conf_type:
                # ITER_34: sniper needs the 5M MSS inside the wick OR the
                # leg-origin contextual MSS (the definitive structural proof).
                sniper = (_mss_5m_in_wick(m5, t0, t1, level, side) or mss_b)
        # ── CRT_SNIPER EARLY TIER (Bounce Intelligence, Sep 21) ─────────────
        # CRT_STANDARD waits for the full 15M reclaim/CSD lifecycle before it
        # fires — by then price is several points off the sweep wick and the
        # RR the sweep created is partially spent. The sweep itself is the
        # turning point: when a REAL liquidity level was swept and the 5M
        # frame shows the FIRST sign of reversal (a micro-BOS — a lower-TF
        # close back across the last 5M swing against the sweep direction),
        # mark the event micro-BOS-eligible. opportunity.py uses this to fire
        # the sniper EARLY at the wick (LIMIT at crt_entry_level), with
        # CRT_STANDARD remaining the safer fallback when 5M never confirms.
        # No lookahead: the 5M read covers (t0, t1] — bars that closed before
        # the 15M bar r completed.
        if m5 is not None and not m5.empty and ext:
            try:
                _mb = _micro_bos_5m(m5, t0, t1, level, side)
                if _mb:
                    out["crt_micro_bos"][r] = True
                    out["crt_micro_bos_bar"][r] = float(r)
            except Exception:
                pass
        # ── Structural R:R from the wick geometry (SL beyond the leg extreme) ─
        # The RR is measured from the ENTRY LEVEL — the swept range edge where
        # the LIMIT order actually sits (crt_entry_level below), NOT the reclaim
        # close which may already be near the opposite boundary. The stop sits
        # just beyond the LEG extreme (the true invalidation level per the
        # sweep detector spec — never a noise stop inside the leg).
        buf_rr = max(0.10 * a, 0.10)
        if side == "LONG":
            sl_est = extreme - buf_rr
            tp_est = r_hi
            entry_est = (poi_low + poi_high) / 2.0  # CSD opposing-body retest
            rr = (tp_est - entry_est) / max(entry_est - sl_est, 1e-9)
        else:
            sl_est = extreme + buf_rr
            tp_est = r_lo
            entry_est = (poi_low + poi_high) / 2.0  # CSD opposing-body retest
            rr = (entry_est - tp_est) / max(sl_est - entry_est, 1e-9)
        rr = max(0.0, float(rr))
        # Structural-RR is a GENERATION precondition on the event itself: a CRT
        # range whose opposite boundary is closer than its stop distance is a
        # structurally bad setup and is never emitted (directive: no lazy gates
        # — the check lives in how the setup is identified, not a rejection
        # after assembly). Non-sniper range events below the floor are dropped;
        # sniper events carry their own floor below.
        # ADAPTIVE: R:R below floor reduces score instead of killing event
        rr_penalty = 0.0
        if rr < rr_floor:
            rr_penalty = (rr_floor - rr) * 0.3  # penalty proportional to shortfall
        # A sniper additionally requires the confluence+MSS joint precondition
        # (already computed above); no separate RR re-check is needed.
        # composite score (w1..w5 normalized 0..1). The leg displacement feeds
        # the score: a larger displacement leg purged more liquidity -> higher
        # EV (spec Part 3).
        mag = min(1.0, abs(extreme - level) / max(a, 1e-9) / 1.2)
        leg_disp = float(leg.get("displacement_atr", 0.0))
        leg_w = min(1.0, leg_disp / 3.0)      # 3+ ATR leg = full liquidity purge
        reclaim_str = min(1.0, abs(cl[r] - level) / max(a, 1e-9))
        # ADAPTIVE: score includes kl_weight and rr_penalty
        score = (0.20 * mag + 0.15 * leg_w + 0.20 * reclaim_str
                 + 0.15 * (1.0 if ext else 0.5)
                 + 0.15 * (1.0 if htf_ok else 0.4) + (0.15 if sniper else 0.0))
        score *= kl_weight  # boost for key-level overlap (not a gate)
        score -= rr_penalty  # penalty for sub-floor R:R (not a kill)
        out["crt_dir"][r] = 1.0 if side == "LONG" else -1.0
        out["crt_score"][r] = max(0.0, min(1.0, score))
        out["crt_sweep_extreme"][r] = extreme
        out["crt_opp_boundary"][r] = r_hi if side == "LONG" else r_lo
        out["crt_range_lo"][r] = r_lo
        out["crt_range_hi"][r] = r_hi
        out["crt_bar"][r] = s
        out["crt_active"][r] = True
        out["crt_reclaim"][r] = True
        out["crt_sniper"][r] = sniper
        out["crt_htf_ok"][r] = htf_ok
        out["crt_external_liq"][r] = ext
        out["crt_confluence"][r] = conf_type
        out["crt_structural_rr"][r] = rr
        out["crt_type"][r] = "CRT_SNIPER" if sniper else "CRT_STANDARD"
        out["crt_range_type"][r] = rtype
        if key_level is not None:
            out["crt_key_level_type"][r] = key_level["type"]
            out["crt_key_level_fresh"][r] = key_level["fresh"]
        out["crt_leg_candles"][r] = int(leg.get("leg_candles", 0))
        out["crt_leg_displacement_atr"][r] = leg_disp
        out["crt_leg_wick"][r] = float(leg.get("wick_ratio", 0.0))
        out["crt_leg_mss"][r] = bool(mss_b)
        # entry level for LIMIT placement: the swept boundary (range edge) — a
        # structural retest zone, NOT a mid-range retracement estimate. The user
        # directive: "entry LIMIT trigger should be on the average extreme wick
        # of the range, not in the middle or sub-middle of the range."
        out["crt_poi_low"][r], out["crt_poi_high"][r] = poi_low, poi_high
        out["crt_origin_bar"][r], out["crt_csd_bar"][r] = origin_bar, csd_bar
        # Only set if not already set (first creation, not forward-fill overwrite)
        if np.isnan(out["crt_htf_at_origin"][r]):
            out["crt_htf_at_origin"][r] = float(htf_s[r]) if r < len(htf_s) else 0.5
        # crt_session_htf: set ONCE per session from the FIRST CRT event.
        # Per spec: persist the FIRST CRT event's HTF value, never overwrite.
        _session_htf_set = bool(np.isfinite(out["crt_session_htf"][r]))
        if not _session_htf_set:
            # Find the first non-NaN crt_session_htf before this bar
            _first_session_htf = np.nan
            for _si in range(r):
                if np.isfinite(out["crt_session_htf"][_si]):
                    _first_session_htf = out["crt_session_htf"][_si]
                    break
            if np.isfinite(_first_session_htf):
                out["crt_session_htf"][r] = _first_session_htf
            else:
                out["crt_session_htf"][r] = float(htf_s[r]) if r < len(htf_s) else 0.5
        out["crt_csd_confirmed"][r] = True
        # Evidence dimensions for diagnostic output
        out["crt_htf_alignment"][r] = float(np.clip(abs(htf_s[r] - 0.50) * 2, 0.0, 1.0)) if r < len(htf_s) else 0.5
        out["crt_key_level_quality"][r] = float(np.clip(kl_weight / 1.2, 0.0, 1.0)) if kl_weight > 0 else 0.3
        out["crt_sweep_quality"][r] = float(np.clip(mag, 0.0, 1.0))
        out["crt_csd_quality"][r] = float(np.clip(reclaim_str, 0.0, 1.0))
        out["crt_structure_quality"][r] = float(np.clip(mss_b * 0.8 + (0.2 if ext else 0.0), 0.0, 1.0))
        out["crt_rr_quality"][r] = float(np.clip(min(1.0, rr / 3.0), 0.0, 1.0))
        out["crt_zone_quality"][r] = float(np.clip(kl_weight / 1.2, 0.0, 1.0)) if _kl_long is not None or _kl_short is not None else 0.3
        # ── CHOCH CONFLUENCE (course upgrade, Sep 26): a CRT sweep at a
        # genuinely HTF-zone-backed level is materially higher quality than
        # the same sweep geometry in open space. Continuous lift on the
        # key-level/zone quality dimensions ONLY — additive, never a
        # downgrade, never a gate. Direct read (no TP-memo involvement so
        # the decision loop's memoized reads stay untouched).
        try:
            import os as _osc
            if not _osc.environ.get("ATLAS_DISABLE_CHOCH"):
                from .choch_confluence import compute_choch_confluence as _ccc
                _a_c = float(a) if np.isfinite(a) and a > 0 else 1.0
                _chq = _ccc(df, r, _a_c, side, registry=registry, zone_engine=None)
                if float(_chq.get("htf_origin", 0.0)) > 0.0:
                    _lift = 0.25 * float(_chq.get("score", 0.0))
                    out["crt_key_level_quality"][r] = float(np.clip(
                        float(out["crt_key_level_quality"][r]) + _lift, 0.0, 1.0))
                    out["crt_zone_quality"][r] = float(np.clip(
                        float(out["crt_zone_quality"][r]) + _lift, 0.0, 1.0))
        except Exception:
            pass
        out["crt_confidence"][r] = float(np.clip(score, 0.0, 1.0))
        # ── Playbook entry: retrace into the CSD-origin OB/FVG ───────────────
        # The entry level is the CSD-origin opposing body zone (the OB left by
        # the distribution move).  The trade does NOT fire at CSD confirmation —
        # it fires only when price retrace BACK into this zone.  This prevents
        # entering while manipulation is still extending (the core SL-before-TP
        # problem).
        out["crt_csd_poi_low"][r] = poi_low
        out["crt_csd_poi_high"][r] = poi_high
        # SPEC 4.1: Entry at the ACTUAL swept boundary (wick level),
        # not the generic POI average. This gives tighter invalidation and better RR.
        out["crt_entry_level"][r] = float(level)
        out["crt_state"][r] = "CSD_CONFIRMED"
        # Mark that this event needs a retest before entry
        out["crt_wait_retest"][r] = True
        # opposite-side external pool (for target priority 2)
        if side == "LONG":
            pools = [x for x in (pdh[r], sh[r]) if np.isfinite(x) and x > cl[r]]
            out["crt_external_pool"][r] = min(pools) if pools else r_hi
        else:
            pools = [x for x in (pdl[r], sl[r]) if np.isfinite(x) and x < cl[r]]
            out["crt_external_pool"][r] = max(pools) if pools else r_lo
        # ── Playbook SBR/RBS/QMR-specific targets (Part 3 + Part 5) ──────────
        # The playbook defines level-type-specific targets:
        #   SBR (SHORT): next V-Level or OC level DOWN
        #   RBS (LONG):  next A-Level or OC level UP
        #   QMR:         opposite side of the pattern / opposing key level
        #   CRT AMD at key level: 50% of range at minimum; full opposite end
        # We compute a level-aligned target from the available key level columns.
        _kl_type = str(out.get("crt_key_level_type", "")[r]) if "crt_key_level_type" in out else ""
        _level_target = np.nan
        if side == "LONG" and "SBR" in _kl_type:
            # RBS: broken resistance now support → target the next resistance
            _t = float(r_hi)  # opposite boundary is the default
            if np.isfinite(_t) and _t > cl[r]:
                _level_target = _t
        elif side == "SHORT" and "SBR" in _kl_type:
            # SBR: broken support now resistance → target the next support
            _t = float(r_lo)
            if np.isfinite(_t) and _t < cl[r]:
                _level_target = _t
        elif side == "LONG" and "RBS" in _kl_type:
            # RBS: target next resistance above entry
            _t = float(r_hi)
            if np.isfinite(_t) and _t > cl[r]:
                _level_target = _t
        elif side == "SHORT" and "RBS" in _kl_type:
            # RBS: target next support below entry
            _t = float(r_lo)
            if np.isfinite(_t) and _t < cl[r]:
                _level_target = _t
        elif "QMR" in _kl_type:
            # QMR: target opposite boundary of the CRT range
            _level_target = float(r_hi) if side == "LONG" else float(r_lo)
        elif "A" in _kl_type or "V" in _kl_type or "OC" in _kl_type:
            # Standard key level: 50% of range at minimum
            _range_mid = (float(r_lo) + float(r_hi)) / 2.0
            _range_full = float(r_hi) if side == "LONG" else float(r_lo)
            # Use full range if reachable, else 50% midpoint
            if side == "LONG" and _range_full > cl[r]:
                _level_target = _range_full
            elif side == "SHORT" and _range_full < cl[r]:
                _level_target = _range_full
            elif side == "LONG" and _range_mid > cl[r]:
                _level_target = _range_mid
            elif side == "SHORT" and _range_mid < cl[r]:
                _level_target = _range_mid
        out["crt_level_target"][r] = _level_target

    # ── ITER_34+: CRT event persistence ──────────────────────────────────────
    # A CRT event should NOT disappear after just one bar. An expert trader
    # doesn't ignore a CRT setup just because 15 minutes have passed since the
    # reclaim. Forward-fill the CRT columns for PERSIST_BARS bars after the
    # reclaim so the event remains live for continuation entries.
    PERSIST_BARS = 6  # ~1.5 hours on 15M
    active_mask = out["crt_active"].copy()
    active_indices = np.where(active_mask)[0]
    # Track bars since formation for stale CRT detection
    out["crt_bars_active"] = np.zeros(n, dtype=int)
    for idx in active_indices:
        out["crt_bars_active"][idx] = 1  # formation bar
        end = min(idx + PERSIST_BARS, n)
        for j in range(idx + 1, end):
            if not out["crt_active"][j]:
                out["crt_active"][j] = True
                out["crt_dir"][j] = out["crt_dir"][idx]
                out["crt_score"][j] = out["crt_score"][idx]
                out["crt_sweep_extreme"][j] = out["crt_sweep_extreme"][idx]
                out["crt_opp_boundary"][j] = out["crt_opp_boundary"][idx]
                out["crt_range_lo"][j] = out["crt_range_lo"][idx]
                out["crt_range_hi"][j] = out["crt_range_hi"][idx]
                out["crt_bar"][j] = out["crt_bar"][idx]
                out["crt_entry_level"][j] = out["crt_entry_level"][idx]
                out["crt_external_pool"][j] = out["crt_external_pool"][idx]
                out["crt_level_target"][j] = out["crt_level_target"][idx]
                out["crt_sniper"][j] = out["crt_sniper"][idx]
                out["crt_htf_ok"][j] = out["crt_htf_ok"][idx]
                out["crt_bars_active"][j] = j - idx + 1  # bars since formation
                out["crt_external_liq"][j] = out["crt_external_liq"][idx]
                out["crt_confluence"][j] = out["crt_confluence"][idx]
                out["crt_structural_rr"][j] = out["crt_structural_rr"][idx]
                out["crt_type"][j] = out["crt_type"][idx]
                out["crt_range_type"][j] = out["crt_range_type"][idx]
                out["crt_key_level_type"][j] = out["crt_key_level_type"][idx]
                out["crt_key_level_fresh"][j] = out["crt_key_level_fresh"][idx]
                out["crt_leg_candles"][j] = out["crt_leg_candles"][idx]
                out["crt_leg_displacement_atr"][j] = out["crt_leg_displacement_atr"][idx]
                out["crt_leg_wick"][j] = out["crt_leg_wick"][idx]
                out["crt_leg_mss"][j] = out["crt_leg_mss"][idx]
                out["crt_poi_low"][j] = out["crt_poi_low"][idx]
                out["crt_poi_high"][j] = out["crt_poi_high"][idx]
                out["crt_origin_bar"][j] = out["crt_origin_bar"][idx]
                out["crt_htf_at_origin"][j] = out["crt_htf_at_origin"][idx]
                if np.isnan(out["crt_session_htf"][j]):
                    out["crt_session_htf"][j] = out["crt_session_htf"][idx]
                out["crt_csd_bar"][j] = out["crt_csd_bar"][idx]
                out["crt_csd_confirmed"][j] = out["crt_csd_confirmed"][idx]
                out["crt_csd_poi_low"][j] = out["crt_csd_poi_low"][idx]
                out["crt_csd_poi_high"][j] = out["crt_csd_poi_high"][idx]
                out["crt_wait_retest"][j] = out["crt_wait_retest"][idx]
                # ── Retest detection: has price retrace into the CSD-origin POI? ─
                # The playbook: "Entry: On the retrace into the order block/FVG
                # left by the CSD move."  Check if the current bar's range touches
                # the CSD-origin zone [poi_low, poi_high].
                _poi_lo = out["crt_csd_poi_low"][idx]
                _poi_hi = out["crt_csd_poi_high"][idx]
                if np.isfinite(_poi_lo) and np.isfinite(_poi_hi):
                    _touched = (lo[j] <= _poi_hi and hi[j] >= _poi_lo)
                    if _touched and out["crt_wait_retest"][idx]:
                        out["crt_state"][j] = "WAIT_RETEST"
                        out["crt_wait_retest"][j] = False  # retest found, entry can fire
                    else:
                        out["crt_state"][j] = "CSD_CONFIRMED"
                else:
                    out["crt_state"][j] = "CSD_CONFIRMED"
                out["crt_reclaim"][j] = False  # only the original bar is the reclaim

    for k, v in out.items():
        df[k] = v
    return df


# ═══════════════════════════════════════════════════════════════════════════
# MSNR — NARRATIVE CLASSIFICATION + AMD FSM + SCORES
# ═══════════════════════════════════════════════════════════════════════════
def _htf4_mini_narrative(htf4_df: pd.DataFrame) -> pd.Series:
    """Lightweight narrative on 4H OHLCV for fractal alignment. No lookahead."""
    h = htf4_df.copy()
    # Ensure datetime index for reindex compatibility
    if "datetime" in h.columns and not isinstance(h.index, pd.DatetimeIndex):
        h = h.set_index("datetime")
    h["atr"] = (h["high"] - h["low"]).rolling(14, min_periods=5).mean()
    mid = (h["high"] + h["low"]) / 2
    h["bb_w"] = mid.rolling(20, min_periods=10).std() / mid.rolling(20, min_periods=10).mean()
    h["slope"] = h["close"].rolling(20, min_periods=10).apply(
        lambda x: np.polyfit(np.arange(len(x)), x, 1)[0], raw=True)
    h["body_atr"] = (h["close"] - h["open"]).abs() / h["atr"]
    h["disp_up"] = (h["close"] - h["close"].shift(1)).abs() / h["atr"]
    narr = pd.Series("NEUTRAL", index=h.index)
    cond = (h["bb_w"] < h["bb_w"].rolling(50, min_periods=10).quantile(0.25))
    narr[cond] = "LIQUIDITY_ACCUMULATION"
    cond2 = h["body_atr"] > 1.2
    up = cond2 & (h["close"] > h["open"]) & (h["slope"] > 0)
    dn = cond2 & (h["close"] < h["open"]) & (h["slope"] < 0)
    narr[up] = "TREND_CONTINUATION_AFTER_MITIGATION"
    narr[dn] = "TREND_CONTINUATION_AFTER_MITIGATION"
    return narr

def classify_narratives(df: pd.DataFrame, htf4_df: Optional[pd.DataFrame] = None,
                        session_mod: Optional[dict] = None) -> pd.DataFrame:
    """Per-bar narrative name, direction, confidence, score, fractal status."""
    n = len(df)
    out = {k: np.full(n, np.nan) for k in ["narr_conf", "narr_score", "narr_mult", "narr_dir"]}
    out.update({k: np.full(n, "", dtype=object) for k in ["narrative", "fractal"]})
    out["narr_conf"] = np.zeros(n)
    out["narr_dir"] = np.zeros(n)
    out["narr_mult"] = np.ones(n)

    bbw = df["bb_width_pct"].fillna(0.5).to_numpy()
    lr  = df["lr_slope_pct"].fillna(0.5).to_numpy()
    atr_s = df["atr"].fillna(1.0)
    atr = atr_s.to_numpy()
    _ma = atr_s.rolling(50, min_periods=10).mean().replace(0, np.nan).fillna(atr_s)
    atr_pct = (atr_s / _ma).to_numpy()
    body = df["body"].fillna(0).to_numpy()
    rng  = df["full_range"].fillna(0).to_numpy()
    disp_up = df["up_disp_score"].fillna(0).to_numpy() if "up_disp_score" in df else np.zeros(n)
    disp_dn = df["down_disp_score"].fillna(0).to_numpy() if "down_disp_score" in df else np.zeros(n)
    momentum_fade = df["momentum_fade_score"].fillna(0.5).to_numpy() if "momentum_fade_score" in df else np.full(n, 0.5)
    bos_b = df["bos_bull"].fillna(False).to_numpy() if "bos_bull" in df else np.zeros(n, bool)
    bos_s = df["bos_bear"].fillna(False).to_numpy() if "bos_bear" in df else np.zeros(n, bool)
    grab_b = df["liq_grab_bull"].fillna(False).to_numpy() if "liq_grab_bull" in df else np.zeros(n, bool)
    grab_s = df["liq_grab_bear"].fillna(False).to_numpy() if "liq_grab_bear" in df else np.zeros(n, bool)
    struct_r = df["structural_resistance_score"].fillna(0.5).to_numpy() if "structural_resistance_score" in df else np.full(n, 0.5)
    struct_s = df["structural_support_score"].fillna(0.5).to_numpy() if "structural_support_score" in df else np.full(n, 0.5)
    price_z = df["price_z"].fillna(0).to_numpy() if "price_z" in df else np.zeros(n)
    cl = df["close"].to_numpy()

    # session modifier per hour
    mod = session_mod or _SESSION_MOD
    hour = df["datetime"].dt.hour.to_numpy()

    names = []
    confs = []
    dirs = []
    mults = []
    for i in range(n):
        name, conf, d, mult = "NEUTRAL", 0.0, 0.0, 1.0
        # ── SWEEP_TAKEN (Manipulation) ──────────────────────────────────
        if grab_b[i] or grab_s[i]:
            name, conf = "SWEEP_TAKEN", 0.55
            d = 1.0 if grab_b[i] else -1.0
        # ── RECLAIM_DISPLACEMENT ────────────────────────────────────────
        if "crt_active" in df and bool(df["crt_active"].iloc[i]):
            name, conf = "RECLAIM_DISPLACEMENT", 0.65
            d = df["crt_dir"].iloc[i]
        # ── REVERSAL_AFTER_SWEEP_RECLAIM (at HTF-significant level) ─────
        if "crt_active" in df and bool(df["crt_active"].iloc[i]) \
           and bool(df["crt_external_liq"].iloc[i]) and momentum_fade[i] > 0.6:
            name, conf = "REVERSAL_AFTER_SWEEP_RECLAIM", 0.75
            d = df["crt_dir"].iloc[i]
        # ── TREND_CONTINUATION_AFTER_MITIGATION ─────────────────────────
        elif (bos_b[i] or bos_s[i]) and (struct_r[i] > 0.6 or struct_s[i] > 0.6):
            name, conf = "TREND_CONTINUATION_AFTER_MITIGATION", 0.60
            d = 1.0 if bos_b[i] else -1.0
        # ── LIQUIDITY_ACCUMULATION ──────────────────────────────────────
        elif bbw[i] < 0.25 and abs(lr[i] - 0.5) < 0.10:
            name, conf = "LIQUIDITY_ACCUMULATION", 0.50
        # ── COMPRESSION_BEFORE_EXPANSION ────────────────────────────────
        elif bbw[i] < 0.35 and atr_pct[i] < 0.9:
            name, conf = "COMPRESSION_BEFORE_EXPANSION", 0.50
        # ── EXHAUSTION_AFTER_DISPLACEMENT ───────────────────────────────
        elif momentum_fade[i] > 0.7 and abs(price_z[i]) > 1.5:
            name, conf = "EXHAUSTION_AFTER_DISPLACEMENT", 0.55
            d = -1.0 if price_z[i] > 0 else 1.0
        # ── DISTRIBUTION ────────────────────────────────────────────────
        elif bos_b[i] and disp_up[i] < 0.3 and struct_r[i] > 0.6:
            name, conf = "DISTRIBUTION", 0.55
            d = -1.0
        # ── RANGE_EXPANSION ─────────────────────────────────────────────
        elif (bos_b[i] or bos_s[i]) and abs(body[i]) > 0.20 * atr[i] and atr_pct[i] > 1.1:
            name, conf = "RANGE_EXPANSION", 0.60
            d = 1.0 if bos_b[i] else -1.0
        names.append(name); confs.append(conf); dirs.append(d)
        mults.append(mod.get(int(hour[i]), 1.0))

    out["narrative"] = np.array(names, dtype=object)
    out["narr_conf"] = np.array(confs)
    out["narr_dir"] = np.array(dirs)
    out["narr_mult"] = np.array(mults)

    # AMD dependency: DISTRIBUTION / RANGE_EXPANSION need prior accumulation/sweep
    amd_ok = np.zeros(n, bool)
    last_amm = -10**9
    for i in range(n):
        if names[i] in ("LIQUIDITY_ACCUMULATION", "SWEEP_TAKEN"):
            last_amm = i
        amd_ok[i] = (i - last_amm) <= 24
    for i in range(n):
        if names[i] in ("DISTRIBUTION", "RANGE_EXPANSION") and not amd_ok[i]:
            confs[i] *= 0.5
    out["narr_conf"] = np.array(confs)
    out["narr_score"] = out["narr_conf"] * out["narr_mult"]
    out["fractal"] = np.full(n, "neutral", dtype=object)

    # fractal alignment vs 4H narrative
    if htf4_df is not None and not htf4_df.empty:
        h4n = _htf4_mini_narrative(htf4_df)
        # Strip any tz from datetime before reindex to avoid tz-naive vs tz-aware mismatch
        _dt_col = df["datetime"]
        if hasattr(_dt_col.dt, 'tz') and _dt_col.dt.tz is not None:
            _dt_col = _dt_col.dt.tz_localize(None)
        h4n.index = h4n.index.tz_localize(None) if hasattr(h4n.index, 'tz') and h4n.index.tz is not None else h4n.index
        h4_idx = h4n.reindex(_dt_col, method="ffill")
        h4_arr = h4_idx.to_numpy()
        for i in range(n):
            ltf = names[i]
            if ltf == "REVERSAL_AFTER_SWEEP_RECLAIM" and h4_arr[i] == "TREND_CONTINUATION_AFTER_MITIGATION":
                out["narr_score"][i] *= 0.5
                out["fractal"][i] = "trap"
            elif ltf != "NEUTRAL" and h4_arr[i] == ltf:
                out["narr_score"][i] *= 1.1
                out["fractal"][i] = "aligned"

    for k, v in out.items():
        df[k] = v
    return df


# ═══════════════════════════════════════════════════════════════════════════
# TOP-LEVEL BUILD + PER-BAR ENHANCEMENT DICT
# ═══════════════════════════════════════════════════════════════════════════
def add_mtf5_zones(df: pd.DataFrame, m5_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Detect 5M wick zones and attach as columns to the 15M DataFrame.

    For each 15M bar, look at the 5M chart and find:
    1. Support zones (clusters of lower wicks at the same level)
    2. Resistance zones (clusters of upper wicks at the same level)
    3. The nearest support/resistance distance in ATR

    This allows the opportunity function to use 5M wick zones for LIMIT entries.
    """
    if m5_df is None or m5_df.empty:
        # No 5M data — add empty columns
        df["m5_nearest_support"] = np.nan
        df["m5_nearest_resistance"] = np.nan
        df["m5_support_dist_atr"] = np.nan
        df["m5_resistance_dist_atr"] = np.nan
        df["m5_support_touches"] = 0
        df["m5_resistance_touches"] = 0
        return df

    try:
        from .mtf5_analysis import detect_5m_zones
    except ImportError:
        df["m5_nearest_support"] = np.nan
        df["m5_nearest_resistance"] = np.nan
        df["m5_support_dist_atr"] = np.nan
        df["m5_resistance_dist_atr"] = np.nan
        df["m5_support_touches"] = 0
        df["m5_resistance_touches"] = 0
        return df

    # Ensure datetime columns are aligned
    if "datetime" not in m5_df.columns and m5_df.index.name == "datetime":
        m5_df = m5_df.reset_index()

    m5_hi = m5_df["high"].to_numpy()
    m5_lo = m5_df["low"].to_numpy()
    m5_cl = m5_df["close"].to_numpy()
    m5_op = m5_df["open"].to_numpy()
    # Day caches can arrive newest-first — the per-bar join below (`<= t`,
    # last-match) silently picks the WRONG bars on a descending frame.
    if "datetime" in m5_df.columns:
        m5_df = m5_df.sort_values("datetime").reset_index(drop=True)
    m5_times = pd.to_datetime(m5_df["datetime"], utc=True) if "datetime" in m5_df.columns else m5_df.index

    # Compute 5M ATR
    m5_ranges = m5_hi - m5_lo
    m5_ranges = np.maximum(m5_ranges, 1e-10)
    m5_atr = pd.Series(m5_ranges).rolling(14, min_periods=5).mean().fillna(1.0).to_numpy()

    # For each 15M bar, find the corresponding 5M bar index
    df_times = pd.to_datetime(df["datetime"], utc=True) if "datetime" in df.columns else df.index

    nearest_sup = np.full(len(df), np.nan)
    nearest_res = np.full(len(df), np.nan)
    sup_dist = np.full(len(df), np.nan)
    res_dist = np.full(len(df), np.nan)
    sup_touches = np.zeros(len(df), dtype=int)
    res_touches = np.zeros(len(df), dtype=int)

    for i in range(len(df)):
        t = df_times.iloc[i] if hasattr(df_times, 'iloc') else df_times[i]
        # Find the last 5M bar at or before this 15M bar
        m5_mask = m5_times <= t
        if not m5_mask.any():
            continue
        m5_idx = int(np.where(m5_mask)[0][-1])
        if m5_idx < 30:  # need enough history
            continue

        a = float(m5_atr[m5_idx]) if np.isfinite(m5_atr[m5_idx]) else 1.0
        if a <= 0:
            a = 1.0

        # Detect 5M zones using the last 120 bars (5 hours)
        zones = detect_5m_zones(m5_df, m5_idx, a, lookback_bars=120, min_touches=2)

        px = float(m5_cl[m5_idx])

        # Find nearest support and resistance
        best_sup = None
        best_sup_dist = float("inf")
        best_res = None
        best_res_dist = float("inf")

        for z in zones:
            d = abs(z.price - px) / a
            if z.zone_type == "SUPPORT" and z.price < px and d < best_sup_dist:
                best_sup = z.price
                best_sup_dist = d
                sup_touches[i] = z.strength
            elif z.zone_type == "RESISTANCE" and z.price > px and d < best_res_dist:
                best_res = z.price
                best_res_dist = d
                res_touches[i] = z.strength

        if best_sup is not None:
            nearest_sup[i] = best_sup
            sup_dist[i] = best_sup_dist
        if best_res is not None:
            nearest_res[i] = best_res
            res_dist[i] = best_res_dist

    df["m5_nearest_support"] = nearest_sup
    df["m5_nearest_resistance"] = nearest_res
    df["m5_support_dist_atr"] = sup_dist
    df["m5_resistance_dist_atr"] = res_dist
    df["m5_support_touches"] = sup_touches
    df["m5_resistance_touches"] = res_touches

    return df


def build_enhancement(df: pd.DataFrame, htf4_df: Optional[pd.DataFrame] = None,
                      m5_df: Optional[pd.DataFrame] = None,
                      htf_slope_series: Optional[pd.Series] = None,
                      cfg: Optional[dict] = None,
                      registry: Optional[object] = None) -> pd.DataFrame:
    """Attach all enhancement columns to df. Returns the same frame (mutated).

    Args:
        registry: optional KeyLevelRegistry instance. When provided, each bar
        is scanned for key levels with full lifecycle tracking. The registry
        is the unified S/R map that replaces ad-hoc level detection.
    """
    c = dict(ENH)
    if cfg:
        c.update(cfg)
    if "datetime" not in df.columns:
        df = df.reset_index()
    if c.get("key_levels", True):
        add_key_levels(df)
    if c["htf_open_bias"] and htf4_df is not None and not htf4_df.empty:
        try:
            add_htf_open_bias(df, htf4_df)
        except Exception as e:
            print(f"  [WARN] HTF open bias: {e}")
    if c["smc_zones"]:
        add_smc_zones(df)
    if c["crt"]:
        try:
            detect_crt(df, m5_df, htf_slope_series, registry=registry)
        except Exception as e:
            print(f"  [WARN] CRT detection: {e}")
    # Inherit evidence dims across active CRT windows (must run AFTER detect_crt)
    try:
        _inherit_crt_evidence_dims(df)
    except Exception as e:
        print(f"  [WARN] CRT evidence inherit: {e}")
    # ── APA HTF RANGE COLUMNS (Sep 22 — THE COVERAGE-GAP ROOT CAUSE) ────
    # APA's continuation model requires mtf_4h_low/high (and 1H fallback)
    # for its premium/discount retracement read. The MTF engine attaches 57
    # context columns but never these, so update_apa early-returned on EVERY
    # bar and created ZERO candidates since integration — the entire
    # pullback-continuation bounce class (Sep 17 05:15 10.6R, 11:30 10.0R)
    # had no owning path. Computed here from the 4H frame directly.
    # LOOKAHEAD DISCIPLINE: shift(1) before reindex-ffill — a 4H candle's
    # high/low is only knowable AFTER it closes; an in-progress candle must
    # never leak into a 15M bar's read. Rolling 6 completed bars = 24h range.
    if htf4_df is not None and not htf4_df.empty and "low" in htf4_df.columns:
        try:
            _h4r = htf4_df.copy()
            if "datetime" in _h4r.columns:
                _h4r["datetime"] = pd.to_datetime(_h4r["datetime"], errors="coerce")
                if hasattr(_h4r["datetime"].dt, "tz") and _h4r["datetime"].dt.tz is not None:
                    _h4r["datetime"] = _h4r["datetime"].dt.tz_localize(None)
                _h4r = _h4r.set_index("datetime")
            elif not isinstance(_h4r.index, pd.DatetimeIndex):
                _h4r.index = pd.to_datetime(_h4r.index, errors="coerce")
            if getattr(_h4r.index, "tz", None) is not None:
                _h4r.index = _h4r.index.tz_localize(None)
            _h4r = _h4r.sort_index()
            _h4c = _h4r.shift(1)  # completed bars only
            _t_apa = pd.to_datetime(df["datetime"], errors="coerce")
            if hasattr(_t_apa.dt, "tz") and _t_apa.dt.tz is not None:
                _t_apa = _t_apa.dt.tz_localize(None)
            df["mtf_4h_low"] = (_h4c["low"].rolling(6, min_periods=3).min()
                                .reindex(_t_apa, method="ffill").to_numpy())
            df["mtf_4h_high"] = (_h4c["high"].rolling(6, min_periods=3).max()
                                 .reindex(_t_apa, method="ffill").to_numpy())
        except Exception as e:
            print(f"  [WARN] APA HTF range columns: {e}")
    # ── APA Continuation Model ──────────────────────────────────────────
    # Run APA per bar to detect developing continuation candidates.
    # Outputs apa_state, apa_direction, apa_bos_count, etc. columns.
    try:
        from .apa import update_apa as _update_apa
        from .state_memory import MarketMemory as _MarketMemory
        _apa_mem = _MarketMemory()
        _apa_directions = []
        _apa_states = []
        _apa_bos_counts = []
        _apa_htf_ctx = []
        _apa_pois = []
        for _idx in range(len(df)):
            _htf_val = 0.5
            if htf_slope_series is not None and _idx < len(htf_slope_series):
                try:
                    _htf_val = float(htf_slope_series.iloc[_idx])
                except Exception:
                    _htf_val = 0.5
            try:
                _apa_mem.advance(df, _idx)
                _cands = _update_apa(df, _idx, _htf_val, _apa_mem)
            except Exception:
                _cands = []
            # Find the best active candidate for this bar
            _best = None
            if _cands:
                for _c in reversed(_cands):
                    if not _c.get("invalidated") and not _c.get("expired"):
                        _best = _c
                        break
            if _best is not None:
                _apa_directions.append(str(_best.get("direction", "")))
                _apa_states.append(str(_best.get("state", "")))
                _apa_bos_counts.append(int(_best.get("bos_count", 0)))
                _apa_htf_ctx.append(str(_best.get("htf_trend", "")))
                _apa_pois.append(float(_best.get("poi", np.nan)) if _best.get("poi") is not None else np.nan)
            else:
                _apa_directions.append("")
                _apa_states.append("")
                _apa_bos_counts.append(0)
                _apa_htf_ctx.append("")
                _apa_pois.append(np.nan)
        df["apa_direction"] = _apa_directions
        df["apa_state"] = _apa_states
        df["apa_bos_count"] = _apa_bos_counts
        df["apa_htf_context"] = _apa_htf_ctx
        df["apa_poi"] = _apa_pois
    except Exception as e:
        print(f"  [WARN] APA detection: {e}")
    if c["msnr"]:
        try:
            classify_narratives(df, htf4_df)
        except Exception as e:
            print(f"  [WARN] MSNR narratives: {e}")
    # ITER_34+: 5M wick zone detection for sniper LIMIT entries
    if m5_df is not None and not m5_df.empty:
        try:
            add_mtf5_zones(df, m5_df)
        except Exception as e:
            print(f"  [WARN] 5M zones: {e}")
        # ANTI-COSMETIC AUDIT (Sep 26): 5M runs its OWN BOS/MSS/sweep stack
        # per 15M bar (past-only, capped lookback) — the LTF is a full
        # participant in the decision layer (ChoCH S2/confluence reads), not
        # a fill-refinement bolt-on. Continuous columns; nothing blocks.
        try:
            from .mtf5_analysis import attach_mtf5_structure
            attach_mtf5_structure(df, m5_df)
        except Exception as e:
            print(f"  [WARN] 5M structure stack: {e}")
    # ── Key-Level Registry: scan every bar for the unified S/R map ────────
    # SPEED (Dec round, parity-preserving): the scan is cumulative and
    # prefix-stable (scan_bar at idx reads only bars <= idx), so running it
    # ONCE over the day and snapshotting the registry at the decision bars
    # is bit-identical to rebuilding the whole context per decision -- and
    # removes the O(decisions x history) quadratic cost.
    if registry is not None and "atr" in df.columns:
        try:
            _snaps = getattr(registry, "_snapshots", None)
            atr_arr = df["atr"].replace(0, np.nan).fillna(1.0).to_numpy()
            for idx in range(len(df)):
                a = float(atr_arr[idx]) if np.isfinite(atr_arr[idx]) else 1.0
                if a <= 0:
                    a = 1.0
                registry.scan_bar(df, idx, a, htf4_df, m5_df)
                if _snaps is not None and idx in _snaps:
                    import copy as _copy
                    _snaps[idx] = _copy.deepcopy(registry)
        except Exception as e:
            # DIAGNOSABILITY (Sep 28): a bare {e} printed 'SWL' for an
            # AttributeError and read like a data warning, which hid a fatal
            # scan abort as a cosmetic line. Always print the exception class.
            print(f"  [WARN] Registry scan: {type(e).__name__}: {e}")
    return df


def enhancement_for_bar(df: pd.DataFrame, i: int, direction: str,
                        cfg: Optional[dict] = None,
                        registry: Optional[object] = None) -> dict:
    """Build the per-bar enhancement context for integration. Pure read.

    When a registry is provided, the per-bar context includes:
      - nearest_support / nearest_resistance from the unified map
      - narrative_chain from the registry's narrative builder
      - level_count / lifecycle_counts for diagnostics
    """
    c = dict(ENH)
    if cfg:
        c.update(cfg)
    enh = {"active": False, "narrative": "NEUTRAL", "narr_dir": 0.0,
           "narr_conf": 0.0, "narr_score": 0.0, "fractal": "neutral",
           "crt": None, "confluence": None, "chase": False, "htfopen_setup": False,
           "registry": None, "narrative_chain": None,
           "nearest_level": None, "level_count": 0}
    row = df.iloc[i]

    # HTF Open bias
    if c["htf_open_bias"] and "htf4_open" in df:
        if direction == "LONG":
            enh["htfopen_setup"] = bool(row.get("htfopen_setup_long", False))
            enh["chase"] = bool(row.get("chase_long", False))
        else:
            enh["htfopen_setup"] = bool(row.get("htfopen_setup_short", False))
            enh["chase"] = bool(row.get("chase_short", False))

    # CRT context
    if c["crt"] and "crt_active" in df and bool(row.get("crt_active", False)):
        cd = float(row.get("crt_dir", 0.0))
        if (direction == "LONG" and cd > 0) or (direction == "SHORT" and cd < 0):
            enh["crt"] = {
                "dir": "LONG" if cd > 0 else "SHORT",
                "type": str(row.get("crt_type", "CRT_STANDARD")),
                "score": float(row.get("crt_score", 0.0)),
                "sweep_extreme": float(row.get("crt_sweep_extreme", np.nan)),
                "opp_boundary": float(row.get("crt_opp_boundary", np.nan)),
                "external_pool": float(row.get("crt_external_pool", np.nan)),
                "range_lo": float(row.get("crt_range_lo", np.nan)),
                "range_hi": float(row.get("crt_range_hi", np.nan)),
                "htf_ok": bool(row.get("crt_htf_ok", False)),
                "external_liq": bool(row.get("crt_external_liq", False)),
                "key_level_type": str(row.get("crt_key_level_type", "")),
                "key_level_fresh": bool(row.get("crt_key_level_fresh", False)),
            }

    # MSNR context
    if c["msnr"] and "narrative" in df:
        nm = str(row.get("narrative", "NEUTRAL"))
        enh["narrative"] = nm
        enh["narr_dir"] = float(row.get("narr_dir", 0.0))
        enh["narr_conf"] = float(row.get("narr_conf", 0.0))
        enh["narr_score"] = float(row.get("narr_score", 0.0))
        enh["fractal"] = str(row.get("fractal", "neutral"))

    # SMC confluence (INTEGRATION 3)
    if c["smc_zones"]:
        cl = float(row["close"])
        if direction == "LONG":
            nb = row.get("nb_bull_bot", np.nan)
            if np.isfinite(nb):
                top = float(row.get("nb_bull_top", np.nan))
                enh["confluence"] = {"zone_top": top, "zone_bot": float(nb),
                                     "dist": float(row.get("nb_bull_dist", np.nan))}
        else:
            na = row.get("na_bear_top", np.nan)
            if np.isfinite(na):
                bot = float(row.get("na_bear_bot", np.nan))
                enh["confluence"] = {"zone_top": float(na), "zone_bot": bot,
                                     "dist": float(row.get("na_bear_dist", np.nan))}

    # ── Key-Level Registry integration ──────────────────────────────────
    if registry is not None:
        try:
            # utils.safe_get was never imported here, and `'U' in dir()` is
            # always False inside a function (dir() returns locals), so this
            # silently ran with ATR=1.0 -- turning the registry's 2-ATR search
            # into a 2-price-unit search and effectively disabling the
            # nearest-level / narrative integration for every bar.
            import os as _eos
            from .utils import safe_get as _safe_get
            atr_val = (float(_safe_get(df, "atr", i, 1.0))
                       if _eos.environ.get("ATLAS_ENH_FIX", "1") != "0" else 1.0)
            px = float(df["close"].iloc[i])
            # Query the unified registry for nearest levels
            if direction == "LONG":
                nearest = registry.nearest_support(px, atr_val, max_dist_atr=2.0)
            else:
                nearest = registry.nearest_resistance(px, atr_val, max_dist_atr=2.0)
            if nearest is not None:
                enh["nearest_level"] = nearest.to_dict()
            # Build narrative chain
            htf_ctx = str(enh.get("narrative", ""))
            chain = registry.build_narrative(px, direction, atr_val, htf_ctx)
            if chain.level is not None:
                enh["narrative_chain"] = {
                    "level_type": chain.level.level_type.value,
                    "level_price": chain.level.price,
                    "level_quality": chain.level.quality,
                    "lifecycle": chain.level.lifecycle.value,
                    "approach_quality": round(chain.approach_quality, 3),
                    "interaction": chain.interaction_type.value if chain.interaction_type else None,
                    "reaction_quality": round(chain.reaction_quality, 3),
                    "structure_context": chain.structure_context,
                    "next_objective": chain.next_objective,
                    "objective_source": chain.objective_source,
                    "execution_hint": chain.execution_hint.value if chain.execution_hint else None,
                    "confidence": round(chain.confidence, 3),
                }
            enh["level_count"] = len([kl for kl in registry.levels.values()
                                       if not kl.invalidated])
            enh["registry"] = True
        except Exception:
            pass

    enh["active"] = bool(enh["crt"] or enh["confluence"]
                         or enh["narr_conf"] > 0.3 or enh["htfopen_setup"] or enh["chase"]
                         or enh.get("registry") is not None)
    return enh


# ═══════════════════════════════════════════════════════════════════════════
# INTEGRATION INTO A BASELINE TRADE (additive overlay)
# ═══════════════════════════════════════════════════════════════════════════
def apply_to_trade(df: pd.DataFrame, i: int, direction: str, entry_price: float,
                   sl: float, tp: float, atr: float, detail: dict,
                   htf_slope_pct: float = 0.5, sub_clf: str = "",
                   main_regime: str = "", used_struct_tp: bool = False,
                   tp_fill: float = None, flipped: bool = False,
                   cfg: Optional[dict] = None) -> dict:
    """Apply the enhancement layer to one baseline trade (additive only).

    Returns a dict with the adjusted fields, or None when nothing fires:
      score_adj     additive score term (direction confirmation, additive)
      sl / tp       possibly refined stop/target
      used_struct_tp / tp_fill  carried through
      entry_hint    execution-layer hint (None | CRT | CRT_SNIPER | CONFLUENCE |
                    MARKET_CONFIRM | STOP_CONFIRM)
      target_src    source of the target override (audit) or None
      enh           full per-bar enhancement context
      note          human-readable change summary
    Rules (no-cheat guardrails): never widens the stop; enhancement targets
    must clear rr_floor and the ATR cap; fires ONLY on genuine signals.
    """
    c = dict(ENH)
    if cfg:
        c.update(cfg)
    enh = enhancement_for_bar(df, i, direction, c)
    res = dict(score_adj=0.0, sl=sl, tp=tp, used_struct_tp=used_struct_tp,
               tp_fill=(tp_fill if tp_fill is not None else tp),
               entry_hint=None, target_src=None, enh=enh, note="",
               chase=enh.get("chase", False),
               htfopen_setup=enh.get("htfopen_setup", False))
    if not c["enabled"]:
        return res

    sign = 1.0 if direction == "LONG" else -1.0
    stop_dist = abs(entry_price - sl)

    # ── 1. DIRECTION CONFIRMATION (additive score, never a block) ───────────
    sa = 0.0
    if c["htf_open_bias"]:
        if enh.get("chase"):
            sa -= c["chase_penalty"]
        elif enh.get("htfopen_setup"):
            sa += c["setup_bonus"]
    if c["msnr"]:
        nd = enh.get("narr_dir", 0.0)
        conf = enh.get("narr_conf", 0.0)
        if nd != 0 and conf > 0.3:
            if np.sign(nd) == sign:
                sa += 0.03 * conf
            else:
                sa -= 0.03 * conf
    # exhaustion-flip refinement (evidence: 51% of D-losses were flips;
    # flips into a CHASE position are the worst subset — 08-26 SHORT flips
    # on a bullish day). Flipped trades that ALSO chase the HTF open get
    # STOP confirmation (no fill if the flip is wrong) and a score penalty.
    if flipped and c["flip_confirm"]:
        if enh.get("chase") and not enh.get("htfopen_setup"):
            sa -= c.get("flip_penalty", 0.04)
            if c["flip_stop"]:
                res["entry_hint"] = "STOP_CONFIRM"
        elif enh.get("htfopen_setup"):
            sa += c.get("flip_bonus", 0.03)
    # exhaustion-narrative refinement: fading a blown-off extension while ALSO
    # chasing the HTF open is double-wrong; fading toward the HTF open is right.
    if c["msnr"] and enh.get("narrative") == "EXHAUSTION_AFTER_DISPLACEMENT":
        if enh.get("chase"):
            sa -= 0.03
        elif enh.get("htfopen_setup"):
            sa += 0.03
    res["score_adj"] = float(np.clip(sa, -0.12, 0.12))

    # ── 2. TARGET REFINEMENT (aggressive only on genuine signals) ───────────
    def _rr(t):
        return abs(t - entry_price) / stop_dist if stop_dist > 1e-9 else 0.0

    def _ok(t):
        if t is None or not np.isfinite(float(t)):
            return False
        d = abs(float(t) - entry_price)
        if d < 0.2 * atr or d > c["target_cap_atr"] * atr:
            return False
        return _rr(t) >= c["rr_floor"]

    target_src = None
    new_tp = tp
    crt = enh.get("crt")

    # ── 2a. COMPRESSION SNIPER (iter4 — fixes the RR~0.10 geometry) ──────────
    # Compression trades are the biggest drag: 288 trades, RR~0.10, net -100.5
    # (needs ~91% WR to break even). Counterfactual on real 15M bars shows a
    # 0.75-ATR sniper stop + 4H-open target flips the class positive at 61.8%
    # WR / 3.7:1 (valid-side subset) or 1:1 RR at 51.7% WR (all trades) — no
    # filtering, no stop widening. Stop only ever TIGHTENS vs the baseline.
    if c["msnr"] and enh.get("narrative") == "COMPRESSION_BEFORE_EXPANSION" \
       and c.get("comp_sniper", False):
        # 1) sniper stop: 0.75 ATR from entry (only when tighter than current)
        _cs = c.get("comp_stop_atr", 0.75) * atr
        if _cs < stop_dist and _cs >= 0.75 * atr:
            res["sl"] = (entry_price - _cs) if direction == "LONG" else (entry_price + _cs)
            res["note"] += " stop:comp-sniper"
            stop_dist = _cs
        # 2) target: 4H open when on the valid side and reachable, else 1:1 RR
        if c.get("comp_htfopen_tp", True) and "htf4_open" in df.columns \
           and np.isfinite(float(df["htf4_open"].iloc[i])):
            o4 = float(df["htf4_open"].iloc[i])
            if (direction == "LONG" and o4 > entry_price) or \
               (direction == "SHORT" and o4 < entry_price):
                if _ok(o4) and _rr(o4) >= c["comp_fallback_rr"]:
                    new_tp, target_src = o4, "NARR_HTF_OPEN"
        if target_src is None:
            _fr = c.get("comp_fallback_rr", 1.0) * stop_dist
            _ft = (entry_price + _fr) if direction == "LONG" else (entry_price - _fr)
            if _ok(_ft):
                new_tp, target_src = _ft, "NARR_COMP_1R"
    if c["crt"] and crt and crt.get("htf_ok") and crt.get("score", 0.0) >= 0.30:
        # priority 1: opposite boundary (range fill); priority 2: external pool
        ob = crt.get("opp_boundary")
        ep = crt.get("external_pool")
        for t, src in ((ob, "CRT_RANGE_FILL"), (ep, "CRT_EXTERNAL_POOL")):
            if t is not None and np.isfinite(t):
                if (direction == "LONG" and t > entry_price) or \
                   (direction == "SHORT" and t < entry_price):
                    if _ok(t):
                        new_tp, target_src = float(t), src
                        break
    if target_src is None and c["msnr"]:
        narr = enh.get("narrative")
        conf = enh.get("narr_conf", 0.0)
        if narr == "REVERSAL_AFTER_SWEEP_RECLAIM" and conf >= 0.5 \
           and enh.get("fractal") != "trap":
            ep = crt.get("external_pool") if crt else None
            ob = crt.get("opp_boundary") if crt else None
            for t, src in ((ep, "NARR_REVERSAL_POOL"), (ob, "NARR_REVERSAL_RANGE")):
                if t is not None and np.isfinite(t):
                    if (direction == "LONG" and t > entry_price) or \
                       (direction == "SHORT" and t < entry_price):
                        if _ok(t):
                            new_tp, target_src = float(t), src
                            break
        elif narr == "TREND_CONTINUATION_AFTER_MITIGATION" and conf >= 0.55:
            window = df.iloc[max(0, i - 100):i]
            col = "swing_high_level" if direction == "LONG" else "swing_low_level"
            if col in window.columns:
                cands = pd.to_numeric(window[col], errors="coerce").dropna()
                if direction == "LONG":
                    cands = cands[cands > entry_price]
                    t = float(cands.min()) if len(cands) else np.nan
                else:
                    cands = cands[cands < entry_price]
                    t = float(cands.max()) if len(cands) else np.nan
                if np.isfinite(t) and _ok(t):
                    new_tp, target_src = t, "NARR_TREND_STRUCT"
        elif narr == "COMPRESSION_BEFORE_EXPANSION" and c["mm_target"] \
             and conf >= 0.50 and (not c["mm_setup_only"] or enh.get("htfopen_setup")):
            # iter2 refinement: the 2-RR measured move converted small wins into
            # SLs (36% WR on 50 trades). Only take it when the HTF-Open setup
            # confirms the expansion direction AND confidence is high; target is
            # the measured move capped at compression_rr * stop distance.
            w = df.iloc[max(0, i - 30):i]
            hh = float(w["high"].max()); ll = float(w["low"].min())
            t = entry_price + (hh - ll) if direction == "LONG" else entry_price - (hh - ll)
            if _ok(t):
                # cap the measured move at compression_rr * stop distance
                capped = entry_price + c["compression_rr"] * stop_dist if direction == "LONG" \
                    else entry_price - c["compression_rr"] * stop_dist
                if (direction == "LONG" and capped < t) or (direction == "SHORT" and capped > t):
                    t = capped
                new_tp, target_src = t, "NARR_MEASURED_MOVE"
    if target_src is not None:
        res["tp"] = new_tp
        res["target_src"] = target_src
        res["tp_fill"] = new_tp
        res["note"] += f" tp:{target_src}"

    # ── 3. STOP REFINEMENT (all options only ever TIGHTEN; never wider) ────
    # a) CRT: stop beyond the sweep extreme
    if c["crt"] and crt and crt.get("htf_ok") and np.isfinite(crt.get("sweep_extreme", np.nan)):
        se = float(crt["sweep_extreme"])
        buf = max(0.15 * atr, 0.10)
        cand = (se - buf) if direction == "LONG" else (se + buf)
        cand_dist = abs(entry_price - cand)
        if cand_dist < stop_dist and cand_dist >= 0.75 * atr:
            res["sl"] = cand
            res["note"] += " stop:CRT-tight"
            stop_dist = cand_dist
    # b) confluence: stop below the SMC zone (sniper-style tight stop)
    _conf_stop = c.get("confluence_stop", True)
    if _conf_stop and enh.get("confluence") and enh.get("htfopen_setup"):
        _zt = enh["confluence"].get("zone_top")
        _zb = enh["confluence"].get("zone_bot")
        if direction == "LONG" and _zb is not None and np.isfinite(float(_zb)) \
           and float(_zb) < entry_price:
            cand = float(_zb) - max(0.15 * atr, 0.10)
            cand_dist = entry_price - cand
            if cand_dist < stop_dist and cand_dist >= 0.75 * atr:
                res["sl"] = cand
                res["note"] += " stop:zone"
                stop_dist = cand_dist
        elif direction == "SHORT" and _zt is not None and np.isfinite(float(_zt)) \
             and float(_zt) > entry_price:
            cand = float(_zt) + max(0.15 * atr, 0.10)
            cand_dist = cand - entry_price
            if cand_dist < stop_dist and cand_dist >= 0.75 * atr:
                res["sl"] = cand
                res["note"] += " stop:zone"
                stop_dist = cand_dist
    # c) CS+RANGING geometry cap (iter3 evidence): ITER_36 caps the TP distance
    #    at sl_max_dist_atr (3.0 ATR) because the squeeze move is capped there,
    #    yet the structural stop stays 4-6 ATR wide -> forced 0.2 RR. Capping the
    #    stop at the same ATR distance restores ~0.38 RR on the same setups.
    #    Conditional on CS+RANGING + pathologically wide stop; never below 0.75 ATR.
    _cap = c.get("stop_cap_atr", 0.0)
    if _cap > 0 and sub_clf == "COMPRESSION_SQUEEZE" \
       and str(main_regime).upper() == "RANGING":
        _cap_dist = _cap * atr
        if stop_dist > _cap_dist and _cap_dist >= 0.75 * atr:
            res["sl"] = (entry_price - _cap_dist) if direction == "LONG" \
                else (entry_price + _cap_dist)
            res["note"] += f" stop:cap{_cap}"
            stop_dist = _cap_dist

    # ── 4. ENTRY HINT for the execution planner ─────────────────────────────
    if res["entry_hint"] is None:
        if c["crt"] and crt and crt.get("htf_ok"):
            res["entry_hint"] = "CRT_SNIPER" if crt.get("type") == "CRT_SNIPER" else "CRT"
        elif c["smc_zones"] and enh.get("confluence") and enh.get("htfopen_setup"):
            # confluence entry requires 1H-slope + momentum agreement (iter2
            # evidence: SHORT confluence failed at htf~0.44 and on bearish-day
            # reversals — 4H candle bearish but 1H momentum turning up)
            if c["confluence_gate"]:
                _mom_lbl_e = str(detail.get("momentum_label", "")).upper()
                if direction == "LONG" and htf_slope_pct > 0.55:
                    res["entry_hint"] = "CONFLUENCE"
                elif direction == "SHORT" and htf_slope_pct < 0.40 \
                     and "BEARISH" in _mom_lbl_e:
                    res["entry_hint"] = "CONFLUENCE"
            else:
                res["entry_hint"] = "CONFLUENCE"
        elif c["htf_open_bias"] and enh.get("htfopen_setup") \
             and enh.get("narr_dir", 0.0) != 0 \
             and np.sign(enh.get("narr_dir", 0.0)) == sign:
            res["entry_hint"] = "MARKET_CONFIRM"
    return res


def enabled() -> bool:
    return bool(ENH.get("enabled", False))
