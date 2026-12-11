"""
leg_analysis.py — Group Candle Overlay Stacking Analysis
=========================================================

Instead of analyzing single candles, this module:
1. Groups candles into LEGS (impulsive moves in one direction)
2. Computes OVERLAY AVERAGES for each group (the averaged characteristics)
3. Compares current leg to PRIOR legs (continuation/exhaustion/reversal)
4. Tracks multi-scale direction (3, 5, 10, 20 bar overlays)
5. Identifies SUPPORT/RESISTANCE from leg extremes + wick clusters

This is the "convoluted average of the full group of progressing candles"
that an expert ICT/SMC trader uses — not the noise of individual candles
but the SMOOTHED line that the group draws.

Core principles:
  - No lookahead: bar i only reads bars <= i
  - No single-candle decisions: every decision uses averaged group data
  - Wick analysis is PRIMARY: wicks show where price was rejected,
    which is the entry logic for CRT sniper entries
  - Direction is tracked through SEQUENCES of candles, not individual bars
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np
import pandas as pd


# ─── DATA STRUCTURES ────────────────────────────────────────────────────────

@dataclass
class LegData:
    """A single leg: an impulsive move in one direction."""
    start_idx: int
    end_idx: int
    direction: str           # "LONG" or "SHORT"
    length: int              # number of candles
    displacement: float      # total price movement (points)
    displacement_atr: float  # displacement in ATR units
    avg_body_atr: float      # average body size (ATR units)
    avg_wick_ratio: float    # average rejection wick fraction
    avg_upper_wick: float    # average upper wick (ATR units)
    avg_lower_wick: float    # average lower wick (ATR units)
    avg_close_pos: float     # average close position (0=low, 1=high)
    net_direction: float     # +1=all bull, -1=all bear, 0=mixed
    body_trend: float        # +1=accelerating, -1=decelerating
    exhaustion: float        # 0-1, higher = more exhausted
    wick_extreme: float      # the most extreme wick in the leg (SL anchor)
    leg_origin: float        # where the leg started (MSS reference)


@dataclass
class OverlaySnapshot:
    """Averaged characteristics of the last N candles (overlay stacking)."""
    avg_body_atr: float       # average momentum (body size)
    avg_upper_wick: float     # average selling pressure
    avg_lower_wick: float     # average buying pressure
    avg_wick_ratio: float     # average rejection quality
    avg_close_pos: float      # average directional control (0=low, 1=high)
    net_direction: float      # +1 = all bullish, -1 = all bearish
    momentum_quality: float   # body * direction = strength * direction
    rejection_quality: float  # best rejection in the group
    body_trend: float         # +1=accelerating, -1=decelerating
    range_expansion: float    # is range expanding or contracting
    composite_direction: float  # weighted direction across all scales
    direction_label: str      # "STRONG_BULL" / "BULL" / "NEUTRAL" / "BEAR" / "STRONG_BEAR"


@dataclass
class StructureLevels:
    """Detected support/resistance from leg extremes + wick clusters."""
    support_levels: List[dict]    # [{price, strength, type, bar_idx}]
    resistance_levels: List[dict]
    nearest_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    support_distance_atr: float = 0.0
    resistance_distance_atr: float = 0.0


# ─── LEG DETECTION ──────────────────────────────────────────────────────────

def trace_leg_back(
    hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, op: np.ndarray,
    end_idx: int, direction: str, max_candles: int = 20
) -> int:
    """Walk backward from end_idx to find the start of a directional leg.

    A leg is a sequence of candles moving predominantly in one direction,
    with minor pullbacks allowed. The leg ends when a clear counter-move
    appears (body reversal without making a new extreme).

    direction == "LONG" : walk back while candles are bearish or making lower lows
    direction == "SHORT": walk back while candles are bullish or making higher highs
    """
    if end_idx < 0:
        return end_idx

    start = end_idx
    if direction == "LONG":
        # Bullish leg: walk back while bearish candles or lower lows
        for j in range(end_idx, max(0, end_idx - max_candles), -1):
            is_bearish = cl[j] <= op[j]
            makes_lower = lo[j] < lo[j - 1] if j > 0 else False
            if is_bearish or makes_lower:
                start = j
            else:
                break
    else:
        # Bearish leg: walk back while bullish candles or higher highs
        for j in range(end_idx, max(0, end_idx - max_candles), -1):
            is_bullish = cl[j] >= op[j]
            makes_higher = hi[j] > hi[j - 1] if j > 0 else False
            if is_bullish or makes_higher:
                start = j
            else:
                break
    return start


def detect_legs(
    df: pd.DataFrame,
    end_idx: int,
    max_legs: int = 5,
    min_candles: int = 2,
) -> List[LegData]:
    """Detect the last N legs ending at or before end_idx.

    Each leg is a directional move of at least min_candles candles.
    Legs are detected by walking backward from end_idx and finding
    direction reversals.
    """
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)

    legs = []
    current_end = end_idx

    for _ in range(max_legs):
        if current_end < min_candles:
            break

        # Determine the direction of the current leg
        # Use the last candle's body direction, or the net movement
        if cl[current_end] >= op[current_end]:
            leg_dir = "LONG"
        else:
            leg_dir = "SHORT"

        # Trace back to find the leg start
        leg_start = trace_leg_back(hi, lo, cl, op, current_end, leg_dir,
                                    max_candles=20)
        leg_len = current_end - leg_start + 1

        if leg_len < min_candles:
            # Too short, try the opposite direction
            leg_dir = "SHORT" if leg_dir == "LONG" else "LONG"
            leg_start = trace_leg_back(hi, lo, cl, op, current_end, leg_dir,
                                        max_candles=20)
            leg_len = current_end - leg_start + 1

        if leg_len < min_candles:
            break

        # Extract leg data
        leg_slice = slice(leg_start, current_end + 1)
        a = float(atr_arr[current_end]) if np.isfinite(atr_arr[current_end]) else 1.0
        if a <= 0:
            a = 1.0

        # Direction extremes
        if leg_dir == "LONG":
            displacement = float(cl[current_end] - lo[leg_start:min(current_end + 1, len(lo))].min())
            leg_extreme = float(lo[leg_start:min(current_end + 1, len(lo))].min())
            leg_origin = float(hi[leg_start:min(current_end + 1, len(hi))].max())
        else:
            displacement = float(hi[leg_start:min(current_end + 1, len(hi))].max() - cl[current_end])
            leg_extreme = float(hi[leg_start:min(current_end + 1, len(hi))].max())
            leg_origin = float(lo[leg_start:min(current_end + 1, len(lo))].min())

        disp_atr = displacement / max(a, 1e-9)

        # Body characteristics
        bodies = np.abs(cl[leg_slice] - op[leg_slice])
        avg_body = float(np.mean(bodies)) / max(a, 1e-9)

        # Wick characteristics
        upper_wicks = hi[leg_slice] - np.maximum(cl[leg_slice], op[leg_slice])
        lower_wicks = np.minimum(cl[leg_slice], op[leg_slice]) - lo[leg_slice]
        ranges = hi[leg_slice] - lo[leg_slice]
        ranges = np.maximum(ranges, 1e-10)

        avg_upper = float(np.mean(upper_wicks)) / max(a, 1e-9)
        avg_lower = float(np.mean(lower_wicks)) / max(a, 1e-9)
        wick_ratios = np.where(leg_dir == "LONG",
                               lower_wicks / ranges,
                               upper_wicks / ranges)
        avg_wick_ratio = float(np.mean(wick_ratios))

        # Close position
        close_pos = (cl[leg_slice] - lo[leg_slice]) / ranges
        avg_close_pos = float(np.mean(close_pos))

        # Net direction: how many candles agree with the leg direction?
        candle_dirs = np.sign(cl[leg_slice] - op[leg_slice])
        net_dir = float(np.mean(candle_dirs))

        # Body trend: are bodies getting larger or smaller?
        if len(bodies) >= 3:
            x = np.arange(len(bodies), dtype=float)
            centered_x = x - x.mean()
            denom = float(np.dot(centered_x, centered_x))
            if denom > 0:
                body_trend = float(np.dot(centered_x, bodies) / denom)
                # Normalize: positive = accelerating, negative = decelerating
                body_trend = np.clip(body_trend / max(a, 1e-9), -1.0, 1.0)
            else:
                body_trend = 0.0
        else:
            body_trend = 0.0

        # Exhaustion: wick growth + body shrinkage + momentum fade
        if len(bodies) >= 3:
            recent_wicks = float(np.mean(wick_ratios[-3:]))
            early_wicks = float(np.mean(wick_ratios[:3])) if len(wick_ratios) >= 6 else recent_wicks
            wick_growth = recent_wicks - early_wicks
            body_shrink = -body_trend  # decelerating = exhausting
            exhaustion = float(np.clip(
                0.5 * max(0, wick_growth) + 0.5 * max(0, body_shrink),
                0.0, 1.0
            ))
        else:
            exhaustion = 0.0

        legs.append(LegData(
            start_idx=leg_start,
            end_idx=current_end,
            direction=leg_dir,
            length=leg_len,
            displacement=displacement,
            displacement_atr=disp_atr,
            avg_body_atr=avg_body,
            avg_wick_ratio=avg_wick_ratio,
            avg_upper_wick=avg_upper,
            avg_lower_wick=avg_lower,
            avg_close_pos=avg_close_pos,
            net_direction=net_dir,
            body_trend=body_trend,
            exhaustion=exhaustion,
            wick_extreme=leg_extreme,
            leg_origin=leg_origin,
        ))

        # Move to the prior leg (start - 1)
        current_end = leg_start - 1

    return legs


# ─── OVERLAY STACKING ───────────────────────────────────────────────────────

def overlay_average(
    df: pd.DataFrame, i: int, n: int = 5
) -> OverlaySnapshot:
    """Compute the averaged characteristics of the last N candles at bar i.

    This is the KEY function: instead of looking at one candle,
    it computes the AVERAGED characteristics of the group.
    This smooths out noise and reveals the TRUE directional pressure.
    """
    if i < 0 or i >= len(df):
        return _neutral_overlay()

    start = max(0, i - n + 1)
    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)

    a = float(atr_arr[i]) if np.isfinite(atr_arr[i]) else 1.0
    if a <= 0:
        a = 1.0

    bodies = np.abs(cl[start:i+1] - op[start:i+1])
    upper_wicks = hi[start:i+1] - np.maximum(cl[start:i+1], op[start:i+1])
    lower_wicks = np.minimum(cl[start:i+1], op[start:i+1]) - lo[start:i+1]
    ranges = hi[start:i+1] - lo[start:i+1]
    ranges = np.maximum(ranges, 1e-10)

    avg_body = float(np.mean(bodies)) / a
    avg_upper = float(np.mean(upper_wicks)) / a
    avg_lower = float(np.mean(lower_wicks)) / a
    wick_ratios = (upper_wicks + lower_wicks) / ranges
    avg_wick_ratio = float(np.mean(wick_ratios))

    close_pos = (cl[start:i+1] - lo[start:i+1]) / ranges
    avg_close_pos = float(np.mean(close_pos))

    # Net direction: average of candle directions
    candle_dirs = np.sign(cl[start:i+1] - op[start:i+1])
    net_dir = float(np.mean(candle_dirs))

    # Momentum quality: body * direction
    momentum_quality = avg_body * abs(net_dir)

    # Rejection quality: the best (largest) rejection wick in the group
    if net_dir > 0:
        rejection_quality = float(np.max(lower_wicks)) / a  # bullish rejection
    else:
        rejection_quality = float(np.max(upper_wicks)) / a  # bearish rejection

    # Body trend: are bodies getting larger or smaller?
    if len(bodies) >= 3:
        x = np.arange(len(bodies), dtype=float)
        centered_x = x - x.mean()
        denom = float(np.dot(centered_x, centered_x))
        if denom > 0:
            body_trend = float(np.dot(centered_x, bodies) / denom) / a
            body_trend = np.clip(body_trend, -1.0, 1.0)
        else:
            body_trend = 0.0
    else:
        body_trend = 0.0

    # Range expansion: is the range of the last 3 bars wider or narrower
    # than the range of the 3 bars before that?
    if len(ranges) >= 6:
        recent_range = float(np.mean(ranges[-3:]))
        prior_range = float(np.mean(ranges[-6:-3]))
        range_expansion = (recent_range - prior_range) / max(prior_range, 1e-10)
    else:
        range_expansion = 0.0

    # Multi-scale composite direction
    composite = net_dir  # base: the group's own direction

    # Direction label
    if net_dir > 0.6:
        direction_label = "STRONG_BULL"
    elif net_dir > 0.2:
        direction_label = "BULL"
    elif net_dir > -0.2:
        direction_label = "NEUTRAL"
    elif net_dir > -0.6:
        direction_label = "BEAR"
    else:
        direction_label = "STRONG_BEAR"

    return OverlaySnapshot(
        avg_body_atr=avg_body,
        avg_upper_wick=avg_upper,
        avg_lower_wick=avg_lower,
        avg_wick_ratio=avg_wick_ratio,
        avg_close_pos=avg_close_pos,
        net_direction=net_dir,
        momentum_quality=momentum_quality,
        rejection_quality=rejection_quality,
        body_trend=body_trend,
        range_expansion=range_expansion,
        composite_direction=composite,
        direction_label=direction_label,
    )


def multi_scale_overlay(
    df: pd.DataFrame, i: int, scales: tuple = (3, 5, 10, 20)
) -> dict:
    """Compute overlay averages at multiple time scales.

    An expert doesn't use just one overlay — they use MULTIPLE scales:
    - 3 bars: immediate (45 min on 15M)
    - 5 bars: short-term (75 min)
    - 10 bars: medium-term (2.5 hours)
    - 20 bars: trend (5 hours)

    Alignment across scales = high conviction.
    Conflict across scales = low conviction.
    """
    overlays = {}
    for n in scales:
        overlays[n] = overlay_average(df, i, n=n)

    # Compute alignment score: how many scales agree on direction?
    directions = [overlays[n].net_direction for n in scales]
    bull_count = sum(1 for d in directions if d > 0.1)
    bear_count = sum(1 for d in directions if d < -0.1)

    if bull_count >= 3:
        alignment = "BULLISH"
        alignment_strength = bull_count / len(scales)
    elif bear_count >= 3:
        alignment = "BEARISH"
        alignment_strength = bear_count / len(scales)
    else:
        alignment = "MIXED"
        alignment_strength = 0.5

    # Weighted composite: shorter scales get more weight (they're more current)
    weights = [1.0 / (n ** 0.5) for n in scales]
    total_weight = sum(weights)
    composite_direction = sum(
        overlays[n].net_direction * w for n, w in zip(scales, weights)
    ) / total_weight

    return {
        "overlays": overlays,
        "alignment": alignment,
        "alignment_strength": alignment_strength,
        "composite_direction": composite_direction,
    }


# ─── WICK CLUSTER DETECTION (for CRT sniper entries) ───────────────────────

def find_wick_clusters(
    df: pd.DataFrame, i: int, direction: str, atr: float,
    lookback: int = 20, cluster_tolerance_atr: float = 0.3
) -> List[dict]:
    """Find clusters of wick extremes — potential entry zones for CRT.

    An expert CRT trader looks for CLUSTERS of wicks at a level, not just
    a single wick. When multiple candles leave wicks at the same price level,
    it indicates that level is being TESTED and REJECTED — the wick cluster
    IS the entry zone for a sniper LIMIT entry.

    Returns list of {price, wick_count, avg_wick_atr, bar_indices}
    sorted by wick_count (strongest clusters first).
    """
    if i < lookback or i >= len(df):
        return []

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()

    start = max(0, i - lookback)
    tolerance = cluster_tolerance_atr * atr

    if direction == "LONG":
        # Collect lower wick extremes
        wick_extremes = []
        for j in range(start, i + 1):
            wick_low = min(cl[j], op[j])
            if lo[j] < wick_low - 0.05 * atr:  # has a meaningful lower wick
                wick_extremes.append((lo[j], j))

        if not wick_extremes:
            return []

        # Cluster the wick extremes
        clusters = _cluster_levels(wick_extremes, tolerance)
        return clusters

    else:
        # Collect upper wick extremes
        wick_extremes = []
        for j in range(start, i + 1):
            wick_high = max(cl[j], op[j])
            if hi[j] > wick_high + 0.05 * atr:  # has a meaningful upper wick
                wick_extremes.append((hi[j], j))

        if not wick_extremes:
            return []

        clusters = _cluster_levels(wick_extremes, tolerance)
        return clusters


def _cluster_levels(
    levels: list, tolerance: float
) -> List[dict]:
    """Group price levels into clusters within tolerance.

    Returns sorted by cluster size (strongest first).
    """
    if not levels:
        return []

    levels_sorted = sorted(levels, key=lambda x: x[0])
    clusters = []
    current_cluster = [levels_sorted[0]]

    for price, bar_idx in levels_sorted[1:]:
        if abs(price - current_cluster[-1][0]) <= tolerance:
            current_cluster.append((price, bar_idx))
        else:
            clusters.append(current_cluster)
            current_cluster = [(price, bar_idx)]
    clusters.append(current_cluster)

    # Build result
    result = []
    for cluster in clusters:
        prices = [p for p, _ in cluster]
        bar_indices = [b for _, b in cluster]
        avg_price = float(np.mean(prices))
        avg_wick = float(np.mean([abs(p - avg_price) for p in prices]))
        result.append({
            "price": avg_price,
            "wick_count": len(cluster),
            "avg_wick_atr": avg_wick,
            "bar_indices": bar_indices,
            "strength": len(cluster) / 3.0,  # normalized: 3+ wicks = strong
        })

    result.sort(key=lambda x: x["strength"], reverse=True)
    return result


# ─── STRUCTURE LEVEL DETECTION ──────────────────────────────────────────────

def detect_structure_levels(
    df: pd.DataFrame, i: int, atr: float,
    lookback: int = 50,
    cluster_tolerance_atr: float = 0.4,
    min_touches: int = 2,
) -> StructureLevels:
    """Detect support and resistance from leg extremes + wick clusters.

    Support/Resistance is NOT just swing highs and lows — it's the PRICE
    LEVELS where multiple wicks, swing extremes, and structural points
    cluster together. The more touches at a level, the stronger it is.

    This is the proper SMC way to detect S/R:
    1. Collect all swing highs, swing lows, wick extremes, session H/L
    2. Cluster them by proximity
    3. Rank by touch count
    """
    if i < lookback or i >= len(df):
        return StructureLevels([], [])

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()

    start = max(0, i - lookback)
    tolerance = cluster_tolerance_atr * atr

    # Collect all candidate levels
    candidates = []

    # Swing highs and lows
    if "swing_high_level" in df.columns:
        for j in range(start, i + 1):
            val = df["swing_high_level"].iloc[j]
            if np.isfinite(val):
                candidates.append(("R", float(val), j))
    if "swing_low_level" in df.columns:
        for j in range(start, i + 1):
            val = df["swing_low_level"].iloc[j]
            if np.isfinite(val):
                candidates.append(("S", float(val), j))

    # Wick extremes (upper wicks = resistance, lower wicks = support)
    for j in range(start, i + 1):
        upper_wick_top = hi[j]
        lower_wick_bot = lo[j]
        body_top = max(cl[j], op[j])
        body_bot = min(cl[j], op[j])

        # Upper wick is meaningful if > 0.15 ATR
        if upper_wick_top - body_top > 0.15 * atr:
            candidates.append(("R", upper_wick_top, j))
        # Lower wick is meaningful if > 0.15 ATR
        if body_bot - lower_wick_bot > 0.15 * atr:
            candidates.append(("S", lower_wick_bot, j))

    # PDH/PDL
    if "pdh" in df.columns:
        val = df["pdh"].iloc[i]
        if np.isfinite(val):
            candidates.append(("R", float(val), i))
    if "pdl" in df.columns:
        val = df["pdl"].iloc[i]
        if np.isfinite(val):
            candidates.append(("S", float(val), i))

    # Session H/L
    if "session_high" in df.columns:
        val = df["session_high"].iloc[i]
        if np.isfinite(val):
            candidates.append(("R", float(val), i))
    if "session_low" in df.columns:
        val = df["session_low"].iloc[i]
        if np.isfinite(val):
            candidates.append(("S", float(val), i))

    # 4H open (key SMC level)
    if "htf4_open" in df.columns:
        val = df["htf4_open"].iloc[i]
        if np.isfinite(val):
            candidates.append(("B", float(val), i))  # "B" = both support/resistance

    # Cluster the levels
    support_levels = []
    resistance_levels = []

    # Separate by type
    supports = [(p, b) for t, p, b in candidates if t in ("S", "B")]
    resistances = [(p, b) for t, p, b in candidates if t in ("R", "B")]

    # Cluster supports
    support_levels = _cluster_levels(supports, tolerance)
    support_levels = [l for l in support_levels if l["wick_count"] >= min_touches]

    # Cluster resistances
    resistance_levels = _cluster_levels(resistances, tolerance)
    resistance_levels = [l for l in resistance_levels if l["wick_count"] >= min_touches]

    # Find nearest
    px = float(cl[i])
    nearest_sup = None
    nearest_res = None
    sup_dist = float("inf")
    res_dist = float("inf")

    for l in support_levels:
        d = abs(px - l["price"])
        if d < sup_dist and l["price"] < px:
            sup_dist = d
            nearest_sup = l["price"]

    for l in resistance_levels:
        d = abs(px - l["price"])
        if d < res_dist and l["price"] > px:
            res_dist = d
            nearest_res = l["price"]

    return StructureLevels(
        support_levels=support_levels,
        resistance_levels=resistance_levels,
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
        support_distance_atr=sup_dist / max(atr, 1e-9) if nearest_sup else 0.0,
        resistance_distance_atr=res_dist / max(atr, 1e-9) if nearest_res else 0.0,
    )


# ─── LEG COMPARISON ─────────────────────────────────────────────────────────

def compare_legs(
    current: LegData, prior: LegData
) -> dict:
    """Compare current leg to prior leg.

    Returns:
        continuation: bool (same direction + similar/stronger)
        exhaustion: bool (same direction + weaker)
        reversal: bool (opposite direction + stronger)
        pullback: bool (opposite direction + weaker)
        quality: float 0-1 (how clean is the pattern)
    """
    same_dir = current.direction == prior.direction

    if same_dir:
        # Same direction
        stronger = current.displacement_atr >= prior.displacement_atr * 0.8
        more_body = current.avg_body_atr >= prior.avg_body_atr * 0.8

        continuation = stronger and more_body
        exhaustion = not continuation

        return {
            "continuation": continuation,
            "exhaustion": exhaustion,
            "reversal": False,
            "pullback": False,
            "quality": float(np.clip(
                0.5 * (1.0 if continuation else 0.3) +
                0.3 * min(current.avg_body_atr / max(prior.avg_body_atr, 0.1), 1.0) +
                0.2 * (1.0 if current.net_direction > 0.5 else 0.3),
                0.0, 1.0
            )),
        }
    else:
        # Opposite direction
        stronger = current.displacement_atr > prior.displacement_atr * 1.0
        more_body = current.avg_body_atr > prior.avg_body_atr * 0.8

        reversal = stronger and more_body
        pullback = not reversal

        return {
            "continuation": False,
            "exhaustion": False,
            "reversal": reversal,
            "pullback": pullback,
            "quality": float(np.clip(
                0.5 * (1.0 if reversal else 0.3) +
                0.3 * min(current.displacement_atr / max(prior.displacement_atr, 0.1), 1.0) +
                0.2 * (1.0 if current.avg_body_atr > 0.5 else 0.3),
                0.0, 1.0
            )),
        }


# ─── ACCUMULATION DETECTION (pre-sweep) ─────────────────────────────────────

def detect_accumulation(
    df: pd.DataFrame, i: int, atr: float,
    lookback: int = 20,
    squeeze_threshold_pct: float = 0.25,
) -> dict:
    """Detect if the market was in an ACCUMULATION phase before a potential sweep.

    Accumulation is the KEY context that makes a sweep meaningful.
    Without accumulation, a sweep is just a continuation pullback.

    Signs of accumulation:
    1. BB width contracting (squeeze)
    2. Range shrinking
    3. Volume increasing (if available)
    4. Price oscillating around a level (building stops)
    5. Close positions clustering near 0.5 (indecision)
    """
    if i < lookback or i >= len(df):
        return {"is_accumulating": False, "quality": 0.0}

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()

    start = max(0, i - lookback)

    # 1. BB width (if available)
    bb_squeeze = False
    if "bb_width_pct" in df.columns:
        bw = float(df["bb_width_pct"].iloc[i])
        bb_squeeze = bw < squeeze_threshold_pct

    # 2. Range shrinking
    ranges = hi[start:i+1] - lo[start:i+1]
    if len(ranges) >= 10:
        recent_range = float(np.mean(ranges[-5:]))
        prior_range = float(np.mean(ranges[-10:-5]))
        range_shrinking = recent_range < prior_range * 0.85
    else:
        range_shrinking = False

    # 3. Close positions clustering near 0.5 (indecision)
    close_pos = (cl[start:i+1] - lo[start:i+1]) / np.maximum(ranges, 1e-10)
    avg_close = float(np.mean(close_pos))
    close_indecisive = abs(avg_close - 0.5) < 0.15

    # 4. Body size decreasing (energy coiling)
    bodies = np.abs(cl[start:i+1] - op[start:i+1])
    if len(bodies) >= 8:
        recent_body = float(np.mean(bodies[-4:]))
        prior_body = float(np.mean(bodies[-8:-4]))
        body_shrinking = recent_body < prior_body * 0.90
    else:
        body_shrinking = False

    # 5. Price oscillating: many direction changes
    candle_dirs = np.sign(cl[start:i+1] - op[start:i+1])
    direction_changes = sum(
        1 for j in range(1, len(candle_dirs))
        if candle_dirs[j] != candle_dirs[j-1]
    )
    oscillating = direction_changes > len(candle_dirs) * 0.5

    # Score accumulation quality
    quality = (
        0.25 * float(bb_squeeze) +
        0.20 * float(range_shrinking) +
        0.20 * float(close_indecisive) +
        0.15 * float(body_shrinking) +
        0.20 * float(oscillating)
    )

    is_accumulating = quality >= 0.40

    return {
        "is_accumulating": is_accumulating,
        "quality": quality,
        "bb_squeeze": bb_squeeze,
        "range_shrinking": range_shrinking,
        "close_indecisive": close_indecisive,
        "body_shrinking": body_shrinking,
        "oscillating": oscillating,
        "direction_changes": direction_changes,
    }


# ─── COMPREHENSIVE LEG ANALYSIS ────────────────────────────────────────────

def analyze_bar(
    df: pd.DataFrame, i: int, direction: str = "LONG"
) -> dict:
    """Comprehensive leg analysis for a single bar.

    This is the main entry point that combines all analyses:
    1. Overlay averages at multiple scales
    2. Leg detection and comparison
    3. Wick cluster detection
    4. Structure level detection
    5. Accumulation detection

    Returns a dict with all analysis results.
    """
    if i < 0 or i >= len(df):
        return {}

    atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)
    atr = float(atr_arr[i]) if np.isfinite(atr_arr[i]) else 1.0
    if atr <= 0:
        atr = 1.0

    # 1. Multi-scale overlay averages
    overlays = multi_scale_overlay(df, i)

    # 2. Leg detection
    legs = detect_legs(df, i, max_legs=5, min_candles=2)

    # 3. Leg comparison (current vs prior)
    leg_comparison = None
    if len(legs) >= 2:
        leg_comparison = compare_legs(legs[0], legs[1])

    # 4. Wick clusters
    wick_clusters_long = find_wick_clusters(df, i, "LONG", atr)
    wick_clusters_short = find_wick_clusters(df, i, "SHORT", atr)

    # 5. Structure levels
    structure = detect_structure_levels(df, i, atr)

    # 6. Accumulation detection
    accumulation = detect_accumulation(df, i, atr)

    # 7. Direction quality:综合 all evidence
    direction_score = _compute_direction_score(
        overlays, legs, leg_comparison, structure, accumulation, direction
    )

    return {
        "bar_idx": i,
        "atr": atr,
        "overlays": overlays,
        "legs": legs,
        "leg_comparison": leg_comparison,
        "wick_clusters_long": wick_clusters_long,
        "wick_clusters_short": wick_clusters_short,
        "structure": structure,
        "accumulation": accumulation,
        "direction_score": direction_score,
    }


def _compute_direction_score(
    overlays: dict, legs: list, leg_comparison: dict,
    structure: StructureLevels, accumulation: dict,
    direction: str
) -> float:
    """Compute a 0-1 direction quality score combining all evidence.

    This is the GROUP-BASED direction assessment — not from one candle
    but from the sequential stacking of candles, leg analysis, wick
    clusters, and structural levels.
    """
    score = 0.5  # neutral baseline

    # Multi-scale overlay alignment
    alignment = overlays.get("alignment", "MIXED")
    alignment_strength = overlays.get("alignment_strength", 0.5)
    if alignment == direction:
        score += 0.15 * alignment_strength
    elif alignment == "MIXED":
        score += 0.0  # neutral
    else:
        score -= 0.15 * alignment_strength

    # Leg comparison
    if leg_comparison:
        if direction == "LONG":
            if leg_comparison.get("continuation"):
                score += 0.10
            elif leg_comparison.get("exhaustion"):
                score -= 0.05
            elif leg_comparison.get("reversal") and legs and legs[0].direction == "LONG":
                score += 0.15
        else:
            if leg_comparison.get("continuation"):
                score += 0.10
            elif leg_comparison.get("exhaustion"):
                score -= 0.05
            elif leg_comparison.get("reversal") and legs and legs[0].direction == "SHORT":
                score += 0.15

    # Wick cluster quality
    if direction == "LONG":
        clusters = overlays.get("wick_clusters_long", []) if "wick_clusters_long" in overlays else []
    else:
        clusters = overlays.get("wick_clusters_short", []) if "wick_clusters_short" in overlays else []

    # Structure levels
    if direction == "LONG" and structure.nearest_support is not None:
        if structure.support_distance_atr < 1.0:
            score += 0.10  # near support = good for LONG
    elif direction == "SHORT" and structure.nearest_resistance is not None:
        if structure.resistance_distance_atr < 1.0:
            score += 0.10  # near resistance = good for SHORT

    # Accumulation (pre-sweep context)
    if accumulation.get("is_accumulating"):
        score += 0.10  # accumulation before sweep = high quality

    return float(np.clip(score, 0.0, 1.0))


def _neutral_overlay() -> OverlaySnapshot:
    """Return a neutral overlay snapshot."""
    return OverlaySnapshot(
        avg_body_atr=0.0,
        avg_upper_wick=0.0,
        avg_lower_wick=0.0,
        avg_wick_ratio=0.0,
        avg_close_pos=0.5,
        net_direction=0.0,
        momentum_quality=0.0,
        rejection_quality=0.0,
        body_trend=0.0,
        range_expansion=0.0,
        composite_direction=0.0,
        direction_label="NEUTRAL",
    )
