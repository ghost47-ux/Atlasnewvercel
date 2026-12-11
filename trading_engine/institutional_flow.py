"""
institutional_flow.py — Smart Money Order Flow Detection
=========================================================

Instead of scoring individual candle features, this module detects
the PATTERNS that institutional traders create:

1. ABSORPTION: large volume + small displacement = smart money absorbing
2. DISTRIBUTION: price makes new high but closes weak = smart money selling
3. ACCUMULATION: price makes new low but closes strong = smart money buying
4. STOP HUNT: price spikes to a level and immediately reverses

These are the patterns that precede the REAL moves — the entries
that expert CRT/SMC traders wait for.

All functions are no-lookahead: bar i only reads bars <= i.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import pandas as pd


@dataclass
class FlowSignal:
    """A detected institutional flow pattern."""
    signal_type: str      # ABSORPTION | DISTRIBUTION | ACCUMULATION | STOP_HUNT
    direction: str        # LONG | SHORT | NEUTRAL
    quality: float        # 0-1
    bar_idx: int
    level: float          # key price level involved
    description: str      # human-readable


# ─── ABSORPTION DETECTION ───────────────────────────────────────────────────

def detect_absorption(
    df: pd.DataFrame, i: int, lookback: int = 5
) -> Optional[FlowSignal]:
    """Detect absorption: smart money absorbing orders.

    Absorption signs:
    - Body size DECREASING while range STAYS CONSTANT or GROWS
    - Wick ratio INCREASING (more rejection)
    - Close position moving toward 0.5 (equilibrium)
    - Multiple bars at the same price level with small bodies

    This is the classic "stealth accumulation" — big players absorbing
    retail orders without moving price significantly.
    """
    if i < lookback or i >= len(df):
        return None

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)

    start = max(0, i - lookback + 1)
    n = i - start + 1

    a = float(atr_arr[i]) if np.isfinite(atr_arr[i]) else 1.0
    if a <= 0:
        a = 1.0

    bodies = np.abs(cl[start:i+1] - op[start:i+1])
    ranges = hi[start:i+1] - lo[start:i+1]
    ranges = np.maximum(ranges, 1e-10)

    # Body decreasing
    if len(bodies) >= 3:
        body_trend = bodies[-1] - bodies[0]
        body_decreasing = body_trend < 0
    else:
        body_decreasing = False
        body_trend = 0

    # Range constant or growing
    if len(ranges) >= 3:
        range_trend = ranges[-1] - ranges[0]
        range_stable = range_trend >= -0.1 * a
    else:
        range_stable = False

    # Wick ratio increasing
    wick_ratios = (hi[start:i+1] - lo[start:i+1] - np.abs(cl[start:i+1] - op[start:i+1])) / ranges
    if len(wick_ratios) >= 3:
        wick_increasing = wick_ratios[-1] > wick_ratios[0]
    else:
        wick_increasing = False

    # Close positions clustering near 0.5
    close_pos = (cl[start:i+1] - lo[start:i+1]) / ranges
    avg_close = float(np.mean(close_pos))
    indecisive = abs(avg_close - 0.5) < 0.20

    # Quality score
    quality = (
        0.30 * float(body_decreasing) +
        0.25 * float(range_stable) +
        0.25 * float(wick_increasing) +
        0.20 * float(indecisive)
    )

    if quality < 0.40:
        return None

    # Determine direction from context
    net_dir = float(np.mean(np.sign(cl[start:i+1] - op[start:i+1])))
    direction = "LONG" if net_dir > 0 else ("SHORT" if net_dir < 0 else "NEUTRAL")

    # Level: the average close price during absorption
    level = float(np.mean(cl[start:i+1]))

    return FlowSignal(
        signal_type="ABSORPTION",
        direction=direction,
        quality=quality,
        bar_idx=i,
        level=level,
        description=f"Absorption detected: bodies shrinking, wicks growing at {level:.1f}"
    )


# ─── DISTRIBUTION DETECTION ─────────────────────────────────────────────────

def detect_distribution(
    df: pd.DataFrame, i: int, lookback: int = 10
) -> Optional[FlowSignal]:
    """Detect distribution: smart money selling into strength.

    Distribution signs:
    - Price makes NEW HIGH but CLOSE is below the high (wick rejection)
    - Body is SMALL relative to range (indecision)
    - Close is near the LOW of the bar (sellers absorbed the push)
    - Multiple bars at the same high level (testing resistance)

    This is the classic "distribution top" — big players selling into
    retail buying, creating a topping pattern before a reversal.
    """
    if i < lookback or i >= len(df):
        return None

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)

    a = float(atr_arr[i]) if np.isfinite(atr_arr[i]) else 1.0
    if a <= 0:
        a = 1.0

    # Current bar shows distribution
    body = abs(cl[i] - op[i])
    range_val = hi[i] - lo[i]
    if range_val < 1e-10:
        return None

    body_ratio = body / range_val
    close_pos = (cl[i] - lo[i]) / range_val
    upper_wick = hi[i] - max(cl[i], op[i])
    upper_wick_ratio = upper_wick / range_val

    # Sign 1: New high but close below (wick rejection at highs)
    start = max(0, i - lookback)
    recent_high = float(np.max(hi[start:i])) if i > start else hi[i]
    made_new_high = hi[i] >= recent_high
    close_below_high = close_pos < 0.60

    # Sign 2: Small body, large upper wick
    small_body = body_ratio < 0.40
    large_upper_wick = upper_wick_ratio > 0.30

    # Sign 3: Close near low (sellers absorbed the push)
    close_near_low = close_pos < 0.40

    # Sign 4: Multiple tests of the same high
    start = max(0, i - lookback)
    tolerance = 0.2 * a
    tests_at_high = sum(
        1 for j in range(start, i + 1)
        if hi[j] > hi[i] - tolerance
    )
    multiple_tests = tests_at_high >= 3

    # Quality
    quality = (
        0.30 * float(made_new_high and close_below_high) +
        0.25 * float(small_body and large_upper_wick) +
        0.25 * float(close_near_low) +
        0.20 * float(multiple_tests)
    )

    if quality < 0.40:
        return None

    level = float(hi[i])

    return FlowSignal(
        signal_type="DISTRIBUTION",
        direction="SHORT",
        quality=quality,
        bar_idx=i,
        level=level,
        description=f"Distribution at {level:.1f}: new high, weak close, sellers absorbing"
    )


# ─── ACCUMULATION DETECTION ─────────────────────────────────────────────────

def detect_accumulation(
    df: pd.DataFrame, i: int, lookback: int = 10
) -> Optional[FlowSignal]:
    """Detect accumulation: smart money buying into weakness.

    Accumulation signs:
    - Price makes NEW LOW but CLOSE is above the low (wick rejection)
    - Body is SMALL relative to range (indecision)
    - Close is near the HIGH of the bar (buyers absorbed the push)
    - Multiple bars at the same low level (testing support)

    This is the classic "accumulation bottom" — big players buying into
    retail selling, creating a bottoming pattern before a reversal.
    """
    if i < lookback or i >= len(df):
        return None

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)

    a = float(atr_arr[i]) if np.isfinite(atr_arr[i]) else 1.0
    if a <= 0:
        a = 1.0

    body = abs(cl[i] - op[i])
    range_val = hi[i] - lo[i]
    if range_val < 1e-10:
        return None

    body_ratio = body / range_val
    close_pos = (cl[i] - lo[i]) / range_val
    lower_wick = min(cl[i], op[i]) - lo[i]
    lower_wick_ratio = lower_wick / range_val

    # Sign 1: New low but close above (wick rejection at lows)
    start = max(0, i - lookback)
    recent_low = float(np.min(lo[start:i])) if i > start else lo[i]
    made_new_low = lo[i] <= recent_low
    close_above_low = close_pos > 0.40

    # Sign 2: Small body, large lower wick
    small_body = body_ratio < 0.40
    large_lower_wick = lower_wick_ratio > 0.30

    # Sign 3: Close near high (buyers absorbed the push)
    close_near_high = close_pos > 0.60

    # Sign 4: Multiple tests of the same low
    tolerance = 0.2 * a
    tests_at_low = sum(
        1 for j in range(start, i + 1)
        if lo[j] < lo[i] + tolerance
    )
    multiple_tests = tests_at_low >= 3

    # Quality
    quality = (
        0.30 * float(made_new_low and close_above_low) +
        0.25 * float(small_body and large_lower_wick) +
        0.25 * float(close_near_high) +
        0.20 * float(multiple_tests)
    )

    if quality < 0.40:
        return None

    level = float(lo[i])

    return FlowSignal(
        signal_type="ACCUMULATION",
        direction="LONG",
        quality=quality,
        bar_idx=i,
        level=level,
        description=f"Accumulation at {level:.1f}: new low, strong close, buyers absorbing"
    )


# ─── STOP HUNT DETECTION ────────────────────────────────────────────────────

def detect_stop_hunt(
    df: pd.DataFrame, i: int, atr: float,
    lookback: int = 20,
    spike_atr: float = 0.3,
    recovery_bars: int = 3,
) -> Optional[FlowSignal]:
    """Detect a stop hunt: price spikes to grab stops then reverses.

    Stop hunt signs:
    - Price spikes beyond a key level (PDH/PDL, swing high/low)
    - The spike is a WICK (not a body close beyond the level)
    - Price recovers back inside within recovery_bars bars
    - The spike + recovery leaves a large rejection wick

    This is the CRT manipulation event — the fake move that grabs
    retail stops before the real move begins.
    """
    if i < recovery_bars or i >= len(df):
        return None

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()

    start = max(0, i - lookback)

    # Check for spikes above recent highs (sell-side stop hunt)
    recent_high = float(np.max(hi[start:i])) if i > start else hi[i]
    spike_up = hi[i] > recent_high + spike_atr * atr
    close_below = cl[i] < recent_high  # recovered back below

    if spike_up and close_below:
        # The close is already back inside on bar i.  The old recovery loop
        # scanned i+1..i+N, but its result was OR-ed with close_below (always
        # true here), so it changed nothing except adding lookahead.  The
        # current closed bar IS the recovery.
        if close_below:
            level = float(recent_high)
            return FlowSignal(
                signal_type="STOP_HUNT",
                direction="LONG",  # buy-side stops grabbed = bullish
                quality=0.70,
                bar_idx=i,
                level=level,
                description=f"Stop hunt above {level:.1f}: spike + recovery"
            )

    # Check for spikes below recent lows (buy-side stop hunt)
    recent_low = float(np.min(lo[start:i])) if i > start else lo[i]
    spike_down = lo[i] < recent_low - spike_atr * atr
    close_above = cl[i] > recent_low  # recovered back above

    if spike_down and close_above:
        level = float(recent_low)
        return FlowSignal(
            signal_type="STOP_HUNT",
            direction="SHORT",  # buy-side stops grabbed = bearish
            quality=0.70,
            bar_idx=i,
            level=level,
            description=f"Stop hunt below {level:.1f}: spike + recovery"
        )

    return None


# ─── COMPREHENSIVE FLOW ANALYSIS ────────────────────────────────────────────

def analyze_flow(
    df: pd.DataFrame, i: int, atr: float
) -> dict:
    """Run all institutional flow detectors and return combined results.

    Returns a dict with all detected signals and a composite flow score.
    """
    signals = []

    # Run all detectors
    absorption = detect_absorption(df, i)
    if absorption:
        signals.append(absorption)

    distribution = detect_distribution(df, i)
    if distribution:
        signals.append(distribution)

    accumulation = detect_accumulation(df, i)
    if accumulation:
        signals.append(accumulation)

    stop_hunt = detect_stop_hunt(df, i, atr)
    if stop_hunt:
        signals.append(stop_hunt)

    # Composite flow score
    # ABSORPTION + ACCUMULATION = bullish (buying into weakness)
    # ABSORPTION + DISTRIBUTION = bearish (selling into strength)
    # STOP_HUNT = directional (depends on which side was hunted)

    bullish_flow = 0.0
    bearish_flow = 0.0

    for sig in signals:
        weight = sig.quality
        if sig.direction == "LONG":
            bullish_flow += weight
        elif sig.direction == "SHORT":
            bearish_flow += weight

    if bullish_flow > bearish_flow + 0.2:
        flow_direction = "BULLISH"
        flow_strength = bullish_flow - bearish_flow
    elif bearish_flow > bullish_flow + 0.2:
        flow_direction = "BEARISH"
        flow_strength = bearish_flow - bullish_flow
    else:
        flow_direction = "NEUTRAL"
        flow_strength = 0.0

    return {
        "signals": signals,
        "bullish_flow": bullish_flow,
        "bearish_flow": bearish_flow,
        "flow_direction": flow_direction,
        "flow_strength": flow_strength,
        "has_institutional_intent": len(signals) > 0,
    }
