"""
narrative_engine.py — Chain-of-Reasoning Market Narrative
=========================================================

Instead of assigning static labels per bar, this module builds
a STORY that unfolds over time:

1. What happened in the last 20 bars? (CONTEXT)
2. What is happening NOW? (CURRENT STATE)
3. What is likely to happen next? (PROJECTION)

The narrative tracks PHASE TRANSITIONS:
  ACCUMULATION → MANIPULATION → DISTRIBUTION → TREND

And the RELATIONSHIP between phases — this is how an expert
ICT/SMC trader reads the market: not as isolated signals but
as a sequence of events that tell a story.

All functions are no-lookahead: bar i only reads bars <= i.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Tuple
from enum import Enum

import numpy as np
import pandas as pd


class MarketPhase(Enum):
    """The phases of the market cycle."""
    ACCUMULATION = "ACCUMULATION"      # smart money building positions
    MANIPULATION = "MANIPULATION"      # fake move to grab stops
    DISTRIBUTION = "DISTRIBUTION"      # smart money distributing into the move
    TREND = "TREND"                    # the real move
    REVERSAL = "REVERSAL"              # trend exhaustion + shift
    CONSOLIDATION = "CONSOLIDATION"    # range-bound, no clear phase
    UNKNOWN = "UNKNOWN"


@dataclass
class NarrativeEvent:
    """A single event in the market narrative."""
    phase: MarketPhase
    bar_idx: int
    direction: str           # LONG | SHORT | NEUTRAL
    quality: float           # 0-1
    level: float             # key price level
    description: str         # human-readable
    supporting_evidence: dict = field(default_factory=dict)


@dataclass
class MarketNarrative:
    """The complete market narrative at a point in time."""
    current_phase: MarketPhase
    prior_phase: MarketPhase
    phase_duration: int       # how many bars in current phase
    phase_quality: float      # 0-1, how clean is the phase
    story: str                # full narrative text
    events: List[NarrativeEvent]
    direction: str            # LONG | SHORT | NEUTRAL
    confidence: float         # 0-1
    entry_zone: Optional[float] = None
    stop_level: Optional[float] = None
    target_level: Optional[float] = None
    reasoning: str = ""


# ─── PHASE DETECTION ────────────────────────────────────────────────────────

def _detect_accumulation_phase(
    df: pd.DataFrame, i: int, lookback: int = 20
) -> Tuple[bool, float, dict]:
    """Detect if the market is in an ACCUMULATION phase.

    Accumulation = smart money building positions.
    Signs: compression, wicks at support, small bodies, indecision.
    """
    if i < lookback or i >= len(df):
        return False, 0.0, {}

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

    ranges = hi[start:i+1] - lo[start:i+1]
    bodies = np.abs(cl[start:i+1] - op[start:i+1])
    wicks = ranges - bodies

    # 1. Range contraction
    if len(ranges) >= 10:
        recent_range = float(np.mean(ranges[-5:]))
        prior_range = float(np.mean(ranges[-10:-5]))
        range_contracting = recent_range < prior_range * 0.85
    else:
        range_contracting = False

    # 2. Body contraction (energy coiling)
    if len(bodies) >= 8:
        recent_body = float(np.mean(bodies[-4:]))
        prior_body = float(np.mean(bodies[-8:-4]))
        body_contracting = recent_body < prior_body * 0.85
    else:
        body_contracting = False

    # 3. Wick dominance (rejection at boundaries)
    wick_ratios = wicks / np.maximum(ranges, 1e-10)
    avg_wick = float(np.mean(wick_ratios))
    wick_dominant = avg_wick > 0.55

    # 4. Close position clustering (indecision)
    close_pos = (cl[start:i+1] - lo[start:i+1]) / np.maximum(ranges, 1e-10)
    avg_close = float(np.mean(close_pos))
    indecisive = abs(avg_close - 0.5) < 0.15

    # 5. Many direction changes (chop)
    candle_dirs = np.sign(cl[start:i+1] - op[start:i+1])
    direction_changes = sum(
        1 for j in range(1, len(candle_dirs))
        if candle_dirs[j] != candle_dirs[j-1]
    )
    choppy = direction_changes > n * 0.5

    quality = (
        0.25 * float(range_contracting) +
        0.20 * float(body_contracting) +
        0.20 * float(wick_dominant) +
        0.15 * float(indecisive) +
        0.20 * float(choppy)
    )

    evidence = {
        "range_contracting": range_contracting,
        "body_contracting": body_contracting,
        "wick_dominant": wick_dominant,
        "indecisive": indecisive,
        "choppy": choppy,
        "direction_changes": direction_changes,
    }

    return quality >= 0.45, quality, evidence


def _detect_manipulation_phase(
    df: pd.DataFrame, i: int, lookback: int = 10
) -> Tuple[bool, float, dict]:
    """Detect if the market is in a MANIPULATION phase.

    Manipulation = fake move to grab stops.
    Signs: spike beyond a level + quick reversal + large wick.
    """
    if i < 3 or i >= len(df):
        return False, 0.0, {}

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()
    atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)

    a = float(atr_arr[i]) if np.isfinite(atr_arr[i]) else 1.0
    if a <= 0:
        a = 1.0

    start = max(0, i - lookback)

    # Spike detection: current bar's wick extends beyond recent range
    recent_hi = float(np.max(hi[start:i])) if i > start else hi[i]
    recent_lo = float(np.min(lo[start:i])) if i > start else lo[i]

    spike_up = hi[i] > recent_hi + 0.15 * a
    spike_down = lo[i] < recent_lo - 0.15 * a

    # Reversal: close is opposite to the spike direction
    if spike_up:
        close_below_spike = cl[i] < hi[i] - 0.3 * (hi[i] - lo[i])
        has_upper_wick = (hi[i] - max(cl[i], op[i])) > 0.2 * a
        reversal = close_below_spike and has_upper_wick
    elif spike_down:
        close_above_spike = cl[i] > lo[i] + 0.3 * (hi[i] - lo[i])
        has_lower_wick = (min(cl[i], op[i]) - lo[i]) > 0.2 * a
        reversal = close_above_spike and has_lower_wick
    else:
        reversal = False

    quality = 0.0
    evidence = {"spike_up": spike_up, "spike_down": spike_down, "reversal": reversal}

    if (spike_up or spike_down) and reversal:
        # Large wick = strong manipulation
        if spike_up:
            wick_size = hi[i] - max(cl[i], op[i])
        else:
            wick_size = min(cl[i], op[i]) - lo[i]

        wick_quality = min(1.0, wick_size / (0.5 * a))
        quality = 0.5 + 0.5 * wick_quality
        evidence["wick_quality"] = wick_quality

    return quality >= 0.50, quality, evidence


def _detect_distribution_phase(
    df: pd.DataFrame, i: int, lookback: int = 10
) -> Tuple[bool, float, dict]:
    """Detect if the market is in a DISTRIBUTION phase.

    Distribution = smart money selling into strength.
    Signs: new highs with weak closes, small bodies at highs.
    """
    if i < lookback or i >= len(df):
        return False, 0.0, {}

    hi = df["high"].to_numpy()
    lo = df["low"].to_numpy()
    cl = df["close"].to_numpy()
    op = df["open"].to_numpy()

    # Current bar shows distribution
    body = abs(cl[i] - op[i])
    range_val = hi[i] - lo[i]
    if range_val < 1e-10:
        return False, 0.0, {}

    close_pos = (cl[i] - lo[i]) / range_val
    upper_wick = hi[i] - max(cl[i], op[i])
    upper_wick_ratio = upper_wick / range_val

    # New high with weak close
    start = max(0, i - lookback)
    recent_high = float(np.max(hi[start:i])) if i > start else hi[i]
    made_new_high = hi[i] >= recent_high
    weak_close = close_pos < 0.45

    # Small body at high
    body_ratio = body / range_val
    small_body = body_ratio < 0.35

    quality = (
        0.40 * float(made_new_high and weak_close) +
        0.35 * float(small_body and upper_wick_ratio > 0.30) +
        0.25 * float(close_pos < 0.40)
    )

    evidence = {
        "made_new_high": made_new_high,
        "weak_close": weak_close,
        "small_body": small_body,
        "upper_wick_ratio": upper_wick_ratio,
    }

    return quality >= 0.45, quality, evidence


def _detect_trend_phase(
    df: pd.DataFrame, i: int, lookback: int = 15
) -> Tuple[bool, float, str, dict]:
    """Detect if the market is in a TREND phase.

    Trend = sustained directional movement.
    Signs: consecutive directional candles, expanding range, body > wick.
    """
    if i < lookback or i >= len(df):
        return False, 0.0, "NEUTRAL", {}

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

    # Direction: are candles mostly bullish or bearish?
    candle_dirs = np.sign(cl[start:i+1] - op[start:i+1])
    bull_count = float(np.sum(candle_dirs > 0))
    bear_count = float(np.sum(candle_dirs < 0))

    if bull_count > bear_count * 1.5:
        trend_dir = "LONG"
        trend_strength = bull_count / n
    elif bear_count > bull_count * 1.5:
        trend_dir = "SHORT"
        trend_strength = bear_count / n
    else:
        return False, 0.0, "NEUTRAL", {}

    # Body > wick (clean directional candles)
    bodies = np.abs(cl[start:i+1] - op[start:i+1])
    wicks = (hi[start:i+1] - lo[start:i+1]) - bodies
    avg_body = float(np.mean(bodies))
    avg_wick = float(np.mean(wicks))
    clean_candles = avg_body > avg_wick

    # Range expansion
    ranges = hi[start:i+1] - lo[start:i+1]
    if len(ranges) >= 8:
        recent_range = float(np.mean(ranges[-4:]))
        prior_range = float(np.mean(ranges[-8:-4]))
        expanding = recent_range > prior_range * 1.1
    else:
        expanding = False

    # Net price movement
    net_move = cl[i] - cl[start]
    significant_move = abs(net_move) > 1.5 * a

    quality = (
        0.30 * trend_strength +
        0.25 * float(clean_candles) +
        0.25 * float(expanding) +
        0.20 * float(significant_move)
    )

    evidence = {
        "trend_strength": trend_strength,
        "clean_candles": clean_candles,
        "expanding": expanding,
        "significant_move": significant_move,
        "net_move": net_move,
    }

    return quality >= 0.50, quality, trend_dir, evidence


# ─── NARRATIVE BUILDER ──────────────────────────────────────────────────────

class NarrativeEngine:
    """Build a chain-of-reasoning market narrative.

    Instead of static labels, this engine tracks PHASE TRANSITIONS
    and builds a STORY about what the market is doing.
    """

    def __init__(self):
        self.phase_history: List[MarketPhase] = []
        self.current_phase = MarketPhase.UNKNOWN
        self.phase_start_bar = -1
        self.events: List[NarrativeEvent] = []

    def update(self, df: pd.DataFrame, i: int) -> MarketNarrative:
        """Update the narrative with new data at bar i.

        Returns the current market narrative.
        """
        if i < 0 or i >= len(df):
            return self._default_narrative(i)

        atr_arr = df["atr"].to_numpy() if "atr" in df.columns else np.full(len(df), 1.0)
        atr = float(atr_arr[i]) if np.isfinite(atr_arr[i]) else 1.0
        if atr <= 0:
            atr = 1.0

        px = float(df["close"].iloc[i])

        # Detect current phase
        acc_detected, acc_quality, acc_evidence = _detect_accumulation_phase(df, i)
        manip_detected, manip_quality, manip_evidence = _detect_manipulation_phase(df, i)
        dist_detected, dist_quality, dist_evidence = _detect_distribution_phase(df, i)
        trend_detected, trend_quality, trend_dir, trend_evidence = _detect_trend_phase(df, i)

        # Determine the dominant phase
        phases = []
        if acc_detected:
            phases.append(("ACCUMULATION", acc_quality, acc_evidence))
        if manip_detected:
            phases.append(("MANIPULATION", manip_quality, manip_evidence))
        if dist_detected:
            phases.append(("DISTRIBUTION", dist_quality, dist_evidence))
        if trend_detected:
            phases.append(("TREND", trend_quality, trend_evidence))

        if phases:
            # Pick the highest quality phase
            phases.sort(key=lambda x: x[1], reverse=True)
            phase_name, phase_quality, phase_evidence = phases[0]
        else:
            phase_name = "CONSOLIDATION"
            phase_quality = 0.3
            phase_evidence = {}

        # Map to enum
        phase_map = {
            "ACCUMULATION": MarketPhase.ACCUMULATION,
            "MANIPULATION": MarketPhase.MANIPULATION,
            "DISTRIBUTION": MarketPhase.DISTRIBUTION,
            "TREND": MarketPhase.TREND,
            "CONSOLIDATION": MarketPhase.CONSOLIDATION,
        }
        new_phase = phase_map.get(phase_name, MarketPhase.UNKNOWN)

        # Track phase transitions
        if new_phase != self.current_phase:
            self.phase_history.append(new_phase)
            self.current_phase = new_phase
            self.phase_start_bar = i

        phase_duration = i - self.phase_start_bar + 1

        # Determine direction
        if phase_name == "TREND":
            direction = trend_dir
        elif phase_name == "MANIPULATION":
            # Manipulation direction = opposite to the spike
            if manip_evidence.get("spike_up"):
                direction = "LONG"  # buy-side stops grabbed, reversal up
            elif manip_evidence.get("spike_down"):
                direction = "SHORT"  # sell-side stops grabbed, reversal down
            else:
                direction = "NEUTRAL"
        elif phase_name == "DISTRIBUTION":
            direction = "SHORT"
        elif phase_name == "ACCUMULATION":
            direction = "LONG"
        else:
            direction = "NEUTRAL"

        # Build the story
        story = self._build_story(
            phase_name, phase_quality, phase_evidence,
            direction, phase_duration, df, i
        )

        # Build events
        event = NarrativeEvent(
            phase=new_phase,
            bar_idx=i,
            direction=direction,
            quality=phase_quality,
            level=px,
            description=story,
            supporting_evidence=phase_evidence,
        )
        self.events.append(event)
        if len(self.events) > 50:
            self.events = self.events[-50:]

        # Entry/stop/target calculation
        entry_zone, stop_level, target_level = self._compute_levels(
            df, i, direction, new_phase, atr
        )

        # Confidence: based on phase quality + story coherence
        story_coherence = self._compute_story_coherence()
        confidence = float(np.clip(
            0.5 * phase_quality + 0.3 * story_coherence + 0.2 * float(direction != "NEUTRAL"),
            0.0, 1.0
        ))

        # Reasoning
        reasoning = self._build_reasoning(
            phase_name, direction, phase_quality, story_coherence, phase_duration
        )

        return MarketNarrative(
            current_phase=new_phase,
            prior_phase=self.phase_history[-2] if len(self.phase_history) >= 2 else MarketPhase.UNKNOWN,
            phase_duration=phase_duration,
            phase_quality=phase_quality,
            story=story,
            events=self.events[-10:],
            direction=direction,
            confidence=confidence,
            entry_zone=entry_zone,
            stop_level=stop_level,
            target_level=target_level,
            reasoning=reasoning,
        )

    def _build_story(
        self, phase: str, quality: float, evidence: dict,
        direction: str, duration: int, df: pd.DataFrame, i: int
    ) -> str:
        """Build a human-readable story of the market narrative."""
        parts = []

        if phase == "ACCUMULATION":
            parts.append("Smart money is accumulating positions")
            if evidence.get("range_contracting"):
                parts.append("range is contracting")
            if evidence.get("wick_dominant"):
                parts.append("wicks dominate bodies (rejection at boundaries)")
            if evidence.get("choppy"):
                parts.append("many direction changes (indecision)")
            parts.append(f"duration: {duration} bars")

        elif phase == "MANIPULATION":
            parts.append("Stop hunt detected")
            if evidence.get("spike_up"):
                parts.append("price spiked above recent highs (grabbing buy-side stops)")
            elif evidence.get("spike_down"):
                parts.append("price spiked below recent lows (grabbing sell-side stops)")
            if evidence.get("reversal"):
                parts.append("price reversed with a rejection wick")
            parts.append("this is the CRT manipulation event")

        elif phase == "DISTRIBUTION":
            parts.append("Smart money distributing into strength")
            if evidence.get("made_new_high"):
                parts.append("new high but weak close")
            if evidence.get("small_body"):
                parts.append("small body at the high (indecision)")
            parts.append("expect a reversal soon")

        elif phase == "TREND":
            parts.append(f"Market in a {direction.lower()} trend")
            if evidence.get("clean_candles"):
                parts.append("clean directional candles")
            if evidence.get("expanding"):
                parts.append("range expanding")
            parts.append(f"net move: {evidence.get('net_move', 0):.1f} points")

        elif phase == "CONSOLIDATION":
            parts.append("Market consolidating — no clear phase")

        return ". ".join(parts)

    def _compute_story_coherence(self) -> float:
        """How coherent is the story? Do the phases make logical sense?

        A coherent story: ACCUMULATION → MANIPULATION → DISTRIBUTION → TREND
        An incoherent story: TREND → CONSOLIDATION → TREND (no setup)
        """
        if len(self.phase_history) < 2:
            return 0.5

        coherent_transitions = [
            (MarketPhase.ACCUMULATION, MarketPhase.MANIPULATION),
            (MarketPhase.MANIPULATION, MarketPhase.DISTRIBUTION),
            (MarketPhase.MANIPULATION, MarketPhase.TREND),
            (MarketPhase.DISTRIBUTION, MarketPhase.TREND),
            (MarketPhase.DISTRIBUTION, MarketPhase.REVERSAL),
            (MarketPhase.TREND, MarketPhase.REVERSAL),
            (MarketPhase.TREND, MarketPhase.CONSOLIDATION),
            (MarketPhase.CONSOLIDATION, MarketPhase.ACCUMULATION),
        ]

        recent = self.phase_history[-3:] if len(self.phase_history) >= 3 else self.phase_history
        coherence_score = 0.5

        for j in range(1, len(recent)):
            transition = (recent[j - 1], recent[j])
            if transition in coherent_transitions:
                coherence_score += 0.15
            else:
                coherence_score -= 0.10

        return float(np.clip(coherence_score, 0.0, 1.0))

    def _compute_levels(
        self, df: pd.DataFrame, i: int, direction: str,
        phase: MarketPhase, atr: float
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Compute entry, stop, and target levels based on the narrative."""
        if i >= len(df):
            return None, None, None

        px = float(df["close"].iloc[i])

        if direction == "LONG":
            if phase == MarketPhase.MANIPULATION:
                # CRT: entry at the sweep extreme (wick)
                lo_val = float(df["low"].iloc[i]) if "low" in df.columns else px
                entry = lo_val
                stop = lo_val - 0.3 * atr
                # Target: the 4H open or next resistance
                target = None
                if "htf4_open" in df.columns:
                    o4 = float(df["htf4_open"].iloc[i])
                    if o4 > px:
                        target = o4
                if target is None and "pdh" in df.columns:
                    pdh_val = float(df["pdh"].iloc[i])
                    if pdh_val > px:
                        target = pdh_val
                if target is None:
                    target = px + 2.0 * atr
                return entry, stop, target

            elif phase == MarketPhase.ACCUMULATION:
                # Entry at the top of the accumulation range
                hi_val = float(df["high"].iloc[i]) if "high" in df.columns else px
                entry = hi_val
                stop = float(df["low"].iloc[i]) - 0.2 * atr if "low" in df.columns else px - 1.5 * atr
                target = px + 2.5 * atr
                return entry, stop, target

        elif direction == "SHORT":
            if phase == MarketPhase.MANIPULATION:
                # CRT: entry at the sweep extreme (wick)
                hi_val = float(df["high"].iloc[i]) if "high" in df.columns else px
                entry = hi_val
                stop = hi_val + 0.3 * atr
                target = None
                if "htf4_open" in df.columns:
                    o4 = float(df["htf4_open"].iloc[i])
                    if o4 < px:
                        target = o4
                if target is None and "pdl" in df.columns:
                    pdl_val = float(df["pdl"].iloc[i])
                    if pdl_val < px:
                        target = pdl_val
                if target is None:
                    target = px - 2.0 * atr
                return entry, stop, target

            elif phase == MarketPhase.DISTRIBUTION:
                lo_val = float(df["low"].iloc[i]) if "low" in df.columns else px
                entry = lo_val
                stop = float(df["high"].iloc[i]) + 0.2 * atr if "high" in df.columns else px + 1.5 * atr
                target = px - 2.5 * atr
                return entry, stop, target

        return None, None, None

    def _build_reasoning(
        self, phase: str, direction: str, quality: float,
        coherence: float, duration: int
    ) -> str:
        """Build a reasoning string explaining the narrative."""
        parts = []

        parts.append(f"Phase: {phase} (quality: {quality:.2f})")
        parts.append(f"Direction: {direction}")
        parts.append(f"Story coherence: {coherence:.2f}")
        parts.append(f"Phase duration: {duration} bars")

        if phase == "MANIPULATION" and direction != "NEUTRAL":
            parts.append("CRT setup: manipulation event detected, reversal likely")
        elif phase == "ACCUMULATION":
            parts.append("Pre-sweep context: accumulation building energy for a move")
        elif phase == "TREND":
            parts.append("Trend continuation: wait for pullback to enter")
        elif phase == "DISTRIBUTION":
            parts.append("Distribution detected: expect reversal")

        return " | ".join(parts)

    def _default_narrative(self, i: int) -> MarketNarrative:
        """Return a default narrative when analysis isn't possible."""
        return MarketNarrative(
            current_phase=MarketPhase.UNKNOWN,
            prior_phase=MarketPhase.UNKNOWN,
            phase_duration=0,
            phase_quality=0.0,
            story="Insufficient data for narrative analysis",
            events=[],
            direction="NEUTRAL",
            confidence=0.0,
            reasoning="Insufficient data",
        )
