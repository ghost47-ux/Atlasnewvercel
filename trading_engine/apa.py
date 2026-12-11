"""APA — Adaptive Continuation Signal Generator (Rewritten per Upgrade Spec).

Core principles (from AtlasSignals Adaptive CRT+APA Upgrade Spec):
  1. THREE-STATE EVIDENCE: PRESENT / ABSENT / CONTRADICTORY
     - Missing evidence = weak/no penalty
     - Contradictory evidence = strong penalty
     - Never treat "not seen" same as "disproven"

  2. PROGRESSIVE QUALITY: IDEAL / STRONG / VALID / DEVELOPING / INVALID
     - Not binary VALID/INVALID

  3. WATCH STATE: persist candidates across M15 cycles
     - Candidate can decay, recover, or be invalidated

  4. CONTEXTUAL COMPENSATION: strong independent evidence offsets
     missing secondary evidence

  5. PATTERN EQUIVALENCE: detect behavioral equivalence, not exact
     geometry (imperfect H&S, double-bottom-like, QMR-like, etc.)

  6. SIGNAL GENERATOR ONLY: stops at entry generation
     - NO approach monitoring
     - NO pending order management
     - Output = {direction, entry, sl, tp, confidence, evidence, reasons}

  7. MANDATORY REJECTION REASON CODES for every candidate that dies

DESIGN:
  - Strict on thesis (HTF continuation context is required)
  - Flexible on form (LTF structure can be imperfect)
  - Adaptive on evidence (compensation logic)
  - Disciplined on risk (structural invalidation is a hard red line)
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Tuple
from enum import Enum
import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# ENUMS
# ═══════════════════════════════════════════════════════════════════════════

class EvidenceState(Enum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    CONTRADICTORY = "CONTRADICTORY"


class CandidateQuality(Enum):
    IDEAL = "IDEAL"
    STRONG = "STRONG"
    VALID = "VALID"
    DEVELOPING = "DEVELOPING"
    INVALID = "INVALID"


class CandidateState(Enum):
    NONE = "NONE"
    FORMING = "FORMING"
    WATCH = "WATCH"             # thesis developing, keep monitoring
    CONFIRMATION_PENDING = "CONFIRMATION_PENDING"
    ENTRY_READY = "ENTRY_READY"
    TRIGGERED = "TRIGGERED"
    EXPIRED = "EXPIRED"
    INVALIDATED = "INVALIDATED"


# Hard red lines — these ALWAYS kill a candidate
HARD_REJECTION_CODES = {
    "APA_HTF_REVERSAL",
    "APA_STRUCTURAL_INVALIDATION",
    "APA_ORIGIN_DESTROYED",
    "APA_RR_UNACCEPTABLE",
    "APA_STRONG_OPPOSING_DISPLACEMENT",
    "APA_PRICE_BEYOND_SETUP",
}


# ═══════════════════════════════════════════════════════════════════════════
# EVIDENCE DIMENSIONS
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Evidence:
    """Single evidence dimension with three-state support."""
    state: EvidenceState = EvidenceState.ABSENT
    score: float = 0.0        # 0-1 when PRESENT
    weight: float = 1.0       # importance of this dimension
    contradiction_penalty: float = 0.0  # penalty when CONTRADICTORY

    @property
    def contribution(self) -> float:
        if self.state == EvidenceState.PRESENT:
            return self.score * self.weight
        elif self.state == EvidenceState.ABSENT:
            return 0.0  # missing = no penalty
        else:  # CONTRADICTORY
            return -self.contradiction_penalty * self.weight

    def to_dict(self):
        return {
            "state": self.state.value,
            "score": round(self.score, 3),
            "weight": self.weight,
            "contribution": round(self.contribution, 3),
        }


@dataclass
class APACandidate:
    """APA continuation signal candidate.

    Signal generator only — stops at entry generation.
    """
    event_id: str
    direction: str
    state: CandidateState
    quality: CandidateQuality
    created_bar: int
    updated_bar: int
    bars_alive: int = 0

    # HTF context
    htf_direction: str = ""
    htf_alignment: float = 0.0
    htf_structure_quality: float = 0.0
    htf_retracement_detected: bool = False

    # Outlook zone
    outlook_low: float = 0.0
    outlook_high: float = 0.0
    midpoint: float = 0.0
    refined_low: float = 0.0   # 50% zone
    refined_high: float = 0.0

    # LTF structure
    ltf_timeframe: str = "15M"
    ltf_countertrend: bool = False
    reversal_structure_type: str = ""

    # Shoulder / pattern
    shoulder_bar: int = -1
    head_bar: int = -1
    shoulder_rejection_score: float = 0.0
    pattern_equivalence_score: float = 0.0

    # CHoCH / BOS
    choch_bar: Optional[int] = None
    bos_bar: Optional[int] = None
    bos_count: int = 0
    bos_quality: float = 0.0
    bos_displacement: float = 0.0

    # POI / SPS
    origin_low: float = 0.0
    origin_high: float = 0.0
    poi: float = 0.0
    sps_low: float = 0.0
    sps_high: float = 0.0

    # Liquidity
    liquidity_state: str = "NONE"
    bsl_sweep: bool = False
    ssl_sweep: bool = False

    # Path / approach
    path_conflict: bool = False
    path_conflict_zone: str = ""

    # Activity
    activity_score: float = 0.0

    # Entry / risk
    entry_price: float = 0.0
    invalidation: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    tp_source: str = ""
    rr: float = 0.0

    # Evidence aggregation
    positive_evidence: float = 0.0
    contradiction_evidence: float = 0.0
    net_edge: float = 0.0
    confidence: float = 0.0

    # Decay
    confidence_history: List[float] = field(default_factory=list)

    # Rejection tracking
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def _num(row, name: str, default: float = np.nan) -> float:
    try:
        v = float(row.get(name, default))
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _htf_direction(row, fallback: float) -> Tuple[Optional[str], float]:
    """HTF owns direction. Uses htf_slope_pct (rolling percentile) as primary.

    The mtf_4h_lr_slope_pct is a RAW slope value (~-0.002) that is always
    < 0.45, causing APA to always return SHORT. The htf_slope_pct is a
    properly normalized [0,1] percentile that correctly captures trend.

    Per spec: 'Use the established HTF trend to determine direction.'
    """
    # PRIMARY: the per-bar directional bias on the frame (Sep 29) — the
    # live read, zero lag. Falls back to the passed percentile when the
    # column is absent (probe/backtest environments without prepare_data).
    row_bias = _num(row, "dir_bias", float("nan"))
    htf = float(row_bias) if np.isfinite(row_bias) else fallback
    # SECONDARY: 4H/1H MTF slopes as confirmation
    h4 = _num(row, "mtf_4h_lr_slope_pct", 0.5)
    h1 = _num(row, "mtf_1h_lr_slope_pct", 0.5)

    # Use the percentile for direction (it's properly normalized [0,1])
    if htf > 0.55:
        return "LONG", float(np.clip(0.70 * htf + 0.30 * max(h1, 0.5), 0, 1))
    if htf < 0.45:
        return "SHORT", float(np.clip(0.70 * (1 - htf) + 0.30 * max(1 - h1, 0.5), 0, 1))

    # Neutral zone (0.45-0.55): use 1H as tiebreaker
    if np.isfinite(h1):
        if h1 > 0.60:
            return "LONG", float(np.clip(0.50 * h1, 0, 1))
        if h1 < 0.40:
            return "SHORT", float(np.clip(0.50 * (1 - h1), 0, 1))

    return None, 0.0


def _detect_reversal_formation(df: pd.DataFrame, i: int, direction: str,
                                atr: float) -> Optional[dict]:
    """Detect reversal formation using BEHAVIORAL EQUIVALENCE.

    Instead of requiring exact H&S geometry, detect the behavioral sequence:
      - shoulder region (opposing move before the extreme)
      - head/lowest area (the extreme)
      - right-side development (price moving back)
      - rejection at the head
      - structural transition (CHoCH)

    Accept structurally equivalent patterns:
      - Inverse H&S
      - Compressed H&S
      - Double-bottom-like
      - QMR-like transition
      - Any sequence with opposing move → extreme → rejection → transition
    """
    lookback = min(i, 30)  # expanded from 20
    start = max(0, i - lookback)
    window = df.iloc[start:i + 1]

    if len(window) < 5:
        return None

    if direction == "LONG":
        values = window["low"].to_numpy(float)
    else:
        values = window["high"].to_numpy(float)

    # Find pivots (flexible — allow compressed patterns)
    pivots = []
    for j in range(1, len(values) - 1):
        if direction == "LONG":
            # For LONG: look for local lows (head candidates)
            if values[j] <= values[j - 1] and values[j] < values[j + 1]:
                pivots.append(j)
        else:
            if values[j] >= values[j - 1] and values[j] > values[j + 1]:
                pivots.append(j)

    if len(pivots) < 1:
        # No pivots found — try behavioral equivalence:
        # look for the extreme and a recent rejection
        if direction == "LONG":
            extreme_idx = int(np.argmin(values))
            if extreme_idx < len(values) - 1:
                # Check if there's been a move back from the extreme
                recovery = values[-1] - values[extreme_idx]
                if recovery > 0.3 * atr:
                    # Check for rejection at or near the extreme
                    bar = window.iloc[extreme_idx]
                    body = abs(float(bar.close) - float(bar.open))
                    wick = min(float(bar.open), float(bar.close)) - float(bar.low)
                    rejection = wick / max(body + wick, 1e-9)
                    if rejection > 0.3:
                        return {
                            "shoulder": start + max(0, extreme_idx - 3),
                            "head": start + extreme_idx,
                            "rejection": float(np.clip(rejection, 0, 1)),
                            "recovery": recovery / atr,
                            "type": "BEHAVIORAL_EQUIV",
                        }
        else:
            extreme_idx = int(np.argmax(values))
            if extreme_idx < len(values) - 1:
                recovery = values[extreme_idx] - values[-1]
                if recovery > 0.3 * atr:
                    bar = window.iloc[extreme_idx]
                    body = abs(float(bar.close) - float(bar.open))
                    wick = float(bar.high) - max(float(bar.open), float(bar.close))
                    rejection = wick / max(body + wick, 1e-9)
                    if rejection > 0.3:
                        return {
                            "shoulder": start + max(0, extreme_idx - 3),
                            "head": start + extreme_idx,
                            "rejection": float(np.clip(rejection, 0, 1)),
                            "recovery": recovery / atr,
                            "type": "BEHAVIORAL_EQUIV",
                        }
        return None

    # Standard pivot analysis: head = most extreme, shoulder = prior pivot
    if len(pivots) >= 2:
        shoulder = pivots[-2]
        head = pivots[-1]
    else:
        shoulder = pivots[0]
        head = pivots[0]

    # Validate: head must be more extreme than shoulder
    if direction == "LONG":
        if values[head] >= values[shoulder]:
            # Not a head — but check behavioral equivalence
            if len(pivots) >= 2:
                # Double-bottom-like: both pivots at similar level
                diff = abs(values[head] - values[shoulder])
                if diff < 0.3 * atr:
                    # Accept as double-bottom-like pattern
                    head = pivots[-1]
                    shoulder = pivots[-2]
                else:
                    return None
            else:
                return None
    else:
        if values[head] <= values[shoulder]:
            if len(pivots) >= 2:
                diff = abs(values[head] - values[shoulder])
                if diff < 0.3 * atr:
                    head = pivots[-1]
                    shoulder = pivots[-2]
                else:
                    return None
            else:
                return None

    # Rejection score at the head
    bar = window.iloc[head]
    span = max(float(bar.high) - float(bar.low), 1e-9)
    if direction == "LONG":
        rejection = (min(float(bar.open), float(bar.close)) - float(bar.low)) / span
    else:
        rejection = (float(bar.high) - max(float(bar.open), float(bar.close))) / span

    # Pattern equivalence score: how well does this match a reversal structure?
    equiv = 0.5  # base
    if len(pivots) >= 2:
        equiv += 0.2  # standard H&S shape
    if rejection > 0.5:
        equiv += 0.2  # strong rejection at head
    recovery = abs(values[-1] - values[head])
    if recovery > 0.5 * atr:
        equiv += 0.1  # meaningful recovery

    return {
        "shoulder": start + shoulder,
        "head": start + head,
        "rejection": float(np.clip(rejection, 0, 1)),
        "recovery": recovery / atr,
        "type": "STANDARD" if len(pivots) >= 2 else "BEHAVIORAL_EQUIV",
        "equiv_score": float(np.clip(equiv, 0, 1)),
    }


def _detect_choch(df: pd.DataFrame, i: int, direction: str,
                   lookback: int = 10) -> Optional[dict]:
    """Detect CHoCH (Change of Character) — BODY-CLOSE break of the broken
    swing level only (anti-cosmetic audit, Sep 26).

    The course's "Breaks with Candle Body" rule: a wick poking through the
    level is NOT a valid ChoCH. The previous validator compared the close
    against the window's min WICK low (LONG) plus a 10%-of-bar-range
    allowance — a test nearly every bar passes (any green candle far above
    the window's lowest wick 'qualified'), so fake ChoCHs validated at the
    exact rate the course warns about. The validator now requires the body
    CLOSE to cross the most recent CONFIRMED opposite swing level (the level
    a ChoCH actually breaks), with displacement and opposing-close evidence
    grading the quality — same continuous output, honest denominator.
    """
    if i < lookback:
        return None

    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    op = df["open"].to_numpy(float)

    start = max(0, i - lookback)
    rng = max(hi[i] - lo[i], 1e-9)

    if direction == "LONG":
        # Bullish ChoCH: the most recent CONFIRMED swing LOW inside the
        # window must be broken by a candle-body close ABOVE it. Wicks do
        # not confirm. (No confirmed pivot in window -> no ChoCH read.)
        level = None
        for j in range(i - 1, start - 1, -1):
            if j < 1 or j >= len(lo) - 1:
                continue
            if lo[j] < lo[j - 1] and lo[j] < lo[j + 1]:
                level = float(lo[j])
                break
        if level is None:
            return None
        if cl[i] <= level:
            return None          # body close did NOT break the level: no ChoCH
        # Displacement: body distance beyond the level in bar ranges
        disp = (cl[i] - level) / rng
        # Opposing-close sequence before the break (down-drift = real shift)
        opposing_count = 0
        for j in range(max(start + 1, i - 5), i):
            if j > 0 and cl[j] < cl[j - 1]:
                opposing_count += 1
        quality = min(1.0, 0.3 + 0.3 * disp + 0.1 * opposing_count)
        return {
            "bar": i,
            "type": "MSS",
            "quality": float(np.clip(quality, 0, 1)),
            "break_size_atr": float(disp),
        }
    else:
        # Bearish ChoCH: most recent confirmed swing HIGH broken by a body
        # close BELOW it.
        level = None
        for j in range(i - 1, start - 1, -1):
            if j < 1 or j >= len(hi) - 1:
                continue
            if hi[j] > hi[j - 1] and hi[j] > hi[j + 1]:
                level = float(hi[j])
                break
        if level is None:
            return None
        if cl[i] >= level:
            return None
        disp = (level - cl[i]) / rng
        opposing_count = 0
        for j in range(max(start + 1, i - 5), i):
            if j > 0 and cl[j] > cl[j - 1]:
                opposing_count += 1
        quality = min(1.0, 0.3 + 0.3 * disp + 0.1 * opposing_count)
        return {
            "bar": i,
            "type": "MSS",
            "quality": float(np.clip(quality, 0, 1)),
            "break_size_atr": float(disp),
        }

    return None


def _evaluate_bos_quality(df: pd.DataFrame, bos_bar: int, direction: str,
                           atr: float) -> dict:
    """Evaluate BOS quality — spec says quality > count.

    One excellent BOS can compensate for absence of a second BOS.
    """
    if bos_bar < 0 or bos_bar >= len(df):
        return {"quality": 0.0, "displacement": 0.0, "count": 0}

    cl = df["close"].to_numpy(float)
    op = df["open"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)

    body = abs(cl[bos_bar] - op[bos_bar])
    displacement_atr = body / max(atr, 1e-9)

    # Engulfing check
    if bos_bar >= 1:
        prev_body = abs(cl[bos_bar - 1] - op[bos_bar - 1])
        engulfing = max(0.0, body / max(prev_body, 1e-9) - 1.0)
    else:
        engulfing = 0.0

    # Body dominance: how much of the candle is body vs wick?
    rng = max(hi[bos_bar] - lo[bos_bar], 1e-9)
    body_dominance = body / rng

    # Quality classification (spec Step 18)
    if displacement_atr > 1.5:
        quality_tier = "EXCEPTIONAL"
        quality = 1.0
    elif displacement_atr > 1.0:
        quality_tier = "STRONG"
        quality = 0.8
    elif displacement_atr > 0.5:
        quality_tier = "MODERATE"
        quality = 0.6
    else:
        quality_tier = "WEAK"
        quality = 0.3

    # Boost quality for engulfing and body dominance
    quality = min(1.0, quality + 0.1 * engulfing + 0.1 * body_dominance)

    return {
        "quality": quality,
        "quality_tier": quality_tier,
        "displacement": displacement_atr,
        "engulfing": engulfing,
        "body_dominance": body_dominance,
        "count": 1,  # at least one BOS confirmed
    }


def _detect_liquidity_sweep(df: pd.DataFrame, i: int, direction: str,
                             atr: float) -> Tuple[bool, str]:
    """Check for BSL/SSL sweep — used to resolve CHoCH ambiguity.

    Per spec: liquidity is an ambiguity resolver, not a universal gate.
    Missing sweep = no penalty, not INVALID.
    """
    if i < 5:
        return False, ""

    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)

    lookback = min(i, 10)
    for j in range(i - lookback, i + 1):
        if j < 1:
            continue

        if direction == "LONG":
            recent_high = float(np.max(hi[max(0, j - 5):j]))
            if hi[j] > recent_high + 0.1 * atr and cl[j] < recent_high:
                wick_above = hi[j] - max(float(df["open"].iloc[j]), cl[j])
                if wick_above > 0.15 * atr:
                    return True, "BSL_SWEEP"
        else:
            recent_low = float(np.min(lo[max(0, j - 5):j]))
            if lo[j] < recent_low - 0.1 * atr and cl[j] > recent_low:
                wick_below = min(float(df["open"].iloc[j]), cl[j]) - lo[j]
                if wick_below > 0.15 * atr:
                    return True, "SSL_SWEEP"

    return False, ""


def _detect_path_conflict(df: pd.DataFrame, i: int, direction: str,
                           poi: float, atr: float) -> Tuple[bool, str]:
    """Check for FVG/OB between price and POI.

    Per spec: a meaningful conflicting zone REDUCES confidence.
    Does NOT kill the setup — just weakens it.
    """
    if i < 2 or not np.isfinite(poi):
        return False, ""

    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    current_price = cl[i]

    for j in range(max(2, i - 10), i + 1):
        # Bullish FVG
        if lo[j] > hi[j - 2]:
            fvg_mid = (float(lo[j]) + float(hi[j - 2])) / 2.0
            if direction == "LONG":
                if current_price > fvg_mid > poi and abs(fvg_mid - poi) > 0.3 * atr:
                    return True, f"FVG_BULL_{j}"
            else:
                if current_price < fvg_mid < poi and abs(fvg_mid - poi) > 0.3 * atr:
                    return True, f"FVG_BEAR_{j}"

        # Bearish FVG
        if hi[j] < lo[j - 2]:
            fvg_mid = (float(lo[j - 2]) + float(hi[j])) / 2.0
            if direction == "LONG":
                if current_price > fvg_mid > poi and abs(fvg_mid - poi) > 0.3 * atr:
                    return True, f"FVG_BEAR_{j}"
            else:
                if current_price < fvg_mid < poi and abs(fvg_mid - poi) > 0.3 * atr:
                    return True, f"FVG_BULL_{j}"

    return False, ""


def _compute_participation(df: pd.DataFrame, start: int, end: int,
                            direction: str, atr: float) -> float:
    """Body energy vs noise — relative activity proxy."""
    window = df.iloc[max(0, start):end + 1]
    if len(window) < 2:
        return 0.0
    bodies = np.abs((window.close - window.open).to_numpy(float)) / max(atr, 1e-9)
    signs = np.sign((window.close - window.open).to_numpy(float))
    aligned = signs >= 0 if direction == "LONG" else signs <= 0
    reversals = float(np.sum(signs[1:] != signs[:-1]))
    energy = float(bodies[aligned].sum())
    noise = float(bodies[~aligned].sum()) + reversals
    return float(np.clip(energy / max(energy + noise, 1e-9), 0, 1))


def _compute_refined_outlook(outlook_low: float, outlook_high: float,
                              direction: str) -> Tuple[float, float]:
    """50% refined outlook — used as ZONE, not knife-edge."""
    midpoint = (outlook_low + outlook_high) / 2.0
    if direction == "LONG":
        return outlook_low, midpoint
    else:
        return midpoint, outlook_high


def _compute_sps(origin_low: float, origin_high: float,
                  direction: str, atr: float) -> Tuple[float, float]:
    """SPS as a REGION, not exact price."""
    body_size = origin_high - origin_low
    if body_size < 0.05 * atr:
        body_size = 0.15 * atr

    if direction == "LONG":
        sps_low = origin_low - 0.05 * atr
        sps_high = origin_low + body_size * 0.5
    else:
        sps_low = origin_high - body_size * 0.5
        sps_high = origin_high + 0.05 * atr

    return sps_low, sps_high


def _detect_leg_pullback(df: pd.DataFrame, i: int, direction: str,
                         atr: float, lookback: int = 36) -> Optional[dict]:
    """Structural leg-pullback retracement read (Sep 28 — trend-day coverage).

    The rolling-range midpoint read is a RANGE-TRADE positional gate: on a
    one-direction trend day price lives near the range extreme and never
    revisits the far half, so the APA continuation engine (the trend-JOIN
    path) starves exactly when it matters most (sep18 audit: 96/96 day bars
    blocked at not_in_retracement while the HTF read LONG-trend all day).
    The spec's own resolution — "detect the structural sequence" with
    behavioral equivalence, no rigid positional gates — gives the
    alternative: a genuine PULLBACK LEG inside the trend.

    PAST-ONLY (closed bars), mirror-symmetric, ATR-relative. LONG: a trend
    leg up to a recent high (lookback window), at least 1 ATR of
    counter-leg down off it, retracement held above the 20% level of the
    leg span (partial — not a full reversal), and recovery already started
    (last close above the prior close — pullback decelerating). SHORT: mirror.

    Evidence only: every downstream gate (countertrend LTF, reversal
    formation, CHoCH/BOS confirmation, POI retest) applies unchanged.
    """
    start = max(0, i - lookback)
    if i - start < 8:
        return None
    hi_seg = df["high"].iloc[start:i + 1].to_numpy(float)
    lo_seg = df["low"].iloc[start:i + 1].to_numpy(float)
    cl_seg = df["close"].iloc[start:i + 1].to_numpy(float)
    if direction == "LONG":
        off = int(np.argmax(hi_seg))          # leg extreme = window high
        leg_ext = float(hi_seg[off])
        if off >= len(cl_seg) - 1:
            return None                       # extreme is this bar: no pullback yet
        lo_since = float(lo_seg[off:].min())  # lowest since the leg extreme
        pull = leg_ext - lo_since
        if pull < 1.0 * atr:
            return None
        up_leg = leg_ext - float(lo_seg[:off + 1].min())
        depth = pull / max(up_leg, 1e-9)      # fraction of the up-leg retraced
        if depth > 0.8:
            return None                       # full retrace = reversal, not pullback
        if not (cl_seg[-1] > cl_seg[-2]):
            return None                       # pullback still accelerating
        return {"leg_bar": start + off, "leg_extreme": leg_ext,
                "pullback_low": lo_since, "depth": float(np.clip(depth, 0.0, 1.0)),
                "type": "LEG_PULLBACK"}
    off = int(np.argmin(lo_seg))              # SHORT mirror
    leg_ext = float(lo_seg[off])
    if off >= len(cl_seg) - 1:
        return None
    hi_since = float(hi_seg[off:].max())
    pull = hi_since - leg_ext
    if pull < 1.0 * atr:
        return None
    down_leg = float(hi_seg[:off + 1].max()) - leg_ext
    depth = pull / max(down_leg, 1e-9)
    if depth > 0.8:
        return None
    if not (cl_seg[-1] < cl_seg[-2]):
        return None
    return {"leg_bar": start + off, "leg_extreme": leg_ext,
            "pullback_high": hi_since, "depth": float(np.clip(depth, 0.0, 1.0)),
            "type": "LEG_PULLBACK"}


def _find_opposing_origin(df: pd.DataFrame, i: int, direction: str,
                           max_lookback: int = 12) -> Tuple[float, float, int]:
    """Find the last opposing body before BOS — the POI origin.

    Extended lookback (from 8 to 12) to catch more valid origins.
    """
    for j in range(i - 1, max(-1, i - max_lookback), -1):
        candle_up = float(df["close"].iloc[j]) >= float(df["open"].iloc[j])
        if candle_up != (direction == "LONG"):
            return (min(float(df["open"].iloc[j]), float(df["close"].iloc[j])),
                    max(float(df["open"].iloc[j]), float(df["close"].iloc[j])), j)
    # Fallback: BOS body itself
    return (min(float(df["open"].iloc[i]), float(df["close"].iloc[i])),
            max(float(df["open"].iloc[i]), float(df["close"].iloc[i])), i)


def _compute_target(row, direction: str, entry: float) -> Tuple[float, str]:
    """Nearest reachable HTF structural target."""
    if direction == "LONG":
        candidates = [
            (_num(row, "mtf_1h_high"), "1H_HIGH"),
            (_num(row, "mtf_4h_high"), "4H_HIGH"),
        ]
        valid = [(v, l) for v, l in candidates if np.isfinite(v) and v > entry]
        if valid:
            return min(valid, key=lambda x: x[0])
    else:
        candidates = [
            (_num(row, "mtf_1h_low"), "1H_LOW"),
            (_num(row, "mtf_4h_low"), "4H_LOW"),
        ]
        valid = [(v, l) for v, l in candidates if np.isfinite(v) and v < entry]
        if valid:
            return max(valid, key=lambda x: x[0])

    return np.nan, "UNAVAILABLE"


# ═══════════════════════════════════════════════════════════════════════════
# APA CANDIDATE EVALUATOR
# ═══════════════════════════════════════════════════════════════════════════

def _evaluate_candidate(cand: APACandidate, df: pd.DataFrame, i: int,
                         atr: float, htf_slope_pct: float) -> APACandidate:
    """Evaluate an existing candidate against new evidence.

    Implements:
      - Three-state evidence collection
      - Contextual compensation
      - Quality classification
      - Confidence decay/recovery
      - Hard red line checks
    """
    cand.updated_bar = i
    cand.bars_alive = i - cand.created_bar
    row = df.iloc[i]

    evidence = []  # list of Evidence objects

    # ── 1. HTF alignment (HARD REQUIREMENT — thesis must hold) ─────────
    e_htf = Evidence(weight=1.5)
    if cand.direction == "LONG":
        if htf_slope_pct > 0.55:
            e_htf.state = EvidenceState.PRESENT
            e_htf.score = min(1.0, (htf_slope_pct - 0.55) / 0.45)
        elif htf_slope_pct < 0.40:
            e_htf.state = EvidenceState.CONTRADICTORY
            e_htf.contradiction_penalty = 0.8
            cand.rejection_reasons.append("APA_HTF_REVERSAL")
        else:
            e_htf.state = EvidenceState.ABSENT
    else:
        if htf_slope_pct < 0.45:
            e_htf.state = EvidenceState.PRESENT
            e_htf.score = min(1.0, (0.45 - htf_slope_pct) / 0.45)
        elif htf_slope_pct > 0.60:
            e_htf.state = EvidenceState.CONTRADICTORY
            e_htf.contradiction_penalty = 0.8
            cand.rejection_reasons.append("APA_HTF_REVERSAL")
        else:
            e_htf.state = EvidenceState.ABSENT
    evidence.append(e_htf)

    # ── 2. CHoCH (flexible detection) ──────────────────────────────────
    e_choch = Evidence(weight=1.0)
    choch = _detect_choch(df, i, cand.direction, lookback=12)
    if choch is not None:
        e_choch.state = EvidenceState.PRESENT
        e_choch.score = choch["quality"]
        cand.choch_bar = choch["bar"]
    else:
        e_choch.state = EvidenceState.ABSENT  # missing, not contradictory
    evidence.append(e_choch)

    # ── 2b. CHOCH CONFLUENCE CROSS-CHECK (course upgrade, Sep 26) ──────
    # APA is continuation; ChoCH is reversal. A genuinely HIGH-CONFLUENCE
    # ChoCH forming AGAINST the trend APA continues is real contradictory
    # evidence — it belongs in this existing three-state model (present /
    # absent / contradictory), not a bolt-on check. Continuous: the penalty
    # scales with the shared state's composite score, capped at 0.5, and a
    # thin score (S4/S5-class read) stays ABSENT — refine, never remove.
    try:
        import os as _os
        if not _os.environ.get("ATLAS_DISABLE_CHOCH"):
            from .turning_point import read_turning_point as _apa_rtp
            _apa_tp = _apa_rtp(df, i)
            _apa_ch = _apa_tp.get("choch") or {}
            _apa_rev = 0.0
            if str(_apa_tp.get("direction", "")) != str(cand.direction):
                _apa_rev = float(_apa_ch.get("score", 0.0))
            if _apa_rev >= 0.45:
                e_x = Evidence(weight=0.8)
                e_x.state = EvidenceState.CONTRADICTORY
                e_x.contradiction_penalty = min(0.5, 0.6 * _apa_rev)
                cand.rejection_reasons.append("APA_CHOCH_AGAINST")
                evidence.append(e_x)
    except Exception:
        pass

    # ── 3. BOS (quality > count) ───────────────────────────────────────
    e_bos = Evidence(weight=1.2)
    bos_bull = bool(row.get("bos_bull", False))
    bos_bear = bool(row.get("bos_bear", False))
    bos_present = (cand.direction == "LONG" and bos_bull) or \
                  (cand.direction == "SHORT" and bos_bear)

    if bos_present:
        bos_info = _evaluate_bos_quality(df, i, cand.direction, atr)
    else:
        # TREND-DAY COVERAGE (Sep 28 audit): the bos_* columns are ONE
        # detector's opinion. On grinding pullbacks the structural break
        # happens in price but not in the column (sep18 trace: quality
        # 0.77-1.00 on 8 bars of one candidate's life while bos_bull stayed
        # 0) — candidates starved in WATCH and died at head invalidation.
        # Ask the same quality evaluator directly; PRESENT only at the 0.35
        # threshold the WATCH transition already demands. Detector-coverage
        # fallback, not a gate relaxation.
        bos_info = _evaluate_bos_quality(df, i, cand.direction, atr)
        if bos_info["quality"] >= 0.35:
            bos_present = True

    if bos_present:
        e_bos.state = EvidenceState.PRESENT
        e_bos.score = bos_info["quality"]
        cand.bos_bar = i
        cand.bos_count += 1
        cand.bos_quality = max(cand.bos_quality, bos_info["quality"])
        cand.bos_displacement = max(cand.bos_displacement, bos_info["displacement"])
    elif cand.bos_count > 0:
        # Already have a BOS — this bar doesn't add one, but existing BOS counts
        e_bos.state = EvidenceState.ABSENT  # not contradictory
        e_bos.score = cand.bos_quality  # carry forward
    else:
        e_bos.state = EvidenceState.ABSENT
    evidence.append(e_bos)

    # ── 4. Displacement quality ────────────────────────────────────────
    e_disp = Evidence(weight=0.8)
    body = abs(float(row["close"]) - float(row["open"]))
    disp_atr = body / max(atr, 1e-9)
    rng = max(float(row["high"]) - float(row["low"]), 1e-9)
    body_dominance = body / rng

    if disp_atr > 1.0 and body_dominance > 0.5:
        e_disp.state = EvidenceState.PRESENT
        e_disp.score = min(1.0, disp_atr / 2.0)
    elif disp_atr > 0.5:
        e_disp.state = EvidenceState.PRESENT
        e_disp.score = 0.5
    else:
        e_disp.state = EvidenceState.ABSENT
    evidence.append(e_disp)

    # ── 5. Liquidity (ambiguity resolver, not gate) ────────────────────
    e_liq = Evidence(weight=0.5)  # lower weight — it's a resolver
    liq_swept, liq_type = _detect_liquidity_sweep(df, i, cand.direction, atr)
    if liq_swept:
        e_liq.state = EvidenceState.PRESENT
        e_liq.score = 0.7
        cand.bsl_sweep = "BSL" in liq_type
        cand.ssl_sweep = "SSL" in liq_type
        cand.liquidity_state = liq_type
    else:
        e_liq.state = EvidenceState.ABSENT  # missing = no penalty
    evidence.append(e_liq)

    # ── 6. Activity / participation ────────────────────────────────────
    e_act = Evidence(weight=0.6)
    if cand.shoulder_bar >= 0 and i > cand.shoulder_bar:
        participation = _compute_participation(df, cand.shoulder_bar, i,
                                               cand.direction, atr)
        cand.activity_score = participation
        if participation > 0.6:
            e_act.state = EvidenceState.PRESENT
            e_act.score = participation
        elif participation > 0.3:
            e_act.state = EvidenceState.PRESENT
            e_act.score = participation * 0.7
        else:
            e_act.state = EvidenceState.ABSENT
    else:
        e_act.state = EvidenceState.ABSENT
    evidence.append(e_act)

    # ── 7. Path conflict (weakens, doesn't kill) ───────────────────────
    e_path = Evidence(weight=0.4)
    if cand.poi > 0:
        path_conflict, zone = _detect_path_conflict(df, i, cand.direction,
                                                     cand.poi, atr)
        if path_conflict:
            e_path.state = EvidenceState.CONTRADICTORY
            e_path.contradiction_penalty = 0.3  # weakens, doesn't kill
            cand.path_conflict = True
            cand.path_conflict_zone = zone
    evidence.append(e_path)

    # ── 8. Structural invalidation check (HARD RED LINE) ───────────────
    if cand.direction == "LONG" and cand.invalidation > 0:
        if float(row["close"]) < cand.invalidation:
            cand.state = CandidateState.INVALIDATED
            cand.rejection_reasons.append("APA_STRUCTURAL_INVALIDATION")
            cand.quality = CandidateQuality.INVALID
            return cand
    elif cand.direction == "SHORT" and cand.invalidation > 0:
        if float(row["close"]) > cand.invalidation:
            cand.state = CandidateState.INVALIDATED
            cand.rejection_reasons.append("APA_STRUCTURAL_INVALIDATION")
            cand.quality = CandidateQuality.INVALID
            return cand

    # ── AGGREGATE EVIDENCE ─────────────────────────────────────────────
    positive = sum(e.contribution for e in evidence if e.contribution > 0)
    negative = abs(sum(e.contribution for e in evidence if e.contribution < 0))
    net_edge = positive - negative

    cand.positive_evidence = float(positive)
    cand.contradiction_evidence = float(negative)
    cand.net_edge = float(net_edge)

    # ── QUALITY CLASSIFICATION ─────────────────────────────────────────
    # IDEAL: most evidence aligns (net_edge > 0.6, no contradictions)
    # STRONG: one or two secondary components imperfect (net_edge > 0.4)
    # VALID: core thesis sound, secondary missing (net_edge > 0.2)
    # DEVELOPING: thesis forming (net_edge > 0)
    # INVALID: thesis broken (net_edge <= 0 or hard red line)

    has_htf = e_htf.state == EvidenceState.PRESENT
    has_choch = e_choch.state == EvidenceState.PRESENT
    has_bos = e_bos.state == EvidenceState.PRESENT
    has_displacement = e_disp.state == EvidenceState.PRESENT

    # Core thesis: HTF alignment + at least CHoCH or BOS
    core_thesis = has_htf and (has_choch or has_bos)

    if net_edge <= 0 or not has_htf:
        cand.quality = CandidateQuality.INVALID
    elif net_edge > 0.6 and core_thesis and has_displacement:
        cand.quality = CandidateQuality.IDEAL
    elif net_edge > 0.4 and core_thesis:
        cand.quality = CandidateQuality.STRONG
    elif net_edge > 0.2 and has_htf:
        cand.quality = CandidateQuality.VALID
    else:
        cand.quality = CandidateQuality.DEVELOPING

    # ── CONFIDENCE with decay ──────────────────────────────────────────
    base_confidence = float(np.clip(net_edge, 0.0, 1.0))

    # Decay: confidence decreases over time without new evidence
    # Spec Section 12: decay should be proportional to evidence quality
    # Strong/IDEAL candidates decay slower; WEAK ones decay faster
    if cand.bars_alive > 8:
        # FIX (Sep 22): _strong_quality was referenced but never defined →
        # UnboundLocalError inside the engine loop, swallowed upstream → APA
        # candidates died silently on their first decay evaluation.
        _q_val = cand.quality.value if hasattr(cand.quality, "value") else str(cand.quality)
        _strong_quality = _q_val in ("IDEAL", "STRONG")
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
        base_confidence = min(1.0, base_confidence * 1.02)  # weak positive

    cand.confidence = float(np.clip(base_confidence, 0.0, 1.0))
    cand.confidence_history.append(cand.confidence)

    # ── STATE TRANSITIONS ──────────────────────────────────────────────
    if cand.state == CandidateState.FORMING:
        if has_choch:
            cand.state = CandidateState.WATCH
        elif cand.bars_alive > 3:
            # No CHoCH after 3 bars — allow WATCH with weaker evidence
            # In ranging markets, CHoCH may not fire but displacement confirms
            cand.state = CandidateState.WATCH

    elif cand.state == CandidateState.WATCH:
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
            cand.state = CandidateState.EXPIRED

    elif cand.state == CandidateState.CONFIRMATION_PENDING:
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
            cand.state = CandidateState.EXPIRED

    elif cand.state == CandidateState.ENTRY_READY:
        # Check if entry conditions are met
        if cand.quality in (CandidateQuality.IDEAL, CandidateQuality.STRONG,
                            CandidateQuality.VALID):
            cand.state = CandidateState.TRIGGERED
        elif cand.bars_alive > 30:
            cand.state = CandidateState.EXPIRED

    return cand


def _create_candidate(df: pd.DataFrame, i: int, direction: str,
                       htf_slope_pct: float, atr: float,
                       shoulder_bar: int, head_bar: int,
                       rejection: float, pattern_type: str,
                       equiv_score: float,
                       htf_alignment: float,
                       outlook_low: float, outlook_high: float,
                       midpoint: float,
                       ) -> APACandidate:
    """Create a new APA candidate from a detected formation."""

    # 50% refined outlook
    refined_low, refined_high = _compute_refined_outlook(
        outlook_low, outlook_high, direction)

    # Invalidation: below the head for LONG, above for SHORT
    if direction == "LONG":
        invalidation = float(df["low"].iloc[head_bar]) - 0.10 * atr
    else:
        invalidation = float(df["high"].iloc[head_bar]) + 0.10 * atr

    # POI: opposing origin (will be refined on BOS)
    origin_low, origin_high, origin_bar = _find_opposing_origin(df, i, direction)
    poi = (origin_low + origin_high) / 2.0

    # POI is the body of the last counter-trend candle. It is correct at
    # creation (that candle is by definition recent) and is deliberately
    # re-derived every bar below while the candidate is armed.

    # SPS
    sps_low, sps_high = _compute_sps(origin_low, origin_high, direction, atr)

    # Target
    target, tp_source = _compute_target(df.iloc[i], direction, poi)

    # Entry level: at the SPS zone (not at POI directly)
    if direction == "LONG":
        entry = sps_low if np.isfinite(sps_low) else poi
    else:
        entry = sps_high if np.isfinite(sps_high) else poi

    # SL: structural invalidation
    sl = invalidation

    # RR
    if direction == "LONG" and np.isfinite(target) and np.isfinite(sl):
        rr = (target - entry) / max(entry - sl, 1e-9)
    elif direction == "SHORT" and np.isfinite(target) and np.isfinite(sl):
        rr = (entry - target) / max(sl - entry, 1e-9)
    else:
        rr = 0.0

    cand = APACandidate(
        event_id=f"APA:{direction}:{i}:{shoulder_bar}:{head_bar}",
        direction=direction,
        state=CandidateState.FORMING,
        quality=CandidateQuality.DEVELOPING,
        created_bar=i,
        updated_bar=i,
        htf_direction=direction,
        htf_alignment=htf_alignment,
        htf_retracement_detected=True,
        outlook_low=outlook_low,
        outlook_high=outlook_high,
        midpoint=midpoint,
        refined_low=refined_low,
        refined_high=refined_high,
        shoulder_bar=shoulder_bar,
        head_bar=head_bar,
        shoulder_rejection_score=rejection,
        pattern_equivalence_score=equiv_score,
        origin_low=origin_low,
        origin_high=origin_high,
        poi=poi,
        sps_low=sps_low,
        sps_high=sps_high,
        entry_price=entry,
        invalidation=invalidation,
        sl=sl,
        tp=float(target) if np.isfinite(target) else 0.0,
        tp_source=tp_source,
        rr=float(rr),
    )

    return cand


# ═══════════════════════════════════════════════════════════════════════════
# MAIN UPDATE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def update_apa(df: pd.DataFrame, i: int, htf_slope_pct: float,
               memory) -> List[dict]:
    """Advance APA candidates using only closed-bar information.

    REWRITTEN per Adaptive CRT+APA Upgrade Spec:
      - Three-state evidence model
      - WATCH state with persistence
      - Contextual compensation
      - Pattern equivalence
      - Signal generator only (stops at entry)
      - Mandatory rejection reason codes
      - No approach monitoring

    Returns list of candidate dicts (all states, for audit trail).
    """
    if memory is None or i < 24 or i >= len(df):
        return []

    row = df.iloc[i]
    direction, alignment = _htf_direction(row, htf_slope_pct)
    if direction is None:
        return getattr(memory, "apa_candidates", [])

    atr = max(_num(row, "atr", 1.0), 1e-9)

    # ── HTF retracement detection ──────────────────────────────────────
    lo_4h = _num(row, "mtf_4h_low")
    hi_4h = _num(row, "mtf_4h_high")
    lo_1h = _num(row, "mtf_1h_low")
    hi_1h = _num(row, "mtf_1h_high")

    if np.isfinite(lo_4h) and np.isfinite(hi_4h) and hi_4h > lo_4h:
        lo, hi = lo_4h, hi_4h
    elif np.isfinite(lo_1h) and np.isfinite(hi_1h) and hi_1h > lo_1h:
        lo, hi = lo_1h, hi_1h
    else:
        return getattr(memory, "apa_candidates", [])

    midpoint = (lo + hi) / 2.0

    # Check if price is in retracement zone
    close = float(row["close"])
    in_retracement = (close <= midpoint) if direction == "LONG" else (close >= midpoint)
    # TREND-DAY COVERAGE (Sep 28 audit): the midpoint read is positional —
    # on a one-direction day price hugs the range extreme and the far half
    # is never revisited, starving the trend-join path (sep18: 96/96 day
    # bars blocked). A structural PULLBACK LEG — >= 1 ATR counter-move off
    # a recent leg extreme, partial depth, recovery started — is the same
    # retracement event expressed in trend language (spec: "detect the
    # structural sequence", behavioral equivalence over rigid gates).
    _leg_pb = None
    if not in_retracement:
        _leg_pb = _detect_leg_pullback(df, i, direction, atr)
        in_retracement = _leg_pb is not None

    # ── Update existing candidates ─────────────────────────────────────
    active = [c for c in memory.apa_candidates
              if not c.get("invalidated") and not c.get("expired")
              and c.get("direction") == direction]

    for cand_dict in active:
        # Reconstruct candidate for evaluation
        cand = APACandidate(**{k: v for k, v in cand_dict.items()
                               if k in APACandidate.__dataclass_fields__})
        # STATE-BOUNDARY RESTORE (Sep 28 audit): memory stores plain strings;
        # every transition below compares cand.state == CandidateState.X
        # (enum). A raw string never equals an enum member, so without this
        # restore the state machine froze after the candidate's FIRST update
        # (sep18 trace: candidate at IDEAL quality with BOS=1.00 stayed WATCH
        # until head invalidation). Strings the consumer owns (WAIT_RETEST /
        # ORDER_STAGED) are intentionally NOT in the map: they must never be
        # re-evaluated by this engine (one-order semantics), so they fall
        # through to the guarded no-op path below.
        _STATE_BY_VAL = {
            CandidateState.FORMING.value: CandidateState.FORMING,
            CandidateState.WATCH.value: CandidateState.WATCH,
            CandidateState.CONFIRMATION_PENDING.value: CandidateState.CONFIRMATION_PENDING,
            CandidateState.ENTRY_READY.value: CandidateState.ENTRY_READY,
            CandidateState.TRIGGERED.value: CandidateState.TRIGGERED,
            CandidateState.EXPIRED.value: CandidateState.EXPIRED,
            CandidateState.INVALIDATED.value: CandidateState.INVALIDATED,
        }
        _cur_state = cand.state
        if not isinstance(_cur_state, CandidateState):
            _cur_state = _STATE_BY_VAL.get(str(_cur_state))
            if _cur_state is None:
                # Foreign/staged state (e.g. ORDER_STAGED): leave untouched.
                continue
            cand.state = _cur_state
        _q_raw = cand.quality
        if not isinstance(_q_raw, CandidateQuality):
            try:
                cand.quality = CandidateQuality(str(_q_raw))
            except ValueError:
                cand.quality = CandidateQuality.DEVELOPING

        cand = _evaluate_candidate(cand, df, i, atr, htf_slope_pct)

        # Check terminal states
        _state_val = cand.state if isinstance(cand.state, str) else cand.state.value
        _is_terminal = _state_val in (CandidateState.INVALIDATED.value, CandidateState.EXPIRED.value)
        if _is_terminal:
            cand_dict.update(
                state=_state_val,
                quality=cand.quality.value if hasattr(cand.quality, 'value') else str(cand.quality),
                invalidated=cand.state == CandidateState.INVALIDATED,
                expired=cand.state == CandidateState.EXPIRED,
            )
            continue

        # Update dict
        cand_dict.update(
            state=cand.state.value if hasattr(cand.state, 'value') else str(cand.state),
            quality=cand.quality.value if hasattr(cand.quality, 'value') else str(cand.quality),
            updated_bar=cand.updated_bar,
            bars_alive=cand.bars_alive,
            choch_bar=cand.choch_bar,
            bos_bar=cand.bos_bar,
            bos_count=cand.bos_count,
            bos_quality=cand.bos_quality,
            bos_displacement=cand.bos_displacement,
            liquidity_state=cand.liquidity_state,
            bsl_sweep=cand.bsl_sweep,
            ssl_sweep=cand.ssl_sweep,
            path_conflict=cand.path_conflict,
            path_conflict_zone=cand.path_conflict_zone,
            activity_score=cand.activity_score,
            positive_evidence=cand.positive_evidence,
            contradiction_evidence=cand.contradiction_evidence,
            net_edge=cand.net_edge,
            confidence=cand.confidence,
            confidence_history=cand.confidence_history,
            rejection_reasons=cand.rejection_reasons,
        )

        # If ENTRY_READY, compute final entry details
        if cand.state == CandidateState.ENTRY_READY or cand.state == CandidateState.TRIGGERED:
            # Refine POI from latest opposing origin
            origin_low, origin_high, origin_bar = _find_opposing_origin(
                df, i, direction)
            cand_dict["origin_low"] = origin_low
            cand_dict["origin_high"] = origin_high
            poi = (origin_low + origin_high) / 2.0
            cand_dict["poi"] = poi

            # SPS
            sps_low, sps_high = _compute_sps(origin_low, origin_high, direction, atr)
            cand_dict["sps_low"] = sps_low
            cand_dict["sps_high"] = sps_high

            # Entry at SPS zone
            if direction == "LONG":
                entry = sps_low if np.isfinite(sps_low) else poi
            else:
                entry = sps_high if np.isfinite(sps_high) else poi
            cand_dict["entry_price"] = entry

            # TP
            target, tp_source = _compute_target(row, direction, entry)
            cand_dict["tp"] = float(target) if np.isfinite(target) else 0.0
            cand_dict["tp_source"] = tp_source

            # RR
            sl = cand_dict.get("sl", 0.0)
            if direction == "LONG" and np.isfinite(target) and sl > 0:
                cand_dict["rr"] = float((target - entry) / max(entry - sl, 1e-9))
            elif direction == "SHORT" and np.isfinite(target) and sl > 0:
                cand_dict["rr"] = float((entry - target) / max(sl - entry, 1e-9))

    # ── Detect new formations ──────────────────────────────────────────
    # Only create new candidate when:
    # 1. HTF supports continuation
    # 2. LTF shows countertrend
    # 3. A reversal formation is detected
    _staircase_new_leg = False
    if in_retracement and active and _leg_pb is not None:
        def _leg_of(_c):
            _v = float(_c.get("leg_objective", 0.0) or 0.0)
            return _v if _v > 0 else None
        _same_dir = [c for c in active if c.get("direction") == direction]
        _legs = [_leg_of(c) for c in _same_dir]
        _new_ext = float(_leg_pb["leg_extreme"])
        if _legs and all(
                (_new_ext > l) if direction == "LONG" else (_new_ext < l)
                for l in _legs):
            _staircase_new_leg = True
    if in_retracement and (not active or _staircase_new_leg):
        # Check for countertrend on 15M — ADAPTIVE per spec (Sep 29:
        # TREND-MODE PULLBACK EQUIVALENCE): in a sustained trend the >= 1-ATR
        # counter-leg IS the countertrend evidence — the 15M slope cannot
        # flip mid-crash and BOS flags print only after the bounce is over,
        # so demanding them here is what starved APA on one-direction days
        # (sep28: 29 genuine bounce bars died at this gate; zero candidates).
        # The reversal-formation + CHoCH/BOS confirmation downstream stay
        # fully intact — this only admits the pullback into evaluation.
        _ltf_ct = False
        try:
            if str(df["mkt_mode"].iloc[i]) in ("TREND_UP", "TREND_DOWN"):
                _ltf_ct = _leg_pb is not None
        except Exception:
            _ltf_ct = False
        # Check for countertrend on 15M — ADAPTIVE per spec:
        # "Detect the structural sequence" not rigid slope gates.
        # Use multiple structural signals: BOS, MSS, regime, slope.
        ltf_slope = _num(row, "lr_slope_pct", 0.5)
        bos_bull = bool(row.get("bos_bull", False))
        bos_bear = bool(row.get("bos_bear", False))
        mss_val = bool(row.get("mss", False))
        sub_clf = str(row.get("sub_classifier", ""))

        if direction == "LONG":
            # For LONG continuation: need bearish LTF evidence (retracement)
            countertrend = _ltf_ct or ltf_slope < 0.45 or bos_bear \
                or mss_val or "DOWNTREND" in sub_clf.upper() \
                or "RANGING" in sub_clf.upper()
        else:
            # For SHORT continuation: need bullish LTF evidence (retracement up)
            countertrend = _ltf_ct or ltf_slope > 0.55 or bos_bull \
                or mss_val or "UPTREND" in sub_clf.upper() \
                or "RANGING" in sub_clf.upper()

        if countertrend:
            pattern = _detect_reversal_formation(df, i, direction, atr)
            if pattern is not None:
                cand = _create_candidate(
                    df, i, direction, htf_slope_pct, atr,
                    shoulder_bar=pattern["shoulder"],
                    head_bar=pattern["head"],
                    rejection=pattern["rejection"],
                    pattern_type=pattern["type"],
                    equiv_score=pattern.get("equiv_score", 0.5),
                    htf_alignment=alignment,
                    outlook_low=lo, outlook_high=hi,
                    midpoint=midpoint,
                )
                cand_dict = cand.to_dict()
                # LEG OBJECTIVE (Sep 28): when the retracement was opened by
                # the structural pullback-leg read, the thesis targets the
                # TREND leg, not the nearest micro-zone. Persist the leg
                # extreme so the consumer can upgrade the TP when the
                # zone-target leaves < 1R against the structural SL (the
                # established target-the-leg discipline).
                if _leg_pb is not None:
                    cand_dict["leg_objective"] = float(_leg_pb["leg_extreme"])
                    cand_dict["pullback_extreme"] = float(
                        _leg_pb.get("pullback_low",
                                    _leg_pb.get("pullback_high", 0.0)))
                memory.register_apa_candidate(cand_dict)

    # ── Expire stale candidates ────────────────────────────────────────
    for c in memory.apa_candidates:
        if not c.get("invalidated") and not c.get("expired"):
            bars = i - c.get("created_bar", i)
            if bars > 36:  # 9 hours on 15M — too old
                c["expired"] = True
                c["state"] = CandidateState.EXPIRED.value

    return memory.apa_candidates
