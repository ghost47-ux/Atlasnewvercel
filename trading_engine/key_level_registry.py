"""Key-Level Registry — Unified S/R map with lifecycle, reactions, and narratives.

This module maintains an active, living map of every significant price level
across all timeframes.  Each level carries:

  - Type (A, V, OC, SBR, RBS, QMR, PDH/PDL, session H/L, EQH/EQL,
    OB, FVG, breaker, major swing)
  - Quality score (0-1)
  - Age (bars since formation)
  - Freshness state (part of the lifecycle)
  - Source timeframe (5M, 15M, 1H, 4H)
  - Number of interactions (wick tests, body closes, reactions)
  - Validity state (lifecycle)

Level lifecycle:
  FRESH → APPROACHING → TESTED → REACTED → MITIGATED → BROKEN → FLIPPED → INVALID

Reaction classifier (when price interacts with a level):
  Reject / Sweep / Reclaim / Accept / Break / Fail / Displace

Narrative builder:
  Level → approach → interaction → reaction → structure → next objective

Execution selector:
  Market / Limit / Stop / CRT_Standard / CRT_Sniper

All functions are no-lookahead: bar i only reads bars <= i.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# ENUMS
# ═══════════════════════════════════════════════════════════════════════════

class LevelType(Enum):
    """All supported key-level types from the CRT Playbook."""
    A_SHAPE = "A"           # Peak on line chart → resistance
    V_SHAPE = "V"           # Valley on line chart → support
    OC = "OC"               # Open-Close gap (hidden level)
    SBR = "SBR"             # Support Becomes Resistance
    RBS = "RBS"             # Resistance Becomes Support
    QMR = "QMR"             # Quasimodo Reversal level
    PDH = "PDH"             # Prior Day High
    PDL = "PDL"             # Prior Day Low
    SESSION_HIGH = "SH"     # Session High
    SESSION_LOW = "SL"      # Session Low
    EQH = "EQH"             # Equal Highs cluster
    EQL = "EQL"             # Equal Lows cluster
    OB = "OB"               # Order Block
    FVG = "FVG"             # Fair Value Gap
    BREAKER = "BRK"         # Breaker Block (failed OB)
    SWING_HIGH = "SWH"      # Major Swing High
    SWING_LOW = "SWL"       # Major Swing Low
    HTF_OPEN = "HTFO"       # 4H candle open


class LifecycleState(Enum):
    """Level lifecycle: each level progresses through these states."""
    FRESH = "FRESH"               # Just formed, no wick test yet
    APPROACHING = "APPROACHING"   # Price moving toward the level
    TESTED = "TESTED"             # Wick touched the level (1+ tests)
    REACTED = "REACTED"           # Price rejected/reacted at the level
    MITIGATED = "MITIGATED"       # Price traded into the zone (zone filled)
    BROKEN = "BROKEN"             # Body closed through the level
    FLIPPED = "FLIPPED"           # Broken level flipped role (SBR/RBS)
    INVALID = "INVALID"           # Level no longer relevant


class ReactionType(Enum):
    """How price interacted with a level."""
    REJECT = "REJECT"         # Wick rejection (price touched and reversed)
    SWEEP = "SWEEP"           # Liquidity sweep (wick through, then close back)
    RECLAIM = "RECLAIM"       # Price broke through, then closed back inside
    ACCEPT = "ACCEPT"         # Price closed beyond the level (new role)
    BREAK = "BREAK"           # Strong body close through the level
    FAIL = "FAIL"             # Level failed to hold (OB/FVG failure)
    DISPLACE = "DISPLACE"     # Strong directional move away from level


class ExecutionType(Enum):
    """Execution methods from the Playbook."""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    CRT_STANDARD = "CRT_STANDARD"
    CRT_SNIPER = "CRT_SNIPER"


# ═══════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class KeyLevel:
    """A single key level with full metadata."""
    level_id: str
    level_type: LevelType
    price: float
    source_tf: str              # "5M", "15M", "1H", "4H"
    formed_bar: int             # bar index where formed
    lifecycle: LifecycleState = LifecycleState.FRESH
    quality: float = 0.5        # 0-1 quality score
    freshness: float = 1.0      # 1.0 = fresh, decays with tests
    tests: int = 0              # number of wick interactions
    body_closes: int = 0        # number of body closes at/near level
    last_test_bar: int = -1     # bar of last test
    last_reaction: Optional[ReactionType] = None
    last_reaction_bar: int = -1
    zone_top: Optional[float] = None   # for zone-based levels (OB, FVG, etc.)
    zone_bot: Optional[float] = None
    direction: Optional[str] = None    # "LONG" or "SHORT" bias
    narrative: str = ""                # current narrative state
    next_objective: Optional[float] = None  # target after reaction
    invalidated: bool = False
    invalidation_reason: str = ""
    # CHOCH CONFLUENCE LINEAGE TAG (course upgrade S8/S9, Sep 26).
    # Set by the Extreme/Decisional tagging when multiple same-type zones
    # stack along ONE traced leg: "EXTREME" = nearest the leg's true origin,
    # "DECISIONAL" = mid-leg. Pure metadata — no consumer treats it as a
    # gate; zone_engine reads it as a confidence weight only. "" = untagged
    # (default, byte-identical legacy behavior).
    stack_role: str = ""
    stack_leg_key: str = ""     # which (type, direction) leg stack this belongs to
    # R10 PROVENANCE (Sep 28): "" = legacy attach path (byte-identical),
    # "staircase" = attached by _attach_staircase_swings. Protected levels are
    # exempt from the max_levels quality-trim (they self-manage via their own
    # bounded 12-cap + lifecycle); all other consumers ignore this field.
    origin: str = ""

    def distance_to(self, price: float) -> float:
        return abs(self.price - price)

    def is_above(self, price: float) -> bool:
        return self.price > price

    def is_below(self, price: float) -> bool:
        return self.price < price

    def to_dict(self) -> dict:
        return {
            "level_id": self.level_id,
            "type": self.level_type.value,
            "price": self.price,
            "source_tf": self.source_tf,
            "lifecycle": self.lifecycle.value,
            "quality": round(self.quality, 3),
            "freshness": round(self.freshness, 3),
            "tests": self.tests,
            "body_closes": self.body_closes,
            "last_reaction": self.last_reaction.value if self.last_reaction else None,
            "narrative": self.narrative,
            "direction": self.direction,
            "next_objective": self.next_objective,
        }


@dataclass
class LevelInteraction:
    """Record of a price-level interaction."""
    bar_idx: int
    level_id: str
    reaction: ReactionType
    wick_depth: float = 0.0     # how deep the wick went into/past the level (ATR)
    body_close: float = 0.0     # close position relative to level
    displacement: float = 0.0   # follow-through after interaction (ATR)
    timestamp: object = None


@dataclass
class NarrativeChain:
    """Built from: Level → approach → interaction → reaction → structure → next objective."""
    level: Optional[KeyLevel]
    approach_quality: float = 0.0     # how price approached the level
    interaction_type: Optional[ReactionType] = None
    reaction_quality: float = 0.0     # strength of the reaction
    structure_context: str = ""       # what structure the level sits in
    next_objective: Optional[float] = None
    objective_source: str = ""
    execution_hint: Optional[ExecutionType] = None
    confidence: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# KEY LEVEL REGISTRY
# ═══════════════════════════════════════════════════════════════════════════

class KeyLevelRegistry:
    """Unified key-level map with lifecycle, reactions, and narratives.

    Maintains an active map of ALL significant price levels.  Levels are
    detected from sequential candles (legs/groups), not single bars.

    Usage:
        registry = KeyLevelRegistry()
        registry.scan_bar(df, i, atr)          # detect + update all levels
        nearest = registry.nearest_levels(px, direction, atr)  # query
        narrative = registry.build_narrative(px, direction, atr)  # full chain
        exec_type = registry.select_execution(narrative)  # execution method
    """

    def __init__(self, max_levels: int = 200, max_age_bars: int = 500):
        self.levels: Dict[str, KeyLevel] = {}
        self.interactions: List[LevelInteraction] = []
        self.max_levels = max_levels
        self.max_age_bars = max_age_bars
        self._id_counter = 0

    def _next_id(self, level_type: LevelType, source_tf: str) -> str:
        self._id_counter += 1
        return f"KL_{level_type.value}_{source_tf}_{self._id_counter}"

    # ─── LEVEL DETECTION ────────────────────────────────────────────────

    def _col(self, df: pd.DataFrame, name: str):
        """Cached numpy view of a df column (per df identity)."""
        cache = getattr(self, "_col_cache", None)
        if cache is None:
            cache = {}
            self._col_cache = cache
        key = (id(df), name)
        arr = cache.get(key)
        if arr is None:
            arr = df[name].to_numpy(float)
            cache[key] = arr
        return arr

    def scan_bar(self, df: pd.DataFrame, i: int, atr: float,
                 htf4_df: Optional[pd.DataFrame] = None,
                 m5_df: Optional[pd.DataFrame] = None) -> None:
        """Detect all key level types at bar i and update the registry.

        This is the main entry point.  It:
        1. Detects A/V/OC pivots from sequential candles (body-based)
        2. Detects SBR/RBS from body-close breaks
        3. Detects QMR from shoulder-head structure
        4. Attaches PDH/PDL, session H/L, EQH/EQL
        5. Attaches OB, FVG, breaker from SMC structure
        6. Updates lifecycle states for all existing levels
        7. Records any interactions (wick tests, body closes)
        """
        if i < 0 or i >= len(df):
            return

        self._current_bar = i  # track for zone_engine age calc

        # SPEED (Dec round): every sub-detector re-converted the same four
        # columns on every scan (35 to_numpy calls per bar x 288 bars per
        # context). Cache the arrays per (df, column) on the instance --
        # the df is immutable within a context build, so the cache is
        # exact; a fresh context gets a fresh registry. Semantics
        # unchanged; measured ~2-4x faster contexts.
        cl = self._col(df, "close")
        op = self._col(df, "open")
        hi = self._col(df, "high")
        lo = self._col(df, "low")
        price = cl[i]

        # 1. Detect A/V pivots from sequential candles (body-based)
        self._detect_av_pivots(df, i, atr)

        # 2. Detect OC (Open-Close gap) levels
        self._detect_oc_levels(df, i, atr)

        # 3. Detect SBR/RBS from body-close breaks
        self._detect_sbr_rbs(df, i, atr)

        # 4. Detect QMR from shoulder-head structure
        self._detect_qmr(df, i, atr)

        # 5. Attach PDH/PDL
        self._attach_pdh_pdl(df, i)

        # 6. Attach Session High/Low
        self._attach_session_hl(df, i)

        # 7. Attach EQH/EQL clusters
        self._attach_eqh_eql(df, i, atr)

        # 7b. Attach confirmed staircase swing extremes (R10, Sep 27)
        self._attach_staircase_swings(df, i, atr)

        # 8. Attach OB, FVG, Breaker zones
        self._attach_smc_zones(df, i, atr)

        # 9. Attach Swing High/Low
        self._attach_swing_levels(df, i)

        # 10. Attach 4H Open
        self._attach_htf_open(df, i)

        # 11. Update lifecycle states for ALL levels
        self._update_lifecycles(df, i, atr)

        # 12. Record interactions at this bar
        self._record_interactions(df, i, atr)

        # 13. Clean up old/invalid levels
        self._cleanup(i)

    def _detect_av_pivots(self, df: pd.DataFrame, i: int, atr: float,
                          pivot_span: int = 2) -> None:
        """Detect A-Shape (resistance) and V-Shape (support) as MULTI-CANDLE
        SEQUENTIAL FORMATIONS, not just fractal pivots.

        SPEC 5.2: An A/V level is a multi-candle formation where:
        - A series of closes trending toward the peak/trough (left side)
        - A peak/trough (identified by 2-bar fractal as anchor)
        - A series of closes trending away from the peak/trough (right side)
        - Minimum 5 candles total, maximum 25
        - Body direction transition at the peak/trough

        The 2-bar fractal is kept as AUXILIARY — it identifies the anchor
        point but does NOT define the formation itself.
        """
        cl = self._col(df, "close")
        op = self._col(df, "open")
        n = len(df)

        p = i - pivot_span
        if p < pivot_span or p >= n:
            return

        window = cl[max(0, p - pivot_span): p + pivot_span + 1]
        if len(window) < 2 * pivot_span + 1:
            return

        # ── Step 1: Identify anchor point (2-bar fractal) ──────────────
        is_peak = cl[p] >= np.max(window)
        is_trough = cl[p] <= np.min(window)

        if not is_peak and not is_trough:
            return  # no anchor point

        # ── Step 2: Scan for multi-candle formation around anchor ───────
        # Look left for the LEFT SIDE (closes trending toward anchor)
        # Look right for the RIGHT SIDE (closes trending away from anchor)
        min_side = 2  # minimum candles on each side (relaxed for gold 15M)
        max_formation = 25  # maximum total candles

        # Scan left for left side.
        # INVERSION FINDING (Sep 25, supply census): the original comparisons
        # below break on HEALTHY approach bars (an A-approach RISES into the
        # peak, so a left close below its right neighbor IS the healthy case)
        # and keep counter-trend ones — only flat-left pivots can complete a
        # formation. The repair was MEASURED (registry A/V 18 -> 19 on Sep
        # 18, more monotone-left formations completing) but REVERTED together
        # with the supply fix: the extra levels fed two GRINDING-context
        # fades with SHARP-grade timing and regressed the day (see the
        # _find_av_levels revert note in av_sweep.py). The inversion is REAL
        # and the repair is correct — it returns WITH variant-aware trigger
        # patience (build-prompt SHARP vs GRINDING), calibrated across
        # multiple days first.
        left_count = 0
        for j in range(p - 1, max(0, p - max_formation), -1):
            if is_peak:
                # For A-shape: left side has closes trending UP toward peak
                if cl[j] < cl[j + 1] * 0.999:  # allow 0.1% noise (relaxed)
                    break
                left_count += 1
            else:
                # For V-shape: left side has closes trending DOWN toward trough
                if cl[j] > cl[j + 1] * 1.001:  # allow 0.1% noise (relaxed)
                    break
                left_count += 1

        if left_count < min_side:
            return  # left side too short

        # Scan right for right side
        right_count = 0
        formation_end = p
        for j in range(p + 1, min(p + max_formation, n)):
            if is_peak:
                # For A-shape: right side has closes trending DOWN from peak
                if cl[j] > cl[j - 1] * 1.001:  # allow noise
                    break
                right_count += 1
            else:
                # For V-shape: right side has closes trending UP from trough
                if cl[j] < cl[j - 1] * 0.999:  # allow noise
                    break
                right_count += 1
            formation_end = j

        if right_count < 1:
            return  # right side too short (need at least 1 candle)

        # ── Step 3: Validate formation quality ─────────────────────────
        total_candles = left_count + 1 + right_count
        formation_width = abs(cl[p] - cl[max(0, p - left_count)])

        # Body dominance: peak/trough candle must have body > 30% of range
        peak_body = abs(cl[p] - op[p])
        peak_range = df['high'].iloc[p] - df['low'].iloc[p] if p < len(df) else 1.0
        if peak_range > 0 and peak_body / peak_range < 0.20:
            return  # peak candle too weak (relaxed from 0.30)

        # ATR tolerance: formation width should be 0.1-2.0 ATR
        if atr > 0:
            width_atr = formation_width / atr
            if width_atr < 0.05 or width_atr > 3.0:
                return  # formation too narrow or too wide (relaxed)

        # ── Step 4: Create the level ──────────────────────────────────
        level_type = LevelType.A_SHAPE if is_peak else LevelType.V_SHAPE
        level_id = self._next_id(level_type, "15M")

        # Quality based on formation completeness
        quality = 0.6  # base quality
        if left_count >= 4 and right_count >= 3:
            quality += 0.1  # well-formed
        if total_candles >= 7:
            quality += 0.1  # mature formation
        quality = min(quality, 0.9)

        self.levels[level_id] = KeyLevel(
            level_id=level_id,
            level_type=level_type,
            price=float(cl[p]),
            source_tf="15M",
            formed_bar=max(0, p - left_count),  # formation start
            lifecycle=LifecycleState.FRESH,
            quality=quality,
            freshness=1.0,
            zone_top=float(cl[p]) + 0.30 * atr,
            zone_bot=float(cl[p]) - 0.30 * atr,
        )

    def _detect_oc_levels(self, df: pd.DataFrame, i: int, atr: float) -> None:
        """Detect OC (Open-Close gap) levels: same-colour candles with a gap."""
        if i < 1:
            return
        cl = self._col(df, "close")
        op = self._col(df, "open")

        prev_bull = cl[i - 1] >= op[i - 1]
        curr_bull = cl[i] >= op[i]
        lo, hi = sorted((float(cl[i - 1]), float(op[i])))
        width = hi - lo
        tol = max(0.04 * atr, 0.02)

        if prev_bull == curr_bull and width > tol and width <= 1.5 * atr:
            # The OCL is the gap/overlap SPACE, not a body average.  The near
            # edge is where price first returns into it: the top for demand,
            # the bottom for supply.  No 0.25-ATR halo: that halo was a body
            # convention, not the interface the tape printed.
            near = hi if curr_bull else lo
            level_id = self._next_id(LevelType.OC, "15M")
            self.levels[level_id] = KeyLevel(
                level_id=level_id,
                level_type=LevelType.OC,
                price=float(near),
                source_tf="15M",
                formed_bar=i,
                lifecycle=LifecycleState.FRESH,
                quality=0.55,
                freshness=1.0,
                direction="LONG" if curr_bull else "SHORT",
                zone_top=float(hi),
                zone_bot=float(lo),
            )

    def _detect_sbr_rbs(self, df: pd.DataFrame, i: int, atr: float) -> None:
        """Detect SBR/RBS: body-close through an existing A/V level flips its role."""
        cl = self._col(df, "close")
        op = self._col(df, "open")

        # Check all existing levels for breaks
        for lid, level in list(self.levels.items()):
            if level.invalidated:
                continue
            if level.source_tf != "15M":
                continue
            if level.level_type not in (LevelType.A_SHAPE, LevelType.V_SHAPE):
                continue
            if i - level.formed_bar < 2:
                continue  # don't flip immediately

            # SPEC 6.2: V-Shape broken by body close below → becomes SBR
            # SBR is a ZONE, not a price: original level + break candle body + buffer
            if level.level_type == LevelType.V_SHAPE and cl[i] < level.price:
                new_type = LevelType.SBR
                new_id = self._next_id(new_type, "15M")
                # Zone includes: original level, break candle body range, buffer
                break_body_top = max(op[i], cl[i])
                break_body_bot = min(op[i], cl[i])
                zone_mid = (level.price + break_body_top) / 2.0
                # Quality penalty for flipped level (spec 6.4: 0.85x)
                flipped_quality = level.quality * 0.85
                self.levels[new_id] = KeyLevel(
                    level_id=new_id,
                    level_type=new_type,
                    price=float(zone_mid),  # zone midpoint, not original price
                    source_tf="15M",
                    formed_bar=i,
                    lifecycle=LifecycleState.FRESH,
                    quality=min(flipped_quality + 0.1, 1.0),
                    freshness=1.0,
                    zone_top=float(max(level.price, break_body_top)) + 0.25 * atr,
                    zone_bot=float(min(level.price, break_body_bot)) - 0.25 * atr,
                )
                level.lifecycle = LifecycleState.BROKEN
                level.last_reaction = ReactionType.BREAK
                level.last_reaction_bar = i

            # SPEC 6.2: A-Shape broken by body close above → becomes RBS
            # RBS is a ZONE: original level + break candle body + buffer
            elif level.level_type == LevelType.A_SHAPE and cl[i] > level.price:
                new_type = LevelType.RBS
                new_id = self._next_id(new_type, "15M")
                break_body_top = max(op[i], cl[i])
                break_body_bot = min(op[i], cl[i])
                zone_mid = (level.price + break_body_bot) / 2.0
                flipped_quality = level.quality * 0.85
                self.levels[new_id] = KeyLevel(
                    level_id=new_id,
                    level_type=new_type,
                    price=float(zone_mid),
                    source_tf="15M",
                    formed_bar=i,
                    lifecycle=LifecycleState.FRESH,
                    quality=min(flipped_quality + 0.1, 1.0),
                    freshness=1.0,
                    zone_top=float(max(level.price, break_body_top)) + 0.25 * atr,
                    zone_bot=float(min(level.price, break_body_bot)) - 0.25 * atr,
                )
                level.lifecycle = LifecycleState.BROKEN
                level.last_reaction = ReactionType.BREAK
                level.last_reaction_bar = i

    def _detect_qmr(self, df: pd.DataFrame, i: int, atr: float) -> None:
        """Detect QMR (Quasimodo Reversal) from FULL head-and-shoulders structure.

        SPEC 7.1: QMR requires:
        1. Left shoulder: swing high/low
        2. Head: higher high (bearish) or lower low (bullish) beyond shoulder
        3. Right shoulder: swing high/low that fails to exceed head
        4. Structure break: price breaks below left-shoulder low (bearish)
           or above left-shoulder high (bullish)
        5. QMR level: left-shoulder zone ± 0.25 ATR buffer
        """
        if i < 10:
            return
        cl = self._col(df, "close")
        op = self._col(df, "open")
        hi = self._col(df, "high")
        lo = self._col(df, "low")

        # Use a wider window to find the full structure
        lookback = min(20, i)
        window = cl[i - lookback: i + 1]
        window_hi = hi[i - lookback: i + 1]
        window_lo = lo[i - lookback: i + 1]
        window_op = op[i - lookback: i + 1]

        if len(window) < 10:
            return

        # ── Bearish QMR: shoulder(high) → head(higher high) → shoulder(lower) → break ──
        # Find the 3 highest points in the window
        sorted_hi_idx = np.argsort(window_hi)[-3:]
        sorted_hi_idx = np.sort(sorted_hi_idx)  # chronologically ordered

        if len(sorted_hi_idx) >= 3:
            ls_idx = sorted_hi_idx[0]  # left shoulder
            head_idx = sorted_hi_idx[1]  # head
            rs_idx = sorted_hi_idx[2]  # right shoulder

            # Head must be higher than both shoulders
            if (window_hi[head_idx] > window_hi[ls_idx]
                    and window_hi[head_idx] > window_hi[rs_idx]):
                # Right shoulder must be lower than head
                if window_hi[rs_idx] < window_hi[head_idx]:
                    # Structure break: current close below left shoulder low
                    ls_low = window_lo[ls_idx]
                    if cl[i] < ls_low:
                        # QMR zone: left shoulder high ± 0.25 ATR
                        ls_high = window_hi[ls_idx]
                        level_id = self._next_id(LevelType.QMR, "15M")
                        self.levels[level_id] = KeyLevel(
                            level_id=level_id,
                            level_type=LevelType.QMR,
                            price=float(ls_high),
                            source_tf="15M",
                            formed_bar=i - lookback + int(ls_idx),
                            lifecycle=LifecycleState.FRESH,
                            quality=0.7,
                            freshness=1.0,
                            zone_top=float(ls_high) + 0.25 * atr,
                            zone_bot=float(ls_high) - 0.25 * atr,
                        )
                        return

        # ── Bullish QMR: shoulder(low) → head(lower low) → shoulder(higher) → break ──
        sorted_lo_idx = np.argsort(window_lo)[:3]
        sorted_lo_idx = np.sort(sorted_lo_idx)

        if len(sorted_lo_idx) >= 3:
            ls_idx = sorted_lo_idx[0]
            head_idx = sorted_lo_idx[1]
            rs_idx = sorted_lo_idx[2]

            if (window_lo[head_idx] < window_lo[ls_idx]
                    and window_lo[head_idx] < window_lo[rs_idx]):
                if window_lo[rs_idx] > window_lo[head_idx]:
                    ls_high = window_hi[ls_idx]
                    if cl[i] > ls_high:
                        ls_low = window_lo[ls_idx]
                        level_id = self._next_id(LevelType.QMR, "15M")
                        self.levels[level_id] = KeyLevel(
                            level_id=level_id,
                            level_type=LevelType.QMR,
                            price=float(ls_low),
                            source_tf="15M",
                            formed_bar=i - lookback + int(ls_idx),
                            lifecycle=LifecycleState.FRESH,
                            quality=0.7,
                            freshness=1.0,
                            zone_top=float(ls_low) + 0.25 * atr,
                            zone_bot=float(ls_low) - 0.25 * atr,
                        )

    def _attach_pdh_pdl(self, df: pd.DataFrame, i: int) -> None:
        """Attach Prior Day High/Low as key levels."""
        for col, ltype in [("pdh", LevelType.PDH), ("pdl", LevelType.PDL)]:
            if col in df.columns:
                val = float(df[col].iloc[i])
                if np.isfinite(val):
                    # Check if already registered for this bar
                    existing = any(
                        kl.level_type == ltype and kl.formed_bar == i
                        for kl in self.levels.values()
                    )
                    if not existing:
                        lid = self._next_id(ltype, "D1")
                        self.levels[lid] = KeyLevel(
                            level_id=lid,
                            level_type=ltype,
                            price=val,
                            source_tf="D1",
                            formed_bar=i,
                            lifecycle=LifecycleState.FRESH,
                            quality=0.7,  # PDH/PDL are high-quality levels
                            freshness=1.0,
                        )

    def _attach_session_hl(self, df: pd.DataFrame, i: int) -> None:
        """Attach Session High/Low as key levels."""
        for col, ltype in [("session_high", LevelType.SESSION_HIGH),
                           ("session_low", LevelType.SESSION_LOW)]:
            if col in df.columns:
                val = float(df[col].iloc[i])
                if np.isfinite(val):
                    existing = any(
                        kl.level_type == ltype and kl.formed_bar == i
                        for kl in self.levels.values()
                    )
                    if not existing:
                        lid = self._next_id(ltype, "15M")
                        self.levels[lid] = KeyLevel(
                            level_id=lid,
                            level_type=ltype,
                            price=val,
                            source_tf="15M",
                            formed_bar=i,
                            lifecycle=LifecycleState.FRESH,
                            quality=0.55,
                            freshness=1.0,
                        )

    def _attach_eqh_eql(self, df: pd.DataFrame, i: int, atr: float,
                        tolerance_atr: float = 0.3) -> None:
        """Detect Equal Highs (EQH) and Equal Lows (EQL) clusters."""
        if i < 10:
            return
        hi = self._col(df, "high")
        lo = self._col(df, "low")
        tolerance = tolerance_atr * atr
        swing_window = 5

        # Check if current bar is a swing high
        start = max(0, i - swing_window)
        is_swing_high = hi[i] >= max(hi[start:i]) if i > start else False
        if is_swing_high:
            for j in range(max(0, i - 30), i - swing_window):
                if abs(hi[i] - hi[j]) < tolerance:
                    avg = (hi[i] + hi[j]) / 2.0
                    existing = any(
                        kl.level_type == LevelType.EQH
                        and abs(kl.price - avg) < tolerance
                        and i - kl.formed_bar < 50
                        for kl in self.levels.values()
                    )
                    if not existing:
                        lid = self._next_id(LevelType.EQH, "15M")
                        self.levels[lid] = KeyLevel(
                            level_id=lid,
                            level_type=LevelType.EQH,
                            price=float(avg),
                            source_tf="15M",
                            formed_bar=i,
                            lifecycle=LifecycleState.FRESH,
                            quality=0.75,  # EQH/EQL are high-quality liquidity pools
                            freshness=1.0,
                            zone_top=float(avg) + tolerance,
                            zone_bot=float(avg) - tolerance,
                        )
                    break

        # Check if current bar is a swing low
        is_swing_low = lo[i] <= min(lo[start:i]) if i > start else False
        if is_swing_low:
            for j in range(max(0, i - 30), i - swing_window):
                if abs(lo[i] - lo[j]) < tolerance:
                    avg = (lo[i] + lo[j]) / 2.0
                    existing = any(
                        kl.level_type == LevelType.EQL
                        and abs(kl.price - avg) < tolerance
                        and i - kl.formed_bar < 50
                        for kl in self.levels.values()
                    )
                    if not existing:
                        lid = self._next_id(LevelType.EQL, "15M")
                        self.levels[lid] = KeyLevel(
                            level_id=lid,
                            level_type=LevelType.EQL,
                            price=float(avg),
                            source_tf="15M",
                            formed_bar=i,
                            lifecycle=LifecycleState.FRESH,
                            quality=0.75,
                            freshness=1.0,
                            zone_top=float(avg) + tolerance,
                            zone_bot=float(avg) - tolerance,
                        )
                    break

    def _attach_staircase_swings(self, df: pd.DataFrame, i: int, atr: float,
                                 window: int = 6) -> None:
        """Attach CONFIRMED staircase swing extremes as SWH/SWL levels (R10,
        Sep 27 — the sep18 06:45-class audit).

        Vertical staircase legs leave micro swing highs/lows that the
        perception swing columns miss (sparse/NaN through the rally), so the
        sweep -> new-level -> retest sequence can never form and the
        baseline's retest entry dies in the AV funnel
        (no_sweep_at_level). This feeds PAST-ONLY confirmed 2-bar fractal
        extremes (both neighbors CLOSED — no intra-bar confirmation) from
        the last `window` bars as registry levels:

          * 15M frame, ATR-relative spacing (not within 0.35 ATR of an
            existing same-type level), no fixed dollars
          * quality 0.55 (structural but micro-scale), FRESH lifecycle —
            full lifecycle tracking (flip/break) applies downstream
          * polarity: SWH = supply-side, SWL = demand-side — the EXISTING
            zone-polarity guard can then VALIDATE (not bypass) a climax
            fade at the level when the 4H agrees, and still rejects it
            when the fade is naked counter-HTF (00:45/Sep-25 discipline
            untouched)
        """
        if i < 3:
            return
        # BOUNDED POPULATION (v9 regression fix): unbounded attach flooded
        # the 200-level registry and EVICTED the A/V levels the funnel needs
        # (sep18 v9: no_av_levels_in_registry=85, funnel starved all day,
        # +34.11 winner lost to a side effect). Micro-swings are short-
        # relevance structure: keep at most 12, retire the oldest.
        _sw_ids = [(kl.formed_bar, lid) for lid, kl in self.levels.items()
                   if kl.level_type in (LevelType.SWING_HIGH, LevelType.SWING_LOW)]
        if len(_sw_ids) >= 12:
            _sw_ids.sort()
            for _, _old_id in _sw_ids[:len(_sw_ids) - 11]:
                self.levels[_old_id].invalidated = True
                self.levels[_old_id].lifecycle = LifecycleState.INVALID
        hi = self._col(df, "high")
        lo = self._col(df, "low")
        for j in range(max(1, i - window), i):        # strictly past bars
            # confirmed fractal: both neighbors CLOSED (j+1 <= i-? guaranteed
            # because j < i; j+1 <= i means the confirming bar is closed too)
            is_swh = (j >= 1 and hi[j] > hi[j - 1] and hi[j] > hi[j + 1]
                      and hi[j] > hi[j - 1] + 0.15 * atr)
            is_swl = (j >= 1 and lo[j] < lo[j - 1] and lo[j] < lo[j + 1]
                      and lo[j] < lo[j - 1] - 0.15 * atr)
            if not (is_swh or is_swl):
                continue
            px = float(hi[j]) if is_swh else float(lo[j])
            lt = LevelType.SWING_HIGH if is_swh else LevelType.SWING_LOW
            # ATR-relative spacing: skip if an existing same-type level sits
            # within 0.35 ATR (clustering without a fixed dedup radius)
            too_close = any(
                kl.level_type == lt and abs(kl.price - px) < 0.35 * atr
                for kl in self.levels.values())
            if too_close:
                continue
            lid = self._next_id(lt, "15M")
            buf = 0.25 * atr
            self.levels[lid] = KeyLevel(
                level_id=lid,
                level_type=lt,
                price=px,
                source_tf="15M",
                formed_bar=i,
                lifecycle=LifecycleState.FRESH,
                quality=0.55,
                freshness=1.0,
                zone_top=px + buf if is_swh else px,
                zone_bot=px if is_swh else px - buf,
                origin="staircase",
            )

    def _attach_smc_zones(self, df: pd.DataFrame, i: int, atr: float) -> None:
        """Attach OB, FVG, and Breaker zones from existing SMC detection."""
        # FVG zones
        if i >= 2:
            hi = self._col(df, "high")
            lo = self._col(df, "low")
            cl = self._col(df, "close")

            # Bullish FVG
            if lo[i] > hi[i - 2]:
                zone_top = float(lo[i])
                zone_bot = float(hi[i - 2])
                mid = (zone_top + zone_bot) / 2.0
                existing = any(
                    kl.level_type == LevelType.FVG
                    and abs(kl.price - mid) < 0.1 * atr
                    and i - kl.formed_bar < 20
                    for kl in self.levels.values()
                )
                if not existing:
                    lid = self._next_id(LevelType.FVG, "15M")
                    self.levels[lid] = KeyLevel(
                        level_id=lid,
                        level_type=LevelType.FVG,
                        price=float(mid),
                        source_tf="15M",
                        formed_bar=i,
                        lifecycle=LifecycleState.FRESH,
                        quality=0.6,
                        freshness=1.0,
                        direction="LONG",
                        zone_top=zone_top,
                        zone_bot=zone_bot,
                    )

            # Bearish FVG
            if hi[i] < lo[i - 2]:
                zone_top = float(lo[i - 2])
                zone_bot = float(hi[i])
                mid = (zone_top + zone_bot) / 2.0
                existing = any(
                    kl.level_type == LevelType.FVG
                    and abs(kl.price - mid) < 0.1 * atr
                    and i - kl.formed_bar < 20
                    for kl in self.levels.values()
                )
                if not existing:
                    lid = self._next_id(LevelType.FVG, "15M")
                    self.levels[lid] = KeyLevel(
                        level_id=lid,
                        level_type=LevelType.FVG,
                        price=float(mid),
                        source_tf="15M",
                        formed_bar=i,
                        lifecycle=LifecycleState.FRESH,
                        quality=0.6,
                        freshness=1.0,
                        direction="SHORT",
                        zone_top=zone_top,
                        zone_bot=zone_bot,
                    )

        # OB zones (last opposing candle before BOS displacement)
        if "bos_bull" in df.columns and "bos_bear" in df.columns:
            op = self._col(df, "open")
            cl = self._col(df, "close")
            hi = self._col(df, "high")
            lo = self._col(df, "low")
            bos_b = df["bos_bull"].fillna(False).to_numpy()
            bos_s = df["bos_bear"].fillna(False).to_numpy()

            if bos_b[i]:
                for j in range(i - 1, max(i - 7, -1), -1):
                    if cl[j] < op[j]:  # down-close = bullish OB
                        if cl[i] - lo[j] > 1.5 * atr:
                            mid = (hi[j] + lo[j]) / 2.0
                            existing = any(
                                kl.level_type == LevelType.OB
                                and abs(kl.price - mid) < 0.1 * atr
                                and i - kl.formed_bar < 20
                                for kl in self.levels.values()
                            )
                            if not existing:
                                lid = self._next_id(LevelType.OB, "15M")
                                self.levels[lid] = KeyLevel(
                                    level_id=lid,
                                    level_type=LevelType.OB,
                                    price=float(mid),
                                    source_tf="15M",
                                    formed_bar=i,
                                    lifecycle=LifecycleState.FRESH,
                                    quality=0.7,
                                    freshness=1.0,
                                    direction="LONG",
                                    zone_top=float(hi[j]),
                                    zone_bot=float(lo[j]),
                                )
                        break

            elif bos_s[i]:
                for j in range(i - 1, max(i - 7, -1), -1):
                    if cl[j] > op[j]:  # up-close = bearish OB
                        if hi[j] - cl[i] > 1.5 * atr:
                            mid = (hi[j] + lo[j]) / 2.0
                            existing = any(
                                kl.level_type == LevelType.OB
                                and abs(kl.price - mid) < 0.1 * atr
                                and i - kl.formed_bar < 20
                                for kl in self.levels.values()
                            )
                            if not existing:
                                lid = self._next_id(LevelType.OB, "15M")
                                self.levels[lid] = KeyLevel(
                                    level_id=lid,
                                    level_type=LevelType.OB,
                                    price=float(mid),
                                    source_tf="15M",
                                    formed_bar=i,
                                    lifecycle=LifecycleState.FRESH,
                                    quality=0.7,
                                    freshness=1.0,
                                    direction="SHORT",
                                    zone_top=float(hi[j]),
                                    zone_bot=float(lo[j]),
                                )
                        break

        # Breaker blocks (failed OBs)
        if "bos_bull" in df.columns and "bos_bear" in df.columns:
            op = self._col(df, "open")
            cl = self._col(df, "close")
            hi = self._col(df, "high")
            lo = self._col(df, "low")
            bos_b = df["bos_bull"].fillna(False).to_numpy()
            bos_s = df["bos_bear"].fillna(False).to_numpy()

            # Bullish OB that failed → bearish breaker
            if bos_s[i]:
                for j in range(i - 1, max(i - 7, -1), -1):
                    if cl[j] < op[j]:
                        ob_top = hi[j]
                        ob_bot = lo[j]
                        if lo[i] < ob_bot:  # price broke through
                            mid = (ob_top + ob_bot) / 2.0
                            existing = any(
                                kl.level_type == LevelType.BREAKER
                                and abs(kl.price - mid) < 0.1 * atr
                                and i - kl.formed_bar < 20
                                for kl in self.levels.values()
                            )
                            if not existing:
                                lid = self._next_id(LevelType.BREAKER, "15M")
                                self.levels[lid] = KeyLevel(
                                    level_id=lid,
                                    level_type=LevelType.BREAKER,
                                    price=float(mid),
                                    source_tf="15M",
                                    formed_bar=i,
                                    lifecycle=LifecycleState.FRESH,
                                    quality=0.65,
                                    freshness=1.0,
                                    direction="SHORT",
                                    zone_top=float(ob_top),
                                    zone_bot=float(ob_bot),
                                )
                        break

            # Bearish OB that failed → bullish breaker
            elif bos_b[i]:
                for j in range(i - 1, max(i - 7, -1), -1):
                    if cl[j] > op[j]:
                        ob_top = hi[j]
                        ob_bot = lo[j]
                        if hi[i] > ob_top:
                            mid = (ob_top + ob_bot) / 2.0
                            existing = any(
                                kl.level_type == LevelType.BREAKER
                                and abs(kl.price - mid) < 0.1 * atr
                                and i - kl.formed_bar < 20
                                for kl in self.levels.values()
                            )
                            if not existing:
                                lid = self._next_id(LevelType.BREAKER, "15M")
                                self.levels[lid] = KeyLevel(
                                    level_id=lid,
                                    level_type=LevelType.BREAKER,
                                    price=float(mid),
                                    source_tf="15M",
                                    formed_bar=i,
                                    lifecycle=LifecycleState.FRESH,
                                    quality=0.65,
                                    freshness=1.0,
                                    direction="LONG",
                                    zone_top=float(ob_top),
                                    zone_bot=float(ob_bot),
                                )
                        break

    def _attach_swing_levels(self, df: pd.DataFrame, i: int) -> None:
        """Attach major swing high/low levels."""
        for col, ltype in [("swing_high_level", LevelType.SWING_HIGH),
                           ("swing_low_level", LevelType.SWING_LOW)]:
            if col in df.columns:
                val = float(df[col].iloc[i])
                if np.isfinite(val):
                    existing = any(
                        kl.level_type == ltype
                        and abs(kl.price - val) < 0.05
                        and i - kl.formed_bar < 10
                        for kl in self.levels.values()
                    )
                    if not existing:
                        lid = self._next_id(ltype, "15M")
                        self.levels[lid] = KeyLevel(
                            level_id=lid,
                            level_type=ltype,
                            price=val,
                            source_tf="15M",
                            formed_bar=i,
                            lifecycle=LifecycleState.FRESH,
                            quality=0.5,
                            freshness=1.0,
                        )

    def _attach_htf_open(self, df: pd.DataFrame, i: int) -> None:
        """Attach 4H candle open as a key level."""
        if "htf4_open" in df.columns:
            val = float(df["htf4_open"].iloc[i])
            if np.isfinite(val):
                existing = any(
                    kl.level_type == LevelType.HTF_OPEN
                    and abs(kl.price - val) < 0.05
                    for kl in self.levels.values()
                )
                if not existing:
                    lid = self._next_id(LevelType.HTF_OPEN, "4H")
                    self.levels[lid] = KeyLevel(
                        level_id=lid,
                        level_type=LevelType.HTF_OPEN,
                        price=val,
                        source_tf="4H",
                        formed_bar=i,
                        lifecycle=LifecycleState.FRESH,
                        quality=0.65,
                        freshness=1.0,
                    )

    # ─── LIFECYCLE MANAGEMENT ───────────────────────────────────────────

    def _update_lifecycles(self, df: pd.DataFrame, i: int, atr: float) -> None:
        """Update lifecycle states for all active levels based on current bar."""
        hi = float(df["high"].iloc[i])
        lo = float(df["low"].iloc[i])
        cl = float(df["close"].iloc[i])
        op = float(df["open"].iloc[i])

        for level in self.levels.values():
            if level.invalidated or level.lifecycle == LifecycleState.INVALID:
                continue
            if level.lifecycle == LifecycleState.FLIPPED:
                continue

            age = i - level.formed_bar
            if age > self.max_age_bars:
                level.lifecycle = LifecycleState.INVALID
                level.invalidation_reason = "EXPIRED"
                continue

            price = level.price
            zone_top = level.zone_top if level.zone_top is not None else price + 0.05 * atr
            zone_bot = level.zone_bot if level.zone_bot is not None else price - 0.05 * atr

            # ── APPROACHING: price is within 1.0 ATR but not yet touching ──
            dist = abs(cl - price)
            if level.lifecycle == LifecycleState.FRESH and dist < 1.0 * atr and dist > 0.05 * atr:
                level.lifecycle = LifecycleState.APPROACHING

            # ── TESTED: wick touched the level ──
            wick_touched = (lo <= zone_top and hi >= zone_bot)
            if wick_touched and level.lifecycle in (LifecycleState.FRESH, LifecycleState.APPROACHING):
                level.lifecycle = LifecycleState.TESTED
                level.tests += 1
                level.last_test_bar = i
                level.freshness = max(0.0, 1.0 - 0.15 * level.tests)

            # ── REACTED: price rejected at the level (wick + close back) ──
            if wick_touched:
                # Bullish rejection: wick below, close above
                if lo < price and cl > price and level.direction != "SHORT":
                    if level.lifecycle == LifecycleState.TESTED:
                        level.lifecycle = LifecycleState.REACTED
                    level.last_reaction = ReactionType.REJECT
                    level.last_reaction_bar = i

                # Bearish rejection: wick above, close below
                elif hi > price and cl < price and level.direction != "LONG":
                    if level.lifecycle == LifecycleState.TESTED:
                        level.lifecycle = LifecycleState.REACTED
                    level.last_reaction = ReactionType.REJECT
                    level.last_reaction_bar = i

                # Sweep: wick through level, then close back
                if (lo < zone_bot and cl > price) or (hi > zone_top and cl < price):
                    level.last_reaction = ReactionType.SWEEP
                    level.last_reaction_bar = i

            # ── MITIGATED: price traded into the zone (zone filled) ──
            if wick_touched and level.lifecycle in (LifecycleState.REACTED, LifecycleState.TESTED):
                # Check if price penetrated deep into the zone
                if level.direction == "LONG" and lo < zone_bot:
                    level.lifecycle = LifecycleState.MITIGATED
                elif level.direction == "SHORT" and hi > zone_top:
                    level.lifecycle = LifecycleState.MITIGATED
                elif level.zone_top is not None and level.zone_bot is not None:
                    # Zone-based: any trade into the zone = mitigated
                    mid = (level.zone_top + level.zone_bot) / 2.0
                    if (level.direction == "LONG" and lo <= mid) or \
                       (level.direction == "SHORT" and hi >= mid):
                        level.lifecycle = LifecycleState.MITIGATED

            # ── BROKEN: body closed through the level WITH displacement ──
            # Require: (1) close beyond zone AND (2) bar body > 0.5 ATR
            # This prevents tiny candles from breaking levels.
            if level.lifecycle not in (LifecycleState.BROKEN, LifecycleState.INVALID):
                bar_body = abs(cl - op)
                has_displacement = bar_body > 0.5 * atr
                margin = 0.05 * atr  # small extra margin beyond zone edge
                if cl < zone_bot - margin and has_displacement and level.level_type not in (LevelType.PDL, LevelType.SESSION_LOW):
                    level.lifecycle = LifecycleState.BROKEN
                    level.last_reaction = ReactionType.BREAK
                    level.last_reaction_bar = i
                elif cl > zone_top + margin and has_displacement and level.level_type not in (LevelType.PDH, LevelType.SESSION_HIGH):
                    level.lifecycle = LifecycleState.BROKEN
                    level.last_reaction = ReactionType.BREAK
                    level.last_reaction_bar = i

            # ── FLIPPED: broken level becomes opposite role ──
            # SBR/RBS are created by _detect_sbr_rbs, but we mark the original
            if level.lifecycle == LifecycleState.BROKEN:
                if level.level_type in (LevelType.V_SHAPE, LevelType.EQH, LevelType.PDH,
                                        LevelType.SESSION_HIGH, LevelType.SBR):
                    level.lifecycle = LifecycleState.FLIPPED
                elif level.level_type in (LevelType.A_SHAPE, LevelType.EQL, LevelType.PDL,
                                          LevelType.SESSION_LOW, LevelType.RBS):
                    level.lifecycle = LifecycleState.FLIPPED

    def _record_interactions(self, df: pd.DataFrame, i: int, atr: float) -> None:
        """Record price-level interactions at bar i."""
        hi = float(df["high"].iloc[i])
        lo = float(df["low"].iloc[i])
        cl = float(df["close"].iloc[i])
        # Hoisted out of the per-level loop: this used to be re-fetched for
        # EVERY level, which on a 500-level registry cost half a million
        # pandas __getitem__ calls per context build and dominated the
        # profile (probes were minutes instead of seconds).  Same value,
        # same math — the loop semantics do not change.
        op = float(df["open"].iloc[i])
        _min_zone = 0.05 * atr

        for level in self.levels.values():
            if level.invalidated or level.lifecycle == LifecycleState.INVALID:
                continue

            price = level.price
            zone_top = level.zone_top if level.zone_top is not None else price + _min_zone
            zone_bot = level.zone_bot if level.zone_bot is not None else price - _min_zone

            # Cheap pre-filter before the zone maths: a level whose whole
            # zone sits above/below this bar's range cannot interact.  Same
            # predicate as the wick_touched test, evaluated first.
            if zone_bot > hi or zone_top < lo:
                continue
            wick_touched = True

            # Determine reaction type
            reaction = ReactionType.REJECT
            wick_depth = 0.0

            if level.direction == "LONG":
                if lo < price:
                    wick_depth = (price - lo) / max(atr, 1e-9)
                    if cl > price:
                        reaction = ReactionType.REJECT if cl > zone_top else ReactionType.SWEEP
                    else:
                        reaction = ReactionType.ACCEPT
            elif level.direction == "SHORT":
                if hi > price:
                    wick_depth = (hi - price) / max(atr, 1e-9)
                    if cl < price:
                        reaction = ReactionType.REJECT if cl < zone_bot else ReactionType.SWEEP
                    else:
                        reaction = ReactionType.ACCEPT
            else:
                # No direction bias — use generic reaction
                wick_depth = max(hi - price, price - lo) / max(atr, 1e-9)
                if abs(cl - price) < 0.1 * atr:
                    reaction = ReactionType.REJECT

            # Body close through = BREAK
            if cl < zone_bot or cl > zone_top:
                reaction = ReactionType.BREAK

            # Strong displacement away = DISPLACE
            body = abs(cl - op)
            if body > 1.5 * atr:
                reaction = ReactionType.DISPLACE

            self.interactions.append(LevelInteraction(
                bar_idx=i,
                level_id=level.level_id,
                reaction=reaction,
                wick_depth=wick_depth,
                body_close=cl - price,
                displacement=body / max(atr, 1e-9),
                timestamp=df["datetime"].iloc[i] if "datetime" in df.columns else None,
            ))

            level.body_closes += 1
            level.last_reaction = reaction
            level.last_reaction_bar = i

    def _cleanup(self, current_bar: int) -> None:
        """Remove old or invalid levels to keep the registry manageable."""
        to_remove = []
        for lid, level in self.levels.items():
            if level.invalidated:
                to_remove.append(lid)
            elif level.lifecycle == LifecycleState.INVALID:
                to_remove.append(lid)
            elif current_bar - level.formed_bar > self.max_age_bars:
                to_remove.append(lid)
        for lid in to_remove:
            del self.levels[lid]

        # Trim to max_levels by quality (keep highest quality)
        if len(self.levels) > self.max_levels:
            # R10 (Sep 28): bounded staircase micro-swings are EXEMPT from the
            # quality-trim. They self-manage via their own 12-cap + lifecycle
            # in _attach_staircase_swings; the trim's 0.55-vs-flip-flood
            # ranking killed each one the bar after attach (sep18 probe: 4
            # ever attached, 0 alive at every decision bar). Only
            # non-staircase levels compete for the 200 slots — the registry
            # may overshoot by at most 12, no flood possible. Legacy
            # behavior is byte-identical when no staircase levels exist.
            _protected = {lid for lid, kl in self.levels.items()
                          if getattr(kl, "origin", "") == "staircase"}
            sorted_levels = sorted(
                (kl for kl in self.levels.values()
                 if kl.level_id not in _protected),
                key=lambda kl: (kl.quality, -kl.formed_bar),
                reverse=True,
            )
            keep = ({kl.level_id for kl in sorted_levels[:self.max_levels]}
                    | _protected)
            self.levels = {lid: kl for lid, kl in self.levels.items() if lid in keep}

        # Trim interactions
        if len(self.interactions) > 500:
            self.interactions = self.interactions[-500:]

    # ─── QUERY METHODS ──────────────────────────────────────────────────

    def nearest_levels(self, price: float, direction: str, atr: float,
                       max_dist_atr: float = 3.0,
                       min_quality: float = 0.3) -> List[KeyLevel]:
        """Return active levels near `price`, sorted by distance.

        For LONG: levels below price (support) are most relevant.
        For SHORT: levels above price (resistance) are most relevant.
        """
        candidates = []
        for level in self.levels.values():
            if level.invalidated:
                continue
            if level.lifecycle in (LifecycleState.INVALID, LifecycleState.BROKEN):
                continue
            if level.quality < min_quality:
                continue

            dist = level.distance_to(price)
            if dist > max_dist_atr * atr:
                continue

            # Direction relevance
            if direction == "LONG" and not level.is_below(price):
                continue
            if direction == "SHORT" and not level.is_above(price):
                continue

            candidates.append(level)

        candidates.sort(key=lambda kl: kl.distance_to(price))
        return candidates

    # ─── CHOCH CONFLUENCE QUERIES (course upgrade, Sep 26) ──────────────

    def tag_extreme_decisional(self, df: pd.DataFrame, i: int, atr: float,
                               direction: str,
                               stack_atr_mult: float = None) -> dict:
        """CHOCH CONFLUENCE SIGNAL 3 (course upgrade S8/S9, Sep 26):
        tag same-type zone STACKS along ONE leg as EXTREME vs DECISIONAL.

        S8: one impulsive leg through TWO successive zones leaves a bigger
        inefficiency and a genuinely stronger zone at the leg's true origin.
        S9: the mid-leg zone (Decisional) with resting liquidity beyond it
        is likely to be RUN THROUGH on the way to the Extreme — do not treat
        both equally; the Decisional only earns confidence back with its OWN
        genuine sweep (checked by the caller via the approach-sweep signal).

        Relative/ordinal comparison WITHIN one leg — no absolute thresholds.
        Also tags the registry levels in place (metadata only; consumers
        weight, never block) and returns the summary for the confluence read:

            {stacked: int, role: "EXTREME"|"DECISIONAL"|"",
             leg_broke_two: bool, decisional_liquidity: bool}
        """
        out = dict(stacked=0, role="", leg_broke_two=False,
                   decisional_liquidity=False)
        if df is None or i < 4 or atr <= 0:
            return out
        try:
            if stack_atr_mult is None:
                from .config import CHOCH_STACK_ATR as _S
                stack_atr_mult = _S
            hi = self._col(df, "high")
            lo = self._col(df, "low")

            # The triggering leg: walk back from bar i in the leg's own
            # direction (sweep_detector.trace_leg semantics, reused).
            leg_dir = "bull" if direction == "LONG" else "bear"
            from .sweep_detector import trace_leg as _trace
            leg_start = _trace(hi, lo, self._col(df, "close"),
                               self._col(df, "open"), i, leg_dir)
            if i - leg_start < 1:
                return out
            if direction == "LONG":
                leg_ext = float(lo[leg_start:i + 1].min())
                leg_origin_ext = float(hi[leg_start:i + 1].max())
            else:
                leg_ext = float(hi[leg_start:i + 1].max())
                leg_origin_ext = float(lo[leg_start:i + 1].min())

            # Same-type zone stack along this leg: levels whose zone band the
            # leg crossed, grouped by type, within stack radius of each other.
            stack_dist = stack_atr_mult * atr
            by_type: Dict[str, list] = {}
            for lv in self.levels.values():
                if lv.invalidated or lv.lifecycle in (LifecycleState.INVALID,):
                    continue
                if lv.formed_bar > i:   # strict no-lookahead: only levels
                    continue            # that existed at bar i participate
                zt = lv.zone_top if lv.zone_top is not None else lv.price + 0.05 * atr
                zb = lv.zone_bot if lv.zone_bot is not None else lv.price - 0.05 * atr
                if direction == "LONG":
                    # a down-leg crossed zones whose band spans the leg range
                    if not (zb >= leg_ext - stack_dist and zt <= leg_origin_ext + stack_dist):
                        continue
                else:
                    if not (zt <= leg_ext + stack_dist and zb >= leg_origin_ext - stack_dist):
                        continue
                by_type.setdefault(lv.level_type.value, []).append(lv)

            best_type, best_n = "", 0
            for t, lst in by_type.items():
                if len(lst) > best_n:
                    best_type, best_n = t, len(lst)
            if best_n < 2:
                return out

            # Ordinal comparison along the leg: for a LONG reversal the leg
            # ORIGIN is the high side → the HIGHEST zone is Extreme; for a
            # SHORT reversal the LOWEST is Extreme.
            lst = sorted(by_type[best_type],
                         key=lambda l: l.price, reverse=(direction == "LONG"))
            extreme, decisional = lst[0], lst[1]
            extreme.stack_role = "EXTREME"
            extreme.stack_leg_key = f"{best_type}_{direction}_{i}"
            decisional.stack_role = "DECISIONAL"
            decisional.stack_leg_key = extreme.stack_leg_key
            out["stacked"] = best_n
            out["leg_broke_two"] = True
            out["extreme_price"] = extreme.price
            out["decisional_price"] = decisional.price

            # S9 warning: resting liquidity BEYOND the Decisional (between it
            # and the Extreme) — equal highs/lows pool detected in the leg
            # window sitting on the far side of the Decisional zone.
            if direction == "LONG":
                band_lo, band_hi = decisional.price, extreme.price
                pool_col, pool_dir = "eqh_pool", None
            else:
                band_lo, band_hi = extreme.price, decisional.price
                pool_col, pool_dir = "eql_pool", None
            wstart = max(0, leg_start)
            if pool_col in df.columns:
                seg = df[pool_col].iloc[wstart:i + 1]
                if bool(seg.any()):
                    out["decisional_liquidity"] = True
            return out
        except Exception:
            return out

    def htf_zone_origin_score(self, df: pd.DataFrame, i: int, atr: float,
                              direction: str,
                              origin_price: float = None,
                              origin_radius_atr: float = None) -> dict:
        """CHOCH CONFLUENCE SIGNAL 1 (course upgrade S1-S5, Sep 26): HTF
        mitigation-origin — did the triggering leg START from inside a real,
        unmitigated higher-timeframe-weighted zone?

        Valid ChoCH: the leg that produced the structure break ORIGINATES in
        an unmitigated HTF zone (reversal begins INSIDE the zone, S3).
        Fake ChoCH (S4): the leg starts at a minor, already-mitigated level —
        the break is inducement, priced as the higher-risk case, never blocked.

        Continuous 0-1: unmitigated x HTF-weight x band-membership of the
        leg's own origin point (relative ATR radius — no fixed dollars).
        """
        out = dict(score=0.0, zone_tf="", zone_type="", mitigated=None)
        if df is None or i < 4 or atr <= 0:
            return out
        try:
            if origin_radius_atr is None:
                from .config import CHOCH_ORIGIN_ZONE_ATR as _R
                origin_radius_atr = _R
            if origin_price is None:
                # leg origin fallback: recent extreme on the origin side
                hi = self._col(df, "high")
                lo = self._col(df, "low")
                win = min(len(df), 48)
                origin_price = (float(np.max(hi[i - win + 1:i + 1]))
                                if direction == "SHORT" else
                                float(np.min(lo[i - win + 1:i + 1])))
            best, best_tf, best_type, best_mit = 0.0, "", "", None
            for lv in self.levels.values():
                if lv.invalidated or lv.lifecycle == LifecycleState.INVALID:
                    continue
                if lv.formed_bar > i:   # strict no-lookahead: the origin zone
                    continue            # must have existed before the leg ran
                zt = lv.zone_top if lv.zone_top is not None else lv.price + 0.05 * atr
                zb = lv.zone_bot if lv.zone_bot is not None else lv.price - 0.05 * atr
                # membership of the leg ORIGIN in the zone band (ATR radius)
                band = max(zt, zb)
                floor = min(zt, zb)
                if origin_price > band + origin_radius_atr * atr \
                        or origin_price < floor - origin_radius_atr * atr:
                    continue
                # mitigation state: FRESH/TESTED/REACTED = unmitigated weight;
                # MITIGATED/FLIPPED/BROKEN = spent
                mit = lv.lifecycle in (LifecycleState.MITIGATED,
                                       LifecycleState.FLIPPED,
                                       LifecycleState.BROKEN)
                # direction sanity: for a SHORT reversal the leg starts from a
                # SUPPLY-side zone (price was pushed UP into it) and vice versa
                if direction == "SHORT" and lv.price < origin_price - 2.0 * atr:
                    continue
                if direction == "LONG" and lv.price > origin_price + 2.0 * atr:
                    continue
                unmit = 0.0 if mit else 1.0
                tf_w = {"4H": 1.0, "1H": 0.85, "15M": 0.45, "5M": 0.2}.get(
                    lv.source_tf, 0.3)
                # depth inside band: relative position, continuous
                depth = 1.0 if floor <= origin_price <= band else \
                    max(0.0, 1.0 - (min(abs(origin_price - band),
                                        abs(origin_price - floor)))
                        / max(origin_radius_atr * atr, 1e-9))
                s = float(np.clip(0.5 * unmit + 0.3 * tf_w + 0.2 * depth, 0.0, 1.0))
                # already-mitigated zone touched = the S4 tell, capped low
                if mit:
                    s = min(s, 0.25)
                if s > best:
                    best, best_tf, best_type, best_mit = s, lv.source_tf, lv.level_type.value, mit
            return dict(score=round(best, 3), zone_tf=best_tf,
                        zone_type=best_type, mitigated=best_mit)
        except Exception:
            return out

    def nearest_support(self, price: float, atr: float,
                        max_dist_atr: float = 3.0) -> Optional[KeyLevel]:
        """Return the nearest active support level below price."""
        candidates = []
        for level in self.levels.values():
            if level.invalidated:
                continue
            if level.lifecycle in (LifecycleState.INVALID, LifecycleState.BROKEN):
                continue
            if not level.is_below(price):
                continue
            dist = level.distance_to(price)
            if dist > max_dist_atr * atr:
                continue
            candidates.append(level)
        candidates.sort(key=lambda kl: kl.distance_to(price))
        return candidates[0] if candidates else None

    def nearest_resistance(self, price: float, atr: float,
                           max_dist_atr: float = 3.0) -> Optional[KeyLevel]:
        """Return the nearest active resistance level above price."""
        candidates = []
        for level in self.levels.values():
            if level.invalidated:
                continue
            if level.lifecycle in (LifecycleState.INVALID, LifecycleState.BROKEN):
                continue
            if not level.is_above(price):
                continue
            dist = level.distance_to(price)
            if dist > max_dist_atr * atr:
                continue
            candidates.append(level)
        candidates.sort(key=lambda kl: kl.distance_to(price))
        return candidates[0] if candidates else None

    def levels_in_zone(self, zone_lo: float, zone_hi: float,
                       min_quality: float = 0.3) -> List[KeyLevel]:
        """Return all active levels within a price zone."""
        candidates = []
        for level in self.levels.values():
            if level.invalidated:
                continue
            if level.lifecycle in (LifecycleState.INVALID, LifecycleState.BROKEN):
                continue
            if level.quality < min_quality:
                continue
            if zone_lo <= level.price <= zone_hi:
                candidates.append(level)
        return candidates

    def get_fresh_levels(self, price: float, direction: str,
                         atr: float) -> List[KeyLevel]:
        """Return fresh/untested levels near price (highest probability)."""
        candidates = []
        for level in self.levels.values():
            if level.invalidated:
                continue
            if level.lifecycle not in (LifecycleState.FRESH, LifecycleState.APPROACHING):
                continue
            dist = level.distance_to(price)
            if dist > 2.0 * atr:
                continue
            if direction == "LONG" and not level.is_below(price):
                continue
            if direction == "SHORT" and not level.is_above(price):
                continue
            candidates.append(level)
        candidates.sort(key=lambda kl: (-kl.quality, kl.distance_to(price)))
        return candidates

    # ─── REACTION CLASSIFIER ────────────────────────────────────────────

    def classify_reaction(self, df: pd.DataFrame, i: int,
                          level: KeyLevel, atr: float) -> ReactionType:
        """Classify how price interacted with a level at bar i.

        Returns the reaction type and updates the level's state.
        """
        if i < 0 or i >= len(df):
            return ReactionType.REJECT

        hi = float(df["high"].iloc[i])
        lo = float(df["low"].iloc[i])
        cl = float(df["close"].iloc[i])
        op = float(df["open"].iloc[i])

        price = level.price
        zone_top = level.zone_top if level.zone_top is not None else price + 0.05 * atr
        zone_bot = level.zone_bot if level.zone_bot is not None else price - 0.05 * atr

        wick_touched = (lo <= zone_top and hi >= zone_bot)
        if not wick_touched:
            return ReactionType.REJECT  # no interaction

        body = abs(cl - op)
        body_atr = body / max(atr, 1e-9)

        # DISPLACE: strong directional move away from level
        if body_atr > 1.5:
            return ReactionType.DISPLACE

        # BREAK: body closed through the level
        if cl < zone_bot or cl > zone_top:
            # Check if it's a reclaim (broke through then came back)
            if (cl < zone_bot and hi > zone_bot) or (cl > zone_top and lo < zone_top):
                return ReactionType.RECLAIM
            return ReactionType.BREAK

        # SWEEP: wick through level, close back inside
        if (lo < zone_bot and cl > price) or (hi > zone_top and cl < price):
            return ReactionType.SWEEP

        # ACCEPT: price closed beyond the level (body close)
        if cl > zone_top and level.direction != "SHORT":
            return ReactionType.ACCEPT
        if cl < zone_bot and level.direction != "LONG":
            return ReactionType.ACCEPT

        # FAIL: level failed to hold (OB/FVG that price traded through)
        if level.level_type in (LevelType.OB, LevelType.FVG, LevelType.BREAKER):
            if (level.direction == "LONG" and cl < zone_bot) or \
               (level.direction == "SHORT" and cl > zone_top):
                return ReactionType.FAIL

        # REJECT: wick touched, close back (default for touches)
        return ReactionType.REJECT

    # ─── NARRATIVE BUILDER ──────────────────────────────────────────────

    def build_narrative(self, price: float, direction: str, atr: float,
                        htf_context: str = "") -> NarrativeChain:
        """Build a complete narrative chain from level interactions.

        Level → approach → interaction → reaction → structure → next objective
        """
        # Find the most relevant level
        if direction == "LONG":
            level = self.nearest_support(price, atr, max_dist_atr=2.0)
        else:
            level = self.nearest_resistance(price, atr, max_dist_atr=2.0)

        if level is None:
            return NarrativeChain(level=None, confidence=0.0)

        # Approach quality: how clean was the approach to this level?
        approach_quality = self._assess_approach(level, price, atr)

        # Interaction type: what happened at the level?
        interaction_type = level.last_reaction or ReactionType.REJECT

        # Reaction quality: strength of the reaction
        reaction_quality = self._assess_reaction_quality(level, atr)

        # Structure context: what market structure is this level in?
        structure_context = self._assess_structure_context(level, direction)

        # Next objective: where should price go after the reaction?
        next_obj, obj_source = self._find_next_objective(level, direction, price, atr)

        # Execution hint
        exec_hint = self._suggest_execution(level, interaction_type, reaction_quality)

        # Confidence
        confidence = self._compute_narrative_confidence(
            level, approach_quality, interaction_type, reaction_quality,
            structure_context, direction, htf_context
        )

        return NarrativeChain(
            level=level,
            approach_quality=approach_quality,
            interaction_type=interaction_type,
            reaction_quality=reaction_quality,
            structure_context=structure_context,
            next_objective=next_obj,
            objective_source=obj_source,
            execution_hint=exec_hint,
            confidence=confidence,
        )

    def _assess_approach(self, level: KeyLevel, price: float, atr: float) -> float:
        """Assess how cleanly price approached the level (0-1)."""
        dist = level.distance_to(price)
        dist_atr = dist / max(atr, 1e-9)

        # Fresh levels with clean approach = high quality
        quality = level.quality

        # Freshness bonus
        if level.lifecycle == LifecycleState.FRESH:
            quality += 0.2
        elif level.lifecycle == LifecycleState.APPROACHING:
            quality += 0.1

        # Distance penalty: closer = better for entry
        if dist_atr < 0.3:
            quality += 0.1
        elif dist_atr > 1.5:
            quality -= 0.1

        # Test count penalty: too many tests = weak
        if level.tests >= 4:
            quality -= 0.2
        elif level.tests >= 2:
            quality -= 0.05

        return float(np.clip(quality, 0.0, 1.0))

    def _assess_reaction_quality(self, level: KeyLevel, atr: float) -> float:
        """Assess the strength of the reaction at the level (0-1)."""
        if level.last_reaction is None:
            return 0.3

        reaction_scores = {
            ReactionType.REJECT: 0.7,
            ReactionType.SWEEP: 0.85,     # sweep = high quality (manipulation done)
            ReactionType.RECLAIM: 0.8,
            ReactionType.DISPLACE: 0.9,   # strong displacement = confirmed
            ReactionType.ACCEPT: 0.5,     # accept = level broken, new role
            ReactionType.BREAK: 0.4,      # break = level failed
            ReactionType.FAIL: 0.2,       # fail = level useless
        }

        base = reaction_scores.get(level.last_reaction, 0.3)

        # Recency bonus: recent reactions are more relevant
        if level.last_reaction_bar > 0:
            age = level.formed_bar - level.last_reaction_bar  # negative = recent
            if abs(age) < 5:
                base += 0.1

        return float(np.clip(base, 0.0, 1.0))

    def _assess_structure_context(self, level: KeyLevel, direction: str) -> str:
        """Describe what structure the level sits in."""
        parts = []

        # Level type context
        type_names = {
            LevelType.A_SHAPE: "A-shape resistance",
            LevelType.V_SHAPE: "V-shape support",
            LevelType.OC: "OC gap",
            LevelType.SBR: "broken support (now resistance)",
            LevelType.RBS: "broken resistance (now support)",
            LevelType.QMR: "QMR reversal level",
            LevelType.PDH: "prior day high",
            LevelType.PDL: "prior day low",
            LevelType.SESSION_HIGH: "session high",
            LevelType.SESSION_LOW: "session low",
            LevelType.EQH: "equal highs (liquidity pool)",
            LevelType.EQL: "equal lows (liquidity pool)",
            LevelType.OB: "order block",
            LevelType.FVG: "fair value gap",
            LevelType.BREAKER: "breaker block",
            LevelType.SWING_HIGH: "swing high",
            LevelType.SWING_LOW: "swing low",
            LevelType.HTF_OPEN: "4H open",
        }
        parts.append(type_names.get(level.level_type, str(level.level_type.value)))

        # Lifecycle context
        if level.lifecycle == LifecycleState.FRESH:
            parts.append("fresh/untested")
        elif level.lifecycle == LifecycleState.REACTED:
            parts.append("rejected")
        elif level.lifecycle == LifecycleState.MITIGATED:
            parts.append("mitigated")
        elif level.lifecycle == LifecycleState.BROKEN:
            parts.append("broken")

        # Freshness
        if level.freshness > 0.8:
            parts.append("high freshness")
        elif level.freshness < 0.3:
            parts.append("low freshness (tested)")

        return " | ".join(parts)

    def _find_next_objective(self, level: KeyLevel, direction: str,
                             price: float, atr: float) -> tuple:
        """Find the next objective/target after a reaction at this level."""
        # Look for the next level in the trade direction
        if direction == "LONG":
            # Target = next resistance above
            res = self.nearest_resistance(price, atr, max_dist_atr=5.0)
            if res and res.price > price + 0.3 * atr:
                return res.price, f"next_{res.level_type.value}"
        else:
            # Target = next support below
            sup = self.nearest_support(price, atr, max_dist_atr=5.0)
            if sup and sup.price < price - 0.3 * atr:
                return sup.price, f"next_{sup.level_type.value}"

        return None, ""

    def _suggest_execution(self, level: KeyLevel,
                           reaction: ReactionType,
                           reaction_quality: float) -> ExecutionType:
        """Suggest the best execution method based on level + reaction."""
        # CRT Playbook execution rules:
        # - Fresh level + sweep/reject → LIMIT at the level
        # - Fresh level + break → MARKET (follow-through)
        # - Tested level + reject → STOP (retest entry)
        # - OB/FVG + sweep → CRT_SNIPER
        # - Default → MARKET

        if level.level_type in (LevelType.OB, LevelType.FVG) \
           and reaction in (ReactionType.SWEEP, ReactionType.REJECT):
            return ExecutionType.CRT_SNIPER

        if level.level_type in (LevelType.A_SHAPE, LevelType.V_SHAPE,
                                LevelType.SBR, LevelType.RBS, LevelType.QMR):
            if reaction == ReactionType.SWEEP and level.freshness > 0.5:
                return ExecutionType.CRT_STANDARD
            if reaction == ReactionType.REJECT and level.freshness > 0.3:
                return ExecutionType.LIMIT

        if reaction == ReactionType.BREAK:
            return ExecutionType.MARKET

        if reaction == ReactionType.DISPLACE:
            return ExecutionType.MARKET

        if level.lifecycle == LifecycleState.FRESH and reaction_quality > 0.6:
            return ExecutionType.LIMIT

        return ExecutionType.MARKET

    def _compute_narrative_confidence(self, level: KeyLevel,
                                      approach_quality: float,
                                      interaction: ReactionType,
                                      reaction_quality: float,
                                      structure_ctx: str,
                                      direction: str,
                                      htf_context: str) -> float:
        """Compute overall narrative confidence (0-1)."""
        score = 0.0

        # Level quality
        score += 0.25 * level.quality

        # Approach quality
        score += 0.15 * approach_quality

        # Reaction quality
        score += 0.20 * reaction_quality

        # Freshness
        score += 0.15 * level.freshness

        # Confluence: level type matters
        high_quality_types = {LevelType.QMR, LevelType.SBR, LevelType.RBS,
                              LevelType.OB, LevelType.FVG, LevelType.EQH, LevelType.EQL}
        if level.level_type in high_quality_types:
            score += 0.10

        # Reaction type bonus
        if interaction in (ReactionType.SWEEP, ReactionType.REJECT,
                           ReactionType.RECLAIM):
            score += 0.10
        elif interaction in (ReactionType.BREAK, ReactionType.FAIL):
            score -= 0.10

        # HTF alignment bonus
        if htf_context and direction.upper() in htf_context.upper():
            score += 0.05

        return float(np.clip(score, 0.0, 1.0))

    # ─── EXECUTION SELECTOR ─────────────────────────────────────────────

    def select_execution(self, narrative: NarrativeChain,
                         current_price: float, atr: float) -> dict:
        """Select the execution method and build trade parameters.

        Returns dict with:
          execution_type: ExecutionType
          entry_price: float
          sl: float
          tp: float
          confidence: float
          reason: str
        """
        if narrative.level is None:
            return {"execution_type": ExecutionType.MARKET,
                    "entry_price": current_price,
                    "stop_loss": current_price - 0.5 * atr if atr > 0 else current_price - 1.0,
                    "take_profit": None,
                    "rr": 0.0,
                    "confidence": 0.0,
                    "level_type": None,
                    "level_quality": 0.0,
                    "lifecycle": None,
                    "reaction": None,
                    "narrative": "",
                    "next_objective": None,
                    "objective_source": "",
                    "reason": "no level found"}

        level = narrative.level
        exec_type = narrative.execution_hint or ExecutionType.MARKET

        # Build SL/TP based on execution type
        if exec_type == ExecutionType.CRT_SNIPER:
            # CRT Sniper: LIMIT at the OB/FVG zone, SL beyond the zone
            entry = level.price
            if level.zone_top is not None and level.zone_bot is not None:
                if level.direction == "LONG":
                    sl = level.zone_bot - 0.15 * atr
                else:
                    sl = level.zone_top + 0.15 * atr
            else:
                sl = (entry - 0.5 * atr) if level.direction == "LONG" else (entry + 0.5 * atr)

            # TP = next objective or 2x risk
            tp = narrative.next_objective
            if tp is None or not np.isfinite(tp):
                risk = abs(entry - sl)
                tp = (entry + 2.0 * risk) if level.direction == "LONG" else (entry - 2.0 * risk)

        elif exec_type == ExecutionType.CRT_STANDARD:
            # CRT Standard: LIMIT at the level, SL beyond the wick
            entry = level.price
            sl = (entry - 0.5 * atr) if level.direction == "LONG" else (entry + 0.5 * atr)
            tp = narrative.next_objective
            if tp is None or not np.isfinite(tp):
                risk = abs(entry - sl)
                tp = (entry + 2.0 * risk) if level.direction == "LONG" else (entry - 2.0 * risk)

        elif exec_type == ExecutionType.LIMIT:
            # LIMIT at the level
            entry = level.price
            sl = (entry - 0.5 * atr) if level.direction == "LONG" else (entry + 0.5 * atr)
            tp = narrative.next_objective
            if tp is None or not np.isfinite(tp):
                risk = abs(entry - sl)
                tp = (entry + 1.5 * risk) if level.direction == "LONG" else (entry - 1.5 * risk)

        elif exec_type == ExecutionType.STOP:
            # STOP entry (retest confirmation)
            if level.direction == "LONG":
                entry = level.price + 0.10 * atr  # buy stop above
                sl = level.zone_bot - 0.15 * atr if level.zone_bot else entry - 0.5 * atr
            else:
                entry = level.price - 0.10 * atr  # sell stop below
                sl = level.zone_top + 0.15 * atr if level.zone_top else entry + 0.5 * atr
            tp = narrative.next_objective
            if tp is None or not np.isfinite(tp):
                risk = abs(entry - sl)
                tp = (entry + 2.0 * risk) if level.direction == "LONG" else (entry - 2.0 * risk)

        else:  # MARKET
            entry = current_price
            sl = (entry - 0.5 * atr) if level.direction == "LONG" else (entry + 0.5 * atr)
            tp = narrative.next_objective
            if tp is None or not np.isfinite(tp):
                risk = abs(entry - sl)
                tp = (entry + 1.5 * risk) if level.direction == "LONG" else (entry - 1.5 * risk)

        # Compute RR
        risk = abs(entry - sl)
        reward = abs(tp - entry) if np.isfinite(tp) else 0.0
        rr = reward / max(risk, 1e-9)

        return {
            "execution_type": exec_type,
            "entry_price": float(entry),
            "stop_loss": float(sl),
            "take_profit": float(tp) if np.isfinite(tp) else None,
            "rr": round(rr, 3),
            "confidence": narrative.confidence,
            "level_type": level.level_type.value,
            "level_quality": level.quality,
            "lifecycle": level.lifecycle.value,
            "reaction": narrative.interaction_type.value if narrative.interaction_type else None,
            "narrative": narrative.structure_context,
            "next_objective": narrative.next_objective,
            "objective_source": narrative.objective_source,
        }

    # ─── EXPORT / DIAGNOSTICS ───────────────────────────────────────────

    def export_snapshot(self, current_bar: int) -> dict:
        """Export a snapshot of the registry for diagnostics."""
        active = [kl for kl in self.levels.values()
                  if not kl.invalidated
                  and kl.lifecycle != LifecycleState.INVALID]
        return {
            "bar": current_bar,
            "total_levels": len(self.levels),
            "active_levels": len(active),
            "levels_by_type": {},
            "levels_by_lifecycle": {},
            "levels_by_tf": {},
            "recent_interactions": len(self.interactions),
            "top_levels": [kl.to_dict() for kl in sorted(
                active, key=lambda x: x.quality, reverse=True
            )[:20]],
        }

    def get_level_count_by_type(self) -> dict:
        """Count levels by type."""
        counts = {}
        for kl in self.levels.values():
            if not kl.invalidated:
                t = kl.level_type.value
                counts[t] = counts.get(t, 0) + 1
        return counts

    def get_level_count_by_lifecycle(self) -> dict:
        """Count levels by lifecycle state."""
        counts = {}
        for kl in self.levels.values():
            if not kl.invalidated:
                s = kl.lifecycle.value
                counts[s] = counts.get(s, 0) + 1
        return counts
