"""
behavior.py — Layer 2: Independent behavior scoring engines.

Each engine analyzes a specific market behavior and returns:
  - A LONG score (0.0 to 1.0): probability this behavior favors going long
  - A SHORT score (0.0 to 1.0): probability this behavior favors going short

These scores are computed for EVERY bar, across multi-bar windows.
The engines do NOT make trade decisions — they only describe evidence.

Philosophy:
  "Candle patterns are surface expressions of deeper market behavior.
   Detect the behavior, not the pattern."

Behaviors detected:
  1. RejectionEngine     — price tried to move one way and failed
  2. AcceptanceEngine    — price held above/below a level and continued
  3. MomentumEngine      — who is in directional control right now
  4. ExhaustionEngine    — the current move is losing strength
  5. CompressionEngine   — the market is coiling / tightening
  6. ExpansionEngine     — the market is breaking free with displacement
  7. TimingEngine        — session quality for this bar
"""

import numpy as np
import pandas as pd
from .config import BEHAVIOR as CFG
from . import utils as U
try:
    from . import candle_library as CLIB   # full adaptive library (Amendment)
except Exception:
    CLIB = None


# ─── BASE ENGINE ─────────────────────────────────────────────────────────────

class BehaviorResult:
    """Container for behavior engine output at a single bar."""
    __slots__ = ["long_score", "short_score", "evidence", "label"]

    def __init__(self, long_score: float, short_score: float,
                 evidence: dict = None, label: str = ""):
        self.long_score  = float(np.clip(long_score,  0.0, 1.0))
        self.short_score = float(np.clip(short_score, 0.0, 1.0))
        self.evidence    = evidence or {}
        self.label       = label

    def to_dict(self) -> dict:
        return dict(long=self.long_score, short=self.short_score,
                    label=self.label, **self.evidence)


# ─── 1. REJECTION ENGINE ─────────────────────────────────────────────────────

class RejectionEngine:
    """
    Measures whether price tried to move in a direction but failed and reversed.

    Bullish rejection (long signal):
      - Price dipped lower but closed well above the low
      - Significant lower wick relative to body and range
      - Close above midpoint of the bar

    Bearish rejection (short signal):
      - Price pushed higher but closed near the low
      - Significant upper wick relative to body and range
      - Close below midpoint of the bar

    Multi-bar: several consecutive rejection bars reinforce the signal.
    ATR-normalized so it works across all volatility regimes.
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 1:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        # Immediate bar rejection features
        close_pos = g("close_pos", 0.5)    # 0=at low, 1=at high
        l_wick    = g("lower_wick_body", 0.0)  # lower wick / body
        u_wick    = g("upper_wick_body", 0.0)  # upper wick / body
        l_wick_r  = g("lower_wick_range", 0.0) # lower wick / range
        u_wick_r  = g("upper_wick_range", 0.0) # upper wick / range
        body_r    = g("body_ratio", 0.5)
        cdir      = g("candle_dir", 0.0)
        l_wick_atr= g("lower_wick_atr", 0.0)
        u_wick_atr= g("upper_wick_atr", 0.0)
        lw_pct    = g("lower_wick_pct", 0.5)
        uw_pct    = g("upper_wick_pct", 0.5)

        # Multi-bar: rolling close position and direction
        avg_close_5  = g("avg_close_pos_5",  0.5)
        avg_close_10 = g("avg_close_pos_10", 0.5)
        net_dir_5    = g("net_dir_5",  0.0)   # +1=all bull, -1=all bear

        # ── BULLISH REJECTION SCORE ───────────────────────────────────────────
        # Components (each 0-1):
        # 1. Lower wick magnitude (ATR-percentile normalized)
        bull_wick  = lw_pct   # large lower wick relative to history

        # 2. Close above midpoint (high close_pos = rejection confirmed)
        bull_close = U.sigmoid_score(close_pos, center=0.50, steepness=8)

        # 3. Wick-to-body ratio (tail is larger than body)
        bull_ratio = U.sigmoid_score(l_wick, center=CFG["rejection_wick_pct_threshold"], steepness=6)

        # 4. Multi-bar: prior bars also showing bullish tendency
        bull_multi = U.sigmoid_score(avg_close_5, center=0.50, steepness=6)

        # 5. Wick percentage of range (captures both large and small ATR environments)
        bull_wick_r = U.sigmoid_score(l_wick_r, center=0.30, steepness=8)

        # Weighted combination
        bull_score = (
            0.30 * bull_wick   +
            0.25 * bull_close  +
            0.20 * bull_ratio  +
            0.15 * bull_wick_r +
            0.10 * bull_multi
        )

        # ── BEARISH REJECTION SCORE ───────────────────────────────────────────
        bear_wick  = uw_pct
        bear_close = U.sigmoid_score(1.0 - close_pos, center=0.50, steepness=8)
        bear_ratio = U.sigmoid_score(u_wick, center=CFG["rejection_wick_pct_threshold"], steepness=6)
        bear_multi = U.sigmoid_score(1.0 - avg_close_5, center=0.50, steepness=6)
        bear_wick_r= U.sigmoid_score(u_wick_r, center=0.30, steepness=8)

        bear_score = (
            0.30 * bear_wick   +
            0.25 * bear_close  +
            0.20 * bear_ratio  +
            0.15 * bear_wick_r +
            0.10 * bear_multi
        )

        # Suppress weak signals (low wick = no rejection)
        if l_wick_atr < 0.10:
            bull_score *= 0.3
        if u_wick_atr < 0.10:
            bear_score *= 0.3

        # Label for narrative
        if bull_score > 0.65:
            label = "STRONG_BULLISH_REJECTION"
        elif bull_score > bear_score and bull_score > 0.45:
            label = "BULLISH_REJECTION"
        elif bear_score > 0.65:
            label = "STRONG_BEARISH_REJECTION"
        elif bear_score > bull_score and bear_score > 0.45:
            label = "BEARISH_REJECTION"
        else:
            label = "NEUTRAL"

        return BehaviorResult(
            long_score=bull_score, short_score=bear_score,
            evidence=dict(lower_wick_pct=lw_pct, upper_wick_pct=uw_pct,
                          close_pos=close_pos, body_ratio=body_r),
            label=label
        )


# ─── 2. ACCEPTANCE ENGINE ─────────────────────────────────────────────────────

class AcceptanceEngine:
    """
    Measures whether price is ACCEPTING a position (holding above/below a level).

    Bullish acceptance:
      - Price consistently closing near the top of recent range
      - Full-bodied bullish candles (buyers in control)
      - Multiple bars closing above a recently broken level

    Bearish acceptance:
      - Price consistently closing near the bottom of recent range
      - Full-bodied bearish candles
      - Multiple bars closing below a recently broken level
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 5:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        body_r      = g("body_ratio", 0.5)
        close_pos   = g("close_pos",  0.5)
        body_atr    = g("body_atr",   0.0)
        cdir        = g("candle_dir", 0.0)
        avg_close_5 = g("avg_close_pos_5", 0.5)
        avg_close_10= g("avg_close_pos_10", 0.5)
        net_dir_5   = g("net_dir_5",  0.0)
        net_dir_10  = g("net_dir_10", 0.0)
        avg_body_5  = g("avg_body_atr_5", 0.0)

        # Minimum body size filter
        has_body = float(body_atr > CFG["acceptance_min_body_atr"])

        # ── BULLISH ACCEPTANCE ────────────────────────────────────────────────
        # 1. Current bar: bullish body closing near top
        bull_bar   = float(cdir > 0) * U.sigmoid_score(close_pos, 0.60, 6) * has_body
        # 2. Consistent high closes over 5 bars
        bull_cons  = U.sigmoid_score(avg_close_5, 0.60, 8)
        # 3. Net direction over 5 bars (mostly bullish)
        bull_dir   = U.sigmoid_score(net_dir_5, 0.30, 4)
        # 4. Full bodies = clean acceptance (no rejection wicks)
        bull_body  = U.sigmoid_score(body_r, 0.55, 6)
        # 5. Recent average body size — acceptance needs substance
        bull_subst = U.sigmoid_score(avg_body_5, 0.3, 8)

        bull_score = (
            0.25 * bull_bar   +
            0.30 * bull_cons  +
            0.20 * bull_dir   +
            0.15 * bull_body  +
            0.10 * bull_subst
        )

        # ── BEARISH ACCEPTANCE ────────────────────────────────────────────────
        bear_bar   = float(cdir < 0) * U.sigmoid_score(1.0 - close_pos, 0.60, 6) * has_body
        bear_cons  = U.sigmoid_score(1.0 - avg_close_5, 0.60, 8)
        bear_dir   = U.sigmoid_score(-net_dir_5, 0.30, 4)
        bear_body  = U.sigmoid_score(body_r, 0.55, 6)
        bear_subst = U.sigmoid_score(avg_body_5, 0.3, 8)

        bear_score = (
            0.25 * bear_bar   +
            0.30 * bear_cons  +
            0.20 * bear_dir   +
            0.15 * bear_body  +
            0.10 * bear_subst
        )

        label = (
            "BULLISH_ACCEPTANCE" if bull_score > bear_score and bull_score > 0.5 else
            "BEARISH_ACCEPTANCE" if bear_score > bull_score and bear_score > 0.5 else
            "NEUTRAL"
        )

        return BehaviorResult(
            long_score=bull_score, short_score=bear_score,
            evidence=dict(body_ratio=body_r, close_pos=close_pos,
                          net_dir_5=net_dir_5, avg_close_5=avg_close_5),
            label=label
        )


# ─── 3. MOMENTUM ENGINE ───────────────────────────────────────────────────────

class MomentumEngine:
    """
    Measures who is in directional control.

    Strong bullish momentum:
      - Linear regression slope strongly positive
      - Consecutive bullish bodies
      - Price ROC increasing

    Strong bearish momentum:
      - LR slope strongly negative
      - Consecutive bearish bodies
      - Price ROC decreasing
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 5:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        lr_long   = g("lr_align_long",  0.5)
        lr_short  = g("lr_align_short", 0.5)
        lr_z      = g("lr_slope_z",     0.0)
        price_z   = g("price_z",        0.0)
        net_dir_5 = g("net_dir_5",      0.0)
        net_dir_10= g("net_dir_10",     0.0)
        mom_ratio = g("momentum_ratio", 1.0)  # slope vs prior slope

        # Body slope: bodies getting bigger in the trend direction
        body_slope= g("body_slope_5",   0.0)

        # ── BULLISH MOMENTUM ──────────────────────────────────────────────────
        bull_lr    = lr_long                                          # LR slope aligned up
        bull_prz   = U.sigmoid_score(price_z,  center=0.3, steepness=2)  # positive ROC
        bull_consec= U.sigmoid_score(net_dir_5, center=0.3, steepness=5) # consecutive bullish
        bull_accel = U.sigmoid_score(min(mom_ratio, 3.0), center=1.0, steepness=2)  # accelerating
        bull_body  = U.sigmoid_score(body_slope, center=0.0, steepness=3) # bodies growing

        bull_score = (
            0.35 * bull_lr     +
            0.20 * bull_prz    +
            0.25 * bull_consec +
            0.10 * bull_accel  +
            0.10 * bull_body
        )

        # ── BEARISH MOMENTUM ──────────────────────────────────────────────────
        bear_lr    = lr_short
        bear_prz   = U.sigmoid_score(-price_z, center=0.3, steepness=2)
        bear_consec= U.sigmoid_score(-net_dir_5, center=0.3, steepness=5)
        bear_accel = U.sigmoid_score(min(mom_ratio, 3.0), center=1.0, steepness=2)
        bear_body  = U.sigmoid_score(-body_slope, center=0.0, steepness=3)

        bear_score = (
            0.35 * bear_lr     +
            0.20 * bear_prz    +
            0.25 * bear_consec +
            0.10 * bear_accel  +
            0.10 * bear_body
        )

        if abs(lr_z) < 0.2 and abs(net_dir_5) < 0.2:
            label = "NO_CLEAR_MOMENTUM"
        elif bull_score > bear_score and bull_score > 0.55:
            label = "BULLISH_MOMENTUM" + ("_STRONG" if bull_score > 0.72 else "")
        elif bear_score > bull_score and bear_score > 0.55:
            label = "BEARISH_MOMENTUM" + ("_STRONG" if bear_score > 0.72 else "")
        else:
            label = "NEUTRAL_MOMENTUM"

        return BehaviorResult(
            long_score=bull_score, short_score=bear_score,
            evidence=dict(lr_slope_z=lr_z, net_dir_5=net_dir_5,
                          momentum_ratio=mom_ratio),
            label=label
        )


# ─── 4. EXHAUSTION ENGINE ─────────────────────────────────────────────────────

class ExhaustionEngine:
    """
    Measures whether the current move is losing strength.

    Exhaustion signals (can lead to reversal in either direction):
      - Momentum fade: displacement decelerating
      - Overextension: price in extreme percentile of recent range
      - Wick growth: wicks getting larger relative to bodies (buyers/sellers losing grip)
      - Body shrinkage: follow-through weakening

    This engine returns:
      - long_score: exhaustion favors a LONG (bearish move is exhausting)
      - short_score: exhaustion favors a SHORT (bullish move is exhausting)
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 10:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        fade      = g("momentum_fade_score", 0.5)   # high = displacement slowing
        price_z   = g("price_z", 0.0)               # how far extended
        price_pos = g(f"price_pos_{CFG['exhaustion_fade_window'] * 4}", 0.5)
        disp_pct  = g("disp_pct", 0.5)
        avg_wick_5= g("avg_wick_atr_5", 0.0)
        avg_wick_10=g("avg_wick_atr_10", 0.0)
        avg_body_5= g("avg_body_atr_5", 0.0)
        avg_body_10=g("avg_body_atr_10", 0.0)
        net_dir_5 = g("net_dir_5", 0.0)
        body_slope= g("body_slope_5", 0.0)

        # Wick growth: recent bars showing larger wicks (absorption marker)
        wick_growth = float(avg_wick_5 > avg_wick_10)

        # Body shrink (continuous): follow-through fading, 0..1
        body_shrink = float(np.clip(
            (avg_body_10 - avg_body_5) / max(avg_body_10, 1e-9), 0.0, 1.0))

        # ── BEARISH EXHAUSTION → supports LONG (bears running out of steam) ──
        # EXHAUSTION = the MOVE losing strength: deceleration (fade),
        # absorption (wick growth during the run), follow-through fade
        # (shrinking bodies) and standing against a real run (dir scaled by
        # extension). The old price_pos term scored LOCATION (near a range
        # extreme) as exhaustion -- that is a break/acceptance, not
        # exhaustion, and it is removed here (Oct 29); the paths own
        # location with their own gates.
        bear_exhaust_fade = fade
        bear_exhaust_dir  = U.sigmoid_score(-net_dir_5, center=0.4, steepness=6)  # bearish run
        bear_wick_grow    = float(wick_growth and net_dir_5 < -0.2) * fade

        long_ex_score = (
            0.35 * bear_exhaust_fade +
            0.25 * bear_wick_grow    +
            0.20 * bear_exhaust_dir  +
            0.20 * body_shrink
        )

        # ── BULLISH EXHAUSTION → supports SHORT (bulls running out of steam) ─
        bull_exhaust_fade = fade
        bull_exhaust_dir  = U.sigmoid_score(net_dir_5, center=0.4, steepness=6)
        bull_wick_grow    = float(wick_growth and net_dir_5 > 0.2) * fade

        short_ex_score = (
            0.35 * bull_exhaust_fade +
            0.25 * bull_wick_grow    +
            0.20 * bull_exhaust_dir  +
            0.20 * body_shrink
        )

        # Suppress if momentum is still very strong (don't fade healthy moves)
        if abs(net_dir_5) > 0.8 and disp_pct < 0.7:
            long_ex_score  *= 0.5
            short_ex_score *= 0.5

        label = (
            "BEARISH_EXHAUSTION" if long_ex_score > short_ex_score and long_ex_score > 0.5 else
            "BULLISH_EXHAUSTION" if short_ex_score > long_ex_score and short_ex_score > 0.5 else
            "NO_EXHAUSTION"
        )

        return BehaviorResult(
            long_score=long_ex_score, short_score=short_ex_score,
            evidence=dict(momentum_fade=fade, price_pos=price_pos,
                          wick_growth=wick_growth, body_shrink=body_shrink),
            label=label
        )


# ─── 4b. CANDLESTICK GEOMETRY ENGINE (Part A + Part B gates)
# ────────────────────────────────────────────────────────────────
# Per Exhaustion Flip Build Prompt: augmentation to ExhaustionEngine.
# All formulas reuse existing bar-geometry primitives.
# Returns FLIP / JOIN / NEUTRAL classification + per-gate evidence.
# ────────────────────────────────────────────────────────────────

class CandlestickGeometryEngine:
    """
    Part A: 7 candlestick exhaustion geometry detectors.
    Part B: 4 confirmation gates (extension, liquidity, follow-through, momentum).
    Part C: FLIP / JOIN / NEUTRAL classification.

    This augments ExhaustionEngine — it does NOT replace it.
    """

    def score_bar(self, df: pd.DataFrame, i: int,
                  leg_info: dict = None, liquidity_levels: list = None,
                  ctx: dict = None) -> BehaviorResult:
        """
        Score candlestick geometry at bar i.

        Args:
            df: full DataFrame
            i: current bar index
            leg_info: optional dict from sweep_detector with leg geometry
            liquidity_levels: optional list of liquidity levels from liquidity engine
            ctx: optional context dict (turning-point state axes) for the
                 full pattern library — {zone_score_bull/bear, extension_bull/bear,
                 liquidity_bull/bear, structure_bull/bear}, each 0-1.
        """
        if i < 10:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)
        n = len(df)

        # ATR for normalization
        atr_col = df["atr"].to_numpy(float) if "atr" in df.columns else np.full(n, 1.0)
        atr = float(atr_col[i]) if np.isfinite(atr_col[i]) else 1.0
        if atr <= 0:
            atr = 1.0

        # Current bar geometry
        body = abs(cl[i] - op[i])
        rng = max(hi[i] - lo[i], 1e-10)
        body_ratio = body / rng
        upper_wick = hi[i] - max(op[i], cl[i])
        lower_wick = min(op[i], cl[i]) - lo[i]

        # ── PART A: CANDLESTICK PATTERN DETECTORS ─────────────────────

        # A.1 Rejection candle (pin bar / hammer / shooting star)
        bullish_pin = self._bullish_pin(df, i, atr)
        bearish_pin = self._bearish_pin(df, i, atr)

        # A.2 Engulfing reversal
        bullish_engulf = self._bullish_engulfing(df, i, atr)
        bearish_engulf = self._bearish_engulfing(df, i, atr)

        # A.3 Indecision candle (context only, not standalone)
        indecision = body_ratio < 0.15

        # A.4 Three-bar exhaustion (morning star / evening star)
        morning_star = self._morning_star(df, i, atr)
        evening_star = self._evening_star(df, i, atr)

        # A.5 Climax-and-fail
        climax_fail_bull = self._climax_fail(df, i, atr, "LONG")
        climax_fail_bear = self._climax_fail(df, i, atr, "SHORT")

        # A.6 Momentum deceleration across the leg
        mom_decel = self._momentum_deceleration(df, i, atr)

        # A.7 Counter-trend wick growth
        wick_growth_bull = self._counter_trend_wick_growth(df, i, "LONG")
        wick_growth_bear = self._counter_trend_wick_growth(df, i, "SHORT")

        # A.8 FULL ADAPTIVE LIBRARY (Amendment, Sep 21) — the seven detectors        # above are the starting set, not the ceiling. The library scores        # 60+ patterns as CONTINUOUS context-weighted evidence: additive to        # the candidate pools below, never a boolean gate. Context axes come        # from the turning-point state (ctx) or are derived locally from the        # same evidence the seven detectors already use.
        lib_bull = 0.0
        lib_bear = 0.0
        library_ev = None
        if CLIB is not None:
            try:
                _lib_ctx = ctx
                if _lib_ctx is None:
                    _k = self._calibrate_k(df, i, atr)
                    _leg_bull = leg_info is not None and bool(leg_info.get("leg_candles", 0))
                    _lib_ctx = dict(
                        extension_bull=(1.0 if (_leg_bull or self._has_bearish_leg(df, i, atr, _k)) else 0.35),
                        extension_bear=(1.0 if (_leg_bull or self._has_bullish_leg(df, i, atr, _k)) else 0.35),
                        liquidity_bull=self._liquidity_axis(df, i, atr, liquidity_levels, "LONG"),
                        liquidity_bear=self._liquidity_axis(df, i, atr, liquidity_levels, "SHORT"),
                    )
                lib = CLIB.library_scores(df, i, ctx=_lib_ctx)
                lib_bull = float(lib.get("bull_raw", 0.0))
                lib_bear = float(lib.get("bear_raw", 0.0))
                library_ev = lib
            except Exception:
                library_ev = None

        # ── RAW CANDIDATE SCORES (before gates) ──────────────────────
        # Bullish exhaustion candidates (favor LONG)
        bull_candidates = [
            (bullish_pin, 0.35),
            (bullish_engulf, 0.30),
            (morning_star, 0.35),
            (climax_fail_bull, 0.25),
            (mom_decel[0], 0.15),  # decel in bearish direction
            (wick_growth_bear, 0.10),  # bearish wick growth = bullish exhaustion
        ]
        if lib_bull > 0.0:
            bull_candidates.append((lib_bull, 0.20))  # library evidence (A.8)
        bull_raw = sum(score * weight for score, weight in bull_candidates)

        # Bearish exhaustion candidates (favor SHORT)
        bear_candidates = [
            (bearish_pin, 0.35),
            (bearish_engulf, 0.30),
            (evening_star, 0.35),
            (climax_fail_bear, 0.25),
            (mom_decel[1], 0.15),  # decel in bullish direction
            (wick_growth_bull, 0.10),  # bullish wick growth = bearish exhaustion
        ]
        if lib_bear > 0.0:
            bear_candidates.append((lib_bear, 0.20))  # library evidence (A.8)
        bear_raw = sum(score * weight for score, weight in bear_candidates)

        # ── PART B: CONFIRMATION GATES ───────────────────────────────

        # Gate 1: Extension gate — leg must have travelled real distance
        extension_ok = self._extension_gate(df, i, atr, leg_info)

        # Gate 2: Liquidity gate — candidate extreme must be near a real level
        liquidity_ok_bull, liq_level_bull = self._liquidity_gate(
            df, i, atr, "LONG", liquidity_levels)
        liquidity_ok_bear, liq_level_bear = self._liquidity_gate(
            df, i, atr, "SHORT", liquidity_levels)

        # Gate 3: Follow-through gate — price must close beyond reversal extreme
        followthrough_bull = self._followthrough_gate(df, i, atr, "LONG")
        followthrough_bear = self._followthrough_gate(df, i, atr, "SHORT")

        # Gate 4: Momentum cross-validation — existing exhaustion must corroborate
        momentum_corrob_bull = self._momentum_corroboration(df, i, "LONG")
        momentum_corrob_bear = self._momentum_corroboration(df, i, "SHORT")

        # ── PART C: FLIP vs JOIN vs NEUTRAL ──────────────────────────

        # FLIP requires ALL 4 gates to pass
        bull_gates = extension_ok and liquidity_ok_bull and followthrough_bull and momentum_corrob_bull
        bear_gates = extension_ok and liquidity_ok_bear and followthrough_bear and momentum_corrob_bear

        # Compute gated scores
        bull_score = bull_raw if bull_gates else bull_raw * 0.2  # heavy penalty if gates fail
        bear_score = bear_raw if bear_gates else bear_raw * 0.2

        # Classification
        if bull_gates and bull_raw > 0.3 and bull_score > bear_score:
            classification = "FLIP_LONG"
        elif bear_gates and bear_raw > 0.3 and bear_score > bull_score:
            classification = "FLIP_SHORT"
        elif not bull_gates and not bear_gates and bull_raw < 0.15 and bear_raw < 0.15:
            classification = "JOIN"  # no exhaustion, default to continuation
        else:
            classification = "NEUTRAL"

        # Failed reversal → continuation evidence (Part C)
        failed_reversal_bull = bull_raw > 0.3 and not followthrough_bull
        failed_reversal_bear = bear_raw > 0.3 and not followthrough_bear

        # Build evidence
        evidence = {
            "bull_raw": round(bull_raw, 3),
            "bear_raw": round(bear_raw, 3),
            "extension_ok": extension_ok,
            "liquidity_ok_bull": liquidity_ok_bull,
            "liquidity_ok_bear": liquidity_ok_bear,
            "followthrough_bull": followthrough_bull,
            "followthrough_bear": followthrough_bear,
            "momentum_corrob_bull": momentum_corrob_bull,
            "momentum_corrob_bear": momentum_corrob_bear,
            "bull_gates": bull_gates,
            "bear_gates": bear_gates,
            "classification": classification,
            "failed_reversal_bull": failed_reversal_bull,
            "failed_reversal_bear": failed_reversal_bear,
            # Pattern details
            "bullish_pin": bullish_pin,
            "bearish_pin": bearish_pin,
            "bullish_engulf": bullish_engulf,
            "bearish_engulf": bearish_engulf,
            "morning_star": morning_star,
            "evening_star": evening_star,
            "climax_fail_bull": climax_fail_bull,
            "climax_fail_bear": climax_fail_bear,
            "mom_decel": mom_decel,
            "wick_growth_bull": wick_growth_bull,
            "wick_growth_bear": wick_growth_bear,
            "indecision": indecision,
            # Full library evidence (A.8) — includes failure reasoning:
            # weak_hits = strong geometry that context starved + why.
            "library": (None if library_ev is None else {
                "bull_raw": library_ev.get("bull_raw", 0.0),
                "bear_raw": library_ev.get("bear_raw", 0.0),
                "best_bull": library_ev.get("best_bull"),
                "best_bear": library_ev.get("best_bear"),
                "n_patterns": library_ev.get("n_patterns", 0),
                "hits": library_ev.get("hits", []),
                "weak_hits": library_ev.get("weak_hits", []),
            }),
        }

        label = classification

        return BehaviorResult(
            long_score=bull_score, short_score=bear_score,
            evidence=evidence, label=label
        )

    # ── PART A PATTERN DETECTORS ─────────────────────────────────────

    def _bullish_pin(self, df, i, atr):
        """A.1 Bullish pin bar: lower_wick >= 2*body, close in upper third, after bearish leg."""
        if i < 3:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        body = abs(cl[i] - op[i])
        rng = max(hi[i] - lo[i], 1e-10)
        lower_wick = min(op[i], cl[i]) - lo[i]
        close_pos = (cl[i] - lo[i]) / rng  # 0=low, 1=high

        # Pin bar criteria
        if body < 1e-10:
            return 0.0
        wick_ratio = lower_wick / body
        is_pin = wick_ratio >= 2.0 and close_pos > 0.66

        if not is_pin:
            return 0.0

        # Must occur after a bearish leg (K * ATR displacement)
        # Calibrate K against current session ATR percentile
        k = self._calibrate_k(df, i, atr)
        bearish_leg = self._has_bearish_leg(df, i, atr, k)

        return min(1.0, wick_ratio / 4.0) if bearish_leg else 0.0

    def _bearish_pin(self, df, i, atr):
        """A.1 Bearish pin bar: upper_wick >= 2*body, close in lower third, after bullish leg."""
        if i < 3:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        body = abs(cl[i] - op[i])
        rng = max(hi[i] - lo[i], 1e-10)
        upper_wick = hi[i] - max(op[i], cl[i])
        close_pos = (cl[i] - lo[i]) / rng

        if body < 1e-10:
            return 0.0
        wick_ratio = upper_wick / body
        is_pin = wick_ratio >= 2.0 and close_pos < 0.33

        if not is_pin:
            return 0.0

        k = self._calibrate_k(df, i, atr)
        bullish_leg = self._has_bullish_leg(df, i, atr, k)

        return min(1.0, wick_ratio / 4.0) if bullish_leg else 0.0

    def _bullish_engulfing(self, df, i, atr):
        """A.2 Bullish engulfing: current bar engulfs prior bearish bar at leg extreme."""
        if i < 2:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        # Current bar must be bullish
        if cl[i] <= op[i]:
            return 0.0
        # Prior bar must be bearish
        if cl[i - 1] >= op[i - 1]:
            return 0.0

        curr_top = max(op[i], cl[i])
        curr_bot = min(op[i], cl[i])
        prev_top = max(op[i - 1], cl[i - 1])
        prev_bot = min(op[i - 1], cl[i - 1])

        # Engulfing criteria
        engulfs = curr_top > prev_top and curr_bot < prev_bot
        larger_body = abs(cl[i] - op[i]) > abs(cl[i - 1] - op[i - 1])

        if not (engulfs and larger_body):
            return 0.0

        k = self._calibrate_k(df, i, atr)
        at_extreme = self._at_leg_extreme(df, i, atr, "LONG")

        return 0.8 if at_extreme else 0.3

    def _bearish_engulfing(self, df, i, atr):
        """A.2 Bearish engulfing: current bar engulfs prior bullish bar at leg extreme."""
        if i < 2:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        if cl[i] >= op[i]:
            return 0.0
        if cl[i - 1] <= op[i - 1]:
            return 0.0

        curr_top = max(op[i], cl[i])
        curr_bot = min(op[i], cl[i])
        prev_top = max(op[i - 1], cl[i - 1])
        prev_bot = min(op[i - 1], cl[i - 1])

        engulfs = curr_top > prev_top and curr_bot < prev_bot
        larger_body = abs(cl[i] - op[i]) > abs(cl[i - 1] - op[i - 1])

        if not (engulfs and larger_body):
            return 0.0

        at_extreme = self._at_leg_extreme(df, i, atr, "SHORT")
        return 0.8 if at_extreme else 0.3

    def _morning_star(self, df, i, atr):
        """A.4 Morning star: bearish bar + indecision + bullish close back beyond bar_1 midpoint."""
        if i < 2:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        # Bar 1: bearish, strong body
        b1_body = abs(cl[i - 2] - op[i - 2])
        b1_rng = max(hi[i - 2] - lo[i - 2], 1e-10)
        b1_bearish = cl[i - 2] < op[i - 2]
        b1_strong = b1_body / b1_rng > 0.60

        # Bar 2: indecision, extends beyond bar_1
        b2_body = abs(cl[i - 1] - op[i - 1])
        b2_rng = max(hi[i - 1] - lo[i - 1], 1e-10)
        b2_indecision = b2_body / b2_rng < 0.15
        b2_extends = lo[i - 1] <= lo[i - 2] or hi[i - 1] >= hi[i - 2]

        # Bar 3: bullish, close beyond bar_1 midpoint
        b3_bullish = cl[i] > op[i]
        b1_mid = (op[i - 2] + cl[i - 2]) / 2.0
        b3_closes_beyond = cl[i] > b1_mid

        if b1_bearish and b1_strong and b2_indecision and b2_extends and b3_bullish and b3_closes_beyond:
            return 0.7
        return 0.0

    def _evening_star(self, df, i, atr):
        """A.4 Evening star: bullish bar + indecision + bearish close back beyond bar_1 midpoint."""
        if i < 2:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        b1_body = abs(cl[i - 2] - op[i - 2])
        b1_rng = max(hi[i - 2] - lo[i - 2], 1e-10)
        b1_bullish = cl[i - 2] > op[i - 2]
        b1_strong = b1_body / b1_rng > 0.60

        b2_body = abs(cl[i - 1] - op[i - 1])
        b2_rng = max(hi[i - 1] - lo[i - 1], 1e-10)
        b2_indecision = b2_body / b2_rng < 0.15
        b2_extends = lo[i - 1] <= lo[i - 2] or hi[i - 1] >= hi[i - 2]

        b3_bearish = cl[i] < op[i]
        b1_mid = (op[i - 2] + cl[i - 2]) / 2.0
        b3_closes_beyond = cl[i] < b1_mid

        if b1_bullish and b1_strong and b2_indecision and b2_extends and b3_bearish and b3_closes_beyond:
            return 0.7
        return 0.0

    def _climax_fail(self, df, i, atr, direction):
        """A.5 Climax-and-fail, confirmed by the CURRENT bar only.

        The old version read bars i+1..i+2.  In a replay that is lookahead; in
        live the slice is empty, so every climax was automatically declared
        "failed" (failed stayed True) and the score fired on bars whose failure
        had not happened yet.  Worse, the two sides were swapped: a BULLISH
        climax that fails to continue higher is bearish exhaustion, so it must
        feed the SHORT pool, not the LONG one.

        Causal form: the previous bar j is the climax (>= its 90th-percentile
        range), the current bar i is the failure -- it closes back through the
        climax close in the opposite direction.  If the climax is the current
        bar, its failure cannot be known yet and the score is zero.
        """
        j = i - 1
        if j < 4:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        lookback = min(j, 20)
        ranges = hi[j - lookback:j + 1] - lo[j - lookback:j + 1]
        if len(ranges) < 5:
            return 0.0
        p90 = np.percentile(ranges, 90)
        if (hi[j] - lo[j]) < p90:
            return 0.0

        if direction == "LONG":
            # A bearish climax failed to continue lower: the current bar
            # reclaims the climax close and closes bullish.
            if cl[j] >= op[j]:
                return 0.0
            return 0.6 if (cl[i] > op[i] and cl[i] > cl[j]) else 0.0
        # A bullish climax failed to continue higher: the current bar loses
        # the climax close and closes bearish.
        if cl[j] <= op[j]:
            return 0.0
        return 0.6 if (cl[i] < op[i] and cl[i] < cl[j]) else 0.0

    def _momentum_deceleration(self, df, i, atr):
        """A.6 Momentum deceleration: diminishing thrust per candle in the leg."""
        if i < 4:
            return (0.0, 0.0)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        # Last 3-4 same-direction candles
        bodies = []
        for j in range(max(0, i - 3), i + 1):
            bodies.append(abs(cl[j] - op[j]) / max(atr, 1e-9))

        if len(bodies) < 3:
            return (0.0, 0.0)

        # Regression slope of body sizes
        x = np.arange(len(bodies), dtype=float)
        if np.std(bodies) < 1e-10:
            return (0.0, 0.0)
        slope = np.polyfit(x, bodies, 1)[0]

        # Negative slope = deceleration
        decel_bull = max(0, -slope) * 0.5  # decel in bearish direction = bullish exhaustion
        decel_bear = max(0, slope) * 0.5   # decel in bullish direction = bearish exhaustion

        return (float(np.clip(decel_bull, 0, 1)), float(np.clip(decel_bear, 0, 1)))

    def _counter_trend_wick_growth(self, df, i, direction):
        """A.7 Counter-trend wick growth: opposing wicks getting larger."""
        if i < 4:
            return 0.0
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        wick_ratios = []
        for j in range(max(0, i - 3), i + 1):
            rng = max(hi[j] - lo[j], 1e-10)
            if direction == "LONG":
                # Counter-trend wick = upper wick (bearish absorption)
                wick = hi[j] - max(op[j], cl[j])
            else:
                # Counter-trend wick = lower wick (bullish absorption)
                wick = min(op[j], cl[j]) - lo[j]
            wick_ratios.append(wick / rng)

        if len(wick_ratios) < 3:
            return 0.0

        # Growth = positive slope
        x = np.arange(len(wick_ratios), dtype=float)
        if np.std(wick_ratios) < 1e-10:
            return 0.0
        slope = np.polyfit(x, wick_ratios, 1)[0]

        return float(np.clip(slope * 5, 0, 1))  # scale to 0-1

    # ── PART B GATE HELPERS ──────────────────────────────────────────

    def _calibrate_k(self, df, i, atr):
        """Calibrate K against current session ATR percentile."""
        # Use the lookback window's ATR distribution
        lookback = min(i, 50)
        if lookback < 10:
            return 1.0
        atr_col = df["atr"].to_numpy(float) if "atr" in df.columns else np.full(len(df), 1.0)
        recent_atr = atr_col[max(0, i - lookback):i + 1]
        # K = median ATR of recent bars (adaptive to current volatility)
        k = float(np.nanmedian(recent_atr)) / max(atr, 1e-9)
        return max(0.5, min(2.0, k))  # clamp to reasonable range

    def _has_bearish_leg(self, df, i, atr, k):
        """Check if there's a bearish leg of >= K * ATR before bar i."""
        if i < 3:
            return False
        cl = df["close"].to_numpy(float)
        # Look back 5-10 bars for a bearish displacement
        start = max(0, i - 10)
        peak = float(np.max(df["high"].to_numpy(float)[start:i]))
        trough = float(np.min(df["low"].to_numpy(float)[start:i]))
        displacement = peak - trough
        return displacement >= k * atr * 0.5  # at least 0.5 ATR bearish move

    def _has_bullish_leg(self, df, i, atr, k):
        """Check if there's a bullish leg of >= K * ATR before bar i."""
        if i < 3:
            return False
        start = max(0, i - 10)
        trough = float(np.min(df["low"].to_numpy(float)[start:i]))
        peak = float(np.max(df["high"].to_numpy(float)[start:i]))
        displacement = peak - trough
        return displacement >= k * atr * 0.5

    def _at_leg_extreme(self, df, i, atr, direction):
        """Check if bar i is at the extreme of a leg."""
        if i < 5:
            return False
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        lookback = min(i, 15)

        if direction == "LONG":
            # At a low extreme
            recent_low = float(np.min(lo[i - lookback:i]))
            return lo[i] <= recent_low + 0.1 * atr
        else:
            # At a high extreme
            recent_high = float(np.max(hi[i - lookback:i]))
            return hi[i] >= recent_high - 0.1 * atr

    def _extension_gate(self, df, i, atr, leg_info):
        """Gate 1: Leg must have travelled a real distance."""
        if leg_info is not None:
            disp = leg_info.get("displacement_atr", 0)
            return disp >= 0.8  # at least 0.8 ATR displacement

        # Fallback: check recent price range
        lookback = min(i, 20)
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        recent_range = float(np.max(hi[i - lookback:i + 1]) - np.min(lo[i - lookback:i + 1]))
        return recent_range >= 1.5 * atr  # at least 1.5 ATR total range

    def _liquidity_gate(self, df, i, atr, direction, liquidity_levels):
        """Gate 2: Candidate extreme must be near a real liquidity level."""
        if liquidity_levels is None or not liquidity_levels:
            # No liquidity data — gate passes with lower confidence
            return True, None

        hi_val = float(df["high"].iloc[i])
        lo_val = float(df["low"].iloc[i])

        tolerance = 0.3 * atr  # within 0.3 ATR of a level
        if direction == "LONG":
            extreme = lo_val
        else:
            extreme = hi_val

        for level in liquidity_levels:
            if isinstance(level, dict):
                price = level.get("price", 0)
            else:
                price = float(level)
            if abs(extreme - price) <= tolerance:
                return True, price

        return False, None

    def _liquidity_axis(self, df, i, atr, liquidity_levels, direction):
        """Continuous liquidity axis (0-1) for the full library context.

        Same evidence the boolean Gate 2 uses, expressed as a grade: 1.0        within 0.3 ATR of a level, decaying linearly to 0.0 at 1.5 ATR.
        """
        if not liquidity_levels:
            return 0.4  # no data — neutral-quiet, not zero
        extreme = float(df["low"].iloc[i]) if direction == "LONG" \
            else float(df["high"].iloc[i])
        best = 0.0
        for level in liquidity_levels:
            price = level.get("price", 0) if isinstance(level, dict) else float(level)
            try:
                price = float(price)
            except (TypeError, ValueError):
                continue
            if price <= 0:
                continue
            d = abs(extreme - price) / max(atr, 1e-9)
            if d <= 0.3:
                best = max(best, 1.0)
            elif d <= 1.5:
                best = max(best, 1.0 - (d - 0.3) / 1.2)
        return float(best)

    def _followthrough_gate(self, df, i, atr, direction):
        """Gate 3: the CURRENT bar must close through the prior bar's extreme.

        The old version scanned bars i+1..i+3 for a close beyond bar i's
        high/low.  In live that range is empty, so the gate ALWAYS returned
        False and every candlestick reversal was multiplied by 0.2; in replay
        it used bars that did not exist at decision time.  The causal read is
        the confirmation that is already on the tape: bar i closes beyond the
        reversal extreme left by bar i-1.  No future bar is consulted.
        """
        if i < 1:
            return False

        cl = df["close"].to_numpy(float)
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)

        if direction == "LONG":
            return bool(cl[i] > hi[i - 1])
        return bool(cl[i] < lo[i - 1])

    def _momentum_corroboration(self, df, i, direction):
        """Gate 4: Existing exhaustion engine must corroborate."""
        # Check if the existing momentum/fade scores support exhaustion
        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        fade = g("momentum_fade_score", 0.5)
        net_dir = g("net_dir_5", 0.0)

        if direction == "LONG":
            # Bearish exhaustion → momentum fading + bearish direction
            return fade > 0.4 and net_dir < 0.1
        else:
            # Bullish exhaustion → momentum fading + bullish direction
            return fade > 0.4 and net_dir > -0.1


# ─── 5. COMPRESSION ENGINE ────────────────────────────────────────────────────

class CompressionEngine:
    """
    Measures whether the market is coiling / tightening.

    High compression = pre-breakout spring:
      - BB width in low percentile (squeeze)
      - Shrinking range over recent bars
      - Shrinking bodies

    Returns:
      - long_score:  compression favoring LONG breakout (based on slope lean)
      - short_score: compression favoring SHORT breakout
    Note: compression itself is directionally ambiguous — direction comes from
    the bias signals (LR slope lean).
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 10:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        squeeze    = g("bb_squeeze_score", 0.5)   # high = compressed
        range_sl5  = g("range_slope_5",    0.0)   # negative = shrinking range
        body_sl5   = g("body_slope_5",     0.0)   # negative = shrinking bodies
        lr_long    = g("lr_align_long",    0.5)   # slope lean for directional bias
        lr_short   = g("lr_align_short",   0.5)
        net_dir_5  = g("net_dir_5",        0.0)

        # Compression magnitude (direction-neutral)
        range_comp = U.sigmoid_score(-range_sl5, center=0.0, steepness=5)
        body_comp  = U.sigmoid_score(-body_sl5,  center=0.0, steepness=5)
        comp_depth = 0.50 * squeeze + 0.30 * range_comp + 0.20 * body_comp

        # Directional bias within compression (small lean tells which way it might break)
        # High compression with bullish lean → long score; bearish lean → short score
        bull_bias = 0.5 + 0.5 * (lr_long - 0.5) * 2.0      # maps [0,1] → [0,1]
        bear_bias = 0.5 + 0.5 * (lr_short - 0.5) * 2.0

        long_score  = comp_depth * bull_bias
        short_score = comp_depth * bear_bias

        label = (
            "STRONG_COMPRESSION" if comp_depth > 0.70 else
            "MODERATE_COMPRESSION" if comp_depth > 0.45 else
            "MILD_COMPRESSION" if comp_depth > 0.25 else
            "NO_COMPRESSION"
        )

        return BehaviorResult(
            long_score=long_score, short_score=short_score,
            evidence=dict(squeeze=squeeze, range_comp=range_comp, comp_depth=comp_depth),
            label=label
        )


# ─── 6. EXPANSION ENGINE ─────────────────────────────────────────────────────

class ExpansionEngine:
    """
    Measures whether the market is breaking free with displacement.

    Expansion signals:
      - Large displacement bar (high range percentile)
      - Full body in the expansion direction (not a wick-heavy fake-out)
      - Range expanding after compression

    Returns directional scores:
      - long_score:  bullish expansion (large bullish bar breaking out)
      - short_score: bearish expansion (large bearish bar breaking down)
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        if i < 3:
            return BehaviorResult(0.5, 0.5, label="INSUFFICIENT_DATA")

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        disp_pct   = g("disp_pct",        0.5)  # range ATR percentile
        body_r     = g("body_ratio",       0.5)  # body quality
        cdir       = g("candle_dir",       0.0)  # +1=bull, -1=bear
        up_disp    = g("up_disp_score",    0.5)  # bullish bar magnitude percentile
        down_disp  = g("down_disp_score",  0.5)  # bearish bar magnitude percentile
        range_sl5  = g("range_slope_5",    0.0)  # positive = range expanding

        # Prior compression (expansion is most meaningful after compression)
        prior_squeeze = g("bb_squeeze_score", 0.3)

        # Range breakout quality
        is_large_bar = U.sigmoid_score(disp_pct, center=CFG["expansion_disp_pct"], steepness=10)
        has_body     = U.sigmoid_score(body_r,   center=CFG["expansion_body_ratio_min"], steepness=6)
        range_expands= U.sigmoid_score(range_sl5, center=0.0, steepness=4)

        # Bonus for breaking out after compression
        post_compression = prior_squeeze * 0.3

        # ── BULLISH EXPANSION ─────────────────────────────────────────────────
        bull_dir = float(cdir >= 0)
        bull_exp = is_large_bar * has_body * (0.7 + 0.3 * bull_dir)
        bull_exp = bull_exp * (1.0 + post_compression)
        long_score = min(1.0, up_disp * 0.4 + bull_exp * 0.6)

        # ── BEARISH EXPANSION ─────────────────────────────────────────────────
        bear_dir = float(cdir <= 0)
        bear_exp = is_large_bar * has_body * (0.7 + 0.3 * bear_dir)
        bear_exp = bear_exp * (1.0 + post_compression)
        short_score = min(1.0, down_disp * 0.4 + bear_exp * 0.6)

        label = (
            "BULLISH_EXPANSION" if long_score > short_score and long_score > 0.55 else
            "BEARISH_EXPANSION" if short_score > long_score and short_score > 0.55 else
            "NO_EXPANSION" if max(long_score, short_score) < 0.35 else
            "WEAK_EXPANSION"
        )

        return BehaviorResult(
            long_score=long_score, short_score=short_score,
            evidence=dict(disp_pct=disp_pct, body_ratio=body_r, is_large_bar=is_large_bar),
            label=label
        )


# ─── 7. TIMING ENGINE ─────────────────────────────────────────────────────────

class TimingEngine:
    """
    Measures whether the current session time is favorable.

    London open and NY open: highest quality (institutional activity)
    Dead zone: avoid (low liquidity, unpredictable gaps)
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> BehaviorResult:
        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        weight = g("session_weight", 0.5)

        # Timing is direction-neutral — same score for long and short
        return BehaviorResult(
            long_score=weight, short_score=weight,
            evidence=dict(session_weight=weight),
            label=f"SESSION_{df['session_label'].iloc[i] if 'session_label' in df.columns else 'UNKNOWN'}"
        )


# ─── BEHAVIOR BUNDLE ─────────────────────────────────────────────────────────

class BehaviorBundle:
    """
    Runs all behavior engines at once for a given bar.
    Returns a structured dict of all behavior scores.
    """

    def __init__(self):
        self.rejection   = RejectionEngine()
        self.acceptance  = AcceptanceEngine()
        self.momentum    = MomentumEngine()
        self.exhaustion  = ExhaustionEngine()
        self.candlestick = CandlestickGeometryEngine()  # Part A+B+C
        self.compression = CompressionEngine()
        self.expansion   = ExpansionEngine()
        self.timing      = TimingEngine()

    def score(self, df: pd.DataFrame, i: int,
              leg_info: dict = None, liquidity_levels: list = None,
              ctx: dict = None) -> dict:
        rej  = self.rejection.score_bar(df, i)
        acc  = self.acceptance.score_bar(df, i)
        mom  = self.momentum.score_bar(df, i)
        exh  = self.exhaustion.score_bar(df, i)
        candle = self.candlestick.score_bar(df, i, leg_info, liquidity_levels, ctx)
        comp = self.compression.score_bar(df, i)
        exp_ = self.expansion.score_bar(df, i)
        tim  = self.timing.score_bar(df, i)

        # ── Augment exhaustion with candlestick geometry ──────────────
        # Per Build Prompt: additive to current composite, not replacement.
        # Candle geometry feeds into exhaustion as an additional signal.
        candle_evidence = candle.evidence
        candle_classification = candle_evidence.get("classification", "NEUTRAL")

        # Boost exhaustion scores when candlestick geometry corroborates
        exh_long_aug  = exh.long_score
        exh_short_aug = exh.short_score

        if candle_classification == "FLIP_LONG":
            exh_long_aug = min(1.0, exh.long_score + 0.15 * candle.long_score)
        elif candle_classification == "FLIP_SHORT":
            exh_short_aug = min(1.0, exh.short_score + 0.15 * candle.short_score)
        elif candle_classification == "JOIN":
            # No exhaustion — suppress if candle says JOIN
            if exh.long_score > exh.short_score:
                exh_long_aug *= 0.7
            else:
                exh_short_aug *= 0.7

        return dict(
            rejection_long    = rej.long_score,
            rejection_short   = rej.short_score,
            rejection_label   = rej.label,

            acceptance_long   = acc.long_score,
            acceptance_short  = acc.short_score,
            acceptance_label  = acc.label,

            momentum_long     = mom.long_score,
            momentum_short    = mom.short_score,
            momentum_label    = mom.label,

            exhaustion_long   = exh_long_aug,
            exhaustion_short  = exh_short_aug,
            exhaustion_label  = exh.label,

            # Candlestick geometry (Part A+B+C)
            candlestick_long     = candle.long_score,
            candlestick_short    = candle.short_score,
            candlestick_label    = candle_classification,
            candlestick_evidence = candle_evidence,

            compression_long  = comp.long_score,
            compression_short = comp.short_score,
            compression_label = comp.label,

            expansion_long    = exp_.long_score,
            expansion_short   = exp_.short_score,
            expansion_label   = exp_.label,

            timing_score      = tim.long_score,   # same for both directions
        )
