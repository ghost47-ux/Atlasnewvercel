"""
candle_library.py — Full Adaptive Candlestick Pattern Library
==============================================================

AMENDMENT BUILD (AtlasSignals Bounce Intelligence, Sep 21):

The candlestick-geometry sub-component in behavior.py covered seven
patterns. That is a starting set, not the ceiling. This module expands it
into a full adaptive library:

  1-candle:  Doji, Dragonfly/Gravestone/Long-Legged/Four-Price Doji,
             Spinning Top, Marubozu (bull/bear), Hammer, Inverted Hammer,
             Hanging Man, Shooting Star
  2-candle:  Bull/Bear Engulfing, Bull/Bear Harami, Harami Cross,
             Piercing Line, Dark Cloud Cover, Tweezer Top/Bottom,
             Matching Low/High, Homing Pigeon, Meeting Lines,
             Kicking, Separating Lines, On-Neck, In-Neck, Thrusting
  3-candle:  Morning/Evening Star (+ Doji Star variants), Three White
             Soldiers, Three Black Crows, Three Inside/Outside Up/Down,
             Three Stars in the South, Identical Three Crows, Deliberation,
             Advance Block, Abandoned Baby (bull/bear), Tri-Star (bull/bear),
             Stick Sandwich, Upside Gap Two Crows, Upside/Downside Tasuki Gap
  4-5+ C:    Rising/Falling Three Methods, Mat Hold, Rising/Falling Window,
             Concealing Baby Swallow, Breakaway, Ladder Top/Bottom,
             Three Line Strike

HOW THESE GET USED — ADAPTIVE CONFIRMATION, NOT FILTER STACKING:

Every pattern feeds the SAME shared turning-point state the main build
prompt defines — primarily as evidence at EXHAUSTION_EVIDENCE and
REVERSAL_TRIGGER, especially on LTF/5M precision entries — never as an
independent boolean box. A pattern's score is CONTINUOUS and
CONTEXT-WEIGHTED (location, extension, liquidity, structure — the same
four context axes as the original seven detectors), never standalone.

"Adaptive" means the system determines empirically which patterns carry
predictive weight in which regime/zone/timeframe: `set_pattern_weights()`
is the calibration hook (reliability multipliers learned in backtest).
A pattern that never earns its weight is a documented finding — its
reliability decays — not a hardcoded gate.

No lookahead: `library_scores(df, i, ...)` reads bars <= i only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Candle geometry container
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Candle:
    """Precomputed single-bar geometry, shared by every detector."""
    o: float
    h: float
    l: float
    c: float
    body: float            # |c - o|
    rng: float             # h - l (floored)
    body_ratio: float      # body / rng
    up_wick: float         # h - max(o,c)
    lo_wick: float         # min(o,c) - l
    up_ratio: float        # up_wick / rng
    lo_ratio: float        # lo_wick / rng
    direction: int         # +1 bull, -1 bear, 0 doji
    close_pos: float       # (c - l) / rng  — 0=at low, 1=at high
    open_pos: float        # (o - l) / rng
    mid: float             # (h + l) / 2
    body_atr: float        # body / atr
    rng_atr: float         # rng / atr
    is_doji: bool          # body_ratio <= 0.10
    is_small: bool         # body_ratio <= 0.30
    is_marubozu: bool      # body_ratio >= 0.88

    @staticmethod
    def build(o: float, h: float, l: float, c: float, atr: float) -> "Candle":
        rng = max(h - l, 1e-9)
        body = abs(c - o)
        up = h - max(o, c)
        lo = min(o, c) - l
        d = 1 if c > o else (-1 if c < o else 0)
        return Candle(
            o=o, h=h, l=l, c=c, body=body, rng=rng,
            body_ratio=body / rng,
            up_wick=up, lo_wick=lo,
            up_ratio=up / rng, lo_ratio=lo / rng,
            direction=d,
            close_pos=(c - l) / rng,
            open_pos=(o - l) / rng,
            mid=(h + l) / 2.0,
            body_atr=body / max(atr, 1e-9),
            rng_atr=rng / max(atr, 1e-9),
            is_doji=(body / rng) <= 0.10,
            is_small=(body / rng) <= 0.30,
            is_marubozu=(body / rng) >= 0.88,
        )


@dataclass
class PatternHit:
    """One pattern firing at a bar — always evidence, never a gate."""
    name: str
    family: str          # "REVERSAL" | "CONTINUATION" | "INDECISION"
    direction: str       # "BULL" (favors LONG) | "BEAR" | "NEUTRAL"
    span: int            # candles consumed
    geometry: float      # 0-1 geometric quality of the pattern itself
    context: float       # 0-1 location/extension/liquidity/structure weight
    reliability: float   # learned multiplier (adaptive calibration)
    score: float         # geometry * context * reliability (final)
    span_value: float    # pattern extent in ATR (size significance)
    reason_weak: str = ""  # when context starved a good geometry


@dataclass
class TrendCtx:
    """Local trend context over the lookback window (bars <= i only)."""
    net_move_atr: float      # c[-1] - c[0], in ATR
    up_bars: int
    down_bars: int
    leg_dir: str             # "UP" | "DOWN" | "FLAT"
    leg_disp_atr: float      # |net_move_atr| over the leg window


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive reliability registry (the calibration hook)
# ─────────────────────────────────────────────────────────────────────────────

# Default reliability 1.0 for every pattern. The backtest discipline updates
# these via set_pattern_weights(): a pattern whose presence historically
# improves forward expectancy gets >1.0; one that never earns its weight
# decays toward 0.0 (a documented finding — NOT removed, NOT gated).
_PATTERN_RELIABILITY: Dict[str, float] = {}


def set_pattern_weights(weights: Dict[str, float]) -> None:
    """Calibration hook: update learned reliability multipliers."""
    for k, v in (weights or {}).items():
        try:
            _PATTERN_RELIABILITY[k] = float(np.clip(float(v), 0.0, 1.5))
        except (TypeError, ValueError):
            continue


def get_pattern_weights() -> Dict[str, float]:
    return dict(_PATTERN_RELIABILITY)


def _rel(name: str) -> float:
    return float(_PATTERN_RELIABILITY.get(name, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# Context weighting (same four axes as the original seven detectors)
# ─────────────────────────────────────────────────────────────────────────────

def _axis(ctx: Optional[dict], bull_key: str, bear_key: str,
          direction: str, default: float) -> float:
    if not ctx:
        return default
    v = ctx.get(bull_key if direction == "BULL" else bear_key)
    if v is None:
        return default
    try:
        return float(np.clip(float(v), 0.0, 1.0))
    except (TypeError, ValueError):
        return default


def _context_weight(ctx: Optional[dict], direction: str) -> float:
    """Continuous context weight for a directional pattern.

    Axes (each 0-1), mirroring the original seven-detector gates but as
    GRADES not booleans:
      location  — near a real zone/edge in the pattern's direction
      extension — the OPPOSITE leg is extended (exhaustion context)
      liquidity — resting liquidity beyond the pattern's extreme
      structure — local structure supports the pattern's direction
    With no context available the weight is neutral 0.6 (damped, not zero —
    evidence must survive, just quieter).
    """
    if not ctx:
        return 0.6
    loc = _axis(ctx, "zone_score_bull", "zone_score_bear", direction, 0.5)
    ext = _axis(ctx, "extension_bull", "extension_bear", direction, 0.5)
    liq = _axis(ctx, "liquidity_bull", "liquidity_bear", direction, 0.5)
    stc = _axis(ctx, "structure_bull", "structure_bear", direction, 0.5)
    w = 0.35 * loc + 0.25 * ext + 0.20 * liq + 0.20 * stc
    return float(np.clip(w, 0.05, 1.0))


def _why_weak(ctx: Optional[dict], direction: str) -> str:
    """Failure reasoning (build prompt: REQUIRE FAILURE REASONING)."""
    if not ctx:
        return ""
    reasons = []
    loc = _axis(ctx, "zone_score_bull", "zone_score_bear", direction, 0.5)
    ext = _axis(ctx, "extension_bull", "extension_bear", direction, 0.5)
    liq = _axis(ctx, "liquidity_bull", "liquidity_bear", direction, 0.5)
    if loc < 0.3:
        reasons.append("NO_LOCATION")
    if ext < 0.3:
        reasons.append("NO_EXTENSION")
    if liq < 0.3:
        reasons.append("NO_LIQUIDITY")
    return "+".join(reasons)


# ─────────────────────────────────────────────────────────────────────────────
# Trend context helper
# ─────────────────────────────────────────────────────────────────────────────

def _trend_ctx(w: List[Candle], atr: float, lookback: int = 5) -> TrendCtx:
    first = w[-min(lookback, len(w))]
    net = (w[-1].c - first.o) / max(atr, 1e-9)
    up = sum(1 for x in w if x.direction > 0)
    dn = sum(1 for x in w if x.direction < 0)
    if net > 0.8:
        leg = "UP"
    elif net < -0.8:
        leg = "DOWN"
    else:
        leg = "FLAT"
    return TrendCtx(net_move_atr=net, up_bars=up, down_bars=dn,
                    leg_dir=leg, leg_disp_atr=abs(net))


def _after_dn(w: List[Candle], t: TrendCtx, k: float = 1.2) -> bool:
    """Pattern requires a preceding DOWNTREND (reversal precondition)."""
    return t.leg_dir == "DOWN" and t.leg_disp_atr >= k


def _after_up(w: List[Candle], t: TrendCtx, k: float = 1.2) -> bool:
    return t.leg_dir == "UP" and t.leg_disp_atr >= k


def _gap_up(a: Candle, b: Candle) -> bool:
    """True gap: b opens above a's HIGH."""
    return b.o > a.h + 1e-9


def _gap_down(a: Candle, b: Candle) -> bool:
    return b.o < a.l - 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# DETECTORS — each returns (geometry 0-1, direction, span_value_atr)
#   w[-1] is the newest candle. No lookahead anywhere.
# ─────────────────────────────────────────────────────────────────────────────

# ── 1-CANDLE ────────────────────────────────────────────────────────────────

def p_doji(w, t, atr):
    c = w[-1]
    if not c.is_doji or c.rng_atr < 0.4:
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.4 + 0.3 * c.rng_atr), "NEUTRAL", c.rng_atr


def p_dragonfly_doji(w, t, atr):
    c = w[-1]
    if not c.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if c.lo_ratio < 0.66 or c.up_ratio > 0.12:
        return 0.0, "NEUTRAL", 0.0
    g = c.lo_ratio * (1.0 if _after_dn(w, t, 0.8) else 0.5)
    return min(1.0, g), "BULL", c.lo_wick / max(atr, 1e-9)


def p_gravestone_doji(w, t, atr):
    c = w[-1]
    if not c.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if c.up_ratio < 0.66 or c.lo_ratio > 0.12:
        return 0.0, "NEUTRAL", 0.0
    g = c.up_ratio * (1.0 if _after_up(w, t, 0.8) else 0.5)
    return min(1.0, g), "BEAR", c.up_wick / max(atr, 1e-9)


def p_long_legged_doji(w, t, atr):
    c = w[-1]
    if not c.is_doji or c.rng_atr < 1.0:
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.3 + 0.25 * c.rng_atr), "NEUTRAL", c.rng_atr


def p_four_price_doji(w, t, atr):
    c = w[-1]
    if not (abs(c.o - c.h) < 1e-9 and abs(c.h - c.l) < 1e-9):
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "NEUTRAL", 0.0


def p_spinning_top(w, t, atr):
    c = w[-1]
    if c.is_doji or not (0.10 < c.body_ratio < 0.33):
        return 0.0, "NEUTRAL", 0.0
    if c.up_ratio < 0.25 or c.lo_ratio < 0.25:
        return 0.0, "NEUTRAL", 0.0
    return 0.4 + 0.2 * min(c.up_ratio, c.lo_ratio), "NEUTRAL", c.rng_atr


def p_marubozu_bull(w, t, atr):
    c = w[-1]
    if c.direction != 1 or not c.is_marubozu or c.body_atr < 0.8:
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.3 + 0.2 * c.body_atr), "BULL", c.body / max(atr, 1e-9)


def p_marubozu_bear(w, t, atr):
    c = w[-1]
    if c.direction != -1 or not c.is_marubozu or c.body_atr < 0.8:
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.3 + 0.2 * c.body_atr), "BEAR", c.body / max(atr, 1e-9)


def p_hammer(w, t, atr):
    c = w[-1]
    if c.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if c.lo_ratio < 0.55 or c.body_ratio > 0.30 or c.up_ratio > 0.15:
        return 0.0, "NEUTRAL", 0.0
    if c.close_pos < 0.60:
        return 0.0, "NEUTRAL", 0.0
    g = c.lo_ratio * (1.0 if _after_dn(w, t, 0.8) else 0.5)
    return min(1.0, g), "BULL", c.lo_wick / max(atr, 1e-9)


def p_inverted_hammer(w, t, atr):
    c = w[-1]
    if c.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if c.up_ratio < 0.55 or c.body_ratio > 0.30 or c.lo_ratio > 0.15:
        return 0.0, "NEUTRAL", 0.0
    if c.close_pos > 0.40:
        return 0.0, "NEUTRAL", 0.0
    # Reversal value only after a downtrend (else it's just a weak pop)
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    g = c.up_ratio * 0.8
    return min(1.0, g), "BULL", c.up_wick / max(atr, 1e-9)


def p_hanging_man(w, t, atr):
    c = w[-1]
    if c.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if c.lo_ratio < 0.55 or c.body_ratio > 0.30 or c.up_ratio > 0.15:
        return 0.0, "NEUTRAL", 0.0
    if c.close_pos < 0.60:
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, c.lo_ratio * 0.8), "BEAR", c.lo_wick / max(atr, 1e-9)


def p_shooting_star(w, t, atr):
    c = w[-1]
    if c.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if c.up_ratio < 0.55 or c.body_ratio > 0.30 or c.lo_ratio > 0.15:
        return 0.0, "NEUTRAL", 0.0
    if c.close_pos > 0.40:
        return 0.0, "NEUTRAL", 0.0
    g = c.up_ratio * (1.0 if _after_up(w, t, 0.8) else 0.5)
    return min(1.0, g), "BEAR", c.up_wick / max(atr, 1e-9)


# ── 2-CANDLE ────────────────────────────────────────────────────────────────

def p_bull_engulfing(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.o + 1e-9 and b.o < a.c - 1e-9):
        return 0.0, "NEUTRAL", 0.0
    engulf = (b.body / max(a.body, 1e-9))
    if engulf < 1.05:
        return 0.0, "NEUTRAL", 0.0
    g = min(1.0, 0.4 + 0.15 * min(engulf, 3.0)) * (1.0 if _after_dn(w, t, 0.8) else 0.5)
    return min(1.0, g), "BULL", b.body / max(atr, 1e-9)


def p_bear_engulfing(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != 1 or b.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if not (b.c < a.o - 1e-9 and b.o > a.c + 1e-9):
        return 0.0, "NEUTRAL", 0.0
    engulf = b.body / max(a.body, 1e-9)
    if engulf < 1.05:
        return 0.0, "NEUTRAL", 0.0
    g = min(1.0, 0.4 + 0.15 * min(engulf, 3.0)) * (1.0 if _after_up(w, t, 0.8) else 0.5)
    return min(1.0, g), "BEAR", b.body / max(atr, 1e-9)


def p_bull_harami(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or a.body_atr < 0.8:
        return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l > a.l):
        return 0.0, "NEUTRAL", 0.0
    if b.body_ratio > 0.5 or not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    g = 0.45 * (1.0 - b.body_ratio)
    return min(1.0, g), "BULL", a.body / max(atr, 1e-9)


def p_bear_harami(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 0.8:
        return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l > a.l):
        return 0.0, "NEUTRAL", 0.0
    if b.body_ratio > 0.5 or not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.45 * (1.0 - b.body_ratio)), "BEAR", a.body / max(atr, 1e-9)


def p_harami_cross_bull(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or a.body_atr < 1.0 or not b.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l > a.l) or not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BULL", a.body / max(atr, 1e-9)


def p_harami_cross_bear(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 1.0 or not b.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l > a.l) or not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BEAR", a.body / max(atr, 1e-9)


def p_piercing_line(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or b.direction != 1 or a.body_atr < 0.8:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_down(a, b) and b.o >= a.c:
        return 0.0, "NEUTRAL", 0.0
    mid = (a.o + a.c) / 2.0
    if not (b.c > mid and b.c < a.o):
        return 0.0, "NEUTRAL", 0.0
    depth = (b.c - a.c) / max(a.body, 1e-9)
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.35 + 0.2 * depth), "BULL", b.body / max(atr, 1e-9)


def p_dark_cloud_cover(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != 1 or b.direction != -1 or a.body_atr < 0.8:
        return 0.0, "NEUTRAL", 0.0
    if b.o <= a.h and b.o < a.c:
        return 0.0, "NEUTRAL", 0.0
    mid = (a.o + a.c) / 2.0
    if not (b.c < mid and b.c > a.o):
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    depth = (a.c - b.c) / max(a.body, 1e-9)
    return min(1.0, 0.35 + 0.2 * depth), "BEAR", b.body / max(atr, 1e-9)


def p_tweezer_bottom(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.1 * max(atr, 1e-9)
    if a.direction != -1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.l - b.l) > tol:
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.6):
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BULL", min(a.body, b.body) / max(atr, 1e-9)


def p_tweezer_top(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.1 * max(atr, 1e-9)
    if a.direction != 1 or b.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.h - b.h) > tol:
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.6):
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BEAR", min(a.body, b.body) / max(atr, 1e-9)


def p_matching_low(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.1 * max(atr, 1e-9)
    if a.direction != -1 or b.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.c - b.c) > tol or not _after_dn(w, t, 0.6):
        return 0.0, "NEUTRAL", 0.0
    return 0.4, "BULL", a.body / max(atr, 1e-9)


def p_matching_high(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.1 * max(atr, 1e-9)
    if a.direction != 1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.c - b.c) > tol or not _after_up(w, t, 0.6):
        return 0.0, "NEUTRAL", 0.0
    return 0.4, "BEAR", a.body / max(atr, 1e-9)


def p_homing_pigeon(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or b.direction != -1 or a.body_atr < 0.8:
        return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l > a.l and b.body < a.body * 0.6):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.6):
        return 0.0, "NEUTRAL", 0.0
    return 0.45, "BULL", a.body / max(atr, 1e-9)


def p_meeting_lines_bull(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.05 * max(atr, 1e-9)
    if a.direction != -1 or b.direction != 1 or a.body_atr < 1.0:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.c - b.c) > tol or not _after_dn(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.45, "BULL", b.body / max(atr, 1e-9)


def p_meeting_lines_bear(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.05 * max(atr, 1e-9)
    if a.direction != 1 or b.direction != -1 or a.body_atr < 1.0:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.c - b.c) > tol or not _after_up(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.45, "BEAR", b.body / max(atr, 1e-9)


def p_kicking_bull(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or not a.is_marubozu or b.direction != 1 or not b.is_marubozu:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_up(a, b):
        return 0.0, "NEUTRAL", 0.0
    return 0.9, "BULL", b.body / max(atr, 1e-9)


def p_kicking_bear(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != 1 or not a.is_marubozu or b.direction != -1 or not b.is_marubozu:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_down(a, b):
        return 0.0, "NEUTRAL", 0.0
    return 0.9, "BEAR", b.body / max(atr, 1e-9)


def p_separating_lines_bull(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.05 * max(atr, 1e-9)
    if a.direction != -1 or b.direction != 1 or not b.is_marubozu:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.o - b.o) > tol:
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BULL", b.body / max(atr, 1e-9)


def p_separating_lines_bear(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.05 * max(atr, 1e-9)
    if a.direction != 1 or b.direction != -1 or not b.is_marubozu:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.o - b.o) > tol:
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BEAR", b.body / max(atr, 1e-9)


def p_on_neck(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.05 * max(atr, 1e-9)
    if a.direction != -1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if b.c >= a.l + tol:   # close AT the prior low = weak bounce, continuation
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.4, "BEAR", b.body / max(atr, 1e-9)


def p_in_neck(w, t, atr):
    a, b = w[-2], w[-1]
    tol = 0.05 * max(atr, 1e-9)
    if a.direction != -1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if abs(b.c - a.c) > tol:
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.4, "BEAR", b.body / max(atr, 1e-9)


def p_thrusting(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    mid = (a.o + a.c) / 2.0
    if not (a.c < b.c < mid):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.4, "BEAR", b.body / max(atr, 1e-9)


# ── 3-CANDLE ────────────────────────────────────────────────────────────────

def p_morning_star(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != -1 or a.body_atr < 0.7:
        return 0.0, "NEUTRAL", 0.0
    if not b.is_small:
        return 0.0, "NEUTRAL", 0.0
    if b.c > a.c + 0.1 * max(atr, 1e-9):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= (a.o + a.c) / 2.0:
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.5 + 0.15 * c.body_atr), "BULL", (a.o - b.l + c.c - c.o) / max(atr, 1e-9)


def p_evening_star(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 0.7:
        return 0.0, "NEUTRAL", 0.0
    if not b.is_small:
        return 0.0, "NEUTRAL", 0.0
    if b.l < a.l - 0.1 * max(atr, 1e-9):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1 or c.c >= (a.o + a.c) / 2.0:
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.5 + 0.15 * c.body_atr), "BEAR", (b.h - a.o + c.o - c.c) / max(atr, 1e-9)


def p_morning_doji_star(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != -1 or a.body_atr < 0.8 or not b.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if b.c > a.c - 0.05 * max(atr, 1e-9):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= (a.o + a.c) / 2.0:
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.6 + 0.1 * c.body_atr), "BULL", (a.o - b.l) / max(atr, 1e-9)


def p_evening_doji_star(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 0.8 or not b.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if b.l < a.l + 0.05 * max(atr, 1e-9):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1 or c.c >= (a.o + a.c) / 2.0:
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return min(1.0, 0.6 + 0.1 * c.body_atr), "BEAR", (b.h - a.o) / max(atr, 1e-9)


def p_three_white_soldiers(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    for x in (a, b, c):
        if x.direction != 1 or x.body_ratio < 0.55:
            return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.c and c.c > b.c):
        return 0.0, "NEUTRAL", 0.0
    if not (b.o > a.o and c.o > b.o):
        return 0.0, "NEUTRAL", 0.0
    # each opens inside prior body and closes higher
    if c.up_ratio > 0.35:
        return 0.0, "NEUTRAL", 0.0
    g = 0.4 + 0.2 * min(a.body_atr + b.body_atr + c.body_atr, 4.5) / 4.5
    return min(1.0, g), "BULL", (c.c - a.o) / max(atr, 1e-9)


def p_three_black_crows(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    for x in (a, b, c):
        if x.direction != -1 or x.body_ratio < 0.55:
            return 0.0, "NEUTRAL", 0.0
    if not (b.c < a.c and c.c < b.c):
        return 0.0, "NEUTRAL", 0.0
    if not (b.o < a.o and c.o < b.o):
        return 0.0, "NEUTRAL", 0.0
    if c.lo_ratio > 0.35:
        return 0.0, "NEUTRAL", 0.0
    g = 0.4 + 0.2 * min(a.body_atr + b.body_atr + c.body_atr, 4.5) / 4.5
    return min(1.0, g), "BEAR", (a.o - c.c) / max(atr, 1e-9)


def p_three_inside_up(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != -1 or a.body_atr < 0.7:
        return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l > a.l and b.direction == 1):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= a.o:
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.55, "BULL", c.body / max(atr, 1e-9)


def p_three_inside_down(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 0.7:
        return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l > a.l and b.direction == -1):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1 or c.c >= a.o:
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.55, "BEAR", c.body / max(atr, 1e-9)


def p_three_outside_up(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != -1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.o and b.o < a.c):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= b.c:
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BULL", (b.body + c.body) / max(atr, 1e-9)


def p_three_outside_down(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != 1 or b.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if not (b.c < a.o and b.o > a.c):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1 or c.c >= b.c:
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BEAR", (b.body + c.body) / max(atr, 1e-9)


def p_three_stars_south(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    for x in (a, b, c):
        if not x.is_doji and x.body_ratio > 0.2:
            return 0.0, "NEUTRAL", 0.0
    if not (b.l < a.l and c.l > b.l and c.l < a.l):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BULL", (a.h - b.l) / max(atr, 1e-9)


def p_identical_three_crows(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    tol = 0.03 * max(atr, 1e-9)
    for x in (a, b, c):
        if x.direction != -1 or x.body_ratio < 0.6:
            return 0.0, "NEUTRAL", 0.0
    if not (abs(a.o - b.o) < tol and abs(b.o - c.o) < tol):
        return 0.0, "NEUTRAL", 0.0
    if not (b.c < a.c and c.c < b.c) or not _after_up(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BEAR", (a.o - c.c) / max(atr, 1e-9)


def p_deliberation(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    for x in (a, b, c):
        if x.direction != 1 or x.body_ratio < 0.6:
            return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.c and c.c > b.c):
        return 0.0, "NEUTRAL", 0.0
    if not (c.body < 0.6 * b.body or c.up_ratio > 0.3):
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.45, "BEAR", (c.c - a.o) / max(atr, 1e-9)


def p_advance_block(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    for x in (a, b, c):
        if x.direction != 1:
            return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.c and c.c > b.c):
        return 0.0, "NEUTRAL", 0.0
    # weakening bodies + growing upper wicks
    if not (b.body <= a.body * 1.05 and c.body <= b.body * 1.05):
        return 0.0, "NEUTRAL", 0.0
    if not (c.up_ratio > 0.25 and c.lo_ratio < 0.15):
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.45, "BEAR", (c.c - a.o) / max(atr, 1e-9)


def p_abandoned_baby_bull(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != -1 or not b.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_down(a, b) or not _gap_up(b, c):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    return 0.9, "BULL", (a.c - b.l + c.c - b.h) / max(atr, 1e-9)


def p_abandoned_baby_bear(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != 1 or not b.is_doji:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_up(a, b) or not _gap_down(b, c):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    return 0.9, "BEAR", (b.h - a.c + c.o - c.c) / max(atr, 1e-9)


def p_tri_star_bull(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    for x in (a, b, c):
        if not x.is_doji:
            return 0.0, "NEUTRAL", 0.0
    if not (b.h < a.h and b.l < a.l and c.h > b.h and c.l > b.l):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BULL", (a.h - b.l) / max(atr, 1e-9)


def p_tri_star_bear(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    for x in (a, b, c):
        if not x.is_doji:
            return 0.0, "NEUTRAL", 0.0
    if not (b.h > a.h and b.l > a.l and c.h < b.h and c.l < b.l):
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BEAR", (b.h - a.l) / max(atr, 1e-9)


def p_stick_sandwich(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    tol = 0.08 * max(atr, 1e-9)
    if a.direction != -1 or b.direction != 1 or c.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if abs(a.c - c.c) > tol:
        return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.c + 0.3 * max(atr, 1e-9)):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.6):
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BULL", b.body / max(atr, 1e-9)


def p_upside_gap_two_crows(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != 1 or b.direction != -1 or c.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if not (_gap_up(a, b) and b.o > c.h):
        return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.c and a.c < c.c < b.o):
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.55, "BEAR", (b.h - a.c) / max(atr, 1e-9)


def p_upside_tasuki_gap(w, t, atr):
    """Upside Gap Three Methods — bullish continuation."""
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != 1 or b.direction != 1 or c.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_up(a, b):
        return 0.0, "NEUTRAL", 0.0
    if not (b.o > a.o and c.o > b.c):
        return 0.0, "NEUTRAL", 0.0
    if not (c.c > a.c and c.c < b.o):
        return 0.0, "NEUTRAL", 0.0
    return 0.55, "BULL", (c.c - a.o) / max(atr, 1e-9)


def p_downside_tasuki_gap(w, t, atr):
    a, b, c = w[-3], w[-2], w[-1]
    if a.direction != -1 or b.direction != -1 or c.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_down(a, b):
        return 0.0, "NEUTRAL", 0.0
    if not (b.o < a.o and c.o < b.c):
        return 0.0, "NEUTRAL", 0.0
    if not (c.c < a.c and c.c > b.o):
        return 0.0, "NEUTRAL", 0.0
    return 0.55, "BEAR", (a.o - c.c) / max(atr, 1e-9)


# ── 4-5+ CANDLE ─────────────────────────────────────────────────────────────

def p_rising_three_methods(w, t, atr):
    a, b1, b2, b3, c = w[-5], w[-4], w[-3], w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 0.9:
        return 0.0, "NEUTRAL", 0.0
    for x in (b1, b2, b3):
        if x.direction != -1 or x.body > a.body * 0.45:
            return 0.0, "NEUTRAL", 0.0
    if not (b1.l > a.l and b3.h < a.h):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= a.c:
        return 0.0, "NEUTRAL", 0.0
    return 0.65, "BULL", (c.c - a.o) / max(atr, 1e-9)


def p_falling_three_methods(w, t, atr):
    a, b1, b2, b3, c = w[-5], w[-4], w[-3], w[-2], w[-1]
    if a.direction != -1 or a.body_atr < 0.9:
        return 0.0, "NEUTRAL", 0.0
    for x in (b1, b2, b3):
        if x.direction != 1 or x.body > a.body * 0.45:
            return 0.0, "NEUTRAL", 0.0
    if not (b1.h < a.h and b3.l > a.l):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1 or c.c >= a.c:
        return 0.0, "NEUTRAL", 0.0
    return 0.65, "BEAR", (a.o - c.c) / max(atr, 1e-9)


def p_mat_hold(w, t, atr):
    a, b1, b2, b3, c = w[-5], w[-4], w[-3], w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 0.9:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_up(a, b1):
        return 0.0, "NEUTRAL", 0.0
    for x in (b1, b2, b3):
        if x.direction != -1 or x.body > a.body * 0.5:
            return 0.0, "NEUTRAL", 0.0
    if not (b3.l > a.c - 0.1 * max(atr, 1e-9)):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= b1.h:
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BULL", (c.c - a.o) / max(atr, 1e-9)


def p_rising_window(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != 1 or b.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_up(a, b):
        return 0.0, "NEUTRAL", 0.0
    if b.lo_ratio > 0.25:   # window defended: no deep retrace
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BULL", (b.o - a.h) / max(atr, 1e-9)


def p_falling_window(w, t, atr):
    a, b = w[-2], w[-1]
    if a.direction != -1 or b.direction != -1:
        return 0.0, "NEUTRAL", 0.0
    if not _gap_down(a, b):
        return 0.0, "NEUTRAL", 0.0
    if b.up_ratio > 0.25:
        return 0.0, "NEUTRAL", 0.0
    return 0.5, "BEAR", (a.l - b.o) / max(atr, 1e-9)


def p_concealing_baby_swallow(w, t, atr):
    a, b, c, d = w[-4], w[-3], w[-2], w[-1]
    for x in (a, b):
        if x.direction != -1 or x.body_ratio < 0.7:
            return 0.0, "NEUTRAL", 0.0
    if not _gap_down(a, b):
        return 0.0, "NEUTRAL", 0.0
    # two small-bodied gap-down candles hidden inside b's range
    for x in (c, d):
        if x.direction != -1 or x.body_ratio > 0.35:
            return 0.0, "NEUTRAL", 0.0
    if not (c.h <= b.h and d.h <= b.h):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.7, "BULL", (a.o - d.c) / max(atr, 1e-9)


def p_breakaway_bull(w, t, atr):
    a, b1, b2, b3, c = w[-5], w[-4], w[-3], w[-2], w[-1]
    if a.direction != -1 or a.body_atr < 0.7:
        return 0.0, "NEUTRAL", 0.0
    if b1.direction != -1 or not _gap_down(a, b1):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= a.c:
        return 0.0, "NEUTRAL", 0.0
    # the recovery must close INTO but not beyond the gap
    if not (c.c < b1.o):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.55, "BULL", (a.o - min(b1.l, b2.l, b3.l) + c.body) / max(atr, 1e-9)


def p_breakaway_bear(w, t, atr):
    a, b1, b2, b3, c = w[-5], w[-4], w[-3], w[-2], w[-1]
    if a.direction != 1 or a.body_atr < 0.7:
        return 0.0, "NEUTRAL", 0.0
    if b1.direction != 1 or not _gap_up(a, b1):
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1 or c.c >= a.c:
        return 0.0, "NEUTRAL", 0.0
    if not (c.c > b1.o):
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.55, "BEAR", (max(b1.h, b2.h, b3.h) - a.o + c.body) / max(atr, 1e-9)


def p_ladder_bottom(w, t, atr):
    a, b1, b2, b3, c = w[-5], w[-4], w[-3], w[-2], w[-1]
    for x in (a, b1, b2):
        if x.direction != -1 or x.body_ratio < 0.55:
            return 0.0, "NEUTRAL", 0.0
    if not (b1.c < a.c and b2.c < b1.c):
        return 0.0, "NEUTRAL", 0.0
    # b3: small-bodied doji/shadow bar at the low
    if b3.body_ratio > 0.35 or b3.l > b2.l:
        return 0.0, "NEUTRAL", 0.0
    if c.direction != 1 or c.c <= b3.h:
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BULL", (a.o - b3.l + c.body) / max(atr, 1e-9)


def p_ladder_top(w, t, atr):
    a, b1, b2, b3, c = w[-5], w[-4], w[-3], w[-2], w[-1]
    for x in (a, b1, b2):
        if x.direction != 1 or x.body_ratio < 0.55:
            return 0.0, "NEUTRAL", 0.0
    if not (b1.c > a.c and b2.c > b1.c):
        return 0.0, "NEUTRAL", 0.0
    if b3.body_ratio > 0.35 or b3.h < b2.h:
        return 0.0, "NEUTRAL", 0.0
    if c.direction != -1 or c.c >= b3.l:
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 1.0):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BEAR", (b3.h - a.o + c.body) / max(atr, 1e-9)


def p_three_line_strike(w, t, atr):
    """Three Line Strike (4C): three soldiers/crows then one huge counter
    engulfing all three — statistically a CONTINUATION signal."""
    a, b, c, d = w[-4], w[-3], w[-2], w[-1]
    if a.direction != -1 and b.direction != -1 and c.direction != -1:
        pass
    else:
        return 0.0, "NEUTRAL", 0.0
    if not (b.c < a.c and c.c < b.c):
        return 0.0, "NEUTRAL", 0.0
    if d.direction != 1 or not (d.c > a.o and d.o < c.c):
        return 0.0, "NEUTRAL", 0.0
    if not _after_dn(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BEAR", d.body / max(atr, 1e-9)


def p_three_line_strike_bull_inv(w, t, atr):
    a, b, c, d = w[-4], w[-3], w[-2], w[-1]
    if a.direction != 1 or b.direction != 1 or c.direction != 1:
        return 0.0, "NEUTRAL", 0.0
    if not (b.c > a.c and c.c > b.c):
        return 0.0, "NEUTRAL", 0.0
    if d.direction != -1 or not (d.c < a.o and d.o > c.c):
        return 0.0, "NEUTRAL", 0.0
    if not _after_up(w, t, 0.8):
        return 0.0, "NEUTRAL", 0.0
    return 0.6, "BULL", d.body / max(atr, 1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# REGISTRY — name -> (detector, family, span)
# ─────────────────────────────────────────────────────────────────────────────

_REGISTRY: List[Dict[str, Any]] = [
    # 1-candle
    dict(fn=p_doji,                    name="DOJI",                 family="INDECISION",   span=1),
    dict(fn=p_dragonfly_doji,          name="DRAGONFLY_DOJI",       family="REVERSAL",     span=1),
    dict(fn=p_gravestone_doji,         name="GRAVESTONE_DOJI",      family="REVERSAL",     span=1),
    dict(fn=p_long_legged_doji,        name="LONG_LEGGED_DOJI",     family="INDECISION",   span=1),
    dict(fn=p_four_price_doji,         name="FOUR_PRICE_DOJI",      family="INDECISION",   span=1),
    dict(fn=p_spinning_top,            name="SPINNING_TOP",         family="INDECISION",   span=1),
    dict(fn=p_marubozu_bull,           name="MARUBOZU_BULL",        family="CONTINUATION", span=1),
    dict(fn=p_marubozu_bear,           name="MARUBOZU_BEAR",        family="CONTINUATION", span=1),
    dict(fn=p_hammer,                  name="HAMMER",               family="REVERSAL",     span=1),
    dict(fn=p_inverted_hammer,         name="INVERTED_HAMMER",      family="REVERSAL",     span=1),
    dict(fn=p_hanging_man,             name="HANGING_MAN",          family="REVERSAL",     span=1),
    dict(fn=p_shooting_star,           name="SHOOTING_STAR",        family="REVERSAL",     span=1),
    # 2-candle
    dict(fn=p_bull_engulfing,          name="BULL_ENGULFING",       family="REVERSAL",     span=2),
    dict(fn=p_bear_engulfing,          name="BEAR_ENGULFING",       family="REVERSAL",     span=2),
    dict(fn=p_bull_harami,             name="BULL_HARAMI",          family="REVERSAL",     span=2),
    dict(fn=p_bear_harami,             name="BEAR_HARAMI",          family="REVERSAL",     span=2),
    dict(fn=p_harami_cross_bull,       name="HARAMI_CROSS_BULL",    family="REVERSAL",     span=2),
    dict(fn=p_harami_cross_bear,       name="HARAMI_CROSS_BEAR",    family="REVERSAL",     span=2),
    dict(fn=p_piercing_line,           name="PIERCING_LINE",        family="REVERSAL",     span=2),
    dict(fn=p_dark_cloud_cover,        name="DARK_CLOUD_COVER",     family="REVERSAL",     span=2),
    dict(fn=p_tweezer_bottom,          name="TWEEZER_BOTTOM",       family="REVERSAL",     span=2),
    dict(fn=p_tweezer_top,             name="TWEEZER_TOP",          family="REVERSAL",     span=2),
    dict(fn=p_matching_low,            name="MATCHING_LOW",         family="REVERSAL",     span=2),
    dict(fn=p_matching_high,           name="MATCHING_HIGH",        family="REVERSAL",     span=2),
    dict(fn=p_homing_pigeon,           name="HOMING_PIGEON",        family="REVERSAL",     span=2),
    dict(fn=p_meeting_lines_bull,      name="MEETING_LINES_BULL",   family="REVERSAL",     span=2),
    dict(fn=p_meeting_lines_bear,      name="MEETING_LINES_BEAR",   family="REVERSAL",     span=2),
    dict(fn=p_kicking_bull,            name="KICKING_BULL",         family="REVERSAL",     span=2),
    dict(fn=p_kicking_bear,            name="KICKING_BEAR",         family="REVERSAL",     span=2),
    dict(fn=p_separating_lines_bull,   name="SEPARATING_LINES_BULL",family="CONTINUATION", span=2),
    dict(fn=p_separating_lines_bear,   name="SEPARATING_LINES_BEAR",family="CONTINUATION", span=2),
    dict(fn=p_on_neck,                 name="ON_NECK",              family="CONTINUATION", span=2),
    dict(fn=p_in_neck,                 name="IN_NECK",              family="CONTINUATION", span=2),
    dict(fn=p_thrusting,               name="THRUSTING",            family="CONTINUATION", span=2),
    # 3-candle
    dict(fn=p_morning_star,            name="MORNING_STAR",         family="REVERSAL",     span=3),
    dict(fn=p_evening_star,            name="EVENING_STAR",         family="REVERSAL",     span=3),
    dict(fn=p_morning_doji_star,       name="MORNING_DOJI_STAR",    family="REVERSAL",     span=3),
    dict(fn=p_evening_doji_star,       name="EVENING_DOJI_STAR",    family="REVERSAL",     span=3),
    dict(fn=p_three_white_soldiers,    name="THREE_WHITE_SOLDIERS", family="REVERSAL",     span=3),
    dict(fn=p_three_black_crows,       name="THREE_BLACK_CROWS",    family="REVERSAL",     span=3),
    dict(fn=p_three_inside_up,         name="THREE_INSIDE_UP",      family="REVERSAL",     span=3),
    dict(fn=p_three_inside_down,       name="THREE_INSIDE_DOWN",    family="REVERSAL",     span=3),
    dict(fn=p_three_outside_up,        name="THREE_OUTSIDE_UP",     family="REVERSAL",     span=3),
    dict(fn=p_three_outside_down,      name="THREE_OUTSIDE_DOWN",   family="REVERSAL",     span=3),
    dict(fn=p_three_stars_south,       name="THREE_STARS_SOUTH",    family="REVERSAL",     span=3),
    dict(fn=p_identical_three_crows,   name="IDENTICAL_THREE_CROWS",family="REVERSAL",     span=3),
    dict(fn=p_deliberation,            name="DELIBERATION",         family="REVERSAL",     span=3),
    dict(fn=p_advance_block,           name="ADVANCE_BLOCK",        family="REVERSAL",     span=3),
    dict(fn=p_abandoned_baby_bull,     name="ABANDONED_BABY_BULL",  family="REVERSAL",     span=3),
    dict(fn=p_abandoned_baby_bear,     name="ABANDONED_BABY_BEAR",  family="REVERSAL",     span=3),
    dict(fn=p_tri_star_bull,           name="TRI_STAR_BULL",        family="REVERSAL",     span=3),
    dict(fn=p_tri_star_bear,           name="TRI_STAR_BEAR",        family="REVERSAL",     span=3),
    dict(fn=p_stick_sandwich,          name="STICK_SANDWICH",       family="REVERSAL",     span=3),
    dict(fn=p_upside_gap_two_crows,    name="UPSIDE_GAP_TWO_CROWS", family="REVERSAL",     span=3),
    dict(fn=p_upside_tasuki_gap,       name="UPSIDE_TASUKI_GAP",    family="CONTINUATION", span=3),
    dict(fn=p_downside_tasuki_gap,     name="DOWNSIDE_TASUKI_GAP",  family="CONTINUATION", span=3),
    # 4-5+ candle
    dict(fn=p_rising_three_methods,    name="RISING_THREE_METHODS", family="CONTINUATION", span=5),
    dict(fn=p_falling_three_methods,   name="FALLING_THREE_METHODS",family="CONTINUATION", span=5),
    dict(fn=p_mat_hold,                name="MAT_HOLD",             family="CONTINUATION", span=5),
    dict(fn=p_rising_window,           name="RISING_WINDOW",        family="CONTINUATION", span=2),
    dict(fn=p_falling_window,          name="FALLING_WINDOW",       family="CONTINUATION", span=2),
    dict(fn=p_concealing_baby_swallow, name="CONCEALING_BABY_SWALLOW", family="REVERSAL",  span=4),
    dict(fn=p_breakaway_bull,          name="BREAKAWAY_BULL",       family="REVERSAL",     span=5),
    dict(fn=p_breakaway_bear,          name="BREAKAWAY_BEAR",       family="REVERSAL",     span=5),
    dict(fn=p_ladder_bottom,           name="LADDER_BOTTOM",        family="REVERSAL",     span=5),
    dict(fn=p_ladder_top,              name="LADDER_TOP",           family="REVERSAL",     span=5),
    dict(fn=p_three_line_strike,       name="THREE_LINE_STRIKE",    family="CONTINUATION", span=4),
    dict(fn=p_three_line_strike_bull_inv, name="THREE_LINE_STRIKE_BULL", family="CONTINUATION", span=4),
]


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

_MAX_SPAN = 5


def library_scores(df: pd.DataFrame, i: int,
                   ctx: Optional[dict] = None) -> dict:
    """Score the full pattern library at bar i (bars <= i only — no lookahead).

    Args:
        df:  engine frame (open/high/low/close/atr columns).
        i:   current bar.
        ctx: optional context dict with per-direction axes
             {zone_score_bull/bear, extension_bull/bear, liquidity_bull/bear,
              structure_bull/bear} each 0-1 — the same axes the original
              seven detectors gate on, applied here as continuous weights.

    Returns dict:
        bull_raw / bear_raw : context-weighted library evidence per side
        hits                : all fired PatternHit dicts (evidence log)
        best_bull/best_bear : strongest hit per side
        weak_hits           : strong-geometry/context-starved hits + reasons
        n_patterns          : library size (diagnostics)
    """
    n = len(df)
    if i < 6 or i >= n:
        return _empty_result()

    op = df["open"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    atr_col = df["atr"].to_numpy(float) if "atr" in df.columns else None
    atr = float(atr_col[i]) if atr_col is not None and np.isfinite(atr_col[i]) and atr_col[i] > 0 \
        else max(hi[i] - lo[i], 1e-9)

    # Build the window (newest last)
    start = max(0, i - _MAX_SPAN + 1)
    window = [Candle.build(op[j], hi[j], lo[j], cl[j], atr)
              for j in range(start, i + 1)]
    if len(window) < 2:
        return _empty_result()
    t = _trend_ctx(window, atr, lookback=6)

    hits: List[PatternHit] = []
    bull_raw = 0.0
    bear_raw = 0.0
    cont_bull = 0.0
    cont_bear = 0.0
    for entry in _REGISTRY:
        span = entry["span"]
        if len(window) < span:
            continue
        try:
            geo, direction, span_val = entry["fn"](window, t, atr)
        except Exception:
            continue
        if geo <= 0.0:
            continue
        cw = _context_weight(ctx, direction)
        rel = _rel(entry["name"])
        score = float(np.clip(geo * cw * rel, 0.0, 1.0))
        weak = _why_weak(ctx, direction) if geo >= 0.5 and cw < 0.35 else ""
        hit = PatternHit(
            name=entry["name"], family=entry["family"], direction=direction,
            span=span, geometry=float(geo), context=cw, reliability=rel,
            score=score, span_value=float(span_val), reason_weak=weak)
        hits.append(hit)
        # FAMILY-ROUTED EVIDENCE (Oct 29): a CONTINUATION pattern
        # (marubozu, rising three methods, three-line strike, ...) is
        # evidence the leg CONTINUES -- it must never feed the reversal /
        # exhaustion pools this library exists to support. Only REVERSAL
        # patterns score bull_raw/bear_raw; continuation hits are published
        # separately as join evidence; indecision carries no direction.
        if entry["family"] == "REVERSAL":
            if direction == "BULL":
                bull_raw += 0.22 * score
            elif direction == "BEAR":
                bear_raw += 0.22 * score
        elif entry["family"] == "CONTINUATION":
            if direction == "BULL":
                cont_bull += 0.22 * score
            elif direction == "BEAR":
                cont_bear += 0.22 * score

    bull_raw = float(min(bull_raw, 1.0))
    bear_raw = float(min(bear_raw, 1.0))
    bull_hits = [h for h in hits if h.direction == "BULL"]
    bear_hits = [h for h in hits if h.direction == "BEAR"]
    best_bull = max(bull_hits, key=lambda h: h.score) if bull_hits else None
    best_bear = max(bear_hits, key=lambda h: h.score) if bear_hits else None
    weak_hits = [dict(name=h.name, direction=h.direction,
                      geometry=round(h.geometry, 3), reason=h.reason_weak)
                 for h in hits if h.reason_weak]

    return dict(
        bull_raw=bull_raw,
        bear_raw=bear_raw,
        cont_bull=float(min(cont_bull, 1.0)),
        cont_bear=float(min(cont_bear, 1.0)),
        hits=[dict(name=h.name, family=h.family, direction=h.direction,
                   geometry=round(h.geometry, 3), context=round(h.context, 3),
                   score=round(h.score, 3), span=h.span) for h in hits],
        best_bull=(dict(name=best_bull.name, score=round(best_bull.score, 3),
                        geometry=round(best_bull.geometry, 3)) if best_bull else None),
        best_bear=(dict(name=best_bear.name, score=round(best_bear.score, 3),
                        geometry=round(best_bear.geometry, 3)) if best_bear else None),
        weak_hits=weak_hits,
        n_patterns=len(_REGISTRY),
    )


def _empty_result() -> dict:
    return dict(bull_raw=0.0, bear_raw=0.0, cont_bull=0.0, cont_bear=0.0,
                hits=[], best_bull=None, best_bear=None, weak_hits=[],
                n_patterns=len(_REGISTRY))


# Counter-trend helper: library evidence AGAINST the active leg direction.
# The turning-point state reads this as exhaustion corroboration (the same
# role the original counter-trend wick-growth detector plays).
def counter_trend_evidence(lib: dict, leg_direction: str) -> float:
    """How much library evidence OPPOSES the active leg (0-1)."""
    if leg_direction == "LONG":
        return float(lib.get("bear_raw", 0.0))
    if leg_direction == "SHORT":
        return float(lib.get("bull_raw", 0.0))
    return 0.0
