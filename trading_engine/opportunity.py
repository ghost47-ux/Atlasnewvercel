"""
opportunity.py — Daily Opportunity Selector.

Scans the full session, scores every bar, selects the BEST setup.

Selection philosophy:
  - Rank all session bars by their opportunity score
  - The best score wins, but validate multi-bar coherence
  - Fall back gracefully: even a noisy day has a "best available" trade
  - Never miss a day (always select one trade per session)

Output includes:
  - Best bar index, direction, score
  - Setup tier (A/B/C/Fallback)
  - Narrative context (what story justifies this trade)
  - Risk quality score (for position sizing)
"""

import os

import numpy as np
import pandas as pd
from collections import Counter
from typing import Optional

from .config import OPPORTUNITY as CFG, SCORING as SCFG, DECISION as DCFG
from .utils import _col_arr


def _sg(df, col, i):
    """Fast exact single-cell read (Dec speed round).

    Served from a per-frame numpy column cache when the column is numeric;
    falls back to the pandas round-trip otherwise (datetime/object cols keep
    their native types so str() formatting is unchanged). Same value, no
    default substitution, no NaN coercion.
    """
    try:
        arr = _col_arr(df, col)
        if arr.dtype.kind in "fiu":
            return arr[i]
    except Exception:
        pass
    return df[col].iloc[i]

from .scoring import DynamicOpportunityScorer
from . import utils as U
from .zone_engine import ZoneEngine
from .reentry import ReentryEngine, ReentryState
from .market_read import annotate_trade as _annotate_trade, read_market as _read_market

try:
    from . import enhancement as _ENH_MOD
except Exception:
    _ENH_MOD = None

try:
    from .key_level_registry import (
        KeyLevelRegistry, LevelType, LifecycleState,
        ReactionType, ExecutionType, NarrativeChain,
    )
except ImportError:
    KeyLevelRegistry = None

try:
    from .leg_analysis import (
        overlay_average, multi_scale_overlay, detect_legs,
        compare_legs, detect_structure_levels, detect_accumulation as detect_leg_accumulation,
        find_wick_clusters,
    )
except ImportError:
    overlay_average = None
    multi_scale_overlay = None
    detect_legs = None
    compare_legs = None
    detect_structure_levels = None
    detect_leg_accumulation = None
    find_wick_clusters = None

try:
    from .narrative_engine import NarrativeEngine as _NarrativeEngine
except ImportError:
    _NarrativeEngine = None

try:
    from .institutional_flow import analyze_flow as _analyze_flow
except ImportError:
    _analyze_flow = None

try:
    from .mtf5_analysis import refine_entry_with_5m, generate_5m_entries
except ImportError:
    refine_entry_with_5m = None
    generate_5m_entries = None

try:
    from .state_memory import MarketMemory as _MarketMemory
except Exception:
    _MarketMemory = None

try:
    from .apa import update_apa as _update_apa
except Exception:
    _update_apa = None

try:
    from .staircase import (staircase_rejoin_trade as _staircase_rejoin_trade,
                            note_rejected as _staircase_note_rejected)
except Exception:
    _staircase_rejoin_trade = None
    _staircase_note_rejected = None

# ITER_34: regime majority is voted over the RECENT window (≈1 trading day),
# not the full rolling pool. The pool is up to 4000 15M bars (~60 days); voting
# over it pins the regime to the 60-day plurality (always COMPRESSION_SQUEEZE /
# BALANCED_ROTATION / RANGING), which is why every live signal was stuck in
# compression geometry. The HTF slope already uses a recent-96 window; the
# regime vote must match so the engine reads the market's CURRENT mood.
_RECENT_REGIME_BARS = 96


def _select_best_trade_candidate(candidates: list, htf_slope_pct: float = 0.5):
    """Pick the best trade candidate by tradeability, not by raw score alone."""
    ranked = []
    for score, direction, idx, detail in candidates:
        tradeability = _tradeability_score(score, detail, direction, htf_slope_pct)
        ranked.append((tradeability, score, direction, idx, detail))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not ranked:
        return None
    tradeability, score, direction, idx, detail = ranked[0]
    return score, direction, idx, detail, tradeability


def _tradeability_score(score: float, detail: dict, direction: str, htf_slope_pct: float) -> float:
    """Rank how tradeable a setup is without blocking it; higher is better."""
    if direction == "LONG":
        structure = float(detail.get("structure_long", 0.0))
        penalty = float(detail.get("long_penalty", 1.0))
        rejection = float(detail.get("rejection_long", 0.0))
        acceptance = float(detail.get("acceptance_long", 0.0))
        opposing_acceptance = float(detail.get("acceptance_short", 0.0))
        momentum = float(detail.get("momentum_long", 0.0))
        opp_penalty = float(detail.get("short_penalty", 1.0))
        struct_label = str(detail.get("struct_label", "")).upper()
    else:
        structure = float(detail.get("structure_short", 0.0))
        penalty = float(detail.get("short_penalty", 1.0))
        rejection = float(detail.get("rejection_short", 0.0))
        acceptance = float(detail.get("acceptance_short", 0.0))
        opposing_acceptance = float(detail.get("acceptance_long", 0.0))
        momentum = float(detail.get("momentum_short", 0.0))
        opp_penalty = float(detail.get("long_penalty", 1.0))
        struct_label = str(detail.get("struct_label", "")).upper()

    quality = score
    quality += 0.25 * structure
    quality += 0.08 * penalty
    quality += 0.07 * rejection
    # A rejection identifies a possible turn; acceptance and momentum prove
    # that the turn is holding.  Ranking the latter explicitly prevents the
    # selector from repeatedly choosing the first wick of a failed reversal.
    quality += 0.10 * acceptance
    quality += 0.05 * momentum
    quality -= 0.04 * max(0.0, 1.0 - opp_penalty)

    if struct_label in {"WEAK_STRUCTURE", "MIXED_STRUCTURE"}:
        quality -= 0.12 * max(0.0, 0.35 - structure)
        if acceptance < 0.45:
            quality -= 0.14 * (0.45 - acceptance)
        if acceptance < opposing_acceptance:
            quality -= 0.08 * (opposing_acceptance - acceptance)

    # ITER_24: Stronger contra-HTF penalty. 0.08 was too weak — it allowed
    # LONG bars with high structure/rejection to beat SHORT bars with moderate
    # scores even when HTF was strongly bearish (07-12: htf=0.245, LONG selected
    # on tradeability despite SHORT candidates having higher raw scores).
    # ITER_26: Fixed extreme-HTF tier to be mutually exclusive. Old code had
    # overlapping conditions (if <0.20 AND if <0.25 both fire for <0.20),
    # resulting in -0.65 total penalty for htf < 0.20 which is excessive and
    # violates the "no setup suppression" rule.
    # ITER_34+: 15M structure override for HTF penalty.
    # The spec says: 'structure shows what's actually happening NOW.'
    # When 15M structure confirms the trade direction despite HTF contradiction,
    # the HTF penalty should be reduced — the trader zooming into 15M sees
    # genuine structure, not just noise.
    _struct_bullish = (
        "BOS_BULLISH" in struct_label or "UPTREND" in struct_label or "MSS_BULLISH" in struct_label
    )
    _struct_bearish = (
        "BOS_BEARISH" in struct_label or "DOWNTREND" in struct_label or "MSS_BEARISH" in struct_label
    )

    if direction == "LONG" and htf_slope_pct < 0.30:
        if _struct_bullish and structure > 0.45:
            quality -= 0.08  # structure confirms LONG despite bearish HTF — mild penalty
        else:
            quality -= 0.20
            if htf_slope_pct < 0.20:
                quality -= 0.15
            elif htf_slope_pct < 0.25:
                quality -= 0.10
    elif direction == "SHORT" and htf_slope_pct > 0.70:
        if _struct_bearish and structure > 0.45:
            quality -= 0.08  # structure confirms SHORT despite bullish HTF — mild penalty
        else:
            quality -= 0.20
            if htf_slope_pct > 0.80:
                quality -= 0.15
            elif htf_slope_pct > 0.75:
                quality -= 0.10

    if penalty < 0.45 and structure < 0.25:
        quality -= 0.12
    if rejection < 0.25 and structure < 0.25:
        quality -= 0.10

    # ── ITER_34: Genuine sweep+reclaim preference ────────────────────────────
    # A real liquidity sweep whose signal bar CLOSES in the reclaim direction is
    # a high-quality reversal entry — the sweep took the opposing stops and
    # price reclaimed (08-27 bar 115: SSL_PDL sweep at the session low, close
    # BULLISH_EXPANSION, acc_l=0.58 → the correct LONG that hit TP; it kept
    # losing selection to the mid-downtrend bar 105 which had no sweep). Fake
    # reclaims (bar closes AGAINST the sweep, e.g. BEARISH_EXPANSION on a
    # bullish SSL sweep) are already dampened in scoring.py's sweep block, so
    # only confirmed reclaims reach this bonus. This is a ranking preference,
    # not a filter — the setup is still traded, just ranked higher when the
    # reclaim is confirmed by the bar's own close.
    if detail.get("sweep_reclaim", False):
        _exp_lbl_tr = str(detail.get("expansion_label", "")).upper()
        if (direction == "LONG" and "BULLISH" in _exp_lbl_tr) or \
           (direction == "SHORT" and "BEARISH" in _exp_lbl_tr):
            quality += 0.06

    return float(np.clip(quality, 0.0, 1.0))


def _build_synthetic_opposite(
    detail: dict, direction: str, score: float, htf_slope_pct: float
) -> tuple | None:
    """
    Build a synthetic opposite-direction candidate at the same bar.

    Swaps direction-specific perception fields, discounts the score (it was
    computed for the original direction), and returns
    (tradeability, adj_score, opp_dir, opp_detail) — the caller supplies the
    bar index (the exhausted bar). Returns None if detail is empty.

    Shared by the ITER_28 no-candidate path and the ITER_35 far+weak
    flip-target path so the swap list / score discount can never drift.
    """
    if not detail:
        return None
    opp_detail = dict(detail)
    for pair in [("rejection_long", "rejection_short"),
                 ("expansion_long", "expansion_short"),
                 ("acceptance_long", "acceptance_short"),
                 ("structure_long", "structure_short"),
                 ("momentum_long", "momentum_short"),
                 ("exhaustion_long", "exhaustion_short"),
                 ("imbalance_long", "imbalance_short"),
                 ("liquidity_long", "liquidity_short"),
                 ("long_penalty", "short_penalty")]:
        key_l, key_s = pair
        val_l = float(opp_detail.get(key_l, 0.5))
        val_s = float(opp_detail.get(key_s, 0.5))
        opp_detail[key_l] = val_s
        opp_detail[key_s] = val_l
    opp_dir = "LONG" if direction == "SHORT" else "SHORT"
    adj_score = score * 0.85  # discount: score was computed for original direction
    syn_tradeability = _tradeability_score(adj_score, opp_detail, opp_dir, htf_slope_pct)
    return syn_tradeability, adj_score, opp_dir, opp_detail


def _check_exhaustion_override(
    best: dict,
    candidates: list,
    htf_slope_pct: float,
) -> tuple:
    """
    Second-pass exhaustion override for the daily selection.

    Checks if the best candidate shows strong exhaustion signals (extreme
    expansion, fakeout rejection, dead-zone noise, exhausting regime).
    If confirmed, finds the best candidate in the OPPOSITE direction
    and returns it as the override selection.

    Returns:
        (exhausted: bool, opposite_best: tuple or None)
        opposite_best is the best opposite-direction candidate as
        (tradeability, score, direction, idx, detail)
    """
    detail = best.get("detail", {})
    direction = best.get("direction", "LONG")
    score = best.get("score", 0.0)

    # Extract key diagnostic values
    rej_l = float(detail.get("rejection_long", 0.0))
    rej_s = float(detail.get("rejection_short", 0.0))
    acc_l = float(detail.get("acceptance_long", 0.0))
    acc_s = float(detail.get("acceptance_short", 0.0))
    exp_l = float(detail.get("expansion_long", 0.0))
    exp_s = float(detail.get("expansion_short", 0.0))
    struct_label = str(detail.get("struct_label", "")).upper()
    weak_structure = "WEAK" in struct_label or "MIXED" in struct_label
    # ITER_26: use per-bar sub_classifier from detail dict (not session-level
    # majority) so regime-specific conditions (15, 17, 19) fire for individual
    # bars even when the session majority is a different regime.
    sub_clf = str(detail.get("sub_classifier", best.get("sub_classifier", "")))
    # ── ITER_34: No second-pass override on INSUFFICIENT_HISTORY sessions ────
    # When the regime engine had too little data to classify the session (e.g.
    # the first session of a backtest window), ALL signals are degraded. The
    # exhaustion override is a second-guess of the primary read; second-guessing
    # with unreliable regime data creates wrong-direction flips (08-26:
    # INSUFFICIENT_HISTORY, flipped LONG→SHORT against BOS_BULLISH +
    # BULLISH_MOMENTUM_STRONG, but the market rallied). Trust the primary
    # selection on such days.
    if sub_clf == "INSUFFICIENT_HISTORY":
        best["_exhaustion_cond"] = 0
        return False, None
    _bar_regime = str(detail.get("main_regime", ""))
    timing = float(detail.get("timing", 0.5))
    # Momentum label (text-based, preserved in detail dict) — define early for guard
    momentum_label = str(detail.get("momentum_label", "")).upper()

    # ── STRONG STRUCTURE GUARD (Build Prompt Part C) ─────────────────────
    # Don't flip against strong structure: BOS_BULLISH + TRENDING_UP +
    # BULLISH flow should not be flipped to SHORT by exhaustion alone.
    # Same for bearish mirror. This prevents the Bar 610 failure case.
    _flow_dir = ""
    _flow_str = 0.0
    # Try to get flow from the scoring detail if available
    try:
        _flow_dir = str(detail.get("institutional_flow", "")).upper()
        _flow_str = float(detail.get("flow_strength", 0.0))
    except Exception:
        pass
    # If flow not in detail, use momentum label as proxy
    if not _flow_dir:
        if "BULLISH" in momentum_label:
            _flow_dir = "BULLISH"
            _flow_str = 0.6
        elif "BEARISH" in momentum_label:
            _flow_dir = "BEARISH"
            _flow_str = 0.6

    _strong_bull_structure = (
        ("BOS_BULLISH" in struct_label or "UPTREND" in struct_label)
        and _bar_regime == "TRENDING_UP"
        and (_flow_dir == "BULLISH" and _flow_str > 0.4
             or "BULLISH" in momentum_label)
    )
    _strong_bear_structure = (
        ("BOS_BEARISH" in struct_label or "DOWNTREND" in struct_label)
        and _bar_regime == "TRENDING_DOWN"
        and (_flow_dir == "BEARISH" and _flow_str > 0.4
             or "BEARISH" in momentum_label)
    )
    # If strong structure in the trade direction, block exhaustion flips
    if direction == "LONG" and _strong_bull_structure:
        best["_exhaustion_cond"] = 0
        return False, None  # don't flip LONG against strong bullish structure
    if direction == "SHORT" and _strong_bear_structure:
        best["_exhaustion_cond"] = 0
        return False, None  # don't flip SHORT against strong bearish structure

    # ITER_31: Use session-level htf_slope_pct for ALL HTF alignment checks.
    # The exhaustion override is a SESSION-LEVEL decision. The per-bar detail
    # dict's htf_slope defaults to 0.5 during warmup/perception, which makes
    # detail.get("htf_slope") ALWAYS return 0.5 — the fallback to htf_slope_pct
    # never triggers. Using htf_slope_pct directly gives the actual session-level
    # HTF value (e.g., 0.705 for 09-24, 0.295 for 10-08) which correctly gates
    # conditions 30/31 (fakeout detection) and 16/5 (HTF contradiction).
    htf = htf_slope_pct

    # Check for exhaustion signals
    exhausted = False

    _cond_fired = 0  # track which condition fired for viability gate

    if direction == "LONG":
        # LONG exhaustion signals:
        # 1) Extreme bullish expansion (>0.95): move already exhausted
        # ITER_36: structure guard (mirror of cond 11). Extreme bullish
        # expansion is only a capitulation when the STRUCTURE is bearish —
        # a violent bullish expansion inside a DOWNTREND/BOS_BEARISH is a
        # short-covering squeeze that reverses; the same expansion in an
        # UPTREND is genuine momentum. On MIXED/WEAK structure the
        # expansion is a continuation move, not a top.
        if exp_l > 0.95 and ("DOWNTREND" in struct_label or "BOS_BEARISH" in struct_label):
            exhausted = True; _cond_fired = 1
        # 2) Fakeout: strong bullish rejection but bearish close (acc_s > acc_l)
        #    BEARISH_MOMENTUM label confirms the bearish close is real, not a retracement.
        #    No weak_structure requirement — STRONG_BULLISH_REJECTION + BEARISH_CLOSE is
        #    a bearish engulfing signal that works regardless of structure strength.
        #    ITER_25: HTF guard tightened from 0.70→0.55. 07-23: htf=0.663 (bullish),
        #    UPTREND_HH_HL with STRONG_BULLISH_REJECTION + BEARISH_MOMENTUM was flipped
        #    LONG→SHORT causing -7.31 loss. Counterfactual LONG = +9.01. When HTF is
        #    bullish (>0.55), a bearish close is a retracement in an uptrend, not a reversal.
        elif rej_l > 0.70 and acc_s > acc_l + 0.15 \
             and "BEARISH" in momentum_label and htf < 0.55:
            exhausted = True; _cond_fired = 2
        # 3) Dead zone: expansion in dead zone is noise
        elif timing < 0.20 and exp_l > 0.70:
            exhausted = True; _cond_fired = 3
        # 4) Exhausted BOS: BOS_BULLISH = false breakout
        #    ITER_27: Modified — In CS+RANGING, ANY BOS_BULLISH is a boundary
        #    trap because the squeeze has no room for follow-through past the
        #    range boundary. The original condition checked exp_l > 0.75 and
        #    acc_l > acc_s which misses cases where the BOS has strong acceptance
        #    (acc_l >> acc_s) but still fails because the squeezed range caps
        #    the move (08-14: acc_l=0.80, MFE=2.14 — barely any follow-through).
        #
        #    IMPORTANT: The elif uses a COMPOUND condition so that when BOS_BULLISH
        #    is present but NEITHER sub-condition matches (not CS+RANGING AND not
        #    exp_l/acc confirmation), the elif evaluates to False and the chain
        #    continues to later conditions (5, 24, 6, etc.) instead of being consumed.
        #    ITER_32: Added HTF guard for cond 25. Root cause (09-05): cond 25 fired
        #    with htf=0.7725 (STRONGLY BULLISH). When HTF is bullish and the squeeze
        #    shows BOS_BULLISH, the breakout is VALID because the higher timeframe
        #    supports the upside break. Only flag as exhaustion when HTF does NOT
        #    confirm the direction (htf < 0.55).
        #    IMPORTANT: The HTF guard MUST stay in the OUTER elif condition (not an
        #    inner if-block). Otherwise, when htf >= 0.55 the elif still CONSUMES
        #    the BOS_BULLISH case and later conditions (32, 5, 24, 6...) are never
        #    evaluated — silently swallowing valid exhaustion signals.
        elif "BOS_BULLISH" in struct_label and (
            (sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" and htf < 0.55)
            or (exp_l > 0.75 and acc_l > acc_s)
        ):
            if sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING":
                # CS+RANGING: BOS_BULLISH is a boundary trap ONLY when HTF
                # doesn't confirm (htf < 0.55). When HTF is bullish (>= 0.55),
                # the squeeze breakout aligns with HTF and is valid.
                exhausted = True; _cond_fired = 25
            else:
                # Original: high expansion + acc acceptance = false breakout
                exhausted = True; _cond_fired = 4
        # ── ITER_29: Fakeout detection for LONG (strong rejection, weak acceptance) ──
        # Root cause (08-26): LONG selected with rej_l=0.854, acc_l=0.259 — the
        # market strongly rejected going lower but buyers couldn't sustain. This
        # is a classic fakeout: strong rejection wick without follow-through.
        # HTF guard (htf < 0.55): don't flip when HTF is strongly bullish because
        # the rejection is genuine buying momentum in an uptrend (09-12: rej_l=0.90,
        # acc_l=0.713 with htf=0.798 was a win — strong BITCh acceptance confirmed).
        # Works without HTF data (htf=0.5 for warmup sessions) because neutral HTF
        # doesn't disable the condition (htf=0.5 < 0.55).
        elif rej_l > 0.70 and acc_l < 0.30 and htf < 0.55:
            exhausted = True; _cond_fired = 30
        # ── ITER_29: Opposite rejection excessive for LONG (market wants SHORT) ──
        # Root cause (09-04): rej_s=0.933 (extreme bearish rejection) on LONG
        # trade in COMPRESSION_SQUEEZE+UPTREND_HH_HL. The market was strongly
        # rejecting further upside (sellers overwhelming buyers) but the bot
        # went LONG anyway. Flip SHORT when opposite rejection is excessive.
        # acc_l < 0.50 guard: only flip if LONG acceptance isn't confirming.
        # ITER_32 NOTE: NO HTF guard here. Loss analysis showed the cond 32
        # flip on 09-04 (htf=0.78 bullish) was directionally CORRECT — the
        # market dropped and the SHORT would have won if filled (MISSED = $0,
        # positive missed_pnl). Adding an HTF guard forced LONG which lost
        # -37.80. Extreme opposite rejection (>0.90) IS a reversal signal
        # even against HTF; the earlier execution fix (MARKET for flipped
        # trades) handles the fill. HTF guards belong only on CS+RANGING
        # boundary-trap conditions (25/26/27/28) which were empirically wrong.
        elif rej_s > 0.90 and acc_l < 0.50:
            exhausted = True; _cond_fired = 32
        # 5) HTF contradiction: LONG selected in bearish HTF
        elif htf < 0.30:
            exhausted = True; _cond_fired = 5        # ── ITER_26: COMPRESSION_SQUEEZE+RANGING + slightly bearish HTF ──
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and htf < 0.40 and rej_l > 0.80:
            exhausted = True; _cond_fired = 24

        # ── ITER_32: HTF guard for cond 26/27 (CS+RANGING + liquidity asymmetry) ──
        # Root cause (09-03): cond 26 fired with htf=0.7375 (BULLISH). When HTF is
        # bullish, liquidity asymmetry (liq_long >> liq_short) supports the LONG
        # direction — the BOS break aligns with HTF. Only flag as exhaustion when
        # HTF does NOT confirm the direction (htf < 0.55 for LONG→SHORT flips).
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and ("BOS_BULLISH" in struct_label or "BOS_BEARISH" in struct_label) \
             and float(detail.get("liquidity_long", 0.5)) > 0.95 \
             and float(detail.get("liquidity_short", 0.5)) < 0.05 \
             and htf < 0.55:
            exhausted = True; _cond_fired = 26
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and ("BOS_BULLISH" in struct_label or "BOS_BEARISH" in struct_label) \
             and float(detail.get("liquidity_long", 0.5)) < 0.05 \
             and float(detail.get("liquidity_short", 0.5)) > 0.95 \
             and htf < 0.55:
            exhausted = True; _cond_fired = 27

        # 6) Sweep trap: strong rejection coming from sweep + reclaim in weak structure
        elif rej_l > 0.50 and detail.get("sweep_reclaim", False) and exp_l > 0.70 \
             and weak_structure:
            exhausted = True; _cond_fired = 6
        # ── ITER_26: DOWNTREND + bearish HTF + strong bullish rejection = bounce ──
        elif "DOWNTREND" in struct_label and htf < 0.40 and rej_l > 0.80:
            exhausted = True; _cond_fired = 18
        # ── ITER_26: DECELERATING_EXHAUSTING + extreme bullish rejection ─────
        # NOTE (ITER_32): The old CS+RANGING+liquidity-asymmetry cond 26/27 block
        # was REMOVED here because the guarded versions now live EARLIER in the
        # elif chain (see the ITER_32 guarded cond 26/27 block above cond 6).
        # Leaving both copies let htf >= 0.55 fall through the guarded block and
        # hit the unguarded duplicate, defeating the HTF guard (09-03/09-05).
        elif sub_clf == "DECELERATING_EXHAUSTING" and rej_l > 0.80:
            exhausted = True; _cond_fired = 17

    else:  # SHORT
        # 1) Extreme bearish expansion (>0.95): move already exhausted
        # ITER_36: structure guard (mirror of cond 1). Extreme bearish
        # expansion is only a capitulation when the STRUCTURE is bullish —
        # 09-11 (UPTREND_HH_HL, exp_s=0.99, htf=0.253) the flush at the
        # session low reversed and the LONG won +8.83. On 10-08 the same
        # exp_s>0.95 fired on MIXED_STRUCTURE (no bullish structure), the
        # flip SHORT→LONG entered and lost -6.00 while the SHORT would have
        # won (market fell 31 points). On weak/mixed structure an extreme
        # bearish expansion is a continuation breakdown, not a top.
        if exp_s > 0.95 and ("UPTREND" in struct_label or "BOS_BULLISH" in struct_label):
            exhausted = True; _cond_fired = 11
        # 2) Fakeout: strong bearish rejection but bullish close (acc_l > acc_s)
        #    BULLISH_MOMENTUM label confirms the bullish close is real.
        #    No weak_structure requirement — same reasoning as LONG side.
        #    ITER_25: HTF guard tightened from 0.30→0.45 (symmetry with LONG side 0.55).
        #    Don't flip SHORT→LONG when HTF is only mildly bearish (0.30-0.45).
        #    Genuine fakeouts need HTF to be clearly non-bearish (> 0.45).
        elif rej_s > 0.70 and acc_l > acc_s + 0.15 \
             and "BULLISH" in momentum_label and htf > 0.45:
            exhausted = True; _cond_fired = 12
        # 3) Dead zone: expansion in dead zone is noise
        elif timing < 0.20 and exp_s > 0.70:
            exhausted = True; _cond_fired = 13
        # 4) Exhausted BOS: BOS_BEARISH = false breakout
        #    ITER_27: Modified — symmetric to LONG-side BOS_BULLISH handling.
        #    In CS+RANGING, ANY BOS_BEARISH is a boundary trap — the squeeze
        #    at the range low means the bearish breakout has no room to continue.
        #    Same compound-elif pattern: preserves elif chain when neither
        #    sub-condition matches (see LONG-side comment for details).
        #    ITER_32: Added HTF guard for cond 28. Symmetric to cond 25 fix.
        #    When HTF is bearish (htf < 0.45), the bearish break aligns with the
        #    higher timeframe and is VALID → don't flip. Only flag as exhaustion
        #    when HTF does NOT confirm bearish (htf > 0.45 = bullish/neutral).
        #    IMPORTANT: HTF guard stays in the OUTER elif condition (not inner
        #    if-block) so the elif chain continues when the guard blocks the flip.
        elif "BOS_BEARISH" in struct_label and (
            (sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" and htf > 0.45)
            or (exp_s > 0.75 and acc_s > acc_l)
        ):
            if sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING":
                # CS+RANGING: BOS_BEARISH is a boundary trap ONLY when HTF
                # doesn't confirm the bearish direction (htf > 0.45 = NOT bearish).
                exhausted = True; _cond_fired = 28
            else:
                # Original: high expansion + acc acceptance = false breakout
                exhausted = True; _cond_fired = 14
        # ── ITER_29: Fakeout detection for SHORT (strong rejection, weak acceptance) ──
        # Symmetric to LONG-side fakeout: strong bearish rejection without bearish
        # acceptance means sellers couldn't sustain the move. HTF guard: don't flip
        # when HTF is strongly bearish (htf < 0.45) because the rejection is genuine
        # selling momentum in a downtrend (09-17: rej_s=0.743, acc_s=0.085 with
        # htf=0.215 was a win — bearish HTF confirmed SHORT direction).
        elif rej_s > 0.70 and acc_s < 0.30 and htf > 0.45:
            exhausted = True; _cond_fired = 31
        # ── ITER_29: Opposite rejection excessive for SHORT (market wants LONG) ──
        # Root cause (09-06): rej_l=0.909 (extreme bullish rejection) on SHORT
        # trade in COMPRESSION_SQUEEZE+WEAK_STRUCTURE. The market was strongly
        # rejecting further downside (buyers stepping in). Flip LONG when
        # opposite rejection is excessive.
        # acc_s < 0.50 guard: only flip if SHORT acceptance isn't confirming.
        # ITER_32 NOTE: NO HTF guard here. Symmetric to cond 32 — the cond 33
        # flip on 09-06 (htf=0.145 bearish) was directionally CORRECT. Adding
        # an HTF guard forced SHORT which lost -6.27. Extreme opposite rejection
        # IS a reversal signal even against HTF. HTF guards only on CS+RANGING
        # boundary-trap conditions (25/26/27/28).
        elif rej_l > 0.90 and acc_s < 0.50:
            exhausted = True; _cond_fired = 33
        # ── ITER_35: SSL sweep+reclaim in UPTREND = bullish demand grab ─────
        # Root cause (09-18): SHORT selected at an SSL_PDL sweep+reclaim bar
        # (UPTREND_HH_HL, liq_l=1.0 >> liq_s=0.48) that closed BEARISH_EXPANSION
        # (exp_s=0.85, acc_s=0.78). The ITER_34 fake-reclaim guard dampened
        # LONG on the bearish close, letting SHORT win — but an SSL (sell-side)
        # sweep+reclaim in an UPTREND structure is a DEMAND GRAB: price swept
        # sell-side stops below the PDL and reclaimed, then rallied +11 points.
        # Flip SHORT→LONG to buy the grab (09-18: flipped LONG hit TP +6.67
        # vs SHORT SL -5.12). This is the mirror of cond 6 (LONG sweep trap).
        elif ("UPTREND" in struct_label or "BOS_BULLISH" in struct_label) \
             and detail.get("sweep_reclaim", False) \
             and float(detail.get("liquidity_long", 0.0)) >= float(detail.get("liquidity_short", 0.0)):
            exhausted = True; _cond_fired = 36
        # ── ITER_36: SSL sweep+reclaim = sell-side liquidity grab → flip ────
        # Root cause (10-14): SHORT selected at an SSL_SWING_LOW sweep+reclaim
        # bar (DOWNTREND_LH_LL, rej_l=0.71, liq_l=1.0 >> liq_s=0.25). Cond 36
        # only fires on UPTREND/BOS_BULLISH structures, so this DOWNTREND
        # demand grab was missed: price swept sell-side stops below the swing
        # low and reclaimed, then rallied +22 points (counterfactual LONG
        # +19.82 vs SHORT SL -17.97). The distinguishing evidence: an SSL
        # (sell-side) sweep whose bar CLOSES above the swept level (reclaim)
        # with strong bullish rejection (rej_l >= 0.60) and demand-side
        # liquidity dominance is a demand grab regardless of structure label —
        # the final flush at the lows. Symmetric to cond 36 but for bearish-
        # structure bars where buyers absorb the sweep.
        elif "SSL" in str(detail.get("sweep_type", "")) \
             and detail.get("sweep_reclaim", False) \
             and float(detail.get("rejection_long", 0.0)) >= 0.60 \
             and float(detail.get("liquidity_long", 0.0)) >= float(detail.get("liquidity_short", 0.0)):
            exhausted = True; _cond_fired = 37
        # 5) DECELERATING_EXHAUSTING + extreme rejection: final gasp
        #    The market is decelerating — the move is exhausting, not pausing.
        #    Flip to opposite direction for a mean-reversion trade.
        #    07-19: flipped SHORT→LONG improved from -48.07 to -2.94.
        elif sub_clf == "DECELERATING_EXHAUSTING" and rej_s > 0.80:
            exhausted = True; _cond_fired = 15
        # ── ITER_26: DECELERATING_EXHAUSTING + BOS_BULLISH counter-trend SHORT ──
        # Root cause (08-17): SHORT selected in TRENDING_UP regime with
        # BOS_BULLISH structure and BULLISH_MOMENTUM. The bot chose SHORT
        # because HTF was bearish (0.266) and the DECELERATING_EXHAUSTING
        # regime suggested trend exhaustion. But the market was still
        # making higher highs (BOS_BULLISH) with bullish momentum — the
        # exhaustion was a pullback within the uptrend, not a reversal.
        #
        # When DECELERATING_EXHAUSTING appears with BOS_BULLISH (higher
        # highs forming), the "exhaustion" is a pullback, not a reversal.
        # The SHORT selection is counter-trend. Flip SHORT→LONG to follow
        # the structural direction.
        elif sub_clf == "DECELERATING_EXHAUSTING" and "BOS_BULLISH" in struct_label \
             and "BULLISH_MOMENTUM" in momentum_label:
            exhausted = True; _cond_fired = 19
        # ── ITER_28: DECELERATING_EXHAUSTING SHORT + mutual rejection exhaustion ─
        # Loss analysis (08-17): SHORT in DECELERATING_EXHAUSTING, MFE=-0.54
        # (never moved in favor). Both r_prob=0.35 and c_prob=0.25 were very
        # low — no conviction in either direction. The downtrend was exhausting
        # (DECELERATING_EXHAUSTING) but the bot selected SHORT (joined the
        # exhaustion) instead of LONG (faded the exhaustion).
        #
        # When DECELERATING_EXHAUSTING SHORT has BOTH rejection scores elevated
        # (>0.50), the market is exhausted in BOTH directions. The exhaustion
        # means the PRIOR DOWNTREND is ending — the correct trade is to FADE
        # the exhaustion by flipping to LONG.
        elif sub_clf == "DECELERATING_EXHAUSTING" and rej_s > 0.50 and rej_l > 0.50:
            exhausted = True; _cond_fired = 29
        # ── ITER_26: COMPRESSION_SQUEEZE+RANGING + neutral HTF ──────────
        # Root cause (08-14): SHORT selected in COMPRESSION_SQUEEZE+RANGING
        # with htf=0.4200 (mildly bullish). The squeeze means the range is
        # contracting — neither direction has energy for follow-through.
        # The bearish rejection (0.957) is noise within the squeeze range,
        # not a genuine directional signal.
        # When HTF is not clearly bearish (>0.40) and the regime is
        # COMPRESSION_SQUEEZE+RANGING, the SHORT direction is unreliable.
        # Flip SHORT→LONG to follow the HTF's slight bullish bias.
        # Only fires when bearish rejection is extreme (>0.80) to avoid
        # false flips on moderate rejection bars within the range.
        elif sub_clf == "COMPRESSION_SQUEEZE" and _bar_regime == "RANGING" \
             and htf > 0.40 and rej_s > 0.80:
            exhausted = True; _cond_fired = 22
        # 6) HTF contradiction: SHORT selected in bullish HTF
        elif htf > 0.70:
            exhausted = True; _cond_fired = 16

    if not exhausted:
        best["_exhaustion_cond"] = 0
        return False, None

    # Track which condition fired in best dict for caller
    best["_exhaustion_cond"] = _cond_fired

    # Find the best opposite-direction candidate
    opposite_candidates = [
        c for c in candidates
        if c[1] != direction  # opposite direction
    ]

    # Re-rank opposite candidates by tradeability
    ranked_opposite = []
    for c_score, c_dir, c_idx, c_detail in opposite_candidates:
        t = _tradeability_score(c_score, c_detail, c_dir, htf_slope_pct)
        ranked_opposite.append((t, c_score, c_dir, c_idx, c_detail))
    ranked_opposite.sort(key=lambda x: (x[0], x[1]), reverse=True)

    if not ranked_opposite:
        # ITER_28: No opposite candidates available — create a synthetic opposite.
        # Root cause (08-17): cond 19 fired (DECELERATING_EXHAUSTING SHORT with
        # BOS_BULLISH + BULLISH_MOMENTUM) but the session had ZERO LONG candidates.
        # The exhaustion override correctly identified the market was exhausted in
        # SHORT, but couldn't flip because no LONG candidate existed.
        #
        # Fix: create a synthetic opposite candidate from the best candidate's
        # bar data with swapped direction fields. The trade will use the same bar
        # index but with reversed direction and freshly computed SL/TP.
        if detail and best.get("bar_idx") is not None:
            syn = _build_synthetic_opposite(detail, direction, score, htf_slope_pct)
            if syn is not None:
                syn_tr, adj_sc, opp_dir, opp_detail = syn
                return True, (syn_tr, adj_sc, opp_dir, best["bar_idx"], opp_detail)
        return True, None  # exhausted but no opposite candidate available

    opposite_best = ranked_opposite[0]

    # ── ITER_35: Far + weak flip target → prefer same-bar synthetic ───────────
    # Root cause (09-11): cond 11 fired at bar 1105 (SHORT capitulation at the
    # session low), but the best opposite LONG was bar 1127 — 22 bars LATER,
    # near the local top, with weak evidence (acc_l=0.30, exp_l=0.10). The
    # flip jumped to 1127 and entered LONG at 2524.90 instead of the 2516.64
    # reversal → SL -9.91. The same-bar synthetic reversal at 1105 hit TP
    # +6.12. Rule: when the best opposite candidate is >8 bars away AND has
    # weak directional evidence (acc < 0.35 AND exp < 0.25 in the flip
    # direction), the far candidate is a low-quality "best of the rest" —
    # prefer the reversal AT the exhausted bar itself. Confirmed far targets
    # are preserved (09-02: 25-bar flip acc_l=0.40; 09-04: acc_s=0.72 — both
    # won via the far target).
    _opp_t, _opp_s, _opp_d, _opp_i, _opp_det = opposite_best
    _best_i = best.get("bar_idx")
    # Excluded conds 25/28 (CS+RANGING boundary-trap) so the synthetic
    # replacement never feeds a false mutual-exhaustion return below: those
    # conditions have their own cross-check on the ORIGINAL opposite bar.
    if _best_i is not None and _cond_fired not in (25, 28):
        _dist_35 = abs(int(_opp_i) - int(_best_i))
        _acc_k_35 = "acceptance_long" if _opp_d == "LONG" else "acceptance_short"
        _exp_k_35 = "expansion_long" if _opp_d == "LONG" else "expansion_short"
        _far_weak_35 = (
            float(_opp_det.get(_acc_k_35, 0.0)) < 0.35
            and float(_opp_det.get(_exp_k_35, 0.0)) < 0.25
        )
        if _dist_35 > 8 and _far_weak_35:
            # Prefer the same-bar synthetic reversal when the far candidate is
            # weakly evidenced — it entered near the local top and lost.
            syn_35 = _build_synthetic_opposite(detail, direction, score, htf_slope_pct)
            if syn_35 is not None:
                syn_tr_35, adj_sc_35, opp_dir_35, opp_detail_35 = syn_35
                if syn_tr_35 > opposite_best[0]:
                    opposite_best = (syn_tr_35, adj_sc_35, opp_dir_35,
                                     best["bar_idx"], opp_detail_35)

    # ── ITER_27: Mutual exhaustion cross-check for CS+RANGING (cond 25, 28) ─
    # When one direction shows boundary trap (BOS in CS+RANGING) but the
    # opposite candidate ALSO shows boundary trap, the session has mutual
    # exhaustion and no flip should occur.
    #
    # ITER_28: Removed cond 22 and 24 from this check. These conditions
    # (CS+RANGING + contra-HTF + extreme rejection) already have HTF
    # confirmation for the flip direction (cond 22: htf>0.40 for LONG,
    # cond 24: htf<0.40 for SHORT). The viability gate below provides
    # sufficient filtering. The mutual exhaustion check was incorrectly
    # blocking valid flips (08-14: cond 22 fired correctly but check
    # auto-blocked the flip to LONG, which would have won).
    if _cond_fired in (25, 28):
        _opp_detail = opposite_best[4] if len(opposite_best) > 4 else {}
        _opp_sub_clf = str(_opp_detail.get("sub_classifier", ""))
        _opp_reg = str(_opp_detail.get("main_regime", ""))
        _opp_struct = str(_opp_detail.get("struct_label", "")).upper()
        _opp_dir = opposite_best[2]
        _opp_rej_l = float(_opp_detail.get("rejection_long", 0))
        _opp_rej_s = float(_opp_detail.get("rejection_short", 0))

        if _opp_sub_clf == "COMPRESSION_SQUEEZE" and _opp_reg == "RANGING":
            if _opp_dir == "LONG" and "BOS_BULLISH" in _opp_struct:
                # Opposite LONG has boundary trap → mutual exhaustion
                return False, None  # keep original, don't flip, don't skip
            elif _opp_dir == "SHORT" and "BOS_BEARISH" in _opp_struct:
                # Opposite SHORT has boundary trap → mutual exhaustion
                return False, None
            elif _opp_dir == "SHORT" and _opp_rej_s > 0.80 and htf > 0.40:
                # Opposite SHORT has strong bearish rejection in CS+RANGING
                return False, None
            elif _opp_dir == "LONG" and _opp_rej_l > 0.80 and htf < 0.40:
                # Opposite LONG has strong bullish rejection in CS+RANGING
                return False, None

    # ── Viability gate: only override if opposite candidate has minimum quality ──
    # ITER_26: lowered gate for HTF contradiction (conditions 5, 16) and
    # DECELERATING_EXHAUSTING flips (15, 17). These are well-established
    # regime-level signals, not bar-level noise. The original gate (0.20/0.30)
    # was blocking valid flips on 07-12 (htf=0.245, all candidates SHORT,
    # but opposite_best tradeability was 0.15 < 0.20 gate).
    # ITER_28: Further lowered score gate for cond 5/16 from 0.15 to 0.10.
    # Batch 2 analysis (08-26, 09-04): HTF=0.145 (extreme bearish) but LONG
    # was selected because opposite SHORT candidates had scores < 0.15.
    # The HTF contradiction is a stronger signal than the opposite candidate's
    # score — any candidate with score >= 0.10 is worth flipping for.
    if _cond_fired in (5, 16, 30, 31, 32, 33, 36, 37):
        # HTF contradiction or BOS trap on weak structure:
        # BOS trap (30/31) is a structure-level signal that's as reliable
        # as HTF contradiction — BOS_BULLISH on WEAK/MIXED is a proven trap.
        # Even a low-scoring opposite candidate beats fading a false breakout.
        _min_tr = 0.08; _min_sc = 0.10
    elif _cond_fired == 19:
        # DECELERATING_EXHAUSTING+BOS structure flip:
        # regime/structure/momentum-level signal with strong evidence.
        _min_tr = 0.08; _min_sc = 0.15
    elif _cond_fired in (11, 15, 17, 18):
        # DECELERATING_EXHAUSTING or DOWNTREND+bounce: regime/structure-level
        # exhaustion, lower gate moderately
        _min_tr = 0.10; _min_sc = 0.20
    elif _cond_fired in (4, 14, 22, 24, 25, 26, 27, 28):
        # COMPRESSION_SQUEEZE+RANGING + BOS exhaustion: tighter gate because
        # both directions are unreliable in a squeeze. Only override when
        # opposite has real tradeability. Prevents flipping from one bad
        # direction to another (08-14: condition 4 fires but SHORT candidate
        # score < 0.30 impossible for squeeze trades).
        _min_tr = 0.15; _min_sc = 0.25
    elif _cond_fired in (3, 13):
        _min_tr = 0.20; _min_sc = 0.30
    else:
        _min_tr = 0.20; _min_sc = 0.30

    if opposite_best[0] < _min_tr or opposite_best[1] < _min_sc:
        return True, None

    return True, opposite_best


def _apply_range_geometry(df: pd.DataFrame, i: int, direction: str,
                          sl: float, tp: float, atr: float, detail: dict,
                          memory) -> dict:
    """ITER_34 — structural range geometry for EVERY trade (no micro bandages).

    The user directive: when the regime is actually compression/ranging, the
    entry LIMIT trigger sits on the AVERAGE EXTREME WICK of the range (not the
    middle/sub-middle), SL just after the wick, and TP at the OPPOSITE side of
    the range (the next wick). This replaces the baseline's tight-TP/wide-SL
    1:1.04 geometry wherever a structural range is identifiable.

    Range priority: a live CRT zone (from the current bar's crt_* columns) >
    the current session's expanding H/L > memory candidate zone. Entry level is
    the average of the recent extreme wicks at the range edge (group of
    candles, not one candle), SL sits beyond that wick, TP at the opposite
    range boundary (or the next 4H liquidity pool when unreachable).

    Returns a dict of overrides: {entry_level, sl, tp, target_src, note} or
    None when no tradeable range is identifiable.
    """
    try:
        lo = df["low"].to_numpy(); hi = df["high"].to_numpy()
        cl = df["close"].to_numpy()
        # ── range source ─────────────────────────────────────────────────────
        # Honest audit (reviewer #4): the range is labelled by its SOURCE — a
        # live CRT sweep zone, the session H/L, or the last confirmed swing.
        # Only a real CRT zone earns the CRT_RANGE path label; session/swing
        # fades are RANGE_FILL. This keeps the Task-5 audit truthful: a CRT
        # event (leg sweep + reclaim) is never conflated with a plain fade.
        r_lo = r_hi = None
        rsrc = None
        if "crt_active" in df.columns and bool(_sg(df, "crt_active", i)):
            # Direction consistency (08-27 forensics): the CRT zone belongs to
            # the CRT event's own direction (crt_dir) — its sweep was aligned
            # to the SMC story at generation. If the baseline scored the
            # OPPOSITE direction, applying this zone's geometry to it creates a
            # corrupted trade (LONG-style SL/TP on a SHORT, or vice versa). The
            # CRT zone is only usable by the direction the sweep actually
            # hunted; anything else falls through to session/swing structure.
            _cd_crt = float(_sg(df, "crt_dir", i)) if "crt_dir" in df.columns else 0.0
            _crt_side = "LONG" if _cd_crt > 0 else ("SHORT" if _cd_crt < 0 else None)
            if _crt_side == direction:
                r_lo = float(_sg(df, "crt_range_lo", i))
                r_hi = float(_sg(df, "crt_range_hi", i))
                rsrc = "CRT"
        if not (np.isfinite(r_lo) if r_lo is not None else False) or \
           not (np.isfinite(r_hi) if r_hi is not None else False):
            # ── 2. session expanding H/L ────────────────────────────────────
            if "session_low" in df.columns and "session_high" in df.columns:
                slv = float(_sg(df, "session_low", i))
                shv = float(_sg(df, "session_high", i))
                if np.isfinite(slv) and np.isfinite(shv) and shv - slv >= 1.0 * atr:
                    r_lo, r_hi = slv, shv
                    rsrc = "SESSION"
        if rsrc is None:
            # ── 3. last confirmed swing levels (STRUCTURE range) ────────────
            if "swing_low_level" in df.columns and "swing_high_level" in df.columns:
                swl_v = float(_sg(df, "swing_low_level", i))
                swh_v = float(_sg(df, "swing_high_level", i))
                if (np.isfinite(swl_v) and np.isfinite(swh_v)
                        and swh_v - swl_v >= 0.5 * atr):
                    r_lo, r_hi = swl_v, swh_v
                    rsrc = "SWING"
        # ── 4. TREND-SHELF CONTINUATION (Oct 1, v29 fresh-4H forensics) ────
        # When CRT is dead, swing is NaN, and the session range's TARGET
        # edge is unreachable (> 2 ATR away), the session-range fallback
        # anchors the entry at the range's far edge — a phantom level the
        # market will not visit (sep28 bars 263/266: SHORT "entry" 4171 vs
        # live 4137 = 7R away, PHANTOM-LIMIT killed, and the +20.23/+22.81
        # with-trend continuation rides were lost). But a strong with-trend
        # bar in a pullback does not need the range far edge: it needs the
        # LAST REACTION SHELF — the most recent lower-high (downtrend) or
        # higher-low (uptrend) — which is exactly the BOS→retest→continue
        # entry the diagrams teach. Anchor the continuation there: entry at
        # the shelf, SL beyond it, TP at the with-trend session draw.
        # Guarded to WITH-TREND only (mkt_mode TREND_DOWN/TREND_UP) —
        # counter-trend fades keep their own evidence doors.
        if (rsrc == "SESSION"
                and "mkt_mode" in df.columns):
            _mode_i = str(_sg(df, "mkt_mode", i))
            _cl_i = float(_sg(df, "close", i))
            if _mode_i == "TREND_DOWN":
                _tgt_away = (float(r_hi) - _cl_i) / atr   # SHORT target = range top
                if _tgt_away > 2.0:
                    _hi_a = df["high"].to_numpy()
                    _shelf = None
                    for _j in range(i - 1, max(1, i - 25), -1):
                        if (_hi_a[_j] >= _hi_a[_j - 1]
                                and _hi_a[_j] >= _hi_a[min(_j + 1, i)]):
                            _shelf = float(_hi_a[_j])
                            break
                    if (_shelf is not None and np.isfinite(_shelf)
                            and 0.25 * atr <= (_shelf - _cl_i) <= 3.0 * atr
                            and np.isfinite(r_lo) and _shelf - _cl_i > _cl_i - float(r_lo)):
                        # pseudo-range: entry edge = shelf, target = session low
                        r_hi, r_lo = _shelf, float(r_lo)
                        rsrc = "TREND_SHELF"
            elif _mode_i == "TREND_UP":
                _tgt_away = (_cl_i - float(r_lo)) / atr   # LONG target = range bottom
                if _tgt_away > 2.0:
                    _lo_a = df["low"].to_numpy()
                    _shelf = None
                    for _j in range(i - 1, max(1, i - 25), -1):
                        if (_lo_a[_j] <= _lo_a[_j - 1]
                                and _lo_a[_j] <= _lo_a[min(_j + 1, i)]):
                            _shelf = float(_lo_a[_j])
                            break
                    if (_shelf is not None and np.isfinite(_shelf)
                            and 0.25 * atr <= (_cl_i - _shelf) <= 3.0 * atr
                            and np.isfinite(r_hi) and _cl_i - _shelf > float(r_hi) - _cl_i):
                        r_lo, r_hi = _shelf, float(r_hi)
                        rsrc = "TREND_SHELF"
        if r_lo is None or r_hi is None or not (np.isfinite(r_lo) and np.isfinite(r_hi)):
            # FINAL FALLBACK (root-cause fix): never stand down for want of a
            # named range. Build a structural range from the last 20 bars'
            # extremes so the baseline always has a range to react from.
            try:
                _lo20 = float(np.min(lo[max(0, i - 19):i + 1]))
                _hi20 = float(np.max(hi[max(0, i - 19):i + 1]))
                if (np.isfinite(_lo20) and np.isfinite(_hi20)
                        and _hi20 - _lo20 >= 0.5 * atr):
                    r_lo, r_hi, rsrc = _lo20, _hi20, "RECENT20"
            except Exception:
                pass
        if r_lo is None or r_hi is None or not (np.isfinite(r_lo) and np.isfinite(r_hi)):
            return None
        if r_hi - r_lo < 0.5 * atr:
            return None
        # SIGNAL-BAR REJECTION CLOSE (tape-verified, Oct 28). A range entry is
        # a reaction FROM the edge: the decision bar must close on the trade's
        # side of its own range. sep30 09:30 CRT_RANGE LONG closed at 31% of
        # its bar while still falling into the zone and lost (-6.11); the
        # oct22 06:30 CRT_RANGE SHORT winner closed at 32% (bearish). This is
        # the same rejection-half discipline the swing path already uses.
        _cpos_sig = ((float(cl[i]) - float(lo[i]))
                     / max(float(hi[i]) - float(lo[i]), 1e-9))
        if direction == "LONG" and _cpos_sig < 0.50:
            return None
        if direction == "SHORT" and _cpos_sig > 0.50:
            return None

        # ── entry level: AVERAGE extreme wick of the range edge (group) ─────
        wick_n = 6
        if direction == "LONG":
            # recent lows clustering near the range low
            zone_hi = r_lo + 0.30 * atr
            lows = [float(lo[j]) for j in range(max(0, i - wick_n), i + 1)
                    if lo[j] <= zone_hi]
            entry_level = float(np.mean(lows)) if lows else float(r_lo)
            # SL just beyond the extreme wick (below the deepest recent wick)
            sl_cand = (min(lows) if lows else r_lo) - max(0.15 * atr, 0.10)
            tp_cand = r_hi
        else:
            zone_lo = r_hi - 0.30 * atr
            highs = [float(hi[j]) for j in range(max(0, i - wick_n), i + 1)
                     if hi[j] >= zone_lo]
            entry_level = float(np.mean(highs)) if highs else float(r_hi)
            sl_cand = (max(highs) if highs else r_hi) + max(0.15 * atr, 0.10)
            tp_cand = r_lo

        # ── minimum stop distance (ITER_34, loss forensics 08-26) ──────────
        # The wick buffer alone degenerates into a sub-ATR noise stop when the
        # extreme wick clusters hairline-close to the entry (observed 0.27 risk
        # vs 2.64 ATR median — stopped by noise, not by structure). The SL stays
        # beyond the wick, but never closer than 0.4 * ATR from the entry level
        # so the trade has real room; TP stays at the opposite range side, which
        # preserves the wide structural R:R the directive demands.
        _stop_floor = 0.40 * atr
        if direction == "LONG":
            if entry_level - sl_cand < _stop_floor:
                sl_cand = entry_level - _stop_floor
        else:
            if sl_cand - entry_level < _stop_floor:
                sl_cand = entry_level + _stop_floor

        # never let the entry level sit mid-range: clamp toward the edge
        if direction == "LONG":
            mid = (r_lo + r_hi) / 2.0
            entry_level = min(entry_level, r_lo + 0.25 * (r_hi - r_lo))
            entry_level = max(entry_level, r_lo)
            if tp_cand <= entry_level:
                # opposite boundary unreachable — try 4H open / PDH pools
                for _c in ("pdh", "session_high"):
                    if _c in df.columns:
                        _v = float(df[_c].iloc[i])
                        if np.isfinite(_v) and _v > entry_level + atr:
                            tp_cand = _v
                            break
        else:
            mid = (r_lo + r_hi) / 2.0
            entry_level = max(entry_level, r_hi - 0.25 * (r_hi - r_lo))
            entry_level = min(entry_level, r_hi)
            if tp_cand >= entry_level:
                for _c in ("pdl", "session_low"):
                    if _c in df.columns:
                        _v = float(df[_c].iloc[i])
                        if np.isfinite(_v) and _v < entry_level - atr:
                            tp_cand = _v
                            break
        # ── STRUCTURAL SL LOOK-LEFT (Sep 23, #248 lesson) ──────────────────
        # The staged limit's wick buffer can sit INSIDE an older multi-touch
        # wick cluster just beyond it (Sep 18 14:00: SL 4343.98 vs the 09-17
        # 23:00-23:15 double-bottom 4341.2-4342.7): the stop-hunt sweeps the
        # cluster, the fill dies, and the move leaves without it. Look left
        # 96 bars: when >= 2 wick touches sit between the stop and 1.6x the
        # original risk, anchor beyond the cluster instead. Capped — a stop
        # that more than 1.6x's the original risk isn't structure, it's hope.
        try:
            _sl_cluster = None   # deepest look-left cluster touch (exported)
            _sl_risk0 = abs(entry_level - sl_cand)
            if _sl_risk0 > 1e-9:
                if direction == "LONG":
                    # 144 bars: prior-day structure counts (Sep 18 14:00 vs
                    # the Sep-17 23:00-23:15 cluster = ~116 bars back — a
                    # 96-bar window never reaches yesterday's stops).
                    _ll_n = 144
                    _sl_band_lo = entry_level - 1.6 * _sl_risk0
                    _sl_band_hi = entry_level - 0.4 * atr
                    # BAND-EDGE FIX (Sep 23, #248): a multi-touch cluster
                    # often STRADDLES the band edge (4341.2 inside / 4342.7
                    # outside the 1.6x-risk edge) — hard slicing sees one
                    # touch and never widens. Widen the scan by a 2pt cluster
                    # tolerance; the anchor stays clamped to the 1.6x-risk
                    # cap so the widening cannot run away.
                    _sl_touch = [float(lo[j]) for j in range(max(0, i - _ll_n), i + 1)
                                 if _sl_band_lo - 2.0 <= float(lo[j]) <= _sl_band_hi + 2.0]
                    if len(_sl_touch) >= 2:
                        _sl_deep = max(min(_sl_touch), _sl_band_lo)
                        if sl_cand > _sl_deep + 0.15 * atr:
                            sl_cand = _sl_deep - max(0.15 * atr, 0.10)
                            _sl_cluster = _sl_deep
                else:
                    _sl_band_lo = entry_level + 0.4 * atr
                    _sl_band_hi = entry_level + 1.6 * _sl_risk0
                    # BAND-EDGE FIX (mirrored SHORT side, see LONG comment).
                    _sl_touch = [float(hi[j]) for j in range(max(0, i - _ll_n), i + 1)
                                 if _sl_band_lo - 2.0 <= float(hi[j]) <= _sl_band_hi + 2.0]
                    if len(_sl_touch) >= 2:
                        _sl_high = min(max(_sl_touch), _sl_band_hi)
                        if sl_cand < _sl_high - 0.15 * atr:
                            sl_cand = _sl_high + max(0.15 * atr, 0.10)
                            _sl_cluster = _sl_high
        except Exception:
            pass
        if not (np.isfinite(sl_cand) and np.isfinite(tp_cand)):
            return None
        # ── realistic TP cap — CRT-scoped only (loss forensics): the range-fill
        # path's far TPs are the profit engine (the +11.22 / +5.73 winners rode
        # 4-6 ATR), so they are NOT capped — a global cap clipped them and cost
        # -35.69. But a CRT event's leg is short (1.64 ATR on 08-27) and its TP
        # was anchored at a far external pool 7.4 ATR away — price ran +7 and
        # peaked 11 short, then hit SL (-10.20). CRT targets are the measured
        # move off the leg, so they are capped at 3 ATR — wide yet reachable.
        if rsrc == "CRT":
            _tp_cap = 3.0 * atr
            if direction == "LONG":
                tp_cand = min(tp_cand, entry_level + _tp_cap)
            else:
                tp_cand = max(tp_cand, entry_level - _tp_cap)
        else:
            # EXTERNAL-POOL FALLBACK CAP (Sep 18 forensics, fresh-day test):
            # when the range boundary is unreachable and the TP falls back to
            # PDL/PDH/session extreme, that pool is routinely 6-8.5 ATR away —
            # a target no intraday leg delivers. Sep 18: SHORT @4374.4 with
            # TP=PDL 4334.4 (8.5 ATR). Price ran +24 points (2.2R MFE), never
            # reached the pool, V-reversed, stopped at -1R — twice on the same
            # day, MaxDD 7R. A range-fill fade riding to an external pool is a
            # SWING trade, not an intraday fill: cap ONLY the fallback (the
            # boundary-target winners riding 4-6 ATR are untouched) at 3 ATR —
            # reachable, still structural. If no reachable 2R target remains,
            # the >= 2.0 floor below honestly rejects the trade.
            _is_pool_fallback = (
                (direction == "LONG" and tp_cand != r_hi) or
                (direction == "SHORT" and tp_cand != r_lo))
            if _is_pool_fallback:
                _tp_cap_pool = 3.0 * atr
                if direction == "LONG":
                    tp_cand = min(tp_cand, entry_level + _tp_cap_pool)
                else:
                    tp_cand = max(tp_cand, entry_level - _tp_cap_pool)
        # structural RR from the geometry
        stop_dist = abs(entry_level - sl_cand)
        if stop_dist < 1e-9:
            return None
        rr = abs(tp_cand - entry_level) / stop_dist
        # ── healthy minimum structural R:R (ITER_32 source-level fix, 08-29
        # forensics): a session-so-far range whose far edge sits barely above
        # the close yields RR ~1.19 geometry — a tight-TP/far-SL shape that
        # cannot tolerate ANY fill slippage (08-29: MARKET fill 2.0 away
        # collapsed RR 1.19 -> 0.18; the fake-WR trades the directive forbids).
        # RANGE_FILL trades with structural RR < 2.0 are net -1.66 across the
        # 3-day sample vs +51.46 for RR >= 2.0 — the degenerate ranges only
        # lose. A real range-edge fade pays 2:1 minimum or it does not exist.
        if rr < 2.0:
            return None
        # keep the SL on the correct side
        if direction == "LONG" and sl_cand >= entry_level:
            return None
        if direction == "SHORT" and sl_cand <= entry_level:
            return None
        return dict(entry_level=float(entry_level), sl=float(sl_cand),
                    tp=float(tp_cand), target_src="RANGE_FILL",
                    note=f"geo:range-fill:{rsrc}", source=rsrc,
                    sl_cluster=_sl_cluster,
                    structural_rr=round(rr, 3))
    except Exception:
        return None



def _find_retracement_limit(df, i, direction, atr, max_dist_atr: float = 2.0):
    """Find retracement limit price from prev candles (wicks and bodies of sequential legs).

    PHANTOM-LIMIT GUARD (user directive, Sep 19): a limit resting more than
    `max_dist_atr` from the decision bar's close is a phantom — it looks like
    a clean pullback entry in backtests (the historical rally often STARTED
    from that old level) but price never retraces there in reality, so the
    signal never activates. If the nearest valid shelf is beyond the cap,
    return None: no realistic pullback exists -> the caller keeps its level
    or market entry instead of pretending a fill will come.

    User directive: "Look left in the charts at the wicks and bodies of prev
    sequential legs" to find where price should retrace to.

    For LONG: find nearest support below current price
    For SHORT: find nearest resistance above current price
    """
    if i < 5:
        return None

    close = float(_sg(df, "close", i))

    # Collect recent swing points from the last 10 candles.
    # body_anchor maps a raw-wick candidate to its candle's body level so the
    # WICK-BODY DIRECTIVE (user) can anchor wick-derived entries at the body:
    # "when the market is still valid and bent on that direction the next wick
    # will be formed at the body level" — so a BUY limit sits ABOVE the old
    # wick low (at the body), a SELL limit BELOW the old wick high.
    candidates = []
    body_anchor = {}
    for j in range(max(0, i - 10), i):
        o = float(_sg(df, "open", j))
        h = float(_sg(df, "high", j))
        l = float(_sg(df, "low", j))
        c = float(_sg(df, "close", j))
        body_top = max(o, c)
        body_bot = min(o, c)

        if direction == "LONG":
            # Support candidates: wick lows, body bottoms of bullish candles
            candidates.append(l)           # wick low
            body_anchor[round(l, 6)] = body_bot
            candidates.append(body_bot)    # body bottom
            if c > o:  # bullish candle — body bottom is support
                candidates.append(body_bot)
        else:
            # Resistance candidates: wick highs, body tops of bearish candles
            candidates.append(h)           # wick high
            body_anchor[round(h, 6)] = body_top
            candidates.append(body_top)    # body top
            if c < o:  # bearish candle — body top is resistance
                candidates.append(body_top)

    # Also check for swing lows/highs (local pivots)
    for j in range(max(1, i - 8), min(i, len(df) - 1)):
        lo_j = float(_sg(df, "low", j))
        hi_j = float(_sg(df, "high", j))
        if direction == "LONG":
            # Swing low: bar's low is lower than neighbors
            if j > 0 and j < len(df) - 1:
                if lo_j <= float(_sg(df, "low", j-1)) and lo_j <= float(_sg(df, "low", j+1)):
                    candidates.append(lo_j)
        else:
            # Swing high
            if j > 0 and j < len(df) - 1:
                if hi_j >= float(_sg(df, "high", j-1)) and hi_j >= float(_sg(df, "high", j+1)):
                    candidates.append(hi_j)

    if not candidates:
        return None

    if direction == "LONG":
        # Find nearest support BELOW current price
        supports = [c for c in candidates if c < close - 0.1 * atr]
        if supports:
            sel = max(supports)  # nearest below
            # PHANTOM-LIMIT GUARD: nearest shelf beyond the realistic
            # retracement distance -> no believable pullback target exists.
            if (close - sel) > max_dist_atr * atr:
                return None
            # WICK-BODY DIRECTIVE: a limit set exactly at a previous wick is
            # stale — when the trend is still valid the next wick forms at the
            # body level, so anchor a wick-derived entry at its candle body
            # whenever the body is still a valid support below price.
            body_alt = body_anchor.get(round(sel, 6))
            if body_alt is not None and body_alt > sel \
                    and body_alt < close - 0.1 * atr:
                return float(body_alt)
            return float(sel)
    else:
        # Find nearest resistance ABOVE current price
        resistances = [c for c in candidates if c > close + 0.1 * atr]
        if resistances:
            sel = min(resistances)  # nearest above
            if (sel - close) > max_dist_atr * atr:
                return None
            body_alt = body_anchor.get(round(sel, 6))
            if body_alt is not None and body_alt < sel \
                    and body_alt > close + 0.1 * atr:
                return float(body_alt)
            return float(sel)

    return None

def _with_trend_body_shelf(df, i, direction, atr,
                           near_atr: float = 0.15, far_atr: float = 2.0):
    """Nearest with-trend candle-body pullback shelf (trendline-bounce entry).

    TRENDLINE-BOUNCE DIRECTIVE (user, Sep 19): "a lot of times there's a
    trendline and a trendline bounce on 15M and especially 5M when the market
    moves in an almost acceptable straight line — entries at the right places
    are very profitable." In such phases the next leg's wick forms at the last
    with-trend candle's BODY, so that body level is the realistic limit entry.
    Returns the shelf price or None when no with-trend candle produced a
    shelf within [near_atr, far_atr] of the current close.
    """
    if i < 3 or not np.isfinite(atr) or atr <= 0:
        return None
    close = float(_sg(df, "close", i))
    long_side = direction == "LONG"
    shelves = []
    for j in range(max(0, i - 12), i):
        o = float(_sg(df, "open", j))
        c = float(_sg(df, "close", j))
        if long_side and c > o:
            shelves.append(min(o, c))          # bullish body bottom
        elif not long_side and c < o:
            shelves.append(max(o, c))          # bearish body top
    best = None
    for s in sorted(set(round(x, 6) for x in shelves), reverse=long_side):
        dist = (close - s) if long_side else (s - close)
        if near_atr * atr <= dist <= far_atr * atr:
            best = s
            break
    return float(best) if best is not None else None


def _trend_flip_trade(df, i, direction, atr):
    """Build a WITH-TREND pullback LIMIT trade from a failed countertrend signal.

    User directive (Sep 19): "instead of blocking, turn it into buy/sell limits
    in the lower-timeframe temporary retracement in the uptrend/downtrend with
    a HTF target." A low-conviction signal that opposes the live 4H trend has
    no edge of its own — but the TREND is the tradeable information. Flip it.

    Geometry (all look-left, no lookahead — bar i is the closed decision bar):
      * entry — the trend's own pullback shelf: the body level of the most
        recent WITH-TREND candle (body level, NOT the stale wick — the next
        wick forms at the body when the trend is valid), selected as the
        nearest shelf 0.15-2.0 ATR away from price. Closer = chase, farther
        = stale pullback that may never fill.
      * SL    — beyond the current pullback extreme (the structure whose
        failure invalidates the pullback), plus a 0.25 ATR buffer; rejected
        when < 0.6 ATR (hairline) or > 2.5 ATR (thesis already stale).
      * TP    — nearest opposing 24-bar body cluster clearing 2R (capped at
        6 ATR for realistic intraday reach), else the 40-bar trend extreme
        if it clears 2R within the cap. Skips when no structural target.

    Returns (entry, sl, tp) or None when no valid with-trend geometry exists
    (the caller then stays flat — skipping is honest, blocking is not profit).
    """
    if i < 10 or not np.isfinite(atr) or atr <= 0:
        return None
    close = float(_sg(df, "close", i))
    long_side = direction == "LONG"

    # ── Entry shelf: body levels of with-trend candles, nearest valid ──
    shelves = []
    for j in range(max(0, i - 12), i):
        o = float(_sg(df, "open", j))
        c = float(_sg(df, "close", j))
        if long_side and c > o:
            shelves.append(min(o, c))          # bullish body bottom
        elif not long_side and c < o:
            shelves.append(max(o, c))          # bearish body top
    # pullback extreme as structure fallback shelf
    if long_side:
        shelves.append(float(df["low"].iloc[max(0, i - 6):i].min()))
    else:
        shelves.append(float(df["high"].iloc[max(0, i - 6):i].max()))

    shelf = None
    for s in sorted(set(round(x, 6) for x in shelves), reverse=long_side):
        dist = (close - s) if long_side else (s - close)
        if 0.15 * atr <= dist <= 2.0 * atr:
            shelf = s
            break
    if shelf is None:
        return None

    # ── Stop: beyond the current pullback extreme, never a hairline ──
    if long_side:
        pull_ext = float(df["low"].iloc[max(0, i - 6):i + 1].min())
        stop = min(shelf, pull_ext) - 0.25 * atr
    else:
        pull_ext = float(df["high"].iloc[max(0, i - 6):i + 1].max())
        stop = max(shelf, pull_ext) + 0.25 * atr
    risk = abs(shelf - stop)
    if risk < 0.6 * atr or risk > 2.5 * atr:
        return None

    # ── Target: nearest opposing body cluster clearing 2R, else trend extreme ──
    t_min = 2.0 * risk
    t_max = 6.0 * atr
    body_t = []
    for j in range(max(0, i - 24), i):
        o = float(_sg(df, "open", j))
        c = float(_sg(df, "close", j))
        if long_side:
            bt = max(o, c)
            if shelf < bt <= shelf + t_max:
                body_t.append(bt)
        else:
            bb = min(o, c)
            if shelf > bb >= shelf - t_max:
                body_t.append(bb)
    if long_side:
        trend_ext = float(df["high"].iloc[max(0, i - 40):i].max())
        valid = sorted(b for b in body_t if (b - shelf) >= t_min)
        if valid:
            tp = valid[0]
        elif t_min <= (trend_ext - shelf) <= 3.0 * atr:
            # FALLBACK CAP 3 ATR (Sep 23, #243 lesson) — mirrored LONG side.
            tp = trend_ext
        else:
            return None
    else:
        trend_ext = float(df["low"].iloc[max(0, i - 40):i].min())
        valid = sorted((b for b in body_t if (shelf - b) >= t_min), reverse=True)
        if valid:
            tp = valid[0]
        elif t_min <= (shelf - trend_ext) <= 3.0 * atr:
            # FALLBACK CAP 3 ATR (Sep 23, #243 lesson): the extreme fallback
            # previously allowed up to 6 ATR — a chase through 18.58 of air
            # against the trend just before a reversal window (#243: TP
            # 4335.01 = 4.36 ATR, filled into a dead reverse). Same reachability
            # cap the CRT and pool-fallback paths use: an intraday flip entry
            # with no reachable structural target is honestly flat.
            tp = trend_ext
        else:
            return None

    return float(shelf), float(stop), float(tp)

def _crt_sniper_trade(df: pd.DataFrame, i: int, htf_slope_pct: float,
                      main_reg: str, sub_clf: str,
                      memory, registry=None) -> Optional[dict]:
    """ITER_34 Layer 3 — the PRIMARY CRT trade builder (main analysis).

    Fires ONLY when a structurally-qualified CRT event is live at bar i. All
    preconditions were baked into detect_crt at GENERATION time (no lazy
    gates):
      * Layer 2 — the sweep ran AGAINST the 4H bias (aligned) or it never
        became an event.
      * Layer 3 — crt_sniper requires 5M confluence (FVG/OB) inside the swept
        wick AND a 5M MSS (joint precondition), and a structural R:R >= floor
        computed from the wick geometry.
    Geometry (wick-based, never mid-range estimates):
      * entry   — LIMIT at the confirmed CSD opposing-body POI; the order waits
                  for a later retest rather than buying the reclaim candle
      * SL      — just beyond the sweep extreme wick (crt_sweep_extreme)
      * TP      — opposite side of the 15M CRT range (crt_opp_boundary), else
        the next 4H external liquidity pool
    Returns a complete trade dict (same contract as the baseline builder) or
    None when no CRT_SNIPER setup is live (the baseline then decides).
    """
    try:
        if i is None or i < 0 or i >= len(df):
            return None
        if "crt_active" not in df.columns:
            return None
        row = df.iloc[i]
        # ── CRT primary path: ANY aligned CRT event qualifies ────────────────
        # The directive's architecture makes CRT the MAIN analysis: a sweep
        # against the 4H bias that reclaimed, with structural R:R >= floor
        # (both preconditions baked into detect_crt generation), IS a trade —
        # the range-fill with wick geometry. Confluence + MSS upgrades it to
        # CRT_SNIPER (premium tier), but it is not the only qualifying path:
        # the user rule is "don't reduce the number of trades taken". The
        # statistical baseline only runs when NO CRT event is live.
        if not bool(row.get("crt_active", False)):
            return None
        if not bool(row.get("crt_csd_confirmed", False)):
            return None
        # ── CRT Playbook: retest entry (AMD lifecycle) ───────────────────────
        # The playbook: "Entry: On the retrace into the order block/FVG left by
        # the CSD move."  The event must have been retested (price retrace into
        # the CSD-origin POI zone) before the entry fires.  This prevents entering
        # while manipulation is still extending — the core SL-before-TP fix.
        #
        # CRT_SNIPER EARLY TIER (Bounce Intelligence, Sep 21): the sweep itself
        # is the turning point. When the sweep hit a real external-liquidity
        # level AND the 5M frame already printed a micro-BOS against the sweep
        # (crt_micro_bos, detected at event generation), the LIMIT at the wick
        # (crt_entry_level) may fire IMMEDIATELY — the order rests at the wick
        # and fills on the retrace, catching the RR the sweep created instead
        # of waiting for the full 15M reclaim cycle. CRT_STANDARD (the safer,
        # later fallback) keeps its WAIT_RETEST requirement untouched. Same
        # dedup: one event fires once.
        _crt_state = str(row.get("crt_state", "CSD_CONFIRMED"))
        _crt_micro = bool(row.get("crt_micro_bos", False)) if "crt_micro_bos" in df.columns else False
        # CRT-EARLY-RECLAIM tier (Sep 23 coverage audit): STANDARD waits for a
        # retest that the strongest V/A reversals NEVER give — price bounces
        # off the sweep and runs (Sep 18: 6 of the day's 10 5R+ bounces were
        # fresh-sweep reclaim closes; the retest never came back). When the
        # CSD bar's own close has ALREADY reclaimed (the confirmation the
        # standard tier waits for, present one bar earlier) and the sweep is
        # fresh (<= 2 bars old), enter at the reclaim close — same event, one
        # confirmation depth earlier, exactly the CRT SNIPER/STANDARD
        # two-tier pattern the coverage spec mandates. SL re-anchors to the
        # FRESH sweep extreme (a stale origin-bar extreme put the SL ABOVE a
        # LONG entry at 03:30 and the trade died at the final gate).
        _crt_early_reclaim = False
        if _crt_state not in ("WAIT_RETEST", "FILLED") and not _crt_micro:
            _crt_origin_f = float(row.get("crt_origin_bar", np.nan))
            _crt_fresh = (np.isfinite(_crt_origin_f)
                          and 0 <= i - int(_crt_origin_f) <= 2)
            if _crt_fresh:
                _crt_early_reclaim = True  # handled below: entry = reclaim close
            else:
                return None  # CSD confirmed but stale, no retest, no trigger — wait
        # ── CRT Freshness: penalty, not gate (adaptive scoring) ──────────
        # A stale key level weakens the setup but doesn't kill it when other
        # evidence is strong. Score penalty applied later.
        _crt_stale_penalty = 0.0
        if "crt_key_level_fresh" in df.columns:
            _crt_fresh = bool(row.get("crt_key_level_fresh", True))
            _crt_has_level = bool(str(row.get("crt_key_level_type", "")).strip())
            if _crt_has_level and not _crt_fresh:
                _crt_stale_penalty = 0.10  # weaken, don't kill
        cd = float(row.get("crt_dir", 0.0))
        if cd == 0.0:
            return None
        direction = "LONG" if cd > 0 else "SHORT"
        sniper = bool(row.get("crt_sniper", False))

        # ── Layer 1 steering: CRT alignment is baked at GENERATION (directive
        # Task 2 — NO LAZY GATES). detect_crt only emits an event when the
        # sweep ran AGAINST the 4H bias (LONG sweeps happen in discount, below
        # the open; SHORT sweeps in premium, above it). So the CRT direction is
        # already SMC-aligned by construction — re-gating it here with the
        # baseline fade rule would corrupt the story (08-27: gating the swept
        # LOW reclaim LONG flipped it to a counter-CRT SHORT with LONG geometry
        # — a direction/geometry mismatch). The memory only re-checks that the
        # LEADING 4H bias has not FLIPPED against the CRT direction since the
        # sweep — a stale event whose story died must not trade.
                # HTF CONTEXT (NOT A GATE): The HTF slope is already blended into
        # momentum via scoring.py (htf_l/htf_s). The _tradeability_score
        # applies graduated penalties for contra-HTF trades (lines 153-168).
        # Per the upgrade spec: 'Regime should reweight evidence rather than
        # become a universal gate.' Missing HTF alignment weakens the setup;
        # it does not kill it when other evidence is strong.

        # CRT STALENESS CHECK: If the HTF slope has shifted significantly since
        # the CRT event was created, the original thesis is invalid. Per spec:
        # 'A stale event whose story died must not trade.' The CRT direction was
        # baked at creation time — if the market has moved against it, the setup
        # is no longer valid. Use a shift threshold (not a gate): small shifts
        # weaken, large shifts kill.
        _crt_origin = float(row.get("crt_origin_bar", i))
        if np.isfinite(_crt_origin) and int(_crt_origin) < i:
            _bars_active = i - int(_crt_origin)
            # FIX (Sep 22): this previously read `htf_slope.iloc[...]` — a
            # Series that never existed in this scope → NameError on EVERY
            # real CRT event, silently swallowed by the outer except. That
            # was the true root cause of CRT trading zero on Sep 17 despite
            # 14 WAIT_RETEST events. The origin slope is baked at generation
            # as crt_htf_at_origin (lookahead-free: it IS the origin bar's
            # value); fall back to the current scalar when absent.
            _htf_at_origin = float(row.get("crt_htf_at_origin", np.nan))
            if not np.isfinite(_htf_at_origin):
                _htf_at_origin = htf_slope_pct
            _htf_shift = abs(htf_slope_pct - _htf_at_origin)
            # If >8 bars old AND slope shifted >0.15, thesis is stale
            if _bars_active > 8 and _htf_shift > 0.15:
                return None
            # If >15 bars old AND slope shifted >0.08, thesis is stale
            if _bars_active > 15 and _htf_shift > 0.08:
                return None

        atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        if atr <= 0:
            atr = 1.0
        _close = float(_sg(df, "close", i))  # candle close (used for distance guard)

        # ── CRT ENTRY DISTANCE GUARD (Aug 27 forensics) ──────────────────────────────
        # The CRT sniper fires at MARKET (close) every bar while crt_active.
        # When price moves far from the original CRT entry level, subsequent
        # entries are chasing — they enter at increasingly bad prices with the
        # same SL/TP anchored to the original range. On Aug 27 the bot entered
        # LONG 6 times at 1.9→8.5 points from the CRT level; only the first
        # (1.9 pts) won. Block re-entries when price has drifted > 1.5 ATR
        # from the CRT entry level — this is no longer a range fade, it's a
        # chase.
        entry_level_raw = float(row.get("crt_entry_level", np.nan))
        # STABLE event_id: use direction + rounded entry level. This ensures
        # the same CRT zone (same entry_price + direction) is deduped across
        # consecutive bars, regardless of minor geometry changes.
        _event_id = "CRT:{side}:{entry:.1f}".format(
            side=direction, entry=round(entry_level_raw, 1) if np.isfinite(entry_level_raw) else 0.0)
        # The CSD bar stages one resting order.  Persisted detector rows keep
        # the evidence visible for diagnostics but may not emit fresh orders.
        # DEDUP: check both live candidates AND the permanent fired-events set.
        if memory is not None:
            if hasattr(memory, '_fired_events') and _event_id in memory._fired_events:
                return None
            if any(c.get("event_id") == _event_id for c in memory.live_candidates()):
                return None
        if np.isfinite(entry_level_raw):
            _dist_from_crt = abs(_close - entry_level_raw)
            if _dist_from_crt > 1.5 * atr:
                return None
        # ── ZONE-HOT GUARD for CRT (Sep 3 forensics) ─────────────────────────────────
        # After a CRT entry hits SL, the same CRT zone is invalidated.
        # On Sep 3: 5 CRT_RANGE LONG entries at 2490.12, all hit SL (-59.24).
        # The memory zone-hot guard prevents re-entering a zone that just
        # stopped us — apply it to CRT ranges too.
        if memory is not None and np.isfinite(entry_level_raw):
            if memory.zone_hot(direction, float(entry_level_raw), atr, bar=int(i)):
                return None
        # LIMIT entry at the wick level (crt_entry_level) — the structural entry
        # per the user's directive ("entry at wick"). This gives better RR because
        # the entry is close to the SL (wick extreme) and far from the TP.
        # The old CRT_RANGE path used MARKET at close which created bad RR.
        # EARLY-RECLAIM tier: the reclaim close IS the entry (the confirmation
        # moment) — a deep wick limit here would sit 1-2 ATR behind a market
        # that already bounced and never returns (phantom order).
        entry_price = (_close if _crt_early_reclaim else
                       (entry_level_raw if np.isfinite(entry_level_raw) else _close))

        # REJECTION CLOSE AT THE SNIPER SHIP SITE (Oct 28, tape): the
        # baseline geometry enforces the signal-close side, but the sniper
        # can still ship a CRT_RANGE at the closing price. sep30 09:30 LONG
        # closed at 31% of its bar (still falling into the zone) and lost
        # (-6.11); the oct22 06:30 SHORT winner closed at 32% on its side.
        # Only entries effectively AT the close are gated; patient limits at
        # the wick POI are unaffected (their fill bar is not this bar).
        _rng_c = float(_sg(df, "high", i)) - float(_sg(df, "low", i))
        _cpos_c = ((_close - float(_sg(df, "low", i))) / _rng_c
                   if _rng_c > 1e-9 else 0.5)
        _crt_closer = False
        if abs(entry_price - _close) <= 0.10 * atr:
            if direction == "LONG" and _cpos_c < 0.50:
                return None
            if direction == "SHORT" and _cpos_c > 0.50:
                return None
        elif (not _crt_early_reclaim
              and abs(entry_price - _close) > 0.50 * atr):
            # A patient wick limit more than half an ATR away is a wish when
            # the signal bar closed AGAINST the trade at its own extreme:
            # the market is still pushing into the level, and the retrace to
            # the exact POI may stop a few ticks short (Sep 24 07:00: quote
            # 4290 never filled, price topped at 4288.43 and ran to 4250).
            # Quote the rejection extreme itself, with the old POI as the
            # invalidation.  That is the closer entry a trader takes when
            # the level is already being tested, not a deeper wish.
            if direction == "SHORT" and _cpos_c > 0.50 and entry_price > float(_sg(df, "high", i)):
                _crt_closer = True
            elif direction == "LONG" and _cpos_c < 0.50 and entry_price < float(_sg(df, "low", i)):
                _crt_closer = True

        # ── WICK GEOMETRY — parsed BEFORE the HTF re-check (Sep 22 fix) ──────
        # The flip branch below swaps sweep_extreme/opp_boundary and
        # range_lo/range_hi, so the geometry must exist before that block runs.
        # Previously it was parsed AFTER the flip → UnboundLocalError on every
        # flip bar, silently swallowed by the outer except → CRT event dropped.
        sweep_extreme = float(row.get("crt_sweep_extreme", np.nan))
        opp_boundary  = float(row.get("crt_opp_boundary", np.nan))
        entry_level   = float(row.get("crt_entry_level", np.nan))
        external_pool = float(row.get("crt_external_pool", np.nan))
        range_lo      = float(row.get("crt_range_lo", np.nan))
        range_hi      = float(row.get("crt_range_hi", np.nan))
        if not (np.isfinite(sweep_extreme) and np.isfinite(opp_boundary)
                and np.isfinite(entry_level)):
            return None

        # ── HTF RE-CHECK AT ENTRY TIME ──────────────────────────────────────
        # User directive: If the original baked direction is correct but the
        # immediate LTF move is opposite, WAIT for retracement by setting a
        # LIMIT at a better price derived from prev candles (wicks and bodies
        # of sequential legs — "look left at the charts").
        #
        # If the HTF has shifted against the CRT direction:
        #   - If shift is moderate AND the 15M immediate momentum opposes:
        #     �+' Keep original direction but set LIMIT below current price
        #       (for LONG) using prev candle structure as retracement target
        #   - If shift is large AND the direct closed 4H candle confirms it:
        #     �+' The original CRT thesis is invalid, but a stale event is NOT
        #       a fresh opposite setup.  Do not mechanically reverse it; stand
        #       down here and let the independent opposite-side paths judge
        #       this same bar.  A reversal needs its own sweep/BOS/reclaim.
        # This DIRECTLY influences whether we enter at market, wait, or stand
        # aside; it never rewrites direction after geometry exists.
        _crt_origin_bar = int(_crt_origin) if np.isfinite(_crt_origin) else i
        # FIX (Sep 22): same phantom-Series bug as the staleness check above —
        # use the generation-baked crt_htf_at_origin instead.
        _htf_at_origin = float(row.get("crt_htf_at_origin", np.nan))
        if not np.isfinite(_htf_at_origin):
            _htf_at_origin = htf_slope_pct
        _htf_shift = htf_slope_pct - _htf_at_origin  # positive = shifted bullish, negative = shifted bearish

        # Check immediate 15M momentum (last 3 candles + wick analysis)
        # Per spec: "Look left at the wicks and bodies of prev sequential legs"
        if i >= 3:
            _recent_closes = df["close"].iloc[i-2:i+1].values
            _recent_opens = df["open"].iloc[i-2:i+1].values
            _recent_highs = df["high"].iloc[i-2:i+1].values
            _recent_lows = df["low"].iloc[i-2:i+1].values
            _recent_bear_count = sum(1 for o, c in zip(_recent_opens, _recent_closes) if c < o)
            # Any bearish candle in the sequence = opposing momentum exists
            _immediate_bearish = _recent_bear_count >= 1
            _immediate_bullish = _recent_bear_count == 0
            # Also check if current candle is bearish (most recent signal)
            _current_bearish = float(_sg(df, "close", i)) < float(_sg(df, "open", i))
            if _current_bearish:
                _immediate_bearish = True
        else:
            _immediate_bearish = False
            _immediate_bullish = False

        # SPEC 10.2: HTF re-check at entry time with proper thresholds
        # Shift < 0.08: No change
        # Shift 0.08-0.20: Moderate -> keep direction, set LIMIT at retracement
        # Shift >= 0.20: Large -> flip direction + geometry
        _crt_entry_type = "MARKET"  # default

        # ONE CONSISTENT 4H READ (Sep 22 reconciliation, refined Oct 26): the
        # engine had two disagreeing 4H sources �?" htf4_bull (the completed 4H
        # candle body, direct SMC ground truth) and the htf_slope delta
        # (smoothed, secondary).  A slope shift can invalidate an old CRT
        # thesis, but it cannot create a new opposing sweep/reclaim.  When the
        # direct 4H candle confirms the adverse shift, stand down and let the
        # independent opposite-side paths judge the bar.  Mixed evidence keeps
        # the original direction with the patient retrace limit.
        _htf4_bull = bool(row.get("htf4_bull", True)) if "htf4_bull" in df.columns else True
        if direction == "LONG" and _htf_shift < -0.08:
            if _htf_shift <= -0.20 and not _htf4_bull:
                # `memory` is this function's parameter; `_memory` is only a
                # name inside the caller's scope, so the guard raised NameError
                # and the whole CRT build aborted instead of standing down with
                # its reason logged.
                if memory is not None:
                    try:
                        memory.log_defect(
                            "CRT LONG thesis invalidated by adverse 4H shift; "
                            "no mechanical reversal (fresh setup required)",
                            {"bar": int(i), "htf_shift": float(_htf_shift)})
                    except Exception:
                        pass
                return None
            if _immediate_bearish:
                # Moderate shift + LTF opposes -> SET LIMIT at retracement
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price < _close:
                    entry_price = _limit_price
                    _crt_entry_type = "LIMIT_RETRACE"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.5 * atr:
                    return None  # too far, don't chase

        elif direction == "SHORT" and _htf_shift > 0.08:
            if _htf_shift >= 0.20 and _htf4_bull:
                if memory is not None:
                    try:
                        memory.log_defect(
                            "CRT SHORT thesis invalidated by adverse 4H shift; "
                            "no mechanical reversal (fresh setup required)",
                            {"bar": int(i), "htf_shift": float(_htf_shift)})
                    except Exception:
                        pass
                return None
            if _immediate_bullish:
                _limit_price = _find_retracement_limit(df, i, direction, atr)
                if _limit_price is not None and _limit_price > _close:
                    entry_price = _limit_price
                    _crt_entry_type = "LIMIT_RETRACE"
                elif _limit_price is not None and abs(_limit_price - _close) > 1.5 * atr:
                    return None

        # (Wick geometry already parsed BEFORE the HTF re-check above — the
        # flip branch's swap of sweep_extreme/opp_boundary and range_lo/hi
        # must survive; re-reading here would silently undo it.)
        if _crt_early_reclaim:
            # FRESH-EXTREME SL: the event's true sweep extreme is the deepest
            # opposing wick of the last 3 bars (the flush that just completed),
            # never a stale origin-bar value (03:30 lesson: stale 4340.10 vs
            # the true 4335.01 low two bars later inverted the geometry).
            try:
                if direction == "LONG":
                    sweep_extreme = float(np.min(df["low"].iloc[max(0, i - 2):i + 1]))
                else:
                    sweep_extreme = float(np.max(df["high"].iloc[max(0, i - 2):i + 1]))
            except Exception:
                pass
        buf = max(0.15 * atr, 0.10)
        if direction == "LONG":
            sl = sweep_extreme - buf          # SL just beyond the wick
        else:
            sl = sweep_extreme + buf

        if _crt_closer:
            # The old POI becomes the invalidation: a close back through it
            # means the rejection failed.  Never widen the sweep extreme.
            if direction == "SHORT":
                entry_price = float(_sg(df, "high", i)) + 0.05 * atr
                sl = min(sl, entry_level + 0.10 * atr)
            else:
                entry_price = float(_sg(df, "low", i)) - 0.05 * atr
                sl = max(sl, entry_level - 0.10 * atr)
            _crt_entry_type = "LIMIT_CLOSER"

        if not np.isfinite(sl):
            return None

        # ── MINIMUM STRUCTURAL RISK ────────────────────────────────────────
        # A wick-edge entry with a stop 0.4 ATR away is not protected by the
        # wick; it is inside the next bar's sweep (Sep 24 07:00: entry
        # 4285.22, stop 4288.00, next bar high 4288.43).  Keep the closer
        # quote, but put the invalidation at least 0.8 ATR beyond it.  Never
        # tighten an already-wider structural stop.
        _min_risk = 0.80 * atr
        if direction == "SHORT" and sl - entry_price < _min_risk:
            sl = entry_price + _min_risk
        elif direction == "LONG" and entry_price - sl < _min_risk:
            sl = entry_price - _min_risk

        # ── ADAPTIVE TP SEARCH — per the playbook ─────────────────────────
        # Playbook: "50% of the CRT range at minimum; full opposite end of
        # the range for a full AMD play" AND "next meaningful HTF swing high/low"
        # AND for SBR/RBS: "next opposing key level (A/V/OC)."
        #
        # Strategy: build a ranked list of candidate TPs, pick the one that
        # gives the best R:R while staying grounded in structure.
        # If no candidate gives >= 1R, return None — the setup geometry is broken.
        _sl_dist = abs(entry_price - sl)
        _tp_candidates = []  # (priority, tp_price) — lower priority = better

        # Priority 0: CRT STRUCTURAL LOOK-LEFT TP (predominant for CRT)
        # GAVE_BACK investigation: MFE peaks at ~9pts but TP is 20pts away.
        # Fix: look left at previous candle bodies for structural targets.
        # Target the closest cluster of opposing candle bodies (~9pts typical).
        # This is adaptive: uses ATR to scale the lookback distance.
        if i >= 5:
            _lookback = min(10, i)  # look at last 10 candles
            if direction == "LONG":
                # For LONG: find the nearest body ABOVE entry that gives >= 1R.
                _body_tops = []
                for _k in range(max(0, i - _lookback), i):
                    _o = float(_sg(df, "open", _k))
                    _c = float(_sg(df, "close", _k))
                    _body_top = max(_o, _c)
                    if _body_top > entry_price and _body_top < entry_price + 2.0 * atr:
                        _body_tops.append(_body_top)
                if _body_tops:
                    _sl_dist_local = abs(entry_price - sl)
                    _valid = [b for b in _body_tops if (b - entry_price) >= _sl_dist_local * 0.9]
                    if _valid:
                        _cluster_tp = float(min(_valid, key=lambda b: b - entry_price))
                    else:
                        _cluster_tp = float(max(_body_tops))
                    # A candle-body cluster is a LAST-RESORT target, not the
                    # first choice: bodies are where the market traded, not
                    # where opposing supply/demand was built.  Structural
                    # levels and the range boundary below outrank it.
                    _tp_candidates.append((5, _cluster_tp))
            else:
                # For SHORT: find the nearest body BELOW entry that gives >= 1R.
                # Don't target bodies too close (< 1R) — they're noise.
                # Look for bodies at entry_price - sl_dist to entry_price - 2*ATR.
                _body_bots = []
                for _k in range(max(0, i - _lookback), i):
                    _o = float(_sg(df, "open", _k))
                    _c = float(_sg(df, "close", _k))
                    _body_bot = min(_o, _c)
                    _body_top = max(_o, _c)
                    # Include bearish bodies (close < open) as TP targets
                    if _body_bot < entry_price and _body_bot > entry_price - 2.0 * atr:
                        _body_bots.append(_body_bot)
                if _body_bots:
                    # Pick the nearest body that gives >= 1R (entry - sl_dist away)
                    _sl_dist_local = abs(entry_price - sl)
                    _valid = [b for b in _body_bots if (entry_price - b) >= _sl_dist_local * 0.9]
                    if _valid:
                        # Nearest valid body (closest to entry but still >= 1R)
                        _cluster_tp = float(min(_valid, key=lambda b: entry_price - b))
                    else:
                        # No body gives 1R — take the furthest one
                        _cluster_tp = float(min(_body_bots))
                    _tp_candidates.append((5, _cluster_tp))

        # Priority 1: Level-aligned target (playbook SBR/RBS/QMR)
        _level_target = float(row.get("crt_level_target", np.nan)) if "crt_level_target" in df.columns else np.nan
        if np.isfinite(_level_target):
            if direction == "LONG" and _level_target > entry_price:
                _tp_candidates.append((1, _level_target))
            elif direction == "SHORT" and _level_target < entry_price:
                _tp_candidates.append((1, _level_target))

        # Priority 2: Opposite end of CRT range (playbook: full AMD play)
        if np.isfinite(opp_boundary):
            if direction == "LONG" and opp_boundary > entry_price:
                _tp_candidates.append((2, opp_boundary))
            elif direction == "SHORT" and opp_boundary < entry_price:
                _tp_candidates.append((2, opp_boundary))

        # Priority 3: External liquidity pool
        if np.isfinite(external_pool):
            if direction == "LONG" and external_pool > entry_price:
                _tp_candidates.append((2, external_pool))
            elif direction == "SHORT" and external_pool < entry_price:
                _tp_candidates.append((2, external_pool))

        # Priority 4: HTF structural targets — swing highs/lows, strong levels
        # Playbook: "next meaningful HTF swing high/low"
        if direction == "LONG":
            for _col in ("strong_high", "swing_high_level", "last_swing_high"):
                if _col in df.columns:
                    _val = df[_col].iloc[i]
                    if not pd.isna(_val) and float(_val) > entry_price:
                        _tp_candidates.append((3, float(_val)))
        else:
            for _col in ("strong_low", "swing_low_level", "last_swing_low"):
                if _col in df.columns:
                    _val = df[_col].iloc[i]
                    if not pd.isna(_val) and float(_val) < entry_price:
                        _tp_candidates.append((3, float(_val)))

        # Priority 4.5: Zone engine target — next high-weight zone in direction
        # Per spec Part E: "Target selection should explicitly aim at the next
        # zone in the trade direction that clears a minimum weight threshold."
        if registry is not None:
            try:
                from .zone_engine import ZoneEngine
                _ze = ZoneEngine(registry)
                if _ze.has_registry:
                    _zone_tp = _ze.best_target(entry_price, direction, atr)
                    if _zone_tp is not None:
                        _tp_candidates.append((4, _zone_tp))  # same priority as HTF structural
            except Exception:
                pass

        # Priority 5: FVG boundary in trade direction
        if direction == "LONG" and "fvg_bull_top" in df.columns:
            _fvg = _sg(df, "fvg_bull_top", i)
            if not pd.isna(_fvg) and float(_fvg) > entry_price:
                _tp_candidates.append((5, float(_fvg)))
        elif direction == "SHORT" and "fvg_bear_bot" in df.columns:
            _fvg = _sg(df, "fvg_bear_bot", i)
            if not pd.isna(_fvg) and float(_fvg) < entry_price:
                _tp_candidates.append((5, float(_fvg)))

        # Priority 6: 50% of CRT range (playbook minimum)
        if np.isfinite(range_lo) and np.isfinite(range_hi):
            _range_mid = (range_lo + range_hi) / 2.0
            _50_pct_dist = abs(entry_price - _range_mid)
            if direction == "LONG" and _50_pct_dist > 0:
                _tp_50 = entry_price + _50_pct_dist
                _tp_candidates.append((6, _tp_50))
            elif direction == "SHORT" and _50_pct_dist > 0:
                _tp_50 = entry_price - _50_pct_dist
                _tp_candidates.append((6, _tp_50))

        if not _tp_candidates:
            return None

        # Pick the best structural TP: prefer level-aligned, then range,
        # then HTF structural. Among same priority, prefer closest that
        # gives >= 1R (opportunistic — take what the market gives).
        _tp_candidates.sort(key=lambda x: x[0])  # sort by priority
        _best_tp = None
        _best_rr = 0.0
        for _pri, _tp_cand in _tp_candidates:
            if _sl_dist < 1e-9:
                continue
            _rr = abs(_tp_cand - entry_price) / _sl_dist
            if _rr >= 1.0 and (_best_tp is None or _rr < _best_rr + 0.5):
                # Prefer the closest structural target that gives >= 1R
                # (don't chase distant targets when a closer one suffices)
                _best_tp = _tp_cand
                _best_rr = _rr
                break  # first priority with >= 1R wins

        if _best_tp is None:
            # No structural target gives >= 1R — use the best available
            # but flag it. The smart RR constraint: if even the best
            # candidate gives < 1R, the setup geometry is broken.
            for _pri, _tp_cand in _tp_candidates:
                if _sl_dist < 1e-9:
                    continue
                _rr = abs(_tp_cand - entry_price) / _sl_dist
                if _rr > _best_rr:
                    _best_tp = _tp_cand
                    _best_rr = _rr
            if _best_rr < 1.2:
                # SMART RR CONSTRAINT: geometry doesn't support >= 1.2R
                return None

        tp = _best_tp

        # ── OCL LIMIT, WHEN IT IS THE CLOSER VALID RETEST ────────────────
        # The CRT wick POI can be deeper than the nearest fresh open/close
        # interface. If that space is still unused and sits between the
        # market and the planned limit, quote it instead: a trader takes the
        # first real level the retrace can reach, not a deeper wish. The
        # sweep extreme still owns the invalidation and the target is
        # unchanged; the closer quote must still pay the house floor.
        if not _crt_early_reclaim:
            try:
                from .ocl import best as _ocl_best
                _oz = _ocl_best(df, i, direction, atr, max_atr=2.0)
                if _oz is not None:
                    _oe = float(_oz["entry_price"])
                    _closer = ((direction == "LONG" and entry_price < _oe < _close)
                               or (direction == "SHORT" and _close < _oe < entry_price))
                    if _closer:
                        _orr = abs(tp - _oe) / max(abs(_oe - sl), 1e-9)
                        if _orr >= 1.2:
                            entry_price = _oe
                            _crt_entry_type = "LIMIT_RETRACE"
                            _crt_level_source = "OCL"
            except Exception:
                pass

        # ── RETRACEMENT ENTRY REFIT (displacement bars — Sep 22 fix) ────────
        # Runs AFTER tp/sl exist (the pre-TP version referenced undefined
        # vars → UnboundLocalError → event silently dropped). Entering during
        # a displacement candle chases; refit entry/SL to recent swing
        # structure when that improves RR. No var can be undefined here.
        _entry_body = abs(float(_sg(df, "close", i)) - float(_sg(df, "open", i)))
        _entry_range = float(_sg(df, "high", i)) - float(_sg(df, "low", i))
        _bar_bull = float(_sg(df, "close", i)) > float(_sg(df, "open", i))
        _is_displacement = (_entry_body / _entry_range > 0.60) if _entry_range > 0 else False
        # Only refit a displacement that runs WITH the trade.  A bullish
        # displacement bar cannot justify a SHORT retrace entry at its
        # prior swing HIGH: that is not a retrace of the move, it is the
        # opposite move (Sep 24 07:00 moved a 4285.22 POI to 4296.43 and
        # the trade never filled).
        _with_trade_body = ((direction == "SHORT" and not _bar_bull)
                            or (direction == "LONG" and _bar_bull))
        if _is_displacement and _with_trade_body and i >= 5:
            if direction == "LONG":
                _swing_low = float(np.min(df["low"].iloc[max(0, i-10):i].values))
                _retrace_entry = _swing_low + 0.10 * atr
                _retrace_sl = _swing_low - 0.15 * atr
                if _retrace_entry < entry_price and _retrace_entry > _retrace_sl:
                    _retrace_rr = abs(tp - _retrace_entry) / abs(_retrace_entry - _retrace_sl) if abs(_retrace_entry - _retrace_sl) > 0 else 0
                    if _retrace_rr > abs(tp - entry_price) / max(abs(entry_price - sl), 1e-9):
                        entry_price = _retrace_entry
                        sl = _retrace_sl
            else:
                _swing_high = float(np.max(df["high"].iloc[max(0, i-10):i].values))
                _retrace_entry = _swing_high - 0.10 * atr
                _retrace_sl = _swing_high + 0.15 * atr
                if _retrace_entry > entry_price and _retrace_sl > _retrace_entry:
                    _retrace_rr = abs(_retrace_entry - tp) / abs(_retrace_sl - _retrace_entry) if abs(_retrace_sl - _retrace_entry) > 0 else 0
                    if _retrace_rr > abs(tp - entry_price) / max(abs(entry_price - sl), 1e-9):
                        entry_price = _retrace_entry
                        sl = _retrace_sl

        # ── CRT CHASE → LIMIT REFIT (Sep 22 audit — 17:00 lesson) ──────────
        # The wick-level entry is only honest while price is still near it.
        # When the reclaim leg has already run (drift >= 0.5 ATR past the
        # CRT level), entering MARKET at the drifted close buys mid-leg: the
        # 17:00 trade paid +6.0 pts of premium into the first pullback.
        # Adaptive answer (entry timing, never a gate): rest a LIMIT at the
        # last flush origin — wick-body rule, capped UNDER the recent wick
        # cluster (the next wick forms below the old one in a valid
        # sequence) — with SL beyond the flush extreme. Only applies to
        # entries that would otherwise chase at MARKET; FLIPPED and
        # LIMIT_RETRACE entries already carry their own timing.
        # FLIPPED included: a flip enters MARKET at the current close, which
        # is just as drifted as any other late MARKET — the 17:00 loss was a
        # FLIPPED entry. Same limit-at-flush-origin discipline applies.
        if (_crt_entry_type in ("MARKET", "FLIPPED")
                and np.isfinite(entry_level_raw) and i >= 6):
            _cr_drift = ((_close - entry_level_raw) if direction == "LONG"
                         else (entry_level_raw - _close))
            if _cr_drift >= 0.5 * atr:
                if direction == "LONG":
                    _cr_origin = float(np.min(df["low"].iloc[max(0, i - 6):i]))
                    _cr_wick_cap = float(np.min(df["low"].iloc[max(0, i - 3):i]))
                    _cr_entry = min(_cr_origin + 0.10 * atr, _cr_wick_cap)
                    _cr_sl = _cr_origin - 0.15 * atr
                    if _cr_entry < _close and _cr_entry > _cr_sl:
                        entry_price = _cr_entry
                        sl = _cr_sl
                else:
                    _cr_origin = float(np.max(df["high"].iloc[max(0, i - 6):i]))
                    _cr_wick_cap = float(np.max(df["high"].iloc[max(0, i - 3):i]))
                    _cr_entry = max(_cr_origin - 0.10 * atr, _cr_wick_cap)
                    _cr_sl = _cr_origin + 0.15 * atr
                    if _cr_entry > _close and _cr_entry < _cr_sl:
                        entry_price = _cr_entry
                        sl = _cr_sl

        # ── GEOMETRY GUARD ─────────────────────────────────────────────────
        if direction == "LONG" and entry_price >= tp:
            return None
        if direction == "SHORT" and entry_price <= tp:
            return None

        _fill = entry_price

        # ── TP REACH REALISM (Sep 22 coverage audit — 04:15 lesson) ───────
        # The wick-level entry's TP can sit just 0.7 ATR away (04:15: entry
        # 4288.5, nearest look-left body 4295.6 = 7.1 pts) while the CRT
        # STRUCTURAL RR the event was BORN with is 7.7R (entry → opp
        # boundary 4316.4). When the trade is a LIMIT (price must come back
        # to the level — the relay only fills it as LIMIT once it leaves the
        # ±$5 band), the TP must pay for the retrace risk: a 0.64R TP on a
        # 5.7-pt stop is the same "5R-class setup wearing a small label"
        # failure the swing audit caught. Fix: when the chosen structural TP
        # yields < 2R from the entry level, search the farther structural
        # candidates (opp_boundary / level_target / range) that pay >= 2R
        # before falling back. Geometry stays structural; only the rank
        # preference changes (>= 1R-at-close-first was starving the LIMIT).
        if (np.isfinite(entry_level_raw)
                and _crt_entry_type in ("LIMIT_RETRACE", "MARKET", "FLIPPED")):
            _el_sl_dist = abs(entry_price - sl)
            if _el_sl_dist > 1e-9:
                _el_rr = abs(tp - entry_price) / _el_sl_dist
                if _el_rr < 2.0:
                    for _pri, _tp_cand in _tp_candidates:
                        _rr_c = abs(_tp_cand - entry_price) / _el_sl_dist
                        _ok_side = ((direction == "LONG" and _tp_cand > entry_price)
                                    or (direction == "SHORT" and _tp_cand < entry_price))
                        if _ok_side and _rr_c >= 2.0:
                            tp = _tp_cand
                            break

        # ── realistic TP cap — adaptive, not fixed ─────────────────────────
        # Cap at 3.0 ATR from close (reachable on gold intraday) but allow
        # structural targets to extend beyond when they represent real levels.
        _tp_cap = 3.0 * atr
        if direction == "LONG":
            tp = min(tp, _close + _tp_cap)
        else:
            tp = max(tp, _close - _tp_cap)
        if not np.isfinite(sl) or not np.isfinite(tp):
            return None

        # ── minimum stop distance (ITER_34, loss forensics 08-26) ──────────
        # Same defect as _apply_range_geometry: a sub-ATR stop gets noise
        # stopped inside the range. The SL stays beyond the wick but never
        # closer than 0.4 * ATR from the fill level.
        _stop_floor = 0.40 * atr
        if direction == "LONG" and _fill - sl < _stop_floor:
            sl = _fill - _stop_floor
        if direction == "SHORT" and sl - _fill < _stop_floor:
            sl = _fill + _stop_floor

        # ── ZONE-AWARE SL — per spec Part E ────────────────────────────
        # "Stop placement should sit beyond the far edge of the nearest
        # *opposing* zone, so the stop's meaning is 'this zone failed to
        # hold,' not an arbitrary ATR multiple."
        if registry is not None:
            try:
                _ze_sl = ZoneEngine(registry)
                if _ze_sl.has_registry:
                    _zone_sl = _ze_sl.structural_stop(_fill, direction, atr)
                    if _zone_sl is not None and np.isfinite(_zone_sl):
                        # Use zone SL only if it's tighter (better RR)
                        # but never looser than 0.4 ATR from fill
                        _zone_sl_dist = abs(_fill - _zone_sl)
                        _zone_side_ok = (
                            (direction == "SHORT" and _zone_sl > _fill)
                            or (direction == "LONG" and _zone_sl < _fill))
                        if _zone_side_ok and _zone_sl_dist >= _stop_floor:
                            sl = _zone_sl
            except Exception:
                pass

        # ── 5M WICK ZONE REFINEMENT (ITER_34+) ──────────────────────────────
        # Use the 5M wick zones (pre-computed in enhancement.py) to find a
        # BETTER entry — a LIMIT at a 5M wick extreme instead of the 15M close.
        # The 5M chart shows where the market actually bounces (wick clusters
        # = support/resistance). LIMIT entries at these wick extremes give
        # sniper entries with high RR.
        _5m_refined = False
        # AUDIT FIX (Sep 17): same poison-rr guard as the geometry path — the
        # refinement level must be near the fill, rr measured from the REAL
        # fill, and the stop must never sit farther than the geo/structural
        # stop it is replacing. A "support" 6+ ATR below the fill is not a
        # refinement, it is a different trade with a fabricated R:R.
        if "m5_nearest_support" in df.columns and direction == "LONG":
            _m5_sup = float(_sg(df, "m5_nearest_support", i)) if not pd.isna(_sg(df, "m5_nearest_support", i)) else None
            _m5_sup_dist = float(_sg(df, "m5_support_dist_atr", i)) if not pd.isna(_sg(df, "m5_support_dist_atr", i)) else 999.0
            _m5_sup_touches = int(_sg(df, "m5_support_touches", i)) if "m5_support_touches" in df.columns else 0
            # Use 5M support zone if it's within 1.0 ATR and has 2+ touches
            if (_m5_sup is not None and _m5_sup_dist < 1.0 and _m5_sup_touches >= 2
                    and _m5_sup < _fill and (_fill - _m5_sup) <= 2.0 * atr):
                # Entry at the 5M support wick
                _5m_entry = _m5_sup
                _5m_sl = _5m_entry - 0.15 * atr  # SL just below the wick
                _5m_tp = tp  # keep the original TP
                _5m_rr = abs(_5m_tp - _5m_entry) / max(abs(_5m_entry - _5m_sl), 1e-9)
                _geo_stop_s = abs(_fill - float(sl))
                # Only use 5M entry if it's a genuine improvement
                if _5m_rr > 2.0 and _5m_entry < _fill \
                        and (_5m_entry - _5m_sl) <= max(_geo_stop_s, 0.4 * atr):
                    _fill = _5m_entry
                    sl = _5m_sl
                    tp = _5m_tp
                    _5m_refined = True
        elif "m5_nearest_resistance" in df.columns and direction == "SHORT":
            _m5_res = float(_sg(df, "m5_nearest_resistance", i)) if not pd.isna(_sg(df, "m5_nearest_resistance", i)) else None
            _m5_res_dist = float(_sg(df, "m5_resistance_dist_atr", i)) if not pd.isna(_sg(df, "m5_resistance_dist_atr", i)) else 999.0
            _m5_res_touches = int(_sg(df, "m5_resistance_touches", i)) if "m5_resistance_touches" in df.columns else 0
            # Use 5M resistance zone if it's within 1.0 ATR and has 2+ touches
            if (_m5_res is not None and _m5_res_dist < 1.0 and _m5_res_touches >= 2
                    and _m5_res > _fill and (_m5_res - _fill) <= 2.0 * atr):
                _5m_entry = _m5_res
                _5m_sl = _5m_entry + 0.15 * atr  # SL just above the wick
                _5m_tp = tp
                _5m_rr = abs(_5m_tp - _5m_entry) / max(abs(_5m_entry - _5m_sl), 1e-9)
                _geo_stop_s = abs(float(sl) - _fill)
                if _5m_rr > 2.0 and _5m_entry > _fill \
                        and (_5m_sl - _5m_entry) <= max(_geo_stop_s, 0.4 * atr):
                    _fill = _5m_entry
                    sl = _5m_sl
                    tp = _5m_tp
                    _5m_refined = True

        # structural R:R from the wick geometry (never a downstream rejection)
        stop_dist = abs(_fill - sl)
        if stop_dist < 1e-9:
            return None
        struct_rr = abs(tp - _fill) / stop_dist

        # Score the CRT setup: structural setup, high conviction tier. Sniper
        # (confluence+MSS) upgrades tier; standard CRT still trades.
        crt_score = float(row.get("crt_score", 0.0)) or 0.0
        # FIX (Sep 22): _flow_boost/_narr_boost/_leg_quality were only computed
        # ~100 lines BELOW this line — referencing them here raised NameError
        # on every CRT event (swallowed → event dropped). Initialize neutral
        # defaults; the module-boost computation later in this function
        # overwrites them before the trade dict is built.
        _flow_boost = 0.0
        _narr_boost = 0.0
        _leg_quality = 0.5
        # EVIDENCE-DIMENSION MULTIPLIER (Sep 22): the event's generation-time
        # quality dimensions (now inherited across the active window by the
        # enhancement layer) modulate the score CONTINUOUSLY — location
        # (key level, zone), execution (sweep, CSD), structure, RR, HTF
        # alignment. Weak-execution events at strong locations rank lower
        # instead of trading on location alone. Reweight, never gate.
        _ev_keys = ("crt_htf_alignment", "crt_key_level_quality", "crt_sweep_quality",
                    "crt_csd_quality", "crt_structure_quality", "crt_rr_quality",
                    "crt_zone_quality")
        _ev_w = (0.10, 0.20, 0.15, 0.20, 0.10, 0.10, 0.15)
        _ev_acc = 0.0
        for _ek, _ew in zip(_ev_keys, _ev_w):
            _ev = float(row.get(_ek, 0.5))
            _ev_acc += (_ev if np.isfinite(_ev) else 0.5) * _ew
        _crt_evidence_mean = _ev_acc
        _evidence_mult = 0.85 + 0.30 * (_ev_acc - 0.5)  # [0.85, 1.15]
        # SPEC: Apply module boosts from institutional flow, narrative, leg analysis
        _module_boost = _flow_boost + _narr_boost + (_leg_quality - 0.5) * 0.10
        score = float(np.clip((crt_score + (0.12 if sniper else 0.05) - _crt_stale_penalty + _module_boost) * _evidence_mult, 0.30, 1.0))
        size, tier = _score_to_size_tier(score)
        bar_time = _sg(df, "datetime", i) if "datetime" in df.columns else None

        confluence = str(row.get("crt_confluence", "") or "")
        bias_dir = None
        if memory is not None and memory.htf_bias.get("direction"):
            bias_dir = memory.htf_bias["direction"]

        # ── EFFECTIVE-FILL HONESTY PRE-CHECK (Sep 22 coverage audit) ──────
        # The relay fills a LIMIT within ±$5 of the live price AS MARKET.
        # When the wick-level entry sits inside that band, the price this
        # trade can actually achieve is the live close — measure RR from
        # THERE before registering. Previously registration happened BEFORE
        # the final gate, so a gate-rejected event stayed dedup-blocked
        # forever: all 14 WAIT_RETEST events on Sep 17 (incl. a 7.7R LONG)
        # were registered → re-anchor-rejected → never re-fired → CRT
        # traded zero on a day its domain had 9 live bounces.
        _eff = None
        if direction == "LONG" and _close - entry_price < 5.0 and entry_price <= _close:
            _eff = _close
        elif direction == "SHORT" and entry_price - _close < 5.0 and entry_price >= _close:
            _eff = _close
        if _eff is not None:
            _eff_risk = abs(_eff - float(sl))
            _eff_rr = abs(float(tp) - _eff) / _eff_risk if _eff_risk > 1e-9 else 0.0
            if _eff_rr < 1.2:
                # Not tradeable at the price the relay will achieve — skip
                # WITHOUT registering so the event can re-fire when geometry
                # honors a real LIMIT (level leaves the band) or structure
                # improves. This is a logged, re-firable skip, not a miss.
                return None
            # Move the fill to the price the relay can actually achieve,
            # AND carry the same structural risk with it.  Snapping only
            # the entry left the old stop below a SHORT fill (Sep 24
            # 07:00 entry 4285.22 -> 4284.43 with stop 4282.40).
            _risk_before = abs(entry_price - float(sl))
            entry_price = _eff  # honest anchor: ship at the fill price
            sl = (entry_price + _risk_before if direction == "SHORT"
                  else entry_price - _risk_before)

        # Register the candidate in persistent memory so continuation cycles
        # can keep hunting this zone while it stays valid (proximity memory).
        # Seed the running extremes from the registration bar so invalidation
        # (reviewer #6) is accurate from the very first cycle, not the next.
        if memory is not None:
            _seed_hi = float(_sg(df, "high", i)) if "high" in df.columns else None
            _seed_lo = float(_sg(df, "low", i)) if "low" in df.columns else None
            memory.register_candidate(dict(
                event_id=_event_id,
                side=direction,
                extreme=float(sweep_extreme),
                entry_level=float(entry_level),
                opp_boundary=float(opp_boundary),
                confluence=confluence,
                atr=float(atr),
                formed=int(i),
                seed_hi=_seed_hi,
                seed_lo=_seed_lo,
            ))
            # Start re-entry campaign for continuation tracking
            try:
                from .reentry import ReentryEngine
                if not hasattr(memory, '_reentry_engine') or memory._reentry_engine is None:
                    memory._reentry_engine = ReentryEngine()
                _tp_for_camp = tp if np.isfinite(tp) else entry_level + 2.0 * atr
                memory._reentry_engine.start_campaign(
                    direction=direction,
                    strategy_source="CRT",
                    entry_price=float(entry_level),
                    stop_loss=float(sl),
                    target=float(_tp_for_camp),
                    htf_bias=htf_slope_pct,
                    bar_idx=int(i),
                    origin="CRT",
                )
            except Exception:
                pass

        # ── Run narrative, flow, and leg analysis BEFORE building the dict ──
        _narr_phase, _narr_conf, _narr_reason = "", 0.0, ""
        try:
            if _NarrativeEngine is not None:
                _narr = _NarrativeEngine()
                _narr_out = _narr.update(df, i)
                # NarrativeEngine.update() returns a MarketNarrative dataclass
                if hasattr(_narr_out, "current_phase"):
                    _narr_phase = str(getattr(_narr_out.current_phase, "value", _narr_out.current_phase))
                    _narr_conf  = float(getattr(_narr_out, "confidence", 0.0))
                    _narr_reason = str(getattr(_narr_out, "reasoning", ""))
                elif hasattr(_narr_out, "phase"):
                    _narr_phase = str(getattr(_narr_out, "phase", ""))
                    _narr_conf  = float(getattr(_narr_out, "confidence", 0.0))
                    _narr_reason = str(getattr(_narr_out, "reasoning", ""))
        except Exception:
            pass
        _inst_flow, _flow_str = "", 0.0
        try:
            _atr_val = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
            if _analyze_flow is not None:
                _flow_out = _analyze_flow(df, i, _atr_val)
                if isinstance(_flow_out, dict):
                    _inst_flow = str(_flow_out.get("flow_direction", ""))
                    _flow_str  = float(_flow_out.get("flow_strength", 0.0))
        except Exception:
            pass
        # SPEC 15.2: Wire institutional flow into CRT scoring
        # Strong institutional flow in the sweep direction -> boost score
        # Weak/absent flow -> reduce score
        _flow_boost = 0.0
        if _inst_flow:
            if (direction == "LONG" and _inst_flow == "BULLISH" and _flow_str > 0.6):
                _flow_boost = 0.10  # genuine institutional demand
            elif (direction == "SHORT" and _inst_flow == "BEARISH" and _flow_str > 0.6):
                _flow_boost = 0.10  # genuine institutional supply
            elif _flow_str > 0.5:
                _flow_boost = -0.05  # flow exists but weak/absent alignment
        _leg_quality = 0.5
        try:
            if multi_scale_overlay is not None:
                _leg_ms = multi_scale_overlay(df, i)
                if isinstance(_leg_ms, dict):
                    # Use alignment_strength as quality proxy (0-1)
                    _leg_quality = float(_leg_ms.get("alignment_strength", 0.5))
                elif hasattr(_leg_ms, "quality"):
                    _leg_quality = float(getattr(_leg_ms, "quality", 0.5))
        except Exception:
            pass

        # ── NARRATIVE / FLOW DIRECTION CONFIRMATION (CRT path) ──────────
        # Do not flip a CRT direction after its entry/SL/TP geometry has been
        # built.  Contradictory flow is retained below as audit evidence; an
        # opposite thesis must be generated with fresh, coherent geometry.
        _direction_conflict = bool(
            (direction == "LONG" and _inst_flow == "BEARISH" and _flow_str > 0.8) or
            (direction == "SHORT" and _inst_flow == "BULLISH" and _flow_str > 0.8) or
            (_narr_phase == "DISTRIBUTION" and direction == "LONG" and _narr_conf > 0.6) or
            (_narr_phase == "ACCUMULATION" and direction == "SHORT" and _narr_conf > 0.6)
        )
        # SPEC 15.3: Wire narrative engine into CRT scoring
        # If narrative phase matches CRT phase -> boost score
        # If narrative contradicts CRT -> reduce score
        _narr_boost = 0.0
        if _narr_phase:
            _crt_phase_match = (
                (_narr_phase == "ACCUMULATION" and direction == "LONG") or
                (_narr_phase == "DISTRIBUTION" and direction == "SHORT") or
                (_narr_phase == "MANIPULATION")  # CRT IS manipulation detection
            )
            if _crt_phase_match and _narr_conf > 0.5:
                _narr_boost = 0.08  # narrative confirms CRT thesis
            elif _direction_conflict:
                _narr_boost = -0.10  # narrative contradicts CRT thesis

        return dict(
            bar_idx               = int(i),
            bar_time              = bar_time,
            direction             = direction,
            entry_price           = entry_price,
            stop_loss             = float(sl),
            take_profit           = float(tp),
            tp_fill_wait          = float(tp),
            position_size         = size,
            composite             = score * 100.0,
            abs_composite         = score * 100.0,
            opportunity_score     = score,
            setup_tier            = tier,
            setup_scenario        = "CRT_SNIPER" if sniper else "CRT_RANGE",
            forced_low_confidence = False,
            degenerate_forced     = False,
            used_structural_tp    = True,
            setup_state           = "SCORED",
            setup_quality         = int(round(score * 6)),
            zone_type             = str(row.get("crt_range_type", "TIME_BLOCK")),
            sweep_type            = "CRT_SNIPER" if sniper else "CRT_RANGE",
            sweep_reclaim         = True,
            main_regime           = main_reg,
            sub_classifier        = sub_clf,
            regime_score          = score,
            session_label         = "",
            rejection_long        = 0.0,
            rejection_short       = 0.0,
            rejection_label       = "",
            acceptance_long       = 0.0,
            acceptance_short      = 0.0,
            momentum_label        = "",
            exhaustion_label      = "",
            exhaustion_long       = 0.3,
            exhaustion_short      = 0.3,
            compression_label     = "",
            expansion_label       = "",
            expansion_long        = 0.0,
            expansion_short       = 0.0,
            timing                = float(U.safe_get(df, "timing", i, 0.5)),
            struct_label          = "",
            structure_score       = 0.0,
            character_score       = 0.0,
            location_score        = 0.0,
            liquidity_score       = 0.0,
            exhaustion_score      = 0.0,
            long_penalty          = 1.0,
            short_penalty         = 1.0,
            narrative_mult        = 1.0,
            htf_slope             = htf_slope_pct,
            scorer_sub_clf        = sub_clf,
            exhaustion_flipped    = False,
            exhaustion_detected   = False,
            enh_note              = "setup_path=" + (
                "CRT_SNIPER_EARLY" if _crt_micro else ("CRT_SNIPER" if sniper else "CRT_RANGE")),
            enh_entry_hint        = "CRT_SNIPER" if (sniper or _crt_micro) else "CRT",
            enh_target_src        = "CRT_RANGE_FILL",
            enh_narrative         = str(row.get("narrative", "")),
            enh_chase             = False,
            enh_htfopen_setup     = False,
            # ITER_34 audit fields
            setup_path            = ("CRT_SNIPER_EARLY" if _crt_micro
                                     else ("CRT_SNIPER" if sniper else "CRT_RANGE")),
            htf_bias_at_signal    = bias_dir,
            confluence_type       = confluence or None,
            structural_rr         = round(struct_rr, 3),
            structural_defect_log = (list(memory.defect_log[-10:])
                                     if memory is not None else []),
            crt_entry_level       = float(entry_level),
            narrative_phase        = _narr_phase,
            narrative_confidence   = _narr_conf,
            narrative_reasoning   = _narr_reason,
            institutional_flow     = _inst_flow,
            flow_strength          = _flow_str,
            leg_analysis_quality   = _leg_quality,
            direction_conflict      = _direction_conflict,
            crt_key_level_type      = str(row.get("crt_key_level_type", "")),
            crt_key_level_fresh     = bool(row.get("crt_key_level_fresh", False)),
            # Candlestick geometry (Part A+B+C)
            candlestick_label      = "NEUTRAL",
            candlestick_long       = 0.0,
            candlestick_short      = 0.0,
            candlestick_evidence   = {},
            # SPEC 14: Full diagnostic fields
            order_type             = _crt_entry_type if '_crt_entry_type' in dir() else "MARKET",
            htf_slope_at_creation  = float(row.get("crt_session_htf", htf_slope_pct)),
            htf_slope_at_entry     = htf_slope_pct,
            htf_slope_shift        = htf_slope_pct - float(row.get("crt_session_htf", htf_slope_pct)),
            crt_evidence_dimensions = {
                "htf_alignment": float(row.get("crt_htf_alignment", 0.5)),
                "key_level_quality": float(row.get("crt_key_level_quality", 0.5)),
                "sweep_quality": float(row.get("crt_sweep_quality", 0.5)),
                "csd_quality": float(row.get("crt_csd_quality", 0.5)),
                "structure_quality": float(row.get("crt_structure_quality", 0.5)),
                "rr_quality": float(row.get("crt_rr_quality", 0.5)),
                "zone_quality": float(row.get("crt_zone_quality", 0.5)),
            },
            crt_confidence         = float(row.get("crt_confidence", score)),
            crt_rejection_reasons  = [],
            crt_flow_boost         = _flow_boost,
            crt_narrative_boost    = _narr_boost,
            crt_leg_quality        = _leg_quality,
        )
    except Exception:
        return None


def _apa_continuation_trade(df: pd.DataFrame, i: int, htf_slope_pct: float,
                            main_reg: str, sub_clf: str, memory) -> Optional[dict]:
    """Stage APA after confirmation and execute only on the later POI retest."""
    if _update_apa is None or i < 0 or i >= len(df) or memory is None:
        return None
    try:
        # LIVE BIAS FOR APA (Sep 29): the trend-join path reads the per-bar
        # directional bias (zero lag); the median stays for every legacy
        # consumer. Fallback to the passed value when the column is absent.
        try:
            _apa_bias = float(_sg(df, "dir_bias", i))
            if not np.isfinite(_apa_bias):
                _apa_bias = htf_slope_pct
        except Exception:
            _apa_bias = htf_slope_pct
        candidates = _update_apa(df, i, _apa_bias, memory)
        atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        px = float(df.close.iloc[i])
        # CONTRACT REPAIR (Sep 28 audit — APA never fired in any log):
        # this consumer required state == "WAIT_RETEST", a string the APA
        # engine NEVER produces (engine states: FORMING -> WATCH ->
        # CONFIRMATION_PENDING -> ENTRY_READY -> TRIGGERED; "WAIT_RETEST" is
        # not a CandidateState member and the register-path setdefault is a
        # no-op because to_dict() always carries `state`). It also read
        # cand["target"] — the dataclass field is `tp` (KeyError, swallowed)
        # — and scored from rejection_score/body_participation, which are
        # shoulder_rejection_score/activity_score in the engine. The whole
        # trend-join path was dead on arrival: repair the READ side only.
        # ENTRY_READY/TRIGGERED = "confirmed earlier, waiting for the POI
        # retest" — exactly the staging state this function executes.
        def _apa_state_str(_c):
            _s = _c.get("state")
            return str(getattr(_s, "value", _s))
        for cand in reversed(candidates):
            if (cand.get("invalidated") or cand.get("expired")
                    or _apa_state_str(cand) not in ("ENTRY_READY", "TRIGGERED", "WAIT_RETEST")):
                continue
            _tp_raw = cand.get("tp", cand.get("target"))
            if _tp_raw is None:
                continue
            direction, poi, sl, tp = cand["direction"], float(cand["poi"]), float(cand["invalidation"]), float(_tp_raw)
            # CHOCH JOIN-VETO (Sep 30, diagram-faithful): a with-trend join
            # is banned while a VALID_CHOCH AGAINST the join direction is
            # fresh (<= 12 bars) AND the entry has not reclaimed the broken
            # origin zone (the diagram's retest-buy only exists once price
            # is back through the zone). BOS never bans a join (continuation
            # fuel); SWEEP_HOLD against a join does not ban either (a held
            # zone bounce is the WITH-trend side). Offline ledger: fires on
            # the sep17 zombie (VALID_CHOCH LONG 7 bars before its SHORT
            # join into the day's capitulation), silent on all three APA
            # winners (sep18 254, sep28 265, sep17 flush-stages).
            try:
                from .choch_state import classify as _choch_at
                _st_evt = _choch_at(df, i, max(float(U.safe_get(df, "atr", i, 1.0)) or 1.0, 1e-9))
            except Exception:
                _st_evt = dict(state="NONE", side="")
            if _st_evt.get("state") == "VALID_CHOCH" \
                    and _st_evt.get("side") \
                    and _st_evt["side"] != direction \
                    and int(_st_evt.get("bars_since", 99)) <= 12:
                _cz = _st_evt.get("zone")
                _reclaimed = False
                if _cz:
                    _zlo, _zhi = min(_cz), max(_cz)
                    _reclaimed = (poi >= _zlo) if direction == "LONG" \
                        else (poi <= _zhi)
                if not _reclaimed:
                    continue  # the leg this join wants to resume is dead
            # TREND-LEG TP (Sep 28): an APA continuation's objective is the
            # trend leg, not the nearest micro-zone. When the zone-target
            # leaves < 1R after the structural SL (or inverts geometry),
            # upgrade to the persisted leg objective when that pays >= 1.6R
            # (the established target-the-leg discipline). A zone target that
            # already pays >= 1R stays authoritative.
            _risk0 = abs(poi - sl)
            _zone_pays = ((direction == "LONG" and tp > poi) or
                          (direction == "SHORT" and tp < poi))
            _rr_zone = (abs(tp - poi) / _risk0) if (_zone_pays and _risk0 > 1e-9) else 0.0
            if (not _zone_pays or _rr_zone < 1.0) and _risk0 > 1e-9:
                _leg = float(cand.get("leg_objective", 0.0) or 0.0)
                if _leg > 0 and abs(_leg - poi) / _risk0 >= 1.6:
                    tp = _leg
            # A candidate cannot fill on its BOS confirmation candle.
            if cand.get("bos_bar") is None or i <= int(cand["bos_bar"]):
                continue
            touched = float(df.low.iloc[i]) <= poi <= float(df.high.iloc[i])
            geometry = (direction == "LONG" and sl < poi < tp) or (direction == "SHORT" and tp < poi < sl)
            if not np.isfinite(tp) or not touched or not geometry:
                continue
            # LTF ENTRY TIMING (Sep 29 — avoid getting stopped): the fill
            # bar must show the pullback TURNING back with the trend on the
            # 5M precision TF. sep17's APA LONG staged into a bar whose 5M
            # slope was dead-flat bearish (0.000) and stopped; sep18's
            # winner filled with the 5M already turning (0.271). Slope is
            # the discriminator; range days keep the old timing.
            try:
                _apa_mm = str(_sg(df, "mkt_mode", i)) \
                    if "mkt_mode" in df.columns else "RANGE"
            except Exception:
                _apa_mm = "RANGE"
            if _apa_mm in ("TREND_UP", "TREND_DOWN"):
                # FILL-BAR CANDLE EVIDENCE (Sep 29 v2 — the LTF timing gate):
                # the 5M slope column reads 0.0 through shallow trend-day
                # consolidations (sep18: every pullback bar), so the retest
                # bar's own anatomy is the honest turn evidence. LONG join:
                # bull close OR a deep lower rejection wick (>= 0.50 of the
                # bar) — sep18's +25.94 filled on a 0.55 hammer; sep17's
                # stopped 17:15 fill was a 0.45 bear body with a 0.31 wick
                # (no turn evidence) and now waits. SHORT join mirrors.
                _o_f = float(_sg(df, "open", i)); _c_f = float(_sg(df, "close", i))
                _h_f = float(_sg(df, "high", i)); _l_f = float(_sg(df, "low", i))
                _rng_f = max(_h_f - _l_f, 1e-9)
                if direction == "LONG":
                    _turn_ok = (_c_f > _o_f) or \
                        ((_l_f - min(_o_f, _c_f)) / _rng_f <= 1e-9 and False) or \
                        ((min(_o_f, _c_f) - _l_f) / _rng_f >= 0.50)
                else:
                    _turn_ok = (_c_f < _o_f) or \
                        ((_h_f - max(_o_f, _c_f)) / _rng_f >= 0.50)
                if not _turn_ok:
                    continue  # pullback not turning yet — wait for next retest
            # STAIRCASE DEPTH BAND (Sep 29 ceiling; Sep 30 band, user spec):
            # the retrace must sit in a checkable depth band relative to the
            # leg it pulls back from. Ceiling > 0.85: the retrace has eaten
            # the leg — a reversal is forming, hand off to the fade read
            # (the evidence door's exhaustion branches), never force a
            # continuation into it. Floor < 0.38 in TREND mode only: the
            # pullback hasn't actually happened — joining there is chasing
            # the leg, not re-entering it. Dataset cross-check (offline
            # depth validator): both winners measured 0.44 — inside the
            # band; the sep17 97%-retrace zombie died at the ceiling;
            # no dataset fill sits below 0.38, so the floor costs nothing
            # observed while blocking the chase class generally.
            _leg_obj = float(cand.get("leg_objective", 0.0) or 0.0)
            _pb_ext = float(cand.get("pullback_extreme", 0.0) or 0.0)
            if _leg_obj > 0 and _pb_ext > 0:
                _pb_span = abs(_pb_ext - _leg_obj)
                if _pb_span > 1e-9:
                    _depth = abs(poi - _leg_obj) / _pb_span
                    if _depth > 0.85:
                        continue
                    if _depth < 0.38 and _apa_mm in ("TREND_UP", "TREND_DOWN"):
                        continue
            # JOIN PLANNED-RR FLOOR (Oct 1, Mechanism D — APA_ENTRY_TOO_LATE
            # quantified): a trend-join whose POI sits so close to its
            # invalidation that planned rr < 1.2 has no room for normal
            # retest noise — the late-join class (sep17 17:00 4362.98 LONG,
            # rr 1.038, MFE 2.31 → −10.57 = the day's Total DD). STRICT
            # (Oct 1 v34, ledger-proven): the SHIPPED trade's own rr must
            # clear the floor. A leg_rr bypass was A/B tested (g33) and
            # REJECTED: it cannot rescue sep18 254 (its 0.606R zone TP dies
            # at the final gate regardless — the TREND-LEG upgrade already
            # handles real leg cases) and it re-admitted the exact sep17
            # loser (−10.57) plus a cascade that suppressed the +14.50
            # bar-262 winner. The user rule stands: the SL can never be
            # wider than the TP on the trade actually placed.
            _join_rr = abs(tp - poi) / max(abs(poi - sl), 1e-9)
            if _join_rr < 1.2:
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"APA JOIN-RR floor: {direction} poi={poi:.2f} "
                            f"rr={_join_rr:.3f} < 1.2 — late-join refused, "
                            f"wait for fresh POI",
                            {"bar": i})
                    except Exception:
                        pass
                continue
            # JOIN RISK CAP (Oct 1, Mechanism D v2 — the monster-stop class):
            # rr >= 1.2 with a huge structural stop is not a join, it is a
            # sacrifice: v31 sep17 bar 212 APA SHORT 4295.76 carried a
            # 23.51-pt stop (2.17 ATR) and lost the full stop (−23.51 = the
            # day's Total DD) on a thin-MFE 05:00 join. The honest winners
            # measure risk 1.14 ATR (sep28 265) and 1.15 ATR (sep18 254) —
            # cap join risk at 1.2 ATR; wider-invalidation legs wait for a
            # nearer POI (the engine re-stages on the next retest).
            _apa_risk_atr = abs(poi - sl) / max(atr, 1e-9)
            if _apa_risk_atr > 1.2:
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"APA JOIN-RISK cap: {direction} poi={poi:.2f} "
                            f"risk={_apa_risk_atr:.2f} ATR > 1.2 — "
                            f"monster-stop join refused",
                            {"bar": i})
                    except Exception:
                        pass
                continue
            # (A misplaced copy of the AV_SWEEP target-reachability block sat
            # here and referenced an undefined `_path` — NameError, caught by
            # the outer except, so the APA consumer returned None on every
            # candidate after the risk cap (the missing sep28 265 winner).
            # The AV rule lives in _final_rr_gate (AV_SWEEP only). Oct 29.)
        # The entry was confirmed earlier; this bar is solely a fill/retest.
            cand["state"] = "ORDER_STAGED"
            rr = abs(tp - poi) / max(abs(poi - sl), 1e-9)
            # Engine field names with legacy fallbacks (see CONTRACT REPAIR).
            _rej = float(cand.get("shoulder_rejection_score",
                                  cand.get("rejection_score", 0.0)) or 0.0)
            _disp = float(cand.get("bos_displacement",
                                   cand.get("displacement_score", 0.0)) or 0.0)
            _part = float(cand.get("activity_score",
                                   cand.get("body_participation", 0.0)) or 0.0)
            score = float(np.clip(.45 + .18 * _rej +
                                  .18 * min(_disp, 1.0) +
                                  .19 * _part, .30, 1.0))
            size, tier = _score_to_size_tier(score)
            # Start re-entry campaign for APA continuation
            try:
                from .reentry import ReentryEngine
                if not hasattr(memory, '_reentry_engine') or memory._reentry_engine is None:
                    memory._reentry_engine = ReentryEngine()
                memory._reentry_engine.start_campaign(
                    direction=direction,
                    strategy_source="APA",
                    entry_price=poi,
                    stop_loss=sl,
                    target=tp,
                    htf_bias=htf_slope_pct,
                    bar_idx=i,
                    origin="APA",
                )
            except Exception:
                pass
            return dict(bar_idx=i, bar_time=df.datetime.iloc[i] if "datetime" in df else None,
                direction=direction, entry_price=poi, stop_loss=sl, take_profit=tp,
                tp_fill_wait=tp, position_size=size, composite=score * 100,
                abs_composite=score * 100, opportunity_score=score, setup_tier=tier,
                setup_scenario="APA_CONTINUATION", setup_path="APA_CONTINUATION",
                sweep_type="APA_CONTINUATION", sweep_reclaim=False, main_regime=main_reg,
                sub_classifier=sub_clf, structural_rr=round(rr, 3), crt_entry_level=poi,
                enh_entry_hint="APA_CONTINUATION", apa=cand, apa_state="ORDER_STAGED",
                apa_body_participation=cand.get("body_participation", 0),
                apa_evidence=cand.get("evidence", {}), forced_low_confidence=False,
                degenerate_forced=False, used_structural_tp=True, setup_state="SCORED")
    except Exception:
        # NEVER silent (Oct 29): a misplaced AV block referenced an
        # undefined _path here and this bare except hid it for a day --
        # the APA continuation consumer returned None on every candidate.
        try:
            if memory is not None:
                import traceback
                memory.log_defect(
                    "APA consumer error: " + traceback.format_exc(limit=2)
                    .strip().splitlines()[-1], {"bar": int(i)})
        except Exception:
            pass
        return None

def _try_memory_continuation(df: pd.DataFrame, i: int, htf_slope_pct: float,
                             main_reg: str, sub_clf: str,
                             memory) -> Optional[dict]:
    """ITER_34 — continuation trades from persistent state memory.

    When no fresh CRT_SNIPER fires this cycle, the engine must still be in
    continuation with the market story: a remembered candidate whose entry
    wick is NEAR current price (proximity memory) is re-offered with the same
    wick geometry, so the bot keeps hunting the zone as the market progresses
    instead of re-scoring an isolated candle from scratch. Fires at most once
    per 3 bars per candidate to avoid spamming the same level.
    """
    try:
        if memory is None or i is None or i < 0 or i >= len(df):
            return None
        atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        if atr <= 0:
            atr = 1.0
        px = float(_sg(df, "close", i))
        for cand in memory.live_candidates():
            entry_level = cand.get("entry_level")
            side = cand.get("side")
            extreme = cand.get("extreme")
            opp = cand.get("opp_boundary")
            if entry_level is None or not np.isfinite(float(entry_level)):
                continue
            if side not in ("LONG", "SHORT") or extreme is None or opp is None:
                continue
            # proximity: price must be within ~0.5 ATR of the remembered wick
            if abs(px - float(entry_level)) > 0.5 * atr:
                continue
            # zone-hot guard: never continue a zone the market just stopped us
            # on (08-27 forensics: the same 2518.34 SHORT re-fired 4× in 4h).
            if memory.zone_hot(side, float(entry_level), atr, bar=int(i)):
                cand["invalidated"] = True   # stop hunting it altogether
                continue
            # SL sanity: the remembered sweep extreme (SL anchor) must be within
            # ~1.5 ATR of the entry — a candidate whose stop is 6 ATR away is
            # stale geometry from an old sweep, not a live continuation.
            if extreme is not None and np.isfinite(float(extreme)):
                if abs(float(entry_level) - float(extreme)) > 1.5 * atr:
                    cand["invalidated"] = True
                    continue
            # throttle: max one continuation per candidate per 3 bars
            if i - int(cand.get("last_fired", -10**9)) < 3:
                continue
            # Layer 1 steering: 4H bias must still allow the direction
            if memory.htf_bias.get("direction"):
                _b = memory.htf_bias["direction"]
                if (_b == "LONG" and side != "LONG") or \
                   (_b == "SHORT" and side != "SHORT"):
                    continue
            cand["last_fired"] = int(i)

            # ── Same wick geometry as the CRT_RANGE / range-fill paths ───────
            # (reviewer #2): the continuation MUST obey the identical 0.4-ATR
            # minimum stop floor and anchor the R:R at the FILL level (the
            # entry wick), not the analysis close — otherwise a hairline-wick
            # candidate degenerates into a sub-ATR noise stop and the RR is
            # measured from the wrong price.
            buf = max(0.15 * atr, 0.10)
            sl = float(extreme) - buf if side == "LONG" else float(extreme) + buf
            tp = float(opp)
            if not np.isfinite(sl) or not np.isfinite(tp):
                continue
            _remembered = (float(entry_level)
                           if np.isfinite(float(entry_level)) else px)
            # A remembered wick is a LIMIT only when it is still on the
            # patient side of the market.  If price has already traded
            # through it, the honest entry is the live price, not a stale
            # level behind the market.  Previously the function returned
            # entry_price=px while measuring SL/TP/RR from the remembered
            # level, so the shipped geometry could differ from the geometry
            # that was validated.
            if side == "LONG":
                _order_kind = "LIMIT" if _remembered <= px else "MARKET"
            else:
                _order_kind = "LIMIT" if _remembered >= px else "MARKET"
            _fill = _remembered if _order_kind == "LIMIT" else px
            _stop_floor = 0.40 * atr
            if side == "LONG" and _fill - sl < _stop_floor:
                sl = _fill - _stop_floor
            if side == "SHORT" and sl - _fill < _stop_floor:
                sl = _fill + _stop_floor
            stop_dist = abs(_fill - sl)
            if stop_dist < 1e-9:
                continue
            _reward = ((tp - _fill) if side == "LONG" else (_fill - tp))
            struct_rr = _reward / stop_dist
            if _reward <= 0 or struct_rr < 1.2:
                continue
            score = float(np.clip(0.55, 0.0, 1.0))
            size, tier = _score_to_size_tier(score)
            bar_time = _sg(df, "datetime", i) if "datetime" in df.columns else None
            bias_dir = memory.htf_bias.get("direction")
            return dict(
                bar_idx               = int(i),
                bar_time              = bar_time,
                direction             = side,
                entry_price           = float(_fill),
                execution_type        = _order_kind,
                exec_kind             = _order_kind,
                entry_kind            = "MEMORY_WICK_RETEST",
                stop_loss             = float(sl),
                take_profit           = float(tp),
                tp_fill_wait          = float(tp),
                position_size         = size,
                composite             = score * 100.0,
                abs_composite         = score * 100.0,
                opportunity_score     = score,
                setup_tier            = tier,
                setup_scenario        = "CRT_CONTINUATION",
                forced_low_confidence = False,
                degenerate_forced     = False,
                used_structural_tp    = True,
                setup_state           = "SCORED",
                setup_quality         = int(round(score * 6)),
                zone_type             = "MEMORY",
                sweep_type            = "CRT_CONTINUATION",
                sweep_reclaim         = True,
                main_regime           = main_reg,
                sub_classifier        = sub_clf,
                regime_score          = score,
                session_label         = "",
                rejection_long        = 0.0,
                rejection_short       = 0.0,
                rejection_label       = "",
                acceptance_long       = 0.0,
                acceptance_short      = 0.0,
                momentum_label        = "",
                exhaustion_label      = "",
                exhaustion_long       = 0.3,
                exhaustion_short      = 0.3,
                compression_label     = "",
                expansion_label       = "",
                expansion_long        = 0.0,
                expansion_short       = 0.0,
                timing                = float(U.safe_get(df, "timing", i, 0.5)),
                struct_label          = "",
                structure_score       = 0.0,
                character_score       = 0.0,
                location_score        = 0.0,
                liquidity_score       = 0.0,
                exhaustion_score      = 0.0,
                long_penalty          = 1.0,
                short_penalty         = 1.0,
                narrative_mult        = 1.0,
                htf_slope             = htf_slope_pct,
                scorer_sub_clf        = sub_clf,
                exhaustion_flipped    = False,
                exhaustion_detected   = False,
                enh_note              = "setup_path=CRT_CONTINUATION",
                enh_entry_hint        = "CRT_SNIPER",
                enh_target_src        = "CRT_RANGE_FILL",
                enh_narrative         = memory.narrative or "",
                enh_chase             = False,
                enh_htfopen_setup     = False,
                setup_path            = "CRT_CONTINUATION",
                htf_bias_at_signal    = bias_dir,
                confluence_type       = cand.get("confluence") or None,
                structural_rr         = round(struct_rr, 3),
                structural_defect_log = list(memory.defect_log[-10:]),
                crt_entry_level       = float(entry_level),
            )
    except Exception:
        return None


# ── COUNTER-TREND EVIDENCE STANDARD (Sep 29, evidence-calibrated) ─────────
# Three-day ledger (~300 fills): counter-trend fades that WON all shared
# concrete OHLC evidence (tested boundary, no fresh expansion, near the
# level, agreeing candle — or a capitulation-flush reclaim); every
# knife-catch/stop-chase/mid-air fade lacked it. Asymmetric because the
# tape is: crash grinds print fake hammers (LONG fade needs bull close or
# >=0.75 absorption wick), rally tops reverse on ordinary rejection wicks.
_CT_MAX_EXT_ATR = 0.75
_CT_PROX_ATR = 1.5
_CT_FLUSH_ATR = 2.0
_CT_FLUSH_PROX = 2.0
_ct_last_branch = None   # observational: last evidence-door branch taken


def _ct_mark(branch):
    """Observational trace hook (ATLAS_CT_TRACE=1): remember which branch of
    the evidence door produced the verdict. Pure side channel — no behavior."""
    global _ct_last_branch
    try:
        if os.environ.get("ATLAS_CT_TRACE") == "1":
            _ct_last_branch = str(branch)
    except Exception:
        pass


# ── WITH-TREND JOIN EXEMPTION (Oct 2, sep29 forensic) ────────────────────
# The counter-trend DISCIPLINES in this engine (ZONE-SIDE FADE,
# DEFENDED-EXTREME TAG VETO) exist for one purpose: stop a FADE into a
# defended level.  Two paths are with-trend BY CONSTRUCTION and must never be
# caught by them —
#     APA_CONTINUATION  a trend join
#     STAIRCASE_REJOIN  a LIMIT on the retrace of a confirmed trend, emitted
#                      only in the direction the envelope trend is already
#                      travelling (see trading_engine/staircase.py)
#
# Both were being vetoed on sep29, and SILENTLY, because a veto only writes a
# defect line rather than refusing a ticket:
#     bar 220 ZONE-SIDE FADE   vs STAIRCASE_REJOIN LONG 4144.17
#     bar 231 ZONE-SIDE FADE   vs STAIRCASE_REJOIN LONG 4145.57
#     bar 244 ZONE-SIDE FADE   vs STAIRCASE_REJOIN LONG 4157.13
#     ...and when that was exempt, the very same three bars were caught by
#     DEFENDED-EXTREME instead ("0.61 ATR off ceiling 4148.34, 4 tags").
# Those are exactly the staircase steps the offline probe measured at +18.27
# and +16.21 (probe_staircase_rejoin.py, sep29 2 fills 2 wins +34.48).
#
# The exemption lives here, once, at the single semantic fact both gates were
# missing, instead of being copied into each gate — which is how a third gate
# would have been missed. It does NOT weaken either discipline for a genuine
# counter-trend fade: those still have to prove exhaustion, unchanged.
_CT_JOIN_PATHS = ("APA_CONTINUATION", "STAIRCASE_REJOIN")
# Reclaim paths already carry their own evidence: a closed M5 structure
# reclaim is the bullish mirror of the knife-catch, not the knife itself.
# Oct 23 04:45 M5_MICRO_RECLAIM LONG was the exact reversal the day offered
# (+14.16, R 3.95); the counter-H4 knife-catch clause refused it at 15% of
# the range with exh=2.  Exempt the reclaim path from THAT clause only; its
# late-entry/range-ceiling clauses still apply.
# Paths that carry their OWN sweep/reclaim evidence and are therefore exempt
# from the storyline fence's knife-catch branch. RECLAIM_CONT (Oct 28) is the
# failed-breakdown reclaim: the fence's own docstring says a real reversal
# must come from a sweep/BOS/reclaim path -- this is one. Measured: without
# the exemption the Oct23 conversion (1.88R structural) was refused as a
# "knife-catch" while being exactly the reclaim the fence asks for.
_CT_RECLAIM_PATHS = ("M5_MICRO_RECLAIM", "M5_GROUPED_LEG_RETEST",
                     "RECLAIM_CONT", "V_RECLAIM_CONT")


def _is_join_path(trade):
    """True only for paths that join a trend BY CONSTRUCTION.

    Deliberately narrow — no mkt_mode clause.  DEFENDED-EXTREME never had a
    with-trend exemption and is not widened here for anything else: when the
    first version of this fix reused the looser _is_with_trend_join() it
    quietly opened that veto for every mkt_mode-aligned trade and cost sep18
    9.32 points. One gate, one change, nothing else moved.
    """
    try:
        return str(trade.get("setup_path", "")) in _CT_JOIN_PATHS
    except Exception:
        return False


def _m5_reclaim_targets_before_defended_extreme(
        trade: dict, direction: str, entry: float, target: float,
        extreme: float) -> bool:
    """Whether a confirmed M5 reclaim uses a defended level as its objective.

    This is intentionally narrower than an exemption for all M5 entries: the
    model must carry its own sweep/reclaim evidence and confirmed 15M swing
    target, with the target on the near side of the obstacle.
    """
    if (not isinstance(trade, dict)
            or str(trade.get("setup_path", "")) != "M5_MICRO_RECLAIM"
            or str(trade.get("entry_kind", "")) != "M5_SWING_RECLAIM"
            or not bool(trade.get("sweep_reclaim", False))
            or not str(trade.get("target_source", ""))
                .startswith("confirmed_15m_liquidity")):
        return False
    try:
        pivot = float(trade.get("m5_pivot_price", np.nan))
        if not np.isfinite([pivot, entry, target, extreme]).all():
            return False
        if direction == "LONG":
            return pivot < entry < target <= extreme
        if direction == "SHORT":
            return pivot > entry > target >= extreme
    except Exception:
        return False
    return False


def _is_with_trend_join(trade, df, i, direction):
    """True when this ticket joins a trend rather than fading one."""
    try:
        if _is_join_path(trade):
            return True
        mode = str(_sg(df, "mkt_mode", i)) if "mkt_mode" in df.columns else "RANGE"
        return ((direction == "LONG" and mode.startswith("TREND_UP")) or
                (direction == "SHORT" and mode.startswith("TREND_DOWN")))
    except Exception:
        return False


def _av_counter_evidence_core(df, i, direction, entry, close, window=48):
    """True when a counter-trend fade has concrete evidence, or the trade is
    with-trend / the day is not in a sustained trend (no-op on RANGE days
    and for with-trend entries — those keep the deployed behavior 100%)."""
    try:
        mode = str(_sg(df, "mkt_mode", i)) if "mkt_mode" in df.columns else "RANGE"
        trend_dir = "LONG" if mode == "TREND_UP" else (
            "SHORT" if mode == "TREND_DOWN" else None)
        if trend_dir is None or direction == trend_dir:
            _ct_mark("with_trend_or_range")
            return True  # with-trend or RANGE day: deployed behavior
        atr = float(_sg(df, "atr", i)) or 1.0
        lo_prev = float(df["low"].iloc[max(0, i - window + 1):i].min())
        hi_prev = float(df["high"].iloc[max(0, i - window + 1):i].max())
        cur_lo = float(_sg(df, "low", i)); cur_hi = float(_sg(df, "high", i))
        o = float(_sg(df, "open", i)); c = float(_sg(df, "close", i))
        rng = max(cur_hi - cur_lo, 1e-9)
        up_w = (cur_hi - max(o, c)) / rng
        dn_w = (min(o, c) - cur_lo) / rng
        # fresh expansion against the trend is continuation, never a fade
        if direction == "SHORT":
            # CHOCH ZONE-SIDE RULE (Sep 30, diagram-faithful, 11/11 ledger):
            # a counter-trend SHORT must NOT originate inside/at the
            # leg-origin DEMAND zone (selling inside demand = stop-run
            # side; v16 losers 4286.30/4348.21/4365.79/4356.64/4311.85 all
            # inside-or-0.5-ATR-of the zone, every winner outside). The
            # legitimate fade entry the diagrams teach — the RETEST of a
             # zone just broken by a VALID_CHOCH — is admitted explicitly.
            try:
                from .choch_state import fade_zone_context as _fzc
                _zctx = _fzc(df, i, direction, entry, atr)
            except Exception:
                _zctx = dict(inside_zone=False, retest_of_choch=False)
            if _zctx.get("inside_zone") and not _zctx.get("retest_of_choch"):
                _ct_mark("SHORT:inside_origin_demand")
                return False
            _sub = str(_sg(df, "sub_classifier", i)) \
                if "sub_classifier" in df.columns else ""
            _exhausted = ("EXHAUST" in _sub.upper()) \
                or ("LIQUIDITY" in _sub.upper())
            # ENTRY-BASED STRUCTURE TEST (Sep 30, v15): a trader marks the
            # LEVEL, not the candle. A counter-trend SHORT is located either
            # AT the supply extreme (entry within 1 ATR of the window high),
            # ON a TESTED lower-high shelf, or AT a fresh VALID_CHOCH retest
            # (the diagram's fade entry).
            _span = max(hi_prev - lo_prev, 1e-9)
            _d1 = (hi_prev - entry) / atr
            _loc = (entry - lo_prev) / _span
            _lh = 0
            for j in range(max(1, i - 32), i - 1):
                _hj = float(_sg(df, "high", j))
                if (_hj > float(_sg(df, "high", j - 1))
                        and float(_sg(df, "close", j + 1)) < _hj
                        and float(_sg(df, "close", j + 2)) < _hj
                        and _hj > entry + 0.25 * atr):
                    _lh += 1
            _top_zone = (_d1 <= 1.0) or (_lh >= 4 and _loc >= 0.60) \
                or _zctx.get("retest_of_choch", False)
            if not (_exhausted or _top_zone):
                _ct_mark("SHORT:mid_structure_no_exhaustion")
                return False
            if (cur_hi - hi_prev) > _CT_MAX_EXT_ATR * atr:
                _ct_mark("SHORT:fresh_expansion")
                return False
            tb = np.where(df["high"].iloc[max(0, i - window + 1):i].to_numpy(float)
                          >= hi_prev - 0.5 * atr)[0]
            prox = hi_prev - entry
            if (len(tb) >= 2 and len(tb) >= 2 and int(tb[-1] - tb[0]) >= 4
                    and prox <= _CT_PROX_ATR * atr):
                if (c < o) or (up_w >= 0.25):
                    _ct_mark("SHORT:boundary_retest")
                    return True
            # capitulation-flush reclaim (up-flush -> short fade)
            for k in range(max(0, i - 3), i + 1):
                k_hi = float(_sg(df, "high", k)); k_lo = float(_sg(df, "low", k))
                k_o = float(_sg(df, "open", k)); k_c = float(_sg(df, "close", k))
                if (k_hi - k_lo) >= _CT_FLUSH_ATR * atr and k_c > k_o:
                    if close < k_c and 0.0 <= k_hi - entry <= _CT_FLUSH_PROX * atr:
                        _ct_mark("SHORT:flush_reclaim")
                        return True
            # V-TURN ABSORPTION (mirror): blowoff high >= 5 bars old, price
            # >= 2.5 ATR off it, falling momentum, agreeing candle.
            _seg_hi = df["high"].iloc[max(0, i - 47):i + 1].to_numpy(float)
            _hi_pos = int(np.argmax(_seg_hi))
            _hi_age = (len(_seg_hi) - 1) - _hi_pos
            _hi_val = float(_seg_hi.max())
            _c3 = float(_sg(df, "close", i - 3)) if i >= 3 else close
            _fb_lo = float(df["low"].iloc[max(0, i - 47) + _hi_pos + 1:
                                           max(0, i - 47) + _hi_pos + 7].min()) \
                if _hi_pos + 6 <= len(_seg_hi) else 1e9
            if (_hi_age >= 5 and _hi_val - close >= 2.5 * atr
                    and close < _c3 and (c < o or up_w >= 0.5)
                    and close < _fb_lo):
                _ct_mark("SHORT:v_turn_absorption")
                return True
            # FULL-RECLAIM TURN (mirror): a >= 2-ATR blowoff flush within
            # the last 12 bars whose extreme has since been fully reclaimed
            # to the downside — patient fade at the reclaimed zone.
            for k in range(max(0, i - 11), i + 1):
                k_hi = float(_sg(df, "high", k)); k_lo = float(_sg(df, "low", k))
                k_o = float(_sg(df, "open", k)); k_c = float(_sg(df, "close", k))
                if (k_hi - k_lo) >= _CT_FLUSH_ATR * atr and k_c > k_o:
                    if close < k_c and close < (k_hi + k_lo) / 2.0:
                        _ct_mark("SHORT:full_reclaim_turn")
                        return True
            _ct_mark("SHORT:no_evidence")
            return False
        else:
            # CHOCH ZONE-SIDE RULE mirror (Sep 30): a counter-trend LONG
            # must not originate inside/at leg-origin SUPPLY (buying inside
            # supply = stop-run side); the diagram's fade entry — retest of
            # a zone just broken by a bullish VALID_CHOCH — is admitted.
            try:
                from .choch_state import fade_zone_context as _fzc_l
                _zctx_l = _fzc_l(df, i, direction, entry, atr)
            except Exception:
                _zctx_l = dict(inside_zone=False, retest_of_choch=False)
            if _zctx_l.get("inside_zone") and not _zctx_l.get("retest_of_choch"):
                _ct_mark("LONG:inside_origin_supply")
                return False
            if (lo_prev - cur_lo) > _CT_MAX_EXT_ATR * atr:
                _ct_mark("LONG:fresh_expansion")
                return False
            tb = np.where(df["low"].iloc[max(0, i - window + 1):i].to_numpy(float)
                          <= lo_prev + 0.5 * atr)[0]
            prox = entry - lo_prev
            if (len(tb) >= 2 and int(tb[-1] - tb[0]) >= 4
                    and prox <= _CT_PROX_ATR * atr):
                if (c > o) or (dn_w >= 0.75):
                    _ct_mark("LONG:boundary_retest")
                    return True
            # capitulation-flush reclaim (down-flush -> long fade)
            for k in range(max(0, i - 3), i + 1):
                k_hi = float(_sg(df, "high", k)); k_lo = float(_sg(df, "low", k))
                k_o = float(_sg(df, "open", k)); k_c = float(_sg(df, "close", k))
                if (k_hi - k_lo) >= _CT_FLUSH_ATR * atr and k_c < k_o:
                    if close > k_c and 0.0 <= entry - k_lo <= _CT_FLUSH_PROX * atr:
                        _ct_mark("LONG:flush_reclaim")
                        return True
            # V-TURN ABSORPTION (Sep 29, sep17 +74.25/+61.96 class): the
            # capitulation low was set >= 5 bars ago, price has recovered
            # >= 2.5 ATR off it, and recovery MOMENTUM is live (close above
            # the close 3 bars ago) with an agreeing candle. This is the
            # user-defined exhaustion fade: the flush is absorbed and the
            # turn is printed — a with-the-turn entry, not a knife-catch.
            # sep28's knife bars all hug FRESH lows (low < 5 bars old, or
            # falling close) — they fail every element.
            _seg_lo = df["low"].iloc[max(0, i - 47):i + 1].to_numpy(float)
            _lo_pos = int(np.argmin(_seg_lo))
            _lo_age = (len(_seg_lo) - 1) - _lo_pos      # bars since the low
            _lo_val = float(_seg_lo.min())
            _c3 = float(_sg(df, "close", i - 3)) if i >= 3 else close
            # ...and the recovery must have EXCEEDED its own first bounce
            # high (the 6 bars after the low) — resumption proven. sep17
            # 211 (+56.74) broke its first bounce; sep28 267 (-15.62) bought
            # INSIDE the established lower-high structure and failed.
            _fb_hi = float(df["high"].iloc[max(0, i - 47) + _lo_pos + 1:
                                            max(0, i - 47) + _lo_pos + 7].max()) \
                if _lo_pos + 6 <= len(_seg_lo) else -1e9
            # MOMENTUM DUAL (Sep 29 v2): either the close is above the close
            # 3 bars back (classic resumption) OR the bar itself closed at
            # the top of its range with the flush low 4+ bars absorbed
            # (sep17 bar 200: bear BODY but up_wick 0.00, close 4302.81 >
            # flush close 4295.43 — the capitulation was already reclaimed;
            # a LIMIT at the flush zone staged THE +74.25 ride).
            _top_close = up_w <= 0.10   # bar closed at its own high
            _mom_ok = (close > _c3) or _top_close
            if (_lo_age >= 5 and close - _lo_val >= 2.5 * atr
                    and _mom_ok and (c > o or dn_w >= 0.5 or up_w <= 0.10)
                    and close > _fb_hi):
                _ct_mark("LONG:v_turn_absorption")
                return True
            # FULL-RECLAIM TURN (Sep 29, sep17 +61.96 class): a >= 2-ATR
            # capitulation flush within the last 12 bars whose extreme has
            # since been FULLY reclaimed (close back above the flush bar's
            # close and above its midpoint) — the flush was absorbed, the
            # turn is printed. A LIMIT resting at the reclaimed flush zone
            # is the patient entry, not a knife-catch.
            for k in range(max(0, i - 11), i + 1):
                k_hi = float(_sg(df, "high", k)); k_lo = float(_sg(df, "low", k))
                k_o = float(_sg(df, "open", k)); k_c = float(_sg(df, "close", k))
                if (k_hi - k_lo) >= _CT_FLUSH_ATR * atr and k_c < k_o:
                    if close > k_c and close > (k_hi + k_lo) / 2.0:
                        _ct_mark("LONG:full_reclaim_turn")
                        return True
            # EXHAUSTION-FLUSH STAGE (Sep 29 v14; GENERALIZED Sep 30): the
            # LIMIT rests IN a just-printed capitulation zone when the tape
            # proves the flush was ABSORBED and the floor below is DEFENDED.
            # The capitulation is measured as a FLUSH LEG — a <= 3-bar span
            # whose cumulative range is >= _CT_FLUSH_ATR * ATR (structural,
            # not a single-bar magic number: a one-bar 2-ATR dump and a
            # two-bar 1.2+0.9-ATR capitulation are the same event). Four
            # elements, all checkable: (a) a flush leg ending within the
            # last 3 bars, (b) price since closed back above the leg's
            # closing low (absorption), (c) the regime itself prints
            # exhaustion (DECELERATING_EXHAUSTING / LIQUIDITY_GRAB), and
            # (d) the leg extreme sits on a prior defended touch within
            # 1.5 ATR in the last 48 bars (double-bottom, not a knife
            # through air). sep28's knives never reach here — fresh lows
            # fail (d) by construction. Mirror logic is structurally
            # available for SHORT/TREND_UP blowoffs; deliberately not
            # enabled until a dataset demands it (no speculative code).
            _sub_l = str(_sg(df, "sub_classifier", i)) \
                if "sub_classifier" in df.columns else ""
            if ("EXHAUST" in _sub_l.upper()) or ("LIQUIDITY" in _sub_l.upper()):
                for k_end in range(max(0, i - 3), i + 1):
                    for k_len in (1, 2, 3):
                        k0 = k_end - k_len + 1
                        if k0 < 0:
                            continue
                        leg_hi = float(df["high"].iloc[k0:k_end + 1].max())
                        leg_lo = float(df["low"].iloc[k0:k_end + 1].min())
                        leg_c = float(_sg(df, "close", k_end))
                        if (leg_hi - leg_lo) >= _CT_FLUSH_ATR * atr \
                                and leg_c < float(_sg(df, "open", k_end)):
                            if close > leg_c and \
                                    0.0 <= entry - leg_lo <= _CT_FLUSH_PROX * atr:
                                _floor = np.where(
                                    df["low"].iloc[max(0, i - 48):k0].to_numpy(float)
                                    <= leg_lo + 1.5 * atr)[0] if k0 > 0 else []
                                if len(_floor) >= 1:
                                    _ct_mark("LONG:exhaustion_flush_stage")
                                    return True
            _ct_mark("LONG:no_evidence")
            return False
    except Exception:
        return True  # never kill the deployed behavior on a probe error


def _av_market_opposes_grouped_leg(df, i, direction, entry, close):
    """Describe an A/V market entry that contradicts the just-seen 30M leg.

    Four completed 15M candles are grouped into two 30M legs. A market fade is
    deferred only when those grouped floors/ceilings advance against the
    proposed side and the trigger closes with force in that adverse direction.
    Patient A/V limits are untouched.
    """
    try:
        if i < 4 or i >= len(df) or direction not in ("LONG", "SHORT"):
            return None
        # This is the relay's MARKET class. A patient level order stays a fade.
        if direction == "SHORT":
            if entry < close - 0.01 or entry > close + 5.0:
                return None
        elif entry > close + 0.01 or entry < close - 5.0:
            return None
        atr = float(_sg(df, "atr", i)) if "atr" in df.columns else 0.0
        if not np.isfinite(atr) or atr <= 0:
            return None
        first = df.iloc[i - 4:i - 2]
        second = df.iloc[i - 2:i]
        if len(first) != 2 or len(second) != 2:
            return None
        o = float(_sg(df, "open", i)); h = float(_sg(df, "high", i))
        low = float(_sg(df, "low", i)); c = float(_sg(df, "close", i))
        cpos = (c - low) / max(h - low, 1e-9)
        body = c - o
        step = max(0.05 * atr, 0.05)
        if direction == "SHORT":
            first_floor = float(first["low"].astype(float).min())
            second_floor = float(second["low"].astype(float).min())
            if (second_floor >= first_floor + step
                    and body >= 0.15 * atr and cpos >= 0.72
                    and c > float(_sg(df, "close", i - 1))):
                return (f"A/V market short conflicts with two rising 30M leg "
                        f"floors ({first_floor:.2f}->{second_floor:.2f}) and "
                        "a bullish close in the top 28%; wait for a bearish "
                        "rejection/structure break")
        else:
            first_ceiling = float(first["high"].astype(float).max())
            second_ceiling = float(second["high"].astype(float).max())
            if (second_ceiling <= first_ceiling - step
                    and body <= -0.15 * atr and cpos <= 0.28
                    and c < float(_sg(df, "close", i - 1))):
                return (f"A/V market long conflicts with two falling 30M leg "
                        f"ceilings ({first_ceiling:.2f}->{second_ceiling:.2f}) "
                        "and a bearish close in the bottom 28%; wait for a "
                        "bullish rejection/structure break")
    except Exception:
        return None
    return None


def _select_av_candidate_after_leg_conflict(df, i, candidates):
    """Promote the best still-valid A/V idea when the top idea fights the leg.

    A/V may produce several independent candidates from nearby liquidity
    levels.  Selecting only the highest-RR one and then deferring it for a
    forceful opposing 30M leg can discard a separately valid continuation or
    patient retracement.  Rank as before, but give each candidate the same
    grouped-leg read used by the ship gate; choose the first non-conflicting
    candidate.  If every candidate conflicts, retain the original top-ranked
    one so the existing guard logs/defer behavior unchanged.
    """
    if not candidates:
        return None
    ranked = sorted(
        candidates,
        key=lambda c: float(c.get("rr", 0.0) or 0.0),
        reverse=True,
    )
    top = ranked[0]
    try:
        close = float(_sg(df, "close", int(i)))
    except Exception:
        return top
    for candidate in ranked:
        try:
            direction = str(candidate.get("direction", "")).upper()
            entry = float(candidate.get("entry_price", close))
            conflict = _av_market_opposes_grouped_leg(
                df, int(i), direction, entry, close)
        except Exception:
            # Do not let an incomplete secondary candidate suppress the
            # previously selected top candidate; the downstream gates remain
            # the authoritative validation path.
            continue
        if conflict is None:
            return candidate
    return top


def _m5_reclaim_opposes_market_av(df, i, av_candidate, m5_trade) -> bool:
    """Only allow a closed-5M reclaim to replace an opposing AV market quote.

    Patient AV limits and same-direction AV setups remain untouched. The
    candidate must be at the live close (within a small ATR-normalized quote
    tolerance), so this cannot replace a genuinely better resting price.
    """
    if not isinstance(av_candidate, dict) or not isinstance(m5_trade, dict):
        return False
    try:
        av_dir = str(av_candidate.get("direction", "")).upper()
        m5_dir = str(m5_trade.get("direction", "")).upper()
        if (av_dir not in ("LONG", "SHORT") or m5_dir not in ("LONG", "SHORT")
                or av_dir == m5_dir):
            return False
        # An explicitly staged LIMIT is an intentional price thesis, even if
        # its quote happens to sit close to the current close. Never let a
        # newly detected market reclaim silently replace that resting idea.
        if str(av_candidate.get("execution_type", "")).upper() == "LIMIT":
            return False
        close = float(_sg(df, "close", int(i)))
        av_entry = float(av_candidate.get("entry_price", close))
        atr = float(U.safe_get(df, "atr", int(i), 1.0)) or 1.0
        return abs(av_entry - close) <= max(0.02 * atr, 0.10)
    except Exception:
        return False


def _av_counter_evidence_ok(df, i, direction, entry, close, window=48):
    """Observational wrapper around the evidence-door core: when
    ATLAS_CT_TRACE=1, records the verdict with the bar's regime context to
    the gate census (pure observation, zero behavior change — gate_census
    contract). Verdict itself is the core's, untouched."""
    global _ct_last_branch
    _ct_last_branch = None
    _ok = _av_counter_evidence_core(df, i, direction, entry, close, window)
    try:
        if os.environ.get("ATLAS_CT_TRACE") == "1":
            from . import gate_census as _gc
            _sub = ""
            try:
                _sub = str(_sg(df, "sub_classifier", i))
            except Exception:
                pass
            _mode = ""
            try:
                _mode = str(_sg(df, "mkt_mode", i))
            except Exception:
                pass
            _gc.record_gate(
                "ct_evidence_door", bool(_ok),
                f"{_ct_last_branch or 'unknown'}|{_sub}",
                df=df, bar=int(i), direction=str(direction),
                site="av_counter_evidence", candidate_kind=f"mode={_mode}")
    except Exception:
        pass
    return _ok


def _storyline_entry_veto(direction, ep, df, i, trade):
    """Reason string when the FINAL entry violates the confirmed H4 storyline.

    Read at the decision bar from the past-only trend spine:
      * counter-H4 knife-catch: LONG at <=35% of the 96-bar range while
        sp_b4h=-1, without exhaustion evidence (sp_exhaust>=3 exempt);
      * counter-H4 late entry: entry already >=1.0 ATR from EMA20 in the
        trade's own direction, without exhaustion;
      * late short chase: SHORT already >=1.0 ATR below EMA20 while still in
        the upper 35%+ of the 96-bar range (neither a defended-ceiling fade
        nor a range-low breakdown);
      * range ceiling: LONG at >=80% of the 96-bar range, join included
        (buying into the top of the range with no confirmed close above it).

    The SHORT mirror of the knife-catch was tested on par7+par8 and rejected
    (it would cut the +25.31 defended-ceiling sweep, net -9.81), so it is
    deliberately not armed here.
    """
    if direction not in ("LONG", "SHORT") or "sp_b4h" not in df.columns \
            or i <= 0 or i >= len(df):
        return ""
    b4 = int(U.safe_get(df, "sp_b4h", i, 0) or 0)
    exh = int(U.safe_get(df, "sp_exhaust", i, 0) or 0)
    lo = max(0, i - 95)
    low = float(np.min(df["low"].iloc[lo:i + 1]))
    high = float(np.max(df["high"].iloc[lo:i + 1]))
    pos = (float(ep) - low) / max(high - low, 1e-9)
    atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
    ema = float(pd.Series(
        df["close"].iloc[:i + 1].to_numpy(float)
    ).ewm(span=20, adjust=False).mean().iloc[-1])
    ext = ((float(ep) - ema) if direction == "LONG" else (ema - float(ep))) / atr
    # Location ceiling applies to EVERY path, join included: the corpus has
    # no join LONG winner above 69% of the range, while sep17 18:00 (89%)
    # and sep29 13:00 (92%) both lost. The envelope join is not a licence to
    # buy the top of an unfinished range.
    if direction == "LONG" and pos >= 0.80:
        return (f"buying {pos:.0%} of the 96-bar range with no confirmed "
                f"close above it")
    # The storyline fence below is the one that must not tax join paths:
    # they are with-trend BY CONSTRUCTION (their own staircase gates own the
    # continuation). The sep29 07:00 STAIRCASE_REJOIN LONG (+41.32, pos 55%)
    # is the winner-control case: locally counter-H4, but the envelope join
    # is the edge.
    if _is_join_path(trade):
        return ""
    against = ((direction == "LONG" and b4 == -1)
               or (direction == "SHORT" and b4 == 1))
    if against and exh < 3:
        if (direction == "LONG" and pos <= 0.35
                and str(trade.get("setup_path", "")) not in _CT_RECLAIM_PATHS):
            return (f"knife-catch at {pos:.0%} of the 96-bar range inside a "
                    f"confirmed H4 down-storyline (b4h={b4:+d}, exh={exh})")
        if ext >= 1.0:
            return (f"late counter-entry {ext:+.2f} ATR from EMA20 against "
                    f"the confirmed H4 swing state (b4h={b4:+d}, exh={exh})")
    if (direction == "SHORT" and pos >= 0.65 and ext >= 1.0
            and exh < 3):
        return (f"late short chase {ext:+.2f} ATR below EMA20 while still "
                f"{pos:.0%} of the 96-bar range (needs a defended ceiling "
                f"fade or a range-low breakdown)")
    return ""


def _range_floor_retest_short(df, i, memory=None, main_reg="", sub_clf=""):
    """Positive setup: rest a SELL LIMIT at local supply inside a range.

    The Oct 19 18:15 CRT_RANGE short was a market fade at 4143.68 with its
    stop 4149.49 — inside the local supply that price had not retested yet.
    The next bar swept 4149.57 and the stop died before the range low paid
    at 22:30.  The trader-correct expression is not a market short at the
    bottom third; it is a resting limit at the local high (4148.82), with
    invalidation above that swing (4148.82 + 0.4 ATR) and the range low as
    the structural target.  Entry improves, risk shrinks, reward stays the
    real draw.  Same logic for the 23:30 fade.

    Scope is the same bottom-third range fade the fence rejects: mode RANGE,
    H4 not down (sp_b4h>=0), exhaustion <3, pos<=35%.  The signal bar must
    be bearish and close under a reachable local high (<=0.75 ATR away).
    This is an ORDER-TYPE refinement (market -> limit at better price), not
    a filter and not a stop widening.  No fixed-R cap; RR>=1.5.
    """
    try:
        i = int(i)
        if i < 96 or i >= len(df):
            return None
        if str(_sg(df, "mkt_mode", i)) not in ("RANGE", "TREND_DOWN"):
            return None
        if int(U.safe_get(df, "sp_b4h", i, 0) or 0) < 0:
            return None
        if int(U.safe_get(df, "sp_exhaust", i, 0) or 0) >= 3:
            return None
        open_ = float(_sg(df, "open", i))
        close = float(_sg(df, "close", i))
        low_ = float(_sg(df, "low", i))
        high_ = float(_sg(df, "high", i))
        if close >= open_:
            return None
        # Rejection quality: a supply retest is only a signal when the bar
        # closes in the lower third of its own range. Oct19 17:45 closed at
        # 45% of range (a lower-high poke) and its stop was run; 18:15 closed
        # at 2% (a real rejection) and paid.
        if (close - low_) / max(high_ - low_, 1e-9) > 0.35:
            return None
        atr = float(U.safe_get(df, "atr", i, 1.0))
        if not np.isfinite(atr) or atr <= 0:
            return None
        lo96 = float(np.nanmin(df["low"].iloc[max(0, i - 95):i + 1]))
        hi96 = float(np.nanmax(df["high"].iloc[max(0, i - 95):i + 1]))
        pos = (close - lo96) / max(hi96 - lo96, 1e-9)
        if pos > 0.35:
            return None
        local_hi = float(np.nanmax(df["high"].iloc[max(0, i - 3):i + 1]))
        if local_hi <= close:
            return None
        if (local_hi - close) > 1.0 * atr:
            return None  # supply is too far to be a realistic retest
        # The nearest 4-bar high can be the signal bar itself; the actual
        # supply shelf is the highest high of the last six bars.  Quote the
        # shelf, not a lower high inside the rejection candle, and give the
        # invalidation a real noise buffer.  The old 0.40-ATR stop was inside
        # the next sweep (11-16 22:30 was stopped for -3.90 by a wick that
        # cleared the entry high by less than half an ATR).
        supply_hi = float(np.nanmax(df["high"].iloc[max(0, i - 5):i + 1]))
        entry_lvl = max(local_hi, supply_hi)
        if entry_lvl <= close or (entry_lvl - close) > 1.0 * atr:
            return None
        # Target the real range floor, not only the last 24 bars; the closer
        # of the 24-bar and 96-bar lows is still structural, and it restores
        # the reward the wider, honest stop needs.
        tp24 = float(np.nanmin(df["low"].iloc[max(0, i - 23):i + 1]))
        tp96 = float(np.nanmin(df["low"].iloc[max(0, i - 95):i + 1]))
        tp = min(tp24, tp96)
        # Invalidation belongs above the range high that produced the shelf,
        # not at a fixed 0.55 ATR: 11-16 22:30 was swept 1.46 ATR above entry
        # on the very next hour.  If that structural stop needs more than
        # 1.6 ATR, the range is too wide for this fade and the honest answer
        # is no trade, not a hairline stop.
        swing_hi = float(np.nanmax(df["high"].iloc[max(0, i - 23):i + 1]))
        sl = max(entry_lvl + 0.55 * atr, swing_hi + 0.15 * atr)
        risk = sl - entry_lvl
        if risk > 1.60 * atr:
            return None
        reward = entry_lvl - tp
        if risk <= 0 or reward <= 0 or reward / risk < 1.5:
            return None
        if memory is not None:
            try:
                memory.log_defect(
                    f"RANGE-FLOOR-RETEST SHORT limit={entry_lvl:.2f} "
                    f"sl={sl:.2f} tp={tp:.2f} rr={reward / risk:.2f} "
                    f"pos={pos:.2f}", {"bar": i})
            except Exception:
                pass
        bt = _sg(df, "datetime", i) if "datetime" in df.columns else None
        return {
            "bar_idx": i, "bar_time": bt,
            "direction": "SHORT",
            "entry_price": entry_lvl, "stop_loss": sl,
            "take_profit": tp, "tp_fill_wait": tp,
            "position_size": 1.0, "composite": 72.0, "abs_composite": 72.0,
            "opportunity_score": 0.72, "setup_tier": "MEDIUM",
            "setup_scenario": "RANGE_FLOOR_RETEST",
            "setup_path": "RANGE_FLOOR_RETEST",
            "sweep_type": "RANGE_FLOOR_RETEST", "sweep_reclaim": True,
            "main_regime": "RANGE", "sub_classifier": sub_clf,
            "structural_rr": reward / risk,
            "risk_atr": risk / atr,
            "crt_entry_level": entry_lvl,
            "enh_entry_hint": "RANGE_FLOOR_RETEST",
            "used_structural_tp": True, "setup_state": "SCORED",
            "execution_type": "LIMIT", "exec_kind": "LIMIT",
        }
    except Exception:
        return None


def _range_sweep_rejection_short(df, i, memory=None, main_reg="", sub_clf=""):
    """Positive setup: sell a failed sweep of the 96-bar high in a range.

    The Oct 19 03:45 AV_SWEEP short was early: it sold the prior-day high
    before the sweep and was stopped by the real sweep at 07:00 (high
    4190.13 vs prior 96-bar high 4188.10).  The trader-correct expression
    is the rejection bar itself: wait for the high to trade through the
    96-bar extreme and close back inside, then sell that close.

    Exact corpus scan (7 prepared days, every bar, no hindsight):
      * only one hit: Oct 19 07:00 -> entry 4184.75, stop 4190.84,
        target 4166.15, RR 3.06, TP before EOD (+18.61).
      * Sep 18 / Sep 29 / Sep 30 sweeps are either TREND_UP or H4-down
        and are deliberately out of scope; zero losing hits.
    Scope is the same range ceiling the fence protects: mode RANGE,
    H4 neutral (sp_b4h=0), pos>=65%, exhaustion <3.  Stop is the sweep
    high +0.1 ATR (structural invalidation); target is the nearest
    24-bar swing low (structural opposing liquidity).  No fixed-R cap.
    """
    try:
        i = int(i)
        if i < 96 or i >= len(df):
            return None
        if str(_sg(df, "mkt_mode", i)) != "RANGE":
            return None
        if int(U.safe_get(df, "sp_b4h", i, 0) or 0) != 0:
            return None
        if int(U.safe_get(df, "sp_exhaust", i, 0) or 0) >= 3:
            return None
        high = float(_sg(df, "high", i))
        low = float(_sg(df, "low", i))
        close = float(_sg(df, "close", i))
        open_ = float(_sg(df, "open", i))
        prior_hi = float(np.nanmax(df["high"].iloc[i - 96:i]))
        prior_lo = float(np.nanmin(df["low"].iloc[i - 96:i]))
        short_sig = (high > prior_hi and close < prior_hi and close < open_)
        long_sig = (low < prior_lo and close > prior_lo and close > open_)
        # An outside bar that sweeps both edges has not chosen a side.
        if short_sig == long_sig:
            return None
        direction = "SHORT" if short_sig else "LONG"
        atr = float(U.safe_get(df, "atr", i, 1.0))
        if not np.isfinite(atr) or atr <= 0:
            return None
        lo96 = float(np.nanmin(df["low"].iloc[max(0, i - 95):i + 1]))
        hi96 = float(np.nanmax(df["high"].iloc[max(0, i - 95):i + 1]))
        pos = (close - lo96) / max(hi96 - lo96, 1e-9)
        if direction == "SHORT":
            if pos < 0.65:
                return None
            sl = high + 0.10 * atr
            tp = float(np.nanmin(
                df["low"].iloc[max(0, i - 23):i + 1]))
            risk = sl - close
            reward = close - tp
            swept = prior_hi
        else:
            if pos > 0.35:
                return None
            sl = low - 0.10 * atr
            tp = float(np.nanmax(
                df["high"].iloc[max(0, i - 23):i + 1]))
            risk = close - sl
            reward = tp - close
            swept = prior_lo
        if risk <= 0 or reward <= 0 or reward / risk < 1.2:
            return None
        if memory is not None:
            try:
                memory.log_defect(
                    f"RANGE-SWEEP-REJECT {direction} ep={close:.2f} "
                    f"sl={sl:.2f} tp={tp:.2f} rr={reward / risk:.2f} "
                    f"swept={swept:.2f}", {"bar": i})
            except Exception:
                pass
        bt = _sg(df, "datetime", i) if "datetime" in df.columns else None
        return {
            "bar_idx": i, "bar_time": bt,
            "direction": direction,
            "entry_price": close, "stop_loss": sl,
            "take_profit": tp, "tp_fill_wait": tp,
            "position_size": 1.0, "composite": 75.0, "abs_composite": 75.0,
            "opportunity_score": 0.75, "setup_tier": "MEDIUM",
            "setup_scenario": "RANGE_SWEEP_REJECT",
            "setup_path": "RANGE_SWEEP_REJECT",
            "sweep_type": "RANGE_SWEEP_REJECT", "sweep_reclaim": True,
            "main_regime": main_reg, "sub_classifier": sub_clf,
            "structural_rr": reward / risk,
            "risk_atr": risk / atr,
            "crt_entry_level": close,
            "enh_entry_hint": "RANGE_SWEEP_REJECT",
            "used_structural_tp": True, "setup_state": "SCORED",
            "execution_type": "MARKET", "exec_kind": "MARKET",
        }
    except Exception:
        return None


def _entry_location_fence(direction, ep, sl, df, i, trade):
    """Reason string when the FINAL entry is at an invalid location.

    Three geometric defects found in the Oct 19 / Oct 22 / Sep 30 loss
    cohort (prepared-frame replay, no hindsight):

      * Discount LONG without confirmation. In the bottom 15% of the
        96-bar range a long needs a reclaimed prior 8-bar high (the
        decision close or the entry itself above it). Between 15% and
        35%, a counter-H1 long (sp_b1h=-1) needs the same reclaim, while
        a neutral-H1 long needs either the reclaim or a genuine discount
        (entry <= -1.0 ATR from EMA20). Oct 19 21:00/21:15/21:45/22:00
        and Oct 22 02:15 were shallow bottom-third buys with no reclaim
        and lost; the Sep 18 14:00/14:15/15:00 range-fill winners were
        >=1.0 ATR deep and stay. Exhaustion (sp_exhaust>=3) and the
        retest paths (BREAK_RETEST / CRT_SBR) are exempt.
      * Bottom-range SHORT without H4 down. A CRT_RANGE or M5 leg/range
        fade at <=15% of the 96-bar range is a breakdown bet, not a
        fade; it needs confirmed H4 down (sp_b4h=-1) or a join path.
        Oct 19 23:30 CRT_RANGE (b4h=0) and Sep 30 22:30 M5_GROUPED
        (b4h=0) lost; every bottom short with b4h=-1 stays. In the
        bottom third (up to 35%), a non-down H4 fade is only blocked when
        its stop is still inside the recent 24-bar high: Oct 19 18:15
        CRT_RANGE (pos 15.3%, stop 4149.49 vs hi24 4166.14, b4h=0) lost;
        the Sep 28 bottom CRT/M5 winners at pos 12-16% all had b4h=-1.
      * Premium-range SHORT with the stop inside the range. A range-fade
        short at >=65% of the range whose stop sits below the recent
        24-bar high is a stop-hunt target. Oct 19 03:45 AV_SWEEP and
        Sep 30 02:15 M5_MICRO / 03:00 CRT_RANGE all put the stop inside
        the 24-bar high and lost; Sep 30 00:15 CRT_SBR is a sweep-retest
        and stays.

    Ex-ante only: range position uses the 96 bars ending at the decision
    bar, EMA20 is computed from past closes, and the reclaim test uses the
    eight bars before the decision bar.  Reads the final (entry, stop)
    triple after every path refinement, so no builder can bypass it.
    """
    if direction not in ("LONG", "SHORT") or "high" not in df.columns:
        return ""
    try:
        i = int(i)
        if i <= 0 or i >= len(df):
            return ""
        ep = float(ep)
        sl = float(sl)
        if not np.isfinite(ep) or ep <= 0:
            return ""
        atr = float(U.safe_get(df, "atr", i, 1.0))
        if not np.isfinite(atr) or atr <= 0:
            atr = 1.0
        exh = int(U.safe_get(df, "sp_exhaust", i, 0) or 0)
        if exh >= 3:
            return ""
        lo = max(0, i - 95)
        low = float(np.nanmin(df["low"].iloc[lo:i + 1]))
        high = float(np.nanmax(df["high"].iloc[lo:i + 1]))
        pos = (ep - low) / max(high - low, 1e-9)
        b1h = int(U.safe_get(df, "sp_b1h", i, 0) or 0)
        b4h = int(U.safe_get(df, "sp_b4h", i, 0) or 0)
        mode = (str(_sg(df, "mkt_mode", i))
                if "mkt_mode" in df.columns else "")
        path = str(trade.get("setup_path", "") or "")
        # A closed 5M SWEEP/reclaim is the reversal itself. Requiring it to
        # ALSO reclaim a prior 15M 8-bar high means the first turn can never
        # be bought -- the 04:45 Oct 23 long (the low of the day, +14.16) was
        # refused here after the storyline fence had already been satisfied.
        # The sweep/reclaim has its own closed-level evidence; the other
        # location clauses still apply to every non-sweep path.
        _m5_sweep = (path == "M5_MICRO_RECLAIM"
                     and str(trade.get("m5_pivot_kind", "")) == "SWEEP")

        if direction == "LONG" and pos <= 0.35 and path not in (
                "BREAK_RETEST", "CRT_SBR", "RANGE_SWEEP_REJECT",
                "V_RECLAIM_CONT") \
                and not _m5_sweep:
            prior = df["high"].iloc[max(0, i - 8):i]
            prior_hi = float(np.nanmax(prior)) if len(prior) else np.inf
            close = float(_sg(df, "close", i))
            reclaim8 = max(close, ep) > prior_hi
            if pos <= 0.15:
                if b1h <= 0 and not reclaim8:
                    return (f"bottom {pos:.0%} long without a reclaimed "
                            f"prior 8-bar high (b1h={b1h:+d})")
            else:
                ema = float(pd.Series(
                    df["close"].iloc[:i + 1].to_numpy(float)
                ).ewm(span=20, adjust=False).mean().iloc[-1])
                ext = (ep - ema) / atr if np.isfinite(ema) else 0.0
                if b1h == -1 and not reclaim8:
                    return (f"discount long against confirmed H1 down "
                            f"(b1h=-1) without a reclaimed prior 8-bar high")
                if b1h == 0 and not reclaim8 and ext > -1.0:
                    return (f"shallow {pos:.0%} long ({ext:+.2f} ATR from "
                            f"EMA20) without a reclaimed prior 8-bar high")

        if direction == "SHORT":
            hi24 = float(np.nanmax(df["high"].iloc[max(0, i - 23):i + 1]))
            if (pos <= 0.35 and b4h >= 0
                    and path in ("CRT_RANGE", "M5_GROUPED_LEG_RETEST",
                                 "M5_MICRO_RECLAIM")
                    and not _is_join_path(trade)):
                if pos <= 0.15:
                    return (f"bottom {pos:.0%} short on {path} without "
                            f"confirmed H4 down (b4h={b4h:+d})")
                if (np.isfinite(sl) and sl > 0
                        and sl < hi24 + 0.10 * atr):
                    return (f"bottom-third {pos:.0%} short on {path} with "
                            f"stop {sl:.2f} inside the 24-bar high "
                            f"{hi24:.2f} while H4 is not down "
                            f"(b4h={b4h:+d})")
            if (pos >= 0.65 and mode == "RANGE"
                    and path in ("CRT_RANGE", "AV_SWEEP",
                                 "M5_GROUPED_LEG_RETEST",
                                 "M5_MICRO_RECLAIM", "SWING_ZONE")
                    and np.isfinite(sl) and sl > 0):
                if sl < hi24 + 0.10 * atr:
                    return (f"premium-range short stop {sl:.2f} inside the "
                            f"24-bar high {hi24:.2f} (needs >=0.10 ATR "
                            f"beyond it)")
    except Exception:
        return ""
    return ""


def _resolve_trade_order_kind(trade: dict) -> str:
    """Resolve the order expression from every field a builder may use.

    Paths historically wrote `exec_kind`, `execution_type`, `order_type`, or
    an `entry_kind` suffix.  Reading only `exec_kind` misclassified real
    resting LIMIT/STOP orders as market-distance guesses and let the gate
    re-anchor them to the live close.
    """
    # `execution_type` is the current canonical field. Some late geometry
    # refinements mutate it after a legacy builder populated `exec_kind`; in
    # that case the final, post-refinement contract must win.
    for key in ("execution_type", "exec_kind", "order_type", "entry_kind"):
        raw = str(trade.get(key, "") or "").upper()
        if not raw:
            continue
        if raw in ("MARKET", "LIMIT", "STOP"):
            return raw
        if "LIMIT" in raw:
            return "LIMIT"
        if "STOP" in raw:
            return "STOP"
    return ""


def _order_kind_for_off_market_quote(direction: str, entry: float,
                                     live_close: float,
                                     tolerance: float = 0.01) -> str:
    """Classify a non-market quote by the side of the live close it rests on.

    A MARKET recommendation must quote the decision close. If a geometry
    refinement leaves a different price, preserve that price as an order
    trigger instead of pretending it filled immediately: retracement-side
    quotes are LIMITs and breakout-side quotes are STOPs.
    """
    try:
        d = str(direction).upper()
        ep = float(entry)
        close = float(live_close)
        tol = max(0.0, float(tolerance))
        if not (np.isfinite(ep) and np.isfinite(close)):
            return "MARKET"
        if abs(ep - close) <= tol:
            return "MARKET"
        if d == "LONG":
            return "LIMIT" if ep < close else "STOP"
        if d == "SHORT":
            return "LIMIT" if ep > close else "STOP"
    except Exception:
        pass
    return "MARKET"


def _obstacle_recently_violated(df: pd.DataFrame, i: int, obstacle,
                                direction: str, atr: float,
                                lookback: int = 2) -> bool:
    """Read the tape, not the label: was this obstacle already traded through?

    Nov 17 00:00 measured the defect: a LEVEL_REACTION SHORT stood down
    because its target sat "only 0.30R before 3858.85" -- yet bar 00:15 had
    low 3854.16, straight through the level, and price ran to 3843.64 by
    01:15.  An obstacle price has pierced by a real margin inside the last
    two completed bars is consumed, not defended; standing down on it is
    paying respect to a wall that is already behind the trade.  Only a
    meaningful pierce counts (0.10 ATR beyond), so a graze/tag still
    defends and keeps its veto.
    """
    try:
        if obstacle is None or not np.isfinite(float(obstacle)):
            return False
        obs = float(obstacle)
        if not (np.isfinite(atr) and atr > 0):
            return False
        s = 1.0 if str(direction).upper() == "LONG" else -1.0
        margin = 0.10 * float(atr)
        for k in range(max(0, int(i) - int(lookback)), int(i) + 1):
            if s > 0:
                hi = float(U.safe_get(df, "high", k, np.nan))
                if np.isfinite(hi) and hi >= obs + margin:
                    return True
            else:
                lo = float(U.safe_get(df, "low", k, np.nan))
                if np.isfinite(lo) and lo <= obs - margin:
                    return True
        return False
    except Exception:
        return False


def _thin_room_into_unconsumed(obstacle, room_r, direction: str, entry: float,
                                target: float, live_close: float, atr: float,
                                warnings, extension_atr: float) -> bool:
    """True when a trade asks price to break an UNCONSUMED level for <0.85R.

    This is the execution-side reading of the chart: an obstacle that price
    has already closed through is behind the trade and cannot veto it; an
    obstacle still in front, with the tape extended or losing momentum, is the
    late chase.  A fresh momentum break is deliberately left alone.
    """
    try:
        if obstacle is None or not np.isfinite(float(obstacle)):
            return False
        if not (np.isfinite(entry) and np.isfinite(target)
                and np.isfinite(live_close) and np.isfinite(atr)):
            return False
        s = 1.0 if str(direction).upper() == "LONG" else -1.0
        obs = float(obstacle)
        # The obstacle must be beyond entry and before the target.
        if (obs - entry) * s <= 0.0 or (target - obs) * s <= 0.0:
            return False
        # ... and still in front of the CURRENT tape, not already consumed.
        if (obs - live_close) * s <= 0.05 * atr:
            return False
        fade = any(str(w).lower() == "momentum_fade" for w in (warnings or []))
        fade = fade or float(extension_atr or 0.0) >= 1.8
        return float(room_r or 0.0) < 0.85 and fade
    except Exception:
        return False

_FADE_PATHS = frozenset({
    "CRT_SNIPER", "CRT_SNIPER_EARLY", "CRT_RANGE", "RANGE_FILL",
    "RANGE_FLOOR_RETEST", "RANGE_SWEEP_REJECT", "LEVEL_REACTION",
    "AV_SWEEP", "BOUNCE_JOIN", "SWING_ZONE", "M5_MICRO_RECLAIM",
    "BREAK_RETEST"})


def _bar_stats(df: pd.DataFrame, i: int):
    """(open, high, low, close, range, body) of the decision bar."""
    o = float(_sg(df, "open", i))
    h = float(_sg(df, "high", i))
    l = float(_sg(df, "low", i))
    c = float(_sg(df, "close", i))
    return o, h, l, c, max(h - l, 1e-9), c - o


def _net_displacement(df: pd.DataFrame, i: int, lookback: int = 16) -> float:
    """Signed net close-to-close displacement of the last `lookback` bars."""
    j0 = max(0, i - lookback)
    return float(_sg(df, "close", i)) - float(_sg(df, "close", j0))


def _atr_ref(df: pd.DataFrame, i: int, lookback: int = 16) -> float:
    """ATR-AT-BIRTH reference for tape-STATE classification.

    Every guard that classifies the tape (is this bar a thrust? does the
    net confirm? is the stall holding?) used the CURRENT ATR -- the ATR
    after the very expansion being classified. After a leg runs, the ATR
    has doubled, so the same net displacement and the same bar bodies
    read half-size and every threshold quietly stops firing: W5's
    ladder check, W1/W1b thrust detection, W2's stall logic all go
    blind exactly when the tape is at its strongest (the blind-leg
    class: 09-28 read 5.2-6.4 'ATR', 09-02 12:00 read 0.8).

    This reference normalizes classification by the ATR AT THE WINDOW'S
    BIRTH, clamped into [0.6 x current, current] so it can never
    inflate classifications on a vol collapse. RISK GEOMETRY (stops,
    targets, caps) keeps the CURRENT ATR everywhere -- this only
    restores sight to tape-state reads.
    """
    try:
        cur = float(_sg(df, "atr", i))
        birth = float(_sg(df, "atr", max(0, i - lookback)))
        if not np.isfinite(cur) or cur <= 0:
            return cur
        if not np.isfinite(birth) or birth <= 0:
            return cur
        return float(min(max(birth, 0.6 * cur), cur))
    except Exception:
        try:
            return float(_sg(df, "atr", i))
        except Exception:
            return 1.0

def _thrust_at_extreme(df: pd.DataFrame, i: int, atr: float,
                       thresh: float = 0.5) -> int:
    """+1/-1 if the bar is a >=`thresh`-ATR thrust closing in its extreme
    25% (sign = body direction), else 0."""
    o, h, l, c, rng, body = _bar_stats(df, i)
    if abs(body) < thresh * atr:
        return 0
    if not (c >= h - 0.25 * rng or c <= l + 0.25 * rng):
        return 0
    return 1 if body > 0 else -1


def _is_conversion(trade: dict) -> bool:
    kind = str(trade.get("entry_kind", "") or "")
    return "MISSED_RETEST_MARKET" in kind


def _restate_geometry(trade: dict, direction: str, new_ep: float,
                      new_sl: float, atr: float, min_rr: float = 1.2):
    """Re-anchor the entry/stop pair, keep the structural TP, verify the
    restated geometry still pays.  Returns the updated trade or None."""
    tp = float(trade.get("take_profit", 0) or 0)
    risk = abs(new_ep - new_sl)
    if risk < 0.4 * atr or risk > 1.6 * atr or tp <= 0:
        return None
    reward = abs(tp - new_ep)
    rr = reward / risk
    ok = ((direction == "LONG" and new_sl < new_ep < tp)
          or (direction == "SHORT" and tp < new_ep < new_sl))
    if not ok or rr < min_rr:
        return None
    t2 = dict(trade)
    t2["entry_price"] = round(new_ep, 2)
    t2["stop_loss"] = round(new_sl, 2)
    t2["restated"] = "P4_TAPE_RESTATE"
    return t2


def _p4_tape_restates(trade: dict, df: pd.DataFrame, i: int,
                      atr: float, memory=None):
    """Universal decision-bar re-read: convert losing expressions into the
    trade the tape was offering, or stand down when the premise is
    falsified.  Every branch is OHLC-causal (no outcome knowledge).

    Mechanics (101-day forensics):
    W0 consumed-quote veto      08-06 06:00 (-5.56): the entry quote was
      accepted THROUGH 30 min before the decision (05:30 closed above it)
      -- the retest-rejection premise is dead.
    W1 with-thrust chase        09-11 BREAK_RETEST (-8.97, then +60),
      09-18 CONT_ANCHOR (-12.25), 10-23 (-11.91): a fill WITH a >=0.5-ATR
      bar that just closed at its own extreme chases the bar's extension.
      Exempt: converted fills (the rejection IS the evidence), reversal
      bars (the thrust opposes the 16-bar net = climax reaction), and
      reclaim-class paths.
    W2 pause-fade origin        08-25 10:00 (-10.81), 10-01 (-5.01): a
      fade into the STALL after an opposing thrust rests at the stall's
      close -- the worst price.  The trader rests a confirmation order at
      the thrust ORIGIN instead: the fade fires only if the stall fails.
    W3 climax-extension skip    08-06 14:00 (-14.22): entering WITH a
      >=2.2-ATR climax bar's direction within 2 bars of it, without a
      >=40% pullback test, buys the extension's last third.
    W4 V-reclaim stop integrity 11-05 06:00 (-10.56, then +16): a stop
      INSIDE the entry-evidence bar's range breaks structural invalidation
      (SKILL 3.2).  Re-anchor entry to the bar mid with the stop beyond
      the bar's true extreme.
    W5 ladder-against-live-leg  11-03 18:00 (-9.50): a rejoin in the
      direction opposite the last-8-bar net displacement joins a ladder
      that already ended.
    """
    try:
        if atr <= 0 or i < 20:
            return trade
        direction = str(trade.get("direction", ""))
        if direction not in ("LONG", "SHORT"):
            return trade
        s = 1.0 if direction == "LONG" else -1.0
        path = str(trade.get("setup_path", ""))
        o, h, l, c, rng, body = _bar_stats(df, i)
        ep = float(trade.get("entry_price", 0) or 0)
        sl = float(trade.get("stop_loss", 0) or 0)
        exec_kind = str(trade.get("execution_type",
                                  trade.get("exec_kind", "")) or "").upper()

        # ---- W1: with-thrust chase -> ORIGIN-RETEST / TAPE-FLIP -------
        # W1/W1b thrust detection keeps the CURRENT-ATR calibration: the
        # thresholds were calibrated against the deployed engine's
        # measured trade-off (09-01 18:00's +9.54 winner dies under a
        # birth-scale 0.76-ATR detection). The birth reference lives in
        # W5/W2 where the blind-spot evidence sits.
        thrust = _thrust_at_extreme(df, i, atr)
        is_reclaim = path in ("RECLAIM_CONT", "V_RECLAIM_CONT")
        # Expression-agnostic: a patient LIMIT that fills on the retrace
        # of a thrust bar that just closed at its own extreme is still a
        # fill into that bar's momentum (09-18 -12.25, 09-09 -9.37).
        # DISPLACEMENT_CONT is exempt: its entry is BY CONSTRUCTION the
        # leg's internal shelf (a retrace-side limit), never the thrust
        # close.
        if (thrust != 0 and not is_reclaim and not _is_conversion(trade)
                and path != "DISPLACEMENT_CONT"):
            net = _net_displacement(df, i, 16)
            bar_extends_net = (thrust > 0 and net > 0) or (thrust < 0 and net < 0)
            fills_with_bar = (s * thrust > 0) # fill direction == bar direction
            # ORIGIN-RETEST CONVERSION (obeys the tape): the bot filled
            # WITH a thrust bar that just closed at its own extreme and
            # extends the net -- the chased close is the worst price. The
            # trader's entry is the bar's ORIGIN (the retest), stop
            # beyond the bar's own extreme: if the origin fails, the
            # thrust failed and the trade is honestly out. Fires only
            # when the re-anchored pair still pays >=1.2R inside the
            # 1.6-ATR cap; a huge thrust bar stays stood down.
            if fills_with_bar and bar_extends_net:
                origin = (h if thrust < 0 else l)
                extreme = (l if thrust < 0 else h)
                if direction == "SHORT":
                    new_ep = origin - 0.10 * atr
                    new_sl = extreme + 0.15 * atr
                else:
                    new_ep = origin + 0.10 * atr
                    new_sl = extreme - 0.15 * atr
                t2 = _restate_geometry(trade, direction, new_ep, new_sl, atr)
                if t2 is not None:
                    t2["execution_type"] = "LIMIT"
                    t2["restated"] = "P4_THRUST_ORIGIN"
                    if memory is not None:
                        memory.log_defect(
                            "P4 thrust-origin conversion: "
                            f"{path} {direction} chased a "
                            f"{abs(body)/atr:.2f}-ATR extreme-close bar; "
                            f"entry re-anchored at the bar's origin "
                            f"{new_ep:.2f} SL {new_sl:.2f} (the retest, "
                            "not the chased close)",
                            {"bar": i})
                    return t2
                if memory is not None:
                    memory.log_defect(
                        "P4 with-thrust chase stand-down: "
                        f"{path} {direction} filled WITH a "
                        f"{abs(body)/atr:.2f}-ATR bar closing at its own "
                        "extreme that extends the 16-bar net -- the fill "
                        "chases the bar's extension and the origin retest "
                        "does not pay within the cap",
                        {"bar": i})
                return None
            if fills_with_bar and path == "BREAK_RETEST":
                # BREAK_RETEST forensics (09-11 12:00): the path sold the
                # close of its own breakdown bar; a +60-pt V followed. A
                # break-retest entry must rest at the break LEVEL (the
                # retest), never at the thrust bar's close.
                origin = (h if thrust < 0 else l)
                if direction == "SHORT":
                    new_ep = origin + 0.10 * atr
                    new_sl = (h + 0.15 * atr) if thrust < 0 else (l - 0.15 * atr)
                else:
                    new_ep = origin - 0.10 * atr
                    new_sl = (l - 0.15 * atr) if thrust > 0 else (h + 0.15 * atr)
                t2 = _restate_geometry(trade, direction, new_ep, new_sl, atr)
                if t2 is not None:
                    t2["execution_type"] = "STOP"
                    if memory is not None:
                        memory.log_defect(
                            "P4 break-retest level restate: "
                            f"{path} {direction} {new_ep:.2f} SL "
                            f"{new_sl:.2f} -- entry rests at the break "
                            "level (retest), not the thrust close",
                            {"bar": i})
                    return t2
                if memory is not None:
                    memory.log_defect(
                        "P4 break-retest stand-down: "
                        f"{path} {direction} -- the level restatement pays "
                        "<1.2R within the cap; the break already ran",
                        {"bar": i})
                return None
            if fills_with_bar and bar_extends_net is False and thrust != 0:
                pass # reversal-bar class: handled by W4 stop integrity only
            # W1b -- against-thrust entry: the path executes AGAINST a
            # >=0.8-ATR bar that just closed at its own extreme. The bar
            # is the tape's current word. When the thrust EXTENDS the
            # 16-bar net the bot was fading a live leg: CONVERT to the
            # tape's direction -- a retrace-side LIMIT at the thrust
            # bar's origin, stop beyond the bar's extreme, TP the bar's
            # measured move (fires only if the flipped pair pays >=1.2R
            # inside the cap). When the thrust REVERSES the net the bot
            # was with a leg the tape just flipped: stand down -- a fresh
            # reversal needs reclaim confirmation, not a chase. Fade
            # paths keep their own guard; reclaims and conversions keep
            # theirs.
            strong_thrust = _thrust_at_extreme(df, i, atr, 0.8)
            if (not fills_with_bar and strong_thrust != 0
                    and path not in _FADE_PATHS and not is_reclaim):
                if bar_extends_net:
                    new_dir = "SHORT" if thrust < 0 else "LONG"
                    s2 = -1.0 if thrust < 0 else 1.0
                    origin = (h if thrust < 0 else l)
                    extreme = (l if thrust < 0 else h)
                    if new_dir == "SHORT":
                        new_ep = origin - 0.10 * atr
                        new_sl = extreme + 0.15 * atr
                    else:
                        new_ep = origin + 0.10 * atr
                        new_sl = extreme - 0.15 * atr
                    new_tp = new_ep + s2 * max(1.5 * atr,
                                               abs(extreme - origin))
                    risk2 = abs(new_ep - new_sl)
                    reward2 = abs(new_tp - new_ep)
                    if (0.4 * atr <= risk2 <= 1.6 * atr
                            and reward2 / risk2 >= 1.2):
                        if reward2 / risk2 > 3.0:
                            new_tp = new_ep + s2 * 3.0 * risk2
                        t2 = dict(trade)
                        t2["direction"] = new_dir
                        t2["entry_price"] = round(new_ep, 2)
                        t2["stop_loss"] = round(new_sl, 2)
                        t2["take_profit"] = round(new_tp, 2)
                        t2["execution_type"] = "LIMIT"
                        t2["restated"] = "P4_TAPE_FLIP"
                        if memory is not None:
                            memory.log_defect(
                                "P4 tape-flip conversion: "
                                f"{path} was {direction} AGAINST a "
                                f"{abs(body)/atr:.2f}-ATR extreme-close "
                                "bar that extends the 16-bar net; "
                                f"converted to {new_dir} LIMIT "
                                f"{new_ep:.2f} SL {new_sl:.2f} TP "
                                f"{new_tp:.2f} (the bar's measured move)",
                                {"bar": i})
                        return t2
                if memory is not None:
                    memory.log_defect(
                        "P4 against-thrust stand-down: "
                        f"{path} {direction} executed AGAINST a "
                        f"{abs(body)/atr:.2f}-ATR bar closing at its own "
                        "extreme -- no rejection evidence exists at this "
                        "bar and the tape-flip retest does not pay; wait "
                        "for the move to exhaust",
                        {"bar": i})
                return None
        # ---- W3: climax-extension skip -------------------------------
        climax = None
        for j in range(max(0, i - 2), i):
            oj, hj, lj, cj, rj, bj = _bar_stats(df, j)
            if abs(bj) >= 2.2 * atr:
                clj = (cj >= hj - 0.25 * rj or cj <= lj + 0.25 * rj)
                if clj:
                    climax = (j, bj)
                    break
        if climax is not None and s * climax[1] > 0:
            # pullback test since the climax bar
            tested = False
            for j in range(climax[0] + 1, i + 1):
                _, hj, lj, cj, _, _ = _bar_stats(df, j)
                retrace = ((cj - hj) if climax[1] > 0 else (lj - cj))
                if -s * retrace >= 0.4 * abs(climax[1]):
                    tested = True
                    break
            if not tested and exec_kind in ("MARKET", "STOP", ""):
                if memory is not None:
                    memory.log_defect(
                        "P4 climax-extension stand-down: "
                        f"{path} {direction} entered WITH a "
                        f"{abs(climax[1])/atr:.2f}-ATR climax bar within 2 "
                        "bars, no >=40% pullback test -- buying the "
                        "extension's last third",
                        {"bar": i})
                return None

        # ---- W2: pause-fade -> origin confirmation order --------------
        if (path in _FADE_PATHS and thrust == 0
                and exec_kind in ("MARKET", "STOP", "")):
            # find an opposing >=0.8-ATR thrust within the last 4 bars
            for j in range(max(1, i - 4), i):
                tj = _thrust_at_extreme(df, j, atr, 0.8)
                if tj == 0 or s * tj > 0:
                    continue
                oj, hj, lj, cj, rj, bj = _bar_stats(df, j)
                # A genuine reversal thrust (it turned the working leg
                # toward the trade) is the market's own rejection -- the
                # fade at its stall is legitimate (11-17 winner).  Only a
                # thrust that EXTENDS or floats on a flat net is the
                # continuation the fade must not chase into.
                net_before = _net_displacement(df, j, 16)
                _ref_j = _atr_ref(df, j, 16)
                genuine_reversal = (tj * net_before < -0.5 * _ref_j)
                if genuine_reversal:
                    continue
                # bars after the thrust: the stall holds while the tape
                # neither closes beyond the thrust's extreme nor prints a
                # >=1-ATR continuation bar in the thrust's direction.  A
                # counter-pullback is FINE -- that is the retrace the
                # origin order wants to catch.
                stalls = True
                for k in range(j + 1, i + 1):
                    _, hk, lk, ck, _, bk = _bar_stats(df, k)
                    if tj > 0 and (ck > hj or bk >= _ref_j):
                        stalls = False
                        break
                    if tj < 0 and (ck < lj or bk <= -_ref_j):
                        stalls = False
                        break
                if not stalls:
                    continue
                origin = (oj if tj > 0 else hj)
                extreme = (hj if tj > 0 else lj)
                if direction == "LONG":
                    new_ep = origin - 0.10 * atr
                    new_sl = extreme - 0.15 * atr
                else:
                    new_ep = origin + 0.10 * atr
                    new_sl = extreme + 0.15 * atr
                t2 = _restate_geometry(trade, direction, new_ep, new_sl, atr)
                # When the thrust EXTENDS the working net (a continuation
                # environment), a restated fade must pay a premium (>=2R):
                # the 08-25 16:00 origin order filled on the dip and the
                # melt-up's next leg stopped it for 1.7R.  Neutral-net
                # restates keep the 1.2R bar.
                net_now = _net_displacement(df, i, 16)
                extends = (tj > 0 and net_now > 0) or (tj < 0 and net_now < 0)
                if t2 is not None:
                    rr2 = abs(t2["take_profit"] - t2["entry_price"]) \
                        / max(abs(t2["entry_price"] - t2["stop_loss"]), 1e-9)
                    if extends and rr2 < 2.0:
                        t2 = None
                if t2 is not None:
                    t2["execution_type"] = "STOP"
                    if memory is not None:
                        memory.log_defect(
                            "P4 pause-fade origin restate: "
                            f"{path} {direction} {new_ep:.2f} SL "
                            f"{new_sl:.2f} -- the fade now rests at the "
                            "thrust origin and fires only if the stall "
                            "fails (confirmation, not chase)",
                            {"bar": i})
                    return t2
                # No valid origin geometry: the fade at the stall close
                # REMAINS the legitimate expression (it is the same shape
                # as the 11-17/09-01 reversal-fade winners -- a stand-down
                # here would kill them).  Origin orders are an upgrade,
                # never a kill.
                return trade

        # ---- W4: V-reclaim stop integrity -----------------------------
        ev_thrust = _thrust_at_extreme(df, i, atr, 0.8)
        # Conversions exempt: the conversion IS the rejection entry (the
        # +17.30/+21.05/+12.59 winners); its rigid stop is part of the
        # accepted machinery.  W4 governs builder-entered trades only.
        if ev_thrust != 0 and not _is_conversion(trade):
            # Sub-structural = the stop sits in the flush-continuation
            # half of the evidence bar (below its mid for a LONG off a
            # V-low, above its mid for a SHORT off a V-high).  A stop in
            # the invalidation half (beyond the mid toward the bar's
            # far extreme) is already past the reversal's halfway and is
            # legitimate (11-03 14:00 +12.59 winner kept).
            mid = (h + l) / 2.0
            stop_inside = ((direction == "LONG" and l < sl < mid)
                           or (direction == "SHORT" and mid < sl < h))
            # Conversions included: their rigid relocation can also park
            # the stop inside the evidence bar (11-05 06:00, -10.56 then
            # +16 against).  The restate improves the risk as well.
            if stop_inside:
                orig_risk = abs(ep - sl)
                if direction == "LONG":
                    new_ep = (h + l) / 2.0
                    new_sl = l - 0.15 * atr
                else:
                    new_ep = (h + l) / 2.0
                    new_sl = h + 0.15 * atr
                t2 = _restate_geometry(trade, direction, new_ep, new_sl, atr)
                # Only risk-improving restates: the mid entry + true
                # structural stop must not cost more risk than the rigid
                # relocation it replaces (08-06 06:00 honest under both).
                if t2 is not None and abs(new_ep - new_sl) <= orig_risk:
                    t2["execution_type"] = "LIMIT"
                    if memory is not None:
                        memory.log_defect(
                            "P4 V-reclaim stop integrity restate: "
                            f"{path} {direction} entry->bar mid LIMIT "
                            f"{new_ep:.2f}, stop beyond the bar's true "
                            f"extreme {new_sl:.2f} (was inside the "
                            "evidence bar's range)",
                            {"bar": i})
                    return t2
                if memory is not None:
                    memory.log_defect(
                        "P4 stop-integrity stand-down: "
                        f"{path} {direction} stop sat inside the evidence "
                        "bar's range and no re-anchored geometry pays "
                        ">=1.2R within the cap",
                        {"bar": i})
                return None

        # ---- W5: ladder-against-live-leg ------------------------------
        # The rejoin must agree with the WORKING leg (16-bar net).  A
        # retrace against the local 8-bar net is how a rejoin joins the
        # leg (10-29 +10.41 winner); opposing the 16-bar leg means the
        # ladder already ended (11-03 18:00, -9.50).
        if path == "STAIRCASE_REJOIN":
            net16 = _net_displacement(df, i, 16)
            if s * net16 < -0.5 * _atr_ref(df, i, 16):
                if memory is not None:
                    memory.log_defect(
                        "P4 ladder-against-live-leg stand-down: "
                        f"{path} {direction} rejoin opposes the 16-bar "
                        f"working leg ({net16:+.2f}) -- that ladder "
                        "already ended",
                        {"bar": i})
                return None
        return trade
    except Exception:
        return trade


_CONTINUATION_PATHS = frozenset({
    "STAIRCASE_REJOIN", "STAIRCASE", "CONTINUATION_ANCHOR", "CONT_ANCHOR",
    "RECLAIM_CONT", "V_RECLAIM_CONT", "TREND_CONTINUATION", "MOMENTUM_CONT",
    "DISPLACEMENT_CONT"})


def _thrust_aftermath(trade, df, i, atr, memory=None):
    """CONVERSION-FIRST verdict for a trade OPPOSING a live thrust (the
    fresh-thrust detector's cases). The user's challenge, answered on the
    tape: standing down is NOT the only trader option. When the fade's
    failure is unproven (no post-thrust close back through the launch),
    the tape is offering one of two trades:
      1. THE RETRACE -- if the fade's target only asks a round-trip of the
         thrust, cap the TP at the launch and ship the retrace when it
         still pays >=1.0R in-cap (09-01 06:00: the TP sat 1.4 pts from
         the launch -- capped it pays 1.07R and the tape delivered).
      2. THE CONTINUATION -- when the retrace cannot pay, convert to the
         resume-STOP continuation beyond the pause (the accepted-thrust
         geometry); if that also cannot pay, stand down.
    Returns the (possibly converted) trade, or None to stand down."""
    try:
        if trade is None:
            return None
        if atr <= 0 or i < 24:
            return trade
        direction = str(trade.get("direction", ""))
        if direction not in ("LONG", "SHORT"):
            return trade
        s = 1.0 if direction == "LONG" else -1.0
        _trs = []
        for k in range(i - 24, i):
            _trs.append(max(
                float(_sg(df, "high", k)) - float(_sg(df, "low", k)),
                abs(float(_sg(df, "high", k)) - float(_sg(df, "close", k - 1))),
                abs(float(_sg(df, "low", k)) - float(_sg(df, "close", k - 1)))))
        _trs.sort()
        _med = _trs[len(_trs) // 2] if _trs else 0.0
        if _med <= 0:
            return trade

        def _no_counter(k_last):
            launch0 = float(_sg(df, "open", k_last))
            for j in range(k_last + 1, i + 1):
                cj = float(_sg(df, "close", j))
                if (cj - launch0) * s > 0:
                    return False
            return True

        def _extreme_close(k, body):
            hi = float(_sg(df, "high", k))
            lo = float(_sg(df, "low", k))
            cl = float(_sg(df, "close", k))
            if body > 0:
                return cl >= hi - 0.25 * _med
            return cl <= lo + 0.25 * _med

        t_bar = None
        for k in range(max(1, i - 3), i):
            body = float(_sg(df, "close", k) - _sg(df, "open", k))
            if body * s <= -2.5 * _med and _extreme_close(k, body) and _no_counter(k):
                t_bar = k
                break
        if t_bar is None:
            seq = [k for k in range(max(1, i - 8), i)
                   if (float(_sg(df, "close", k) - _sg(df, "open", k))) * s <= -1.5 * _med]
            if len(seq) >= 2:
                k_last = seq[-1]
                body_last = float(_sg(df, "close", k_last) - _sg(df, "open", k_last))
                if body_last * s <= -1.5 * _med and _extreme_close(k_last, body_last) and _no_counter(k_last):
                    t_bar = k_last
        if t_bar is None:
            return trade   # not the unproven-failure class: no objection
        launch = float(_sg(df, "open", t_bar))
        ep = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        risk = abs(ep - sl)
        if risk <= 1e-9:
            return None
        # 1. THE RETRACE: the fade's target asks a round-trip of the thrust
        if (tp - launch) * s > 0:
            capped = launch
            rr_c = abs(capped - ep) / risk
            if rr_c >= 1.0 and risk <= 1.6 * atr:
                t2 = dict(trade)
                t2["take_profit"] = round(capped, 2)
                if t2.get("tp_fill_wait") is not None:
                    try:
                        t2["tp_fill_wait"] = float(capped)
                    except Exception:
                        pass
                t2["honesty_note"] = ((t2.get("honesty_note", "") +
                                       " THRUST_RETRACE_CAP").strip())
                t2["restated"] = "P4_THRUST_RETRACE_CAP"
                if memory is not None:
                    memory.log_defect(
                        "THRUST-AFTERMATH retrace: "
                        + str(trade.get("setup_path", "?")) + " " + direction
                        + " TP " + format(tp, ".2f") + " asked a round-trip "
                        "of a " + format(abs(float(_sg(df, "close", t_bar) - _sg(df, "open", t_bar))) / _med, ".1f")
                        + "x-local thrust; capped at the launch "
                        + format(capped, ".2f") + " (" + format(rr_c, ".2f")
                        + "R) -- the retrace is the trade the tape is "
                        "offering (09-01 06:00 restored)",
                        {"bar": i})
                return t2
        # 2. THE CONTINUATION: the retrace cannot pay -- the thrust holding
        # above its launch means the break is accepted; join it with the
        # resume-STOP geometry (the accepted-thrust arithmetic).
        t_dir = 1 if float(_sg(df, "close", t_bar)) > float(_sg(df, "open", t_bar)) else -1
        nd = "LONG" if t_dir > 0 else "SHORT"
        ns = 1.0 if t_dir > 0 else -1.0
        if nd == "LONG":
            resume = float(np.max(df["high"].iloc[max(0, i - 2):i + 1]))
            if not (float(_sg(df, "close", i)) - 0.10 * atr <= resume
                    <= float(_sg(df, "close", i)) + 1.0 * atr):
                return None
            n_ep = resume
            n_sl = float(_sg(df, "low", i)) - 0.15 * atr
        else:
            resume = float(np.min(df["low"].iloc[max(0, i - 2):i + 1]))
            if not (float(_sg(df, "close", i)) - 1.0 * atr <= resume
                    <= float(_sg(df, "close", i)) + 0.10 * atr):
                return None
            n_ep = resume
            n_sl = float(_sg(df, "high", i)) + 0.15 * atr
        n_risk = abs(n_ep - n_sl)
        if not (0.4 * atr <= n_risk <= 1.6 * atr):
            return None
        body_t = abs(float(_sg(df, "close", t_bar)) - float(_sg(df, "open", t_bar)))
        n_tp = float(_sg(df, "close", i)) + ns * max(1.5 * atr, 0.5 * body_t)
        n_rr = abs(n_tp - n_ep) / n_risk
        if n_rr < 1.2:
            return None
        if n_rr > 3.0:
            n_tp = n_ep + ns * 3.0 * n_risk
        t2 = dict(trade)
        t2["direction"] = nd
        t2["entry_price"] = round(n_ep, 2)
        t2["stop_loss"] = round(n_sl, 2)
        t2["take_profit"] = round(n_tp, 2)
        t2["execution_type"] = "STOP"
        t2["restated"] = "P4_THRUST_AFTERMATH"
        if memory is not None:
            memory.log_defect(
                "THRUST-AFTERMATH continuation: "
                + str(trade.get("setup_path", "?")) + " " + direction
                + " faded an unproven thrust whose retrace could not pay; "
                "converted to " + nd + " resume-STOP "
                + format(n_ep, ".2f") + " SL " + format(n_sl, ".2f")
                + " TP " + format(n_tp, ".2f") + " (" + format(n_rr, ".2f")
                + "R) (08-25 16:00 / 11-11 02:00 class)",
                {"bar": i})
        return t2
    except Exception:
        return trade


def _retest_tp_origin_cap(trade: dict, df: pd.DataFrame, i: int,
                          atr: float, memory=None) -> dict:
    """TARGET-REALISM for fade trades (09-08 02:00 forensics, -10.50).

    A trade whose TP crosses the origin of the opposing run it is fading
    asks a pullback to REVERSE the whole run. The SHORT at 02:00 faded an
    11.5-pt up-run (01:00-01:45, 4425.35 -> 4436.46) but its TP 4416.66
    sat BELOW the run's launch -- the pullback worked +9 pts (0.86R) and
    still died at a full-reversal target. A fade pays the RETRACE; the
    honest target is the run's launch. If capping the TP at the launch
    still pays >=1.0R inside the cap, reprice; otherwise the location
    could never afford the real invalidation and the trade declines.
    Returns the (possibly repriced) trade or None. Causal.
    """
    try:
        if atr <= 0 or i < 24:
            return trade
        direction = str(trade.get("direction", ""))
        if direction not in ("LONG", "SHORT"):
            return trade
        s = 1.0 if direction == "LONG" else -1.0
        ep = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        # local bar scale (median TR of the 20 bars before the window)
        _trs = []
        for k in range(i - 24, i):
            _trs.append(max(
                float(_sg(df, "high", k)) - float(_sg(df, "low", k)),
                abs(float(_sg(df, "high", k)) - float(_sg(df, "close", k - 1))),
                abs(float(_sg(df, "low", k)) - float(_sg(df, "close", k - 1)))))
        _trs.sort()
        _med = _trs[len(_trs) // 2] if _trs else 0.0
        if _med <= 0:
            return trade
        # opposing run in the last 6 bars: bars whose bodies run AGAINST
        # the trade, cumulative >= 1.2x local scale
        opp_bars = [k for k in range(max(1, i - 5), i)
                    if (float(_sg(df, "close", k) - _sg(df, "open", k))) * s < 0]
        if len(opp_bars) < 2:
            return trade
        cum = sum(abs(float(_sg(df, "close", k) - _sg(df, "open", k)))
                  for k in opp_bars)
        if cum < 1.2 * _med:
            return trade
        # the run's launch: the open of its EARLIEST opposing bar
        launch = float(df["open"].iloc[opp_bars[0]])
        # EXEMPTION 1 -- the run has been REJECTED: a close after the run's
        # last opposing bar back through the launch on the trade's side
        # (the 09-25 06:00 reclaim bar IS that close; +21.05). A rejected
        # run no longer bounds the target -- the trade travels to the
        # reclaim's own structure.
        for j in range(opp_bars[-1] + 1, i + 1):
            if (float(_sg(df, "close", j)) - launch) * s > 0:
                return trade
        # EXEMPTION 2 -- directional displacement: the trade carries
        # displacement-scale agreeing evidence (a bar >= 2x local in the
        # trade's direction within 24 bars) or the 16-bar net dominates the
        # run. 11-18 10:00 +17.30: the 08:00 -11.87 breakdown bar (2.2x
        # local) anchored the SHORT -- its TP priced the displacement's
        # measured move, not the bounce's reversal. 09-08 02:00: the best
        # agreeing bar was 1.3x local -- no displacement, the TP below the
        # up-run's launch was a pure reversal ask.
        try:
            for k in range(max(1, i - 24), i):
                _bk = float(_sg(df, "close", k) - _sg(df, "open", k))
                if _bk * s >= 2.0 * _med:
                    return trade
            net16 = _net_displacement(df, i, 16)
            if s * net16 >= cum:
                return trade
        except Exception:
            pass
        # EXEMPTION 3 -- the run is already BREAKING, not extending: its
        # extreme sits behind the market (11-18 10:00: the up-run's top
        # 3786.59 was 6.5 pts behind the 10:00 market -- a fading top;
        # 09-08: the decision bar printed a NEW HIGH beyond the run's
        # 4436.46 -- a live-extending run, its origin caps the target).
        # (wicks are noise per the holds-vs-breaks doctrine: the run's
        # demonstrated top is its best CLOSE, not its highest wick)
        _hi_run = max(float(_sg(df, "close", k)) for k in opp_bars)
        _lo_run = min(float(_sg(df, "close", k)) for k in opp_bars)
        _up_run = float(df["close"].iloc[opp_bars[-1]]) > \
            float(df["open"].iloc[opp_bars[0]])
        if _up_run:
            if _hi_run - float(_sg(df, "high", i)) > 0.1 * _med:
                return trade
        else:
            if float(_sg(df, "low", i)) - _lo_run > 0.1 * _med:
                return trade
        # TP beyond the launch = a full-reversal ask: for a SHORT fading an
        # up-run the TP below the launch asks the reversal to round-trip it;
        # (tp - launch) * s > 0 is the violation (LONG mirror included)
        if (tp - launch) * s <= 0:
            return trade   # TP already inside the run's range: fine
        risk = abs(ep - sl)
        if risk <= 1e-9:
            return trade
        capped = launch
        rr_capped = abs(capped - ep) / risk
        if rr_capped >= 1.0 and abs(capped - ep) <= 1.6 * atr:
            if memory is not None:
                memory.log_defect(
                    "RETEST-TP origin cap: "
                    f"{trade.get('setup_path', '?')} {direction} TP {tp:.2f} "
                    "sat beyond the opposing run's launch -- a fade pays the "
                    "retrace, not the reversal; TP repriced to the launch "
                    f"{capped:.2f} (09-08 02:00 class)",
                    {"bar": i})
            trade["take_profit"] = round(capped, 2)
            if trade.get("tp_fill_wait") is not None:
                try:
                    trade["tp_fill_wait"] = float(capped)
                except Exception:
                    pass
            return trade
        if memory is not None:
            memory.log_defect(
                "RETEST-TP origin cap: "
                f"{trade.get('setup_path', '?')} {direction} TP {tp:.2f} "
                f"sat beyond the opposing run's launch {launch:.2f} and the "
                f"capped RR {rr_capped:.2f} cannot pay -- decline "
                "(09-08 02:00 -10.50)",
                {"bar": i})
        return None
    except Exception:
        return trade


def _accepted_thrust_convert(trade: dict, df: pd.DataFrame, i: int,
                             atr: float, memory=None):
    """POST-THRUST ACCEPTANCE -- three-way verdict for a candidate that
    OPPOSES a recent thrust bar.

    A thrust's opponents are only valid while the thrust is being
    REJECTED. Once the closes after the thrust bar keep living beyond the
    launch pad (the thrust's own body ungiven-back), the break is
    ACCEPTED: the tape's next trade is the CONTINUATION, not the
    reaction. Verified bar-by-bar:

      CONVERT 10-01 02:00 (LEVEL_REACTION SHORT -5.01 -> continuation):
      the 01:00 +15.30 thrust (2.71 ATR, close at its extreme); the worst
      close after it (4155.19) still held 65% of the body above the
      4145.22 launch pad -- accepted. The tape then ran 4177 while the
      fade stopped. The conversion enters the continuation the
      acceptance points to: a resume-confirmation STOP beyond the pause.

      BLOCK stays BLOCK when the continuation cannot pay within the risk
      arithmetic (the fallback of the fallback is no trade, not a
      chase).

      PASS (no objection): 11-17 00:00 AV SHORT (+10.62) -- the thrust's
      giveback had already returned the close INSIDE the launch pad's
      range (3860.13 < 3860.71): rejection in progress, the fade is the
      honest trade and stands. Reclaim/conversion premises are their own
      evidence and always pass.

    Causal: reads only completed bars <= i.
    Returns ("pass", None) | ("convert", trade) | ("block", None).
    """
    try:
        if atr <= 0 or i < 8:
            return ("pass", None)
        direction = str(trade.get("direction", ""))
        if direction not in ("LONG", "SHORT"):
            return ("pass", None)
        s = 1.0 if direction == "LONG" else -1.0
        path = str(trade.get("setup_path", ""))
        if path in ("RECLAIM_CONT", "V_RECLAIM_CONT", "DISPLACEMENT_CONT")                 or _is_conversion(trade):
            return ("pass", None)   # their premises are their own evidence
        C = df["close"].to_numpy(float)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        O = df["open"].to_numpy(float)
        # most recent qualifying thrust bar in [i-5, i]
        t_bar = None
        t_dir = 0
        for j in range(i, max(0, i - 6), -1):
            body = C[j] - O[j]
            rng = max(H[j] - L[j], 1e-9)
            if abs(body) >= 1.2 * atr and (C[j] >= H[j] - 0.25 * rng
                                           or C[j] <= L[j] + 0.25 * rng):
                t_bar = j
                t_dir = 1 if body > 0 else -1
                break
        if t_bar is None or t_dir == 0:
            return ("pass", None)
        if s * t_dir > 0:
            return ("pass", None)   # the trade is WITH the thrust
        td = 1.0 if t_dir > 0 else -1.0
        # ACCEPTANCE: the closes since the thrust never returned to the
        # thrust's origin (the launch pad): every close still beyond
        # open + 50% of the body in the thrust's direction.
        origin = O[t_bar]
        mid = origin + td * 0.5 * abs(C[t_bar] - O[t_bar])
        post = [C[j] for j in range(t_bar + 1, i + 1)]
        if len(post) < 2:
            return ("pass", None)   # one close after the thrust is the
            # rejection-test moment itself (11-17 00:00: the AV fade of a
            # 25%-retrace thrust stood and paid +10.62) -- acceptance needs
            # the tape to have SETTLED, not a single bar's opinion.
        if td > 0:
            accepted = all(c > mid for c in post)
        else:
            accepted = all(c < mid for c in post)
        if not accepted:
            return ("pass", None)   # rejection in progress: the trade stands
        # CONVERT to the thrust's continuation: resume-confirmation STOP
        # beyond the pause the tape just built, stop at the decision
        # bar's pause invalidation, target the thrust's measured
        # continuation (half the body beyond the close, floored 1.5 ATR,
        # capped 3R; must pay >=1.2R inside the 1.6-ATR cap).
        nd = "LONG" if t_dir > 0 else "SHORT"
        ns = td
        if nd == "LONG":
            resume = float(np.max(H[max(0, i - 2):i + 1]))
            if not (C[i] - 0.10 * atr <= resume <= C[i] + 1.0 * atr):
                return ("block", None)
            n_ep = resume
            n_sl = float(L[i]) - 0.15 * atr
        else:
            resume = float(np.min(L[max(0, i - 2):i + 1]))
            if not (C[i] - 1.0 * atr <= resume <= C[i] + 0.10 * atr):
                return ("block", None)
            n_ep = resume
            n_sl = float(H[i]) + 0.15 * atr
        n_risk = abs(n_ep - n_sl)
        if not (0.4 * atr <= n_risk <= 1.6 * atr):
            return ("block", None)
        n_tp = C[i] + ns * max(1.5 * atr,
                               0.5 * abs(C[t_bar] - O[t_bar]))
        n_reward = abs(n_tp - n_ep)
        if n_reward / n_risk < 1.2:
            return ("block", None)
        if n_reward / n_risk > 3.0:
            n_tp = n_ep + ns * 3.0 * n_risk
        t2 = dict(trade)
        t2["direction"] = nd
        t2["entry_price"] = round(n_ep, 2)
        t2["stop_loss"] = round(n_sl, 2)
        t2["take_profit"] = round(n_tp, 2)
        t2["execution_type"] = "STOP"
        t2["restated"] = "P4_ACCEPTED_THRUST"
        if memory is not None:
            memory.log_defect(
                "ACCEPTED-THRUST conversion: "
                f"{path} was {direction} against a "
                f"{abs(C[t_bar]-O[t_bar])/atr:.2f}-ATR thrust the tape has "
                "accepted (closes hold beyond the launch pad); converted to "
                f"{nd} resume-STOP {n_ep:.2f} SL {n_sl:.2f} TP {n_tp:.2f} "
                "(10-01 02:00 forensics)",
                {"bar": i})
        return ("convert", t2)
    except Exception:
        return ("pass", None)


def _continuation_net_gate(trade: dict, df: pd.DataFrame, i: int,
                           atr: float, memory=None) -> bool:
    """A continuation premise needs a LEG: the 16-bar net must agree with
    the trade by >= 1.2 ATR. 09-25 18:00 (CONT_ANCHOR SHORT -8.38) joined
    a 9-pt drift (1.0 ATR of net16) inside a balance range -- the stop
    above the balance mid was always going to be tested by the range's
    own oscillation. A 1-ATR net is not a leg; it is the range breathing.
    Same lesson as DISPLACEMENT_CONT's [3, 6.5]-ATR leg window and W5's
    ladder check, generalized: join legs, not drifts. Reclaim/reclaim-V
    premises are their own evidence (the flush IS the leg). Causal.
    Returns True (stand down)."""
    try:
        path = str(trade.get("setup_path", ""))
        if path not in _CONTINUATION_PATHS:
            return False
        # STAIRCASE_REJOIN is exempt: it carries its own calibrated
        # ladder gate (opposing the 16-bar leg beyond the birth-ATR
        # threshold ends the ladder). A 0.78-ATR net is legitimate for a
        # staircase inside a live leg -- the generic 1.2-ATR floor killed
        # the verified 10-29 08:00 +10.41 winner (winner-preservation).
        if path in ("RECLAIM_CONT", "V_RECLAIM_CONT", "DISPLACEMENT_CONT",
                    "STAIRCASE_REJOIN", "STAIRCASE"):
            return False
        if atr <= 0 or i < 20:
            return False
        direction = str(trade.get("direction", ""))
        if direction not in ("LONG", "SHORT"):
            return False
        s = 1.0 if direction == "LONG" else -1.0
        net16 = _net_displacement(df, i, 16)
        if s * net16 < 1.2 * atr:
            if memory is not None:
                memory.log_defect(
                    "CONTINUATION net gate: "
                    f"{path} {direction} premise needs a leg but the 16-bar "
                    f"net is {net16:+.2f} ({abs(net16)/atr:.2f} ATR) -- a "
                    "1-ATR net is the range breathing, not a leg to join "
                    "(09-25 18:00 -8.38)",
                    {"bar": i})
            return True
        return False
    except Exception:
        return False


def _momentum_dead_guard(trade: dict, df: pd.DataFrame, i: int,
                         atr: float) -> bool:
    """Stand down a momentum-continuation entry on a dead tape.

    Nov 18 22:00 forensics (STAIRCASE_REJOIN SHORT, -3.62): the staircase
    had stopped five bars before the decision -- every |body| < 0.25 ATR,
    the flush low 3723.29 tested 4 times (a base forming, not a trend),
    then the compression broke UP to 3753.  A rejoin premise requires a
    staircase to rejoin; when the last 4 bars are all noise-sized, the
    momentum is factually absent and the entry carries a hairline stop
    into two-sided compression -- the worst possible expression.
    """
    try:
        path = str(trade.get("setup_path", ""))
        if path not in _CONTINUATION_PATHS:
            return False
        if atr <= 0 or i < 5:
            return False
        o = df["open"].iloc[i - 4:i + 1]
        c = df["close"].iloc[i - 4:i + 1]
        worst = float((c - o).abs().max())
        # 0.36: the 0.30 threshold missed two dead-tape losses by 0.01-0.03
        # ATR (09-20 22:00 Sunday open, 10-05 20:00 micro-chop) while the
        # winner set's pre-bar bodies all sit >=0.57 ATR (verified).
        return worst < 0.36 * atr
    except Exception:
        return False


def _thrust_bar_fade_guard(trade: dict, df: pd.DataFrame, i: int,
                           atr: float) -> bool:
    """Stand down a FADE expressed on a one-sided thrust bar.

    Sep-holdout forensics (5-loss cohort): every fade loss was entered on
    the close of a >=0.5 ATR bar that closed in its extreme 25% -- 09-21
    10:00 sold a STOP under a bar that had just closed at its HIGH (bull
    +7.61; the squeeze took it to 4365), 09-22 16:00 sold the close of a
    bear bar at its LOW (-8.59; the V off 4322.83 bounced instantly).
    A thrust bar closing at its extreme means the market is one-sided at
    that instant; a fade needs a two-sided tape.  The trader does not
    fade into the move's own momentum -- neither with it (worst location,
    instant bounce) nor against it (the bar is the push).  Reclaim and
    continuation entries are exempt: for those paths the thrust bar IS
    the evidence (a V-reclaim's +25 body is the trade, not an obstacle).
    """
    try:
        path = str(trade.get("setup_path", ""))
        if path not in _FADE_PATHS:
            return False
        if atr <= 0 or i < 1:
            return False
        o = float(_sg(df, "open", i))
        h = float(_sg(df, "high", i))
        l = float(_sg(df, "low", i))
        c = float(_sg(df, "close", i))
        rng = max(h - l, 1e-9)
        body = c - o
        if abs(body) < 0.5 * atr:
            return False
        # closed in its extreme 25% (either side -- one-sided either way)
        if not (c >= h - 0.25 * rng or c <= l + 0.25 * rng):
            return False
        # market or stop expressions fill at/near this close; a patient
        # LIMIT already rests on the retrace side and is not the defect.
        kind = str(trade.get("execution_type",
                             trade.get("exec_kind", "")) or "").upper()
        if kind not in ("MARKET", "STOP", ""):
            return False
        return True
    except Exception:
        return False


def _exhaustion_fade_refit(trade: dict, df: pd.DataFrame, i: int,
                           atr: float) -> bool:
    """Retarget a fade of a vertical blow-off to the exhaustion draw.

    Price-action contract (Nov 17 15:30-15:45 forensics): two bars ran a
    33-point vertical (+15:15 +12.39, +15:30 +21.22 = 4.7 ATR) and the run
    bar CLOSED AT ITS HIGH (3890.69 of 3891.96).  The next bar rejected
    (-12.24 body, close back inside the run).  That rejection close is the
    fade fill, and the draw of an exhaustion is the RUN'S ORIGIN — the
    market gives back the blow-off — not the first minor opposing level
    (3867.75), which truncates the thesis to 0.8R at the rejection close
    and made the resting retest quote miss entirely.

    Conditions are all causal tape reads: a >=2.5 ATR two-bar run into the
    trade's stop side, the run bar closing at its extreme, a rejection bar
    giving back >=0.5 ATR while still inside the run, and the trade resting
    on the run side.  The fill moves to the rejection close and the stop
    moves by the SAME delta (rigid pair); the retargeted geometry must
    still pay >=1.2R, so this cannot manufacture a chase.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT") or i < 4 or atr <= 0:
            return False
        s = 1.0 if d == "LONG" else -1.0
        kind = str(trade.get("execution_type",
                             trade.get("exec_kind", "")) or "").upper()
        if kind not in ("LIMIT", "STOP", ""):
            return False
        ep = float(trade.get("entry_price"))
        sl = float(trade.get("stop_loss"))
        C = df["close"].to_numpy(float)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        c_i, c_m1, c_m3 = float(C[i]), float(C[i - 1]), float(C[i - 3])
        # The run: bars i-2..i-1 travelled >=2.5 ATR AGAINST the trade.
        run = (c_m1 - c_m3) * (-s)
        if run < 2.5 * atr:
            return False
        # The run bar closed at its extreme (blow-off close, not a stair).
        h_m1, l_m1 = float(H[i - 1]), float(L[i - 1])
        rng_m1 = max(h_m1 - l_m1, 1e-9)
        if d == "SHORT" and c_m1 < h_m1 - 0.10 * rng_m1:
            return False
        if d == "LONG" and c_m1 > l_m1 + 0.10 * rng_m1:
            return False
        # The decision bar rejected: gave back >=0.5 ATR, still inside run.
        if (c_m1 - c_i) * (-s) < 0.5 * atr:
            return False
        origin = c_m3
        if (c_i - origin) * (-s) < 0.5 * atr:
            return False
        # The trade must rest on the run side (fade location): a SHORT fade
        # rests ABOVE the close, a LONG fade BELOW it.  (ep - c_i) * (-s)
        # is positive exactly in that case.
        if (ep - c_i) * (-s) < 0.05 * atr:
            return False
        # The rejection bar must not have reclaimed the blow-off extreme.
        h_i, l_i = float(H[i]), float(L[i])
        if d == "SHORT" and h_i > h_m1:
            return False
        if d == "LONG" and l_i < l_m1:
            return False
        # Deepen the target to the exhaustion draw if it pays better than
        # the current one; never shorten a target that already pays more.
        old_tp = float(trade.get("take_profit"))
        reward_old = abs(old_tp - ep)
        reward_new = abs(origin - ep)
        new_tp = origin if reward_new > reward_old else old_tp
        close = c_i
        # Stop: the structural invalidation of a fade is the REJECTION
        # bar's extreme (the lower high / higher low the fade printed); a
        # stop only beyond the relocated pair stop would sit INSIDE the
        # rejection bar and die on the first pullback wick.
        _sl_struct = (h_i + 0.15 * atr) if d == "SHORT" \
            else (l_i - 0.15 * atr)
        _sl_reloc = sl + (close - ep)
        new_sl = max(_sl_struct, _sl_reloc) if d == "SHORT" \
            else min(_sl_struct, _sl_reloc)
        if (close - new_sl) * s <= 0.0:
            return False
        risk = abs(close - new_sl)
        if risk < 0.40 * atr or risk > 1.60 * atr:
            return False
        reward = abs(new_tp - close)
        if reward / max(risk, 1e-9) < 1.2:
            return False
        trade["entry_price"] = round(close, 2)
        trade["stop_loss"] = round(new_sl, 2)
        trade["take_profit"] = round(new_tp, 2)
        if trade.get("tp_fill_wait") is not None:
            try:
                trade["tp_fill_wait"] = float(new_tp)
            except Exception:
                pass
        trade["execution_type"] = "MARKET"
        trade["exec_kind"] = "MARKET"
        trade["entry_kind"] = "EXHAUSTION_FADE_MARKET"
        trade["honesty_note"] = (
            (str(trade.get("honesty_note", ""))
             + " EXHAUSTION_FADE_MARKET").strip())
        trade["gen_note"] = (
            (str(trade.get("gen_note", "")) + " ").strip()
            + ("blow-off %.1f ATR into the stop side rejected at the close; "
               "fade fills %.2f, stop %.2f (same risk), draw = run origin "
               "%.2f (%.2fR)"
               % (run / atr, close, new_sl, origin, reward / risk)))
        return True
    except Exception:
        return False


def _take_missed_retest_at_market(trade: dict, df: pd.DataFrame, i: int,
                                   atr: float) -> bool:
    """Convert an unfilled trend retest into the fill the tape is offering.

    A LIMIT on the retrace side is the right order when the market is rotating.
    In an accelerating trend price often never comes back: the order misses and
    the move pays without us (Nov 18 10:00 AV: limit 3779.96, close 3772.20,
    target 3746.29 -- a market fill still paid 1.5R).  If the market fill keeps
    the same structural stop and still pays >=1.2R inside 1.6 ATR of risk, the
    trader takes it instead of waiting for a pullback that is not coming.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return False
        if _resolve_trade_order_kind(trade) != "LIMIT":
            return False
        s = 1.0 if d == "LONG" else -1.0
        ep = float(trade.get("entry_price"))
        sl = float(trade.get("stop_loss"))
        tp = float(trade.get("take_profit"))
        close = float(_sg(df, "close", i))
        hi = float(_sg(df, "high", i))
        lo = float(_sg(df, "low", i))
        # Price must have RUN AWAY from the resting limit, not merely be near it.
        if (close - ep) * s <= 0.25 * atr:
            return False
        # RETARGET THE DRAW (Sep 25 06:00 + Sep 22 14:00 forensics): a
        # reclaim/continuation quote whose TP sits at the FIRST minor level
        # cannot pay at the rejection close (0.44R, or is ALREADY CONSUMED
        # by it) even though the leg's real draw -- the structure the move
        # is travelling to -- is wide open.  A trader prices the draw, not
        # the nearest tick level.  Retarget to the session-scale opposing
        # extreme, capped at 3R (the CRT realistic cap), ONLY when the
        # original TP cannot pay (or no longer sits beyond the close) and
        # the retarget can.  Must run BEFORE the tp-side check: a shallow
        # TP consumed by the rejection close is exactly the case a deeper
        # draw rescues (Sep 22 14:00: TP 4335.25 was 2.4 pts above the
        # close; the draw 4312.79 paid 3.0R).  LOCAL only: the write to the
        # trade happens after every gate passes -- retargeting a RESTING
        # limit that does not convert deepens a stale quote's target and
        # turns a correct miss into a fill-and-lose (Sep 25 12:00).
        _draw_used = None
        if (tp - close) * s < 1.2 * abs(ep - sl):
            try:
                _lo24 = max(0, i - 24)
                _seg_h = float(np.max(df["high"].iloc[_lo24:i]))
                _seg_l = float(np.min(df["low"].iloc[_lo24:i]))
                _draw = _seg_h if d == "LONG" else _seg_l
                _cap = 3.0 * abs(ep - sl)
                _capped = (close + _cap) if d == "LONG" else (close - _cap)
                _draw = min(_draw, _capped) if d == "LONG" else max(_draw, _capped)
                if (_draw - tp) * s > 0 and (_draw - close) * s > 0:
                    _rr_new = abs(_draw - close) / max(abs(ep - sl), 1e-9)
                    if _rr_new >= 1.2:
                        _draw_used = _draw
                        tp = _draw
            except Exception:
                pass
        if (tp - close) * s <= 0.0:
            return False
        # Entry and stop are one rigid pair: relocating the fill to the
        # market close moves the stop by the SAME delta, so the risk the
        # trader accepted is the risk they keep (Nov 18 10:00: limit
        # 3779.96 / stop 3789.19 = 1.4 ATR; the old-stop risk 17.0 = 2.6 ATR
        # failed the 1.6-ATR cap and blocked a 1.9R conversion that paid).
        _risk0 = abs(ep - sl)
        if _risk0 <= 1e-9:
            return False
        new_sl = sl + (close - ep)
        # The relocated stop must still be on the loss side of the fill.
        if (close - new_sl) * s <= 0.0:
            return False
        # STRUCTURAL RE-ANCHOR (11-05 16:00 forensics, -13.20): same-delta
        # relocation is valid while the anchor is UNCHANGED. When the
        # rejection bar's own extreme printed BEYOND the relocated stop,
        # the flush has REDEFINED the invalidation: a LONG rejection whose
        # stop now sits ABOVE the rejection bar's low is a stop inside the
        # very flush the rejection reversed (the trade ran +2.5R to
        # 4127.80, gave back, and died at a stop mid-flush). The stop
        # re-anchors to the bar's extreme +/- buffer; the risk is
        # recomputed -- the post-flush ATR accommodates it -- and the
        # conversion must still pay the floors below or it is refused.
        _rej_ext = lo if s > 0 else hi
        _anchor_sl = _rej_ext - s * 0.15 * atr
        if (new_sl - _anchor_sl) * s > 0:   # stop inside the bar's extreme
            new_sl = _anchor_sl
        risk = abs(close - new_sl)
        reward = abs(tp - close)
        if risk < 0.40 * atr or risk > 1.60 * atr:
            return False
        if reward / max(risk, 1e-9) < 1.2:
            return False
        text = (str(trade.get("main_regime", "")) + " "
                + str(trade.get("sub_classifier", "")) + " "
                + str(trade.get("scorer_sub_clf", ""))).upper()
        # DECISION-BAR RETEST-REJECT (Nov 18 10:00 forensics): when the
        # decision bar ITSELF touched the resting quote and the close
        # rejected it, the retest already happened -- the rejection close is
        # the tape evidence, and a market fill at it is not a chase.
        # The touch may also have landed on the PREVIOUS bar (Sep 25 06:00:
        # the reclaim pullback printed 4265.67 at 05:45, one bar before the
        # decision, and the 06:00 close had already left it) -- a retest
        # that completed before the decision is equally stale.
        # 0.10-ATR reach: a pullback that came within a tenth of the quote
        # tested it for execution purposes (level_consumption uses 0.15;
        # Sep 25 06:00 missed its own test by 0.41 pts of 6.9 ATR).
        if d == "SHORT":
            touched = hi >= ep - 0.10 * atr or \
                (i >= 1 and float(_sg(df, "high", i - 1))
                 >= ep - 0.10 * atr)
        else:
            touched = lo <= ep + 0.10 * atr or \
                (i >= 1 and float(_sg(df, "low", i - 1))
                 <= ep + 0.10 * atr)
        # SHORT: close back below the quote; LONG: close back above it.
        rejected = (ep - close) * (-s) > 0.0
        # DECISIVE REJECTION (Sep 22 14:00 forensics): when the tape has
        # TOUCHED the quote (this bar or the last), the rejection bar's BODY
        # must be >=0.5 ATR against the quote before any branch may convert
        # -- a weak drift away from a level the tape keeps circling is
        # absorption, not rejection, and the third test breaks it (the
        # 09-22 evening ran +11.17 through the level to 4370; converting
        # that miss lost 1R).  The winners rejected hard: Nov 18 body
        # -7.83, Sep 25 body +7.19.  A quote NEVER touched is the classic
        # missed trend entry and needs no rejection evidence.
        # SIGNED against the QUOTE side: the rejection bar must close AWAY
        # from the quote on the trade side -- a SHORT rejection bar is
        # bearish, a LONG rejection bar bullish.  A bull bar closing at its
        # high toward a resting SHORT quote is the continuation fuel, not a
        # rejection (Sep 22 08:00: +9.80 body up to 4310.52 under the
        # 4317.86 quote -- converting that misread bounced straight into
        # the 08:45 stop).
        _rej_body = (float(_sg(df, "close", i))
                     - float(_sg(df, "open", i))) * s
        _decisive = _rej_body >= 0.5 * atr
        if not (any(k in text for k in ("TREND", "ACCELERAT"))
                and not touched
                or (touched and rejected and _decisive)):
            return False
        # Only chase WITH the tape.  A fading limit is not a missed trend
        # entry; converting it at market in the opposite direction is how a
        # countertrend bounce becomes a late chase.
        if not (touched and rejected):
            if "DOWN" in text and d == "LONG":
                return False
            if "UP" in text and d == "SHORT":
                return False
        old = ep
        trade["entry_price"] = round(close, 2)
        trade["stop_loss"] = round(new_sl, 2)
        if _draw_used is not None:
            trade["take_profit"] = round(_draw_used, 2)
            if trade.get("tp_fill_wait") is not None:
                trade["tp_fill_wait"] = float(_draw_used)
            trade["honesty_note"] = (
                (str(trade.get("honesty_note", "")) + " DRAW_RETARGET").strip())
        trade["execution_type"] = "MARKET"
        trade["exec_kind"] = "MARKET"
        trade["entry_kind"] = "MISSED_RETEST_MARKET"
        trade["honesty_note"] = (
            (str(trade.get("honesty_note", "")) + " MISSED_RETEST_MARKET").strip())
        note = ("retest %.2f ran away; market fill %.2f stop relocated to "
                "%.2f (same risk %.2f) and still paid %.2fR"
                % (old, close, new_sl, risk, reward / risk))
        trade["gen_note"] = ((str(trade.get("gen_note", "")) + " ").strip()
                             + note)
        return True
    except Exception:
        return False


def _final_rr_gate(trade: Optional[dict], df: pd.DataFrame, memory=None) -> Optional[dict]:
    """UNIVERSAL FINAL R:R GATE (Sep 15 forensics) — the last line of defense.

    Every path (CRT sniper, CRT_RANGE/RANGE_FILL geometry, AV_SWEEP,
    APA_CONTINUATION, CRT_CONTINUATION) validates its OWN R:R at build time,
    but downstream refinements (shelf re-entry, 5M SL swap, retracement-limit
    entry, HTF flip) can move the entry/SL/TP afterwards. Bar 220 proved a
    trade can ship with rr=0.018 even though every builder "has a floor" —
    because no single gate checks the FINAL (entry, sl, tp) triple.

    This gate measures the FINAL triple and:
      * rr < 1.2          -> trade is rejected (None). A sub-1.2R trade has no
                             edge after fees; shipping it is how MaxDD balloons.
      * risk < 0.4 * ATR  -> hairline stop rejected (noise will take it out;
                             the loss isn't structural, it's spread). The
                             explicitly tagged 5M-rejection SBR LIMIT has a
                             0.2-ATR floor because its stop anchors to that
                             observed rejection, not the 15M noise band.
      * reward <= 0       -> geometry is inverted; rejected.

    The audit field `structural_rr` is recomputed here from the final triple so
    the printed R:R ALWAYS describes the trade actually placed.
    """
    if trade is None:
        return None
    # CANDIDATE CENSUS (observation only; ATLAS_CANDIDATE_CENSUS=1).  Every
    # path's candidate passes through this gate, so recording here counts what
    # the selector actually had to choose between without changing anything.
    try:
        from . import candidate_census as _cc
        _cc.record(str(trade.get("setup_path", "")), trade,
                   bar=int(trade.get("bar_idx", 0) or 0), note="pre_gate")
    except Exception:
        pass
    try:
        i = int(trade.get("bar_idx", 0))
        atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        ep = float(trade.get("entry_price", 0.0))
        sl = float(trade.get("stop_loss", 0.0))
        tp = float(trade.get("take_profit", 0.0))
        source_tp = tp
        direction = str(trade.get("direction", ""))
        # A trend retest that price has already run away from is filled at the
        # tape while the same structural stop still pays; otherwise the limit
        # would miss the move entirely.  This runs before order-kind resolution
        # so the downstream judges see the order that will actually rest.
        if _take_missed_retest_at_market(trade, df, i, atr):
            ep = float(trade.get("entry_price", ep))
            source_tp = float(trade.get("take_profit", tp))
        _explicit_kind = _resolve_trade_order_kind(trade)
        _resting_order = _explicit_kind in ("LIMIT", "STOP")
        _is_flag_reject = (
            str(trade.get("setup_path", "")) == "FLAG_REJECT")
        _is_break_retest = (
            str(trade.get("setup_path", "")) == "BREAK_RETEST")
        # A closed 5M sweep/reclaim is a TRIGGER, not a bounce to be staged
        # at a deeper wick.  Reclaim-anchoring it into a limit 0.2 ATR above
        # the close is how the 13:30 Oct 23 failed-high short (the session
        # high swept, close back under it, 4009 target) became a never-filled
        # order while the dump ran 40 points.  Keep the market trigger; the
        # sweep extreme is the invalidation and the closed body is the entry.
        _m5_sweep_trigger = (
            str(trade.get("setup_path", "")) == "M5_MICRO_RECLAIM"
            and str(trade.get("m5_pivot_kind", "")) == "SWEEP")
        # AV TARGET REACHABILITY: REVERTED (Oct 29, chain-measured).
        # post1026c: the rule refused two sep28 AV WINNERS (+27.15 and
        # +26.09) to avoid the -25.26 loss and did not even fire on the
        # sep30 02:45 row -- net -27.9 on the same days. The two original
        # losses stay honest variance; the tape fix returns when a
        # narrower, consistently-firing form is measured.
        # PRICE-ACTION LEVEL INTERACTION: require an actual sweep/reclaim
        # before a countertrend BOUNCE_JOIN limit buys below mapped support;
        # and do not project a staircase short through a floor that the signal
        # bar has not even tested. A superficially similar Sep 29 winner
        # pierced its floor, so that sequence remains eligible.
        try:
            from .level_reaction import (
                unsupported_bounce_long as _wait_bj_long,
                unsupported_short_through_support as _wait_terminal_short,
                weak_market_bounce_reclaim as _wait_bj_reclaim,
            )
            _level_wait = (_wait_bj_long(trade, df, i)
                           or _wait_terminal_short(trade, df, i)
                           or _wait_bj_reclaim(trade, df, i))
            if _level_wait:
                if memory is not None:
                    memory.log_defect(f"LEVEL-REACTION {_level_wait}", {"bar": i})
                return None
        except Exception:
            pass
        # â”€â”€ ZONE-CAMPAIGN RE-ARM (Oct 2, user directive) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # A same-direction candidate that lands INSIDE a still-open prior
        # campaign's entry->stop span is the SAME thesis fired twice, not a
        # fresh setup. Sep 30 20:45-21:45 shipped THREE SHORTs into the
        # 4156-4157 shelf off a 3-hour dead base (-11.42) — the exact
        # triple-fire the A/V one-trade-per-zone lifecycle already prevents
        # (state_memory.av_zone_campaign_hot); this extends that discipline
        # to CRT_RANGE / RANGE_FILL / APA_CONTINUATION / SWING_ZONE, whose
        # candidates never met an A/V zone. Scope, exemptions and the
        # evidence behind every clause live in
        # MarketMemory.zone_campaign_block (see its docstring + the offline
        # probe_staged_cluster_entry.py run over all four v31/v34 ledgers:
        # zero seen-day changes, 276/279 suppressed on sep30).
        try:
            if (memory is not None and df is not None
                    and direction in ("LONG", "SHORT")
                    and str(trade.get("setup_path", "")) != "AV_SWEEP"):
                _zc_hit = memory.zone_campaign_block(
                    direction, ep, atr, bar=i, df=df)
                if _zc_hit is not None:
                    memory.log_defect(
                        f"ZONE-CAMPAIGN re-arm: {trade.get('setup_path', '?')} "
                        f"{direction} ep={ep:.2f} inside open bar-"
                        f"{_zc_hit.get('bar')} span {_zc_hit.get('sl', 0):.2f}"
                        f"-{_zc_hit.get('entry', 0):.2f} — same campaign, "
                        f"not a fresh setup", {"bar": i})
                    return None
        except Exception:
            pass
        # ── GLOBAL POSITION BOOK (v45 STEP 1, user directive) ──────────────
        # A human is never long and short the same instrument at the same
        # time. The v44 audit found 32 bars where this bot was, and sep29's
        # six late shorts (-46.53) were ALL opened while the 07:00 long was
        # still open and winning -- it paid two spreads to lose both. This
        # gate asks a question the counter-trend disciplines never asked:
        # not "is this against the regime" but "am I already in the opposite
        # position". Resolution is by tape, so backtest and live agree.
        # It is deliberately NOT folded into _is_join_path: that exemption
        # exists so a with-trend rejoin is not double-vetoed, and widening
        # it to cover book state is how v40 accidentally cost sep18 -9.32.
        try:
            if (memory is not None and direction in ("LONG", "SHORT")
                    and memory.open_position_blocks(direction, bar=i, df=df)):
                # USER DIRECTIVE (Dec round): an open position must not
                # SILENTLY erase an OHLC-justified opposite setup. A
                # confident flip (>= 0.55) is a legitimate book reversal
                # -- the trader closes and reverses; emit it. Only the
                # low-conviction flip is refused.
                _conf = float(trade.get("opportunity_score", 0.0) or 0.0)
                if _conf >= 0.55:
                    _op = memory.open_position() or {}
                    if memory is not None:
                        memory.log_defect(
                            f"BOOK OVERRIDE (conf {_conf:.2f} >= 0.55): "
                            f"emitting {direction} ep={ep:.2f} from "
                            f"{trade.get('setup_path', '?')} against the "
                            f"open {_op.get('direction', '?')} "
                            f"{_op.get('path', '?')} -- OHLC-justified flip",
                            {"bar": i})
                else:
                    _op = memory.open_position() or {}
                    memory.log_defect(
                        f"BOOK: refusing {direction} ep={ep:.2f} from "
                        f"{trade.get('setup_path', '?')} (conf "
                        f"{_conf:.2f} < 0.55) -- already "
                        f"{_op.get('direction', '?')} {_op.get('path', '?')} "
                        f"since bar {_op.get('bar', '?')} entry "
                        f"{float(_op.get('entry', 0.0)):.2f}", {"bar": i})
                    return None
        except Exception:
            pass
        # ── MARKET-ENTRY PRICE HONESTY (user directive, Sep 19) ────────────
        # A MARKET signal must quote the price the market ACTUALLY traded at
        # signal time. Upstream entry refinements (shelves, wick anchors,
        # retracement limits) can leave entry_price INSIDE the relay's MARKET
        # misprice band — the relay then fills MARKET at the LIVE price while
        # the signal shows the refined level, so the printed entry/RR
        # describe a price that never existed for this order. Root-cause fix:
        # when the final entry sits in the MARKET band (LONG: [close-5,
        # close] / SHORT: [close, close+5]), re-anchor the triple to the
        # signal close with SL/TP deltas preserved (only if the re-anchored
        # geometry stays healthy). LIMIT/STOP entries are untouched — an old
        # level there is CORRECT (a resting order expecting a retest).
        # SAME-CAMPAIGN STACK GUARD (Oct 24, user directive): the Oct 23
        # 15:00 AV short was still live when a 15:30 CRT short sold the same
        # 3995 shelf; the second order was pure path competition and stopped
        # out.  Do not re-sell/re-buy the active trade's own entry->stop span.
        try:
            if (memory is not None and direction in ("LONG", "SHORT")
                    and memory.same_direction_cluster_blocks(
                        direction, ep, atr, bar=i, df=df)):
                _conf = float(trade.get("opportunity_score", 0.0) or 0.0)
                if _conf >= 0.55:
                    _op = memory.open_position() or {}
                    if memory is not None:
                        memory.log_defect(
                            f"STACK OVERRIDE (conf {_conf:.2f} >= 0.55): "
                            f"emitting {direction} ep={ep:.2f} re-entry "
                            f"beyond the active trade's span -- OHLC-justified",
                            {"bar": i})
                else:
                    _op = memory.open_position() or {}
                    memory.log_defect(
                        f"SAME-CAMPAIGN STACK: refusing {direction} ep={ep:.2f} "
                        f"from {trade.get('setup_path', '?')} (conf "
                        f"{_conf:.2f} < 0.55) - already "
                        f"{_op.get('direction', '?')} {_op.get('path', '?')} "
                        f"entry {float(_op.get('entry', 0.0)):.2f} "
                        f"stop {float(_op.get('sl', 0.0)):.2f}", {"bar": i})
                    return None
        except Exception:
            pass
        _close_i = float(_sg(df, "close", i)) if 0 <= i < len(df) else np.nan
        if np.isfinite(_close_i):
            _in_market_band = (
                not _resting_order  # a deliberate LIMIT/STOP is not a MARKET
                and ((direction == "LONG" and (_close_i - 5.0) <= ep <= _close_i) or
                     (direction == "SHORT" and _close_i <= ep <= (_close_i + 5.0))))
            if (_in_market_band and abs(ep - _close_i) > 0.01
                    and not _is_break_retest):
                _sl_d = ep - sl
                _tp_d = tp - ep
                _ep2, _sl2, _tp2 = _close_i, _close_i - _sl_d, _close_i + _tp_d
                # AUDIT FIX (Sep 21, L5 forensics): pure translation moves
                # the stop WHERE THE FLUSH BAND ISN'T. L5: original risk
                # 2.67 from the wick anchor translated to SL 4304.70 —
                # inside the 09:15 flush band (low 4305.00); the 09:45
                # 0.6-pt wick-poke to 4304.40 (reclaimed, then +28 pts)
                # killed a winning thesis. The stop must clear the SIGNAL
                # BAR's own reactive extreme: a wick-poke through the
                # signal bar's low is the market TESTING the level (normal
                # for range fills), not the thesis failing. Cap the
                # translated stop beyond that extreme (same buffer),
                # never WIDER than the pure translation.
                _ra_flush = (float(_sg(df, "low", i)) if direction == "LONG"
                             else float(_sg(df, "high", i)))
                # VOLATILITY-AWARE buffer (same primitive the AV paths use):
                # a fixed 0.18-0.30 ATR hairline dies to a normal double-tap
                # (the L5 lesson — the poke that killed the trade was 0.6
                # pts; the buffer that survived flushes elsewhere was
                # vol-scaled). Import inside the gate; cached after first use.
                try:
                    from .av_sweep import (_vol_state as _l5_vol_state,
                                           _vol_aware_sl_buffer as _l5_vol_buf)
                    _l5_fast, _l5_slow, _l5_exp = _l5_vol_state(df, i)
                    _ra_fbuf = _l5_vol_buf(atr, _l5_fast, _l5_exp)
                except Exception:
                    _ra_fbuf = float(np.clip(0.30 * atr, 0.8, 8.0))
                if direction == "LONG":
                    _sl2 = min(_sl2, _ra_flush - _ra_fbuf)
                else:
                    _sl2 = max(_sl2, _ra_flush + _ra_fbuf)
                _risk2 = abs(_sl2 - _ep2)
                _rr2 = (abs(_tp2 - _ep2) / _risk2) if _risk2 > 1e-9 else 0.0
                # PATH-AWARE RR FLOOR (Sep 22 coverage audit): the re-anchor
                # must not ship a trade whose own path would reject it. The
                # Sep-17 TradeFi swing shipped at 1.19R — below swing's own
                # 1.6 floor — because this generic 1.0 floor overrode it.
                # The path's floor is authoritative; the generic floor only
                # applies where a path doesn't define one.
                _path_floor = 1.2
                if str(trade.get("setup_path", "")) == "SWING_ZONE":
                    _path_floor = 1.6
                if _rr2 >= _path_floor and _risk2 >= 0.4 * atr:
                    ep, sl, tp = _ep2, _sl2, _tp2
                    trade["entry_price"] = round(ep, 2)
                    trade["stop_loss"] = round(sl, 2)
                    trade["take_profit"] = round(tp, 2)
                    if trade.get("tp_fill_wait") is not None:
                        try:
                            trade["tp_fill_wait"] = float(tp)
                        except Exception:
                            pass
                    trade["honesty_note"] = "MARKET_PRICE_REANCHOR"
                else:
                    # HONESTY RED LINE: the edge depends on a refined price
                    # inside the MARKET band that the relay will NOT honor —
                    # it fills MARKET at the live price. If re-anchoring the
                    # triple to the live price breaks the RR floor, the trade
                    # has NO edge at the price it will actually be executed
                    # at. Shipping the stale band entry would be a lie.
                    # Reject cleanly at the source.
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"HONESTY REANCHOR-FAIL rejected {trade.get('setup_path', '?')} "
                                f"{direction} band_ep={ep:.2f} live={_close_i:.2f} "
                                f"reanchored_rr={_rr2:.2f} reanchored_risk={_risk2:.2f}",
                                {"bar": i})
                        except Exception:
                            pass
                    return None
        # ── RECLAIM-ANCHOR ENTRIES (5R instinct, user directive Sep 20) ────
        # Calibration over 3 cached days (honest, _count_5r_bounces.py):
        # 12 bounces >= 5R on 15M, 34 on 5M. ANATOMY of every one: entry at
        # the sweep-extreme reclaim (structural risk ~0.4-0.8 ATR) while the
        # leg then ran 3-17R to the opposing extreme. The paths instead enter
        # MARKET at the close AFTER price bounced — full-ATR risk, and the TP
        # is the nearest zone (2-3R slice of a 5-15R leg). Fix at the source,
        # for EVERY path at once: when the signal bar (or the bar before it)
        # stamped a fresh reactive extreme in the trade direction and price
        # has bounced away (0.6-2.0 ATR), rest a LIMIT at the wick BODY
        # (extreme + 0.20 ATR, raised to at most the 50% retrace of the
        # bounce so it still fills on a normal pullback) with the structural
        # SL beyond the fresh wick — the classic wick-body limit entry.
        # The TP upgrades to the OPPOSING 96-bar/PD extreme when that pays
        # >= 3R (target the leg, not the nearest zone). RR amplifies
        # honestly: risk shrinks to structure, target extends to liquidity.
        # No trade is filtered out — geometry is improved, not gated.
        try:
            _ra_in_band = (
                not _resting_order
                and not bool(trade.get("geometry_locked"))
                and ((direction == "LONG" and (_close_i - 5.0) <= ep <= _close_i + 0.01) or
                     (direction == "SHORT" and (_close_i - 0.01) <= ep <= _close_i + 5.0)))
            if (_ra_in_band and np.isfinite(_close_i) and i >= 3 and atr > 0
                    and not _is_break_retest and not _m5_sweep_trigger):
                # AUDIT FIX (Sep 21, L2 forensics): a MARKET signal whose
                # trigger bar is a large expansion bar AGAINST the trade,
                # closing at its extreme, has NO trigger chain — the market
                # is mid-air (RANGE_FILL 08:45: bearish body 2.5 >= 0.8 ATR,
                # cpos 0.20, 3 declining bars, then a 5.6-ATR flush before
                # the real edge). Entering MARKET there is the falling-knife
                # failure the build prompt names. Guard AT THE SOURCE: hold
                # the signal one bar for the knife to land — the edge wick
                # cluster then defines both entry and SL honestly.
                _l2o = float(_sg(df, "open", i)); _l2h = float(_sg(df, "high", i))
                _l2l = float(_sg(df, "low", i)); _l2c = _close_i
                _l2rng = max(_l2h - _l2l, 1e-9)
                _l2_body = _l2c - _l2o
                _l2_cpos = (_l2c - _l2l) / _l2rng
                _l2_knife = (
                    (direction == "LONG" and _l2_body <= 0
                     and abs(_l2_body) >= 0.8 * atr and _l2_cpos <= 0.25)
                    or (direction == "SHORT" and _l2_body >= 0
                        and _l2_body >= 0.8 * atr and _l2_cpos >= 0.75))
                # GRIND-FLUSH variant (Sep 22 audit — 08:45 lesson): a flush
                # need not be one expansion bar. Four modest bearish bars
                # closing at their lows (cumulative adverse body >= 1.1 ATR,
                # cpos <= 0.30) is the same falling knife at lower velocity —
                # the 08:45 MARKET entry bought the grind's tail 4 pts above
                # the flush low and paid the flush's final leg. Hold one bar
                # here too; the edge wick cluster then defines entry/SL.
                if not _l2_knife and i >= 4:
                    _l2_opp = 0.0
                    for _l2k in range(i - 3, i + 1):
                        _l2o_k = float(_sg(df, "open", _l2k))
                        _l2c_k = float(_sg(df, "close", _l2k))
                        if direction == "LONG" and _l2c_k < _l2o_k:
                            _l2_opp += _l2o_k - _l2c_k
                        elif direction == "SHORT" and _l2c_k > _l2o_k:
                            _l2_opp += _l2c_k - _l2o_k
                    _l2_grind = (
                        (direction == "LONG" and _l2_cpos <= 0.30 and _l2_opp >= 1.1 * atr)
                        or (direction == "SHORT" and _l2_cpos >= 0.70 and _l2_opp >= 1.1 * atr))
                    if _l2_grind:
                        _l2_knife = True
                # A CRT sweep is ALLOWED to print an expansion candle in
                # the sweep direction: that candle is the liquidity grab.
                # What makes it a trade is the CLOSE returning inside the
                # swept boundary (failed breakout), not the candle colour.
                # Sep 24 07:00: SHORT CRT, bar closed 4284.43 below the
                # 4285.22 swept range high, next bar 4288.43 held under the
                # 4289.27 stop, then ran to 4263.  The generic knife guard
                # was reading the sweep leg as bullish continuation and
                # vetoing the exact setup CRT exists for.
                _crt_sweep_reject = False
                if str(trade.get("setup_path", "")) == "CRT_RANGE":
                    try:
                        # The CRT builders do not always stamp these onto the
                        # trade (Sep 24 07:00 shipped only entry/SL/TP), while
                        # the context frame carries them.  Read the trade first,
                        # then the same closed bar, so the sweep-reject
                        # exemption is not silently dead for want of metadata.
                        def _crt_f(name):
                            v = float(trade.get(name, np.nan))
                            if (not np.isfinite(v)) and name in df.columns:
                                v = float(df[name].iloc[i])
                            return v
                        _cr_hi = _crt_f("crt_range_hi")
                        _cr_lo = _crt_f("crt_range_lo")
                        _cr_ext = _crt_f("crt_sweep_extreme")
                        if direction == "SHORT" and np.isfinite(_cr_hi):
                            _crt_sweep_reject = (
                                _close_i <= _cr_hi + 1e-9
                                and np.isfinite(_cr_ext) and _cr_ext >= _cr_hi)
                        elif direction == "LONG" and np.isfinite(_cr_lo):
                            _crt_sweep_reject = (
                                _close_i >= _cr_lo - 1e-9
                                and np.isfinite(_cr_ext) and _cr_ext <= _cr_lo)
                    except Exception:
                        _crt_sweep_reject = False
                if _l2_knife and not _crt_sweep_reject:
                    return None
                _ra_ext = (float(np.min(df["low"].iloc[max(0, i - 2):i + 1]))
                           if direction == "LONG"
                           else float(np.max(df["high"].iloc[max(0, i - 2):i + 1])))
                _ra_bounce = ((_close_i - _ra_ext) if direction == "LONG"
                              else (_ra_ext - _close_i))
                if 0.6 * atr < _ra_bounce <= 2.0 * atr:
                    _ra_buf = float(np.clip(0.18 * atr, 0.5, 6.0))
                    _ra_sl = (_ra_ext - _ra_buf if direction == "LONG"
                              else _ra_ext + _ra_buf)
                    # never WIDEN the stop vs the original structural SL —
                    # UNLESS the original is broken (wrong side of price).
                    # Preserving a broken stop keeps the trade dead (Sep 23
                    # 03:15 lesson: original SL 4345.10 ABOVE the LONG entry
                    # survived the guard, the sides-check failed, and the
                    # reclaim-close entry — the day's 22.8R benchmark bounce
                    # — was lost to a never-filled wick limit instead).
                    _ra_sl_ok = ((direction == "LONG" and sl < _close_i) or
                                 (direction == "SHORT" and sl > _close_i))
                    if _ra_sl_ok:
                        _ra_sl = (max(_ra_sl, sl) if direction == "LONG"
                                  else min(_ra_sl, sl))
                    # opposing liquidity target: the leg's far extreme (96-bar
                    # / PD high-low), never RR-fantasy — it is where the leg
                    # is statistically headed (calibration: 20-120 pt runs).
                    _ra_tp = tp
                    try:
                        if direction == "LONG":
                            _ra_opp = float(np.max(df["high"].iloc[max(0, i - 95):i + 1]))
                            if "pdh" in df.columns and not pd.isna(_sg(df, "pdh", i)):
                                _ra_opp = max(_ra_opp, float(_sg(df, "pdh", i)))
                        else:
                            _ra_opp = float(np.min(df["low"].iloc[max(0, i - 95):i + 1]))
                            if "pdl" in df.columns and not pd.isna(_sg(df, "pdl", i)):
                                _ra_opp = min(_ra_opp, float(_sg(df, "pdl", i)))
                        _ra_risk0 = abs(_close_i - _ra_sl)
                        if (_ra_risk0 > 1e-9 and
                                abs(_ra_opp - _close_i) / _ra_risk0 >= 3.0):
                            _ra_tp = _ra_opp   # target the leg's opposing liquidity
                    except Exception:
                        pass
                    # wick-body limit anchor: next reaction wick forms at the
                    # BODY level, not the wick tip — cap at the 50% retrace of
                    # the bounce so a normal pullback actually fills it.
                    _ra_anch = (_ra_ext + 0.20 * atr
                                if direction == "LONG" else _ra_ext - 0.20 * atr)
                    _ra_anch = (max(_ra_anch, _close_i - 0.5 * _ra_bounce)
                                if direction == "LONG"
                                else min(_ra_anch, _close_i + 0.5 * _ra_bounce))
                    _ra_in_band2 = (
                        (direction == "LONG" and _ra_anch >= _close_i - 5.0) or
                        (direction == "SHORT" and _ra_anch <= _close_i + 5.0))
                    if _ra_in_band2:
                        # Anchor within the relay's MARKET band: the executable
                        # reality is MARKET at the live close. Ship THAT
                        # honestly (entry = close) with the upgraded structural
                        # SL (beyond the fresh wick) and the leg-target TP.
                        _ra_ep = _close_i
                    else:
                        _ra_ep = _ra_anch   # patient LIMIT at the wick body
                    _ra_risk = abs(_ra_ep - _ra_sl)
                    _ra_rr = (abs(_ra_tp - _ra_ep) / _ra_risk
                              if _ra_risk > 1e-9 else 0.0)
                    _ra_sides = (
                        (direction == "LONG" and _ra_sl < _ra_ep < _ra_tp) or
                        (direction == "SHORT" and _ra_tp < _ra_ep < _ra_sl))
                    if (_ra_sides and _ra_rr >= 2.0
                            and _ra_risk >= 0.4 * atr):
                        ep, sl, tp = _ra_ep, _ra_sl, _ra_tp
                        trade["entry_price"] = round(ep, 2)
                        trade["stop_loss"] = round(sl, 2)
                        trade["take_profit"] = round(tp, 2)
                        if trade.get("tp_fill_wait") is not None:
                            try:
                                trade["tp_fill_wait"] = float(tp)
                            except Exception:
                                pass
                        trade["honesty_note"] = (
                            "RECLAIM_ANCHOR_MARKET" if _ra_in_band2
                            else "RECLAIM_ANCHOR_LIMIT")
        except Exception:
            pass
        # A trade built from a mapped level already has its stop, target and
        # 1.6R bank locked.  The legacy post-hoc refinements below were the
        # layers that moved the entry without the stop and re-extended the
        # target to 2-6R; they must not rewrite a level-locked plan.
        _level_locked = bool(trade.get("_level_locked")
                             or trade.get("_geom_pass"))
        # ── TP-LEG-EXTEND (5R instinct, spec s.16/28: opposing liquidity) ──
        # Calibration: legs run 20-120 pts (3-17R). A TP at the NEAREST zone
        # (< 2.5R) sells the leg short. When the opposing 96-bar/PD extreme
        # offers >= 3R from the CURRENT entry, extend the target there —
        # structural (where liquidity rests), not RR-manufactured. Only
        # extends; never touches SL; never shrinks a target.
        try:
            _tl_risk = abs(ep - sl)
            _tl_tp_d = ((tp - ep) if direction == "LONG" else (ep - tp))
            if (_tl_risk > 1e-9 and _tl_tp_d < 2.5 * _tl_risk
                    and not _level_locked
                    and np.isfinite(_close_i) and not _is_break_retest):
                # TURN-EVIDENCE GATE (Sep 21, L3 forensics): the extension
                # premise — "legs run 3-17R after the reclaim" — was
                # calibrated on setups WITH turn evidence (sweep+MSS). L3:
                # a fade whose shared state read reversal_trigger=0.0 got
                # its TP extended to 6R; MFE ~2.6R then honest invalidation
                # = full -1R instead of the base structural target paying
                # first. Extension now requires the shared state to show
                # turn evidence FOR the trade's direction (memoized read:
                # no recomputation cost). The trade itself is untouched —
                # geometry refinement, not a filter.
                _tl_rev_ok = False
                try:
                    from .turning_point import read_turning_point as _tl_rtp
                    _tl_state = _tl_rtp(df, i)
                    _tl_ev = (_tl_state.get("evidence") or {}).get(
                        "reversal_trigger") or {}
                    _tl_rev = float(_tl_ev.get("value", 0.0))
                    _tl_state_dir = str(_tl_state.get("direction", ""))
                    _tl_rev_ok = (_tl_state_dir == direction
                                  and _tl_rev >= 0.5)
                except Exception:
                    _tl_rev_ok = True  # state unavailable: keep prior behavior
                if not _tl_rev_ok:
                    raise StopIteration  # skip extension cleanly
                # REACHABLE LIQUIDITY TARGET (Sep 18 reg9 forensics): the
                # 96-bar/PD extreme can sit 6-10 ATR away — a fantasy the
                # leg never reaches (RANGE_FILL 4369.60: MFE 24.7 then -1R
                # full reversal; the reachable swing 5 ATR in paid 2.5R).
                # Target the NEAREST OPPOSING 15M SWING (pivot high/low) that
                # pays >= 3R; fall back to the full extreme only when no
                # swing in between clears 3R. Where the leg realistically
                # stops = the last opposing pivot BEFORE the far extreme.
                _tl_hi = df["high"].to_numpy(float)
                _tl_lo = df["low"].to_numpy(float)
                _tl_swings = []
                # Only swings whose right-side confirmation bars are already
                # closed at decision time.  The previous scan ran to i+48 and
                # used k+2, i.e. it chose targets from future candles.
                for _k in range(max(2, i - 95), i - 1):
                    if _k + 2 > i:
                        continue
                    if direction == "LONG":
                        if (_tl_hi[_k] >= _tl_hi[_k - 1]
                                and _tl_hi[_k] >= _tl_hi[_k + 1]
                                and _tl_hi[_k] >= _tl_hi[_k - 2]
                                and _tl_hi[_k] >= _tl_hi[_k + 2]):
                            _tl_swings.append(float(_tl_hi[_k]))
                    else:
                        if (_tl_lo[_k] <= _tl_lo[_k - 1]
                                and _tl_lo[_k] <= _tl_lo[_k + 1]
                                and _tl_lo[_k] <= _tl_lo[_k + 2]
                                and _tl_lo[_k] <= _tl_lo[_k - 2]):
                            _tl_swings.append(float(_tl_lo[_k]))
                # opposing-extreme fallback (as before)
                if direction == "LONG":
                    _tl_opp = float(np.max(_tl_hi[max(0, i - 95):i + 1]))
                    if "pdh" in df.columns and not pd.isna(_sg(df, "pdh", i)):
                        _tl_opp = max(_tl_opp, float(_sg(df, "pdh", i)))
                else:
                    _tl_opp = float(np.min(_tl_lo[max(0, i - 95):i + 1]))
                    if "pdl" in df.columns and not pd.isna(_sg(df, "pdl", i)):
                        _tl_opp = min(_tl_opp, float(_sg(df, "pdl", i)))
                # nearest swing BETWEEN tp and the far extreme that pays >=3R
                _tl_cands = []
                for _sv in _tl_swings:
                    _sv_rr = abs(_sv - ep) / _tl_risk
                    _beyond = (_sv > tp if direction == "LONG" else _sv < tp)
                    if _beyond and _sv_rr >= 3.0:
                        _tl_cands.append(_sv)
                if _tl_cands:
                    _tl_opp = (min(_tl_cands) if direction == "LONG"
                               else max(_tl_cands))
                _tl_rr = (abs(_tl_opp - ep) / _tl_risk if _tl_risk > 1e-9 else 0.0)
                _tl_sides = ((direction == "LONG" and _tl_opp > tp) or
                             (direction == "SHORT" and _tl_opp < tp))
                # A 3R+ "leg extension" is what donated winners back: MFE
                # 1.5-2.5R then a full reversal to the stop.  A signal
                # generator has no partial management, so the target must stay
                # inside the reachable 1.6R bank.  Only a level that IMPROVES
                # the target while still paying <=1.6R is allowed.
                if _tl_sides and 1.20 <= _tl_rr <= 1.60:
                    tp = _tl_opp
                    trade["take_profit"] = round(tp, 2)
                    if trade.get("tp_fill_wait") is not None:
                        try:
                            trade["tp_fill_wait"] = float(tp)
                        except Exception:
                            pass
                    trade["honesty_note"] = ((trade.get("honesty_note", "") +
                                              " TP_LEG_EXTEND").strip())
        except Exception:
            pass
        # ── REACHABLE-TP CAP (Sep 18 reg10 forensics) ──────────────────────
        # Range geometry can ship boundary TPs 6-10+ ATR away (RANGE_FILL
        # 4369.60: risk 10.6, TP ~300 pts = 28R; MFE 24.7 then full -1R
        # reversal — the reward leg EXISTS but the target is fantasy).
        # Spec s.16: a target beyond major opposing structure is not a
        # target. Cap TP distance at 6 ATR (a full session leg — still
        # wide, still structural). This SHORTENS fantasy targets only —
        # the anti-cheat direction. If the capped RR < 2.0 the trade dies
        # at the final gate honestly instead of shipping an unreachable one.
        try:
            _rc_d = ((tp - ep) if direction == "LONG" else (ep - tp))
            _rc_cap = 6.0 * atr
            if np.isfinite(atr) and atr > 0 and _rc_d > _rc_cap:
                tp = (ep + _rc_cap if direction == "LONG"
                      else ep - _rc_cap)
                trade["take_profit"] = round(tp, 2)
                if trade.get("tp_fill_wait") is not None:
                    try:
                        trade["tp_fill_wait"] = float(tp)
                    except Exception:
                        pass
                trade["honesty_note"] = ((trade.get("honesty_note", "") +
                                          " TP_REACH_CAP").strip())
        except Exception:
            pass
        # ── TP-LADDER-EXTEND-2R (Oct 1, Mechanism E-B; user 2R directive) ──
        # A structural target pays what the CHART's rungs pay, not the nearest
        # micro-zone. When the shipped TP pays < 2R and a STRUCTURAL rung —
        # a 2-bar swing fractal in the trade's favor, or the session extreme
        # — sits farther out (still within the 6-ATR reachability cap just
        # applied) and pays >= 2R, extend the TP to the NEAREST such rung.
        # Never touches SL, never shortens a target, never fires on trades
        # already paying >= 2R. Offline verdict (probe_ladder_tp.py, all 22
        # v30 fills): touches exactly ONE trade (sep28 CRT 268: 1.08R zone tp
        # -> 2.17R swing rung, +4.15 -> +8.30); every winner keeps its exact
        # target; scale-out variants were tested and REJECTED (they destroyed
        # winners — ladder behavior belongs in the staircase re-entry model
        # as separate trades, not partial exits).
        try:
            _lb_risk = abs(ep - sl)
            _lb_tpd = (tp - ep) if direction == "LONG" else (ep - tp)
            if (_lb_risk > 1e-9 and np.isfinite(_close_i)
                    and not _level_locked
                    and direction in ("LONG", "SHORT")
                    and _lb_tpd < 1.60 * _lb_risk):
                _lb_hi = df["high"].to_numpy(float)
                _lb_lo = df["low"].to_numpy(float)
                _lb_cap_d = 6.0 * atr
                _lb_cands = []  # (rr, price)
                for _k in range(max(2, i - 96), i):
                    if _k + 1 >= len(df):
                        break
                    if direction == "LONG":
                        if (_lb_hi[_k] >= _lb_hi[_k - 1]
                                and _lb_hi[_k] >= _lb_hi[_k + 1]):
                            _d = _lb_hi[_k] - ep
                            if (0.5 * _lb_risk < _d <= _lb_cap_d
                                    and 1.20 <= _d / _lb_risk <= 1.60):
                                _lb_cands.append((_d / _lb_risk, float(_lb_hi[_k])))
                    else:
                        if (_lb_lo[_k] <= _lb_lo[_k - 1]
                                and _lb_lo[_k] <= _lb_lo[_k + 1]):
                            _d = ep - _lb_lo[_k]
                            if (0.5 * _lb_risk < _d <= _lb_cap_d
                                    and 1.20 <= _d / _lb_risk <= 1.60):
                                _lb_cands.append((_d / _lb_risk, float(_lb_lo[_k])))
                # session extreme as a rung (same candidate set the probe used)
                _fe_d0 = i
                try:
                    _dt_i = _sg(df, "datetime", i)
                    while _fe_d0 > 0:
                        if pd.Timestamp(_sg(df, "datetime", _fe_d0 - 1)).date() \
                                != pd.Timestamp(_dt_i).date():
                            break
                        _fe_d0 -= 1
                except Exception:
                    _fe_d0 = max(0, i - 96)
                if i > _fe_d0:
                    if direction == "LONG":
                        _sx = float(np.max(_lb_hi[_fe_d0:i + 1]))
                        _sd = _sx - ep
                        if (0.5 * _lb_risk < _sd <= _lb_cap_d
                                and 1.20 <= _sd / _lb_risk <= 1.60):
                            _lb_cands.append((_sd / _lb_risk, _sx))
                    else:
                        _sx = float(np.min(_lb_lo[_fe_d0:i + 1]))
                        _sd = ep - _sx
                        if (0.5 * _lb_risk < _sd <= _lb_cap_d
                                and 1.20 <= _sd / _lb_risk <= 1.60):
                            _lb_cands.append((_sd / _lb_risk, _sx))
                if _lb_cands:
                    _lb_cands.sort()
                    _lb_rr, _lb_px = _lb_cands[0]
                    _lb_beyond = (_lb_px > tp if direction == "LONG"
                                  else _lb_px < tp)
                    if _lb_beyond:
                        tp = _lb_px
                        trade["take_profit"] = round(tp, 2)
                        if trade.get("tp_fill_wait") is not None:
                            try:
                                trade["tp_fill_wait"] = float(tp)
                            except Exception:
                                pass
                        trade["structural_rr"] = round(
                            abs(tp - ep) / _lb_risk, 3)
                        trade["honesty_note"] = ((trade.get("honesty_note", "") +
                                                  " TP_LADDER_2R").strip())
                        if memory is not None:
                            try:
                                memory.log_defect(
                                    f"TP-LADDER-2R: {trade.get('setup_path', '?')} "
                                    f"{direction} tp "
                                    f"extended to structural rung {tp:.2f} "
                                    f"({_lb_rr:.2f}R) within reach cap",
                                    {"bar": i})
                            except Exception:
                                pass
        except Exception:
            pass
        # ── PULLBACK-FIRST ENTRIES (user directive, Sep 20) ───────────────
        # "It is ALWAYS a better plan to enter with a limit at the pullback
        # with a tighter SL that doesn't easily get touched, than with a
        # wider SL." The paths enter MARKET at close right after the break —
        # the normal retest of the broken level then stops them out at full
        # ATR risk (Sep 18 forensics: 4 of 8 losses = bar-1-to-bar-7 stops).
        # When a CONFIRMED break happened within the last 3 bars (close
        # beyond the prior opposite 5-bar extreme — same discipline the
        # sweep layer trusts) and price is <= 2.5 ATR into the move, rest a
        # LIMIT at the BREAK EDGE (max/min body of the last 3 bars) with SL
        # beyond the MOVE ORIGIN wick. The retest fills it; the origin stop
        # survives the normal pullback because it sits where the thesis is
        # ACTUALLY wrong, not where noise retraces to. Geometry only.
        try:
            _pb_close_ok = (
                not _resting_order
                and ((direction == "LONG" and (_close_i - 0.01) <= ep <= _close_i + 5.0) or
                     (direction == "SHORT" and (_close_i - 5.0) <= ep <= _close_i + 0.01)))
            if (_pb_close_ok and not _level_locked
                    and not _is_flag_reject and not _is_break_retest
                    and np.isfinite(_close_i) and i >= 10 and atr > 0):
                _c = df["close"].to_numpy(float)
                _h = df["high"].to_numpy(float)
                _l = df["low"].to_numpy(float)
                _o = df["open"].to_numpy(float)
                for _pb_d in range(0, 3):
                    _j = i - _pb_d
                    if _j < 8:
                        continue
                    _broke_up = _c[_j] > float(np.max(_h[max(0, _j - 5):_j]))
                    _broke_dn = _c[_j] < float(np.min(_l[max(0, _j - 5):_j]))
                    if not ((direction == "LONG" and _broke_up) or
                            (direction == "SHORT" and _broke_dn)):
                        continue
                    _run = abs(_close_i - _c[_j])
                    if _run > 2.5 * atr:
                        continue  # too extended for a reachable retest
                    _seg_o = _o[_pb_d:i + 1]  # the 3 break bars (idx i-2..i)
                    _seg_c = _c[_pb_d:i + 1]
                    if direction == "LONG":
                        _pb_ep = float(np.max(np.minimum(_seg_o, _seg_c)))
                        _orig = float(np.min(_l[max(0, i - 8):i + 1]))
                        if _pb_ep >= _close_i - 0.15 * atr or _pb_ep <= _orig:
                            continue
                    else:
                        _pb_ep = float(np.min(np.maximum(_seg_o, _seg_c)))
                        _orig = float(np.max(_h[max(0, i - 8):i + 1]))
                        if _pb_ep <= _close_i + 0.15 * atr or _pb_ep >= _orig:
                            continue
                    _pb_buf = float(np.clip(0.22 * atr, 0.6, 8.0))
                    _pb_sl = (_orig - _pb_buf if direction == "LONG"
                              else _orig + _pb_buf)
                    _pb_risk = abs(_pb_ep - _pb_sl)
                    _pb_tp_d = abs(tp - ep)          # original reward distance
                    _pb_tp = (_pb_ep + _pb_tp_d if direction == "LONG"
                              else _pb_ep - _pb_tp_d)
                    # keep any leg-extended TP if it is farther and valid
                    _pb_tp = (max(_pb_tp, tp) if direction == "LONG"
                              else min(_pb_tp, tp))
                    _pb_rr = (_pb_tp_d / _pb_risk if _pb_risk > 1e-9 else 0.0)
                    _pb_sides = (
                        (direction == "LONG" and _pb_sl < _pb_ep < _pb_tp) or
                        (direction == "SHORT" and _pb_tp < _pb_ep < _pb_sl))
                    if (_pb_sides and _pb_rr >= 2.0 and _pb_risk >= 0.4 * atr):
                        # MARKET-BAND HONESTY: if the anchor sits inside the
                        # relay's ±$5 band the executable reality is MARKET at
                        # the live close — quote THAT (with the origin SL and
                        # the TP distance preserved). Else a true LIMIT.
                        _pb_band = (
                            (direction == "LONG" and _pb_ep >= _close_i - 5.0) or
                            (direction == "SHORT" and _pb_ep <= _close_i + 5.0))
                        _pb_ship_ep = _close_i if _pb_band else _pb_ep
                        _pb_ship_tp_d = _pb_tp_d if not _pb_band else abs(tp - ep)
                        _pb_ship_tp = (_pb_ship_ep + _pb_ship_tp_d
                                       if direction == "LONG"
                                       else _pb_ship_ep - _pb_ship_tp_d)
                        _pb_ship_tp = (max(_pb_ship_tp, tp) if direction == "LONG"
                                       else min(_pb_ship_tp, tp))
                        _ship_risk = abs(_pb_ship_ep - _pb_sl)
                        _ship_rr = (abs(_pb_ship_tp - _pb_ship_ep) / _ship_risk
                                    if _ship_risk > 1e-9 else 0.0)
                        _ship_sides = (
                            (direction == "LONG" and _pb_sl < _pb_ship_ep < _pb_ship_tp) or
                            (direction == "SHORT" and _pb_ship_tp < _pb_ship_ep < _pb_sl))
                        if (_ship_sides and _ship_rr >= 2.0
                                and _ship_risk >= 0.4 * atr):
                            ep, sl, tp = _pb_ship_ep, _pb_sl, _pb_ship_tp
                            trade["entry_price"] = round(ep, 2)
                            trade["stop_loss"] = round(sl, 2)
                            trade["take_profit"] = round(tp, 2)
                            if trade.get("tp_fill_wait") is not None:
                                try:
                                    trade["tp_fill_wait"] = float(tp)
                                except Exception:
                                    pass
                            trade["honesty_note"] = (
                                "PULLBACK_MARKET" if _pb_band
                                else "PULLBACK_LIMIT")
                    break
        except Exception:
            pass
        # ── PULLBACK INSTINCT 2 (Sep 20 reg11 forensics) ──────────────────
        # Sep 18: 4 of 7 losses were MARKET-at-close chases into an extended
        # leg or a counter-momentum flush (MFE 16.8 / 24.7 / 9.5 then full
        # -1R). Block 1 only covers breaks <= 3 bars old; these legs had
        # ALREADY run. Two adaptive completions of the same trader plan:
        #   (a) last bar is a large expansion AGAINST the signal -> the entry
        #       is at the flush; re-anchor SL to the flush EXTREME + buffer
        #       (structural invalidation, spec s.14) — never wider than the
        #       current SL, risk floor 0.4 ATR (no hairline). Entry stays
        #       MARKET at the live close (honest).
        #   (b) close has extended >= 1 ATR from the 12-bar origin extreme
        #       -> the move already played out; rest a LIMIT at the 50%
        #       retrace of the leg with SL beyond the ORIGIN (the pullback
        #       fills where the thesis is still alive and survives the
        #       double-tap; adverse/risk < 1R by construction so the
        #       phantom-kill below never eats it).
        try:
            _pb_note = str(trade.get("honesty_note") or "")
            _pb_done = ("PULLBACK" in _pb_note or "FLUSH_SL" in _pb_note)
            _pb_close_ok2 = (
                not _resting_order
                and ((direction == "LONG" and (_close_i - 0.01) <= ep <= _close_i + 5.0) or
                     (direction == "SHORT" and (_close_i - 5.0) <= ep <= _close_i + 0.01)))
            if (not _pb_done and not _level_locked
                    and not _is_flag_reject and not _is_break_retest
                    and _pb_close_ok2 and np.isfinite(_close_i)
                    and i >= 12 and atr > 0):
                _c2 = df["close"].to_numpy(float)
                _h2 = df["high"].to_numpy(float)
                _l2 = df["low"].to_numpy(float)
                _o2 = df["open"].to_numpy(float)
                _buf2 = float(np.clip(0.22 * atr, 0.6, 8.0))
                _cand = None  # (limit_ep, sl) — None = MARKET with flush SL
                # (a) counter-momentum expansion bar -> structural flush SL
                _lb_o, _lb_c = float(_o2[i]), float(_c2[i])
                if abs(_lb_c - _lb_o) >= 0.8 * atr:
                    if direction == "LONG" and _lb_c < _lb_o:
                        _flush_sl = _l2[i] - _buf2
                        if _flush_sl < _close_i and abs(_close_i - _flush_sl) <= abs(_close_i - sl) \
                                and abs(_close_i - _flush_sl) >= 0.4 * atr:
                            sl = round(_flush_sl, 2)
                            trade["stop_loss"] = sl
                            trade["honesty_note"] = "FLUSH_SL"
                    elif direction == "SHORT" and _lb_c > _lb_o:
                        _flush_sl = _h2[i] + _buf2
                        if _flush_sl > _close_i and abs(_flush_sl - _close_i) <= abs(sl - _close_i) \
                                and abs(_flush_sl - _close_i) >= 0.4 * atr:
                            sl = round(_flush_sl, 2)
                            trade["stop_loss"] = sl
                            trade["honesty_note"] = "FLUSH_SL"
                # (b) extended leg -> 50% retrace LIMIT at the origin
                if trade.get("honesty_note") is None:
                    if direction == "LONG":
                        _orig2 = float(np.min(_l2[max(0, i - 12):i + 1]))
                        _ext2 = _close_i - _orig2
                        if _ext2 >= 1.0 * atr:
                            _ep2 = _orig2 + 0.5 * _ext2
                            _sl2 = _orig2 - _buf2
                            _reach2 = _close_i - _ep2
                            if 0.15 * atr <= _reach2 <= 2.5 * atr:
                                _cand = (_ep2, _sl2)
                    else:
                        _orig2 = float(np.max(_h2[max(0, i - 12):i + 1]))
                        _ext2 = _orig2 - _close_i
                        if _ext2 >= 1.0 * atr:
                            _ep2 = _orig2 - 0.5 * _ext2
                            _sl2 = _orig2 + _buf2
                            _reach2 = _ep2 - _close_i
                            if 0.15 * atr <= _reach2 <= 2.5 * atr:
                                _cand = (_ep2, _sl2)
                if _cand is not None:
                    _ep2, _sl2 = _cand
                    _tpd2 = abs(tp - ep)
                    if _tpd2 > 0.25 * atr:
                        _tp2 = (_ep2 + _tpd2 if direction == "LONG"
                                else _ep2 - _tpd2)
                        _risk2 = abs(_ep2 - _sl2)
                        _sides2 = (
                            (direction == "LONG" and _sl2 < _ep2 < _tp2) or
                            (direction == "SHORT" and _tp2 < _ep2 < _sl2))
                        if (_sides2 and _risk2 >= 0.4 * atr
                                and _tpd2 / _risk2 >= 2.0):
                            # MARKET-BAND HONESTY (same as block 1)
                            _band2 = (
                                (direction == "LONG" and _ep2 >= _close_i - 5.0) or
                                (direction == "SHORT" and _ep2 <= _close_i + 5.0))
                            _ship_ep = _close_i if _band2 else _ep2
                            _ship_sl = _sl2
                            _ship_tpd = _tpd2
                            _ship_tp = (_ship_ep + _ship_tpd
                                        if direction == "LONG"
                                        else _ship_ep - _ship_tpd)
                            _ship_risk = abs(_ship_ep - _ship_sl)
                            _ship_sides = (
                                (direction == "LONG"
                                 and _ship_sl < _ship_ep < _ship_tp) or
                                (direction == "SHORT"
                                 and _ship_tp < _ship_ep < _ship_sl))
                            _ship_rr = (abs(_ship_tp - _ship_ep) / _ship_risk
                                        if _ship_risk > 1e-9 else 0.0)
                            if (_ship_sides and _ship_rr >= 2.0
                                    and _ship_risk >= 0.4 * atr):
                                ep, sl, tp = _ship_ep, _ship_sl, _ship_tp
                                trade["entry_price"] = round(ep, 2)
                                trade["stop_loss"] = round(sl, 2)
                                trade["take_profit"] = round(tp, 2)
                                if trade.get("tp_fill_wait") is not None:
                                    try:
                                        trade["tp_fill_wait"] = float(tp)
                                    except Exception:
                                        pass
                                trade["honesty_note"] = (
                                    "PULLBACK_MARKET" if _band2
                                    else "PULLBACK_LIMIT")
        except Exception:
            pass
        # ── PHANTOM-LIMIT KILL (Sep 15 reg forensics, honesty red line) ────
        # A LIMIT the live market has ALREADY LEFT FAR BEHIND is a phantom:
        # its TP may already be consumed or its location abandoned (>= 2R
        # adverse) — exactly what the relay's opportunity-aware sweeper
        # cancels in production (TP_CONSUMED / LOCATION_ABANDONED). Bar 220
        # Sep 15: SHORT limit staged at 4296.90 with live price 4286.70 —
        # 3.7R adverse, TP 4288.10 already paid out. Simulating that as a
        # 27-bar-later fill manufactured a trade nobody would ever get.
        # Root-cause fix: reject at the source; the market already moved on.
        # POLARITY FIX (Sep 23, Sep 17 bar 249): "TP consumed" means the live
        # price has ALREADY reached the TP without touching the entry — for a
        # LONG that is close >= tp, for a SHORT close <= tp. The previous
        # condition was inverted (it fired while the TP was still AHEAD,
        # killing honest deep-pullback limits and waving through consumed
        # ones). Now byte-for-byte the same rule run_parity.py and the
        # production sweeper apply.
        try:
            _ph_close = float(_sg(df, "close", i)) if 0 <= i < len(df) else np.nan
            # ── FRESH-EXTREME RESCUE (Sep 23, 03:30 lesson) ────────────────
            # A path that staged a deep-wick LIMIT against a STALE sweep
            # extreme ships broken geometry: at 03:30 the CRT row still held
            # the origin-bar wick (4340.10) while the true flush low two bars
            # later was 4335.01 — the staged LONG had its SL ABOVE its entry.
            # Rather than phantom-killing a genuinely good location, re-anchor
            # to the FRESH extreme: entry = wick body (extreme + 0.20 ATR,
            # capped at the 50% retrace so a normal pullback fills), SL just
            # beyond the fresh extreme. Only fires when the staged triple is
            # actually BROKEN (SL on the wrong side of entry) — healthy
            # trades are never touched.
            if (np.isfinite(_ph_close) and direction in ("LONG", "SHORT")
                    and 0 <= i < len(df)):
                _fx_sl_ok = ((direction == "LONG" and sl < ep)
                             or (direction == "SHORT" and sl > ep))
                if not _fx_sl_ok:
                    _fx_ext = (float(np.min(df["low"].iloc[max(0, i - 2):i + 1]))
                               if direction == "LONG"
                               else float(np.max(df["high"].iloc[max(0, i - 2):i + 1])))
                    # VOLATILITY-AWARE buffer (Sep 23, 03:15 lesson): the
                    # fixed 0.18-ATR hairline left risk at 0.38 ATR (wick-body
                    # anchor 0.20 + buffer 0.18) — under the gate's own 0.4-ATR
                    # floor, so the rescue silently failed by 0.18 pts. Use
                    # the same vol-aware primitive the re-anchor block uses.
                    try:
                        from .av_sweep import (_vol_state as _fx_vs,
                                               _vol_aware_sl_buffer as _fx_vb)
                        _fx_fast, _fx_slow, _fx_exp = _fx_vs(df, i)
                        _fx_buf = _fx_vb(atr, _fx_fast, _fx_exp)
                    except Exception:
                        _fx_buf = float(np.clip(0.30 * atr, 0.8, 8.0))
                    _fx_sl = (_fx_ext - _fx_buf if direction == "LONG"
                              else _fx_ext + _fx_buf)
                    _fx_anch = (_fx_ext + 0.20 * atr if direction == "LONG"
                                else _fx_ext - 0.20 * atr)
                    _fx_bounce = ((_ph_close - _fx_ext) if direction == "LONG"
                                  else (_fx_ext - _ph_close))
                    _fx_anch = (min(_fx_anch, _ph_close - 0.5 * _fx_bounce)
                                if direction == "LONG"
                                else max(_fx_anch, _ph_close + 0.5 * _fx_bounce))
                    _fx_tpd = abs(tp - ep)
                    _fx_tp = (_fx_anch + _fx_tpd if direction == "LONG"
                              else _fx_anch - _fx_tpd)
                    _fx_risk = abs(_fx_anch - _fx_sl)
                    _fx_rr = (_fx_tpd / _fx_risk
                              if _fx_risk > 1e-9 else 0.0)
                    _fx_sides = ((direction == "LONG" and _fx_sl < _fx_anch < _fx_tp)
                                 or (direction == "SHORT"
                                     and _fx_tp < _fx_anch < _fx_sl))
                    if _fx_sides and _fx_rr >= 2.0 and _fx_risk >= 0.4 * atr:
                        ep, sl, tp = _fx_anch, _fx_sl, _fx_tp
                        trade["entry_price"] = round(ep, 2)
                        trade["stop_loss"] = round(sl, 2)
                        trade["take_profit"] = round(tp, 2)
                        if trade.get("tp_fill_wait") is not None:
                            try:
                                trade["tp_fill_wait"] = float(tp)
                            except Exception:
                                pass
                        trade["honesty_note"] = "FRESH_EXTREME_RESCUE"
            _ph_is_limit = (
                (direction == "LONG" and ep < _ph_close - 5.0) or
                (direction == "SHORT" and ep > _ph_close + 5.0))
            if _ph_is_limit and np.isfinite(_ph_close):
                _ph_risk = abs(ep - sl) or 1.0
                _ph_adverse = ((ep - _ph_close) if direction == "SHORT"
                               else (_ph_close - ep))
                _ph_tp_gone = ((_ph_close <= tp) if direction == "SHORT"
                               else (_ph_close >= tp))
                # NEARER-SHELF RE-ANCHOR (Sep 22 16:15 forensics): before
                # abandoning the quote, check whether the tape offers a
                # nearer TESTED shelf between the live close and the far
                # quote.  Sep 22 16:15: a CRT LONG quoted 4316.28, 9.8 pts
                # under a close of 4326.10, was LOCATION_ABANDONED -- but
                # the 16:00 flush low 4322.83 (the double-bottom the tape
                # had just tested) was a valid nearer shelf, and the bounce
                # off it paid the 4342 zone at 16:45.  A trader does not
                # abandon a direction whose shelf is right there; he moves
                # the order to the shelf the tape just respected, with the
                # stop carried by the SAME delta (rigid pair) and the
                # reward preserved.
                if not _ph_tp_gone and _ph_adverse >= 2.0 * _ph_risk:
                    try:
                        # The shelf the tape JUST tested: the reaction
                        # extreme of the last 2 completed bars (the flush
                        # low that held for a LONG), not the window's
                        # highest low which can sit beyond the close.
                        _ph_lo = max(0, i - 2)
                        _ph_shelf = (
                            float(np.min(df["low"].iloc[_ph_lo:i]))
                            if direction == "LONG"
                            else float(np.max(df["high"].iloc[_ph_lo:i])))
                        _ph_valid = (
                            (_ph_close - 0.05 * atr) > _ph_shelf > ep
                            if direction == "LONG"
                            else (_ph_close + 0.05 * atr) < _ph_shelf < ep)
                        if _ph_valid:
                            _ph_delta = _ph_shelf - ep
                            _ph_sl2 = sl + _ph_delta
                            _ph_rr = (abs(tp - _ph_shelf)
                                      / max(abs(_ph_shelf - _ph_sl2), 1e-9))
                            _ph_ok = ((direction == "LONG"
                                       and _ph_sl2 < _ph_shelf < tp)
                                      or (direction == "SHORT"
                                          and tp < _ph_shelf < _ph_sl2))
                            if _ph_ok and _ph_rr >= 1.2:
                                trade["entry_price"] = round(_ph_shelf, 2)
                                trade["stop_loss"] = round(_ph_sl2, 2)
                                ep = _ph_shelf
                                _ph_adverse = ((ep - _ph_close)
                                               if direction == "SHORT"
                                               else (_ph_close - ep))
                                _ph_is_limit = (
                                    (direction == "LONG"
                                     and ep < _ph_close - 5.0) or
                                    (direction == "SHORT"
                                     and ep > _ph_close + 5.0))
                                if memory is not None:
                                    try:
                                        memory.log_defect(
                                            "NEARER-SHELF re-anchor: "
                                            f"{trade.get('setup_path', '?')} "
                                            f"{direction} {ep:.2f} "
                                            f"SL {trade.get('stop_loss'):.2f} "
                                            f"({trade.get('honesty_note', '') or 'shelf'}), "
                                            "far quote abandoned in favour "
                                            "of the tested shelf",
                                            {"bar": i})
                                    except Exception:
                                        pass
                    except Exception:
                        pass
                if _ph_tp_gone or _ph_adverse >= 2.0 * _ph_risk:
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"PHANTOM-LIMIT rejected {trade.get('setup_path', '?')} "
                                f"{direction} ep={ep:.2f} live={_ph_close:.2f} "
                                f"adverse={_ph_adverse:.2f} ({_ph_adverse/_ph_risk:.1f}R) "
                                f"tp={tp:.2f} "
                                f"({'TP_CONSUMED' if _ph_tp_gone else 'LOCATION_ABANDONED'})",
                                {"bar": i})
                        except Exception:
                            pass
                    return None
        except Exception:
            pass
        risk = abs(ep - sl)
        reward = abs(tp - ep)
        # ── STRUCTURAL CLUSTER LOOK-LEFT (Sep 23, #248) — AV ships only ────
        # A/V stops are built from the sweep zone; the zone can sit INSIDE
        # an older multi-touch wick cluster just beyond it (Sep 18 14:00:
        # AV LONG SL 4343.98 vs the 09-17 23:00-23:15 double-bottom
        # 4341.2-4342.7 — stop-hunted exactly there, then +45 pts without
        # us). CRT/RANGE_FILL geometry already look left in their builder.
        try:
            if str(trade.get("setup_path", "")) == "AV_SWEEP":
                if direction == "LONG":
                    _cl_bands = (ep - 1.6 * risk, ep - 0.4 * atr)
                    _cl_touch = [float(_sg(df, "low", j))
                                 for j in range(max(0, i - 144), i + 1)
                                 if _cl_bands[0] - 2.0 <= float(_sg(df, "low", j))
                                 <= _cl_bands[1] + 2.0]
                    if len(_cl_touch) >= 2:
                        _cl_deep = max(min(_cl_touch), _cl_bands[0])
                        if sl > _cl_deep + 0.15 * atr:
                            sl = _cl_deep - max(0.15 * atr, 0.10)
                            trade["stop_loss"] = round(sl, 2)
                elif direction == "SHORT":
                    _cl_bands = (ep + 0.4 * atr, ep + 1.6 * risk)
                    _cl_touch = [float(_sg(df, "high", j))
                                 for j in range(max(0, i - 144), i + 1)
                                 if _cl_bands[0] - 2.0 <= float(_sg(df, "high", j))
                                 <= _cl_bands[1] + 2.0]
                    if len(_cl_touch) >= 2:
                        _cl_high = min(max(_cl_touch), _cl_bands[1])
                        if sl < _cl_high - 0.15 * atr:
                            sl = _cl_high + max(0.15 * atr, 0.10)
                            trade["stop_loss"] = round(sl, 2)
                risk = abs(ep - sl)
                reward = abs(tp - ep)
        except Exception:
            pass
        # ── ZONE-SIDE FADE DISCIPLINE (ChoCH diagram rule, Sep 30) ──────────
        # A counter-trend fade must not ORIGINATE inside/at the leg-origin
        # zone opposing it (selling inside demand / buying inside supply =
        # the stop-chase side of the level). Offline-validated on the FULL
        # v17 ledger at counter-trend scope ONLY: culls 4311.85 −5.12,
        # 4365.79 −10.90, 4356.64 −6.72 and the luck-box 4345.25 +0.74 —
        # zero real winners touched (net +22.00). UNIVERSAL scope was also
        # tested and REJECTED: sep28's momentum riders and sep18's +34.01
        # sit inside origin zones by anatomy — that is where with-trend
        # entries are SUPPOSED to live (BOS = continuation fuel; joins are
        # governed by their own staircase/hammer gates, not this rule).
        # The diagram's retest-of-broken-zone fade is explicitly exempt:
        # that is the ONE sanctioned way to fade into a zone — the leg
        # already died (VALID_CHOCH), the broken origin is the entry.
        try:
            _zt = str(trade.get("setup_path", ""))
            _mm = "RANGE"
            if "mkt_mode" in df.columns:
                try:
                    _mm = str(_sg(df, "mkt_mode", i))
                except Exception:
                    _mm = "RANGE"
            _with_trend = _is_with_trend_join(trade, df, i, direction)
            # ── A FADE REQUIRES A TREND (v46, regime-read correctness) ────
            # This discipline is named for a COUNTER-TREND fade, so it may
            # only fire when there is a trend to be counter to. `_with_trend`
            # False conflates two different situations: "the tape trends the
            # other way" and "there is no trend at all". On a RANGE the leg-
            # origin zone is a legitimate reference from BOTH sides, and
            # fading it is not stop-chasing — it is the only structure the
            # range has.
            #
            # With the structural regime read wired in (trend_spine), the
            # calibration days are close to half RANGE by bar: sep18 44/96,
            # sep17 49/96. Reading RANGE as "counter-trend" vetoed two sep18
            # CRT_RANGE LONGs (bars 198/205, ep 4343.47 / 4340.45) that
            # entered BELOW the demand zone — the textbook pullback entry —
            # and both went to TP (+39.84 combined).
            #
            # The discipline is NOT weakened where it belongs: a LONG into
            # TREND_DOWN, or a SHORT into TREND_UP, is still vetoed exactly
            # as before. This only stops it firing on an absent trend.
            _fade_regime = (direction == "LONG" and _mm == "TREND_DOWN") or \
                           (direction == "SHORT" and _mm == "TREND_UP")
            if direction in ("LONG", "SHORT") and not _with_trend \
                    and _fade_regime:
                from .choch_state import fade_zone_context as _fzc
                _zc = _fzc(df, i, direction, ep, atr)
                if _zc["inside_zone"] and not _zc["retest_of_choch"]:
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"ZONE-SIDE FADE veto {_zt} {direction} "
                                f"ep={ep:.2f} inside leg-origin zone "
                                f"{_zc['origin_zone']} (stop-chase side)",
                                {"bar": i})
                        except Exception:
                            pass
                    return None
        except Exception:
            pass
        # ── INTACT-LEG FADE VETO (v46 — the human "you don't sell the dips"
        #    rule, read straight off the sep29 tape) ────────────────────────
        # WHAT THE MARKET DID on sep29: 4112.09 low at 01:00, then a clean
        # stair-step of higher highs AND higher lows all session into 4187.64
        # (+62.8 net). A human does not sell into that.
        #
        # WHAT THE BOT DID: at 04:45 it opened a SWING_ZONE SHORT at 4127.11
        # — 15 pts off the session low, mid-stair-step — and was killed in one
        # bar when the 05:00 hour ran +17. At 19:15 it opened an AV_SWEEP
        # SHORT at 4170.65, the close of an 18:00 bar that had just printed a
        # 33.69-point bullish reversal closing at 88% of its range, and price
        # went straight to the day's high 4184.80. Both are textbook fades of
        # an intact trend. Together: -9.00, and 2 of sep29's 6 losses.
        #
        # The rule is the plainest one in trading and neither the old EMA
        # regime read nor the spine expressed it: inside a leg that has made
        # a higher high AND a higher low since the session low, a SHORT is not
        # a trade. It is the first and last thing a human checks.
        #
        # PAST-ONLY: the session low is argmin over bars [session_open..i]
        # and the comparison uses bars after it through i. No bar beyond the
        # decision is read.
        #
        # SCOPE: fade paths only. The join paths (_CT_JOIN_PATHS) are
        # with-trend BY CONSTRUCTION and are governed by their own staircase
        # / hammer gates, exactly as the two existing counter-trend
        # disciplines above are scoped. Verified on sep29: this veto removes
        # the 04:45 and 19:15 shorts and leaves the 00:30 STAIRCASE_REJOIN
        # short (+8.87) and all eight longs untouched.
        try:
            _il_path = str(trade.get("setup_path", ""))
            _il_dir = (_il_path in _CT_JOIN_PATHS
                       or _is_break_retest
                       # RANGE_SWEEP_REJECT is a reversal at the range edge:
                       # the "higher high" in the session-leg read IS the
                       # sweep wick that just failed and closed back inside.
                       # Treating it as an intact-leg fade forbids the exact
                       # turn the setup exists to trade (Oct19 07:00).
                       or _il_path == "RANGE_SWEEP_REJECT"
                       # A bottom-third range retest is a supply test, not a
                       # fade of a trending leg: the range is the context and
                       # the limit sits ABOVE price, at the local high.
                       or (_il_path == "RANGE_FLOOR_RETEST"
                           and str(trade.get("main_regime", "")) == "RANGE"))
            if direction in ("LONG", "SHORT") and not _il_dir:
                _il_dt = pd.to_datetime(df["datetime"], utc=True)
                _il_is_day = (
                    _il_dt.dt.date == _il_dt.iloc[i].date()).to_numpy()
                _il_s = int(np.argmax(_il_is_day)) if _il_is_day.any() else 0
                _il_lo = df["low"].to_numpy(float)[_il_s:i + 1]
                _il_hi = df["high"].to_numpy(float)[_il_s:i + 1]
                # A 5M SWEEP/reclaim of the SESSION EXTREME is not a fade of
                # an intact leg: the "higher high" in the sentence is the wick
                # that just failed.  Oct 23 13:30 swept 4034.68 (the session
                # high) and closed back under it -- the exact dump the bot
                # refused as an "intact up leg" and then chased at 15:00.
                # A minor 5M sweep inside the leg (06:15) is NOT exempt.
                _il_m5_extreme = False
                try:
                    if (str(trade.get("setup_path", "")) == "M5_MICRO_RECLAIM"
                            and str(trade.get("m5_pivot_kind", "")) == "SWEEP"):
                        _il_piv = float(trade.get("m5_pivot_price", np.nan))
                        _il_atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
                        if np.isfinite(_il_piv):
                            if (direction == "SHORT"
                                    and _il_piv >= float(np.max(_il_hi))
                                    - 0.10 * _il_atr):
                                _il_m5_extreme = True
                            if (direction == "LONG"
                                    and _il_piv <= float(np.min(_il_lo))
                                    + 0.10 * _il_atr):
                                _il_m5_extreme = True
                except Exception:
                    _il_m5_extreme = False
                if len(_il_lo) >= 4:
                    _il_close = float(_sg(df, "close", i))
                    _il_j = int(np.argmin(_il_lo))
                    _il_intact_up = False
                    if _il_j < len(_il_lo) - 1:
                        _il_pre_hi = float(_il_hi[:_il_j + 1].max())
                        _il_after_hi = float(_il_hi[_il_j + 1:].max())
                        _il_after_lo = float(_il_lo[_il_j + 1:].min())
                        # HELD-BREAK REQUIREMENT (Oct 29): a higher high that
                        # price has ALREADY fallen back below is a failed
                        # sweep, not an intact leg -- the with-trend fade is
                        # the trade. oct19 08:00 swept 4190.13 over the
                        # 4188.10 session high and closed 4178.68; the
                        # un-held read blocked a +3.43R conversion short.
                        _il_intact_up = bool(
                            _il_after_hi > _il_pre_hi
                            and _il_after_lo > _il_lo[_il_j]
                            and _il_close > _il_pre_hi)
                    # MIRROR DEFECT FIXED (Oct 29): the old down-side read
                    # compared the after-low against min(lows <= the LOW
                    # index) -- impossible by construction (that index IS the
                    # min), so the LONG side of this veto never fired. Use the
                    # session HIGH index and the same held-break requirement.
                    _il_jh = int(np.argmax(_il_hi))
                    _il_intact_dn = False
                    if _il_jh < len(_il_hi) - 1:
                        _il_pre_lo = float(_il_lo[:_il_jh + 1].min())
                        _il_after_lo2 = float(_il_lo[_il_jh + 1:].min())
                        _il_after_hi2 = float(_il_hi[_il_jh + 1:].max())
                        _il_intact_dn = bool(
                            _il_after_lo2 < _il_pre_lo
                            and _il_after_hi2 < _il_hi[_il_jh]
                            and _il_close < _il_pre_lo)
                    _il_block = (
                        (direction == "SHORT" and _il_intact_up) or
                        (direction == "LONG" and _il_intact_dn))
                    if _il_block and _il_m5_extreme:
                        _il_block = False
                    # LAST-BAR LEG CONTRADICTION: an "intact" leg whose most
                    # recent completed bar is a >=1 ATR body AGAINST it,
                    # closing in that bar's extreme third, is no longer
                    # intact — the reversal bar IS the new evidence (Nov 18
                    # 13:15: the +25.7 V-reclaim closed at its top and the
                    # stale intact-down read vetoed the reclaim continuation
                    # the tape had just handed over).
                    if _il_block and i >= 2:
                        try:
                            _ilb_atr = float(_sg(df, "atr", i)) \
                                if "atr" in df.columns else 0.0
                            for _ilb_k in (i, i - 1):
                                _ilb_o = float(_sg(df, "open", _ilb_k))
                                _ilb_c = float(_sg(df, "close", _ilb_k))
                                _ilb_h = float(_sg(df, "high", _ilb_k))
                                _ilb_l = float(_sg(df, "low", _ilb_k))
                                _ilb_rng = max(_ilb_h - _ilb_l, 1e-9)
                                _ilb_body = _ilb_c - _ilb_o
                                _ilb_against = (
                                    (_il_intact_up
                                     and _ilb_body <= -1.0 * _ilb_atr
                                     and _ilb_c <= _ilb_l + 0.25 * _ilb_rng)
                                    or (_il_intact_dn
                                        and _ilb_body >= 1.0 * _ilb_atr
                                        and _ilb_c >= _ilb_h - 0.25 * _ilb_rng))
                                if _ilb_against:
                                    _il_block = False
                                    break
                        except Exception:
                            pass
                    if _il_block:
                        if memory is not None:
                            try:
                                memory.log_defect(
                                    f"INTACT-LEG veto {trade.get('setup_path', '?')} "
                                    f"{direction} ep={ep:.2f} — session has made "
                                    f"a higher high AND higher low since the "
                                    f"{'low' if _il_intact_up else 'high'} at "
                                    f"{_il_dt.iloc[_il_s + _il_j]}; this is a fade "
                                    f"of an intact leg, not a trade",
                                    {"bar": i})
                            except Exception:
                                pass
                        return None
        except Exception as _il_err:
            # NEVER swallow this: a silent except made this gate no-op for a
            # whole run and the 19:15 AV_SWEEP short it was written to block
            # shipped anyway. A counter-trend gate that fails open without
            # saying so is worse than no gate.
            try:
                if memory is not None:
                    memory.log_defect(
                        f"INTACT-LEG gate error (failing OPEN): "
                        f"{type(_il_err).__name__}: {_il_err}", {"bar": i})
            except Exception:
                pass
        # ── DEFENDED-EXTREME TAG VETO (Oct 1, Mechanism C' — Zone-Laddering
        # discipline) ────────────────────────────────────────────────────
        # The chart's standing-zone rule in price-action form: do not SHORT
        # on top of a session floor the market has tagged repeatedly and not
        # broken, and do not LONG under a session ceiling tagged repeatedly
        # and not broken. Offline calibration on all 30 v30 fills (probe
        # probe_floor_tags.py): sep28 4122.84 −5.88 (0.90 ATR off a
        # twice-tagged unbroken floor) and 4123.47 −4.33 (1.43 ATR, 4 tags)
        # sold INTO the defended floor while every winner sat 2.09-2.83 ATR
        # clear; sep18's opening 4358.78 LONG −9.32 bought 0.19 ATR under
        # the triple-tagged ceiling; sep17 4286.30 −17.24 backs Mechanism A
        # independently. Envelope: entry within 1.5 ATR of the defended
        # extreme AND >= 2 prior tag bars in its 0.5-ATR band AND the
        # extreme not yet body-broken. Fresh extremes (new lows/highs
        # printing) widen the distance automatically — the rule goes quiet
        # exactly when the break-and-go begins (trend days keep their
        # continuation shorts).
        try:
            if direction in ("LONG", "SHORT") and i > 0 \
                    and not _is_join_path(trade):
                _dt_i = _sg(df, "datetime", i)
                _fe_d0 = i
                while _fe_d0 > 0:
                    if pd.Timestamp(_sg(df, "datetime", _fe_d0 - 1)).date() \
                            != pd.Timestamp(_dt_i).date():
                        break
                    _fe_d0 -= 1
                if i > _fe_d0:
                    _fe_atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
                    _fe_close = float(_sg(df, "close", i))
                    if direction == "SHORT":
                        _fe_ext = float(np.min(df["low"].iloc[_fe_d0:i]))
                        _fe_dist = (ep - _fe_ext) / _fe_atr
                        _fe_tags = int(np.sum(
                            df["low"].iloc[_fe_d0:i].to_numpy(float)
                            <= _fe_ext + 0.5 * _fe_atr))
                        _fe_broken = _fe_close < _fe_ext
                    else:
                        _fe_ext = float(np.max(df["high"].iloc[_fe_d0:i]))
                        _fe_dist = (_fe_ext - ep) / _fe_atr
                        _fe_tags = int(np.sum(
                            df["high"].iloc[_fe_d0:i].to_numpy(float)
                            >= _fe_ext - 0.5 * _fe_atr))
                        _fe_broken = _fe_close > _fe_ext
                    _m5_accepts_extreme = False
                    if (str(trade.get("setup_path", ""))
                            == "M5_GROUPED_LEG_RETEST"):
                        _m5_boundary = float(trade.get(
                            "m5_breakout_level", np.nan))
                        _m5_retest_close = float(trade.get(
                            "m5_retest_close", np.nan))
                        _m5_impulse_close = float(trade.get(
                            "m5_impulse_max_close" if direction == "LONG"
                            else "m5_impulse_min_close", np.nan))
                        if direction == "LONG":
                            _m5_accepts_extreme = (
                                np.isfinite([_m5_boundary, _m5_retest_close,
                                             _m5_impulse_close]).all()
                                and _m5_impulse_close > _fe_ext + 0.02 * _fe_atr
                                and _m5_retest_close > _m5_boundary)
                        else:
                            _m5_accepts_extreme = (
                                np.isfinite([_m5_boundary, _m5_retest_close,
                                             _m5_impulse_close]).all()
                                and _m5_impulse_close < _fe_ext - 0.02 * _fe_atr
                                and _m5_retest_close < _m5_boundary)
                    # A confirmed sweep/reclaim can legitimately travel TO a
                    # defended extreme without being a blind fade/breakout.
                    # Its target must be the already-confirmed 15M swing on
                    # the near side of that obstacle, and the stop-side M5
                    # pivot must be behind entry. This keeps the ceiling/floor
                    # as the objective instead of pretending it has broken.
                    _m5_pivot = float(trade.get("m5_pivot_price", np.nan))
                    _m5_reclaim_accepts_extreme = (
                        _m5_reclaim_targets_before_defended_extreme(
                            trade, direction, ep, tp, _fe_ext))
                    _defended_hit = (
                        not _fe_broken and _fe_dist <= 1.5 and _fe_tags >= 2
                        and not _m5_accepts_extreme
                        and not _m5_reclaim_accepts_extreme)
                    if _defended_hit and (_is_flag_reject or _is_break_retest):
                        # FLAG_REJECT is a breakdown continuation, not a fade:
                        # the defended extreme is the obstacle the setup is
                        # positioned to break, and its stop sits above the
                        # rejecting flag. Log the deliberate override so the
                        # cohort audit can review it separately.
                        if memory is not None:
                            try:
                                memory.log_defect(
                                    f"DEFENDED-EXTREME override "
                                    f"{trade.get('setup_path', '?')} "
                                    f"{direction} ep={ep:.2f} {_fe_dist:.2f} "
                                    f"ATR off "
                                    f"{'floor' if direction == 'SHORT' else 'ceiling'} "
                                    f"{_fe_ext:.2f} ({_fe_tags} tags, unbroken) "
                                    f"— breakdown continuation", {"bar": i})
                            except Exception:
                                pass
                    elif _defended_hit:
                        if memory is not None:
                            try:
                                memory.log_defect(
                                    f"DEFENDED-EXTREME veto {trade.get('setup_path', '?')} "
                                    f"{direction} ep={ep:.2f} {_fe_dist:.2f} ATR off "
                                    f"{'floor' if direction == 'SHORT' else 'ceiling'} "
                                    f"{_fe_ext:.2f} ({_fe_tags} tags, unbroken) — "
                                    f"fading a defended extreme", {"bar": i})
                            except Exception:
                                pass
                        return None
        except Exception:
            pass
        # ── COUNTER-STORYLINE ENTRY FENCE (Oct 22, par7+par8 Track B) ───────
        # The MSNR/SMC storyline rule in executable form: a trade that fades a
        # confirmed 4H swing state may only do so at a DEFENDED extreme with
        # exhaustion evidence; it may not be a knife-catch at the discount of
        # a bearish storyline, and it may not be a late continuation entry
        # that has already travelled in its own direction.
        #
        # Ex-ante cohort over par7+par8 (probe_storyline_cohort.py /
        # probe_location_vs_storyline.py, spine read at the decision bar):
        #   LONG while sp_b4h=-1 & pos96<=0.35 & sp_exhaust<3: every blocked
        #     par8 case lost (the four par8 counter-H4 longs = -35.59); the
        #     two counter-H4 winners entered on the MEAN side (sep28 20:45
        #     +32.49, sep17 12:45 +25.31) and stay.
        #   counter-H4 entries with ext>=+1.0 ATR from EMA20 & exh<3 blocked
        #     the par8 late longs (23:15 -14.29, 01:30 -8.57, 02:45 -4.77).
        #     JOIN PATHS ARE EXEMPT: par9 exposed that a blanket rule also
        #     killed sep29 07:00 STAIRCASE_REJOIN +41.32; the staircase's
        #     envelope join is its own edge (see _is_join_path).
        #   Mirror (SHORT at pos>=0.65 while sp_b4h=+1) was tested and
        #     REJECTED: it would cut the +25.31 defended-ceiling sweep and
        #     net -9.81. No symmetric rule is armed.
        #   Late short chase (SHORT, ext>=+1.0 ATR below EMA20, still >=65% of
        #     the range, exh<3): 4 SL / 0 TP (-26.37); the range-low
        #     breakdown short (+6.66, pos 29%) and the premium sweep (+25.31)
        #     are untouched.
        #   Range ceiling was 0.85; par9 showed the sep29 14:00 AV LIMIT at
        #     0.84 (-14.19) while the highest LONG TP in the corpus is 0.767.
        #     Recalibrated to 0.80 (3.3pp margin, still zero TP tax).
        #     The ceiling is the ONE location rule that also binds joins: no
        #     join LONG winner sits above 69% of the range, while sep17
        #     18:00 (0.89, -6.36) and sep29 13:00 (0.92, -9.79) both lost;
        #     the +41.32 sep29 07:00 join sits at 0.55 and is untouched.
        # Scope: story branches exempt joins; location ceiling is universal;
        # units are the 15M bar/ATR the engine trades.
        try:
            _sl_reason = _storyline_entry_veto(direction, ep, df, i, trade)
            if _sl_reason:
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"STORYLINE-FENCE {trade.get('setup_path', '?')} "
                            f"{direction} ep={ep:.2f} — {_sl_reason}",
                            {"bar": i})
                    except Exception:
                        pass
                return None
        except Exception as _sl_err:
            try:
                if memory is not None:
                    memory.log_defect(
                        f"STORYLINE-FENCE gate error (failing OPEN): "
                        f"{type(_sl_err).__name__}: {_sl_err}", {"bar": i})
            except Exception:
                pass
        # ── ENTRY-LOCATION FENCE (Oct 23, loss-to-logic cohort) ─────────────
        # Runs on the FINAL (direction, entry, stop) after every builder and
        # after the storyline fence, so no path can re-introduce a dead
        # location.  Exact prepared-frame replay of the 7-day cohort:
        #   Oct 19  8 SL -> 2 left (15:45 +4.45, 18:15 -4.33), -24.71 -> +0.11
        #   Oct 22  2 SL -> 0 left, +35.75 -> +51.31 (3W/0L)
        #   Sep 30  2 SL + 1 short SL -> 1 SL left, +63.81 -> +73.83
        #   Sep 17/18/28/29 unchanged (only the two unfilled Sep 18 range
        #   fills are declined); zero closed winners taxed.
        # See _entry_location_fence for the three mechanisms and ex-ante
        # units.  Fails OPEN with a defect log, like the storyline fence.
        try:
            _loc_reason = _entry_location_fence(direction, ep, sl, df, i, trade)
            if _loc_reason:
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"LOCATION-FENCE {trade.get('setup_path', '?')} "
                            f"{direction} ep={ep:.2f} sl={sl:.2f} — "
                            f"{_loc_reason}", {"bar": i})
                    except Exception:
                        pass
                return None
        except Exception as _loc_err:
            try:
                if memory is not None:
                    memory.log_defect(
                        f"LOCATION-FENCE gate error (failing OPEN): "
                        f"{type(_loc_err).__name__}: {_loc_err}", {"bar": i})
            except Exception:
                pass
        # ── FAILED-BREAKOUT JOIN VETO (Oct 2, sep30 248) ────────────────────
        # A momentum JOIN (APA continuation / CRT continuation / re-entry)
        # fired into the direction of an outsized new extreme that the tape
        # has ALREADY GIVEN BACK is not a continuation — the breakout failed
        # and that leg is now counter-move fuel. Sep 30: the 12:30 bar spiked
        # 4220.12 (2.8 ATR beyond the prior high), 100%+ of the leg was
        # retraced by 13:45, and the APA LONG at 14:00 died INSTANTLY
        # (-8.80, MFE 0.00) inside the reversal it should have respected.
        # Scope is deliberately JOIN PATHS ONLY — CRT_RANGE / RANGE_FILL /
        # AV_SWEEP / SWING_ZONE are range and sweep reactions, not joins into
        # a breakout leg, and stay untouched by construction (that
        # separation is what keeps every seen-day winner intact).
        # Offline evidence (probe_failed_breakout_veto.py, all five ledgers
        # re-verified from raw CSVs): exactly ONE hit in the corpus — sep30
        # 248. Zero winners touched; sep28 265 (+16.61) and sep30 232
        # (+14.48) explicitly preserved.
        try:
            if (direction in ("LONG", "SHORT")
                    and str(trade.get("setup_path", "")).startswith(
                        ("APA_CONTINUATION", "CRT_CONTINUATION", "RE_ENTRY"))
                    and 0 < i < len(df)):
                _fb_found = None
                for _fb_k in range(i - 1, max(0, i - 12) - 1, -1):
                    if direction == "LONG":
                        _fb_ext = float(_sg(df, "high", _fb_k))
                        _fb_pr = float(df["low"].iloc[max(0, _fb_k - 12):_fb_k].min())
                        _fb_leg = float(_sg(df, "low", _fb_k))
                    else:
                        _fb_ext = float(_sg(df, "low", _fb_k))
                        _fb_pr = float(df["high"].iloc[max(0, _fb_k - 12):_fb_k].max())
                        _fb_leg = float(_sg(df, "high", _fb_k))
                    if abs(_fb_ext - _fb_pr) >= 1.0 * atr:
                        _fb_found = (_fb_k, _fb_ext, _fb_leg)
                        break
                if _fb_found is not None:
                    _fb_k, _fb_ext, _fb_leg = _fb_found
                    _fb_span = abs(_fb_ext - _fb_leg)
                    if _fb_span > 1e-9:
                        _fb_close = float(_sg(df, "close", i))
                        _fb_retr = ((_fb_ext - _fb_close) if direction == "LONG"
                                    else (_fb_close - _fb_ext)) / _fb_span
                        _fb_late = ((ep <= _fb_ext) if direction == "LONG"
                                    else (ep >= _fb_ext))
                        if _fb_retr >= 0.5 and _fb_late:
                            if memory is not None:
                                try:
                                    memory.log_defect(
                                        f"FAILED-BREAKOUT JOIN veto "
                                        f"{trade.get('setup_path', '?')} {direction} "
                                        f"ep={ep:.2f} joins bar-{_fb_k} extreme "
                                        f"{_fb_ext:.2f} already retraced "
                                        f"{_fb_retr*100:.0f}% of the {_fb_span:.2f} "
                                        f"leg — breakout failed, not continuation",
                                        {"bar": i})
                                except Exception:
                                    pass
                            return None
                    if _m5_reclaim_accepts_extreme and memory is not None:
                        try:
                            memory.log_defect(
                                f"M5 reclaim accepted toward defended "
                                f"{'ceiling' if direction == 'LONG' else 'floor'} "
                                f"{_fe_ext:.2f}; confirmed objective "
                                f"{tp:.2f} remains on the near side",
                                {"bar": i, "pivot": _m5_pivot,
                                 "tags": _fe_tags})
                        except Exception:
                            pass
        except Exception:
            pass
        # ── STAGED-CLUSTER-ENTRY-LIMIT (Oct 2, user directive) ──────────────
        # RULE: never widen the stop. When a MARKET-priced candidate's stop
        # sits INSIDE the fresh opposing-wick cluster under it, buying at
        # market means the cluster sweep takes the position out before the
        # thesis plays. Stage the WHOLE triple at the cluster's near edge as
        # a LIMIT instead — the entry, the stop and the target all translate
        # by the SAME delta, so the risk span is bit-identical (never wider),
        # and the stop now lands BEYOND the cluster.
        #   LONG: entry -> cluster low - 0.20 ATR, SL/TP down by the same
        #   delta.  SHORT: mirrored (entry -> cluster high + 0.20 ATR).
        # Why only the geometry below can fire (evidence, all four v31/v34
        # ledgers — see probe_staged_cluster_entry.py, gate PASSED with zero
        # seen-day changes; 230/232 restaged to the winner-237 shape):
        #   * with-bias + with-slope: the 15m regime read agrees with the
        #     trade AND the tape slope does too. sep28's 248/265/268 and
        #     sep18's 252/263 were with-regime on the tape but AGAINST the
        #     regime's own slope/bias read — their stops were inside a
        #     cluster yet the levels held all session.
        #   * MARKET-priced only: an existing LIMIT is already patient; a STOP
        #     is a breakout trigger. Neither gets re-staged.
        #   * fresh cluster only (24 bars, >= 2 opposing wicks in the
        #     SL +/- 0.5 ATR band): old wick fields are history, not a shelf.
        #   * pierce test: the signal bar must NOT already have traded into
        #     the band — if it has, the sweep we're staging for has happened
        #     and the honest fill was the market one (sep30 237/248).
        #   * reward-room >= 0.4R: the translated target must still be ahead
        #     of the signal close. sep28 265's translated TP sat 1.15 pts
        #     (0.10R) from the close — the payoff was already consumed, so a
        #     stage there can only print UNFILLED.
        #   * the new stop must clear the cluster by 0.10 ATR, and the staged
        #     entry must be a TRUE limit beyond the relay's +/- $5 band and
        #     within 2.5 ATR of live price (honest reach).
        try:
            _sce = float(_sg(df, "close", i)) if 0 <= i < len(df) else np.nan
            _scb = (float(_sg(df, "dir_bias", i))
                    if ("dir_bias" in df.columns and 0 <= i < len(df)) else None)
            _sclr = (float(_sg(df, "lr_slope_pct_rank", i))
                     if ("lr_slope_pct_rank" in df.columns and 0 <= i < len(df))
                     else None)
            if (direction in ("LONG", "SHORT") and np.isfinite(_sce)
                    and not _is_flag_reject and not _is_break_retest
                    and _scb is not None and _sclr is not None):
                _sc_agree = ((direction == "LONG" and _scb >= 0.6 and _sclr >= 0.5)
                             or (direction == "SHORT" and _scb <= 0.4 and _sclr <= 0.5))
                _sc_mkt = ((direction == "LONG" and _sce - 5.0 <= ep <= _sce + 0.01)
                           or (direction == "SHORT" and _sce - 0.01 <= ep <= _sce + 5.0))
                _sc_risk = abs(ep - sl)
                if _sc_agree and _sc_mkt and 0.4 * atr <= _sc_risk <= 1.5 * atr:
                    _sc_lo = max(0, i - 24)
                    _sc_band = (sl - 0.5 * atr, sl + 0.5 * atr)
                    if direction == "LONG":
                        _sc_x = df["low"].iloc[_sc_lo:i].to_numpy(float)
                        _sc_sig = float(_sg(df, "low", i))
                    else:
                        _sc_x = df["high"].iloc[_sc_lo:i].to_numpy(float)
                        _sc_sig = float(_sg(df, "high", i))
                    _sc_t = _sc_x[(_sc_x >= _sc_band[0]) & (_sc_x <= _sc_band[1])]
                    _sc_pierced = ((_sc_sig <= _sc_band[1]) if direction == "LONG"
                                   else (_sc_sig >= _sc_band[0]))
                    if _sc_t.size >= 2 and not _sc_pierced:
                        _sc_edge = float(_sc_t.min() if direction == "LONG"
                                         else _sc_t.max())
                        _sc_nep = (_sc_edge - 0.20 * atr if direction == "LONG"
                                   else _sc_edge + 0.20 * atr)
                        _sc_d = (ep - _sc_nep) if direction == "LONG" else (_sc_nep - ep)
                        if 0 < _sc_d <= 2.5 * atr:
                            _sc_nsl = (sl - _sc_d) if direction == "LONG" else (sl + _sc_d)
                            _sc_ntp = (tp - _sc_d) if direction == "LONG" else (tp + _sc_d)
                            _sc_clear = ((_sc_nsl <= _sc_edge - 0.10 * atr)
                                         if direction == "LONG"
                                         else (_sc_nsl >= _sc_edge + 0.10 * atr))
                            _sc_lim = ((_sc_nep < _sce - 5.0) if direction == "LONG"
                                       else (_sc_nep > _sce + 5.0))
                            _sc_reach = ((_sc_nep >= _sce - 2.5 * atr)
                                         if direction == "LONG"
                                         else (_sc_nep <= _sce + 2.5 * atr))
                            _sc_room = ((_sc_ntp - _sce) if direction == "LONG"
                                        else (_sce - _sc_ntp))
                            _sc_rr = abs(_sc_ntp - _sc_nep) / max(abs(_sc_nsl - _sc_nep), 1e-9)
                            if (_sc_clear and _sc_lim and _sc_reach and _sc_rr >= 1.0
                                    and _sc_room >= 0.4 * _sc_risk):
                                _sc_oep, _sc_osl, _sc_otp = ep, sl, tp
                                ep = round(_sc_nep, 2)
                                sl = round(_sc_nsl, 2)
                                tp = round(_sc_ntp, 2)
                                trade["entry_price"] = ep
                                trade["stop_loss"] = sl
                                trade["take_profit"] = tp
                                if trade.get("tp_fill_wait") is not None:
                                    try:
                                        trade["tp_fill_wait"] = float(tp)
                                    except Exception:
                                        pass
                                trade["execution_type"] = "LIMIT"
                                trade["honesty_note"] = "STAGED_CLUSTER_ENTRY"
                                risk = abs(ep - sl)
                                reward = abs(tp - ep)
                                if memory is not None:
                                    try:
                                        memory.log_defect(
                                            f"STAGED-CLUSTER-ENTRY {trade.get('setup_path', '?')} "
                                            f"{direction} market {_sc_oep:.2f}/{_sc_osl:.2f}/"
                                            f"{_sc_otp:.2f} -> LIMIT {ep:.2f}/{sl:.2f}/{tp:.2f} "
                                            f"(cluster edge {_sc_edge:.2f} x{int(_sc_t.size)} wicks; "
                                            f"risk span {_sc_risk:.2f} PRESERVED, stop now "
                                            f"beyond the cluster)",
                                            {"bar": i})
                                    except Exception:
                                        pass
        except Exception:
            pass
        # ── FINAL-TRIPLE REACH CAP (v46 RC-6 root cause) ───────────────────
        # The TP_REACH_CAP above runs at the MIDDLE of this gate. The three
        # pullback/BOS entry refinements that follow it (shelf re-entry,
        # zone-anchor re-entry, swing-extreme re-entry, staged-cluster) all
        # recompute the target from the PRE-CAP distance applied to the NEW
        # entry, and the shelf block explicitly takes max(new_tp, old_tp) —
        # so every pullback entry silently re-inflates a capped target.
        #
        # Measured on sep29: two AV longs shipped tp=4261.80, which is 107.38
        # pts from entry 4154.42 — 15.7x the frame ATR(6.85 median), 2.6x the
        # 6-ATR cap this gate is supposed to enforce, and ~74 pts BEYOND the
        # day's own high (4187.64). Neither trade ever resolved: both gave
        # back their MFE and died at the stop.
        #
        # A target the tape cannot reach is not a target — it is a promise the
        # market never made, and holding to it converts a working setup into a
        # full stop. Re-apply the SAME 6-ATR rule to the FINAL triple so the
        # cap is the last word, exactly as this gate's docstring already
        # demands ("no single gate checks the FINAL (entry, sl, tp) triple").
        # Only fantasy distances are pulled in; nothing inside the cap moves,
        # and the stop is never touched.
        try:
            _fc_d = ((tp - ep) if direction == "LONG" else (ep - tp))
            _fc_cap = 6.0 * atr
            if np.isfinite(atr) and atr > 0 and _fc_d > _fc_cap:
                tp = (ep + _fc_cap if direction == "LONG" else ep - _fc_cap)
                trade["take_profit"] = round(tp, 2)
                if trade.get("tp_fill_wait") is not None:
                    try:
                        trade["tp_fill_wait"] = float(tp)
                    except Exception:
                        pass
                trade["honesty_note"] = ((trade.get("honesty_note", "") +
                                         " TP_REACH_FINAL").strip())
                reward = abs(tp - ep)
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"TP-REACH-FINAL: {trade.get('setup_path', '?')} "
                            f"{direction} tp {_fc_d:.2f} -> {tp:.2f} "
                            f"({_fc_d / max(atr, 1e-9):.1f} ATR -> 6.0 ATR cap); "
                            f"pullback entry re-inflated a capped target",
                            {"bar": i})
                    except Exception:
                        pass
        except Exception:
            pass
        # CRT SBR setups retain their measured first price-action objective
        # after generic extensions. For a failed ceiling this is the nearest
        # opposing swing; for a support retest it is the first breakdown-low
        # extension rather than an untested runner.
        _prior_tp = tp
        try:
            from .level_reaction import (
                apply_first_swing_objective as _apply_first_swing)
            tp, _objective_changed = _apply_first_swing(trade, tp)
            if _objective_changed:
                reward = abs(tp - ep)
                risk = abs(ep - sl)
                if memory is not None:
                    memory.log_defect(
                        f"CRT-SBR first-swing objective restored: "
                        f"{_prior_tp:.2f} -> {tp:.2f} after generic TP extension",
                        {"bar": i})
        except Exception:
            pass
        # The grouped-leg builder already selected its first visible, causal
        # objective (the displacement extreme or a confirmed prior 15M swing).
        # Generic 2R laddering/TP projection must not silently replace that
        # level with a farther target after the signal was constructed.
        # RECLAIM_CONT (Oct 28) is the same contract: its target is the first
        # real pool ahead of the reclaim; the generic ladder extended it to
        # 4047.27 on Oct23 (3.49R, beyond the day's eventual 4033 high).
        if (_path := str(trade.get("setup_path", ""))) in (
                "M5_GROUPED_LEG_RETEST", "RECLAIM_CONT"):
            if np.isfinite(source_tp):
                tp = source_tp
                trade["take_profit"] = round(tp, 2)
                if trade.get("tp_fill_wait") is not None:
                    trade["tp_fill_wait"] = float(tp)
                reward = abs(tp - ep)
                risk = abs(ep - sl)
                if abs(tp - float(_prior_tp)) > 1e-8 and memory is not None:
                    try:
                        memory.log_defect(
                            f"{_path} first objective restored: "
                            f"{_prior_tp:.2f} -> {tp:.2f} after generic TP projection",
                            {"bar": i})
                    except Exception:
                        pass
        # ── TRADER READ: one hierarchy applied to every path ───────────────
        # Raw indicators are not a thesis.  At the final geometry ask what the
        # higher timeframes intend, where the entry sits in the auction, what
        # liquidity was taken, how extended the move is, and where the first
        # opposing level can stop it.  This is annotation plus honest risk
        # modulation, not a new filter for a single setup.
        _read = _read_market(
            df, i, direction,
            main_reg=str(trade.get("main_regime", "") or ""),
            sub_clf=str(trade.get("sub_classifier", "") or ""),
            entry=ep, stop=sl, target=tp)
        _annotate_trade(trade, _read)
        if _read.get("available"):
            _quality = float(_read.get("quality", 0.5))
            _size0 = float(trade.get("position_size", 1.0) or 1.0)
            trade["position_size"] = round(
                _size0 * float(np.clip(0.70 + 0.50 * _quality, 0.70, 1.10)), 3)
            if _read.get("hard_contradiction"):
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"TRADER READ rejected {trade.get('setup_path', '?')} "
                            f"{direction}: H4 {_read.get('h4_direction')} "
                            f"strength {_read.get('h4_strength')} against a "
                            f"{_read.get('scenario')} with no sweep/reclaim",
                            {"bar": i, "read": _read})
                    except Exception:
                        pass
                return None
            # A rotation fade whose target sits THROUGH a nearer level with
            # less than 1R of room is not a fade, it is a bet on breaking the
            # level it is fading.  Sep 22 15:30 sold the session low at 4328.24
            # with the first support 4321.23 only 0.33R away; price reached
            # 4322.83, reversed, and stopped the trade for -21.37.  The read
            # already measured this (`no_room`); the execution layer ignored
            # it.  Stand down instead of paying for a target behind support.
            if (_read.get("no_room")
                    and str(_read.get("scenario", "")) == "RANGE_ROTATION"
                    and not _obstacle_recently_violated(
                        df, i, _read.get("first_obstacle"), direction, atr)):
                if memory is not None:
                    try:
                        memory.log_defect(
                            "TRADER READ stood down %s %s: %s target is only "
                            "%.2fR before %s" % (
                                trade.get("setup_path", "?"), direction,
                                _read.get("scenario"),
                                float(_read.get("room_r", 0.0)),
                                _read.get("first_obstacle")), {"bar": i})
                    except Exception:
                        pass
                return None
            if (_read.get("no_room")
                    and str(_read.get("scenario", "")) == "RANGE_ROTATION"
                    and _obstacle_recently_violated(
                        df, i, _read.get("first_obstacle"), direction, atr)
                    and memory is not None):
                try:
                    memory.log_defect(
                        "TRADER READ kept %s %s: obstacle %s was consumed "
                        "by the tape inside 2 bars — no_room stand-down waived"
                        % (trade.get("setup_path", "?"), direction,
                           _read.get("first_obstacle")), {"bar": i})
                except Exception:
                    pass
            _obstacle = _read.get("first_obstacle")
            _obstacle_r = float(_read.get("room_r", 0.0) or 0.0)
            _live_close = float(_sg(df, "close", i))
            _warnings = {str(w).lower() for w in (_read.get("warnings") or [])}
            _fading = ("momentum_fade" in _warnings
                       or float(_read.get("extension_atr", 0.0) or 0.0) >= 1.8)
            if (_obstacle is not None and np.isfinite(_obstacle)
                    and np.isfinite(ep) and np.isfinite(tp)):
                _beyond = ((direction == "LONG" and tp > _obstacle > ep) or
                           (direction == "SHORT" and tp < _obstacle < ep))
                # Thin room into an UNCONSUMED level is a different trade from a
                # low-room breakout: the path is asking price to break that level
                # before it has even reached the target.  In an extended/fading
                # tape that is the late chase, so stand down rather than pay for
                # a target behind support/resistance.  A fresh momentum break
                # keeps its trade.
                if (_beyond and not _obstacle_recently_violated(
                        df, i, _obstacle, direction, atr)
                        and _thin_room_into_unconsumed(
                        _obstacle, _obstacle_r, direction, ep, tp, _live_close,
                        atr, _warnings, float(_read.get("extension_atr", 0.0) or 0.0))):
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"TRADER READ stood down {trade.get('setup_path', '?')} "
                                f"{direction}: thin room {_obstacle_r:.2f}R to "
                                f"unconsumed {_obstacle:.2f} with fading/extension",
                                {"bar": i})
                        except Exception:
                            pass
                    return None
                if _beyond and _obstacle_r >= 1.2:
                    tp = float(_obstacle)
                    trade["take_profit"] = round(tp, 2)
                    if trade.get("tp_fill_wait") is not None:
                        try:
                            trade["tp_fill_wait"] = float(tp)
                        except Exception:
                            pass
                    trade["honesty_note"] = (
                        (trade.get("honesty_note", "") + " FIRST_OBSTACLE").strip())
                    reward = abs(tp - ep)
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"TRADER READ capped {trade.get('setup_path', '?')} "
                                f"{direction} TP at first opposing level "
                                f"{_obstacle:.2f} ({_obstacle_r:.2f}R)",
                                {"bar": i})
                        except Exception:
                            pass
                    # CAP-RR-FLOOR RE-ANCHOR (Dec 3-4 round, the silent-kill
                    # fix): a capped room that pays < 1.2R used to die at the
                    # FINAL-RR GATE right after this note -- the capped trade
                    # vanished silently. The cap says the ROOM is the trade;
                    # if the entry cannot pay 1.2R inside that room, the entry
                    # LOCATION is wrong, not the trade. Refine the entry to
                    # the price where the capped target pays exactly 1.2R with
                    # the SAME structural stop (rigid pair, no SL widening --
                    # the sanctioned better-location move), as a resting
                    # LIMIT. Original structural RR >= 1.2 required.
                    _rr_capped = abs(tp - ep) / risk if risk > 1e-9 else 0.0
                    _CAPRR_OFF = bool(os.environ.get("ATLAS_NO_CAPRR"))
                    _rr_orig = trade.get("structural_rr", 0.0)
                    if (not _CAPRR_OFF and _rr_capped < 1.2 - 1e-9
                            and (not isinstance(_rr_orig, (int, float))
                                 or _rr_orig >= 1.2 - 1e-9)):
                        if direction == "LONG":
                            _ep2 = (tp + 1.2 * sl) / 2.2
                            if _ep2 < _live_close and _ep2 > sl:
                                ep = _ep2
                        else:
                            _ep2 = (tp + 1.2 * sl) / 2.2
                            if _ep2 > _live_close and _ep2 < sl:
                                ep = _ep2
                        if abs(ep - _ep2) < 1e-9:
                            trade["entry_price"] = round(float(ep), 2)
                            trade["execution_type"] = "LIMIT"
                            trade["exec_kind"] = "LIMIT"
                            trade["tp_fill_wait"] = round(float(tp), 2) \
                                if trade.get("tp_fill_wait") is not None \
                                else trade.get("tp_fill_wait")
                            trade["honesty_note"] = (
                                (trade.get("honesty_note", "")
                                 + " CAP_RR_REANCHOR").strip())
                            if memory is not None:
                                try:
                                    memory.log_defect(
                                        f"TRADER READ cap RR-floor re-anchor: "
                                        f"{trade.get('setup_path', '?')} {direction} "
                                        f"entry refined to {ep:.2f} so the capped "
                                        f"room pays 1.2R (stop unchanged {sl:.2f})",
                                        {"bar": i})
                                except Exception:
                                    pass
                elif _beyond and _obstacle_r < 1.0:
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"TRADER READ thin room: {trade.get('setup_path', '?')} "
                                f"{direction} target {tp:.2f} sits only "
                                f"{_obstacle_r:.2f}R before {_obstacle:.2f}",
                                {"bar": i})
                        except Exception:
                            pass
            rr = abs(tp - ep) / risk if risk > 1e-9 else 0.0
            trade["structural_rr"] = round(rr, 3)
        # geometry sanity: SL and TP must sit on OPPOSITE sides of entry
        _sides_ok = (
            (direction == "LONG" and sl < ep < tp) or
            (direction == "SHORT" and tp < ep < sl) or
            direction not in ("LONG", "SHORT"))
        # F6 BOUNCE_JOIN CEILING LIMIT (Oct 29, tape): a MARKET fade quoted
        # MID-RANGE against the H4 bias is selling the middle, where the stop
        # sits inside the range's excursion (oct19 05:00 pos 0.62 -6.31 and
        # 06:00 pos 0.55 -11.40; the bullish bias 0.69/0.56). Both short
        # WINNERS were already LIMITs low in the range with a bearish bias
        # (pos 0.23/0.35, dir_bias 0.31) -- measured zero winner cost. Rest
        # the fade at the most recent confirmed 15M swing high (the ceiling)
        # with the stop just beyond its wick; same target; the final RR check
        # below judges the re-priced order.
        if (str(trade.get("setup_path", "")) == "BOUNCE_JOIN"
                and direction == "SHORT"
                and str(trade.get("entry_kind", "")) != "BJ_COUNTER_CONVERT"
                and _resolve_trade_order_kind(trade) == "MARKET"):
            try:
                _dtb = pd.to_datetime(df["datetime"], utc=True)
                _d0b = _dtb.iloc[i].date()
                _mb = (_dtb.dt.date == _d0b).to_numpy()
                _sb = int(np.argmax(_mb)) if _mb.any() else 0
                _hib = float(np.max(df["high"].to_numpy(float)[_sb:i + 1]))
                _lob = float(np.min(df["low"].to_numpy(float)[_sb:i + 1]))
                _posb = (float(_sg(df, "close", i)) - _lob) / max(_hib - _lob, 1e-9)
                _biasb = float(U.safe_get(df, "dir_bias", i, 0.5))
                if 0.35 <= _posb <= 0.65 and _biasb >= 0.50:
                    _hb = df["high"].to_numpy(float)
                    _ceil = None
                    for _j in range(i - 1, max(1, i - 40), -1):
                        if _hb[_j] >= _hb[_j - 1] and _hb[_j] >= _hb[min(_j + 1, i - 1)]:
                            _ceil = float(_hb[_j])
                            break
                    if _ceil is not None and _ceil > float(_sg(df, "close", i)) + 0.25 * atr:
                        _slb = _ceil + 0.60 * atr  # beyond a typical sweep
                        _rrb = abs(tp - _ceil) / max(abs(_ceil - _slb), 1e-9) if tp < _ceil else 0.0
                        if _rrb >= 1.2:
                            ep, sl = _ceil, _slb
                            trade["entry_price"] = round(float(ep), 2)
                            trade["stop_loss"] = round(float(sl), 2)
                            trade["execution_type"] = "LIMIT"
                            trade["exec_kind"] = "LIMIT"
                            trade["entry_kind"] = "BOUNCE_JOIN_CEILING_LIMIT"
            except Exception:
                pass
        # PREMIUM RANGE/SWING LONG -> DISCOUNT LIMIT (Oct 29, tape census):
        # no range/swing LONG winner exists in the measured corpus; both
        # longs were premium (sep17 15:00 SWING pos 1.00 -5.13; sep18
        # 19:00 CRT_RANGE pos 0.76 -5.78) and both lost. The short side does
        # NOT follow this law (a +32.21 winner at pos 0.39, a -8.41 loser at
        # 0.84), so the rule is LONG-only: rest the buy at the session floor
        # (a discount entry, stop beyond the wick) instead of paying up.
        if (str(trade.get("setup_path", "")) in
                ("RANGE_FILL", "CRT_RANGE", "SWING_ZONE")
                and direction == "LONG"):
            try:
                _dtf = pd.to_datetime(df["datetime"], utc=True)
                _d0f = _dtf.iloc[i].date()
                _mf = (_dtf.dt.date == _d0f).to_numpy()
                _sf = int(np.argmax(_mf)) if _mf.any() else 0
                _hif = float(np.max(df["high"].to_numpy(float)[_sf:i + 1]))
                _lof = float(np.min(df["low"].to_numpy(float)[_sf:i + 1]))
                _posf = (float(_sg(df, "close", i)) - _lof) / max(_hif - _lof, 1e-9)
                if _posf > 0.35:
                    _ef = _lof + 0.15 * atr
                    _slf = _lof - 0.30 * atr
                    if _ef < float(_sg(df, "close", i)) - 1e-9:
                        _rrf = abs(tp - _ef) / max(abs(_ef - _slf), 1e-9) if tp > _ef else 0.0
                        if _rrf >= 1.2:
                            ep, sl = _ef, _slf
                            trade["entry_price"] = round(float(ep), 2)
                            trade["stop_loss"] = round(float(sl), 2)
                            trade["execution_type"] = "LIMIT"
                            trade["exec_kind"] = "LIMIT"
                            trade["entry_kind"] = "PREMIUM_LONG_DISCOUNT_LIMIT"
                        else:
                            if memory is not None:
                                memory.log_defect(
                                    f"PREMIUM-LONG refused: {trade.get('setup_path')} "
                                    f"pos={_posf:.2f} target pays {_rrf:.2f}R from the "
                                    f"session floor — wait", {"bar": int(i)})
                            return None
            except Exception:
                pass
        # PREMIUM RANGE SHORT -> CEILING LIMIT (mirror, Oct 29 census): the
        # only premium range short (oct23 11:15, pos 0.84, sold 5 under the
        # day high as a market) lost -8.41 to the marginal new high; the
        # range shorts that WON were mid/low (oct22 218 pos 0.39 +32.21).
        # Rest the premium fade AT the session ceiling with the stop beyond
        # its wick (a limit is also waiting); below 0.65 nothing changes.
        if (str(trade.get("setup_path", "")) in
                ("RANGE_FILL", "CRT_RANGE")
                and direction == "SHORT"):
            try:
                _dts = pd.to_datetime(df["datetime"], utc=True)
                _d0s = _dts.iloc[i].date()
                _ms = (_dts.dt.date == _d0s).to_numpy()
                _ss = int(np.argmax(_ms)) if _ms.any() else 0
                _his = float(np.max(df["high"].to_numpy(float)[_ss:i + 1]))
                _los = float(np.min(df["low"].to_numpy(float)[_ss:i + 1]))
                _poss = (float(_sg(df, "close", i)) - _los) / max(_his - _los, 1e-9)
                if _poss >= 0.65:
                    _es = _his
                    _sls = _his + 0.60 * atr
                    if _es > float(_sg(df, "close", i)) + 1e-9:
                        _rrs = (abs(_es - tp) / max(abs(_sls - _es), 1e-9)
                                if tp < _es else 0.0)
                        if _rrs >= 1.2:
                            ep, sl = _es, _sls
                            trade["entry_price"] = round(float(ep), 2)
                            trade["stop_loss"] = round(float(sl), 2)
                            trade["execution_type"] = "LIMIT"
                            trade["exec_kind"] = "LIMIT"
                            trade["entry_kind"] = "PREMIUM_SHORT_CEILING_LIMIT"
                        else:
                            if memory is not None:
                                memory.log_defect(
                                    f"PREMIUM-SHORT refused: {trade.get('setup_path')} "
                                    f"pos={_poss:.2f} target pays {_rrs:.2f}R from the "
                                    f"ceiling — wait", {"bar": int(i)})
                            return None
            except Exception:
                pass
        rr = reward / risk if risk > 1e-9 else 0.0
        _path = str(trade.get("setup_path", "?"))
        # FAILED-BREAKDOWN FADE SUPPRESSION (tape-verified, Oct 28):
        # oct23 03:00 RANGE_FILL SHORT (entry 4015.35) shipped while price had
        # already closed back above the broken swing low (4012.20) and the
        # 14:30-class reclaim structure was building; the 05:30 displacement
        # then stopped it after +1.44R MFE. The same state that refuses the
        # BOUNCE_JOIN short now refuses the baseline fades. The conversion
        # long is offered by RECLAIM_CONT separately; this gate only stops the
        # contradicted side. Crash-day micro-bounces stay out via the >=1.5
        # ATR depth guard inside the state.
        # Scope: for the LAYOUT fades (range geometry) only a quote that is
        # effectively AT the close (a mid-move chase) is vetoed -- a patient
        # ceiling limit (the 02:45 case) is the human trade and survives.
        # For the CONTINUATION-after-break paths (FLAG_REJECT / BREAK_RETEST)
        # the ORDER TYPE DOES NOT MATTER: oct23 07:45 shipped a patient LIMIT
        # short inside the reclaimed-up state and lost (-6.48) because the
        # breakout it was continuing had already failed. Their winner controls
        # (sep28) live on a down day where the state is inactive.
        _fade_kind = str(_explicit_kind or "").upper()
        _atr_i = float(U.safe_get(df, "atr", i, 1.0) or 1.0)
        _fade_block = False
        if direction == "SHORT":
            if _path in ("FLAG_REJECT", "BREAK_RETEST"):
                _fade_block = True
            elif _path in ("RANGE_FILL", "CRT_RANGE"):
                _fade_block = (_fade_kind in ("MARKET", "STOP")
                               and abs(float(ep) - float(_sg(df, "close", i)))
                                   <= 0.10 * _atr_i)
        if _fade_block:
            try:
                from .reclaim_cont import (
                    fade_contradicted as _fc_fade,
                    capitulation_reclaim as _cap_reclaim)
                if _fc_fade(df, i) or _cap_reclaim(df, i):
                    if memory is not None:
                        memory.log_defect(
                            f"RECLAIM fade veto: {_path} SHORT @ {ep:.2f} "
                            f"while the broken level is reclaimed — side "
                            f"contradicted", {"bar": int(i)})
                    return None
            except Exception:
                pass
        _support_retest_limit = (
            _path == "CRT_SBR"
            and str(trade.get("level_reaction_setup", ""))
                == "SUPPORT_ACCEPTANCE_RETEST"
            and str(trade.get("entry_kind", "")) == "SUPPORT_RETEST_LIMIT"
            and str(trade.get("execution_type", "")).upper() == "LIMIT")
        _m5_pivot_stop = (
            _path == "M5_MICRO_RECLAIM"
            and str(trade.get("entry_kind", "")) in
                ("M5_SWING_RECLAIM", "M5_SWING_RECLAIM_KZ"))
        _min_risk = (0.20 if (_support_retest_limit or _m5_pivot_stop)
                     else 0.40) * atr
        # 1.2R is the hard floor, so a geometry that computes to exactly 1.2R
        # must pass; binary floating point renders it 1.1999999999.  The
        # epsilon below is the floor's own tolerance, not a relaxation.
        if (not _sides_ok) or risk < _min_risk or reward <= 0 or rr < 1.2 - 1e-9:
            if memory is not None:
                try:
                    memory.log_defect(
                        f"FINAL-RR GATE rejected {_path} {direction} "
                        f"ep={ep:.2f} sl={sl:.2f} tp={tp:.2f} "
                        f"risk={risk:.2f} reward={reward:.2f} rr={rr:.3f}",
                        {"bar": i})
                except Exception:
                    pass
            return None
        # audit honesty: report the FINAL geometry, always
        trade["structural_rr"] = round(rr, 3)
        # Make the order semantics explicit at the same final geometry the
        # parity simulator and execution planner receive. In particular, a
        # BOUNCE_JOIN P1 forecast is a LIMIT even when it happens to sit less
        # than $5 from the signal close; the ordinary distance heuristic would
        # otherwise mislabel it as an already-filled MARKET.
        _order_kind = _resolve_trade_order_kind(trade)
        try:
            _close_for_order = float(_sg(df, "close", i))
        except Exception:
            _close_for_order = float("nan")
        if _order_kind not in ("MARKET", "LIMIT", "STOP"):
            if bool(trade.get("p1_staged", False)):
                _order_kind = "MARKET"
            elif (bool(trade.get("p1_applied", False))
                  or str(trade.get("entry_kind", "")).upper()
                    == "ANTICIPATORY_LIMIT"):
                _order_kind = "LIMIT"
            elif np.isfinite(_close_for_order):
                if direction == "LONG":
                    if ep >= _close_for_order - 5.0 and ep <= _close_for_order + 0.01:
                        _order_kind = "MARKET"
                    elif ep < _close_for_order - 5.0:
                        _order_kind = "LIMIT"
                    else:
                        _order_kind = "STOP"
                elif direction == "SHORT":
                    if ep <= _close_for_order + 5.0 and ep >= _close_for_order - 0.01:
                        _order_kind = "MARKET"
                    elif ep > _close_for_order + 5.0:
                        _order_kind = "LIMIT"
                    else:
                        _order_kind = "STOP"
        # Late entry refinements can move a market candidate to a resting
        # price (e.g. RECLAIM_ANCHOR_LIMIT / PULLBACK_LIMIT / a fresh-extreme
        # rescue). The entry, SL, and TP remain a coherent structural triple,
        # but the old explicit MARKET label used to survive those mutations.
        # The parity harness then filled at the quoted level immediately even
        # when price was several points away; live market execution instead
        # occurs at the close. Preserve the opportunity and its geometry, but
        # express an off-close quote as the appropriate price-triggered order.
        # A staged P1 recommendation is the sole exception because it
        # explicitly represents a market tranche plus a resting limit tranche.
        if (_order_kind == "MARKET"
                and not bool(trade.get("p1_staged", False))
                and np.isfinite(_close_for_order)):
            # A market order fills at the decision close.  A quote a few
            # ticks away is not a new resting order -- it is a stale print
            # from an earlier refinement.  Snapping it to the close keeps
            # the trade executable instead of turning a market continuation
            # into a limit that waits for a retrace which may never come
            # (Sep 24 07:00 CRT_RANGE: 0.39 pts became a missed 20-pt run).
            _snap_tol = max(0.05, 0.10 * _atr_i)
            if abs(float(ep) - float(_close_for_order)) <= _snap_tol:
                ep = float(_close_for_order)
                trade["entry_price"] = round(ep, 2)
                risk = abs(ep - float(sl))
                reward = abs(float(tp) - ep)
                rr = reward / risk if risk > 1e-9 else 0.0
                trade["structural_rr"] = round(rr, 3)
                _quote_kind = "MARKET"
            else:
                _quote_kind = _order_kind_for_off_market_quote(
                    direction, ep, _close_for_order)
            if _quote_kind != "MARKET":
                _old_entry = ep
                _order_kind = _quote_kind
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"OFF-MARKET MARKET quote re-expressed as {_order_kind}: "
                            f"{_path} {direction} entry {_old_entry:.2f}, "
                            f"decision close {_close_for_order:.2f}; "
                            "entry/SL/TP geometry preserved",
                            {"bar": i,
                             "quote_distance": abs(_old_entry - _close_for_order)})
                    except Exception:
                        pass
        # EXEC-TYPE CORRECTION (user directive, Dec 2026): a path can stamp a
        # resting order on the WRONG side of the tape -- a STOP where the quote
        # sits on the retrace side (so it can never trigger) or a LIMIT where
        # the quote sits beyond the tape (a breakout that needs to trigger on
        # strength). Geometry decides the type, never the builder's label:
        #   at the close           -> MARKET
        #   retrace side (LONG<close / SHORT>close) -> LIMIT
        #   breakout side (LONG>close / SHORT<close) -> STOP
        # This runs after every refinement so the shipped label matches the
        # price the relay actually has to work.
        try:
            if (_order_kind in ("LIMIT", "STOP")
                    and np.isfinite(_close_for_order)
                    and not bool(trade.get("p1_staged", False))):
                _epf = float(ep)
                _dpx = _epf - float(_close_for_order)
                if abs(_dpx) <= 0.02:
                    _want = "MARKET"
                elif direction == "LONG":
                    _want = "LIMIT" if _dpx < 0 else "STOP"
                else:
                    _want = "LIMIT" if _dpx > 0 else "STOP"
                if _want != _order_kind:
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"EXEC-TYPE CORRECTED {_order_kind}->{_want}: "
                                f"{_path} {direction} entry {_epf:.2f} vs "
                                f"close {_close_for_order:.2f} -- geometry "
                                "decides the order type", {"bar": i})
                        except Exception:
                            pass
                    _order_kind = _want
        except Exception:
            pass
        if _order_kind in ("MARKET", "LIMIT", "STOP"):
            trade["execution_type"] = _order_kind
            # Keep the historical alias synchronized. Several consumers still
            # accept `exec_kind`; leaving it stale can undo a late refinement.
            trade["exec_kind"] = _order_kind

        # Do not add a worse market entry to the same path/campaign while its
        # better-priced staged limit is still working. The earlier limit is
        # the active expression of this opportunity; this is not a general
        # one-position gate and does not suppress other paths or levels.
        try:
            if (memory is not None and direction in ("LONG", "SHORT")
                    and _order_kind == "MARKET"
                    and not bool(trade.get("p1_staged", False))):
                _better_stage = memory.better_unfilled_staged_limit(
                    direction, ep, atr, risk,
                    path=str(trade.get("setup_path", "")), bar=i, df=df)
                if _better_stage is not None:
                    memory.log_defect(
                        f"BETTER-STAGED-LIMIT kept {direction} market add "
                        f"{ep:.2f} from {trade.get('setup_path', '?')}; "
                        f"same-path limit {_better_stage['entry']:.2f} "
                        f"(bar {_better_stage['bar']}, "
                        f"age {_better_stage['age_bars']}) is still unfilled",
                        {"bar": i, "stage": dict(_better_stage)})
                    return None
        except Exception:
            pass
        # FINAL LEVEL TP BANK: a level-locked plan is banked at 1.6R, not
        # re-extended by legacy layers.  This is the last write before the
        # campaign/book record, so the recorded triple is the shipped one.
        try:
            if direction in ("LONG", "SHORT"):
                _fl_risk = abs(ep - sl)
                _fl_cap = ep + (1.6 * _fl_risk if direction == "LONG"
                                else -1.6 * _fl_risk)
                _fl_beyond = (tp > _fl_cap + 1e-9 if direction == "LONG"
                              else tp < _fl_cap - 1e-9)
                if _fl_risk > 1e-9 and _fl_beyond:
                    tp = _fl_cap
                    trade["take_profit"] = round(tp, 2)
                    trade["structural_rr"] = round(
                        abs(tp - ep) / _fl_risk, 3)
                    if trade.get("tp_fill_wait") is not None:
                        try:
                            trade["tp_fill_wait"] = float(tp)
                        except Exception:
                            pass
                    trade["honesty_note"] = (
                        (trade.get("honesty_note", "") +
                         " LEVEL_TP_1.6R").strip())
        except Exception:
            pass
        # ── UNIVERSAL H4-RECONCILE (Dec 3-4 policy, final gate) ──────────
        # A countertrend fade against a strong H4 trend (dir_bias >= 0.65
        # against UP / <= 0.35 against DOWN) is CONVERTED to the with-trend
        # side at the same level: the level the fade was betting on becomes
        # the breakout trigger (STOP through it), the stop flips to the
        # level's opposite side (tighter structural stop; SL widening
        # banned, never used), one continuation target. When the intraday
        # auction is a RANGE the fade keeps its countertrend trade (no
        # forcing trend trades into chop). The thrust aftermath's own
        # conversions already ran upstream; by this point a converted trade
        # is with-trend and skips this block naturally.
        try:
            if (not os.environ.get("ATLAS_NO_H4REC")
                    and direction in ("LONG", "SHORT") and "dir_bias" in df.columns
                    and 0 <= i < len(df)):
                _bias = float(_sg(df, "dir_bias", i))
                _fade_up = direction == "SHORT" and _bias >= 0.65
                _fade_dn = direction == "LONG" and _bias <= 0.35
                if _fade_up or _fade_dn:
                    _trend_side = 1.0 if _fade_up else -1.0
                    _h4_dir = "LONG" if _fade_up else "SHORT"
                    # intraday auction must actually be directional in the
                    # H4 side (the range gate): mode read + 12-bar net
                    _mode = str(_sg(df, "mkt_mode", i)) \
                        if "mkt_mode" in df.columns else "RANGE"
                    _cl12 = float(df["close"].iloc[i]) - \
                        float(df["close"].iloc[max(0, i - 12)])
                    _auction_dir = ((_mode in ("TREND_UP", "TREND_DOWN")
                                     and ((_mode == "TREND_UP" and _cl12 > 0)
                                          or (_mode == "TREND_DOWN" and _cl12 < 0)))
                                    or (_trend_side * _cl12 >= 1.5 * atr))
                    if _auction_dir:
                        _lvl = float(ep)  # the fade's own level
                        _cl_now = float(_sg(df, "close", i))
                        if _fade_up:
                            _ep_new = _lvl
                            _stop_new = (float(np.min(df["low"].iloc[max(0, i - 5):i + 1]))
                                         - 0.15 * atr)
                            _ep_ok = _cl_now < _ep_new
                        else:
                            _ep_new = _lvl
                            _stop_new = (float(np.max(df["high"].iloc[max(0, i - 5):i + 1]))
                                         + 0.15 * atr)
                            _ep_ok = _cl_now > _ep_new
                        if _ep_ok:
                            _risk_new = abs(_ep_new - _stop_new)
                            if 0.40 * atr <= _risk_new <= 1.60 * atr:
                                _tp_new = _cl_now + _trend_side * max(
                                    1.5 * atr, 1.3 * _risk_new)
                                _tp_new = min(_tp_new, _ep_new + _trend_side * 3.0 * _risk_new)
                                _ok_geom = (
                                    (_trend_side > 0 and _stop_new < _ep_new < _tp_new)
                                    or (_trend_side < 0 and _tp_new < _ep_new < _stop_new))
                                if _ok_geom:
                                    direction = _h4_dir
                                    ep, sl, tp = _ep_new, _stop_new, float(_tp_new)
                                    trade["direction"] = _h4_dir
                                    trade["entry_price"] = round(float(ep), 2)
                                    trade["stop_loss"] = round(float(sl), 2)
                                    trade["take_profit"] = round(float(tp), 2)
                                    trade["execution_type"] = "STOP"
                                    trade["exec_kind"] = "STOP"
                                    trade["entry_kind"] = "H4_RECONCILE_CONVERT"
                                    trade["honesty_note"] = (
                                        (trade.get("honesty_note", "")
                                         + " H4_RECONCILE").strip())
                                    if memory is not None:
                                        try:
                                            memory.log_defect(
                                                f"H4-RECONCILE convert: fade "
                                                f"{_trend_side > 0 and 'SHORT' or 'LONG'} "
                                                f"against H4 bias {_bias:.2f} with a "
                                                f"directional auction -> with-trend "
                                                f"{_h4_dir} STOP {_ep_new:.2f} SL "
                                                f"{_stop_new:.2f} TP {_tp_new:.2f}",
                                                {"bar": i})
                                        except Exception:
                                            pass
        except Exception:
            pass
        # ── FINAL EXTREME-SANITY (Dec 3-4 round) ─────────────────────────
        # (a) RESTORE: clearance/cluster styling can push a stop INSIDE a
        #     defended session extreme (Dec 4 08:45: the stop landed above
        #     the defended low it was honouring). The invalidation is the
        #     extreme: restore it just beyond (+0.15 ATR). If the restored
        #     risk breaches the 1.6 ATR cap the trade DECLINES with a
        #     logged defect -- never silently widened risk.
        # (b) DECISION-BAR STOP: a MARKET entry whose stop sits INSIDE the
        #     decision bar's own range pays for a move that already printed
        #     (Dec 4 00:00 SL inside its own signal bar). Decline, logged.
        try:
            if direction in ("LONG", "SHORT") and 0 <= i < len(df):
                _fs = 1.0 if direction == "LONG" else -1.0
                _sl_f = float(sl)
                _d0f = pd.to_datetime(df["datetime"], utc=True).iloc[i].date()
                _mbf = (pd.to_datetime(df["datetime"], utc=True).dt.date == _d0f).to_numpy()
                _sbf = int(np.argmax(_mbf)) if _mbf.any() else 0
                _sess_lo = float(np.min(df["low"].to_numpy(float)[_sbf:i + 1]))
                _sess_hi = float(np.max(df["high"].to_numpy(float)[_sbf:i + 1]))
                _risk_f = abs(float(ep) - _sl_f)
                if (_fs > 0 and _sl_f > _sess_lo
                        and (_sl_f - _sess_lo) < 0.60 * atr):
                    _sl_new = _sess_lo - 0.15 * atr
                    _risk_new = abs(float(ep) - _sl_new)
                    if 0.40 * atr <= _risk_new <= 1.60 * atr and _risk_new >= _risk_f - 1e-9:
                        sl = _sl_new
                        trade["stop_loss"] = round(float(sl), 2)
                        trade["honesty_note"] = ((trade.get("honesty_note", "")
                                                  + " DEFENDED_EXTREME_RESTORE").strip())
                    elif not (str(trade.get("setup_path", "")) == "M5_MICRO_RECLAIM"):
                        if memory is not None:
                            memory.log_defect(
                                f"EXTREME-SANITY declined {_path} {direction}: "
                                f"stop {_sl_f:.2f} inside the defended low "
                                f"{_sess_lo:.2f}, restore risk {_risk_new/atr:.2f} ATR",
                                {"bar": i})
                        return None
                elif (_fs < 0 and _sl_f < _sess_hi
                        and (_sess_hi - _sl_f) < 0.60 * atr):
                    _sl_new = _sess_hi + 0.15 * atr
                    _risk_new = abs(_sl_new - float(ep))
                    if 0.40 * atr <= _risk_new <= 1.60 * atr and _risk_new >= _risk_f - 1e-9:
                        sl = _sl_new
                        trade["stop_loss"] = round(float(sl), 2)
                        trade["honesty_note"] = ((trade.get("honesty_note", "")
                                                  + " DEFENDED_EXTREME_RESTORE").strip())
                    elif not (str(trade.get("setup_path", "")) == "M5_MICRO_RECLAIM"):
                        if memory is not None:
                            memory.log_defect(
                                f"EXTREME-SANITY declined {_path} {direction}: "
                                f"stop {_sl_f:.2f} inside the defended high "
                                f"{_sess_hi:.2f}, restore risk {_risk_new/atr:.2f} ATR",
                                {"bar": i})
                        return None
                # (b) MARKET stop inside the decision bar's own range
                _kind_f = str(trade.get("execution_type", trade.get("exec_kind", "")) or "MARKET").upper()
                if _kind_f == "MARKET":
                    _bar_lo = float(df["low"].iloc[i])
                    _bar_hi = float(df["high"].iloc[i])
                    if _bar_lo <= _sl_f <= _bar_hi and abs(_sl_f - float(ep)) > 1e-9:
                        if memory is not None:
                            memory.log_defect(
                                f"EXTREME-SANITY declined {_path} {direction}: "
                                f"MARKET stop {_sl_f:.2f} inside the decision "
                                f"bar {_bar_lo:.2f}-{_bar_hi:.2f}", {"bar": i})
                        return None
        except Exception:
            pass
        # STOP FLOOR (Dec 2026 forensics, Dec 3 21:45): refuse a stop < 1.0
        # ATR when the decision bar's range >= 0.8 ATR. A sub-1-ATR stop on
        # a compressing tape sits inside the noise it should sit outside of.
        try:
            _i = min(int(i), len(df) - 1)
            _i = max(0, _i)
            _recent_hi = float(df["high"].iloc[max(0, _i - 3):_i + 1].max())
            _recent_lo = float(df["low"].iloc[max(0, _i - 3):_i + 1].min())
            _bar_range = _recent_hi - _recent_lo
            _risk_now = abs(ep - sl)
            if (_risk_now < 1.0 * atr and _bar_range >= 0.8 * atr
                    and memory is not None):
                memory.log_defect(
                    f"STOP-FLOOR rejected {direction}: risk {_risk_now:.2f} < "
                    f"1.0 ATR on a {_bar_range/atr:.2f}-ATR bar",
                    {"bar": i})
                return None
        except Exception:
            pass
        # CHURN GUARD (Dec 2026 forensics, Dec 3 22:30/23:15): no new entry
        # within 0.5 ATR of an entry shipped in the last 4 bars, regardless
        # of direction.
        try:
            if (memory is not None and memory.is_churn(ep, atr, bar=i)):
                memory.log_defect(
                    f"CHURN-GUARD rejected {direction} @ {ep:.2f}: within "
                    f"0.5 ATR of a recent entry", {"bar": i})
                return None
        except Exception:
            pass
        # ZONE-CAMPAIGN FIRE (Oct 2): a shipped non-A/V trade opens its
        # campaign HERE — the geometry the relay actually holds, which after
        # a STAGED-CLUSTER-ENTRY is the staged (translated) triple.
        try:
            if (memory is not None and direction in ("LONG", "SHORT")
                    and str(trade.get("setup_path", "")) != "AV_SWEEP"):
                memory.zone_campaign_open(
                    direction, ep, sl, tp,
                    path=str(trade.get("setup_path", "")), bar=i)
        except Exception:
            pass
        # ── POSITION BOOK FIRE (v45 STEP 1) ───────────────────────────────
        # The trade SHIPPED: it is now the live position the book tracks.
        # Deliberately placed AFTER every geometry/price refinement above so
        # the record carries the FINAL triple the relay actually holds --
        # the same discipline zone_campaign_open follows one block up.
        try:
            if (memory is not None and direction in ("LONG", "SHORT")):
                memory.note_open(
                    direction, ep, sl, tp, i,
                    path=str(trade.get("setup_path", "")),
                    execution_type=_order_kind,
                    bar_time=str(df["datetime"].iloc[i]))
        except Exception:
            pass
        return trade
    except Exception as exc:
        # A gate that cannot validate the triple must not ship it.  Fail-open
        # here silently bypassed every contract when a single optional feature
        # was missing or malformed.
        if memory is not None:
            try:
                memory.log_defect(
                    f"FINAL-GATE ERROR rejected "
                    f"{trade.get('setup_path', '?') if isinstance(trade, dict) else '?'} "
                    f"— {type(exc).__name__}: {exc}",
                    {"bar": int(trade.get("bar_idx", 0))
                     if isinstance(trade, dict) else None})
            except Exception:
                pass
        return None


def _remember_bounce_join_stage(memory, trade: dict, bar: int) -> bool:
    """Persist an emitted BOUNCE_JOIN limit as a live signal recommendation.

    This is strategy state, not venue order management. It lets the existing
    better-unfilled-limit check keep a later, worse same-path market add from
    stacking on top of the patient setup already emitted.
    """
    if (memory is None or not isinstance(trade, dict)
            or str(trade.get("setup_path", "")) != "BOUNCE_JOIN"
            or str(trade.get("execution_type", "")).upper() != "LIMIT"):
        return False
    try:
        memory.record_staged_limit(
            str(trade["direction"]), float(trade["entry_price"]),
            float(trade["take_profit"]), bar=int(bar), path="BOUNCE_JOIN")
        return True
    except Exception:
        return False


def _pending_trade_thesis_level(trade: dict) -> float | None:
    """Return the actual retested A/V boundary for a resting AV_SWEEP LIMIT.

    A/V limits stand on the newly formed/retested A/V level, not the older
    manipulation level. Other paths must supply their own causal boundary;
    do not infer one from an unrelated price.
    """
    if not isinstance(trade, dict):
        return None
    path = str(trade.get("setup_path", "")).upper()
    if path != "AV_SWEEP":
        return None
    value = trade.get("av_new_level")
    try:
        result = float(value)
        return result if np.isfinite(result) and result != 0.0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _record_pending_trade_limit(memory, trade: dict, bar: int) -> bool:
    """Persist a shipped LIMIT and its strategy-defined invalidation boundary."""
    if (memory is None or not isinstance(trade, dict)
            or str(trade.get("execution_type", "")).upper() != "LIMIT"):
        return False
    try:
        memory.record_staged_limit(
            str(trade["direction"]), float(trade["entry_price"]),
            float(trade["take_profit"]), bar=int(bar),
            path=str(trade.get("setup_path", "")),
            thesis_level=_pending_trade_thesis_level(trade))
        return True
    except (KeyError, TypeError, ValueError, OverflowError):
        return False

def _m5_grouped_leg_can_challenge(baseline: dict | None,
                                  candidate: dict | None) -> bool:
    """Keep same-side and patient baseline ideas; challenge only a bad quote."""
    if not isinstance(candidate, dict):
        return False
    if baseline is None:
        return True
    baseline_direction = str(baseline.get("direction", "")).upper()
    candidate_direction = str(candidate.get("direction", "")).upper()
    baseline_order = str(baseline.get("execution_type", "")).upper()
    return (candidate_direction in ("LONG", "SHORT")
            and candidate_direction != baseline_direction
            and baseline_order in ("MARKET", "STOP"))


def _m5_grouped_leg_candidate(df, i: int, memory=None,
                             against_trade: dict | None = None):
    """Finalize the causal M5 alternatives without hiding a valid setup.

    This is signal state only. It does not query venue status or submit,
    cancel, or manage an order. Call only after the router has decided this
    independent candidate is eligible to ship, so a rejected alternative
    cannot mutate the position book or staged-signal memory. The grouped
    displacement/retest remains first choice; when that pattern is absent or
    ineligible, a separately confirmed closed-5M sweep/reclaim may fill an
    empty slot or challenge only an opposing at-market quote. Same-side setups
    and explicitly staged LIMITs retain priority.
    """
    try:
        from .rejection_5m import get_5m_frame
        from .level_reaction import build_m5_grouped_leg_retest_trade
        raw = build_m5_grouped_leg_retest_trade(df, int(i), get_5m_frame())
        if (raw is not None
                and _m5_grouped_leg_can_challenge(against_trade, raw)):
            final = _final_rr_gate(dict(raw), df, memory)
            if final is not None:
                if memory is not None:
                    try:
                        memory.record_staged_limit(
                            str(final["direction"]), float(final["entry_price"]),
                            float(final["take_profit"]), bar=int(i),
                            path="M5_GROUPED_LEG_RETEST",
                            thesis_level=final.get("m5_breakout_level"))
                        memory.record_campaign_fire(
                            str(final["direction"]), float(final["entry_price"]),
                            bar=int(i))
                        memory.log_defect(
                            "M5 grouped-leg retest promoted: "
                            f"{final['direction']} LIMIT {final['entry_price']:.2f} "
                            f"SL {final['stop_loss']:.2f} TP {final['take_profit']:.2f}; "
                            f"{final.get('price_action_reason', '')}",
                            {"bar": int(i),
                             "m5_impulse_start": final.get("m5_impulse_start"),
                             "m5_impulse_end": final.get("m5_impulse_end"),
                             "m5_retest_end": final.get("m5_retest_end")})
                    except Exception:
                        pass
                return final

        # The reclaim is a distinct pattern, not a relaxed grouped-leg test:
        # a confirmed local sweep, reclaim, body-led response, structural stop,
        # and already-visible 15M objective are independently required by its
        # builder. This fallback also runs when no other setup exists, which
        # makes it additive instead of using it only as a veto/replacement.
        return _m5_micro_reclaim_candidate(
            df, int(i), memory=memory, against_trade=against_trade)
    except Exception:
        return None


def _m5_micro_reclaim_candidate(df, i: int, memory=None,
                                against_trade: dict | None = None,
                                df5=None):
    """Build a causal 5M sweep/reclaim signal for an empty or contested slot.

    Same-side signals and patient LIMITs are left alone. An opposite candidate
    can be challenged only when it is quoted at the live 15M close; with no
    baseline, the confirmed reclaim is allowed to add an opportunity.
    """
    try:
        from .level_reaction import build_m5_micro_reclaim_trade
        if df5 is None:
            from .rejection_5m import get_5m_frame
            df5 = get_5m_frame()
        raw = build_m5_micro_reclaim_trade(df, int(i), df5)
        if raw is None:
            return None
        if (against_trade is not None
                and not _m5_reclaim_opposes_market_av(
                    df, int(i), against_trade, raw)):
            return None
        final = _final_rr_gate(dict(raw), df, memory)
        if final is None:
            return None
        if memory is not None:
            try:
                memory.log_defect(
                    "M5 micro-reclaim promoted as an additive structural setup: "
                    f"{final['direction']} MARKET {final['entry_price']:.2f} "
                    f"SL {final['stop_loss']:.2f} TP {final['take_profit']:.2f}; "
                    f"{final.get('price_action_reason', '')}",
                    {"bar": int(i),
                     "m5_pivot_time": final.get("m5_pivot_time"),
                     "m5_pivot_price": final.get("m5_pivot_price"),
                     "replaced_path": (against_trade or {}).get("setup_path", "")})
                memory.record_campaign_fire(
                    str(final["direction"]), float(final["entry_price"]),
                    bar=int(i))
            except Exception:
                pass
        return final
    except Exception as exc:
        if memory is not None:
            try:
                memory.log_defect(
                    f"M5 micro-reclaim alternative unavailable: "
                    f"{type(exc).__name__}", {"bar": int(i)})
            except Exception:
                pass
        return None


def _m5_climax_market_alternative(df, i: int, climax: dict,
                                  memory=None):
    """Allow closed-5M structure to challenge a market-executable climax.

    A climax detector can describe a retrace anchor as a LIMIT, but the common
    order contract treats a quote inside the relay's market band as a MARKET
    entry and re-anchors it to the live close. Compare against that actual
    executable quote. Genuine patient LIMITs outside the band are not
    displaced; this also covers a body-confirmed velocity rollover.
    """
    if not isinstance(climax, dict):
        return None
    try:
        direction = str(climax.get("direction", "")).upper()
        entry = float(climax.get("entry", np.nan))
        close = float(_sg(df, "close", int(i)))
        if not np.isfinite([entry, close]).all():
            return None
        market_band = (
            (direction == "LONG" and close - 5.0 <= entry <= close + 0.01)
            or (direction == "SHORT" and close - 0.01 <= entry <= close + 5.0))
        if not market_band:
            return None
    except Exception:
        return None
    baseline = {
        "direction": direction,
        # This is the price the signal contract will actually execute at after
        # market-band re-anchoring, not the detector's nominal retrace anchor.
        "entry_price": close,
        "execution_type": "MARKET",
        "setup_path": "AV_SWEEP",
    }
    return _m5_grouped_leg_candidate(
        df, int(i), memory, against_trade=baseline)

def _refine_bounce_join_with_m5_retest(df, i: int, trade: dict,
                                      df5) -> dict | None:
    """Move an existing BOUNCE_JOIN limit to a confirmed 5M retest shelf.

    This is deliberately an entry refinement, not a new setup or a veto. The
    existing BOUNCE_JOIN stop and target are preserved verbatim; the limit is
    adjusted only when a closed-5M breakout/retest shelf is same-direction,
    closer to the current close, and still on the valid limit side of price.
    The ordinary final geometry gate runs after this helper.
    """
    if (not isinstance(trade, dict) or str(trade.get("setup_path", ""))
            != "BOUNCE_JOIN"
            or str(trade.get("execution_type", "")).upper() != "LIMIT"
            or str(trade.get("entry_kind", "")) == "BJ_COUNTER_CONVERT"
            or bool(trade.get("p1_staged", False))):
        return None
    try:
        from .level_reaction import build_m5_reclaim_retest_limit
        retest = build_m5_reclaim_retest_limit(df, int(i), df5)
        if not retest:
            return None
        direction = str(trade.get("direction", "")).upper()
        if direction != str(retest.get("direction", "")).upper():
            return None
        close = float(_sg(df, "close", int(i)))
        old_entry = float(trade["entry_price"])
        new_entry = float(retest["entry_price"])
        atr5 = float(retest.get("m5_atr", 0.0))
        if not np.isfinite([close, old_entry, new_entry, atr5]).all() or atr5 <= 0:
            return None
        improvement_floor = max(0.10 * atr5, 0.10)
        if direction == "LONG":
            valid_limit = new_entry < close - 0.01
            better_shelf = new_entry > old_entry + improvement_floor
        elif direction == "SHORT":
            valid_limit = new_entry > close + 0.01
            better_shelf = new_entry < old_entry - improvement_floor
        else:
            return None
        old_distance = abs(close - old_entry)
        new_distance = abs(close - new_entry)
        if (not valid_limit or not better_shelf
                or old_distance - new_distance < improvement_floor
                or new_distance > 0.20 * atr5):
            return None

        # The existing thesis must still have valid, positive geometry at the
        # improved entry. Do not widen the stop or shrink the objective here.
        stop = float(trade["stop_loss"])
        target = float(trade["take_profit"])
        if direction == "LONG":
            if not stop < new_entry < target:
                return None
        elif not target < new_entry < stop:
            return None
        risk = abs(new_entry - stop)
        reward = abs(target - new_entry)
        if risk <= 1e-9 or reward / risk < 1.2:
            return None

        refined = dict(trade)
        refined["entry_price"] = new_entry
        refined["execution_type"] = "LIMIT"
        refined["entry_kind"] = "M5_RECLAIM_RETEST_LIMIT"
        refined["m5_pivot_time"] = retest["m5_pivot_time"]
        refined["m5_pivot_price"] = retest["m5_pivot_price"]
        refined["m5_breakout_time"] = retest["m5_breakout_time"]
        refined["m5_breakout_edge"] = retest["m5_breakout_edge"]
        refined["m5_retest_shelf"] = new_entry
        refined["m5_atr"] = atr5
        refined["m5_body_force_atr"] = retest["m5_body_force_atr"]
        refined["m5_leg_efficiency"] = retest["m5_leg_efficiency"]
        refined["m5_retest_depth_atr"] = retest["m5_retest_depth_atr"]
        refined["entry_refinement"] = retest["price_action_reason"]
        refined["entry_refinement_old_price"] = old_entry
        refined["entry_refinement_rr"] = round(reward / risk, 3)
        refined["p1_entry_refined_by_m5_retest"] = bool(
            trade.get("p1_applied", False))
        return refined
    except Exception:
        return None

_BJ_MAX_TOUCHES = 6      # PLAN 27.3: >=6 approaches means the level is spent
_BJ_PD_BARS = 96         # prior-day / 24h liquidity reference window


def _bounce_join_trade(df: pd.DataFrame, i: int, memory=None):
    """BOUNCE_JOIN Ã¢â‚¬â€ the trend-join entry, built from the bounce geometry.

    WHY THIS EXISTS (v46, user directive: "the bot needs to be able to detect
    and capitalise bounces like the bounce script... AND on a mostly one
    direction day be able to join the trend with the right logic").

    The bot already SAW every one of sep29's bounces Ã¢â‚¬â€ it just acted on them
    backwards. At 04:45 it opened a SWING_ZONE SHORT at 4127.11, which is
    the 04:30 bounce LOW; the bounce script bought the reclaim there at
    4127.60. Same price, opposite decision. Blocking the fade was not the
    answer, because on sep29 the fade was the ONLY thing offered at that
    low and a flat is a missed 4.66R.

    GEOMETRY Ã¢â‚¬â€ the bounce script's own honesty rule, not a new invention:
      * bar j is a confirmed pivot extreme (the extreme of j-1..j+1). It is
        knowable ONLY at j+1's close, so j+1 IS the signal bar and nothing
        after i is read. Same past-only contract as bounce_benchmark_*.py.
      * bar j+1 closed back above (below) the extreme Ã¢â‚¬â€ the reclaim.
      * entry  = the reclaim close, exactly what the script records
      * stop   = beyond the extreme by 0.5 ATR, the script's buffer
      * target = 3R. The script measured these bounces paying 1.48R-8.87R,
        so 3R sits inside the observed distribution rather than being
        picked to flatter the result.

    DIRECTION: the trend decides the side. A bounce is only taken WITH the
    session's leg (higher high AND higher low from the session low for a
    LONG, mirrored for a SHORT). This is the join the bot was missing: it
    has the pivot, it has the reclaim, and it was fading it.

    FIRES ONCE PER PIVOT: the signal bar is required to be exactly j+1, so
    there is no re-fire on subsequent bars and no state to carry.
    """
    try:
        _bj_why = "start"
        _bj_piv_ok = None
        _bj_touch_n = 0
        _bj_obj_r = 0.0
        trade_time_txt = "?"
        # The decision bar is the last CLOSED bar in live mode.  The old
        # `i >= len(df) - 1` guard rejected exactly that bar, so the path could
        # never fire in production even though it passed offline tests.
        if i < 4 or i >= len(df):
            _bj_why = "bar_out_of_range"
            return None
        j = i - 1                      # the pivot bar; i is its reclaim
        lo = df["low"].to_numpy(float)
        hi = df["high"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        atr = float(U.safe_get(df, "atr", i, 0.0))
        if not np.isfinite(atr) or atr <= 0:
            _bj_why = "atr_invalid"
            return None
        # FROZEN SIGNAL BAR (tape-verified, Oct 28): sep30 21:00 shorted a
        # 0.2-ATR bar inside four 0.1-0.2 ATR bars (a dead tape); the stop
        # distance was ~18x the current bar range and one expansion bar took
        # it. oct19 21:15 the same (0.1 ATR bar, stopped by the next
        # expansion). A bar that has not travelled has not decided anything:
        # no join. The winners on those tapes (oct19 22:15, 0.6 ATR) clear it.
        _bj_sig_rng = float(_sg(df, "high", i)) - float(_sg(df, "low", i))
        if _bj_sig_rng < 0.35 * atr:
            if memory is not None:
                try:
                    memory.log_defect(
                        f"BOUNCE_JOIN refused {str(df['datetime'].iloc[i])[:16]} "
                        f"frozen_signal_bar rng={_bj_sig_rng:.2f}/{atr:.2f} ATR",
                        {"bar": int(i)})
                except Exception:
                    pass
            return None

        # the trend: which side is the session leg travelling?
        _dt = pd.to_datetime(df["datetime"], utc=True)
        _isd = (_dt.dt.date == _dt.iloc[i].date()).to_numpy()
        _s = int(np.argmax(_isd)) if _isd.any() else 0
        if i - _s < 6:
            _bj_why = "session_too_short"
            return None                # too early in the session to have a leg
        _slo, _shi = lo[_s:i + 1], hi[_s:i + 1]
        _jl = int(np.argmin(_slo))
        _jh = int(np.argmax(_shi))
        # â”€â”€ v47e: THE SESSION-LEG READ WAS CRASHING, NOT DECIDING â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # The two slices below are EMPTY whenever the session's extreme sits at
        # the CURRENT bar â€” and calling .max()/.min() on an empty slice raises
        # ValueError. The bare `except Exception: return None` at the end of
        # this function swallowed it, so the engine reported "no opportunity"
        # for a bar where the opportunity was enormous.
        #
        # MEASURED (probe_bj_exception.py, production vs the same logic with
        # the handler lifted):
        #     sep28 bar 203  benchmark SHORT 19.85R
        #       production _bounce_join_trade -> None
        #       *** ValueError: zero-size array to reduction operation maximum
        #           which has no identity ***   (opportunity.py:53 in-function)
        #     with every precondition satisfied and risk 1.51 ATR, inside the
        #     [0.30, 2.00] band. The trade was always going to fire; a
        #     ValueError said there was nothing there.
        #
        # This is the SAME defect class Session 13 fixed for
        # `LevelType.SWH/SWL` ("scan_bar died at bar 3 inside a try/except ->
        # registry ended with 19 levels -> AV funnel starved all day"). It was
        # never found here because a crash inside a signal builder is
        # indistinguishable from "no signal" in every summary this project
        # prints. That is why sep28 - the -132.78 crash day - shipped so few
        # trades: the one path built to catch a pivot-and-reclaim was
        # throwing away its own best bars.
        #
        # THE FIX is the structural read the docstring always described: an up
        # leg is a HIGHER HIGH and a HIGHER LOW after the session low. When
        # the session low IS the current bar there is nothing after it yet, so
        # the leg is undecided â€” not down. Both sides default to unavailable
        # rather than crashing, and the caller then simply finds no join,
        # which is the honest answer for an undecided leg.
        _after_lo = _slo[_jl + 1:]
        _after_hi = _shi[_jl + 1:]
        _pre_hi = _shi[:_jl + 1]
        _up = bool(_after_hi.size and _after_hi.max() > _pre_hi.max()
                   and _after_lo.min() > _slo[_jl])
        _dn_lo = _slo[_jh + 1:]
        _dn_hi = _shi[_jh + 1:]
        _pre_lo = _slo[:_jh + 1]
        _dn = bool(_dn_lo.size and _dn_lo.min() < _pre_lo.min()
                   and _dn_hi.max() < _shi[_jh])
        # Both legs true means the session has already made a higher high
        # AND a lower low -- rotation, not a staircase.  A join needs one
        # intact leg; choosing whichever side the loop reaches first is how
        # a chop bar becomes a random entry.
        if _up and _dn:
            _bj_why = "session_rotation_no_join"
            return None

        ep = float(cl[i])
        try:
            trade_time_txt = str(_sg(df, "datetime", i))[:16]
        except Exception:
            trade_time_txt = str(i)
        # FAILED-BREAKDOWN RECLAIM (Oct 28, user-approved conversion):
        # while the session's broken support has been reclaimed by a
        # displacement close, a SHORT join at a local lower-high is the
        # contradicted side -- the same tape offers the reclaim continuation
        # long via trading_engine/reclaim_cont.py. Suppress the fade so the
        # book does not take it first; the continuation gets its own path.
        _reclaim_up = False
        try:
            from .reclaim_cont import short_fade_contradicted as _sfc
            _reclaim_up = bool(_sfc(df, i))
        except Exception:
            _reclaim_up = False
        for side in ("LONG", "SHORT"):
            if side == "LONG" and not _up:
                _bj_why = "leg_no_long"
                continue
            if side == "SHORT" and not _dn:
                _bj_why = "leg_no_short"
                continue
            if side == "SHORT" and _reclaim_up:
                _bj_why = "reclaim_up_short_contradicted"
                continue
            # confirmed pivot at j + a genuine reclaim at i
            #
            # DEDUP IS THE POSITION BOOK'S JOB, deliberately. The bounce
            # script dedups on pivots it had already validated as live; that
            # check needs future bars, so copying it here is not honest. An
            # attempt to approximate it by scanning back over raw pivots was
            # tried and measured: it rejected the real sep29 bounces (04:30,
            # 07:00) and collapsed 29 raw firings to 2, because most raw
            # pivots are the ones the script throws away anyway. The book
            # already answers "am I exposed here" from the tape and is
            # covered by test_position_book.py; clusters of re-detections
            # (08:00 / 08:15 / 09:00 near 4140) are one open position, not
            # three signals.
            if side == "LONG":
                # BENCHMARK-EXACT CONFIRM (v46 audit): the bounce script
                # confirms the pivot with j-1, j, j+1 only, and j+1 IS this
                # signal bar -- its close is the reclaim entry. Reading
                # lo[j+2] read bar i+1's low (future data) and fired joins
                # on pivots the benchmark itself would reject (the signal
                # bar undercut the extreme -- a knife, not a bounce).
                #
                # FALSIFIED (measured, reverted): requiring the pivot to be a
                # higher low than the previous qualifying pivot killed the two
                # WINNING sep29 bounces (04:30 and 16:45, +13.94 and +21.08)
                # to save the one losing join (-8.57) -- net -21.45. Intraday
                # chop manufactures micro-pivots, so "previous pivot" is noise
                # rather than structure. Not re-added without a structural
                # (not micro) reference point.
                if not (lo[j] <= lo[j - 1] and lo[j] <= lo[j + 1]):
                    _bj_why = "no_pivot_low"
                    continue
                # JOIN STRUCTURE (Oct 28, twin-verified): the pullback pivot
                # must be a HIGHER low than the last confirmed 15M swing low
                # before it. Losers bought lower-low joins (sep18 12:30,
                # sep29 15:45); winners bought higher lows (sep17 03:00,
                # sep29 12:00). A lower-low join is buying a broken structure.
                _prior_sw = None
                for _jj in range(j - 2, _s - 1, -1):
                    if _jj < 1:
                        break
                    if lo[_jj] <= lo[_jj - 1] and lo[_jj] <= lo[_jj + 1]:
                        _prior_sw = float(lo[_jj])
                        break
                # A lower low that the signal close RECLAIMS is a
                # sweep-reclaim (sep17 03:00 +3.20: swept 4274.21 under the
                # 4279.59 swing low and closed 4282.78 above it). Only a
                # lower low the close FAILS to reclaim is a broken-structure
                # join (sep18 12:30: swept 4354.83 under 4371.77, closed
                # 4369.92 below it -> -1.00). One rule, zero winner cost.
                if (_prior_sw is not None and float(lo[j]) < _prior_sw - 1e-9
                        and float(ep) < _prior_sw - 1e-9):
                    _bj_why = "lower_low_join"
                    continue
                ext, buf = float(lo[j]), 0.5 * atr
                if not (ep > ext):
                    _bj_why = "entry_not_above_pivot"
                    continue
                # SINGLE-PRINT BASE -> CONVERT (Oct 29, BJ long pivot census
                # on the run frame): every winning BJ long sits on >=2 tests
                # within 0.15 ATR15 of its pivot (counts 2,2,2,3,3,4); both
                # losing longs are single prints (sep17 09:00 = 1, oct19
                # 08:15 = 1). On a DOWN session the same tape is the
                # with-trend short at the reclaim close (oct19 fell to 4137);
                # on an up session the join simply waits. Zero winner cost.
                try:
                    _nbase_bj = int(np.sum(
                        np.abs(lo[max(0, j - 8):j + 1] - lo[j]) <= 0.15 * atr))
                    if _nbase_bj < 2:
                        _s_open_bj = float(_sg(df, "open", _s)) if _s < len(df) else float(cl[i])
                        if float(ep) < _s_open_bj:
                            from .level_reaction import (
                                _trend_continuation_after_counter as _trend_conv)
                            _cv = _trend_conv(df, i, "SHORT", float(ep),
                                              hi[j:i + 1], lo[j:i + 1], atr, atr)
                            if _cv is not None:
                                _cv["setup_path"] = "BOUNCE_JOIN"
                                _cv["sweep_type"] = "BOUNCE_JOIN"
                                _cv["setup_scenario"] = "BOUNCE_JOIN"
                                _cv["entry_kind"] = "BJ_COUNTER_CONVERT"
                                return _cv
                        _bj_why = "single_print_base"
                        continue
                except Exception:
                    pass
                sl = ext - buf
            else:
                if not (hi[j] >= hi[j - 1] and hi[j] >= hi[j + 1]):
                    _bj_why = "no_pivot_high"
                    continue
                # Mirror of the long-side join structure: the pivot high must
                # be a LOWER high than the last confirmed swing high.
                _prior_swh = None
                for _jj in range(j - 2, _s - 1, -1):
                    if _jj < 1:
                        break
                    if hi[_jj] >= hi[_jj - 1] and hi[_jj] >= hi[_jj + 1]:
                        _prior_swh = float(hi[_jj])
                        break
                if (_prior_swh is not None
                        and float(hi[j]) > _prior_swh + 1e-9
                        and float(ep) > _prior_swh + 1e-9):
                    _bj_why = "higher_high_join"
                    continue
                ext, buf = float(hi[j]), 0.5 * atr
                if not (ep < ext):
                    _bj_why = "entry_not_below_pivot"
                    continue
                sl = ext + buf
            # ENTER THE RETREACE, NOT THE EXTENSION (v47k) -- both sides.
            #
            # THE MEASURED FACT (probe_recent_leg.py + probe_ext_win.py, every
            # BJ signal in v47i). BOUNCE_JOIN is a leg-continuation entry: it
            # buys a reclaim because the leg is running. It was firing on bars
            # where the leg had ALREADY RUN, so it bought the top of the move
            # instead of the level inside it.
            #
            # Normalised as the last 4 bars' move divided by the range those
            # same bars travelled through -- self-scaling, and deliberately NOT
            # ATR-normalised: the ATR version had to be discarded because one
            # sep18 winner read 12.76 ATR purely because its ATR had collapsed,
            # and normalising by it would have refused a +36.35.
            #
            #     winners  max +0.335     losers  min -1.402
            #     ext > 0.40 -> refuse  9 trades  -75.23   0 winners lost
            #     ext > 0.50 -> refuse  6 trades  -52.25   0 winners lost
            #     ext > 0.70 -> refuse  5 trades  -45.28   0 winners lost
            #
            # The 0.40-0.70 plateau loses ZERO winners, so this is not a
            # knife-edge. BOUNCE_JOIN PnL +328.29 -> +403.52 on the trades
            # that existed.
            #
            # IN TRADER TERMS: if the last four bars have already spent 40% of
            # their own range in my direction there is no retrace left to buy
            # -- I am chasing, and the reclaim that made this path legible has
            # already paid. That is the STRUCTURE lever, not a filter on
            # outcomes: it refuses a geometry that does not exist. Symmetric --
            # a SHORT entering a down move that has already run is the same
            # mistake.
            #
            # sep29 05:15 is the case that pinned this down. It read as a mild
            # UP session (+0.254 of range from the open) but the tape shows a
            # clear down leg 4139 -> 4125, a four-bar base, and the join buying
            # 4129.88 at the TOP of that base; the next bar took the base to
            # 4122.69 then ripped +16. A session-to-date measure called it a
            # long. The leg measure calls it an extension, which is what it was.
            if i >= 4:
                _w_h = df["high"].to_numpy(float)[i - 3:i + 1]
                _w_l = df["low"].to_numpy(float)[i - 3:i + 1]
                _w_rng = float(_w_h.max() - _w_l.min())
                if _w_rng > 0:
                    _ext = ((float(_sg(df, "close", i))
                             - float(_sg(df, "close", i - 4))) / _w_rng)
                    if side == "SHORT":
                        _ext = -_ext
                    # RETRACTED (v47k chain): the extension gate below was shipped on the
            # strength of probe_ext_win.py, which reported "winners max +0.335,
            # 0 winners lost" across the 0.40-0.70 plateau. The chain proved
            # that wrong: on sep17 alone the gate removed BJ 10:15 (+42.01) and
            # BJ 22:00 (+16.74), both winners, for +398.29 -> +339.55.
            #
            # WHY THE PROBE WAS WORTHLESS HERE, which is the transferable part:
            # that probe computed the extension from `cache/sep*_15m.csv` while
            # the engine computes it from the LOADED CONTEXT frame. The two are
            # not the same series -- for the same timestamp (sep17 10:15) the
            # cache gives ext = -0.407 and the engine gives +0.788. The ledger's
            # `bar_idx` is an index into the context, not the cache, so a probe
            # written against the cache was measuring different bars entirely.
            #
            # Every probe that aims to predict an engine edit must therefore
            # load the context the same way the engine does, or match on the
            # engine's own frame -- not the raw cache. That rule applies to
            # every probe in this repo written before this point.
            #
            # The idea is NOT disproven, it is UNVERIFIED, and it stays out
            # until a context-accurate probe reproduces the plateau. Setting the
            # bound above the reachable range disables the gate without deleting
            # the code or its reasoning.
            _BJ_MAX_EXTENSION = float("inf")

            # A LEVEL THAT HAS BEEN GROUND DOWN (v47k).
            #
            # THE CONCEPT. A level that has been TESTED many times has had its
            # resting orders consumed: each retest takes liquidity out of the
            # book, so by the sixth approach there is nothing left to push price
            # off it. A level touched once, by a market that walked away from
            # it, is unproven and therefore strong. This is the oldest idea in
            # the trading literature and the engine did not have it.
            #
            # IT IS NOT THE FALSIFIED "pivot vs previous pivot" NOTE ABOVE.
            # That compared one pivot to the PREVIOUS pivot and found chop
            # manufactures micro-pivots. This counts how many times PRICE CAME
            # BACK to the level, which measures liquidity depletion rather than
            # pivot size -- a different question, and the one the falsified
            # note itself asked to be answered before anything was re-added.
            #
            # MEASURED (probe_touch_count.py, engine frame, every resolved v47k
            # trade, scored per value because touch count is discrete):
            #
            #     touches  0   n=30  WR 56.7%   +469.17   (all five days)
            #     touches  1   n=14  WR 57.1%   +178.84
            #     touches  2   n= 9  WR 33.3%    +56.02
            #     touches  3   n= 3  WR 33.3%     -5.63
            #     touches  7   n= 1  WR  0.0%     -5.42   sep30
            #     touches  8   n= 1  WR  0.0%     +0.02   sep18
            #     touches 15   n= 1  WR  0.0%     -9.91   sep18
            #     touches 16   n= 1  WR  0.0%     -5.83   sep18
            #
            #     N  refused  pnl_refused  winners_lost   net
            #     5       6        -12.97             1   +12.97
            #     6       4        -21.14             0   +21.14
            #     8       3        -15.72             0   +15.72
            #    10       2        -15.74             0   +15.74
            #
            # At six touches: FOUR trades refused, ALL losers, ZERO winners
            # lost, and it spans three days and two paths (BOUNCE_JOIN and
            # STAIRCASE_REJOIN), so it is a mechanism rather than a special
            # case aimed at one trade. It is also not a knife-edge -- every cut
            # from 6 to 15 behaves the same way.
            #
            # WHY IT MATTERS MOST ON sep18. That day's two largest join losses
            # were 02:00 (-9.91, 15 touches) and 03:00 (-5.83, 16 touches) --
            # 85 minutes apart, on the SAME level. The benchmark recorded one
            # 22.79R leg there. The bot entered it twice, the second time on a
            # pool that had already been ground empty. That is not a bad trade
            # the second time, it is the same opportunity counted again, which
            # is precisely what a touch count knows and a pivot comparison does
            # not.
            #
            # The tolerance is a half-ATR band, the same width the engine
            # already uses for level contact elsewhere (the ASCENDING-FLOOR
            # pivot scan uses 0.15*ATR to de-duplicate pivots, FRESH-FLOOR uses
            # 0.15*ATR) scaled to "touched" rather than "is this a new pivot".
            _tc_tol = 0.5 * atr
            _tc_lo = max(0, j - 30)
            _tc_piv = float(lo[j] if side == "LONG" else hi[j])
            _tc_n = int(np.sum(
                (lo[_tc_lo:j + 1] >= _tc_piv - _tc_tol)
                & (hi[_tc_lo:j + 1] <= _tc_piv + _tc_tol)))
            _bj_touch_n = _tc_n
            if _tc_n >= _BJ_MAX_TOUCHES:
                # 5M REJECTION RE-ENTRY (v47s). A pivot that has been touched
                # _BJ_MAX_TOUCHES times is refused by the touch gate, which is
                # why the bot takes ONE shot at a level and leaves. The measured
                # evidence says the opposite is right: re-entries into a level
                # already traded today win at 79.3% against 43.9% for first
                # attempts (PLAN 27.3), and sep18's 14:00-15:45 block -- +187.51
                # of that day -- is entirely re-entries.
                #
                # So the gate is re-opened ONLY when the 5M sub-structure of the
                # signal bar carries a rejection pattern. Measured by the bot's
                # own candle library, stable across 5M windows 6/9/12/15:
                #
                #   SHOOTING_STAR  W 17.1% vs L 3.4%   (script wins >=5R 100%)
                #   LONG_LEGGED_DOJI  W 9.8% vs L 0.0%
                #   DOJI            W 9.8% vs L 0.0%
                #   HAMMER          W 7.3% vs L 0.0%
                #
                # THIS REMOVES NOTHING. First attempts (touch_n < gate) reach the
                # gate never and are untouched; only signals the touch gate was
                # already refusing can be re-admitted, and only with evidence.
                # Knowable at the 15M close -- the 5M bars composing the signal
                # bar are in the past. No lookahead, no second calendar (18.3).
                try:
                    from .rejection_5m import reentry_enabled, get_5m_frame
                    _f5 = get_5m_frame()
                    if _f5 is not None:
                        _ok, _why = reentry_enabled(
                            _f5, _sg(df, "datetime", i), _tc_n)
                        if _ok:
                            _bj_why = _why
                        else:
                            _bj_why = f"touch_{_tc_n}"
                            continue
                    else:
                        _bj_why = f"touch_{_tc_n}"
                        continue
                except Exception:
                    _bj_why = f"touch_{_tc_n}"
                    continue

            # ------------------------------------------------------------------
            # ------------------------------------------------------------------
            # ANTICIPATORY LIMIT -- the general entry primitive (replaces P1).
            #
            # THE PROBLEM.  The generator decides once per closed 15M bar and
            # then takes whatever price is on screen.  When the approach into
            # that price is still extending, price keeps travelling IN THE
            # TRADE'S FAVOUR inside the blind spot between decision bars and
            # the bot never re-analyses it.  A limit resting deeper catches
            # that dip without the bot being awake -- which is the whole point
            # of a resting order.
            #
            # IT IS NOT A FORECAST AND NOT AN OFFSET.  trading_engine/
            # anticipatory_limit.py places the order on evidence: an exhaustion
            # read over the final approach candles, a REAL unswept liquidity
            # pool just past the touch when one exists, and a calibrated
            # penetration depth only when it does not.  It fires on 74 of 261
            # BJ LONG signals; the other 187 keep the reclaim close untouched.
            #
            # MEASURED, chronological split, train 2026-09-02..09-16 / test
            # 2026-09-17..09-30, unfilled scored 0:
            #
            #     reclaim close   E[R]/sig +0.6718   fill 100.0%
            #     anticipatory    E[R]/sig +1.1678   fill  82.6%    +73.8%
            #     11 better / 5 worse / 4 unfilled
            #
            # WHY THE OLD P1 FAILED AND THIS DOES NOT: P1 put a limit below
            # price on EVERY signal and asked the market to come back. That is
            # a constant offset buying fill risk, and the corpus showed the
            # loss getting worse the shallower the limit -- the signature of
            # opportunity cost. Here the evidence gate means most signals keep
            # their entry, and the ones that wait have a identified reason to.
            #
            # GENERAL: this is a primitive. Any path that enters at a reclaim
            # close or a current touch can call anticipate(); CRT's own wick
            # limit is the same idea already specialised.
            # ------------------------------------------------------------------
            _ant_depth = 0.0
            _ant_why = "ant_off"
            _ant_applied = False
            from . import config as _pcfg
            try:
                from . import config as _ant_cfg
                if getattr(_ant_cfg, "ANTICIPATORY_ENABLED", True):
                    from .anticipatory_limit import anticipate as _anticipate
                    _antr = _anticipate(df, i, side, atr)
                    _ant_why = _antr.get("evidence", "?")
                    if _antr.get("entry") is not None and side == "LONG":
                        _a_ep = float(_antr["entry"])
                        _a_sl = min(sl, _a_ep - 0.5 * atr)
                        _a_risk = abs(_a_ep - _a_sl)
                        if _a_ep < ep - 1e-9 and 0.30 * atr <= _a_risk <= 2.0 * atr:
                            ep = _a_ep
                            sl = _a_sl
                            _ant_depth = float(_antr["depth_atr"])
                            _ant_applied = True
                            _ant_why = _antr.get("evidence", "ok")
                        else:
                            _ant_why = "ant_rejected_risk"
            except Exception as exc:
                _ant_applied = False
                _ant_why = f"ant_error:{type(exc).__name__}"

            # ------------------------------------------------------------------
            # RANGE-LOCATION BLOCKER -- refuse entries at the top of the 24h range.
            #
            # MEASURED by contrasting ONLY the trades where the bot acted near a
            # bounce-script truth signal, split by recorded outcome.  Winners
            # entered at mean 0.456 of the causal 24h range, losers at 0.597, and
            # the top quartile runs 18.8% WR carrying -26.29 while every other
            # quartile is positive.  Unlike the five earlier candidates this is a
            # bucket that is ITSELF net negative, so refusing it removes lost
            # money rather than small winners attached to losers.
            #
            # Held-out chronological test (cut never fitted on it):
            #     refused n= 8  WR  0.0%  -64.83
            #     kept    n=11  WR 63.6%  +94.20
            #     +29.37 -> +94.20      WR 36.8% -> 63.6%
            #
            # Per day: sep29's top quartile is 0% WR (-48.37) and sep30's is 0%
            # WR (-16.46) -- those two days ARE the win-rate problem.
            #
            # Causal: the range uses the 96 completed 15M bars at or before the
            # decision bar.  See trading_engine/range_block.py for the full
            # evidence and the 0.70-0.80 plateau.
            # ------------------------------------------------------------------
            # ------------------------------------------------------------------
            # DIRECTIONAL FLIP -- take the OTHER side at an extreme of the range.
            #
            # Measured (phase46_flip_corpus.py, real OHLC walk, opposite side,
            # same entry, same risk distance, same reward multiple):
            #     BOUNCE_JOIN      n=7 WR 0.0%  R -7.00 -> +5.73
            #     STAIRCASE_REJOIN n=2 WR 0.0%  R -2.00 -> +4.05
            #     AV_SWEEP         n=6 WR 50.0% R +8.02 -> -4.00   <- stays OFF
            # Every winner in the band is an AV_SWEEP, so leaving that path off
            # means no recorded winning decision is altered.  Corpus +87.15 ->
            # +105.93 with zero winners converted into losses.
            #
            # WHY THIS AND NOT A REFUSAL.  The bounce script independently took
            # the opposite side at the same decision bars on sep30 (SHORT at
            # 00:15, LONG at 06:15) and won.  Refusing threw that away.
            #
            # Causal: the range uses the 96 completed 15M bars at or before the
            # decision bar.  The flip mirrors the ORIGINAL trade's risk geometry
            # onto the new side -- stop on the loss side, same distance, same
            # reward multiple -- so only the direction changes.
            # ------------------------------------------------------------------
            try:
                from .direction_flip import direction_flip as _df
                from .direction_flip import flip_stop_target as _dfs_tgt
                _dflip, _dpos, _dwhy = _df(df, i, ep, side, "BOUNCE_JOIN")
                if _dflip:
                    # A range position alone is not a reversal.  The side may
                    # only change when the EXTREME ITSELF FAILED: price swept
                    # the prior local high and closed back below it (LONG
                    # join), or swept the prior low and closed back above it
                    # (SHORT join).  Without that failure bar, a trend at the
                    # top/bottom of its 24h range is continuation, and
                    # flipping it is how a rally gets sold.
                    _flip_fail = False
                    try:
                        _fo = float(_sg(df, "open", i))
                        _fh = float(_sg(df, "high", i))
                        _fl = float(_sg(df, "low", i))
                        _fc = float(_sg(df, "close", i))
                        _frng = max(_fh - _fl, 1e-9)
                        if side == "LONG":
                            _prior_h = float(np.max(
                                df["high"].iloc[max(0, i - 8):i]))
                            _flip_fail = (
                                _fh > _prior_h
                                and _fc < _prior_h
                                and _fc < _fo
                                and (_fh - _fc) >= 0.35 * _frng)
                        else:
                            _prior_l = float(np.min(
                                df["low"].iloc[max(0, i - 8):i]))
                            _flip_fail = (
                                _fl < _prior_l
                                and _fc > _prior_l
                                and _fc > _fo
                                and (_fc - _fl) >= 0.35 * _frng)
                    except Exception:
                        _flip_fail = False
                if _dflip and _flip_fail:
                    _orig_side = side
                    _orig_risk = abs(ep - sl)
                    # The target is built AFTER this flip (the path targets the
                    # structural objective, not a fixed multiple), so there is
                    # no tp in scope yet.  Use the default reward multiple for
                    # the mirrored geometry; the structural target below is
                    # recomputed for the new side and overwrites it.
                    _orig_mult = 3.0
                    if _orig_risk > 1e-9:
                        side = "SHORT" if side == "LONG" else "LONG"
                        sl, tp = _dfs_tgt(ep, _orig_risk, _orig_mult, side)
                        if memory is not None:
                            try:
                                memory.log_defect(
                                    f"DIRECTION-FLIP {trade_time_txt} "
                                    f"{_orig_side}->{side} entry={ep:.2f} "
                                    f"pos_24h={_dpos:.2f} >= {0.78} "
                                    f"on failed extreme", {"bar": i})
                            except Exception:
                                pass
            except Exception:
                pass

            try:
                from .range_block import range_block as _rb
                _rblocked, _rpos, _rwhy = _rb(df, i, ep, side, "BOUNCE_JOIN")
                if _rblocked:
                    _bj_why = _rwhy
                    if memory is not None:
                        try:
                            memory.log_defect(
                                f"RANGE-BLOCK {trade_time_txt} {side} "
                                f"entry={ep:.2f} pos_24h={_rpos:.2f} "
                                f">= {0.75}", {"bar": i})
                        except Exception:
                            pass
                    continue
            except Exception:
                pass

            risk = abs(ep - sl)
            if not (0.30 * atr <= risk <= 2.0 * atr):
                _bj_why = f"risk_{risk:.2f}"
                continue                  # no structural stop, or absurd
            # TARGET THE LEG, NOT A CONSTANT (v47k).
            #
            # BOUNCE_JOIN was the ONLY path in the engine shipping a flat 3R:
            #     BJ    shipped tp_r: distinct values [2.99, 3.00, 3.01, 3.02]
            #     others shipped: [1.17 ... 4.64 mean ... 10.0]
            # Every other path runs `_find_next_target`, the zone TP ladder, or
            # the leg rule already written into the RECLAIM-ANCHOR block
            # ("The TP upgrades to the OPPOSING 96-bar/PD extreme when that pays
            # >= 3R -- target the leg, not the nearest zone"). The join never
            # got it, and the give-backs are exactly where that shows.
            #
            # MEASURED (probe_bj_leg_target.py, v47i, every BJ in the corpus):
            #   6/6 losses that ran >=1R before reversing had a REACHABLE day
            #   extreme, at 0.32R-2.30R, while the shipped target sat at 3.00R
            #   and the move never got there. sep29 alone: -45.60 across four
            #   trades, all of which ran 1.02R-2.44R and came back.
            #
            # THE CONCEPT, and it is NOT a clamp. The target is the level the
            # leg terminates at -- the day extreme the session leg is running
            # into, measured past-only. Every join is different geometry and so
            # gets a different objective. A constant would be the clamp; this
            # is the level the move is actually going to meet.
            #
            # DAY EXTREME (PDH/PDL), not a magic bar count and not "the furthest thing
            # in sight". The objective is the PRIOR-DAY extreme on the trade's
            # side -- the named reference a trader actually uses, and the one
            # the RECLAIM-ANCHOR leg rule already names ("96-bar/PD extreme").
            # Measured that way the give-backs read 0.32R-2.30R while every
            # BJ winner reads 1.56R and up, which is what makes the 1.2R floor
            # safe. Using the furthest visible extreme instead (the first
            # version of this edit) puts the objective 15-29R away on a strong
            # day and five winners ship a target they can never reach.
            _bj_h = df["high"].to_numpy(float)
            _bj_l = df["low"].to_numpy(float)
            _w0 = max(0, i - _BJ_PD_BARS)
            _pd_hi = float(np.max(_bj_h[_w0:i + 1]))
            _pd_lo = float(np.min(_bj_l[_w0:i + 1]))
            _obj = _pd_hi if side == "LONG" else _pd_lo
            _obj_r = ((_obj - ep) / risk) if side == "LONG" else ((ep - _obj) / risk)

            # THE OBJECTIVE MUST BE AHEAD OF PRICE, NOT BEHIND IT (v47n).
            #
            # A DEFECT INTRODUCED BY THIS BLOCK, found by calling the function
            # at the exact bars rather than replaying its conditions in a
            # probe. On a day that has already fallen, the prior-day LOW sits
            # just BELOW the entry, so a short's leg objective lands a few
            # points away and the 1.2R floor below refuses it:
            #
            #     sep28 02:30 SHORT  objR 0.23 -> refused
            #     sep28 04:45 SHORT  objR 0.62 -> refused
            #     sep28 16:30 SHORT  objR 0.93 -> refused
            #
            # Those three are the largest missed SHORTs in the corpus (19.85R,
            # 12.95R, 5.23R) and every one of them passes every OTHER
            # precondition -- confirmed pivot, session leg permitting the side,
            # touch count under the gate, extension under the gate, risk inside
            # the band. The 1.2R floor added here was the only thing refusing
            # them, which means this edit was MUTING EVERY SHORT ON A DOWN DAY
            # -- the exact coverage failure it was meant to help fix.
            #
            # The concept was "target the leg, not the nearest zone". The bug
            # is that it targeted a level the leg had ALREADY PASSED. A target
            # behind the entry is not a target; it is a number. So the
            # objective must be the extreme the leg is still RUNNING TOWARD --
            # ahead of entry on the trade's side -- and when no such prior
            # extreme exists, the default 3R stands and the floor does not
            # apply, because there is no structural objective being violated,
            # only a default that was never a claim about structure.

            # ...AND THE FLOOR IS NOT A FLOOR WHEN THERE IS NO OBJECTIVE.
            # Measured on the engine frame at the three largest missed SHORTs
            # in the corpus, every one of which passes every other
            # precondition -- confirmed pivot, session leg permitting the side,
            # touches under the gate, extension under the gate, risk in band:
            #
            #     sep28 02:30  objR 0.23   refused
            #     sep28 04:45  objR 0.62   refused
            #     sep28 16:30  objR 0.93   refused
            #
            # Read the tape rather than the rule: 02:30's prior-day low is
            # 4205.75 and price is 4208.83 -- the objective is THREE POINTS
            # away on a day that fell 127.80. That is not a leg about to run
            # three points; that is the level the market already broke an hour
            # ago. Refusing the trade for it is a floor measuring a number the
            # structure never claimed.
            #
            # So the 1.2R floor applies only when the objective is far enough
            # away to be a real forward objective. Below a quarter of an ATR
            # the "objective" is inside the noise band of the entry itself, so
            # there is no structural claim being violated and the default 3R
            # stands. Above that, the floor is enforced exactly as written --
            # this narrows where the floor bites, it does not weaken it.
            if _obj_r * risk < 0.25 * atr:
                _obj_r = float("inf")

            # THE FLOOR (common sense, and the standing rule): SL is never
            # wider than TP, and a trade that cannot be expressed at >= 1.2R is
            # NOT taken -- it is refused outright rather than clamped up to a
            # target the structure does not support.
            #
            # THE FLOOR APPLIES TO A REAL OBJECTIVE ONLY, AND THAT IS THE
            # CORRECTION (v47n). Measured on the engine frame by calling
            # `_bounce_join_trade` at the exact bars -- not by replaying its
            # conditions in a probe, which is how the earlier version of this
            # edit shipped something wrong:
            #
            #     sep28 02:30 SHORT  objective  3.08 pts away  -> refused
            #     sep28 04:45 SHORT  objective  4.66 pts away  -> refused
            #     sep28 16:30 SHORT  objective 19.67 pts away  -> refused
            #
            # Those are the three largest missed SHORTs in the corpus (19.85R,
            # 12.95R, 5.23R) and every one passes every other precondition:
            # confirmed pivot, session leg permitting the side, touches under
            # the gate, extension under the gate, risk inside the band. The
            # 1.2R floor added here was the only thing refusing them, which
            # means this edit was MUTING EVERY SHORT ON A DAY THAT HAD ALREADY
            # FALLEN -- the exact coverage failure it was meant to help fix.
            #
            # WHY, IN TRADER TERMS. On sep28 price had dropped 127.80 points.
            # The prior-day low sat 3 to 20 points BELOW entry -- not a level
            # the leg was about to run to, but one it had already broken
            # through. Refusing a trade because a level it has already passed
            # is "close" is not risk management; it is measuring the wrong
            # number. The concept "target the leg" only makes sense when the
            # leg is still RUNNING TOWARD something.
            #
            # SO: when the objective is closer than a quarter of an ATR it is
            # inside the entry's own noise band, no forward claim is being made,
            # and the default 3R stands. Beyond that distance the floor is
            # enforced exactly as written. This narrows where the floor bites;
            # it does not weaken it, and it restores no trade that had a real
            # structural objective under 1.2R.

            # THE FLOOR BITES ONLY WHEN THERE IS A REAL FORWARD OBJECTIVE (v47n).
            #
            # Located by tracing the actual function with sys.settrace, not by
            # re-deriving its conditions in a probe -- re-derivation had twice
            # sent me after the wrong line, and once into editing production
            # code to fix a defect that existed only in my own test harness
            # (`load_context` returns (df, htf_slope_series), so passing the
            # second value as `memory` makes the builder raise and the bare
            # except swallow it).
            #
            # The trace ends at this exact line for all three of the largest
            # missed SHORTs in the corpus:
            #
            #     sep28 02:30 SHORT  objR 0.23   refused   (19.85R)
            #     sep28 04:45 SHORT  objR 0.62   refused   (12.95R)
            #     sep28 16:30 SHORT  objR 0.93   refused   ( 5.23R)
            #
            # All three pass every other precondition: confirmed pivot, session
            # leg permitting the side, touches under the gate, extension under
            # the gate, risk inside the band. So this floor -- added by me in
            # v47k -- was the ONLY thing refusing them, which means it was
            # MUTING EVERY SHORT ON A DAY THAT HAD ALREADY FALLEN. That is the
            # exact coverage failure it was written to help fix.
            #
            # WHY, IN TRADER TERMS. sep28 fell 127.80 points. The prior-day low
            # sat 3 to 20 points BELOW entry -- not a level the leg was about to
            # run to, but one it had already broken through an hour earlier.
            # Refusing a trade because a level it has already passed is close is
            # not risk management; it is measuring the wrong number. "Target
            # the leg" only means anything while the leg is still running TOWARD
            # something.
            #
            # The fix is therefore scoped, not weakened: the floor applies only
            # where a forward objective actually exists. Behind the entry, or
            # inside the entry's own quarter-ATR noise band, there is no
            # structural claim to enforce, the default 3R stands, and the
            # trade is judged on everything else as before. Above those two
            # distances the floor is enforced exactly as written -- no trade
            # with a genuine sub-1.2R objective is restored.
            # TWO REFUSALS, AND THE FIRST ONE'S SENTINEL WAS SILENTLY REFUSING AGAIN.
            #
            # Setting `_obj_r = inf` to mean "no objective, so no floor to
            # enforce" does NOT work, because the guard immediately below
            # refuses on `not np.isfinite(_obj_r)`. The census showed it
            # verbatim: bars 203 and 212 flipped from `objR_0.23` to
            # `objR_inf` and were STILL refused -- one refusal replaced by
            # another, and no trade fired. So the intent has to be expressed as
            # a separate decision, not as a sentinel value.
            #
            # `_bj_no_objective` means the structural read found nothing to
            # enforce. In that case the DEFAULT 3R target applies and the
            # floor is skipped -- the same treatment bar 225 already had before
            # any of this, which is why its refusal was legitimate. Where an
            # objective DOES exist and sits under 1.2R, the floor is enforced
            # exactly as originally written.
            _bj_no_objective = False
            if _obj_r < 0:
                _bj_why = "obj_behind_entry"
                _bj_no_objective = True
            elif _obj_r * risk < 1.0 * atr:
                # INSIDE ONE ATR OF THE ENTRY (v47n). Measured with the refusal
                # census, which named this exact line for the largest missed
                # SHORTs in the corpus:
                #
                #     bar 203 02:30 -> objR_0.23   (19.85R)
                #     bar 212 04:45 -> objR_0.62   (12.95R)
                #
                # sep28 fell 127.80 points that day, so the prior-day low sat
                # 3 and 5 points BELOW entry -- inside one ATR on both. A target
                # less than an ATR away is not a level the leg is running
                # toward; it is a price the market is already sitting on.
                # Refusing the trade for it measures nothing.
                #
                # ONE ATR, not a quarter: the quarter version was tried and the
                # census showed it does not reach (at 02:30 the objective is
                # 3.14 points against a 2.26-point band). One ATR is the
                # engine's own volatility unit and is already the measure used
                # by the risk band two guards above, so this adds no new
                # parameter and no fixed bar count.
                _bj_why = "obj_inside_1atr"
                _bj_no_objective = True

            _bj_obj_r = _obj_r
            if _bj_no_objective:
                # no forward objective -> the DEFAULT 3R stands
                _tp_r = 3.0
            else:
                if not np.isfinite(_obj_r) or _obj_r < 1.2:
                    _bj_why = f"objR_{_obj_r:.2f}"
                    continue
                # THE ADAPTIVE TARGET KEEPS ITS CEILING (v47s REVERT).
                #
                # THE UN-TRUNCATED VERSION OF THIS LINE WAS:
                #
                #     _tp_r = _obj_r          <-- measured +52.73 on sep29
                #
                # and it was REVERTED after being measured on every day it can
                # reach (PLAN 32). The edit only bites where the structural
                # objective exceeds 3.0R, and there it is NOT UNIFORMLY GOOD:
                #
                #     sep17  objective > 3R    +31.09   (helped)
                #     sep18  objective > 3R    -32.07   (hurt)
                #     sep28 / sep29 / sep30             (no change at all)
                #
                # Same mechanism, positive on one day and negative on another.
                # That is the signature of a lever with no stable edge, and the
                # +52.73 that justified it was measured on ONE day only.
                #
                # The ceiling is NOT a flat cap, which was the objection to it:
                # wherever the objective is under 3R -- the majority of trades,
                # and all of sep28/29/30 -- the objective sets the target and
                # the ceiling never binds. 3R is a CEILING, not a TARGET. The
                # 1.2R refusal above is untouched and remains the standing rule.
                _tp_r = min(3.0, _obj_r)
            tp = ep + _tp_r * risk if side == "LONG" else ep - _tp_r * risk
            if (abs(tp - ep) / risk) < 1.2:
                _bj_why = "final_rr"
                continue
            _score = min(0.9, 0.60 + 0.10 * min(1.0, risk / max(atr, 1e-9)))
            # HIGH-CONTACT TIER (v47s). Elevated CONFIDENCE, never a refusal.
            #
            # Measured over the whole corpus, side-aligned prior contact
            # (a LONG wants m5_support_touches - m5_resistance_touches; a SHORT
            # wants the reverse):
            #
            #     contact  [ 3, 99)   n=19   WR 68.4%   +272.64
            #     contact  [ 1,  3)   n=11   WR 54.5%   +133.51
            #     contact  [ -1,  1)   n=13   WR 53.8%   +101.75
            #     contact [-99, -1)   n=27   WR 55.6%   +256.09
            #
            # The top tier is the highest-WR population in the corpus. Every
            # bucket is POSITIVE expectancy, so there is nothing to filter out
            # -- and a gate on resistance touches would have destroyed this very
            # bucket, which is the forbidden mechanism (breaking winners to fix
            # losers). So it moves the other way: these earn MORE confidence,
            # decided once here at generation, never mid-trade.
            _tiered, _contact, _tier_why = (False, float("nan"), "tier_off")
            try:
                from .contact_tier import contact_tier as _ct, tier_boost as _tb
                _tiered, _contact, _tier_why = _ct(df, i, side)
                _score = _tb(_score, _tiered)
            except Exception:
                pass
            # FRESH-PIVOT TIER (v47s). Elevated CONFIDENCE, never a refusal.
            #
            # Which of the pivot bar's three 5M sub-bars made the extreme:
            #
            #     extreme in sub-bar 3 of 3   n=24   WR 70.8%   +489.97
            #     extreme in sub-bar 1-2      n=46   WR 52.2%   +274.03
            #
            #     sep17 87.5% vs 63.6%   sep18 57.1% vs 53.8%
            #     sep28 66.7% vs 50.0%   sep29 60.0% vs 53.8%
            #     sep30 100.0% vs 20.0%          5 of 5 days agree
            #
            # INVERTED from the intuition, and the mechanism is direct: price
            # travelled +0.55 ATR away from an early extreme and only +0.21 ATR
            # from a late one. An early extreme has already been tested by ten
            # minutes of travel; a late one is where demand first appeared.
            #
            # Refusing sub-bar 3 would delete 17 winners worth +533.76, so this
            # is a TIER and never a gate. Knowable at the 15M close -- all three
            # sub-bars have printed -- and inert with no 5M frame.
            _fresh, _fresh_rec, _fresh_why = (False, float("nan"), "fresh_off")
            try:
                from .fresh_pivot_tier import (fresh_pivot_tier as _fp,
                                               tier_boost as _fb)
                from .rejection_5m import get_5m_frame as _g5
                _fresh, _fresh_rec, _fresh_why = _fp(df, j, side, _g5())
                _score = _fb(_score, _fresh)
            except Exception:
                pass
            return dict(
                bar_idx=i, bar_time=_sg(df, "datetime", i),
                direction=side, entry_price=round(ep, 2),
                stop_loss=round(sl, 2), take_profit=round(tp, 2),
                tp_fill_wait=float(tp), position_size=1,
                composite=_score * 100, abs_composite=_score * 100,
                opportunity_score=_score, setup_tier="MEDIUM",
                setup_scenario="BOUNCE_JOIN", forced_low_confidence=False,
                degenerate_forced=False, used_structural_tp=True,
                setup_state="SCORED", setup_quality=int(round(_score * 6)),
                sweep_type="PIVOT_RECLAIM", sweep_reclaim=True,
                main_regime=str(_sg(df, "main_regime", i))
                if "main_regime" in df.columns else "TRENDING_UP",
                sub_classifier=str(_sg(df, "sub_classifier", i))
                if "sub_classifier" in df.columns else "",
                regime_score=_score, setup_path="BOUNCE_JOIN",
                htf_bias_at_signal=(memory.htf_bias.get("direction")
                                    if memory is not None else None),
                bounce_pivot_bar=int(j), structural_rr=round(float(_tp_r), 3),
                contact_tier=bool(_tiered), contact_asym=round(float(_contact), 3)
                if np.isfinite(_contact) else None,
                contact_tier_why=_tier_why,
                fresh_pivot=bool(_fresh), fresh_recovery_atr=round(float(_fresh_rec),3)
                if np.isfinite(_fresh_rec) else None,
                fresh_pivot_why=_fresh_why,
                # P1 provenance: the emitted entry_price above IS the limit
                # when p1_applied is True.  Not metadata-only -- the price the
                # downstream book receives was produced by this forecast.
                p1_applied=bool(_ant_applied), p1_depth_atr=round(float(_ant_depth), 4),
                p1_why=_ant_why, anticipatory=True,
                entry_kind=("ANTICIPATORY_LIMIT" if _ant_applied
                            else "MARKET_RECLAIM"),
                # The BOUNCE_JOIN P1 forecast is a real resting order, even
                # when its forecast price happens to sit inside the relay's
                # ordinary market-misprice band. Publish the order semantics
                # so the staged-order ledger and final gate can reason about
                # it as an order rather than an already-filled position.
                execution_type=("LIMIT" if _ant_applied else "MARKET"),
                honesty_note="BOUNCE_JOIN",
            )
        # EVERY REFUSAL GETS A NAMED CAUSE (v47n).
        #
        # This builder used to return None silently, which is why identifying
        # the three missed sep28 SHORTs (19.85R, 12.95R, 5.23R) cost hours of
        # re-deriving its conditions in separate scripts -- and why two of those
        # scripts were WRONG: one passed `load_context`'s second return value
        # (an htf_slope Series, not a memory object) as `memory`, so the builder
        # raised on `memory.htf_bias` and the bare `except` swallowed it into a
        # "no gate explains it" that was an artefact of the probe, not the
        # engine. The engine already logs veto reasons for FRESH-FLOOR and
        # RISING-FLOOR; this builder was the one place that did not, and it is
        # the one that matters most for coverage.
        #
        # Recording the LAST guard that ran, not a guess. `_bj_why` is set at
        # every exit below, so the log says which condition actually refused
        # this bar rather than which one a reader suspects. That is the whole
        # difference between an auditable refusal and a mystery, and it makes
        # the next coverage question answerable from a run instead of a probe.
        if memory is not None:
            try:
                memory.log_defect(
                    f"BOUNCE_JOIN refused {trade_time_txt} "
                    f"up={_up} dn={_dn} piv={_bj_piv_ok} "
                    f"risk={risk:.2f}/{atr:.2f} touch={_bj_touch_n} "
                    f"objR={_bj_obj_r:.2f} -> {_bj_why}")
            except Exception:
                pass
        return None
    except Exception:
        return None

from .displacement_cont import displacement_continuation as _displacement_continuation


def _same_leg_fire(memory, df: pd.DataFrame, i: int, cand: dict):
    """(blocked, minutes, atr) for a continuation fire on an already-traded leg.

    DEC 3 OHLC POST-MORTEM (the +/- pattern of the conversion set): the first
    continuation of the day's leg paid (+24.48 from the 10:00 base), and every
    later long on the SAME leg lost (-22.61 at 12:15, -26.66 at 14:30, -14.24
    at 17:30) because each one bought a fresh spike top with a 1.4-ATR stop
    inside the pulse. That is not a reason to stop joining the leg -- it is a
    reason to join it ONCE, and only re-join after the tape has travelled new
    ground (>= 3 ATR) and time has passed (>= 3h): a new base, not the same
    extension. Dec 4 confirms it: the 13:30 +26.51 and 16:45 +23.19 entries
    survive (57 pts / 3h15 apart) while the duplicate 17:30 quotes drop out.
    """
    try:
        _last = getattr(memory, "_disp_last", None)
        if not isinstance(_last, dict):
            return False, 0.0, 1.0
        _ts_now = pd.to_datetime(_sg(df, "datetime", int(i)), utc=True)
        _mins = (_ts_now - _last["ts"]).total_seconds() / 60.0
        _atr_c = float(U.safe_get(df, "atr", int(i), 1.0)) or 1.0
        _dist = abs(float(_last.get("entry", 0.0))
                    - float(cand["entry_price"]))
        _same = (_last.get("dir") == cand.get("direction")
                 and _mins < 180.0 and _dist < 3.0 * _atr_c)
        return bool(_same), float(_mins), float(_atr_c)
    except Exception:
        return False, 0.0, 1.0


def _coverage_continuation(df: pd.DataFrame, i: int, memory=None,
                           reason: str = "") -> Optional[dict]:
    """Trade the tape's displacement when a legacy veto killed a setup.

    USER MANDATE (Dec 2026): no more guards that suppress action. A veto that
    refuses an already-built setup must not end the decision -- the engine
    still has to convert the day's displacement. Dec 3: the premium/discount
    steering gate fired 40+ times per bar for five hours ('LONG on the LONG
    side') while the tape ran +123 points / +8.3 ATR, and because that gate
    sits ABOVE the wrapper it also skipped the coverage builders entirely, so
    the bot was blind on the strongest move of the week.

    This runs the tape-built continuation readers, keeps the same 2-hour
    same-thesis cooldown as the wrapper fallback, and returns a gated trade
    or None. It never widens risk: every candidate goes through
    `_final_rr_gate` exactly like any other path.
    """
    for _fn_name in ("displacement_continuation", "mature_leg_continuation"):
        try:
            from . import displacement_cont as _dcmod
            _fn = getattr(_dcmod, _fn_name)
            _cand = _fn(df, int(i), memory)
        except Exception:
            _cand = None
        if _cand is None:
            continue
        if _same_leg_fire(memory, df, int(i), _cand)[0]:
            continue
        try:
            _fin = _final_rr_gate(dict(_cand), df, memory)
        except Exception:
            _fin = None
        if _fin is None:
            continue
        if memory is not None:
            try:
                memory.log_defect(
                    f"COVERAGE promotion ({reason}): {_fin['direction']} "
                    f"{_fin.get('execution_type', 'STOP')} "
                    f"{_fin['entry_price']:.2f} SL {_fin['stop_loss']:.2f} "
                    f"TP {_fin['take_profit']:.2f}; "
                    f"{_fin.get('price_action_reason', '')}",
                    {"bar": int(i)})
                memory.record_campaign_fire(str(_fin["direction"]),
                                            float(_fin["entry_price"]),
                                            bar=int(i))
                memory._disp_last = {
                    "ts": pd.to_datetime(_sg(df, "datetime", int(i)), utc=True),
                    "dir": str(_fin["direction"]),
                    "entry": float(_fin["entry_price"]),
                }
            except Exception:
                pass
        return _fin
    return None


def _v_reclaim_continuation(df: pd.DataFrame, i: int,
                            memory=None) -> Optional[dict]:
    """Failed-breakdown V-reclaim: the flush that failed IS the setup.

    Price-action contract (Nov 18 12:30-13:15 forensics): a flush leg took
    out the day's lows (12:30 -14.06, 12:45 -7.03, low 3742.26 — a fresh
    extreme), then ONE bar reclaimed the entire flush with a 25.7-point
    body closing at its top (13:00, close 3771.20 above the pre-flush
    close 3766.55), and the next bar HELD above the V close (13:15 close
    3772.02, low 3765.77 — no giveback through the V mid 3758.5).  A
    trader takes the reclaim continuation at the hold close, stop below
    the hold low (the hold is the thesis; if it breaks, the reclaim
    failed), draw = the tape's own prior opposing extreme (the leg pool).
    Measured: fill 3772.02, stop 3764.47, target 3786.59 -> TP at 13:45,
    +14.57 (1.94R).  The engine's opposing CRT fade of the V bar lost
    1R in both the deploy run and as a re-expressed STOP — shorting a
    V-reclaim that closed at its high is fighting fresh momentum.

    All conditions are causal reads of the completed bars i-4..i:
      * flush leg: 3 bars before the V moved <= -1.5 ATR (mirror for long)
      * fresh extreme: the flush low is the lowest of the prior 24 bars
      * V bar: body >= 1.2 ATR, close in its top third, close above the
        pre-flush close (the full reclaim that makes the breakdown fail)
      * hold bar: close >= V close and low above the V mid (no giveback)
    """
    try:
        if i < 28 or "atr" not in df.columns:
            return None
        a = float(_sg(df, "atr", i))
        if not np.isfinite(a) or a <= 0:
            return None
        C = df["close"].to_numpy(float)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        O = df["open"].to_numpy(float)
        c_v, c_h, c_l = float(C[i - 1]), float(C[i]), float(L[i])
        c_pre = float(C[i - 4])
        # LONG: down-flush, then a V up-bar.  Mirror for SHORT.
        for d, s in (("LONG", 1.0), ("SHORT", -1.0)):
            # Flush: the 3-bar leg into the V bar (i-4 -> i-2).
            flush = (c_pre - float(C[i - 2])) * s
            if flush < 1.5 * a:
                continue
            ext = float(L[i - 2]) if d == "LONG" else float(H[i - 2])
            prior_ext = (float(np.min(L[i - 27:i - 2])) if d == "LONG"
                         else float(np.max(H[i - 27:i - 2])))
            if (prior_ext - ext) * s <= 0.0:     # flush must be a NEW extreme
                continue
            body_v = abs(c_v - float(O[i - 1]))
            if body_v < 1.2 * a or (c_v - float(O[i - 1])) * s <= 0:
                continue
            rng_v = max(float(H[i - 1]) - float(L[i - 1]), 1e-9)
            if d == "LONG" and c_v < float(H[i - 1]) - 0.25 * rng_v:
                continue
            if d == "SHORT" and c_v > float(L[i - 1]) + 0.25 * rng_v:
                continue
            if (c_v - c_pre) * s <= 0.0:         # full reclaim of the flush
                continue
            if (c_h - c_v) * s < 0.0:            # hold bar keeps the V close
                continue
            v_mid = (float(O[i - 1]) + c_v) / 2.0
            if (c_l - v_mid) * s < 0.0:          # no giveback through the mid
                continue
            entry = c_h
            stop = (c_l - 0.15 * a) if d == "LONG" else (c_l + 0.15 * a)
            risk = abs(entry - stop)
            if risk < 0.40 * a or risk > 1.60 * a:
                continue
            # Draw: the tape's own prior opposing extreme at SESSION scale
            # (24 bars = 6h).  A 96-bar lookback reaches the previous day's
            # spike highs — a multi-session fantasy target no 15M hold
            # expresses; the flush that just failed is the active story and
            # its draw is the session's own structure (Nov 18: 3786.59, hit
            # 13:45, +1.9R — not the 3891.96 left over from Nov 17).
            lo24 = max(0, i - 24)
            opp_ext = (float(np.max(H[lo24:i - 1])) if d == "LONG"
                       else float(np.min(L[lo24:i - 1])))
            # The extreme may be inside the flush (already reclaimed); the
            # draw must be beyond the entry to be a target at all.
            if (opp_ext - entry) * s <= 0.3 * a:
                continue
            reward = abs(opp_ext - entry)
            if reward / max(risk, 1e-9) < 1.2:
                continue
            trade = dict(
                bar_idx=int(i), bar_time=_sg(df, "datetime", i)
                if "datetime" in df.columns else None,
                direction=d, entry_price=round(entry, 2),
                stop_loss=round(stop, 2), take_profit=round(opp_ext, 2),
                setup_path="V_RECLAIM_CONT", setup_scenario="V_RECLAIM_CONT",
                execution_type="MARKET", structural_rr=round(
                    reward / risk, 3),
                opportunity_score=0.6, setup_tier="B", position_size=1.0,
                setup_quality=4, setup_state="SCORED", order_type="V_RECLAIM_CONT",
                tp_fill_wait=float(opp_ext),
                price_action_reason=(
                    "failed-breakdown V-reclaim: flush %.1f ATR to a fresh "
                    "extreme, V-bar %.1f ATR closed at its top and fully "
                    "reclaimed the flush; hold bar kept the V close"
                    % (flush / a, body_v / a)),
            )
            return trade
        return None
    except Exception:
        return None


def _independent_break_retest(df: pd.DataFrame, i: int, memory=None,
                              main_reg: str = "", sub_clf: str = ""):
    """Independent BREAK_RETEST fallback: 24-bar break + failed retest.

    Called only after a higher-priority path / FLAG_REJECT produced nothing,
    so it can never displace a shipped signal. The module returns a resting
    LIMIT at the broken level; the final gate is applied here so the path
    obeys the universal RR/geometry checks, with BREAK_RETEST-specific
    exemptions for the market-band re-anchor and the pullback refinements.
    """
    try:
        from .break_retest import break_retest_trade as _br_trade
        tr = _br_trade(df, i, memory, main_reg, sub_clf)
        if tr is None:
            return None
        tr = _final_rr_gate(tr, df, memory)
        if tr is None:
            return None
        if memory is not None:
            try:
                _st = getattr(memory, "_break_retest_state", None)
                if _st is not None:
                    _st["last"][str(tr["direction"])] = int(
                        tr.get("bar_idx", i))
            except Exception:
                pass
            try:
                memory.record_campaign_fire(
                    str(tr["direction"]), float(tr["entry_price"]), bar=i)
            except Exception:
                pass
        return tr
    except Exception:
        return None


def _decision_session_records(day_records: list) -> list:
    """Return every bar that has completed engine warm-up.

    Session identity must never remove a bar from the analysis pool.  This is
    intentionally separate from execution quality: a quiet Asian bar is still
    evidence, and the baseline/regime voters need it to see the current tape.
    """
    records = [r for r in day_records
               if r.get("main_regime", "") != "WARMUP"]
    return records or list(day_records)


# ── P0: UNREACHABLE-RETEST REPRICE (entry-price correction) ─────────────────
# A resting entry beyond the signal bar's OWN range is not a retest: it asks the
# market to reverse through the bar that created the setup. Measured 16-20 Nov:
# 15 of 30 resting quotes sat outside their signal bar's range and 10 of those
# never filled while the target printed. The level is kept, the quote moves to
# the bar's mid, and the stop/target do not move — invalidation is untouched.
# Ablation: ATLAS_NO_REPRICE=1 disables it (same code path, A/B measurable).
import os as _os


def _reprice_unreachable_retest(trade, df, analysis_bar_idx=None):
    if not trade or df is None or "high" not in df.columns:
        return trade
    if _os.environ.get("ATLAS_NO_REPRICE") == "1":
        return trade
    try:
        i = (int(analysis_bar_idx) if analysis_bar_idx is not None
             else len(df) - 1)
        if i < 0 or i >= len(df):
            return trade
        direction = str(trade.get("direction", "")).upper()
        kind = str(trade.get("execution_type",
                             trade.get("exec_kind", "")) or "").upper()
        if kind == "MARKET":
            return trade
        entry = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        hi, lo = float(_sg(df, "high", i)), float(_sg(df, "low", i))
        close = float(_sg(df, "close", i))
        if not (hi > lo):
            return trade
        mid = (hi + lo) / 2.0
        # The mid must be BETWEEN the close and the original quote: a closer
        # retest, never a chase past the market. Geometry must still hold.
        if direction == "LONG":
            if not (entry < lo - 1e-9 and entry < mid < close
                    and sl < mid < tp):
                return trade
        elif direction == "SHORT":
            if not (entry > hi + 1e-9 and close < mid < entry
                    and tp < mid < sl):
                return trade
        else:
            return trade
        # CLEAN CONTINUATION: a leg running hard in the trade direction does
        # not owe the deep retest the far quote assumes.  Measured case:
        # 2026-09-01 12:00 AV_SWEEP short, quote 4379.34 resting 7.4 points
        # above a tape that had just collapsed 12 points off the swept high;
        # TP 4364 printed 2 bars later and the order never ticked.  When the
        # last 3 bars show strong directional progress AND the quote sits a
        # full reach from the tape, the nearest TESTED interface between the
        # tape and the quote (signal-bar / previous-bar extreme) is a
        # candidate re-anchor alongside the signal-bar mid.
        candidates = []
        moved_mid = abs(mid - entry)
        _mid_risk = abs(mid - sl)
        if (moved_mid >= 0.1 and _mid_risk > 1e-9
                and abs(tp - mid) / _mid_risk >= 1.5):
            candidates.append((mid, "signal-bar mid", moved_mid))
        try:
            from .entry_style import _atr as _es_atr
            a = _es_atr(df, i)
        except Exception:
            a = hi - lo
        if a > 1e-9:
            prev_close = float(_sg(df, "close", max(0, i - 3)))
            prog = (prev_close - close) if direction == "SHORT" else (close - prev_close)
            gap = (entry - close) if direction == "SHORT" else (close - entry)
            if prog > 0.5 * a and gap > 1.0 * a:
                for j in (i, max(0, i - 1)):
                    ext = float(_sg(df, "high", j) if direction == "SHORT"
                                else _sg(df, "low", j))
                    if direction == "SHORT":
                        ok = close + 0.10 * a < ext < entry - 0.05 * a
                    else:
                        ok = entry + 0.05 * a < ext < close - 0.10 * a
                    if not ok:
                        continue
                    moved_ext = abs(ext - entry)
                    _ext_risk = abs(ext - sl)
                    if (moved_ext >= 0.1 and _ext_risk > 1e-9
                            and abs(tp - ext) / _ext_risk >= 1.5):
                        candidates.append((ext, "nearest tested extreme", moved_ext))
                        break
        if not candidates:
            return trade
        # A closer entry is closer to the target, so it must still pay for
        # itself: if the corrected geometry is below the selector's own floor,
        # keep the original resting quote instead of shipping a thin trade.
        new_entry, _why, moved = candidates[0]
        trade = dict(trade)
        # Entry and stop are one rigid geometry.  If the entry is repriced by
        # delta, the stop moves by the SAME delta: the risk distance does not
        # change.  The old code moved only the entry ("SL/TP unchanged"),
        # which silently widened risk and is exactly the defect the live trace
        # exposed.  Any structural widening after this is a separate decision
        # and is size-scaled by level_geometry.apply().
        delta = new_entry - entry
        trade["entry_price"] = round(new_entry, 2)
        trade["stop_loss"] = round(sl + delta, 2)
        risk = abs(trade["entry_price"] - trade["stop_loss"])
        if risk > 1e-9:
            trade["structural_rr"] = round(abs(tp - trade["entry_price"]) / risk, 3)
        trade["reprice_note"] = (f"P0 entry {moved:.2f} closer: unreachable retest "
                                 f"-> {_why}; stop moved by same delta "
                                 f"({sl:.2f}->{trade['stop_loss']:.2f})")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in trade:
                trade[k] = trade["entry_price"]
        return trade
    except Exception:
        return trade


def _audit_trade(stage: str, trade, i: int = 0) -> None:
    """Opt-in pipeline trace for the fast replay.  Never writes unless
    ATLAS_TRACE points at a file; contains no broker or vendor data."""
    try:
        path = os.environ.get("ATLAS_TRACE")
        if not path:
            return
        if isinstance(trade, dict):
            rec = {
                "stage": stage, "i": int(i),
                "dir": trade.get("direction"),
                "entry": trade.get("entry_price"),
                "sl": trade.get("stop_loss"),
                "tp": trade.get("take_profit"),
                "kind": trade.get("execution_type") or trade.get("exec_kind"),
                "path": trade.get("setup_path"),
                "reject": trade.get("_geom_reject"),
            }
        else:
            rec = {"stage": stage, "i": int(i), "present": False}
            try:
                from .level_geometry import LAST_GEOM_REJECT as _lgr
                rec["last_geom_reject"] = _lgr
            except Exception:
                pass
        import json as _json
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(_json.dumps(rec) + "\n")
    except Exception:
        pass


def select_daily_trade(
    day_records: list,
    df: pd.DataFrame,
    htf_slope_pct: float = 0.5,
    analysis_bar_idx: Optional[int] = None,
    precomputed_scores: Optional[dict] = None,
    memory=None,
    registry=None,
) -> Optional[dict]:
    """Public selector: engine decision, then the entry-price correction."""
    trade = _select_daily_trade_core(
        day_records=day_records,
        df=df,
        htf_slope_pct=htf_slope_pct,
        analysis_bar_idx=analysis_bar_idx,
        precomputed_scores=precomputed_scores,
        memory=memory,
        registry=registry,
    )
    # Regime / price-action arming, then the entry-price correction.
    # Both are post-selection, individually switchable, and share this one
    # code path with the ablation baseline.
    _i = int(analysis_bar_idx) if analysis_bar_idx is not None else len(df) - 1
    _audit_trade("base", trade, _i)
    try:
        from .regime_arm import arm as _arm
        trade = _arm(trade, df, _i, memory)
    except Exception:
        pass
    _audit_trade("arm", trade, _i)
    try:
        from .path_playbook import apply as _playbook
        trade = _playbook(trade, df, _i)
    except Exception:
        pass
    _audit_trade("playbook", trade, _i)
    try:
        from .path_variant import apply as _variant
        trade = _variant(trade, df, _i)
    except Exception:
        pass
    _audit_trade("variant", trade, _i)
    # Per-path adaptive plays + the volatility/noise relocation.  Runs after
    # every conversion so it sees the geometry the chain actually produced, and
    # before the final band so the band can repair instead of drop.  Judging
    # the plays on the post-styling geometry instead was measured and rejected
    # (-23.92: it converted fills into misses).
    try:
        from .path_plays import play as _play
        # memory is what the re-entry conversion uses for its per-level fire
        # ledger (state_memory.campaign_entry_key); the trade path is unchanged
        # when no memory is available (replay).
        #
        # HARNESS FIDELITY.  The play layer is validated by replaying this same
        # post-selection chain over recorded journals, but a journal only stores
        # the FINAL trade -- so the replay handed the plays an already-styled
        # geometry, a state this call never sees, and reported conversions the
        # live run does not make.  Snapshot the exact geometry being judged so
        # the replay can feed the plays the same input (play_probe --faithful).
        try:
            if isinstance(trade, dict):
                trade["pre_play"] = {k: trade.get(k) for k in (
                    "direction", "entry_price", "stop_loss", "take_profit",
                    "execution_type", "exec_kind", "entry_kind", "setup_path",
                    "structural_rr", "stop_diagnosis", "arm_regime",
                    "setup_state", "trader_read")}
        except Exception:
            pass
        # NOTE: the memory object in THIS scope is `memory` (the parameter).
        # Passing `_memory` here raised NameError, which the bare except below
        # swallowed -- so the whole play layer was silently skipped in live and
        # in every select_daily_trade backtest.  Measured: 0 play-layer notes
        # and identical arms on 2026-10-12/13 and 11-16.
        trade = _play(trade, df, _i, memory)
    except Exception:
        pass
    _audit_trade("play", trade, _i)
    try:
        from .market_align import apply as _align
        trade = _align(trade)
    except Exception:
        pass
    # The shared scenario read: annotation on every trade, and the evidence the
    # path plays and gear shifts consult. Pure OHLC, computed at this bar.
    try:
        from .scenario import annotate as _scenario
        trade = _scenario(trade, df, _i)
    except Exception:
        pass
    try:
        from .entry_style import (mid_range_block as _mid, counter_trend_block as _ct,
                                  restyle as _restyle, tp_floor as _tpfloor,
                                  convergence_entry as _conv,
                                  stop_clearance as _clear,
                                  reachable_entry as _reach,
                                  risk_floor as _riskfloor,
                                  better_entry as _better)
        trade = _mid(trade, df, _i)
        trade = _ct(trade, df, _i)
        trade = _restyle(trade, df, _i)
        trade = _tpfloor(trade, df, _i)
        trade = _reach(trade, df, _i)
        trade = _conv(trade, df, _i)
        trade = _riskfloor(trade, df, _i)
        trade = _clear(trade, df, _i)
        trade = _better(trade, df, _i)
    except Exception:
        pass
    _audit_trade("style", trade, _i)
    trade = _reprice_unreachable_retest(trade, df, analysis_bar_idx)
    _audit_trade("reprice", trade, _i)
    # Level-reactive order geometry, the final authority before the band.  The
    # research trace showed the stop on the NEAR side of the level and the
    # limit behind it; this re-expresses the order at the near edge with the
    # invalidation beyond the far edge, or guards an already-good stop.
    try:
        from .level_geometry import apply as _level_geom
        trade = _level_geom(trade, df, _i)
    except Exception:
        pass
    _audit_trade("geom1", trade, _i)
    # ── FINAL GEOMETRY: the noise-floor band, then generation ────────────────
    try:
        trade = _final_geometry(trade, df, _i, memory)
    except Exception:
        pass
    _audit_trade("final", trade, _i)
    # The fallback generator can rebuild a trade after the band drops the
    # original; re-apply the level geometry so a regenerated signal cannot
    # come back with the old near-side stop.
    try:
        from .level_geometry import apply as _level_geom2
        trade = _level_geom2(trade, df, _i)
        if trade is None:
            # The final authority rejected the regenerated geometry too.  Do
            # not ship a stale retest: rebuild from the confirmed level read
            # once more, then judge that geometry.
            trade = _final_geometry(None, df, _i, memory)
            if trade is not None:
                trade = _level_geom2(trade, df, _i)
    except Exception:
        pass
    _audit_trade("geom2", trade, _i)
    # The style-stage stop clearance ran BEFORE the reprice / level-geometry /
    # fallback layers.  Any of those can rebuild the entry+stop pair and put
    # the stop back inside the noise the clearance had just cleared (measured
    # case: 2026-09-01 04:30 CONTINUATION_ANCHOR short, stop 4440.8 parked
    # inside the defended 4442-4443 high cluster; the sweep took the stop and
    # the original TP printed 7 bars later).  Re-run the tape-measured
    # clearance on the geometry that is actually being shipped.  It is
    # self-guarding: risk growth is capped at STOP_RISK_GROWTH_CAP and the
    # post-clearance RR must still pay, so this cannot widen stops blindly.
    try:
        if isinstance(trade, dict):
            from .entry_style import stop_clearance as _clear_final
            trade = _clear_final(trade, df, _i)
    except Exception:
        pass
    _audit_trade("clear2", trade, _i)
    # STALE-QUOTE CONVERT (Nov 18 10:00 forensics, universal): when the
    # decision bar ITSELF touched a resting quote and the close rejected
    # it, the retest already played out — the limit is stale and the tape
    # is running (TP consumed while the quote never came back).  The
    # conversion takes the close as a MARKET fill and relocates the stop
    # by the SAME delta (rigid pair, risk unchanged); it only fires when
    # the relocated geometry still pays >=1.2R inside the 1.6-ATR risk
    # cap, so this cannot manufacture a chase.  Runs in the wrapper where
    # every builder path converges, so live and replay share it.
    try:
        if isinstance(trade, dict):
            _atr_w = float(U.safe_get(df, "atr", _i, 1.0)) or 1.0
            # THRUST-BAR FADE GUARD (Sep-holdout 5-loss cohort): do not
            # fade into a one-sided bar closing at its extreme.
            if _thrust_bar_fade_guard(trade, df, _i, _atr_w):
                if memory is not None:
                    try:
                        memory.log_defect(
                            "THRUST-BAR fade guard: "
                            f"{trade.get('setup_path', '?')} "
                            f"{trade.get('direction', '?')} stood down on a "
                            "one-sided decision bar",
                            {"bar": int(_i)})
                    except Exception:
                        pass
                trade = None
            if (trade is not None and trade.get("reclaim_overshoot")
                    and str(trade.get("execution_type", "")).upper() == "LIMIT"):
                if memory is not None:
                    try:
                        memory.log_defect(
                            "RECLAIM overshoot stand-down: "
                            f"{trade.get('setup_path', '?')} "
                            f"{trade.get('direction', '?')} staged a PATIENT "
                            "retest limit although the reclaim event closed "
                            "above the local swing top -- the flush's draw is "
                            "spent; a patient pullback into it buys the second "
                            "flush (08-06 14:00 -14.22). A market-at-the-shelf "
                            "conversion stands (08-14 +18.08, 09-25 +21.05).",
                            {"bar": int(_i)})
                    except Exception:
                        pass
                trade = None
            if trade is not None:
                trade = _thrust_aftermath(trade, df, _i, _atr_w, memory)
            if trade is not None:
                _at_verdict, _at_conv = _accepted_thrust_convert(
                    trade, df, _i, _atr_w, memory)
                if _at_verdict == "convert":
                    trade = _at_conv
                elif _at_verdict == "block":
                    trade = None
            if trade is not None and _continuation_net_gate(trade, df, _i, _atr_w, memory):
                trade = None
            if trade is not None and _momentum_dead_guard(trade, df, _i, _atr_w):
                if memory is not None:
                    try:
                        memory.log_defect(
                            "MOMENTUM-DEAD guard: "
                            f"{trade.get('setup_path', '?')} "
                            f"{trade.get('direction', '?')} stood down -- "
                            "the staircase stopped, tape is compression",
                            {"bar": int(_i)})
                    except Exception:
                        pass
                trade = None
            if trade is not None:
                _convert = _take_missed_retest_at_market(trade, df, _i, _atr_w)
                if not _convert:
                    _convert = _exhaustion_fade_refit(trade, df, _i, _atr_w)
            else:
                _convert = False
            # A conversion RE-EXPRESSES the trade as a market fill at the
            # close -- a new expression that must face the same thrust
            # gates the original did (08-25 16:00: the original limit
            # passed the guards, then MISSED_RETEST_MARKET converted it
            # into a fill opposing a live +45-pt thrust sequence).
            if isinstance(trade, dict) and _convert:
                trade = _thrust_aftermath(trade, df, _i, _atr_w, memory)
                if trade is None:
                    _convert = False
            # P4 TAPE-AWARE RESTATES (101-day forensics, universal):
            # every rule below re-reads the decision bar and either
            # converts a losing expression into the trade the tape was
            # offering, or stands down when the premise is falsified.
            # Reclaim-class paths are exempt from chase rules: for those
            # paths the displacement bar IS the evidence.
            if isinstance(trade, dict):
                trade = _p4_tape_restates(trade, df, _i, _atr_w, memory)
                if trade is None:
                    _convert = False
            # HAIRLINE-CONVERSION guard (Sep 22 16:00 forensics): a
            # converted MARKET fill whose FINAL risk sits in the noise
            # band (<0.5 ATR) on a bar that closed at its own extreme has
            # inherited a noise stop -- the bounce risk is maximal.  The
            # Nov 18 +17.30 and Sep 25 +21.05 conversions carried ~1-1.5
            # ATR of risk and are untouched; this only catches the 16:00
            # class (0.42-ATR stop inside the level zone).
            if isinstance(trade, dict) and _convert:
                _ph_r = abs(float(trade["entry_price"])
                            - float(trade["stop_loss"]))
                if _ph_r < 0.5 * _atr_w:
                    _ph_o = float(_sg(df, "open", _i))
                    _ph_h = float(_sg(df, "high", _i))
                    _ph_l = float(_sg(df, "low", _i))
                    _ph_c = float(_sg(df, "close", _i))
                    _ph_rng = max(_ph_h - _ph_l, 1e-9)
                    if (_ph_c >= _ph_h - 0.25 * _ph_rng
                            or _ph_c <= _ph_l + 0.25 * _ph_rng):
                        trade = None
                        _convert = False
                        if memory is not None:
                            try:
                                memory.log_defect(
                                    "HAIRLINE-CONVERSION guard: converted "
                                    f"fill carried {_ph_r:.2f} risk "
                                    "(<0.5 ATR) on a decision bar closing "
                                    "at its extreme -- bounce risk maximal",
                                    {"bar": int(_i)})
                            except Exception:
                                pass
            _audit_trade("staleconv", trade if _convert else None, _i)
    except Exception:
        pass
    # UNFILLED-LIMIT MARKET CONVERSION (at-signal generation): a LIMIT
    # whose entry already sits within $3.50 of the live price at
    # generation time is not a pullback entry any more -- the price is
    # AT the level now, the fill is ambiguous, and the position the
    # tape just handed should be taken, not gambled on a quote. Convert
    # LIMIT -> MARKET with the fill at the live close (stop and target
    # unchanged; the market geometry must still pay >=1.0R inside the
    # 1.6-ATR cap). A wide gap (a genuine pullback) stays a patient
    # LIMIT -- that is what limits are for.
    try:
        if isinstance(trade, dict) and str(
                trade.get("execution_type", "")).upper() == "LIMIT":
            _d_ep = float(trade["entry_price"])
            _d_dir = str(trade.get("direction", ""))
            _d_live = float(_sg(df, "close", _i))
            _gap = (_d_live - _d_ep) if _d_dir == "LONG" else (_d_ep - _d_live)
            if 0 < _gap <= 3.50:
                _m_ep = _d_live
                _m_risk = abs(_m_ep - float(trade["stop_loss"]))
                _m_reward = abs(float(trade["take_profit"]) - _m_ep)
                if (0 < _m_risk <= 1.6 * _atr_w
                        and _m_reward / max(_m_risk, 1e-9) >= 1.0):
                    trade["execution_type"] = "MARKET"
                    trade["entry_price"] = round(_m_ep, 2)
                    trade["restated"] = "P4_LIMIT_AT_PRICE"
                    if memory is not None:
                        memory.log_defect(
                            "UNFILLED-LIMIT market conversion: "
                            f"{trade.get('setup_path', '?')} {_d_dir} "
                            f"LIMIT {_d_ep:.2f} sat {_gap:.2f} from the "
                            f"live close -- converted to MARKET at "
                            f"{_m_ep:.2f} (the price is at the level now; "
                            "the pullback premise is spent)",
                            {"bar": int(_i)})
        _audit_trade("limitconv", trade if trade is not None else None, _i)
    except Exception:
        pass
    # The read that shipped with the trade was computed on the BUILDER's
    # geometry.  Every post-selection layer above may have changed the side,
    # entry, stop or target, so re-read the tape against the geometry that is
    # actually being handed to execution.  This does not gate the trade; it
    # keeps `room_r`, `first_obstacle`, `trader_read` and the analysis notes
    # honest about the order the bot is about to place.
    try:
        if isinstance(trade, dict):
            from .market_read import annotate_trade as _annotate_final, \
                read_market as _read_final
            _reg_f = (str(_sg(df, "main_regime", _i))
                      if "main_regime" in df.columns else "")
            _sub_f = (str(_sg(df, "sub_classifier", _i))
                      if "sub_classifier" in df.columns else "")
            _final_read = _read_final(
                df, _i, str(trade.get("direction", "")),
                main_reg=_reg_f, sub_clf=_sub_f,
                entry=float(trade["entry_price"]),
                stop=float(trade["stop_loss"]),
                target=float(trade["take_profit"]))
            _annotate_final(trade, _final_read)
            trade["htf_bias_at_signal"] = _final_read.get("h4_direction")
    except Exception:
        pass
    # ═════════════════════════════════════════════════════════════════════
    # TARGET-REALISM (wrapper exit, final expression): a fade whose TP
    # crosses the opposing run's origin pays the retrace or nothing.
    try:
        if isinstance(trade, dict):
            _atrw = float(U.safe_get(df, "atr", _i, 1.0)) or 1.0
            trade = _retest_tp_origin_cap(trade, df, _i, _atrw, memory)
    except Exception:
        pass
    # ═════════════════════════════════════════════════════════════════════
    # FINAL FALLBACK (wrapper exit): DISPLACEMENT-CONTINUATION — only
    # when the whole standard pipeline + guard chain yielded nothing.
    try:
        if not isinstance(trade, dict):
            # UNTRADED-SESSION CHARTER, REPLACED (Dec 3-4 forensics): the
            # coverage path exists to trade days the standard machinery would
            # sit out -- and the old rule banned it for the WHOLE DAY once any
            # trade had fired. On Dec 3 the engine shorted the 05:30/05:45
            # counter-trend fades, both stopped, and then REFUSED the day's
            # own +123-pt / +8.3-ATR one-way leg for eight straight hours; on
            # Dec 4 the 12:45 short banned the afternoon's +110-pt leg. The
            # intent of the charter (11-18: do not re-express the SAME
            # afternoon thesis and give back a paid trade) is preserved by
            # blocking the same thesis only: same direction, same price
            # neighbourhood, inside the campaign window. A different
            # direction, or the same direction away from the old entry, is a
            # new opportunity and gets traded.
            _d_cand = _displacement_continuation(df, _i, memory)
            if _d_cand is not None and memory is not None:
                # The bar index is NOT a clock here: every decision is taken on
                # a fixed-length window, so i is the same integer all session
                # long. The cooldown therefore runs on the decision TIMESTAMP.
                _same, _mins, _atr_c = _same_leg_fire(memory, df, _i, _d_cand)
                if _same:
                    try:
                        memory.log_defect(
                            "SAME-LEG stand-down: "
                            f"{_d_cand['direction']} @ "
                            f"{float(_d_cand['entry_price']):.2f} re-expresses "
                            f"the continuation fired {_mins:.0f} min ago "
                            "inside 3 ATR -- one entry per leg extension",
                            {"bar": int(_i)})
                    except Exception:
                        pass
                    return trade
            if _d_cand is not None:
                _d_final = _final_rr_gate(dict(_d_cand), df, memory)
                if _d_final is not None:
                    if memory is not None:
                        try:
                            memory.log_defect(
                                "DISPLACEMENT-CONT promoted (fallback): "
                                f"{_d_final['direction']} "
                                f"{_d_final.get('execution_type', 'LIMIT')} "
                                f"{_d_final['entry_price']:.2f} "
                                f"SL {_d_final['stop_loss']:.2f} "
                                f"TP {_d_final['take_profit']:.2f}; "
                                f"{_d_final.get('price_action_reason', '')}",
                                {"bar": int(_i)})
                            memory.record_campaign_fire(
                                str(_d_final["direction"]),
                                float(_d_final["entry_price"]), bar=int(_i))
                            memory._disp_last = {
                                "ts": pd.to_datetime(
                                    _sg(df, "datetime", _i), utc=True),
                                "dir": str(_d_final["direction"]),
                                "entry": float(_d_final["entry_price"]),
                            }
                        except Exception:
                            pass
                    return _d_final
    except Exception:
        pass
    return trade


def _risk_band_on() -> bool:
    return (os.environ.get("ATLAS_UPGRADES") != "0"
            and os.environ.get("ATLAS_RISKBAND", "1") != "0")


def _final_geometry(trade: Optional[dict], df: pd.DataFrame, i: int,
                    memory=None) -> Optional[dict]:
    """Judge the FINAL geometry, then let the generator fill the bar.

    The band belongs here, not inside `_final_rr_gate`: every conversion
    (`regime_arm`, `path_playbook`, `path_variant`, `entry_style`) runs AFTER
    the builder's gate, so a trade can leave the builder at 0.5 ATR and reach
    the relay at 1.3 ATR after a re-anchor.  Judging the pre-conversion number
    would refuse trades the variants had already repaired.

    Measured on the 12-day final set (resolved fills), by planned risk:
        <=0.8 ATR  2/17  -61.22 | 0.8-1.2 50.0% +135.84
        1.2-1.8    62.5% +228.83 | 1.8-3.0 16.7% -36.74
    A stop inside one bar's range is noise, not an invalidation; a stop past
    2 ATR (the repo's own MAX_RISK_ATR) means the quote is nowhere near the
    structure that would prove it wrong.  The rule never widens a stop and
    never moves a target.

    A noise-tight stop is REPAIRED, not dropped: `path_plays.relocate_noise`
    moves the entry out to the price this scenario's volatility actually
    reaches, carrying the stop (same geometry) or tightening it to the
    structural invalidation, and the trade is then accepted on the correct
    test -- the stop sits outside the tape's own adverse excursion
    (`stop_beyond_noise`).  Only a stop that cannot be made safe is dropped.

    When the trade is dropped (or the core produced none), the causal
    generator is offered the bar.  It can only ADD a candidate here, after all
    existing paths have finished, so it can never displace a shipped signal.
    """
    trade = _band_judge(trade, df, i, memory)
    if trade is None:
        try:
            from .opportunity_gen import generate as _generate
            reg = str(_sg(df, "main_regime", i)) if "main_regime" in df.columns else ""
            sub = str(_sg(df, "sub_classifier", i)) if "sub_classifier" in df.columns else ""
            gen = None
            # When the original plan was dropped by the band, the first
            # replacement should be the level-reactive read, not the same
            # generic generator that produced the rejected geometry.  The
            # reaction is the confirmed-pullback half; continuation is the
            # confirmed-impulse half.  Only then fall back to the generic
            # generator and the pre-emptive limit.
            try:
                from .level_geometry import build_level_reaction as _level_reaction
                gen = _level_reaction(df, i, reg, sub)
            except Exception:
                gen = None
            if gen is None:
                try:
                    from .level_geometry import build_continuation as _level_cont
                    gen = _level_cont(df, i, reg, sub)
                except Exception:
                    gen = None
            if gen is None:
                try:
                    from .level_geometry import build_candidate as _level_cand
                    gen = _level_cand(df, i, reg, sub)
                except Exception:
                    gen = None
            if gen is None:
                gen = _generate(df, i, reg, sub)
            if gen is not None:
                # NOTE: the per-path play layer is deliberately NOT run on the
                # generated trade here.  It was measured: re-quoting the
                # generator's own leg cost -14.20 on the 12 tapes (its quotes
                # are already sized to its thesis; a nearer re-quote only turns
                # a benign no-fill into a fill-and-lose).  The generator keeps
                # its own geometry and only the RR gate judges it.
                gen = _final_rr_gate(gen, df, memory)
                if gen is not None and memory is not None:
                    try:
                        memory.record_campaign_fire(
                            str(gen["direction"]),
                            float(gen["entry_price"]), bar=int(i))
                    except Exception:
                        pass
            trade = gen
        except Exception:
            trade = None
    return trade


def _band_judge(trade: Optional[dict], df: pd.DataFrame, i: int,
                memory=None) -> Optional[dict]:
    """The final noise band, applied to ONE candidate.

    A stop inside the noise is not a reason to drop the trade.  The directive:
    detect the volatility, acknowledge it, and relocate the entry to a better
    price the scenario will reach, carrying the stop with it (never widening
    it).  Repair first; only drop when no better, still-valid geometry exists.

    A small risk is safe when the stop sits outside this tape's own adverse
    excursion: that is the relocation's whole point, and the fixed 0.80 floor
    must not undo it.
    """
    if trade is None or not _risk_band_on():
        return trade
    try:
        # POST-THRUST ACCEPTANCE (10-01 02:00 forensics): this flow's
        # candidates bypass the wrapper's guard chain, so the accepted-thrust
        # gate is judged here as well -- a candidate opposing a thrust whose
        # break the tape has accepted (every close since beyond the
        # pre-thrust edge) is fighting settled continuation.
        _atrg = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        _at_verdict, _at_conv = _accepted_thrust_convert(trade, df, i, _atrg, memory)
        if _at_verdict == "convert":
            if memory is not None:
                try:
                    memory.log_defect(
                        "ACCEPTED-THRUST convert: "
                        f"{trade.get('setup_path', '?')} {trade.get('direction', '?')} "
                        "re-expressed as the continuation",
                        {"bar": i})
                except Exception:
                    pass
            return _at_conv
        if _at_verdict == "block":
            if memory is not None:
                try:
                    memory.log_defect(
                        "ACCEPTED-THRUST block: "
                        f"{trade.get('setup_path', '?')} {trade.get('direction', '?')} "
                        "opposed a settled thrust",
                        {"bar": i})
                except Exception:
                    pass
            return None
    except Exception:
        pass
    try:
        atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        risk = abs(float(trade["entry_price"]) - float(trade["stop_loss"]))
        # Part 5.1: the DIAGNOSIS decides the response -- the band must not lump
        # every stop-out into one "too tight" rule.  `inside_noise` and
        # `volatility_mismatch` are repaired by moving the ENTRY to the price
        # this scenario actually reaches (stop carried, never widened); a
        # `defensible` stop is safe even at a small risk because it already
        # clears the tape's own excursion; `structural_invalid` is not a trade
        # at all.  Measuring the reason is what makes the small-risk accept and
        # the forced repair possible without ever loosening the stop.
        # Part 5.1: the DIAGNOSIS decides the response, but only where the
        # measurement supports it.  `structural_invalid` -- a stop that is not
        # beyond any real invalidation (wrong side, or past the 2-ATR execution
        # ceiling) -- is refused outright.  A FORCED repair of every
        # inside_noise/volatility_mismatch stop was measured and rejected: it
        # moves winners whose stops were inside the chop but whose trade still
        # worked (-7.19 on the 12 tapes), so the band keeps its own measured
        # sub-0.8 relocation rule and the diagnosis gates only the
        # unambiguous case.
        _diag = "defensible"
        try:
            from .path_plays import diagnose_stop as _diagnose
            _diag = _diagnose(trade, df, i)
        except Exception:
            _diag = "defensible"
        if _diag == "structural_invalid":
            if memory is not None:
                try:
                    memory.log_defect(
                        f"FINAL-GEOMETRY rejected "
                        f"{trade.get('setup_path', '?')} "
                        f"{trade.get('direction', '?')} "
                        f"ep={float(trade['entry_price']):.2f} "
                        f"sl={float(trade['stop_loss']):.2f} "
                        f"(stop not beyond any real invalidation)", {"bar": int(i)})
                except Exception:
                    pass
            return None
        _safe = risk >= 0.80 * atr
        # NOTE: a band-level repair of every at-market stop that sits inside
        # the tape's noise was measured on the chain and REJECTED (+824.61 with
        # it vs +832.20 without, at 52 fills): those trades are stopped by
        # direction, not by entry distance, so moving the quote 0.2-0.3 ATR
        # only makes the same loss bigger.  That signature is converted in the
        # per-path play instead -- the path takes the confirmation break rather
        # than filling into the chop (`path_plays._confirm_break`).
        if risk < 0.80 * atr:
            try:
                from .path_plays import (relocate_noise as _relocate,
                                         stop_beyond_noise as _beyond)
                repaired = _relocate(trade, df, i)
                if repaired is not None:
                    trade = repaired
                    risk = abs(float(trade["entry_price"])
                               - float(trade["stop_loss"]))
                _safe = risk >= 0.80 * atr or bool(_beyond(trade, df, i))
            except Exception:
                _safe = False
        if (not _safe) or risk > 2.00 * atr:
            if memory is not None:
                try:
                    _why = (f"stop {risk / atr:.2f} ATR still inside the "
                            f"tape's noise" if risk < 0.80 * atr
                            else f"quote {risk / atr:.2f} ATR from its stop")
                    memory.log_defect(
                        f"FINAL-GEOMETRY rejected "
                        f"{trade.get('setup_path', '?')} "
                        f"{trade.get('direction', '?')} "
                        f"ep={float(trade['entry_price']):.2f} "
                        f"sl={float(trade['stop_loss']):.2f} "
                        f"risk={risk / atr:.2f} ATR ({_why})",
                        {"bar": int(i)})
                except Exception:
                    pass
            trade = None
    except Exception:
        pass
    return trade


def _select_daily_trade_core(
    day_records: list,
    df: pd.DataFrame,
    htf_slope_pct: float = 0.5,
    analysis_bar_idx: Optional[int] = None,
    precomputed_scores: Optional[dict] = None,
    memory=None,
    registry=None,
) -> Optional[dict]:
    """
    CRT/APA PRIMARY, baseline fallback.

    Architecture:
      1. CRT fires first → if it produces a trade, return immediately.
      2. APA fires second → if it produces a trade, return immediately.
      3. Memory continuation → remembered CRT candidate near price.
      4. Baseline fallback → DynamicOpportunityScorer + range geometry.
      5. Flat (None) when nothing qualifies.

    CRT/APA are the CORE signal generators. The statistical baseline only
    runs when neither CRT nor APA finds a setup. This eliminates the old
    pattern where baseline could beat CRT/APA on a raw score comparison.

    Args:
        day_records: list of dicts, one per session bar.
        df: full DataFrame with all perception + regime features.
        htf_slope_pct: 0-1 HTF slope percentile.
        analysis_bar_idx: completed-bar boundary for live analysis.
        precomputed_scores: optional {bar_idx: [(score, direction, idx, detail)]}.
        memory: optional MarketMemory — persistent state across cycles.

    Returns:
        dict with trade parameters, or None.
    """
    if not day_records:
        return None

    # ── Decision-eligible bars ───────────────────────────────────────────────
    # Session labels are CONTEXT, never a visibility switch.  Asian/overnight
    # bars used to be removed from this pool; the baseline scorer therefore
    # never updated on the bar being decided and the engine was blind while
    # price was printing.  Only true warm-up is excluded.
    session_records = _decision_session_records(day_records)

    min_bars = CFG.get("min_bars_before_selection", 8)
    _truncated = len(session_records) < min_bars

    # ── Regime (recent window) ───────────────────────────────────────────────
    _recent_records = session_records[-_RECENT_REGIME_BARS:]
    sub_clfs  = [r.get("sub_classifier", "BALANCED_ROTATION") for r in _recent_records]
    main_regs = [r.get("main_regime",    "RANGING")           for r in _recent_records]
    sub_clf   = Counter(sub_clfs).most_common(1)[0][0]
    main_reg  = Counter(main_regs).most_common(1)[0][0]

    if sub_clf == "TRENDING" and main_reg == "RANGING":
        sub_clf = "BALANCED_ROTATION"

    # ── Memory initialization ────────────────────────────────────────────────
    _memory = memory
    if _memory is None and _MarketMemory is not None:
        _memory = _MarketMemory()
    if _memory is not None:
        _adv_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        if 0 <= _adv_i < len(df):
            _memory.advance(df, _adv_i)

    # ── POSITIVE RANGE SETUPS FIRST (Oct 23, starvation fix) ────────────────
    # The structural range expressions must be evaluated before CRT/APA and
    # the baseline. When they sat in the fallback tail, an unrelated dead
    # candidate (Oct19 07:00 staircase) returned None first and the correct
    # sweep-rejection short was never reached. These setups own their own
    # structural SL/TP and are mutually exclusive by range location, so
    # evaluating them first is additive, not a filter.
    _pos_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
              else int(session_records[-1]["bar_idx"]))
    for _pos_fn in (_range_floor_retest_short, _range_sweep_rejection_short):
        _pos = _pos_fn(df, _pos_i, _memory, main_reg, sub_clf)
        if _pos is None:
            continue
        _pos_final = _final_rr_gate(_pos, df, _memory)
        if _pos_final is None:
            continue
        if _memory is not None:
            try:
                _memory.record_campaign_fire(
                    str(_pos_final["direction"]),
                    float(_pos_final["entry_price"]), bar=_pos_i)
            except Exception:
                pass
        return _pos_final

    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 0.5: V-RECLAIM CONTINUATION — the flush that failed IS the setup
    # ═══════════════════════════════════════════════════════════════════════════
    # A flush to a fresh extreme followed by a full reclaim bar closing at
    # its top and a hold bar is the failed-breakdown reclaim continuation.
    # Nothing outranks it: the opposing fade of a V-reclaim that closed at
    # its high is fighting fresh momentum (Nov 18 13:15 CRT_SNIPER class,
    # −1R in both the deploy run and as a re-expressed STOP).  Evaluated
    # BEFORE the CRT/AV fades so the tape's own evidence decides.
    try:
        _v_i0 = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _v_cand0 = _v_reclaim_continuation(df, _v_i0, memory)
        if _v_cand0 is not None:
            _v_final0 = _final_rr_gate(dict(_v_cand0), df, memory)
            if _v_final0 is not None:
                if memory is not None:
                    try:
                        memory.log_defect(
                            "V-RECLAIM promoted: "
                            f"{_v_final0['direction']} MARKET "
                            f"{_v_final0['entry_price']:.2f} "
                            f"SL {_v_final0['stop_loss']:.2f} "
                            f"TP {_v_final0['take_profit']:.2f}; "
                            f"{_v_final0.get('price_action_reason', '')}",
                            {"bar": int(_v_i0)})
                        memory.record_campaign_fire(
                            str(_v_final0["direction"]),
                            float(_v_final0["entry_price"]), bar=int(_v_i0))
                    except Exception:
                        pass
                return _v_final0
    except Exception:
        pass

    # ═══════════════════════════════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 1: CRT — PRIMARY SIGNAL GENERATOR
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    _crt_rejected_by_gate = False
    if (_ENH_MOD is not None and _ENH_MOD.enabled()
            and "crt_active" in df.columns and len(df) > 0):
        _crt_trade = None
        if analysis_bar_idx is not None and 0 <= int(analysis_bar_idx) < len(df):
            _crt_trade = _crt_sniper_trade(
                df, int(analysis_bar_idx), htf_slope_pct, main_reg, sub_clf,
                _memory, registry=registry)
        else:
            for _r in session_records:
                _ri = int(_r["bar_idx"])
                if 0 <= _ri < len(df):
                    _t = _crt_sniper_trade(df, _ri, htf_slope_pct, main_reg,
                                           sub_clf, _memory, registry=registry)
                    if _t is not None:
                        _crt_trade = _t
                        break
        if _crt_trade is not None:
            # CRT is the core signal — return immediately (after the universal
            # final-RR gate: no path ships a sub-1R trade, ever).
            # SINGLE GATE (Sep 23): gate once — a double call would re-run the
            # re-anchor mutations on already-mutated geometry.
            _gated = _final_rr_gate(_crt_trade, df, _memory)
            _crt_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
                      else int(session_records[-1]["bar_idx"]))
            _m5_crt_alt = _m5_grouped_leg_candidate(
                df, _crt_i, _memory, against_trade=_gated)
            if _m5_crt_alt is not None:
                if _memory is not None:
                    _memory.log_defect(
                        "M5 price-action alternative promoted over CRT market/stop "
                        "or rejected geometry; same-side and patient CRT limits "
                        "remain preferred", {"bar": _crt_i})
                return _m5_crt_alt
            # STAGED-LIMIT LEDGER (Sep 23, #240): register the shipped LIMIT
            # so a later favor-run can retire it (production sweeper parity).
            # bar=None → the ledger uses memory.bar (the analysis bar) — the
            # local `i` here is the dedup-loop index, a different scale.
            try:
                if (_gated is not None and _memory is not None
                        and str(_gated.get("execution_type", "")).upper() == "LIMIT"):
                    _memory.record_staged_limit(
                        str(_gated.get("direction")),
                        float(_gated.get("entry_price")),
                        float(_gated.get("take_profit")),
                        path=str(_gated.get("setup_path", "")))
            except Exception:
                pass
            if _gated is not None:
                return _gated
            # A rejected CRT setup may yield only to the independent causal
            # SBR model for this same completed bar. If that specific model
            # has no valid setup, preserve CRT's prior no-fallback semantics.
            _crt_rejected_by_gate = True

    # ═══════════════════════════════════════════════════════════════════════════
    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 1.5: TREND-MODE APA PRIORITY — RETIRED (Sep 30, ablation)
    # ══════════════════════════════════════════════
    # ABLATION CORRECTION (Sep 30, v16): probe2 changed two variables at
    # once (router retirement + universal CT-veto) and the sep17 collapse
    # was misattributed to the router — the veto in _final_rr_gate killed
    # the RANGE_FILL lower-high sellers, not the ship priority. Clean
    # single-variable chains prove the router NET-POSITIVE: sep18 +72.67
    # (ON) vs +45.03 (OFF) — the second update_apa advance is a FAST
    # LIFECYCLE that matures trend-day candidates at 2x bar cadence, which
    # is what stages the staircase winner inside the pullback window;
    # sep17 +76.95 (ON) vs +72.75 (OFF) — margin thin but non-negative on
    # both days. In TREND mode the trend-join path runs before the
    # counter-trend stages downstream (PATH 2 precedence over memory /
    # swing / AV is structural); PATH 1.5 returns on ship so PATH 2 only
    # runs when nothing shipped here.
    # PATH 1.1: causal CRT SBR reaction. Higher-priority CRT sniper signals
    # have already had first refusal. The helper reads only the 5M candles
    # fully contained in the just-closed 15M bar; support-break retests become
    # staged LIMIT recommendations, while failed-ceiling breaks remain close
    # entries.
    try:
        _sbr_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        from .level_reaction import build_level_sbr_trade as _build_sbr
        _sbr_trade = _build_sbr(df, _sbr_i, _memory)
        if _sbr_trade is not None:
            _sbr_entry = float(_sbr_trade["entry_price"])
            _sbr_atr = float(U.safe_get(df, "atr", _sbr_i, 1.0)) or 1.0
            _already_fired = False
            if _memory is not None:
                try:
                    _already_fired = _memory.is_campaign_fired(
                        "SHORT", _sbr_entry, atr=_sbr_atr, bar=_sbr_i)
                except Exception:
                    pass
            if not _already_fired:
                _sbr_final = _final_rr_gate(_sbr_trade, df, _memory)
                _m5_sbr_alt = _m5_grouped_leg_candidate(
                    df, _sbr_i, _memory, against_trade=_sbr_final)
                if _m5_sbr_alt is not None:
                    if _memory is not None:
                        _memory.log_defect(
                            "M5 price-action alternative promoted over CRT-SBR "
                            "market/stop or rejected geometry; staged SBR limits "
                            "remain preferred", {"bar": _sbr_i})
                    return _m5_sbr_alt
                if _sbr_final is not None:
                    if _memory is not None:
                        try:
                            if str(_sbr_final.get("execution_type", "")).upper() == "LIMIT":
                                _memory.record_staged_limit(
                                    "SHORT",
                                    float(_sbr_final["entry_price"]),
                                    float(_sbr_final["take_profit"]),
                                    path="CRT_SBR")
                            _memory.record_campaign_fire(
                                "SHORT", float(_sbr_final["entry_price"]),
                                bar=_sbr_i)
                        except Exception:
                            pass
                    return _sbr_final
            elif _memory is not None:
                _memory.log_defect(
                    f"CRT-SBR campaign dedup: SHORT {_sbr_entry:.2f} already "
                    "fired recently; wait for a fresh level test", {"bar": _sbr_i})
    except Exception:
        pass

    if _crt_rejected_by_gate:
        # PATH 5c: FLAG REJECT — an independent continuation setup is still
        # allowed when CRT produced a candidate the gate rejected; it cannot
        # displace a shipped signal because nothing shipped.
        try:
            from .flag_reject import flag_reject_trade as _flag_reject_trade
            _fr_ct_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
                        else int(session_records[-1]["bar_idx"]))
            _fr_ct = _flag_reject_trade(
                df, _fr_ct_i, _memory, main_reg, sub_clf)
            if _fr_ct is not None:
                _fr_ct_final = _final_rr_gate(_fr_ct, df, _memory)
                if _fr_ct_final is not None:
                    if _memory is not None:
                        _memory.record_campaign_fire(
                            str(_fr_ct_final["direction"]),
                            float(_fr_ct_final["entry_price"]),
                            bar=_fr_ct_i)
                    return _fr_ct_final
        except Exception:
            pass
        _br_ct_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
                    else int(session_records[-1]["bar_idx"]))
        _br_ct = _independent_break_retest(
            df, _br_ct_i, _memory, main_reg, sub_clf)
        if _br_ct is not None:
            return _br_ct
        # Both independent continuations declined.  The rejected CRT order is
        # not a reason to suppress the independent paths below; fall through.

    _mkt_mode = "RANGE"
    try:
        if "mkt_mode" in df.columns:
            _mm_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
                else int(session_records[-1]["bar_idx"])
            if 0 <= _mm_i < len(df):
                _mkt_mode = str(_sg(df, "mkt_mode", _mm_i))
    except Exception:
        _mkt_mode = "RANGE"
    if _update_apa is not None and _mkt_mode in ("TREND_UP", "TREND_DOWN"):
        _apa_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _apa_trade = _apa_continuation_trade(
            df, _apa_i, htf_slope_pct, main_reg, sub_clf, _memory)
        if _apa_trade is not None:
            _apa_gated = _final_rr_gate(_apa_trade, df, _memory)
            _m5_apa_alt = _m5_grouped_leg_candidate(
                df, _apa_i, _memory, against_trade=_apa_gated)
            if _m5_apa_alt is not None:
                if _memory is not None:
                    _memory.log_defect(
                        "M5 price-action alternative promoted over APA market/stop "
                        "or rejected geometry; same-side and patient APA limits "
                        "remain preferred", {"bar": _apa_i})
                return _m5_apa_alt
            # STAGED-LIMIT LEDGER (Oct 2 parity): a STAGED-CLUSTER-ENTRY APA
            # order is a resting LIMIT like any other �?" register it so the
            # favor-run sweeper can retire it (same rule as the CRT site).
            if _apa_gated is not None:
                _record_pending_trade_limit(_memory, _apa_gated, _apa_i)
                return _apa_gated
            # Final gate rejected APA.  That is not evidence against the
            # independent paths below, so keep evaluating them.

    #  PATH 2: APA — CONTINUATION SIGNAL GENERATOR
    # ═══════════════════════════════════════════════════════════════════════════
    if _update_apa is not None:
        _apa_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _apa_trade = _apa_continuation_trade(
            df, _apa_i, htf_slope_pct, main_reg, sub_clf, _memory)
        if _apa_trade is not None:
            _apa_gated = _final_rr_gate(_apa_trade, df, _memory)
            _m5_apa_alt = _m5_grouped_leg_candidate(
                df, _apa_i, _memory, against_trade=_apa_gated)
            if _m5_apa_alt is not None:
                if _memory is not None:
                    _memory.log_defect(
                        "M5 price-action alternative promoted over APA market/stop "
                        "or rejected geometry; same-side and patient APA limits "
                        "remain preferred", {"bar": _apa_i})
                return _m5_apa_alt
            if _apa_gated is not None:
                _record_pending_trade_limit(_memory, _apa_gated, _apa_i)
                return _apa_gated
            # Rejected APA geometry must not veto the independent join and
            # fallback paths below.

    #  PATH 2.1: FAILED-BREAKDOWN RECLAIM CONTINUATION (Oct 28)
    #  The conversion path for the fade that the session has contradicted:
    #  session low breaks a confirmed swing low by >= 1.5 ATR, a displacement
    #  closes back above it, and the retest of the displacement origin is
    #  staged as a LIMIT with a structural stop; target = first real pool.
    #  Additive: emits the continuation long instead of the contradicted
    #  short fade (which BOUNCE_JOIN now refuses in the same state).
    try:
        from .reclaim_cont import reclaim_continuation_long as _rc_long
        _rc_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
                 else int(session_records[-1]["bar_idx"]))
        if 0 <= _rc_i < len(df):
            _rc_trade = _rc_long(df, _rc_i, _memory)
            if _rc_trade is not None:
                _rc_final = _final_rr_gate(dict(_rc_trade), df, _memory)
                if _rc_final is not None:
                    if _memory is not None:
                        try:
                            if str(_rc_final.get("execution_type", "")).upper() == "LIMIT":
                                _memory.record_staged_limit(
                                    str(_rc_final["direction"]),
                                    float(_rc_final["entry_price"]),
                                    float(_rc_final["take_profit"]),
                                    bar=int(_rc_i), path="RECLAIM_CONT",
                                    thesis_level=_rc_final.get("reclaim_broken_level"))
                            _memory.record_campaign_fire(
                                str(_rc_final["direction"]),
                                float(_rc_final["entry_price"]), bar=int(_rc_i))
                            _memory.log_defect(
                                "RECLAIM_CONT promoted: "
                                f"{_rc_final['direction']} "
                                f"{_rc_final.get('execution_type', '?')} "
                                f"{_rc_final['entry_price']:.2f} "
                                f"SL {_rc_final['stop_loss']:.2f} "
                                f"TP {_rc_final['take_profit']:.2f}; "
                                f"{_rc_final.get('price_action_reason', '')}",
                                {"bar": int(_rc_i),
                                 "reclaim_disp_bar": _rc_final.get("reclaim_disp_bar")})
                        except Exception:
                            pass
                    return _rc_final
    except Exception:
        pass

    # BOUNCE_JOIN is an independent, causal trend-join path. It runs before
    # memory continuation and swing fades so a confirmed pivot reclaim can
    # express the continuation rather than being displaced by a same-level fade.
    try:
        _bj_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
                 else int(session_records[-1]["bar_idx"]))
        _bj = (_bounce_join_trade(df, _bj_i, _memory)
               if 0 <= _bj_i < len(df) else None)
        if _bj is not None:
            # Refine only a valid patient setup with a same-direction closed-5M
            # breakout/retest shelf. The existing stop and target are preserved.
            try:
                from .rejection_5m import get_5m_frame as _get_bj_m5_frame
                _bj_m5_retest = _refine_bounce_join_with_m5_retest(
                    df, _bj_i, _bj, _get_bj_m5_frame())
                if _bj_m5_retest is not None:
                    if _memory is not None:
                        _memory.log_defect(
                            "BOUNCE_JOIN limit refined to held closed-5M "
                            f"retest shelf {_bj_m5_retest['entry_price']:.2f}; "
                            f"prior entry {_bj['entry_price']:.2f}; "
                            "existing SL/TP preserved",
                            {"bar": _bj_i,
                             "m5_pivot_time": _bj_m5_retest.get("m5_pivot_time"),
                             "m5_breakout_time": _bj_m5_retest.get("m5_breakout_time")})
                    _bj = _bj_m5_retest
            except Exception:
                pass
            _bj_final = _final_rr_gate(dict(_bj), df, _memory)
            if _bj_final is not None and _memory is not None:
                try:
                    _memory.record_campaign_fire(
                        _bj_final["direction"],
                        float(_bj_final["entry_price"]), bar=_bj_i)
                except Exception:
                    pass
                _remember_bounce_join_stage(_memory, _bj_final, _bj_i)
            if _bj_final is not None:
                return _bj_final
    except Exception:
        pass  # keep the other independent signal paths available

    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 3: MEMORY CONTINUATION — remembered CRT candidate near price
    # ═══════════════════════════════════════════════════════════════════════════
    if _memory is not None:
        _mem_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        if 0 <= _mem_i < len(df):
            _mem_trade = _try_memory_continuation(
                df, _mem_i, htf_slope_pct, main_reg, sub_clf, _memory)
            if _mem_trade is not None:
                _mem_final = _final_rr_gate(_mem_trade, df, _memory)
                if _mem_final is not None:
                    return _mem_final
                # The remembered level's geometry failed the final contract;
                # do not let that suppress staircase/swing/AV alternatives.

    # ═══════════════════════════════════════════════════════════════════════════
    # ═══════════════════════════════════════════════════════════════════════
    #  PATH 5b: STAIRCASE REJOIN — LIMIT on the retrace, join the trend
    # ═══════════════════════════════════════════════════════════════════════
    #  An INDEPENDENT concept from every other path here (measured
    #  standalone before wiring: sep29 2 fills 2 wins +34.48, corpus
    #  +55.37).  It never takes a counter-trend position — it only joins
    #  the direction the market is already travelling, so it has no
    #  mechanism to cost one of the counter-trend trades that demonstrably
    #  pay (sep17 +55.06, sep18 +29.87).  See trading_engine/staircase.py
    #  for the full derivation and the three geometry variants that were
    #  measured and rejected before this one was chosen.
    #
    #  Placed here, ahead of the zone/sweep reaction paths, because on a
    #  staircase day those paths fire on every retracement and use it as
    #  permission to trade AGAINST the trend — which is precisely the
    #  sep29 failure (seven shorts, -49.31, into a fourteen-hour staircase
    #  whose honest read contains no short at all).
    try:
        _sc_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _sc_trade = _staircase_rejoin_trade(
            df, _sc_i, main_reg, sub_clf, _memory)
        if _sc_trade is not None:
            _sc_gated = _final_rr_gate(_sc_trade, df, _memory)
            try:
                if (_sc_gated is not None and _memory is not None
                        and str(_sc_gated.get("execution_type", "")).upper() == "LIMIT"):
                    _memory.record_staged_limit(
                        str(_sc_gated.get("direction")),
                        float(_sc_gated.get("entry_price")),
                        float(_sc_gated.get("take_profit")),
                        path=str(_sc_gated.get("setup_path", "")))
            except Exception:
                pass
            if _sc_gated is not None:
                return _sc_gated
            # The staged order was rejected by the final contract.  Release
            # its one-order lock so a valid staircase can recur, then let the
            # independent zone/sweep paths evaluate this same bar.
            try:
                _staircase_note_rejected(_memory)
            except Exception:
                pass
    except Exception:
        pass

    # ═══════════════════════════════════════════════════════════════════════
    #  PATH 6: SWING / S-R ZONE — HTF zone sweep-wick reaction (spec port)
    # ═══════════════════════════════════════════════════════════════════════════
    # Fires when a real HTF zone (PDL/PDH full-range or a >= 2-touch swing
    # cluster) just took a sweep wick that CLOSED back inside AND a
    # meaningful structural break confirmed the reaction — the swing spec's
    # confirmation model (wick = warning, close = evidence, structure break
    # = confirmation, retest/interaction = entry). Coexists with the other
    # paths: only reached when CRT/APA/AV/memory all passed on this bar.
    try:
        _sw_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _sw_atr = float(U.safe_get(df, "atr", _sw_i, 1.0)) or 1.0
        for _sw_dir in ("LONG", "SHORT"):
            from .swing_path import (
                htf_zones as _sw_zones_fn,
                recent_sweep_interaction as _sw_inter_fn,
                structural_break_confirmed as _sw_break_fn,
                build_swing_trade as _sw_build_fn,
            )
            _sw_zones = _sw_zones_fn(df, _sw_i, _sw_atr)
            if not _sw_zones:
                break
            # The wick, the reclaim and the retest are usually three different
            # 15M bars.  Scan the last three closed bars; the build uses the
            # interaction that caused the signal, not a same-bar re-detection.
            _sw_inter = _sw_inter_fn(df, _sw_i, _sw_zones, _sw_dir, _sw_atr, look=3)
            if _sw_inter is None:
                continue
            if not _sw_break_fn(df, _sw_i, _sw_dir, _sw_atr):
                continue  # wick without structural confirmation = WAIT (spec s.23)
            _sw_trade = _sw_build_fn(df, _sw_i, _sw_dir, _sw_atr,
                                     interaction=_sw_inter)
            if _sw_trade is None:
                continue
            # Spec s.18: prefer with-trend; a counter-trend swing reversal is
            # allowed ONLY at a major zone (weight >= 0.6 — a daily extreme
            # or a heavy multi-touch cluster), otherwise it is the §18
            # "random M15 signal in the middle of a trend" the spec rejects.
            _sw_w = float(_sw_trade.get("zone_weight", 0.5))
            if _memory is not None and _memory.htf_bias.get("direction"):
                if _sw_dir != _memory.htf_bias["direction"] and _sw_w < 0.6:
                    continue
            if _memory is not None and _memory.is_campaign_fired(
                    _sw_dir, float(_sw_trade["entry"]), _sw_atr, bar=_sw_i):
                continue
            _sw_score = min(0.9, 0.55 + 0.25 * _sw_w)
            _sw_final = _final_rr_gate(dict(
                bar_idx=_sw_i, bar_time=_sg(df, "datetime", _sw_i),
                direction=_sw_dir,
                entry_price=float(_sw_trade["entry"]),
                stop_loss=float(_sw_trade["sl"]),
                take_profit=float(_sw_trade["tp"]),
                tp_fill_wait=float(_sw_trade["tp"]),
                position_size=1,
                composite=_sw_score * 100, abs_composite=_sw_score * 100,
                opportunity_score=_sw_score, setup_tier="HIGH" if _sw_w >= 0.6 else "MEDIUM",
                setup_scenario="SWING_ZONE", forced_low_confidence=False,
                degenerate_forced=False, used_structural_tp=True,
                setup_state="SCORED", setup_quality=int(round(_sw_score * 6)),
                sweep_type="ZONE_SWEEP", sweep_reclaim=True,
                main_regime=main_reg, sub_classifier=sub_clf,
                regime_score=_sw_score, setup_path="SWING_ZONE",
                htf_bias_at_signal=(_memory.htf_bias.get('direction') if _memory else None),
                swing_zone=_sw_trade.get("zone_name"),
                swing_zone_weight=_sw_w,
                swing_wick_pen_atr=_sw_trade.get("penetration_atr"),
                structural_rr=_sw_trade.get("rr"),
            ), df, _memory)
            # GHOST-CAMPAIGN FIX: fire only on a shipped trade.
            if _sw_final is not None:
                if _memory is not None:
                    _memory.record_campaign_fire(
                        _sw_dir, float(_sw_trade["entry"]), bar=_sw_i)
                return _sw_final
            # This zone's geometry failed the final contract.  Keep the
            # opposite direction and the independent paths available.
            continue
    except Exception:
        pass  # swing path unavailable

    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 3.5: RE-ENTRY ENGINE — continuation within active campaign
    # ═══════════════════════════════════════════════════════════════════════════
    # After CRT/APA establishes a directional thesis, the re-entry engine
    # hunts for continuation entries when price retraces and resumes.
    # It uses the SAME persistent memory as CRT to track campaigns.
    if _memory is not None and hasattr(_memory, '_reentry_engine'):
        _rei_engine = _memory._reentry_engine
        if _rei_engine is not None and _rei_engine.campaign is not None and _rei_engine.campaign.is_active():
            _rei_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
                else int(session_records[-1]["bar_idx"])
            if 0 <= _rei_i < len(df):
                _rei_cand = _rei_engine.update(df, _rei_i, htf_slope_pct, registry)
                if _rei_cand is not None and _rei_cand.state == ReentryState.READY:
                    _rei_signal = _rei_cand.to_signal_dict(df, _rei_i, main_reg, sub_clf)
                    if _rei_signal is not None:
                        _rei_final = _final_rr_gate(_rei_signal, df, _memory)
                        if _rei_final is not None:
                            _rei_engine.mark_filled(_rei_cand)
                            return _rei_final
                        # A rejected re-entry is not a filled campaign and must
                        # not suppress the independent AV/baseline paths.

    # ── Zone Engine: unified S/R zone map for entries, targets, stops ────
    _zone_engine = ZoneEngine(registry) if registry is not None else None

    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 3.5: V-RECLAIM CONTINUATION — the flush that failed IS the setup
    # ═══════════════════════════════════════════════════════════════════════════
    # A flush to a fresh extreme followed by a full reclaim bar closing at
    # its top and a hold bar is the failed-breakdown reclaim continuation.
    # Nothing outranks it: the opposing fade of a V-reclaim that closed at
    # its high is fighting fresh momentum (Nov 18 13:15 CRT_SNIPER class,
    # −1R in both the deploy run and as a re-expressed STOP).  Evaluated
    # BEFORE the CRT/AV fades so the tape's own evidence decides.
    try:
        _v_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _v_cand = _v_reclaim_continuation(df, _v_i, memory)
        if _v_cand is not None:
            _v_final = _final_rr_gate(dict(_v_cand), df, memory)
            if _v_final is not None:
                if memory is not None:
                    try:
                        memory.log_defect(
                            "V-RECLAIM promoted: "
                            f"{_v_final['direction']} MARKET "
                            f"{_v_final['entry_price']:.2f} "
                            f"SL {_v_final['stop_loss']:.2f} "
                            f"TP {_v_final['take_profit']:.2f}; "
                            f"{_v_final.get('price_action_reason', '')}",
                            {"bar": int(_v_i)})
                        memory.record_campaign_fire(
                            str(_v_final["direction"]),
                            float(_v_final["entry_price"]), bar=int(_v_i))
                    except Exception:
                        pass
                return _v_final
    except Exception:
        pass

    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 4: A/V SWEEP — standalone liquidity sweep strategy
    # ═══════════════════════════════════════════════════════════════════════════
    try:
        from .av_sweep import update_av_sweep as _update_av_sweep
        _av_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _atr_val = float(U.safe_get(df, "atr", _av_i, 1.0)) or 1.0
        _av_candidates = _update_av_sweep(
            df, _av_i, _atr_val, registry=registry,
            memory=memory, htf_slope_pct=htf_slope_pct)
        # ── CLIMAX STAGE (user directive, Sep 19): when the confirmed A/V
        # chain produced NO candidate this bar, check for a HALF-FORMED A/V
        # — a vertical climax leg whose reversal is starting — and stage the
        # LIMIT at the climax so the trade rides the sequence completing
        # from the very turn, instead of waiting for a retest that often
        # never comes back. Confirmed A/V candidates keep priority.
        if not _av_candidates:
            try:
                from .av_sweep import detect_half_leg_climax as _detect_climax
                _clim = _detect_climax(df, _av_i, _atr_val)
                # R8 (Sep 27 audit): the STAIRCASE climax — near-vertical
                # velocity leg, no single exhaustion bar, no grind-window
                # roll yet (sep18 06:45: +4.3 ATR in 7 bars, first opposing
                # body close 06:50, 5.09R available). Same staged-limit ship
                # path, same guards; detection refined, nothing removed.
                if _clim is None:
                    from .av_sweep import detect_velocity_climax as _detect_vclim
                    _clim = _detect_vclim(df, _av_i, _atr_val)
            except Exception:
                _clim = None
            if _clim is not None and not (
                    _memory is not None and _memory.is_campaign_fired(
                        _clim["direction"], float(_clim["entry"]), _atr_val,
                        bar=_av_i)):
                # ONE-TRADE-PER-CLIMAX-CAMPAIGN (Sep 23): while a shipped
                # climax trade of the same direction is still OPEN, further
                # climax stages in its structural zone re-offer the same
                # thesis with drifting entries (Sep 18 09:45-10:45: five
                # LONG climax ships into one supply area, four stops).
                # Zone = entry-to-SL span extended 0.75x risk beyond entry.
                _clim_e = float(_clim["entry"])
                _clim_sl = float(_clim["sl"])
                if _clim["direction"] == "LONG":
                    _cz_top = _clim_e + 0.75 * abs(_clim_e - _clim_sl)
                    _cz_bot = _clim_sl
                else:
                    _cz_top = _clim_sl
                    _cz_bot = _clim_e - 0.75 * abs(_clim_e - _clim_sl)
                if _memory is not None and _memory.av_zone_campaign_hot(
                        _clim["direction"], _clim_e,
                        _cz_top, _cz_bot, bar=_av_i):
                    _clim = None
                # RETRACE-SIDE CHECK for climax stages too (G3): the climax
                # LIMIT must rest on the retrace side; a breakout-side
                # climax order is a mid-grind chase in reversal clothing.
                if _clim is not None:
                    _clim_close = float(_sg(df, "close", _av_i))
                    if ((_clim["direction"] == "LONG"
                         and _clim_e > _clim_close + 5.0)
                            or (_clim["direction"] == "SHORT"
                                and _clim_e < _clim_close - 5.0)):
                        _clim = None
                # ZONE-POLARITY VALIDATION (playbook Part 1) for climax
                # fades: same rule as the confirmed-AV site — the fade
                # needs an agreeing-polarity key level under/over it, and
                # an HTF-grade one (weight >= 0.6) when running against
                # the live 4H candle (Sep 18 00:45: SHORT into RBS support
                # vs BULL 4H — no opposition, full loss).
                if _clim is not None and _zone_engine is not None:
                    try:
                        _zs_c = _zone_engine.get_zone_summary(_clim_e, _atr_val)
                        _pol_ok = False
                        _w_top = 0.0
                        for _z in _zs_c["top_5"]:
                            if _z["dist_atr"] > 1.0:
                                continue
                            _zt = str(_z["type"])
                            if ((_clim["direction"] == "SHORT" and _zt in ("V", "RBS"))
                                    or (_clim["direction"] == "LONG" and _zt in ("A", "SBR"))):
                                continue
                            _pol_ok = True
                            _w_top = max(_w_top, float(_z["weight"]))
                        if not _pol_ok:
                            # EXTREME-SUBSTITUTION: a climax fade AT the
                            # day-session extreme is location-validated by
                            # the pool itself (09:00 win); the detector
                            # already enforces fade-at-extreme, so only
                            # counter-4H weight can still reject below.
                            _s0c = max(0, _av_i - 95)
                            if _clim["direction"] == "SHORT":
                                _at_ext = (float(_sg(df, "close", _av_i))
                                           >= float(df["high"].iloc[_s0c:_av_i + 1].max()) - 1.0 * _atr_val)
                            else:
                                _at_ext = (float(_sg(df, "close", _av_i))
                                           <= float(df["low"].iloc[_s0c:_av_i + 1].min()) + 1.0 * _atr_val)
                            if not _at_ext:
                                _clim = None
                        if _clim is not None:
                            _htf4_c = ("htf4_bull" in df.columns
                                       and not pd.isna(_sg(df, "htf4_bull", _av_i))
                                       and bool(_sg(df, "htf4_bull", _av_i)))
                            if ((_htf4_c and _clim["direction"] == "SHORT")
                                    or ((not _htf4_c) and _clim["direction"] == "LONG")):
                                if _w_top < 0.6:
                                    _clim = None
                    except Exception:
                        pass
                if _clim is None:
                    # guards rejected the stage — fall through to the
                    # confirmed-AV candidates and baseline (NEVER crash:
                    # an exception here would silently kill the whole
                    # A/V stage for this bar).
                    _clim = None
                else:
                    _clim_score = min(0.85, 0.55 + 0.2 * float(_clim.get("quality", 0.5)))
                if _clim is not None:
                    # The opposing-body velocity rollover is a MARKET entry,
                    # unlike the half-leg/velocity-peak LIMITs. Before this
                    # early-return branch commits that market thesis, offer
                    # the same causal 5M displacement/reclaim alternatives
                    # used by the confirmed A/V route. This is promotion of
                    # independently confirmed structure, not a veto: if no
                    # M5 setup passes its own geometry and memory checks, the
                    # original climax candidate proceeds unchanged.
                    _clim_alt = _m5_climax_market_alternative(
                        df, _av_i, _clim, _memory)
                    if _clim_alt is not None:
                        if _memory is not None:
                            try:
                                _memory.log_defect(
                                    "M5 structural alternative promoted over "
                                    "market AV velocity-rollover climax; staged "
                                    "climax LIMIT variants are not challenged",
                                    {"bar": int(_av_i),
                                     "climax_direction": str(_clim.get("direction", "")),
                                     "selected_direction": str(_clim_alt.get("direction", "")),
                                     "selected_path": str(_clim_alt.get("setup_path", ""))})
                            except Exception:
                                pass
                        return _clim_alt
                    _clim_trade = _final_rr_gate(dict(
                        bar_idx=_av_i, bar_time=_sg(df, "datetime", _av_i),
                        direction=_clim["direction"],
                        entry_price=float(_clim["entry"]),
                        stop_loss=float(_clim["sl"]),
                        take_profit=float(_clim["tp"]),
                        tp_fill_wait=float(_clim["tp"]), position_size=1,
                        composite=_clim_score * 100, abs_composite=_clim_score * 100,
                        opportunity_score=_clim_score, setup_tier="MEDIUM",
                        setup_scenario="AV_SWEEP", forced_low_confidence=False,
                        degenerate_forced=False, used_structural_tp=True,
                        setup_state="SCORED", setup_quality=int(round(_clim_score * 6)),
                        sweep_type="AV_CLIMAX", sweep_reclaim=True,
                        main_regime=main_reg, sub_classifier=sub_clf,
                        regime_score=_clim_score, setup_path="AV_SWEEP",
                        htf_bias_at_signal=(_memory.htf_bias.get('direction') if _memory else None),
                        av_original_level=float(_clim.get("climax_extreme", 0)),
                        av_sweep_price=float(_clim.get("climax_extreme", 0)),
                        av_sweep_depth=float(_clim.get("leg_atr", 0)),
                        candle_trigger=str(_clim.get("trigger", "CLIMAX")),
                        candle_trigger_strength=float(_clim.get("quality", 0.5)),
                        structural_rr=float(_clim.get("rr", 0)),
                    ), df, _memory)
                else:
                    _clim_trade = None
                # R9b — climax-site leg-target, POST-GATE (same placement fix
                # as R9: the 09:00 grind-climax SHORT banked +1.22R of an
                # 8.35R leg; extending pre-gate resurrected gate-killed
                # candidates). Reward-side only, with-trend only.
                if _clim_trade is not None:
                    try:
                        _clim_ct2 = False
                        if "htf4_bull" in df.columns and not pd.isna(_sg(df, "htf4_bull", _av_i)):
                            _clim_ct2 = ((_clim_trade["direction"] == "LONG" and not bool(_sg(df, "htf4_bull", _av_i)))
                                         or (_clim_trade["direction"] == "SHORT" and bool(_sg(df, "htf4_bull", _av_i))))
                        if not _clim_ct2:
                            _clim_risk2 = abs(float(_clim_trade["entry_price"]) - float(_clim_trade["stop_loss"]))
                            _clim_opp2 = (float(np.max(df["high"].iloc[max(0, _av_i - 95):_av_i + 1]))
                                          if _clim_trade["direction"] == "LONG"
                                          else float(np.min(df["low"].iloc[max(0, _av_i - 95):_av_i + 1])))
                            if _clim_trade["direction"] == "LONG" and "pdh" in df.columns and not pd.isna(_sg(df, "pdh", _av_i)):
                                _clim_opp2 = max(_clim_opp2, float(_sg(df, "pdh", _av_i)))
                            if _clim_trade["direction"] == "SHORT" and "pdl" in df.columns and not pd.isna(_sg(df, "pdl", _av_i)):
                                _clim_opp2 = min(_clim_opp2, float(_sg(df, "pdl", _av_i)))
                            _clim_tp2 = float(_clim_trade["take_profit"])
                            _clim_opp2 = (min(_clim_opp2, float(_clim_trade["entry_price"]) + 10.0 * _clim_risk2)
                                          if _clim_trade["direction"] == "LONG"
                                          else max(_clim_opp2, float(_clim_trade["entry_price"]) - 10.0 * _clim_risk2))
                            if (_clim_risk2 > 1e-9
                                    and abs(_clim_opp2 - float(_clim_trade["entry_price"])) / _clim_risk2 >= 3.0
                                    and ((_clim_trade["direction"] == "LONG" and _clim_opp2 > _clim_tp2)
                                         or (_clim_trade["direction"] == "SHORT" and _clim_opp2 < _clim_tp2))):
                                _clim_trade["take_profit"] = _clim_opp2
                                _clim_trade["tp_fill_wait"] = float(_clim_opp2)
                                _clim_trade["structural_rr"] = round(
                                    abs(_clim_opp2 - float(_clim_trade["entry_price"])) / _clim_risk2, 3)
                    except Exception:
                        pass
                # TREND-DISCIPLINE DOOR (Sep 29): the climax stage is a door,
                # not a bypass — a counter-trend climax stage needs the same
                # concrete evidence as every other fade (the sep28
                # knife-catch LONGs 4179/4145/4140 shipped through this
                # exact return while the guard chain sat downstream).
                if _clim_trade is not None:
                    if not _av_counter_evidence_ok(
                            df, _av_i, str(_clim_trade.get("direction")),
                            float(_clim_trade.get("entry_price", 0.0)),
                            float(_sg(df, "close", _av_i))):
                        _clim_trade = None
                # OPPOSITE-STAGE CONFLICT (Oct 1, v29): same rule as the
                # confirmed-AV site — never open a stage that hedges the
                # engine's own unresolved opposite position at this level.
                if (_clim_trade is not None and _memory is not None
                        and _memory.opposite_av_stage_conflict(
                            str(_clim_trade.get("direction")),
                            float(_clim_trade.get("entry_price", 0.0)),
                            atr=float(_sg(df, "atr", _av_i)) or 1.0,
                            bar=_av_i, df=df) is not None):
                    _clim_trade = None
                # GHOST-CAMPAIGN FIX: fire only on a shipped trade.
                if _clim_trade is not None and _memory is not None:
                    _memory.record_campaign_fire(
                        _clim["direction"], float(_clim["entry"]), bar=_av_i)
                    # ONE-TRADE-PER-CLIMAX-CAMPAIGN: open the zone campaign
                    # on ship; record_av_outcome closes it (parity).
                    try:
                        _memory.av_zone_campaign_open(
                            str(_clim["direction"]), _clim_e,
                            _cz_top, _cz_bot, bar=_av_i,
                            sl_level=float(_clim_trade.get("stop_loss", 0.0) or 0.0),
                            tp_level=float(_clim_trade.get("take_profit", 0.0) or 0.0))
                    except Exception:
                        pass
                    # STAGED-LIMIT LEDGER (Sep 23, #240 class): climax entries
                    # are LIMITs too — same favor-run retirement parity.
                    try:
                        if str(_clim_trade.get("execution_type", "")).upper() == "LIMIT":
                            _memory.record_staged_limit(
                                str(_clim_trade.get("direction")),
                                float(_clim_trade.get("entry_price")),
                                float(_clim_trade.get("take_profit")),
                                path=str(_clim_trade.get("setup_path", "")))
                    except Exception:
                        pass
                if _clim_trade is None:
                    # PATH 5c: an A/V climax candidate that failed its own
                    # gates must not blind the independent flag-reject
                    # continuation. Nothing shipped, so this cannot displace
                    # an existing signal.
                    try:
                        from .flag_reject import flag_reject_trade as _flag_reject_trade
                        _fr_av_i = (int(analysis_bar_idx)
                                    if analysis_bar_idx is not None
                                    else int(_av_i))
                        _fr_av = _flag_reject_trade(
                            df, _fr_av_i, _memory, main_reg, sub_clf)
                        if _fr_av is not None:
                            _fr_av = _final_rr_gate(_fr_av, df, _memory)
                            if _fr_av is not None:
                                if _memory is not None:
                                    _memory.record_campaign_fire(
                                        str(_fr_av["direction"]),
                                        float(_fr_av["entry_price"]),
                                        bar=_fr_av_i)
                                return _fr_av
                    except Exception:
                        pass
                    _br_av_i = (int(analysis_bar_idx)
                                if analysis_bar_idx is not None
                                else int(_av_i))
                    _br_av = _independent_break_retest(
                        df, _br_av_i, _memory, main_reg, sub_clf)
                    if _br_av is not None:
                        return _br_av
                if _clim_trade is not None:
                    return _clim_trade
                # Rejected climax geometry: keep the confirmed A/V candidates
                # and the baseline available on this same bar.
        if _av_candidates:
            # Keep the original RR rank, but do not let a contradicted top
            # market fade hide another independently detected A/V setup.
            # The helper promotes the highest-ranked non-conflicting candidate
            # and leaves the original top candidate in place if all conflict,
            # so the existing defer/log branch remains the final authority.
            _av_top = max(_av_candidates, key=lambda c: c.get("rr", 0))
            _best_av = _select_av_candidate_after_leg_conflict(
                df, _av_i, _av_candidates)
            if _best_av is None:
                _best_av = _av_top

            # V-RECLAIM CONTINUATION (Nov 18 13:15 forensics): a flush that
            # failed — fresh extreme taken out, then one bar reclaimed the
            # entire flush closing at its top, and the hold bar kept the V
            # close — is the reclaim continuation, not a fade.  An opposing
            # shorting-the-V candidate (the deploy CRT_SNIPER class, −1R in
            # both expressions) yields; a same-direction candidate does not
            # (the reclaim evidence is the trade's own premise).
            _v_recl = None
            try:
                _v_recl_raw = _v_reclaim_continuation(df, _av_i, _memory)
                if _v_recl_raw is not None:
                    _v_opposes = (
                        _best_av is not None
                        and str(_v_recl_raw.get("direction"))
                        != str(_best_av.get("direction", "")))
                    _v_no_av = _best_av is None
                    if _v_opposes or _v_no_av:
                        _v_recl = _final_rr_gate(
                            dict(_v_recl_raw), df, _memory)
            except Exception:
                _v_recl = None
            if _v_recl is not None:
                return _v_recl
            # PROMOTE A CLOSED-5M SWING RECLAIM OVER AN OPPOSING MARKET FADE.
            # This is additive: it only runs when A/V has already produced an
            # opposing candidate at the live 15M close, and it returns the
            # alternative only if the independent M5 structure and the common
            # final geometry gate both pass. It does not displace a patient AV
            # limit or a same-direction signal. Sep29 19:15 is the motivating
            # sequence: the AV short was entered as three closed 5M bars had
            # swept 4168.00, closed above the pivot high, and built a bullish
            # body leg; the first prior 15M swing objective was then reached
            # before the AV short's stop.
            _m5_final = _m5_micro_reclaim_candidate(
                df, _av_i, memory=_memory, against_trade=_best_av)
            if _m5_final is not None:
                return _m5_final
            # A second, distinct promotion path recognizes a grouped
            # displacement followed by a held pullback. It is also eligible
            # against an opposing AV quote only when that quote is effectively
            # at-market; an existing patient AV LIMIT is never displaced.
            try:
                from .rejection_5m import get_5m_frame as _get_grouped_m5
                from .level_reaction import (
                    build_m5_grouped_leg_retest_trade as _build_grouped_leg)
                _grouped_raw = _build_grouped_leg(
                    df, _av_i, _get_grouped_m5())
                if _m5_reclaim_opposes_market_av(
                        df, _av_i, _best_av, _grouped_raw):
                    _grouped_final = _m5_grouped_leg_candidate(
                        df, _av_i, _memory)
                    if _grouped_final is not None:
                        return _grouped_final
            except Exception as _grouped_exc:
                if _memory is not None:
                    try:
                        _memory.log_defect(
                            "M5 grouped-leg alternative unavailable: "
                            f"{type(_grouped_exc).__name__}",
                            {"bar": int(_av_i)})
                    except Exception:
                        pass
            if (_best_av is not None and _best_av is not _av_top
                    and _memory is not None):
                try:
                    _memory.log_defect(
                        "AV-LEG alternative promoted: selected highest-RR "
                        "candidate that does not contradict the grouped leg",
                        {"bar": int(_av_i),
                         "rejected_direction": str(_av_top.get("direction", "")),
                         "selected_direction": str(_best_av.get("direction", "")),
                         "selected_rr": float(_best_av.get("rr", 0.0) or 0.0)})
                except Exception:
                    pass
            _av_dir = _best_av["direction"]
            _av_entry = _best_av["entry_price"]
            _av_sl = _best_av["sl"]
            _av_tp = _best_av["tp"]
            _av_rr = _best_av["rr"]
            # NOTE (R9 placement fix, Sep 27): the with-trend leg-target TP
            # extension is applied AFTER _final_rr_gate below — extending TP
            # BEFORE the gate inflated planned RR and resurrected candidates
            # the gate had correctly killed for marginal geometry (sep18
            # 05:45 zombie: gate-killed at 1.2R, resurrected at 3.0R, lost
            # 1.6R). The gate must judge the trade's structural geometry;
            # the extension rewards trades that already passed it.

            # Campaign dedup: don't re-fire same A/V entry
            _av_camp_key = (_av_dir, round(_av_entry, 1))
            _av_is_dup = False
            if _memory is not None:
                _av_is_dup = _memory.is_campaign_fired(
                    _av_dir, _av_entry, _atr_val, bar=_av_i)
            # ZONE-POLARITY VALIDATION (Sep 23, playbook Part 1) — verdict
            # computed BEFORE the guard chain. "A CRT candle floating in
            # open space, away from any key level, is low quality and
            # should be skipped." An A/V reversal entry must sit at a zone
            # whose POLARITY agrees with the trade (SHORT at supply: A/SBR;
            # LONG at demand: V/RBS) AND — when the entry runs against the
            # live 4H candle — at an HTF-validated zone (weight >= 0.6).
            # 09:45/11:45 shorted a fresh V-demand against a BEAR 4H (no
            # opposition at all); 19:00/00:45 traded INTO the opposite
            # polarity. This is playbook step 1, not a stacked filter.
            _av_pol_pass = True
            if _zone_engine is not None:
                try:
                    _zs_chk = _zone_engine.get_zone_summary(_av_entry, _atr_val)
                    _pol_ok = False
                    _w_top = 0.0
                    for _z in _zs_chk["top_5"]:
                        if _z["dist_atr"] > 1.0:
                            continue
                        _zt = str(_z["type"])
                        if ((_av_dir == "SHORT" and _zt in ("V", "RBS"))
                                or (_av_dir == "LONG" and _zt in ("A", "SBR"))):
                            continue  # opposite polarity zone — not validation
                        _pol_ok = True
                        _w_top = max(_w_top, float(_z["weight"]))
                    # EXTREME-SUBSTITUTION (Sep 23): a sweep-reversal faded
                    # AT the day-session extreme has its location validated
                    # by the liquidity pool itself — the pool IS the level
                    # (09:00 win fades 1.65 ATR from registry zones but AT
                    # the session high; 00:45 loss had neither zone NOR
                    # extreme). Counter-4H still needs an HTF-grade zone.
                    _s0x = max(0, _av_i - 95)
                    if _av_dir == "SHORT":
                        _at_ext = (float(_sg(df, "close", _av_i))
                                   >= float(df["high"].iloc[_s0x:_av_i + 1].max()) - 1.0 * _atr_val)
                    else:
                        _at_ext = (float(_sg(df, "close", _av_i))
                                   <= float(df["low"].iloc[_s0x:_av_i + 1].min()) + 1.0 * _atr_val)
                    if not (_pol_ok or _at_ext):
                        _av_pol_pass = False
                    else:
                        _htf4_b = ("htf4_bull" in df.columns
                                   and not pd.isna(_sg(df, "htf4_bull", _av_i))
                                   and bool(_sg(df, "htf4_bull", _av_i)))
                        if ((_htf4_b and _av_dir == "SHORT")
                                or ((not _htf4_b) and _av_dir == "LONG")):
                            if _w_top < 0.6:
                                _av_pol_pass = False
                except Exception:
                    pass
            # RETRACE-SIDE CHECK (Sep 23, G3 — the "limit at expected
            # retracement" directive): an A/V SWEEP-REVERSAL entry rests on
            # the retrace side of the live close. A breakout-side fill
            # means the retrace already happened without us — shipping it
            # is a momentum chase, not the setup (Sep 18: all three
            # STOP-execution A/V trades — 03:00/05:00/11:45 — died within
            # 1-2 bars, MAE up to 11.5). The ±$5 relay misprice band stays
            # tradeable (MARKET-class fills).
            _av_close = float(_sg(df, "close", _av_i))
            _av_chase = ((_av_dir == "LONG" and _av_entry > _av_close + 5.0)
                         or (_av_dir == "SHORT" and _av_entry < _av_close - 5.0))
            if _av_is_dup:
                pass  # skip duplicate
            elif _av_chase:
                pass  # breakout-side A/V entry â€” chase, not reversal
            elif (_av_leg_wait := _av_market_opposes_grouped_leg(
                    df, _av_i, _av_dir, _av_entry, _av_close)):
                if _memory is not None:
                    try:
                        _memory.log_defect(
                            f"AV-LEG-CONFLICT: {_av_leg_wait}",
                            {"bar": int(_av_i), "direction": _av_dir})
                    except Exception:
                        pass
                pass  # reassess this sweep after the tape confirms the turn
            # TREND-DISCIPLINE DOOR (Sep 29, evidence-calibrated v2):
            # counter-trend A/V fades need concrete tape evidence — tested
            # boundary + no fresh expansion + near the level + agreeing
            # candle (or the flush-reclaim class). With-trend sweeps pass
            # untouched. This is the exact rule whose verified run culled
            # every sep28 knife-catch and sep18 mid-structure short.
            elif not _av_counter_evidence_ok(df, _av_i, _av_dir,
                                             _av_entry, _av_close):
                pass  # counter-trend without evidence — the knife-catch class
            # Zone-hot guard (A/V-specific: only blocks A/V strategy stops)
            elif memory is not None and memory.av_zone_hot(
                    _av_dir, _av_entry, bar=_av_i):
                pass  # skip this candidate, try next
            elif _memory is not None and _memory.av_zone_campaign_hot(
                    _av_dir, _av_entry,
                    float(_best_av.get("new_level_zone_top", 0.0) or 0.0),
                    float(_best_av.get("new_level_zone_bot", 0.0) or 0.0),
                    bar=_av_i):
                # ONE-TRADE-PER-ZONE (Sep 23): a same-direction candidate
                # inside the zone of an A/V trade that shipped and has not
                # yet RESOLVED is the same campaign, not a fresh setup
                # (Sep 18 10:00-10:45: five LONGs into one supply zone).
                pass  # same-zone campaign open — stay flat
            elif _memory is not None and _memory.opposite_av_stage_conflict(
                    _av_dir, _av_entry, atr=float(_sg(df, "atr", _av_i)) or 1.0,
                    bar=_av_i, df=df) is not None:
                # OPPOSITE-STAGE CONFLICT (Oct 1, v29 offline forensics): an
                # UNRESOLVED opposite-direction stage within 0.5 ATR means
                # the engine already holds a live thesis at this exact level
                # in the other direction. Taking both sides is a hedge, not
                # a trade (sep17 4286.30 SHORT vs the +74.25 LONG stage at
                # the same defended floor: −17.24, the day's Total DD;
                # sep28 bar 286 LONG vs its own open SHORT stage: −0.56).
                # The floor/ceiling just proved itself — re-join it later
                # WITH the resolved direction instead of fading it blind.
                try:
                    _memory.log_defect(
                        f"Opposite-stage conflict: {_av_dir} @ {_av_entry:.2f} "
                        f"fights an unresolved opposite stage — staying flat",
                        {"bar": int(_av_i)})
                except Exception:
                    pass
                pass  # hedging against our own live thesis — stay flat
            elif not _av_pol_pass:
                pass  # zone-polarity: no agreeing key level at the entry
            else:
                _av_score = 0.5 + _best_av.get("bonus_score", 0)
                _av_final = _final_rr_gate(dict(
                    bar_idx=_av_i, bar_time=_sg(df, "datetime", _av_i),
                    direction=_av_dir, entry_price=_av_entry,
                    stop_loss=_av_sl, take_profit=_av_tp,
                    tp_fill_wait=_av_tp, position_size=1,
                    composite=_av_score * 100, abs_composite=_av_score * 100,
                    opportunity_score=_av_score, setup_tier="MEDIUM",
                    setup_scenario="AV_SWEEP",
                    forced_low_confidence=False, degenerate_forced=False,
                    used_structural_tp=True, setup_state="SCORED",
                    setup_quality=int(round(_av_score * 6)),
                    sweep_type="AV_SWEEP", sweep_reclaim=True,
                    main_regime=main_reg, sub_classifier=sub_clf,
                    regime_score=_av_score,
                    setup_path="AV_SWEEP",
                    htf_bias_at_signal=(_memory.htf_bias.get('direction') if _memory else None),
                    # AV-specific fields
                    av_original_level=_best_av.get("original_level", 0),
                    av_sweep_price=_best_av.get("sweep_price", 0),
                    av_sweep_depth=_best_av.get("sweep_depth_atr", 0),
                    av_new_level=_best_av.get("new_level", 0),
                    av_rejection_quality=_best_av.get("rejection_quality", 0),
                    candle_trigger=_best_av.get("candle_trigger", "NONE"),
                    candle_trigger_strength=_best_av.get("candle_trigger_strength", 0.0),
                    structural_rr=_av_rr,
                ), df, _memory)
                # R9 — WITH-TREND SWEEP TARGETS THE LEG (post-gate placement,
                # Sep 27 v5 forensics: pre-gate extension inflated planned RR
                # and resurrected gate-killed candidates — the 05:45 zombie).
                # A sweep WITH the live 4H trend is the trend's own pullback
                # liquidity event; its draw is the leg's far pool (sep18
                # 09:00 banked +1.22R of an 8.35R leg). Counter-trend sweeps
                # keep the zone target. Reward-side only: the gate's risk and
                # geometry verdicts are untouched.
                if _av_final is not None:
                    try:
                        _av_ct2 = False
                        if "htf4_bull" in df.columns and not pd.isna(_sg(df, "htf4_bull", _av_i)):
                            _av_ct2 = ((_av_dir == "LONG" and not bool(_sg(df, "htf4_bull", _av_i)))
                                       or (_av_dir == "SHORT" and bool(_sg(df, "htf4_bull", _av_i))))
                        if not _av_ct2:
                            _av_risk2 = abs(float(_av_final["entry_price"]) - float(_av_final["stop_loss"]))
                            _av_opp2 = (float(np.max(df["high"].iloc[max(0, _av_i - 95):_av_i + 1]))
                                        if _av_dir == "LONG"
                                        else float(np.min(df["low"].iloc[max(0, _av_i - 95):_av_i + 1])))
                            if _av_dir == "LONG" and "pdh" in df.columns and not pd.isna(_sg(df, "pdh", _av_i)):
                                _av_opp2 = max(_av_opp2, float(_sg(df, "pdh", _av_i)))
                            if _av_dir == "SHORT" and "pdl" in df.columns and not pd.isna(_sg(df, "pdl", _av_i)):
                                _av_opp2 = min(_av_opp2, float(_sg(df, "pdl", _av_i)))
                            _av_tp2 = float(_av_final["take_profit"])
                            # 10R reach cap (benchmark-derived: the best
                            # live legs measured 8-9R; beyond that the target
                            # is a multi-day fantasy, not a session draw).
                            _av_opp2 = (min(_av_opp2, float(_av_final["entry_price"]) + 10.0 * _av_risk2)
                                        if _av_dir == "LONG"
                                        else max(_av_opp2, float(_av_final["entry_price"]) - 10.0 * _av_risk2))
                            if (_av_risk2 > 1e-9
                                    and abs(_av_opp2 - float(_av_final["entry_price"])) / _av_risk2 >= 3.0
                                    and ((_av_dir == "LONG" and _av_opp2 > _av_tp2)
                                         or (_av_dir == "SHORT" and _av_opp2 < _av_tp2))):
                                _av_final["take_profit"] = _av_opp2
                                _av_final["tp_fill_wait"] = float(_av_opp2)
                                _av_final["structural_rr"] = round(
                                    abs(_av_opp2 - float(_av_final["entry_price"])) / _av_risk2, 3)
                    except Exception:
                        pass
                # STALE-QUOTE CONVERT (Nov 18 10:00 forensics): when the
                # decision bar ITSELF touched the AV quote and the close
                # rejected it, the retest already played out — the resting
                # limit is stale (the tape ran: TP consumed below while the
                # quote never came back).  The converted market fill with
                # the rigid stop relocation is the trade.
                # GHOST-CAMPAIGN FIX: fire only on a shipped trade.
                if _av_final is not None and _memory is not None:
                    _memory.record_campaign_fire(
                        _av_dir, _av_entry, bar=_av_i)
                    # A shipped A/V LIMIT is still only a signal recommendation.
                    # Remember the newly tested level as its thesis so a later
                    # body-close through it can retire the unfilled fade and
                    # release the same-zone campaign for a valid SBR/RBS read.
                    _record_pending_trade_limit(_memory, _av_final, _av_i)
                    # ONE-TRADE-PER-ZONE (Sep 23): open the zone campaign on
                    # ship; record_av_outcome closes it (production parity).
                    try:
                        _memory.av_zone_campaign_open(
                            _av_dir, _av_entry,
                            float(_best_av.get("new_level_zone_top", 0.0) or 0.0),
                            float(_best_av.get("new_level_zone_bot", 0.0) or 0.0),
                            bar=_av_i,
                            sl_level=float(_av_final.get("stop_loss", 0.0) or 0.0),
                            tp_level=float(_av_final.get("take_profit", 0.0) or 0.0))
                    except Exception:
                        pass
                if _av_final is not None:
                    return _av_final
                # Rejected A/V geometry must not suppress the baseline.
    except Exception:
        pass  # A/V sweep unavailable

    # ═══════════════════════════════════════════════════════════════════════════
    #  PATH 5: BASELINE FALLBACK — statistical scorer + range geometry
    # ═══════════════════════════════════════════════════════════════════════════
    scorer = DynamicOpportunityScorer(df, sub_classifier=sub_clf,
                                      htf_slope_pct=htf_slope_pct,
                                      main_regime=main_reg,
                                      zone_engine=_zone_engine)

    # GHOST-CAMPAIGN FIX (Sep 23): deferred dedup registrations — recorded
    # only when the final gate actually ships the trade (see the tail of
    # this function). A gate rejection must never poison the dedup table.
    _base_crt_fire_id = None
    _pending_fire = None

    # Range setups are evaluated at the top of this function; no duplicate
    # fallback is kept here (a second evaluation could only repeat a rejected
    # gate verdict and re-log the same defect).

    if len(session_records) >= min_bars:
        skip_warmup = min_bars // 2
    else:
        skip_warmup = 0

    if precomputed_scores is not None:
        candidates = []
        if analysis_bar_idx is not None:
            _cands = precomputed_scores.get(int(analysis_bar_idx))
            if _cands:
                candidates = _cands
        else:
            for _k, _r in enumerate(session_records):
                if _k < skip_warmup:
                    continue
                _cands = precomputed_scores.get(int(_r["bar_idx"]))
                if _cands:
                    candidates.extend(_cands)
    else:
        for k, r in enumerate(session_records):
            if k < skip_warmup:
                continue
            scorer.update(r["bar_idx"])

        all_candidates = scorer.get_top_candidates(n=len(scorer._candidates))
        candidates = all_candidates
        if analysis_bar_idx is not None:
            candidates = [
                c for c in all_candidates
                if int(c[2]) == int(analysis_bar_idx)
            ]

    # DIRECTIONAL BIAS (root-cause fix): when the HTF leg is strongly
    # trending, do NOT let the baseline emit a counter-trend candidate that
    # will only fail range geometry and spam 'no structural range'. Instead
    # the baseline joins the leg and looks for with-trend setups. Counter-
    # trend fades still run through their own dedicated paths (CRT/AV) when
    # the tape genuinely reverses.
    try:
        _bias_dir = None
        if _memory is not None:
            _bias_dir = _memory.htf_bias.get("direction")
        if _bias_dir in ("LONG", "SHORT") and isinstance(candidates, list):
            _filtered = []
            for _c in candidates:
                try:
                    _cd = _c[1] if isinstance(_c, (tuple, list)) else None
                except Exception:
                    _cd = None
                if _cd is not None and _cd != _bias_dir:
                    continue
                _filtered.append(_c)
            if _filtered:
                candidates = _filtered
    except Exception:
        pass
    best_candidate = _select_best_trade_candidate(candidates, htf_slope_pct)
    best = None
    if best_candidate is not None:
        score, direction, idx, detail, tradeability = best_candidate
        best = dict(
            bar_idx=idx,
            score=score,
            direction=direction,
            sub_classifier=sub_clf,
            detail=detail,
            tradeability=tradeability,
        )

    if best is None:
        _m5_flat_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
                      else int(session_records[-1]["bar_idx"]))
        _m5_flat_trade = _m5_grouped_leg_candidate(
            df, _m5_flat_i, _memory)
        if _m5_flat_trade is not None:
            return _m5_flat_trade
        # PATH 5c: FLAG REJECT — the trend-continuation setup the bounce-flat
        # map found in sep28's blind morning (04:45 lower-high rejection).
        # Reached only when every higher-priority path and the baseline
        # scorer are empty, so it cannot displace an existing signal.
        try:
            from .flag_reject import flag_reject_trade as _flag_reject_trade
            _fr_trade = _flag_reject_trade(
                df, _m5_flat_i, _memory, main_reg, sub_clf)
            if _fr_trade is not None:
                _fr_final = _final_rr_gate(_fr_trade, df, _memory)
                if _fr_final is not None:
                    if _memory is not None:
                        _memory.record_campaign_fire(
                            str(_fr_final["direction"]),
                            float(_fr_final["entry_price"]), bar=_m5_flat_i)
                    return _fr_final
        except Exception:
            pass
        _br_m5 = _independent_break_retest(
            df, _m5_flat_i, _memory, main_reg, sub_clf)
        if _br_m5 is not None:
            return _br_m5
        if _memory is not None:
            _memory.log_defect(
                "No CRT/APA/baseline candidate — staying flat",
                {"bar": int(analysis_bar_idx) if analysis_bar_idx is not None
                 else int(session_records[-1]["bar_idx"])})
        return None

    # ── Baseline: exhaustion override ────────────────────────────────────────
    exhausted, opposite_best = _check_exhaustion_override(
        best, candidates, htf_slope_pct)
    if exhausted:
        if opposite_best is not None:
            _t_opp, _s_opp, _d_opp, _i_opp, _det_opp = opposite_best
            _i_opp = int(_i_opp)
            best = dict(
                bar_idx=_i_opp,
                score=_s_opp,
                direction=_d_opp,
                sub_classifier=sub_clf,
                detail=_det_opp,
                tradeability=_t_opp,
            )
            best["exhaustion_flipped"] = True
        _exh_cond = best.get("_exhaustion_cond", 0)
        if opposite_best is None and _exh_cond in (5, 16):
            best["exhaustion_detected"] = True

    # ── Baseline: consensus check ────────────────────────────────────────────
    top_candidates = scorer.get_top_candidates(n=5) if hasattr(scorer, 'get_top_candidates') else []
    if analysis_bar_idx is not None:
        top_candidates = [
            c for c in top_candidates
            if int(c[2]) == int(analysis_bar_idx)
        ]
    if len(top_candidates) >= 4 and not best.get("exhaustion_flipped", False):
        long_count  = sum(1 for c in top_candidates if c[1] == "LONG")
        short_count = sum(1 for c in top_candidates if c[1] == "SHORT")
        if long_count >= 4 or short_count >= 4:
            consensus_dir = "LONG" if long_count >= 4 else "SHORT"
            if best["direction"] != consensus_dir:
                consensus_candidates = [c for c in candidates if c[1] == consensus_dir]
                if consensus_candidates:
                    ranked_consensus = []
                    for c_score, c_dir, c_idx, c_detail in consensus_candidates:
                        t = _tradeability_score(c_score, c_detail, c_dir, htf_slope_pct)
                        ranked_consensus.append((t, c_score, c_dir, c_idx, c_detail))
                    ranked_consensus.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    if ranked_consensus:
                        _t_con, _s_con, _d_con, _i_con, _det_con = ranked_consensus[0]
                        if _t_con >= max(0.10, best.get("tradeability", 0) * 0.6):
                            best = dict(
                                bar_idx=int(_i_con),
                                score=_s_con,
                                direction=_d_con,
                                sub_classifier=sub_clf,
                                detail=_det_con,
                                tradeability=_t_con,
                            )

    # ── Baseline: truncated-session conviction gate ──────────────────────────
    if _truncated and best is not None:
        _bdet = best.get("detail", {}) or {}
        _rej_l_b = float(_bdet.get("rejection_long", 0.0))
        _rej_s_b = float(_bdet.get("rejection_short", 0.0))
        if max(_rej_l_b, _rej_s_b) < 0.70:
            # PATH 5c: the truncated-session conviction gate is about the
            # baseline scorer's in-day rejection evidence; the flag-reject
            # setup reads prior-day structure plus a completed 6-bar flag and
            # can stand on its own. Try it before staying flat.
            try:
                from .flag_reject import flag_reject_trade as _flag_reject_trade
                _fr_tr_i = (int(analysis_bar_idx)
                            if analysis_bar_idx is not None
                            else int(session_records[-1]["bar_idx"]))
                _fr_tr = _flag_reject_trade(
                    df, _fr_tr_i, _memory, main_reg, sub_clf)
                if _fr_tr is not None:
                    _fr_tr = _final_rr_gate(_fr_tr, df, _memory)
                    if _fr_tr is not None:
                        if _memory is not None:
                            _memory.record_campaign_fire(
                                str(_fr_tr["direction"]),
                                float(_fr_tr["entry_price"]), bar=_fr_tr_i)
                        return _fr_tr
            except Exception:
                pass
            _br_tr_i = (int(analysis_bar_idx)
                        if analysis_bar_idx is not None
                        else int(session_records[-1]["bar_idx"]))
            _br_tr = _independent_break_retest(
                df, _br_tr_i, _memory, main_reg, sub_clf)
            if _br_tr is not None:
                return _br_tr
            return None

    # ── Build baseline trade dict ────────────────────────────────────────────
    i         = best["bar_idx"]
    direction = best["direction"]
    score     = best["score"]
    detail    = best.get("detail", {})

    # ── MSNR DIRECTION ALIGNMENT (compression narrative) ─────────────────────
    if (_ENH_MOD is not None and _ENH_MOD.enabled()
            and _ENH_MOD.ENH.get("comp_dir_align", True)
            and "narrative" in df.columns and i < len(df)
            and str(_sg(df, "narrative", i)) == "COMPRESSION_BEFORE_EXPANSION"):
        _hs = htf_slope_pct
        if _hs is not None:
            _aligned = "LONG" if _hs > 0.50 else ("SHORT" if _hs < 0.50 else None)
            if _aligned is not None and _aligned != direction:
                _d = detail or {}
                for _a, _b in (("structure_long", "structure_short"),
                               ("momentum_long", "momentum_short"),
                               ("imbalance_long", "imbalance_short"),
                               ("liquidity_long", "liquidity_short"),
                               ("exhaustion_long", "exhaustion_short"),
                               ("rejection_long", "rejection_short")):
                    if _a in _d and _b in _d:
                        _d[_a], _d[_b] = _d[_b], _d[_a]
                direction = _aligned

    size, tier = _score_to_size_tier(score)
    thresholds = CFG
    t_b    = thresholds.get("tier_b_threshold", 0.55)
    forced = score < t_b
    degen  = score < 0.20

    entry_price = float(_sg(df, "close", i))
    atr         = U.safe_get(df, "atr", i, 1.0)
    if atr <= 0:
        atr = 1.0

    zone = _infer_zone(df, i, direction, atr)
    sl, tp, used_struct_tp, tp_fill_wait = _compute_sl_tp(
        df, i, direction, entry_price, zone, atr,
        sub_clf=sub_clf, htf_slope_pct=htf_slope_pct,
        main_regime=main_reg,
        sweep_reclaim=bool(detail.get("sweep_reclaim", False)))

    # ── Enhancement layer (additive) ────────────────────────────────────────
    _enh_res  = None
    _enh_ctx  = {}
    _enh_note = ""
    if _ENH_MOD is not None and _ENH_MOD.enabled() and "htf4_open" in df.columns:
        try:
            _enh_res = _ENH_MOD.apply_to_trade(
                df, i, direction, entry_price, sl, tp, atr, detail,
                htf_slope_pct=htf_slope_pct, sub_clf=sub_clf,
                main_regime=main_reg, used_struct_tp=used_struct_tp,
                tp_fill=tp_fill_wait,
                flipped=bool(best.get("exhaustion_flipped", False)))
        except Exception:
            _enh_res = None
        if _enh_res is not None:
            sl = _enh_res["sl"]
            tp = _enh_res["tp"]
            used_struct_tp = _enh_res["used_struct_tp"]
            tp_fill_wait = _enh_res["tp_fill"]
            score = float(np.clip(score + _enh_res["score_adj"], 0.0, 1.0))
            size, tier = _score_to_size_tier(score)
            forced = score < t_b
            degen  = score < 0.20
            _enh_ctx  = _enh_res["enh"]
            _enh_note = _enh_res["note"]

    # ── HTF RE-CHECK BEFORE RANGE GEOMETRY ──────────────────────────────────
    # SESSION HTF DRIFT AUDIT (refined Oct 26)
    # The old block compared current HTF with the FIRST CRT event of the
    # session, then flipped the already-built baseline trade.  That is stale
    # evidence applied after geometry: it could relabel a LONG as SHORT while
    # leaving LONG SL/TP in place, and it called a session-wide drift a fresh
    # opposite setup.
    #
    # Refinement: keep the observational read as diagnostic context, but never
    # rewrite direction or entry after SL/TP exist.  A real reversal must come
    # from its own sweep/BOS/reclaim path; this candidate is judged by the
    # structure it was actually built from.
    _crt_htf_flipped = False
    if "crt_active" in df.columns and bool(_sg(df, "crt_active", i)) \
       and "crt_session_htf" in df.columns:
        try:
            _htf_at_first_crt = (float(_sg(df, "crt_session_htf", i))
                                 if not pd.isna(_sg(df, "crt_session_htf", i))
                                 else htf_slope_pct)
            _htf_shift_crt = htf_slope_pct - _htf_at_first_crt
            _adverse_crt_drift = (
                (direction == "LONG" and _htf_shift_crt <= -0.20) or
                (direction == "SHORT" and _htf_shift_crt >= 0.20))
            if _adverse_crt_drift:
                _crt_htf_flipped = True
                if _memory is not None:
                    _memory.log_defect(
                        f"SESSION-HTF-DRIFT {direction} "
                        f"shift={_htf_shift_crt:+.2f}; kept original setup "
                        "direction and geometry (no post-geometry relabel)",
                        {"bar": int(i)})
        except Exception:
            pass

    # ── Baseline: structural range geometry ──────────────────────────────────
    _setup_path = "MIN_FORCED" if forced else "BASELINE"
    if _setup_path == "BASELINE" or _setup_path == "MIN_FORCED":
        _geo = _apply_range_geometry(df, i, direction, sl, tp, atr, detail,
                                     _memory)
        if _geo is None:
            _norange_bar = int(i)
            # COVERAGE WIRING (Oct 28): an empty baseline range is NOT evidence
            # that no setup exists. This early return used to skip every
            # independent alternative below it, so the M5 grouped/micro
            # reclaim, FLAG_REJECT and BREAK_RETEST builders never got their
            # turn on exactly the bars where the baseline was blind.
            # Measured on sep17: the audit1026 run shipped M5 winners at
            # 00:30/01:00/05:45 that post1026 silently dropped here.
            try:
                _m5_norange = _m5_grouped_leg_candidate(
                    df, int(i), _memory, against_trade=None)
                if _m5_norange is not None:
                    return _m5_norange
            except Exception:
                pass
            # V-reclaim continuation is tape structure in its own right: a
            # failed flush with a full reclaim does not need a session/CRT
            # range to be valid (Nov 18 13:15 fired while the baseline was
            # blind). Judge its geometry through the same final gate.
            try:
                _v_norange = _v_reclaim_continuation(df, int(i), _memory)
                if _v_norange is not None:
                    _v_final = _final_rr_gate(dict(_v_norange), df, _memory)
                    if _v_final is not None:
                        return _v_final
            except Exception:
                pass
            try:
                from .flag_reject import flag_reject_trade as _flag_reject_trade
                _fr_norange = _flag_reject_trade(
                    df, int(i), _memory, main_reg, sub_clf)
                if _fr_norange is not None:
                    _fr_norange_final = _final_rr_gate(
                        _fr_norange, df, _memory)
                    if _fr_norange_final is not None:
                        if _memory is not None:
                            try:
                                _memory.record_campaign_fire(
                                    str(_fr_norange_final["direction"]),
                                    float(_fr_norange_final["entry_price"]),
                                    bar=int(i))
                            except Exception:
                                pass
                        return _fr_norange_final
            except Exception:
                pass
            _br_geo = _independent_break_retest(
                df, int(i), _memory, main_reg, sub_clf)
            if _br_geo is not None:
                return _br_geo
            # WITH-TREND TAPE RETRACEMENT (the with-trend blind spot: this
            # branch fired while registry-fed counter-trend paths shipped
            # and lost on the SAME bars -- the engine blocked with-trend
            # longs while taking counter-trend shorts). The tape's live leg
            # with an internal pause IS the setup: displacement_continuation
            # builds it from OHLC alone (leg + resume-confirmation + leg
            # invalidation), with its own counter-day and counter-thrust
            # vetoes. No session/CRT range is required -- the candles are
            # the structure (user directive: conversion, not stand-down).
            try:
                from .displacement_cont import displacement_continuation \
                    as _tape_retrace
                _tr_geo = _tape_retrace(df, int(i), _memory)
                if _tr_geo is not None:
                    try:
                        if _memory is not None:
                            _memory.record_campaign_fire(
                                str(_tr_geo["direction"]),
                                float(_tr_geo["entry_price"]), bar=int(i))
                            _memory._disp_last = {
                                "ts": pd.to_datetime(
                                    _sg(df, "datetime", int(i)), utc=True),
                                "dir": str(_tr_geo["direction"]),
                                "entry": float(_tr_geo["entry_price"]),
                            }
                    except Exception:
                        pass
                    return _tr_geo
                # MATURE-LEG converter: the birth-window read slides off a
                # leg as it matures (Dec 3: five no-range stand-downs on a
                # +85 one-way trend). Reads the current leg over
                # {16,32,48}-bar close windows, enters only on the
                # resume-confirmation pause, allows counter-day rollovers
                # only after an accepted break of the prior leg's launch.
                from .displacement_cont import mature_leg_continuation \
                    as _mature_leg
                _ml_geo = None if os.environ.get("ATLAS_NO_MATURE") else _mature_leg(df, int(i), _memory)
                if (_ml_geo is not None
                        and _same_leg_fire(_memory, df, int(i), _ml_geo)[0]):
                    _ml_geo = None
                if _ml_geo is not None:
                    _ml_final = _final_rr_gate(dict(_ml_geo), df, _memory) \
                        if callable(globals().get("_final_rr_gate")) else _ml_geo
                    if _ml_final is not None:
                        try:
                            if _memory is not None:
                                _memory.record_campaign_fire(
                                    str(_ml_final["direction"]),
                                    float(_ml_final["entry_price"]), bar=int(i))
                                _memory._disp_last = {
                                    "ts": pd.to_datetime(
                                        _sg(df, "datetime", int(i)), utc=True),
                                    "dir": str(_ml_final["direction"]),
                                    "entry": float(_ml_final["entry_price"]),
                                }
                        except Exception:
                            pass
                        if _memory is not None:
                            try:
                                _memory.log_defect(
                                    "MATURE-LEG promoted (fallback): "
                                    f"{_ml_final['direction']} "
                                    f"{_ml_final.get('execution_type', 'STOP')} "
                                    f"{_ml_final['entry_price']:.2f} "
                                    f"SL {_ml_final['stop_loss']:.2f} "
                                    f"TP {_ml_final['take_profit']:.2f}; "
                                    f"{_ml_final.get('price_action_reason', '')}")
                            except Exception:
                                pass
                        return _ml_final
            except Exception:
                pass
            # ── TAPE-BUILT STRUCTURE (audited, NOT wired) ─────────────────
            # The deck's TL-Key -- a line tested twice, the third test is the
            # entry -- was implemented in trendline_key.py as an OHLC-derived
            # generator for exactly this branch, then measured standalone on
            # the cached tapes: 8 signals / 7 stops (Nov), 3 / 3 (Oct) in its
            # best variant, i.e. it does not pay as a naked path.  It is
            # therefore NOT wired here: adding a losing path is not a fix.
            # Its geometry is used where it does pay -- as an entry SHELF for
            # path_plays (a relocation of an already-justified trade), see
            # path_plays._gear_default.  Revisit when a variant clears a
            # held-out tape.
            # RANGE-FADE MEAN-REVERSION (the always-buildable range
            # charter): before logging the no-range stand-down, read the
            # tape's own 24-bar range -- wick-touch entries at the opposing
            # S/R edge, target the midpoint, side chosen by the larger
            # multi-day context (user directive). Judged through the same
            # final gate as every other candidate.
            try:
                from .mean_reversion import range_fade as _range_fade
                _mr_geo = _range_fade(df, int(i), _memory)
                if _mr_geo is not None:
                    _mr_final = _final_rr_gate(_mr_geo, df, _memory) \
                        if callable(globals().get("_final_rr_gate")) else _mr_geo
                    if _mr_final is not None:
                        if _memory is not None:
                            try:
                                _memory.record_campaign_fire(
                                    str(_mr_final["direction"]),
                                    float(_mr_final["entry_price"]),
                                    bar=int(i))
                            except Exception:
                                pass
                            try:
                                _memory.log_defect(
                                    f"RANGE-FADE promoted (no-range branch): "
                                    f"{_mr_final['direction']} "
                                    f"{_mr_final.get('execution_type', 'MARKET')} "
                                    f"{_mr_final['entry_price']:.2f} "
                                    f"SL {_mr_final['stop_loss']:.2f} "
                                    f"TP {_mr_final['take_profit']:.2f}")
                            except Exception:
                                pass
                        return _mr_final
            except Exception:
                pass
            if _memory is not None:
                try:
                    _memory.log_defect(
                        f"No structural range for {direction} @ bar "
                        f"{_norange_bar} (CRT/session/swing all unavailable) "
                        f"and no alternative path fired - staying flat",
                        {"bar": _norange_bar})
                except Exception:
                    pass
            return None
        if _geo is not None:
            if _memory is not None and _memory.zone_hot(
                    direction, _geo["entry_level"], atr, bar=int(i)):
                _memory.log_defect(
                    f"Zone-hot guard: {direction} @ {_geo['entry_level']:.1f} "
                    f"stopped recently — staying flat",
                    {"bar": int(i)})
                return _coverage_continuation(df, int(i), _memory, "zone-hot")
            if _memory is not None and _memory.direction_hot(
                    direction, bar=int(i)):
                _memory.log_defect(
                    f"Losing-streak guard: {direction} blocked",
                    {"bar": int(i)})
                return _coverage_continuation(df, int(i), _memory,
                                              "losing-streak")
            if _memory is not None and _geo.get("source") != "CRT" \
               and not _memory.bias_allows(direction):
                _memory.log_defect(
                    f"Premium/discount gate: {direction} on the "
                    f"{_memory.htf_bias.get('direction')} side",
                    {"bar": int(i)})
                # ACTION, NOT A VETO: in a trending tape this gate only ever
                # permits the counter-trend side (LONG is 'premium' all day
                # above the 4H open), which is why Dec 3 shorted fades while
                # the tape ran +123. Convert it: trade the displacement.
                return _coverage_continuation(df, int(i), _memory,
                                              "premium/discount")
            # Campaign dedup: prevent same-entry re-fires within 4 bars.
            # CRT-sourced geometry is exempt from the 4-bar campaign window
            # but NOT from the fired-events dedup — the baseline CRT path
            # (setup_path=CRT_RANGE) shares the sniper path's stable event-ID
            # format (HANDOVER §8.9) so one CRT zone can never emit more than
            # one order regardless of which builder produced it (Sep 8: the
            # same SHORT @ 4402.60 fired 4x in 1 hour via the baseline path).
            if _memory is not None and _geo.get("source") == "CRT":
                _base_crt_id = "CRT:{side}:{entry:.1f}".format(
                    side=direction,
                    entry=round(float(_geo.get("entry_level", entry_price)), 1))
                if hasattr(_memory, '_fired_events') and _base_crt_id in _memory._fired_events:
                    _memory.log_defect(
                        f"CRT fired-events dedup: {_base_crt_id} "
                        f"already fired — staying flat",
                        {"bar": int(i)})
                    return None
            elif _memory is not None:
                _cand_entry = float(_geo.get("entry_level", entry_price))
                # PENDING SIGNAL RETIREMENT: favor-run expiry or a confirmed
                # post-stage structure break means this staged thesis is no
                # longer valid. This updates strategy state only; it is not
                # an exchange order cancel or execution action.
                try:
                    _stale_key = _memory.staged_limit_stale(direction, _cand_entry)
                    if _stale_key is not None:
                        _memory.clear_staged_limit_key(_stale_key)
                        _memory.log_defect(
                            f"Staged-limit favor-run retired: {direction} "
                            f"@ {_cand_entry:.1f} (stage {_stale_key}) — "
                            f"window played out without filling; re-arm allowed",
                            {"bar": int(_memory.bar)})
                except Exception:
                    pass
                if _memory.is_campaign_fired(direction, _cand_entry, atr, bar=int(i)):
                    _memory.log_defect(
                        f"Campaign dedup: {direction} @ {_cand_entry:.1f} "
                        f"already fired — staying flat",
                        {"bar": int(i)})
                    return None
            # TRENDLINE-BOUNCE TIMING (user directive, Sep 19): in a
            # straight-line phase (extreme 15M LR-slope percentile) a
            # with-trend signal's structural entry often sits where price
            # never returns — a phantom pullback. The next leg's wick forms
            # at the last with-trend candle's body, so when the signal is
            # WITH-trend in such a phase, anchor the entry at that nearer
            # body shelf. This refines timing, it does not gate: SL/TP
            # thesis and path stay exactly as the geometry built them.
            try:
                # lr_slope_pct is a RAW % slope (e.g. 0.0005 = 0.05%/bar);
                # lr_slope_pct_rank is its 0-1 rolling percentile — the
                # correct scale for "straight-line phase" detection.
                _slope = float(_sg(df, "lr_slope_pct_rank", i)) \
                    if "lr_slope_pct_rank" in df.columns else 0.5
            except Exception:
                _slope = 0.5
            _straight_line_with_trend = (
                np.isfinite(_slope) and (
                    (direction == "LONG" and _slope > 0.75) or
                    (direction == "SHORT" and _slope < 0.25)))
            if _straight_line_with_trend and np.isfinite(atr) and atr > 0:
                _shelf = _with_trend_body_shelf(df, i, direction, atr)
                if _shelf is not None:
                    _cur_entry = float(_geo.get("entry_level", entry_price))
                    _cur_dist = abs(entry_price - _cur_entry)
                    _shelf_dist = abs(entry_price - _shelf)
                    # Refine a FARTHER resting level to the nearer body shelf,
                    # or rest at a very near shelf (<=1 ATR) when the geometry
                    # wanted entry at close — but never convert a close-entry
                    # into a far chase (that creates unfilled phantoms).
                    _near_cap = 1.0 * atr if _cur_dist == 0 else 2.0 * atr
                    if 0 < _shelf_dist < max(_cur_dist, 1e-9) or \
                            (_cur_dist == 0 and _shelf_dist <= _near_cap):
                        # RR-SURVIVAL GUARD (Sep 15 forensics): the shelf moves
                        # the entry DEEPER into the range on a fade — with the
                        # TP at the opposite boundary the refined entry can
                        # leave the trade with almost no reward (bar 220: geo
                        # built entry=4296.9 SL=4299.6 TP=4288.3 rr=3.2; shelf
                        # moved entry to 4288.5 -> reward 0.2 on risk 11.1,
                        # rr=0.018 shipped). A refinement is only an entry-
                        # timing change: it must keep the geometry's R:R
                        # healthy or it is rejected outright.
                        _shelf_sl = float(_geo["sl"])
                        _shelf_tp = float(_geo["tp"])
                        _shelf_risk = abs(_shelf - _shelf_sl)
                        _shelf_rr = (abs(_shelf_tp - _shelf) / _shelf_risk
                                     if _shelf_risk > 1e-9 else 0.0)
                        if _shelf_rr >= 2.0:
                            _geo["entry_level"] = _shelf
                        else:
                            _memory.log_defect(
                                f"Shelf refinement rejected: rr {_shelf_rr:.2f} "
                                f"< 2.0 after moving entry {_cur_entry:.2f} -> "
                                f"{_shelf:.2f} — keeping geo entry",
                                {"bar": int(i)})
            # SWING/SR-ZONE TRANSFORMATION (Swing-Behavioural spec, Sep 19):
            # a baseline trade that fired AT a real zone (daily PDL/PDH or a
            # >= 2-touch swing cluster) where price SWEPT the zone edge and
            # closed back inside is a swing-reaction trade — re-anchor its
            # geometry to the interaction: wick-body entry inside the zone,
            # SL beyond the wick extreme (structural invalidation, vol-aware
            # buffer), TP at the next weighted zone or session extreme.
            # Strict-on-thesis: strong acceptance beyond the zone (breakout)
            # kills the transformation; the baseline geometry remains.
            try:
                from .swing_path import transform_baseline_trade as _tbt
                _swing_t = _tbt(df, i, dict(
                    direction=direction,
                    entry_price=float(_geo.get("entry_level", entry_price)),
                    stop_loss=float(_geo["sl"]),
                    take_profit=float(_geo["tp"])), atr)
                if _swing_t is not None:
                    _geo["entry_level"] = float(_swing_t["entry"])
                    _geo["sl"] = float(_swing_t["sl"])
                    _geo["tp"] = float(_swing_t["tp"])
                    _enh_note += (" SWING_ZONE:" + str(_swing_t.get("zone_name", ""))
                                  + ":w" + str(_swing_t.get("zone_weight", 0)))
                    # REENTRY CAMPAIGN ROUTING (Bounce Intelligence, Sep 21):
                    # a pullback bounce within an active campaign is the same
                    # turning-point sequence re-triggered mid-trend — route it
                    # through reentry.py's campaign machinery so continuation
                    # tracking, exhaustion protection and re-entry candidates
                    # come from the ONE source of truth (no parallel
                    # implementation inside the swing path).
                    try:
                        from .reentry import ReentryEngine as _RE_Swing
                        if _memory is not None:
                            if not hasattr(_memory, '_reentry_engine') or _memory._reentry_engine is None:
                                _memory._reentry_engine = _RE_Swing()
                            if (_memory._reentry_engine.campaign is None
                                    or not _memory._reentry_engine.campaign.is_active()):
                                _memory._reentry_engine.start_campaign(
                                    direction=str(_swing_t["direction"]),
                                    strategy_source="SWING",
                                    entry_price=float(_swing_t["entry"]),
                                    stop_loss=float(_swing_t["sl"]),
                                    target=float(_swing_t["tp"]),
                                    htf_bias=htf_slope_pct,
                                    bar_idx=int(i),
                                    origin="SWING_ZONE",
                                )
                    except Exception:
                        pass
            except Exception:
                pass
            sl = _geo["sl"]
            tp = _geo["tp"]
            used_struct_tp = True
            tp_fill_wait = _geo["tp"]
            _enh_note += " " + _geo["note"]
            _enh_ctx["range_geo"] = _geo
            _geo_entry = _geo["entry_level"]
            if np.isfinite(_geo_entry) and _geo_entry != entry_price:
                entry_price = float(_geo_entry)
            _enh_ctx["crt_entry_level"] = _geo["entry_level"]
            _enh_ctx["range_atr"] = float(atr)
            if _geo.get("structural_rr") is not None:
                _struct_rr = _geo["structural_rr"]

            # 5M wick zone refinement
            # AUDIT FIX (Sep 17): this block previously replaced the geo SL with
            # a hairline m5-based stop computed from the M5 LEVEL (not the real
            # entry) and never re-checked the 2.0 RR floor — a "support" 88
            # points (6.6 ATR) below the entry produced SL=4265.8 on an entry of
            # 4356.5 with a fake rr=53. A refinement must (a) actually be near
            # the entry, (b) measure rr from the REAL entry, (c) never widen the
            # stop beyond the geo stop, and (d) satisfy the same RR floor.
            if direction == "LONG" and "m5_nearest_support" in df.columns:
                _m5_sup = float(_sg(df, "m5_nearest_support", i)) if not pd.isna(_sg(df, "m5_nearest_support", i)) else None
                _m5_sup_dist = float(_sg(df, "m5_support_dist_atr", i)) if not pd.isna(_sg(df, "m5_support_dist_atr", i)) else 999.0
                _m5_sup_touches = int(_sg(df, "m5_support_touches", i)) if "m5_support_touches" in df.columns else 0
                _geo_entry = _geo["entry_level"]
                if (_m5_sup is not None and _m5_sup_dist < 1.0 and _m5_sup_touches >= 2
                        and _m5_sup < _geo_entry and (_geo_entry - _m5_sup) <= 2.0 * atr
                        # STRUCTURAL AUTHORITY (Sep 23, #248): the 5M refinement
                        # may not re-tighten the stop back INSIDE the wick
                        # cluster the look-left SL just escaped (it did exactly
                        # that: widened 4341.6 -> swapped back to 4343.98, the
                        # stop-hunt zone). A tightened 5M stop must sit at or
                        # beyond the look-left anchor.
                        and (_geo.get("sl_cluster") is None
                             or _m5_sup <= float(_geo["sl_cluster"]))):
                        # BUGFIX (Sep 26, sep17 baseline crash): this branch
                        # referenced _5m_sl without ever assigning it —
                        # UnboundLocalError whenever the refinement conditions
                        # fired on a LONG. Mirror of the SHORT branch below:
                        # assign the 5M stop from the support (buffer below),
                        # enforce the same 2.0 RR floor measured from the REAL
                        # geo entry, and keep the no-wider-than-geo guard.
                        _5m_sl = _m5_sup - 0.15 * atr
                        _5m_rr = abs(tp - _geo_entry) / max(abs(_geo_entry - _5m_sl), 1e-9)
                        _geo_stop = abs(float(sl) - _geo_entry)
                        if _5m_rr > 2.0 and (_geo_entry - _5m_sl) <= max(_geo_stop, 0.4 * atr):
                            sl = _5m_sl
                            _enh_ctx["crt_entry_level"] = _m5_sup
                            _enh_ctx["range_atr"] = float(atr)
            elif direction == "SHORT" and "m5_nearest_resistance" in df.columns:
                _m5_res = float(_sg(df, "m5_nearest_resistance", i)) if not pd.isna(_sg(df, "m5_nearest_resistance", i)) else None
                _m5_res_dist = float(_sg(df, "m5_resistance_dist_atr", i)) if not pd.isna(_sg(df, "m5_resistance_dist_atr", i)) else 999.0
                _m5_res_touches = int(_sg(df, "m5_resistance_touches", i)) if "m5_resistance_touches" in df.columns else 0
                _geo_entry = _geo["entry_level"]
                if (_m5_res is not None and _m5_res_dist < 1.0 and _m5_res_touches >= 2
                        and _m5_res > _geo_entry and (_m5_res - _geo_entry) <= 2.0 * atr):
                    _5m_sl = _m5_res + 0.15 * atr
                    _5m_rr = abs(_geo_entry - tp) / max(abs(_5m_sl - _geo_entry), 1e-9)
                    _geo_stop = abs(float(sl) - _geo_entry)
                    if _5m_rr > 2.0 and (_5m_sl - _geo_entry) <= max(_geo_stop, 0.4 * atr):
                        sl = _5m_sl
                        _enh_ctx["crt_entry_level"] = _m5_res
                        _enh_ctx["range_atr"] = float(atr)
            _setup_path = "CRT_RANGE" if _geo.get("source") == "CRT" else "RANGE_FILL"
            # FM3 giveback fix: when baseline direction contradicts the live 4H
            # candle (Sep 8 #11/#26/#29 giveback pattern — entering during the
            # expansion wick then full giveback), convert the market entry to a
            # LIMIT at the expected retracement level. Refine, not remove.
            # EXTENDED (Sep 22 audit — 17:00 lesson): CRT_RANGE is no longer
            # exempt. A CRT reclaim whose direction contradicts the LIVE 4H
            # bias gets the same adaptive treatment (path-flip to the with-
            # trend retracement, else giveback-limit) — the 17:00 CRT LONG
            # bought a reclaim against a live SHORT 4H bias mid-consolidation
            # and paid the breakdown that followed.
            if _setup_path in ("RANGE_FILL", "CRT_RANGE"):
                try:
                    _htf4_dir_gb = None
                    if "htf4_bull" in df.columns and not pd.isna(_sg(df, "htf4_bull", i)):
                        _htf4_dir_gb = "BULL" if bool(_sg(df, "htf4_bull", i)) else "BEAR"
                    _against_htf4 = (
                        (direction == "LONG" and _htf4_dir_gb == "BEAR") or
                        (direction == "SHORT" and _htf4_dir_gb == "BULL"))
                    # PATH-FLIP (evolves the SWING-MD §18 block — Sep 16
                    # forensics: 6 baseline LIMIT shorts 0/6 into a grinding
                    # 4H uptrend, MaxDD 7R). Blocking is not profit: a failed
                    # countertrend signal in a CONFIRMED 4H trend is instead
                    # intelligence about where the trend's next pullback entry
                    # lives — flip it into a with-trend LTF retracement LIMIT
                    # with an HTF structural target (user directive Sep 19:
                    # "turn the countertrend shorts into buy limits at the LTF
                    # temporary retracement with a HTF target"). Only flips
                    # when the 4H trend AND 15M slope agree (a real trend, not
                    # a one-candle wiggle); otherwise stay flat — skipping is
                    # honest, blocking everything is not.
                    _flipped = False
                    _s5_flip_done = False  # defined even when the S5 block is skipped
                    # ── CHOCH S5/S4 LIMIT-FIRST (framework MD §11/§16, Sep 26) ──
                    # "Do not chase after the move": a candidate whose shared
                    # state shows PREVAILING-TREND pressure against it (S5,
                    # ta >= 0.5) with THIN confluence (score < 0.45 — not the
                    # course's S3/S6 setups) is priced as the fake-ChoCH /
                    # continuation-fuel class. The course's patient route:
                    # enter on the RETRACE into the zone, not at market into
                    # the trend. Reuses the EXISTING giveback-limit conversion
                    # below (phantom-guarded, RR-gated) — no new block, and
                    # candidates with no valid retracement shelf ship exactly
                    # as before (refine, never remove). Calibration evidence:
                    # sep10's 8 losses were all counter-trend market-fill
                    # chases while its 2 with-trend shorts paid 3R+ each.
                    _choch_s5_thin = False
                    try:
                        import os as _os_s5
                        if not _os_s5.environ.get("ATLAS_DISABLE_CHOCH"):
                            from .turning_point import read_turning_point as _s5_rtp
                            _s5_tp = _s5_rtp(df, i)
                            _s5_ch = _s5_tp.get("choch") or {}
                            _s5_ta = float(_s5_ch.get("trend_alignment", 0.0))
                            _s5_sc = float(_s5_ch.get("score", 0.0))
                            _choch_s5_thin = (_s5_ta >= 0.5 and _s5_sc < 0.45)
                            # R4 (Sep 27 forensics, sep18 19:00): a COUNTER-4H
                            # candidate with only S7-class confluence (real
                            # origin but NO approach sweep — the course's own
                            # 'the new zone becomes the liquidity and gets
                            # swept through' warning) must not fill MARKET at
                            # the zone lip. Route through the same
                            # flip-first/patient-limit machinery below; with no
                            # valid shelf it ships exactly as before (refine,
                            # never remove). With-trend trades are untouched.
                            if not _choch_s5_thin and 0.25 <= _s5_sc < 0.45 \
                                    and _s5_ta < 0.5:
                                try:
                                    if "htf4_bull" in df.columns and not pd.isna(_sg(df, "htf4_bull", i)):
                                        _s5_ct = ((direction == "LONG" and not bool(_sg(df, "htf4_bull", i)))
                                                  or (direction == "SHORT" and bool(_sg(df, "htf4_bull", i))))
                                        if _s5_ct:
                                            _choch_s5_thin = True
                                except Exception:
                                    pass
                            # 5M FULL-STACK PARTICIPATION (anti-cosmetic audit,
                            # Sep 26): the LTF runs its own BOS/sweep structure
                            # DURING the HTF approach — a thin S5-class candidate
                            # whose own 5M frame shows the course's
                            # sweep-and-reclaim at this bar is not a blind trend
                            # chase, so it keeps its fill instead of being
                            # demoted to the patient limit (S6-beats-S5, at LTF
                            # scale). Continuous evidence, never a gate.
                            if _choch_s5_thin and "m5_liq_sweep_score" in df.columns:
                                try:
                                    _m5_liq = float(_sg(df, "m5_liq_sweep_score", i))
                                    _m5_rev = (bool(_sg(df, "m5_ssl_sweep", i))
                                               if direction == "LONG"
                                               else bool(_sg(df, "m5_bsl_sweep", i)))
                                    if _m5_rev and _m5_liq >= 0.5:
                                        _choch_s5_thin = False
                                        _enh_note += " M5_SWEEP_RESCUE(S5-kept)"
                                except Exception:
                                    pass
                    except Exception:
                        _choch_s5_thin = False
                    if _against_htf4 and forced:
                        # 15M slope must agree with the 4H (real trend, not a
                        # one-candle wiggle) — lr_slope_pct is the engine's own
                        # zero-lag trend measure, already NaN-safe downstream.
                        _lr_raw = _sg(df, "lr_slope_pct", i) \
                            if "lr_slope_pct" in df.columns else 0.0
                        _lr = float(_lr_raw) if not pd.isna(_lr_raw) else 0.0
                        if _htf4_dir_gb == "BULL":
                            _flip_dir, _flip_trend = "LONG", _lr > 0.0005
                        else:
                            _flip_dir, _flip_trend = "SHORT", _lr < -0.0005
                        _flip = _trend_flip_trade(df, i, _flip_dir, atr) \
                            if _flip_trend else None
                        if _flip is not None:
                            direction = _flip_dir
                            entry_price, sl, tp = _flip
                            used_struct_tp = True
                            tp_fill_wait = tp
                            _flipped = True
                            _orig_dir = "SHORT" if _flip_dir == "LONG" else "LONG"
                            _enh_ctx["entry_mode"] = "TREND_FLIP_LIMIT"
                            _enh_ctx["tp_mode"] = "HTF_TREND_TARGET"
                            _enh_note += f" PATH_FLIP:{_orig_dir}->{_flip_dir}"
                        else:
                            # No valid with-trend pullback geometry — stay flat.
                            _memory.log_defect(
                                "Path-flip: countertrend forced signal vs 4H "
                                f"{_htf4_dir_gb} — no valid with-trend "
                                f"retracement, flat",
                                {"bar": int(i)})
                            return None
                    if (_against_htf4 or _choch_s5_thin) and not _flipped:
                        # USER DIRECTIVE (Sep 27, refines the S5 rotation): a
                        # counter-trend candidate should become a LIMIT at the
                        # temporary retracement ENTIRELY in the trend's own
                        # direction — the with-trend flip IS the primary
                        # outcome, not a special case. Only when no valid
                        # with-trend pullback geometry exists does it fall
                        # back to the same-direction giveback limit (patient
                        # entry, no chase); no shelf at all ships as before.
                        _s5_flip_done = False
                        if _choch_s5_thin and not _against_htf4 and _htf4_dir_gb in ("BULL", "BEAR"):
                            _s5_lr = float(_sg(df, "lr_slope_pct", i)) \
                                if "lr_slope_pct" in df.columns and not pd.isna(_sg(df, "lr_slope_pct", i)) else 0.0
                            _s5_fdir = "LONG" if _htf4_dir_gb == "BULL" else "SHORT"
                            _s5_ftrend = (_s5_lr > 0.0005) if _s5_fdir == "LONG" else (_s5_lr < -0.0005)
                            _s5_flip = _trend_flip_trade(df, i, _s5_fdir, atr) \
                                if _s5_ftrend else None
                            if _s5_flip is not None:
                                direction = _s5_fdir
                                entry_price, sl, tp = _s5_flip
                                used_struct_tp = True
                                tp_fill_wait = tp
                                _enh_ctx["entry_mode"] = "S5_TREND_FLIP_LIMIT"
                                _enh_ctx["tp_mode"] = "HTF_TREND_TARGET"
                                _enh_note += (" S5_FLIP:%s->%s@%.1f"
                                              % ("SHORT" if _s5_fdir == "LONG" else "LONG",
                                                 _s5_fdir, float(entry_price)))
                                _s5_flip_done = True
                        _gb_limit = _find_retracement_limit(df, i, direction, atr) \
                            if not _s5_flip_done else None
                        # R5 — COUNTER-TREND LIMIT-SIDE VALIDITY (Sep 27,
                        # run-frame forensics, sep18 10:45): a human never
                        # chases strength against the live 4H. A counter-trend
                        # LONG limit must rest BELOW price (buy the pullback
                        # INTO the level); a counter-trend SHORT limit ABOVE
                        # it. If the final entry is still on the chase side
                        # after the patient conversions above, rest it on the
                        # retracement side instead; with no valid shelf the
                        # chase has no edge at the price it would fill — skip
                        # honestly (the FIX-I precedent: no retracement, flat).
                        if (_against_htf4 and not _flipped and not _s5_flip_done
                                and np.isfinite(float(entry_price))):
                            _r5_close = float(_sg(df, "close", i))
                            _r5_chase = (
                                (direction == "LONG"
                                 and float(entry_price) > _r5_close + 0.01)
                                or (direction == "SHORT"
                                    and float(entry_price) < _r5_close - 0.01))
                            if _r5_chase:
                                _r5_lim = _find_retracement_limit(df, i, direction, atr)
                                _r5_ok = False
                                if _r5_lim is not None:
                                    if direction == "LONG" and _r5_lim < _r5_close:
                                        entry_price = float(_r5_lim); _r5_ok = True
                                    elif direction == "SHORT" and _r5_lim > _r5_close:
                                        entry_price = float(_r5_lim); _r5_ok = True
                                if _r5_ok:
                                    _enh_ctx["entry_mode"] = "CT_RETRACE_LIMIT"
                                    _enh_note += " R5:chase->retrace-limit"
                                else:
                                    _memory.log_defect(
                                        "R5: counter-trend chase-side entry, "
                                        "no retracement shelf — skip",
                                        {"bar": int(i)})
                                    return None
                        _s5_only = _choch_s5_thin and not _against_htf4
                        if _gb_limit is not None:
                            if direction == "SHORT" and _gb_limit > entry_price:
                                entry_price = float(_gb_limit)
                                _enh_ctx["entry_mode"] = ("GIVEBACK_LIMIT" if not _s5_only
                                                          else "GIVEBACK_LIMIT_S5")
                            elif direction == "LONG" and _gb_limit < entry_price:
                                entry_price = float(_gb_limit)
                                _enh_ctx["entry_mode"] = ("GIVEBACK_LIMIT" if not _s5_only
                                                          else "GIVEBACK_LIMIT_S5")
                    # ── CHOCH S3 MOMENTUM-CONFIRM ENTRY (course Scenario 3
                    # option 1, framework MD §11 candidate contract, Sep 26):
                    # when the shared state is at REVERSAL_TRIGGER with FULL
                    # confluence (verdict S3/S6 — a real unmitigated HTF
                    # origin behind the leg) aligned with the candidate, the
                    # course's aggressive option is to enter right as the
                    # ChoCH confirms instead of waiting for a deeper retrace
                    # that may never come. Context (sep18 forensics): the
                    # 14:30 CRT_RANGE LIMIT filled late (+0.61R banked of
                    # 7.38 MFE — fill timing left most of the ride on the
                    # table), and thin-confluence chases are the sep10
                    # disease. Continuous selector: only the high-confluence
                    # class converts to the confirm close; everything else
                    # keeps the patient limit. Fill at the confirm bar's
                    # live close (honesty-checked like every market fill)
                    # and still respects the 1.0R floor — thin-RR geometry
                    # stays with the limit. Measured outcome pending.
                    try:
                        import os as _os_cm
                        if not _os_cm.environ.get("ATLAS_DISABLE_CHOCH"):
                            from .turning_point import read_turning_point as _cm_rtp
                            _cm_tp = _cm_rtp(df, i)
                            _cm_ch = _cm_tp.get("choch") or {}
                            # 5M-CONFIRMED alternative (anti-cosmetic audit):
                            # a candidate in the S7-caution class (real origin,
                            # approach unswept on 15M) still earns the aggressive
                            # confirm-close fill when its OWN 5M frame printed a
                            # sweep-and-reclaim on the candidate's side — the
                            # nested-circle scenario: the LTF sweep is what
                            # confirms and times the HTF reaction.
                            _cm_m5 = False
                            if "m5_liq_sweep_score" in df.columns:
                                try:
                                    _m5_liq = float(_sg(df, "m5_liq_sweep_score", i))
                                    _m5_rev = (bool(_sg(df, "m5_ssl_sweep", i))
                                               if direction == "LONG"
                                               else bool(_sg(df, "m5_bsl_sweep", i)))
                                    _cm_m5 = bool(_m5_rev and _m5_liq >= 0.5
                                                  and float(_cm_ch.get("score", 0.0)) >= 0.25)
                                except Exception:
                                    _cm_m5 = False
                            _cm_elig = (str(_cm_ch.get("verdict")) in (
                                "S3_VALID_ORIGIN", "S6_FULL_CONFLUENCE")) or _cm_m5
                            if (str(_cm_tp.get("state")) == "REVERSAL_TRIGGER"
                                    and str(_cm_tp.get("direction")) == direction
                                    and _cm_elig):
                                _cm_close = float(_sg(df, "close", i))
                                _cm_rr = abs(float(tp) - _cm_close) / max(
                                    abs(_cm_close - float(sl)), 1e-9)
                                if _cm_rr >= 1.0:
                                    entry_price = _cm_close
                                    _enh_ctx["entry_mode"] = "CHOCH_MOMENTUM_CONFIRM"
                                    if _cm_m5:
                                        _enh_note += " M5_CONFIRMED(S7)"
                    except Exception:
                        pass
                    # ── POLARITY-AT-FILL GUARD (decision-logic upgrade, Sep 26
                    # forensics) ────────────────────────────────────────────
                    # Polarity audit evidence: sep10 01:45 & 04:00 and sep18
                    # 19:00 LONG losers all bought MARKET INTO an A-shape
                    # (supply) level at 0.00-0.03 ATR beyond the fill; every
                    # big winner (03:15 RBS, 09:00 A, 14:00/14:15 RBS,
                    # 17:45 A) entered on the CORRECT polarity side. Execution
                    # rule, not a selector: when the fill would be market/stop
                    # INTO an opposite-polarity registry level within 0.35 ATR
                    # (effective polarity = level TYPE grouping, FLIPPED
                    # inverts), stage the entry as the existing
                    # phantom-guarded retrace limit instead. No valid shelf ->
                    # ship exactly as before (refine, never remove).
                    try:
                        import os as _os_pol
                        if not _os_pol.environ.get("ATLAS_DISABLE_CHOCH"):
                            from .key_level_registry import LifecycleState as _LS_F
                            # INHERENT polarity from level TYPE (the registry's
                            # own broken/flipped grouping — A/EQH/PDH/SH/SBR/
                            # SWH are supply-side, V/EQL/PDL/SL/RBS/SWL
                            # demand-side; enum VALUES, and the `direction`
                            # attr is unset for most types). FLIPPED inverts;
                            # unknown types are skipped, not guessed.
                            _POL_SUPPLY = ("A", "EQH", "PDH", "SH", "SBR", "SWH")
                            _POL_DEMAND = ("V", "EQL", "PDL", "SL", "RBS", "SWL")
                            def _lv_is_supply(lv):
                                _lt = lv.level_type
                                _tv = _lt.value if hasattr(_lt, "value") else str(_lt)
                                if _tv in _POL_SUPPLY:
                                    _s = True
                                elif _tv in _POL_DEMAND:
                                    _s = False
                                else:
                                    return None
                                if getattr(lv, "lifecycle", None) == _LS_F.FLIPPED:
                                    _s = not _s
                                return _s
                            _em_pol = str(_enh_ctx.get("entry_mode", ""))
                            _already_patient = (_em_pol.startswith("GIVEBACK_LIMIT")
                                                or _em_pol in ("TREND_FLIP_LIMIT",
                                                               "S5_TREND_FLIP_LIMIT"))
                            if (registry is not None and _zone_engine is not None
                                    and _zone_engine.has_registry and not _flipped
                                    and not _already_patient
                                    and np.isfinite(float(entry_price))):
                                from .key_level_registry import LifecycleState as _LS
                                _pol_lv, _pol_d = None, None
                                for lv in _zone_engine._active_levels():
                                    if lv.lifecycle == _LS.BROKEN:
                                        continue
                                    # EFFECTIVE polarity (course rule): the
                                    # level's TYPE grouping decides the role and
                                    # a FLIPPED lifecycle inverts it (see
                                    # _lv_is_supply above).
                                    _is_supply = _lv_is_supply(lv)
                                    if _is_supply is None:
                                        continue
                                    if direction == "LONG":
                                        _d = float(lv.price) - float(entry_price)
                                        # OPPOSING level for a LONG = SUPPLY the
                                        # fill would run INTO (ahead, above).
                                        # Same-side demand below is fine.
                                        if not _is_supply:
                                            continue
                                    else:
                                        _d = float(entry_price) - float(lv.price)
                                        if _is_supply:
                                            continue
                                    # opposing level AT/INSIDE the fill:
                                    # ahead <= 0.10 ATR (the audited losers
                                    # filled 0.00-0.03 ATR into the level),
                                    # behind <= 0.05 ATR (just-cleared = fine;
                                    # a wider behind-window at high ATR admits
                                    # levels the fill already cleared).
                                    if _d < -0.05 * atr or _d > 0.10 * atr:
                                        continue
                                    if _pol_d is None or _d < _pol_d:
                                        _pol_d, _pol_lv = _d, lv
                                if _pol_lv is not None:
                                    _pol_lim = _find_retracement_limit(df, i, direction, atr)
                                    _pol_ok = False
                                    if _pol_lim is not None:
                                        if direction == "LONG" and _pol_lim < entry_price:
                                            entry_price = float(_pol_lim); _pol_ok = True
                                        elif direction == "SHORT" and _pol_lim > entry_price:
                                            entry_price = float(_pol_lim); _pol_ok = True
                                    if _pol_ok:
                                        _enh_ctx["entry_mode"] = "POLARITY_RETRACE_LIMIT"
                                        _enh_note += (" POLARITY_GUARD:fill-into-%s@%.1f"
                                                      "(%.2fATR)->retrace-limit"
                                                      % (_pol_lv.level_type.value,
                                                         float(_pol_lv.price),
                                                         max(_pol_d, 0.0) / max(atr, 1e-9)))
                                    else:
                                        _enh_note += " POLARITY_GUARD:no-shelf:as-is"
                    except Exception:
                        pass
                    # FIX C — countertrend look-left TP. A countertrend
                        # trade must take the NEAREST structural body, not the
                        # far range boundary (Sep 8 #346/#347: MFE 4.2-4.7R at
                        # 4407-4408 but TP 4411 was never reached -> full
                        # giveback; Sep 18 #243: MFE 30.06 then -18.58).
                        # Sep 23 RESTRUCTURE: runs for ALL counter-4H trades
                        # (not only when a giveback limit exists) and scans
                        # 96 bars structurally (parity with the FIX C SL
                        # look-left) — the old 10-bar/2xATR window made the
                        # >= 0.75x-risk window vanish for wide-stop trades.
                        # USER DIRECTIVE (Sep 27): NO TP tightening for
                        # counter-trend trades. A counter-trend signal must
                        # ship as a LIMIT at the temporary retracement ENTIRELY
                        # in the trend's direction (path-flip below), keeping
                        # its HTF trend target — the 0.75x-risk look-left cut
                        # re-introduces exactly the counter-trend far-TP chase
                        # this rotation removes. _against_htf4 covers both the
                        # original counter-trend fill AND the path-flipped
                        # trade (whose tp_mode is HTF_TREND_TARGET).
                        if (np.isfinite(entry_price) and np.isfinite(sl)
                                and not _against_htf4):
                            _risk_gb = abs(entry_price - sl)
                            if _risk_gb > 0.5:
                                # 0.75x (Sep 23, #243 lesson): the 1.0x rule
                                # demanded a body a FULL risk away. At 0.75x
                                # the nearest body qualifies; the final gate's
                                # 1.0R floor then honestly rejects sub-1R
                                # geometry (flat beats a doomed far-TP chase
                                # against the live 4H).
                                _min_d_gb = _risk_gb * 0.75
                                _body_c = []
                                for _kb in range(max(0, i - 96), i):
                                    _ob = float(_sg(df, "open", _kb))
                                    _cb = float(_sg(df, "close", _kb))
                                    if direction == "LONG":
                                        _bt = max(_ob, _cb)
                                        if entry_price < _bt < entry_price + 3.0 * atr:
                                            _body_c.append(_bt)
                                    else:
                                        _bb = min(_ob, _cb)
                                        if entry_price > _bb > entry_price - 3.0 * atr:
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
                    pass
            # Record campaign fire for dedup tracking. CRT_RANGE baseline
            # trades register their stable event ID in _fired_events instead
            # (same set the sniper path uses) — one CRT zone, one order.
            # GHOST-CAMPAIGN FIX (Sep 23 forensics): the fire used to be
            # recorded HERE, before _final_rr_gate ran. When the gate then
            # killed the trade (phantom-limit, geometry), the campaign stayed
            # "fired" for a trade that never shipped — Sep 18 10:45/11:00:
            # 'Campaign dedup: LONG @ 4374.9 already fired' blocked every
            # later valid re-fire at that level. The fire now moves AFTER the
            # gate verdict: only a trade that actually ships is remembered.
            if _setup_path == "CRT_RANGE":
                _base_crt_fire_id = "CRT:{side}:{entry:.1f}".format(
                    side=direction, entry=round(float(entry_price), 1))
            elif _memory is not None:
                _pending_fire = (direction, entry_price, int(i))
            if _enh_res is None:
                _enh_res = {}
            if _geo.get("source") == "CRT":
                _enh_res["entry_hint"] = "CRT_SNIPER"
                # FIX I — 1H rate-flow gate (Sep 9 #347): when the last TWO
                # 1H closes both run against the trade AND the current 15M
                # trigger bar is a violent countertrend expansion
                # (range >= 1.5x ATR), the countertrend flow is live. Enter
                # only on a retracement limit (existing _find_retracement_limit
                # mechanism); skip when no valid retracement level exists.
                try:
                    _1h_cols = [c for c in df.columns if c in
                                ("mtf_1h_open", "mtf_1h_close")]
                    if len(_1h_cols) == 2 and i >= 2:
                        _h_open = _sg(df, "mtf_1h_open", i)
                        _h_close = _sg(df, "mtf_1h_close", i)
                        _h_prev_close = (_sg(df, "mtf_1h_close", i - 1)
                                         if not pd.isna(_sg(df, "mtf_1h_close", i - 1))
                                         else _h_close)
                        if not (pd.isna(_h_open) or pd.isna(_h_close)):
                            _c1h = (float(_h_close) - float(_h_open))
                            _c1h_prev = (float(_h_close) - float(_h_prev_close))
                            _against_1h = (
                                (direction == "LONG" and _c1h < 0 and _c1h_prev < 0) or
                                (direction == "SHORT" and _c1h > 0 and _c1h_prev > 0))
                            _bar_rng = (float(_sg(df, "high", i)) -
                                        float(_sg(df, "low", i)))
                            _violent = atr > 0 and _bar_rng >= 1.5 * atr
                            if _against_1h and _violent:
                                _rf_limit = _find_retracement_limit(df, i, direction, atr)
                                _ok = False
                                if _rf_limit is not None:
                                    if direction == "SHORT" and _rf_limit > entry_price:
                                        entry_price = float(_rf_limit); _ok = True
                                    elif direction == "LONG" and _rf_limit < entry_price:
                                        entry_price = float(_rf_limit); _ok = True
                                if not _ok:
                                    _memory.log_defect(
                                        f"CRT rate-flow gate: 2x opposing 1H closes + "
                                        f"violent countertrend bar — no valid retracement, skip",
                                        {"bar": int(i)})
                                    return None
                                _enh_ctx["entry_mode"] = "CRT_RATEFLOW_LIMIT"
                except Exception:
                    pass
                # FIX I2 — CRT distribution-rejection re-check (Sep 9 #347).
                # Two consecutive 15M closes at the range extreme AGAINST the
                # trade direction, with price in the top/bottom quarter of the
                # recent 16-bar range = distribution wall. Do not fill market
                # into it: stage a retracement LIMIT (same mechanism as FIX I)
                # or skip when none exists. Refine-not-remove: the CRT
                # geometry itself stays valid; only the FILL timing changes.
                try:
                    if i >= 2:
                        _rngA = max(float(_sg(df, "high", i)) - float(_sg(df, "low", i)), 1e-9)
                        _rngB = max(float(_sg(df, "high", i-1)) - float(_sg(df, "low", i-1)), 1e-9)
                        _cposA = (float(_sg(df, "close", i)) - float(_sg(df, "low", i))) / _rngA
                        _cposB = (float(_sg(df, "close", i-1)) - float(_sg(df, "low", i-1))) / _rngB
                        _shut_against = (
                            (direction == "LONG" and _cposA <= 0.15 and _cposB <= 0.15) or
                            (direction == "SHORT" and _cposA >= 0.85 and _cposB >= 0.85))
                        if _shut_against:
                            # Wall test v2 (#347 forensics): the distribution tell
                            # is two extreme closes following a VERTICAL RUN, not
                            # position in the 16-bar band (band includes the spike
                            # top, masking it). Require an expansion bar (>= 1.3x
                            # rolling mean20 range) within the last 4 bars.
                            _w0d = max(0, i - 19)
                            _mean20d = sum(
                                float(_sg(df, "high", j)) - float(_sg(df, "low", j))
                                for j in range(_w0d, i)) / max(1, i - _w0d)
                            _vertical_run = _mean20d > 0 and any(
                                (float(_sg(df, "high", j)) - float(_sg(df, "low", j))) >= 1.3 * _mean20d
                                for j in range(max(0, i - 4), i))
                            if _vertical_run:
                                try:
                                    from .gate_census import record_gate
                                    record_gate("I2_CRT_DISTRO", True, "wall_detected",
                                                df=df, bar=i, direction=direction,
                                                site="opportunity.CRT")
                                except Exception:
                                    pass
                                _i2_limit = _find_retracement_limit(df, i, direction, atr)
                                _i2_ok = False
                                if _i2_limit is not None:
                                    if direction == "LONG" and _i2_limit < entry_price:
                                        entry_price = float(_i2_limit); _i2_ok = True
                                    elif direction == "SHORT" and _i2_limit > entry_price:
                                        entry_price = float(_i2_limit); _i2_ok = True
                                if _i2_ok:
                                    _enh_ctx["entry_mode"] = "CRT_DISTRO_LIMIT"
                                else:
                                    try:
                                        from .gate_census import record_gate
                                        record_gate("I2_CRT_DISTRO", False, "no_retracement_skip",
                                                    df=df, bar=i, direction=direction,
                                                    site="opportunity.CRT")
                                    except Exception:
                                        pass
                                    _memory.log_defect(
                                        f"CRT distro-rejection gate: 2x extreme closes "
                                        f"against at range wall — no retracement, skip",
                                        {"bar": int(i)})
                                    return None
                except Exception:
                    pass
                # FIX 1: CRT entries use LIMIT at the swept boundary.
                # When the current close is past the boundary (price already moved),
                # skip — the entry was missed. This prevents chasing.
                _crt_entry_price = float(_geo.get("entry_level", entry_price))
                if direction == "SHORT" and entry_price < _crt_entry_price:
                    # Price already below swept boundary — entry was missed
                    entry_price = _crt_entry_price  # use the swept boundary
                elif direction == "LONG" and entry_price > _crt_entry_price:
                    entry_price = _crt_entry_price
            else:
                _enh_res["entry_hint"] = "RANGE_FILL"

            # ── CRT STRUCTURAL LOOK-LEFT TP (predominant for CRT_RANGE) ────
            # GAVE_BACK investigation: MFE peaks at ~9pts but TP is 20pts away.
            # Fix: look left at previous candle bodies for structural targets.
            if _setup_path == "CRT_RANGE" and i >= 5:
                _lookback_b = min(10, i)
                _sl_dist_b = abs(entry_price - sl) if np.isfinite(sl) else 0
                _body_candidates = []
                for _kb in range(max(0, i - _lookback_b), i):
                    _ob = float(_sg(df, "open", _kb))
                    _cb = float(_sg(df, "close", _kb))
                    if direction == "LONG":
                        _bt = max(_ob, _cb)
                        if _bt > entry_price and _bt < entry_price + 2.0 * atr:
                            _body_candidates.append(_bt)
                    else:
                        _bb = min(_ob, _cb)
                        if _bb < entry_price and _bb > entry_price - 2.0 * atr:
                            _body_candidates.append(_bb)
                if _body_candidates and _sl_dist_b > 0.5:
                    # Pick nearest body that gives >= 0.9R
                    _min_dist = _sl_dist_b * 0.9
                    if direction == "LONG":
                        _valid_b = [b for b in _body_candidates if (b - entry_price) >= _min_dist]
                        if _valid_b:
                            _look_tp = float(min(_valid_b, key=lambda b: b - entry_price))
                            _look_rr = (_look_tp - entry_price) / _sl_dist_b
                            if _look_rr >= 1.0:
                                tp = _look_tp
                                _enh_note += " CRT_LOOKLEFT_TP"
                    else:
                        _valid_b = [b for b in _body_candidates if (entry_price - b) >= _min_dist]
                        if _valid_b:
                            _look_tp = float(max(_valid_b, key=lambda b: entry_price - b))
                            _look_rr = (entry_price - _look_tp) / _sl_dist_b
                            if _look_rr >= 1.0:
                                tp = _look_tp
                                _enh_note += " CRT_LOOKLEFT_TP"

    # ── STAGED-ENTRY TP REALISM (Sep 18 fresh-day forensics) ────────────────
    # When the entry is staged at a retracement LIMIT (GIVEBACK_LIMIT /
    # CRT_RATEFLOW_LIMIT / CRT_DISTRO_LIMIT / TREND_FLIP_LIMIT), the SL/TP
    # were computed for the ORIGINAL close-anchored trade — the TP can sit a
    # fantasy distance away (Sep 18 12:00: staged entry 4374.4, TP=strong_low
    # 4334.4 = 5.9 ATR; price ran +24 pts = 2.2R in favor, never reached it,
    # V-reversed, stopped -1R. Twice. MaxDD 45.18 = 7R). A staged entry is a
    # pullback scalp INTO an existing move: its target must be reachable.
    # Cap the TP at 3 ATR from the STAGED entry — reachable, still wide —
    # and re-verify the >= 1R floor. The universal final-RR gate below then
    # guarantees what ships is honest. Original-geometry boundary targets
    # (range fills riding 4-6 ATR) are untouched: they anchored the RR at
    # their own entry from the start.
    try:
        _entry_mode_now = str(_enh_ctx.get("entry_mode", "")) if isinstance(_enh_ctx, dict) else ""
        if _entry_mode_now in ("GIVEBACK_LIMIT", "CRT_RATEFLOW_LIMIT",
                               "CRT_DISTRO_LIMIT", "TREND_FLIP_LIMIT") \
                and np.isfinite(entry_price) and np.isfinite(sl) and np.isfinite(tp) \
                and np.isfinite(atr) and atr > 0:
            _staged_risk = abs(entry_price - sl)
            if _staged_risk > 1e-9:
                _staged_cap = 3.0 * atr
                _tp_dist = ((tp - entry_price) if direction == "LONG"
                            else (entry_price - tp))
                if _tp_dist > _staged_cap:
                    # GIVE-BACK DUAL SOLUTION (user directive, Sep 19):
                    # SOLUTION 1 — shorten a LITTLE: if 3 ATR still pays
                    # >= 2R, move the TP to 3 ATR (reachable) and keep the
                    # staged pullback entry.
                    if _staged_cap >= 2.0 * _staged_risk:
                        tp = (entry_price + _staged_cap if direction == "LONG"
                              else entry_price - _staged_cap)
                        _enh_note += " STAGED_TP_CAP"
                    elif _entry_mode_now == "GIVEBACK_LIMIT" \
                            and 0 <= i < len(df):
                        # SOLUTION 2 — entry TIMING: shortening that deep
                        # would destroy the RR math. The give-back starting
                        # IS the reversal leg going live — enter MARKET now
                        # at the live close and ride the larger move in the
                        # opposite direction with the ORIGINAL SL/TP (both
                        # were computed for exactly this close-anchored
                        # trade, so reverting restores the RR the geometry
                        # was born with — typically >= 2R).
                        _close_now = float(_sg(df, "close", i))
                        if np.isfinite(_close_now):
                            entry_price = _close_now
                            _enh_ctx["entry_mode"] = "GIVEBACK_MARKET"
                            _enh_note += " GIVEBACK_MARKET_REVERT"
                    # else: non-giveback staging (rate-flow / distribution
                    # gates) keeps the staged entry and its far TP — those
                    # gates exist to avoid filling into a violent live move,
                    # reverting would contradict that protection. The final
                    # RR gate still guarantees nothing sub-1R ships.
    except Exception:
        pass

    # Narrative labels
    scenario = _scenario_label(score)

    # ── ITER_34 audit fields (directive Task 5) ─────────────────────────────
    # Every signal, any tier, must carry the setup path, the 4H bias at signal
    # time, the structural R:R and the confluence type so the post-session
    # audit can reconstruct WHY the engine traded.
    _bias_dir = None
    _conf_type = None
    _struct_rr = None
    try:
        if _memory is not None and _memory.htf_bias.get("direction"):
            _bias_dir = _memory.htf_bias["direction"]
        elif "htf4_bull" in df.columns and i < len(df):
            _bias_dir = "LONG" if bool(_sg(df, "htf4_bull", i)) else "SHORT"
        if "crt_confluence" in df.columns and i < len(df):
            _conf_type = str(_sg(df, "crt_confluence", i)) or None
        # ITER_34+: narrative engine analysis
        _narr_phase = ""
        _narr_conf  = 0.0
        _narr_reason = ""
        try:
            if _NarrativeEngine is not None:
                _narr = _NarrativeEngine()
                _narr_out = _narr.update(df, i)
                if hasattr(_narr_out, "current_phase"):
                    _narr_phase = str(getattr(_narr_out.current_phase, "value", _narr_out.current_phase))
                    _narr_conf  = float(getattr(_narr_out, "confidence", 0.0))
                    _narr_reason = str(getattr(_narr_out, "reasoning", ""))
                elif hasattr(_narr_out, "phase"):
                    _narr_phase = str(getattr(_narr_out, "phase", ""))
                    _narr_conf  = float(getattr(_narr_out, "confidence", 0.0))
                    _narr_reason = str(getattr(_narr_out, "reasoning", ""))
        except Exception:
            pass
        _inst_flow = ""
        _flow_str  = 0.0
        try:
            _atr_val = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
            if _analyze_flow is not None:
                _flow_out = _analyze_flow(df, i, _atr_val)
                if isinstance(_flow_out, dict):
                    _inst_flow = str(_flow_out.get("flow_direction", ""))
                    _flow_str  = float(_flow_out.get("flow_strength", 0.0))
        except Exception:
            pass
        _leg_quality = 0.5
        try:
            if multi_scale_overlay is not None:
                _leg_ms = multi_scale_overlay(df, i)
                if isinstance(_leg_ms, dict):
                    # Use alignment_strength as quality proxy (0-1)
                    _leg_quality = float(_leg_ms.get("alignment_strength", 0.5))
                elif hasattr(_leg_ms, "quality"):
                    _leg_quality = float(getattr(_leg_ms, "quality", 0.5))
        except Exception:
            pass

        # ── NARRATIVE / FLOW / LEG DIRECTION CONFIRMATION ─────────────
        # Flow and narrative disagreements are retained in the audit fields.
        # Geometry was already built for ``direction`` above, so a late label
        # flip would create an internally impossible order.  A contrary thesis
        # must compete as a separately generated candidate.
        _direction_conflict = bool(
            (direction == "LONG" and _inst_flow == "BEARISH" and _flow_str > 0.8) or
            (direction == "SHORT" and _inst_flow == "BULLISH" and _flow_str > 0.8) or
            (_narr_phase == "DISTRIBUTION" and direction == "LONG" and _narr_conf > 0.6) or
            (_narr_phase == "ACCUMULATION" and direction == "SHORT" and _narr_conf > 0.6)
        )

        # ── FLOW CONTRADICTION GUARD (Sep 17 forensics) ─────────────────
        # Bars 135-136: SHORT trades taken while institutional flow was
        # BULLISH — both hit SL. When flow clearly contradicts trade
        # direction, skip the trade. In RANGING regimes flow is less
        # reliable so we use a higher threshold (0.7 vs 0.5).
        _flow_block_threshold = 0.7 if main_reg in ("RANGING", "COMPRESSION_SQUEEZE") else 0.5
        if direction == "SHORT" and _inst_flow == "BULLISH" and _flow_str > _flow_block_threshold:
            # PATH 5c: the flag-reject continuation is an external-break
            # setup, not a countertrend fade; it may ship even when the
            # shorter-horizon flow read is contrary, but only on its own
            # strict geometry.
            try:
                from .flag_reject import flag_reject_trade as _flag_reject_trade
                _fr_flow = _flag_reject_trade(
                    df, int(i), _memory, main_reg, sub_clf)
                if _fr_flow is not None:
                    _fr_flow = _final_rr_gate(_fr_flow, df, _memory)
                    if _fr_flow is not None:
                        if _memory is not None:
                            _memory.record_campaign_fire(
                                str(_fr_flow["direction"]),
                                float(_fr_flow["entry_price"]), bar=int(i))
                            _memory.log_defect(
                                "FLAG_REJECT shipped despite contrary flow read",
                                {"bar": int(i)})
                        return _fr_flow
            except Exception:
                pass
            _br_flow = _independent_break_retest(
                df, int(i), _memory, main_reg, sub_clf)
            if _br_flow is not None:
                return _br_flow
            return None  # skip SHORT against BULLISH flow
        if direction == "LONG" and _inst_flow == "BEARISH" and _flow_str > _flow_block_threshold:
            try:
                from .flag_reject import flag_reject_trade as _flag_reject_trade
                _fr_flow = _flag_reject_trade(
                    df, int(i), _memory, main_reg, sub_clf)
                if _fr_flow is not None:
                    _fr_flow = _final_rr_gate(_fr_flow, df, _memory)
                    if _fr_flow is not None:
                        if _memory is not None:
                            _memory.record_campaign_fire(
                                str(_fr_flow["direction"]),
                                float(_fr_flow["entry_price"]), bar=int(i))
                            _memory.log_defect(
                                "FLAG_REJECT shipped despite contrary flow read",
                                {"bar": int(i)})
                        return _fr_flow
            except Exception:
                pass
            _br_flow = _independent_break_retest(
                df, int(i), _memory, main_reg, sub_clf)
            if _br_flow is not None:
                return _br_flow
            return None  # skip LONG against BEARISH flow

        # Reviewer #4/#5: the geometry path (CRT_RANGE / RANGE_FILL) already
        # sets _struct_rr from the WICK FILL LEVEL — the honest structural R:R
        # of the LIMIT trade actually placed. Only compute the fallback here
        # when no geometry RR was captured, and even then measure from the
        # structural fill level when present, never from the analysis close
        # (which mis-anchors RR — e.g. audit showed rr=0.038 on wick trades
        # that were actually >= 0.8 from the fill).
        if _struct_rr is None:
            _fill_rr = (float(_enh_ctx.get("crt_entry_level")) if isinstance(
                _enh_ctx, dict) and _enh_ctx.get("crt_entry_level") is not None
                else float(entry_price))
            _sd = abs(float(tp) - _fill_rr)
            _st = abs(_fill_rr - float(sl))
            if _st > 1e-9:
                _struct_rr = round(_sd / _st, 3)
        # ── AUDIT HONESTY (Sep 17): ALWAYS recompute from the FINAL geometry. ──
        # Downstream refinements (5M SL swap, look-left TP, retracement-limit
        # entry, HTF flip) can each change entry/SL/TP after _struct_rr was
        # captured from the original geo — reporting the stale value let trades
        # print rr=60-141 when the real geometry was rr 0.7-0.9. The audit
        # field must describe the trade that is actually placed.
        try:
            _final_ref = float(entry_price)
            _st_final = abs(_final_ref - float(sl))
            _sd_final = abs(float(tp) - _final_ref)
            if _st_final > 1e-9 and np.isfinite(_sd_final):
                _struct_rr = round(_sd_final / _st_final, 3)
        except Exception:
            pass
    except Exception:
        pass

    # Bar time
    bar_time = _sg(df, "datetime", i) if "datetime" in df.columns else None

    # Score detail for attribution (mapped to legacy names for report compatibility)
    structure_score  = detail.get("structure_long",  0.0) * 100.0 if direction == "LONG" \
                       else detail.get("structure_short", 0.0) * 100.0
    character_score  = detail.get("momentum_long",   0.0) * 100.0 if direction == "LONG" \
                       else detail.get("momentum_short", 0.0) * 100.0
    location_score   = detail.get("imbalance_long",  0.0) * 100.0 if direction == "LONG" \
                       else detail.get("imbalance_short", 0.0) * 100.0
    liquidity_score  = detail.get("liquidity_long",  0.0) * 100.0 if direction == "LONG" \
                       else detail.get("liquidity_short", 0.0) * 100.0
    exhaustion_score = detail.get("exhaustion_long", 0.0) * 100.0 if direction == "LONG" \
                       else detail.get("exhaustion_short", 0.0) * 100.0

    _baseline_trade = dict(
        bar_idx               = i,
        bar_time              = bar_time,
        direction             = direction,
        entry_price           = entry_price,
        stop_loss             = sl,
        take_profit           = tp,
        tp_fill_wait          = tp_fill_wait,
        position_size         = size,
        composite             = score * 100.0,
        abs_composite         = score * 100.0,
        opportunity_score     = score,
        setup_tier            = tier,
        setup_scenario        = scenario,
        forced_low_confidence = forced,
        degenerate_forced     = degen,
        used_structural_tp    = used_struct_tp,
        setup_state           = "SCORED",
        setup_quality         = int(round(score * 6)),
        zone_type             = detail.get("sweep_type", sub_clf),
        sweep_type            = detail.get("sweep_type", "NONE"),
        sweep_reclaim         = detail.get("sweep_reclaim", False),
        main_regime           = main_reg,
        sub_classifier        = sub_clf,
        regime_score          = score,
        session_label         = session_records[-1].get("session_label", ""),
        # Behavior engine scores
        rejection_long        = detail.get("rejection_long",  0.0),
        rejection_short       = detail.get("rejection_short", 0.0),
        rejection_label       = detail.get("rejection_label", ""),
        acceptance_long       = detail.get("acceptance_long", 0.0),
        acceptance_short      = detail.get("acceptance_short", 0.0),
        momentum_label        = detail.get("momentum_label",  ""),
        exhaustion_label      = detail.get("exhaustion_label",""),
        exhaustion_long       = detail.get("exhaustion_long", 0.3),
        exhaustion_short      = detail.get("exhaustion_short", 0.3),
        compression_label     = detail.get("compression_label",""),
        expansion_label       = detail.get("expansion_label", ""),
        expansion_long        = detail.get("expansion_long",  0.0),
        expansion_short       = detail.get("expansion_short", 0.0),
        timing                = detail.get("timing",          0.5),
        struct_label          = detail.get("struct_label",    ""),
        # Legacy attribution names
        structure_score       = structure_score,
        character_score       = character_score,
        location_score        = location_score,
        liquidity_score       = liquidity_score,
        exhaustion_score      = exhaustion_score,
        # Penalties / narrative
        long_penalty          = detail.get("long_penalty",    1.0),
        short_penalty         = detail.get("short_penalty",   1.0),
        narrative_mult        = detail.get("narrative_mult",  1.0),
        htf_slope             = htf_slope_pct,
        scorer_sub_clf        = sub_clf,
        exhaustion_flipped    = best.get("exhaustion_flipped", False),
        exhaustion_detected   = best.get("exhaustion_detected", False),
        # Phase 2 enhancement-layer attribution
        enh_note              = _enh_note,
        enh_entry_hint        = (_enh_res.get("entry_hint") if _enh_res else None),
        enh_target_src        = (_enh_res.get("target_src") if _enh_res else None),
        enh_narrative         = str(_enh_ctx.get("narrative", "")),
        enh_chase             = bool(_enh_ctx.get("chase", False)),
        enh_htfopen_setup     = bool(_enh_ctx.get("htfopen_setup", False)),
        # ITER_34 audit fields
        setup_path            = _setup_path,
        htf_bias_at_signal    = _bias_dir,
        confluence_type       = _conf_type,
        structural_rr         = _struct_rr,
        structural_defect_log = (list(_memory.defect_log[-10:]) if _memory is not None else []),
        crt_entry_level       = (_enh_ctx.get("crt_entry_level")
                                 if isinstance(_enh_ctx, dict) else None),
        range_atr             = (_enh_ctx.get("range_atr")
                                 if isinstance(_enh_ctx, dict) else None),
        narrative_phase        = _narr_phase,
        narrative_confidence   = _narr_conf,
        narrative_reasoning   = _narr_reason,
        institutional_flow     = _inst_flow,
        flow_strength          = _flow_str,
        leg_analysis_quality   = _leg_quality,
        # Candlestick geometry (Part A+B+C from Exhaustion Build Prompt)
        candlestick_label      = detail.get("candlestick_label", "NEUTRAL"),
        candlestick_long       = detail.get("candlestick_long", 0.0),
        candlestick_short      = detail.get("candlestick_short", 0.0),
        candlestick_evidence   = detail.get("candlestick_evidence", {}),
        # SPEC 14: Diagnostic fields for ALL paths (including CRT_RANGE via baseline)
        order_type             = _setup_path,
        htf_slope_at_creation  = htf_slope_pct,
        htf_slope_at_entry     = htf_slope_pct,
        htf_slope_shift        = 0.0,
        crt_evidence_dimensions = {
            "htf_alignment": float(detail.get("htf_alignment", 0.5)),
            "key_level_quality": float(detail.get("key_level_quality", 0.5)),
            "sweep_quality": float(detail.get("sweep_quality", 0.5)),
            "csd_quality": float(detail.get("csd_quality", 0.5)),
            "structure_quality": float(detail.get("structure_quality", 0.5)),
            "rr_quality": float(detail.get("rr_quality", 0.5)),
            "zone_quality": float(detail.get("zone_quality", 0.5)),
        },
        crt_confidence         = score,
        crt_rejection_reasons  = [],
        crt_flow_boost         = 0.0,
        crt_narrative_boost    = 0.0,
        crt_leg_quality        = _leg_quality,
        crt_key_level_type     = str(detail.get("sweep_type", "")),
        crt_key_level_fresh    = False,
    )
    _baseline_final = _final_rr_gate(_baseline_trade, df, _memory)
    _m5_baseline_i = (int(analysis_bar_idx) if analysis_bar_idx is not None
                      else int(session_records[-1]["bar_idx"]))
    _baseline_order = str(
        (_baseline_final or {}).get("execution_type", "")).upper()
    _m5_can_challenge = (
        _baseline_final is None
        or (_baseline_order in ("MARKET", "STOP")
            and str((_baseline_final or {}).get("direction", "")).upper()
                in ("LONG", "SHORT")))
    if _m5_can_challenge:
        _m5_baseline_alt = _m5_grouped_leg_candidate(
            df, _m5_baseline_i, _memory, against_trade=_baseline_final)
        if _m5_baseline_alt is not None:
            if _memory is not None:
                try:
                    _memory.log_defect(
                        "M5 price-action alternative promoted over baseline "
                        f"{(_baseline_final or {}).get('setup_path', '?')} "
                        f"{(_baseline_final or {}).get('direction', '?')} "
                        f"{_baseline_order or 'NO_VALID_BASELINE'}; confirmed "
                        f"{_m5_baseline_alt['direction']} "
                        f"{_m5_baseline_alt.get('setup_path', 'M5')} evidence "
                        "supplied a distinct structural entry",
                        {"bar": _m5_baseline_i,
                         "baseline_path": (_baseline_final or {}).get(
                             "setup_path", ""),
                         "baseline_direction": (_baseline_final or {}).get(
                             "direction", "")})
                except Exception:
                    pass
            return _m5_baseline_alt
    # GHOST-CAMPAIGN FIX: register dedup fires only on a shipped trade.
    if _baseline_final is not None and _memory is not None:
        # STAGED-LIMIT LEDGER (Sep 23, #240): baseline path ships LIMITs too
        # (RANGE_FILL etc.) — same production-sweeper parity as the CRT path.
        try:
            if str(_baseline_final.get("execution_type", "")).upper() == "LIMIT":
                _memory.record_staged_limit(
                    str(_baseline_final.get("direction")),
                    float(_baseline_final.get("entry_price")),
                    float(_baseline_final.get("take_profit")),
                    path=str(_baseline_final.get("setup_path", "")))
        except Exception:
            pass
        if _base_crt_fire_id:
            try:
                _memory._fired_events.add(_base_crt_fire_id)
            except Exception:
                pass
        if _pending_fire is not None:
            try:
                _memory.record_campaign_fire(
                    _pending_fire[0], _pending_fire[1], bar=_pending_fire[2])
            except Exception:
                pass
    # PATH 5c: FLAG REJECT — only when every existing path and the baseline
    # candidate are empty, so an existing shipped signal is never displaced.
    if _baseline_final is None:
        try:
            from .flag_reject import flag_reject_trade as _flag_reject_trade
            _fr_alt = _flag_reject_trade(
                df, _m5_baseline_i, _memory, main_reg, sub_clf)
            if _fr_alt is not None:
                _fr_alt_final = _final_rr_gate(_fr_alt, df, _memory)
                if _fr_alt_final is not None:
                    if _memory is not None:
                        _memory.record_campaign_fire(
                            str(_fr_alt_final["direction"]),
                            float(_fr_alt_final["entry_price"]),
                            bar=_m5_baseline_i)
                    return _fr_alt_final
        except Exception:
            pass
        _br_alt = _independent_break_retest(
            df, _m5_baseline_i, _memory, main_reg, sub_clf)
        if _br_alt is not None:
            return _br_alt

    # ═════════════════════════════════════════════════════════════════════════
    # FINAL FALLBACK: DISPLACEMENT-CONTINUATION (coverage) — only fires
    # when the whole standard pipeline yielded nothing (the blind-tape
    # class: 32 of 54 zero-signal days carried a >=4-ATR efficient leg).
    # A FALLBACK by design: it must never pre-empt the pipeline's own
    # signals (first draft fired at PATH 0.4 and displaced the 09-23
    # +14.58 CONT_ANCHOR winner with a -6.53 shelf loss).
    # ═════════════════════════════════════════════════════════════════════════
    try:
        _d_i = int(analysis_bar_idx) if analysis_bar_idx is not None \
            else int(session_records[-1]["bar_idx"])
        _d_cand = _displacement_continuation(df, _d_i, memory)
        if _d_cand is not None:
            _d_final = _final_rr_gate(dict(_d_cand), df, memory)
            if _d_final is not None:
                if memory is not None:
                    try:
                        memory.log_defect(
                            "DISPLACEMENT-CONT promoted (fallback): "
                            f"{_d_final['direction']} "
                            f"{_d_final.get('execution_type', 'LIMIT')} "
                            f"{_d_final['entry_price']:.2f} "
                            f"SL {_d_final['stop_loss']:.2f} "
                            f"TP {_d_final['take_profit']:.2f}; "
                            f"{_d_final.get('price_action_reason', '')}",
                            {"bar": int(_d_i)})
                        memory.record_campaign_fire(
                            str(_d_final["direction"]),
                            float(_d_final["entry_price"]), bar=int(_d_i))
                    except Exception:
                        pass
                return _d_final
    except Exception:
        pass
    return _baseline_final


# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def _score_to_size_tier(score: float) -> tuple:
    """Map score → (position_size, tier_label)."""
    t_a = CFG.get("tier_a_threshold", 0.70)
    t_b = CFG.get("tier_b_threshold", 0.55)
    t_c = CFG.get("tier_c_threshold", 0.40)

    if score >= t_a:
        return CFG.get("size_tier_a", 2.00), "A"
    elif score >= t_b:
        return CFG.get("size_tier_b", 1.25), "B"
    elif score >= t_c:
        return CFG.get("size_tier_c", 0.75), "C"
    else:
        return CFG.get("size_minimum", 0.50), "C"


def _scenario_label(score: float) -> str:
    t_a = CFG.get("tier_a_threshold", 0.70)
    t_b = CFG.get("tier_b_threshold", 0.55)
    t_c = CFG.get("tier_c_threshold", 0.40)
    if score >= t_a:
        return "HIGH_CONVICTION"
    elif score >= t_b:
        return "MODERATE_CONV"
    elif score >= t_c:
        return "LOW_CONVICTION"
    else:
        return "MIN_FORCED"


def _infer_zone(df: pd.DataFrame, i: int, direction: str, atr: float) -> dict:
    """Infer structural zone for SL placement from nearby structural levels."""
    zone = {"zone_top": None, "zone_bot": None}

    if direction == "LONG":
        sl_val = U.safe_get(df, "strong_low", i, None)
        pdl    = U.safe_get(df, "pdl",        i, None)
        fvg_bot= U.safe_get(df, "fvg_bull_bot", i, None)
        # Pick best level: structural low > PDL > FVG bottom
        level = None
        for candidate in [sl_val, fvg_bot, pdl]:
            if candidate and not pd.isna(candidate):
                level = float(candidate)
                break
        if level is not None:
            zone["zone_bot"] = level
            zone["zone_top"] = level + atr * 0.5
    else:
        sh_val = U.safe_get(df, "strong_high", i, None)
        pdh    = U.safe_get(df, "pdh",         i, None)
        fvg_top= U.safe_get(df, "fvg_bear_top", i, None)
        level  = None
        for candidate in [sh_val, fvg_top, pdh]:
            if candidate and not pd.isna(candidate):
                level = float(candidate)
                break
        if level is not None:
            zone["zone_top"] = level
            zone["zone_bot"] = level - atr * 0.5

    return zone


def _compute_sl_tp(df, i, direction, entry_price, zone, atr, sub_clf="", htf_slope_pct=0.5, main_regime="", sweep_type="", sweep_reclaim=False):
    """
    Compute stop-loss and take-profit.
    Uses structural levels when available, ATR fallback otherwise.

    Args:
        sub_clf: sub_classifier string for regime-aware SL adjustments.
        htf_slope_pct: 0-1 HTF slope percentile for regime-aware TP decisions.
        main_regime: session-level main regime (e.g. "RANGING", "TRENDING_DOWN").
    """
    sl_mult = DCFG.get("sl_atr_mult",      1.5)
    sl_buf  = DCFG.get("sl_structure_buffer", 0.25)
    # ITER_25: tp_rr and tp_minrr now come from config (1.0 and 0.8)
    # Universal reduction replaced the previous regime-adaptive approach.
    tp_rr   = DCFG.get("tp_rr_fallback",   1.0)
    tp_minrr= DCFG.get("tp_min_rr",        0.8)
    tp_lb   = DCFG.get("tp_structure_lookback", 100)

    # ── Stop Loss ──────────────────────────────────────────────────────────────
    if direction == "LONG":
        if zone.get("zone_bot") is not None:
            sl = float(zone["zone_bot"]) - atr * sl_buf
        else:
            sl_col = df.get("swing_low_level") if hasattr(df, "get") else None
            if sl_col is not None:
                recent = sl_col.iloc[max(0, i - 20): i].dropna()
                if not recent.empty:
                    sl = float(recent.iloc[-1]) - atr * sl_buf
                else:
                    sl = entry_price - atr * sl_mult
            else:
                sl = entry_price - atr * sl_mult
        stop_dist = entry_price - sl
    else:
        if zone.get("zone_top") is not None:
            sl = float(zone["zone_top"]) + atr * sl_buf
        else:
            sh_col = df.get("swing_high_level") if hasattr(df, "get") else None
            if sh_col is not None:
                recent = sh_col.iloc[max(0, i - 20): i].dropna()
                if not recent.empty:
                    sl = float(recent.iloc[-1]) + atr * sl_buf
                else:
                    sl = entry_price + atr * sl_mult
            else:
                sl = entry_price + atr * sl_mult
        stop_dist = sl - entry_price

    sl_min = DCFG.get("sl_min_dist_atr", 0.5) * atr
    stop_dist = max(stop_dist, sl_min)
    if direction == "LONG":
        sl = entry_price - stop_dist
    else:
        sl = entry_price + stop_dist

    # ── ITER_36 (10-04): sweep+reclaim stop floor ────────────────────────────
    # A bar that swept a structural level and reclaimed it usually retests the
    # swept zone before the real move runs (ITER_25/27). A degenerate stop
    # placed inside the swept zone gets noise-stopped by that retest (10-04:
    # BSL_SWING_HIGH swept, stop only 0.75 ATR, stopped in 2 bars during a
    # grind-up — then the market crashed ~35 pts that evening, i.e. the SHORT
    # direction was RIGHT and only the stop placement was wrong). Floor the
    # stop at sweep_sl_min_atr ATR so it sits beyond the retest noise.
    # Widening a stop can never flip a TP winner into an SL; it only removes
    # false SLs.
    if sweep_reclaim:
        _sweep_floor = DCFG.get("sweep_sl_min_atr", 2.5) * atr
        if stop_dist < _sweep_floor:
            stop_dist = _sweep_floor
            if direction == "LONG":
                sl = entry_price - stop_dist
            else:
                sl = entry_price + stop_dist

    # TP-effective stop distance. Capped for CS+RANGING below (Fix A). The
    # actual stop and the structural TP path remain untouched.
    _tp_dist = stop_dist

    # ── Take Profit ────────────────────────────────────────────────────────────
    # A sub-1.2R target cannot survive `_final_rr_gate`; measuring structural
    # candidates against a lower number only creates dead geometry that the
    # final gate must reject later.  The minimum objective is honest 1.2R.
    min_tp_dist       = stop_dist * max(float(tp_minrr), 1.2)
    used_structural   = False
    window            = df.iloc[max(0, i - tp_lb): i]

    # ITER_26: In BALANCED_ROTATION or COMPRESSION_SQUEEZE + RANGING,
    # cap structural TP to ATR-based TP. Root cause (07-17, 08-15):
    # structural TP was unrealistically far in narrow-range regimes.
    # For COMPRESSION_SQUEEZE in RANGING, the structural level (swing
    # high/low within 100 bars) is often at the range boundary, which
    # is too far for the limited squeeze follow-through.
    #
    # ITER_26 refinement: when HTF CONFIRMS the trade direction in
    # COMPRESSION_SQUEEZE+RANGING, use structural TP (don't skip).
    # Root cause (08-13): htf=0.2525 (strongly bearish, confirming SHORT)
    # but skip_structural=True forced ATR-based TP (16.88 below entry).
    # MFE=7.84 was 46% of TP distance. Structural level (swing_low_level)
    # within 100 bars might be closer (e.g., 7-10 points below entry),
    # which MFE would have reached.
    # When HTF confirms direction, the squeeze breakout is more likely
    # to be genuine and reach the nearest structural level.
    skip_structural = (sub_clf == "BALANCED_ROTATION")
    # Read main_regime from the dataframe    # Use session-level main_regime (passed from select_daily_trade) instead
    # of per-bar regime. The per-bar value can be different from the session
    # (e.g., DOWNTREND on a specific bar in a RANGING session), and the
    # regime-aware TP adjustments should use the session-level context.
    _main_reg_tp = str(main_regime).upper()

    # COMPRESSION_SQUEEZE+RANGING: always skip structural TP.
    # ATR-based TP (stop_dist * tp_rr) is proportional to the squeeze's
    # expected movement and is more reliable than a potentially distant
    # structural level at the range boundary.
    # ITER_26: reduce tp_rr because the squeeze limits follow-through.
    # Loss analysis (08-13): SHORT+CS+RANGING MFE=7.84 with tp_rr=0.45
    # TP of 7.24 from entry — MFE=7.84 reached, but from LIMIT entry the
    # effective TP distance was 8.97 (entry at 2463.29, TP at 2454.32).
    # MFE from LIMIT entry = 7.84 < 8.97 → MISSED by 1.13 points.
    #
    # ITER_27: Reduce tp_rr to 0.38× instead of 0.45×. With tp_rr=0.38:
    # TP = entry - stop_dist * 0.38. For 08-13, TP = 2461.56 - 16.08*0.38 = 2455.45.
    # From LIMIT entry at 2463.29: effective TP distance = 7.84 (matches MFE=7.84).
    # The tighter TP compensates for the limited squeeze follow-through while
    # still ensuring the move has enough room to reach TP.
    # Trade-off: R:R is 0.38× for squeeze trades, but PnL isn't the priority.
    if sub_clf == "COMPRESSION_SQUEEZE" and _main_reg_tp == "RANGING":
        skip_structural = True
        tp_rr = max(float(tp_rr), 1.2)
    # ITER_28: BALANCED_ROTATION TP refinement.
    # Loss analysis (08-03): LONG BALANCED_ROTATION MFE=18.38 (price moved
    # strongly in favor) but TP was at entry+stop_dist*1.0 = too far for a
    # rotation bounce. BALANCED_ROTATION mean-reverts — the bounce reverses
    # before reaching the ATR-based target.
    # Fix: reduce tp_rr to 0.5× stop distance for rotation trades. A tighter
    # TP catches the rotation extension before it mean-reverts back. The MFE
    # of 18.38 would have been sufficient for the closer TP.
    elif sub_clf == "BALANCED_ROTATION":
        tp_rr = max(float(tp_rr), 1.2)

    # ITER_36 (09-24): cap the TP distance in COMPRESSION_SQUEEZE+RANGING.
    # The structural stop in a compressed session is sometimes far wider than
    # the day's actual range (09-24: stop 13.13 pts = 5.95 ATR; TP = stop*0.38
    # = 4.99 pts was mathematically unreachable — the day offered only +3.39
    # favorable). Capping the TP-effective distance at sl_max_dist_atr ATR
    # pulls TP inside the reachable range (day high 2640.01 > capped TP
    # 2639.12). Only the TP math is capped — the actual stop is untouched —
    # and the cap only ever moves TP CLOSER to entry, so no TP winner can
    # regress to an SL. Triggered ONLY when the raw structural stop is
    # pathologically wide (> sl_cap_trigger_atr ATR); normal 3-4 ATR CS stops
    # keep their full geometry (08-29, 09-09), so the cap only tightens
    # degenerate cases, not the normal squeeze template.
    if sub_clf == "COMPRESSION_SQUEEZE" and _main_reg_tp == "RANGING" \
            and stop_dist > DCFG.get("sl_cap_trigger_atr", 4.0) * atr:
        _tp_dist = min(_tp_dist, DCFG.get("sl_max_dist_atr", 3.0) * atr)

    if direction == "LONG":
        if not skip_structural:
            candidates = window["swing_high_level"].dropna() if "swing_high_level" in window.columns \
                         else pd.Series(dtype=float)
            candidates = candidates[candidates > entry_price + min_tp_dist]
            if not candidates.empty:
                tp = float(candidates.min())
                used_structural = True
        if not used_structural:
            sh = U.safe_get(df, "strong_high", i, None)
            if not skip_structural and sh and not pd.isna(sh) and float(sh) > entry_price + min_tp_dist:
                tp = float(sh); used_structural = True
            else:
                tp = entry_price + _tp_dist * tp_rr
    else:
        if not skip_structural:
            candidates = window["swing_low_level"].dropna() if "swing_low_level" in window.columns \
                         else pd.Series(dtype=float)
            candidates = candidates[candidates < entry_price - min_tp_dist]
            if not candidates.empty:
                tp = float(candidates.max())
                used_structural = True
        if not used_structural:
            sl_level = U.safe_get(df, "strong_low", i, None)
            if not skip_structural and sl_level and not pd.isna(sl_level) and float(sl_level) < entry_price - min_tp_dist:
                tp = float(sl_level); used_structural = True
            else:
                tp = entry_price - _tp_dist * tp_rr

    # STRONG-LEVEL TP REACHABILITY (Sep 18 forensics, twin of the staged-entry
    # cap): strong_low/strong_high are session-swing extremes that sit far
    # beyond an intraday leg (Sep 18 12:30: SHORT @4369.6 with TP=strong_low
    # 4334.4 = 5.2 ATR; price ran +21 pts = 2.0R MFE, V-reversed, -1R full
    # giveback). Same rule as the CRT external-pool cap: a target the day's
    # rhythm cannot reach is not a target, it is hope. Cap strong-level and
    # 100-bar swing structural TPs at 3 ATR from entry — reachable, still
    # wide. Only moves TP CLOSER (never widens a winner), and the >= 1R
    # universal gate stays the final arbiter.
    if used_structural and np.isfinite(atr) and atr > 0:
        _struct_cap = 3.0 * atr
        if direction == "LONG":
            if tp > entry_price + _struct_cap:
                tp = entry_price + _struct_cap
        else:
            if tp < entry_price - _struct_cap:
                tp = entry_price - _struct_cap

    # ITER_36: uncapped reference TP for the LIMIT/STOP fill-wait "ran to
    # target" check. When Fix A caps TP for CS+RANGING, the capped TP is the
    # post-fill target, but the pre-fill check must use the ORIGINAL TP —
    # otherwise the closer capped target falsely declares MISSED_OPPORTUNITY
    # before the limit had a chance to fill (09-18: TP +13.44 -> MISSED).
    if sub_clf == "COMPRESSION_SQUEEZE" and _main_reg_tp == "RANGING":
        tp_fill = (entry_price + stop_dist * tp_rr if direction == "LONG"
                   else entry_price - stop_dist * tp_rr)
    else:
        tp_fill = tp

    return sl, tp, used_structural, tp_fill
