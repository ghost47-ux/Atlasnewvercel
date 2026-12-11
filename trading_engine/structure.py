"""
structure.py — Structure Engine.

Measures higher-timeframe price structure quality:
  - HH / HL sequence (bullish market structure)
  - LH / LL sequence (bearish market structure)
  - BOS (Break of Structure)
  - MSS (Market Structure Shift / Change of Character)
  - FVG proximity (imbalance zones)
  - Location quality (at key structural level vs. mid-range)
  - Swing quality (clean vs. ragged swings)

Returns continuous 0-1 scores for LONG and SHORT structural alignment.
"""

import numpy as np
import pandas as pd

from .config import STRUCTURE as CFG
from . import utils as U


class StructureEngine:
    """
    Reads the structural story of the market through recent swing sequences.

    A clean uptrend = series of HH + HL swings.
    A clean downtrend = series of LH + LL swings.
    A structure shift = first opposite break after a sequence.

    Returns:
      struct_long:  structural evidence for LONG (uptrend structure, bullish BOS, support)
      struct_short: structural evidence for SHORT (downtrend structure, bearish BOS, resistance)
      struct_label: human-readable structural context
    """

    def __init__(self, zone_engine=None):
        self._zone_engine = zone_engine  # ZoneEngine instance (optional)

    def score_bar(self, df: pd.DataFrame, i: int) -> dict:
        if i < CFG["swing_sequence_lookback"] * 2:
            return self._neutral()

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        # ── Swing sequence analysis ───────────────────────────────────────────
        swing_structure, struct_score_long, struct_score_short = \
            self._analyze_swing_sequence(df, i)

        # ── BOS / MSS signals ─────────────────────────────────────────────────
        bos_bull = g("bos_bull", 0.0)
        bos_bear = g("bos_bear", 0.0)
        mss      = g("mss",      0.0)

        bos_long  = float(bos_bull) * 0.7
        bos_short = float(bos_bear) * 0.7
        mss_long  = float(mss > 0) * 0.9   # MSS bullish = strong structure shift up
        mss_short = float(mss < 0) * 0.9   # MSS bearish = strong structure shift down

        # ── Location quality (at structural level vs mid-range) ───────────────
        loc_support  = g("structural_support_score",    0.3)
        loc_resist   = g("structural_resistance_score", 0.3)

        # ── ZONE ENGINE: override location quality with zone-weight ─────────
        # Per spec Part E: "proximity to a *high-weight* zone in the
        # favorable direction earns the bonus; sitting in open space with
        # no nearby zone earns nothing."
        _ze_loc = getattr(self, '_zone_engine', None)
        if _ze_loc is not None and _ze_loc.has_registry:
            try:
                atr_val = U.safe_get(df, "atr", i, 1.0)
                px = float(df["close"].iloc[i]) if i < len(df) else 0.0
                _zone_sup = _ze_loc.zone_proximity_score(px, "LONG", atr_val)
                _zone_res = _ze_loc.zone_proximity_score(px, "SHORT", atr_val)
                # Blend zone weight with perception-based location:
                # zone proximity is more reliable than simple swing proximity
                loc_support = float(np.clip(0.5 * loc_support + 0.5 * _zone_sup, 0.0, 1.0))
                loc_resist  = float(np.clip(0.5 * loc_resist  + 0.5 * _zone_res,  0.0, 1.0))
            except Exception:
                pass

        # ── Imbalance proximity ───────────────────────────────────────────────
        fvg_long  = g("fvg_proximity_long",  0.3)
        fvg_short = g("fvg_proximity_short", 0.3)

        # ── Retracement quality ───────────────────────────────────────────────
        ret_depth = g("retracement_depth", 0.0)
        # Healthy retracement in bullish trend: 20-55% pullback
        healthy_bull_ret = U.sigmoid_score(abs(ret_depth), center=0.35, steepness=8) \
                           if ret_depth > 0 else 0.3
        # Healthy retracement in bearish trend
        healthy_bear_ret = U.sigmoid_score(abs(ret_depth), center=0.35, steepness=8) \
                           if ret_depth < 0 else 0.3

        # ── Composite structural scores ───────────────────────────────────────
        # ITER_05 (recalibrated): Path quality encoded as a small negative term.
        # Opposing liquidity reduces structural quality modestly — the primary
        # "room to target" signal comes from the graduated penalty in scoring.py.
        # Using small coefficients here (-0.06 / -0.05) avoids double-penalising
        # the same condition; the scoring.py graduated penalty is the main gate.
        #
        # For LONG: ceiling above (loc_resist) slightly reduces struct_long.
        # For SHORT: floor below (loc_support) slightly reduces struct_short.
        # Bars with NO opposing liquidity are scored identically to before ITER_05.
        struct_long = (
            0.35 * struct_score_long +
            0.20 * bos_long          +
            0.15 * mss_long          +
            0.15 * loc_support       +   # at support = entry quality
            0.10 * fvg_long          +
            0.05 * healthy_bull_ret  -
            0.06 * loc_resist            # ceiling above = small path quality reduction
        )

        struct_short = (
            0.35 * struct_score_short +
            0.20 * bos_short          +
            0.15 * mss_short          +
            0.15 * loc_resist         +   # at resistance = entry quality
            0.10 * fvg_short          +
            0.05 * healthy_bear_ret   -
            0.08 * loc_support            # floor below = small path quality reduction
        )

        struct_long  = float(np.clip(struct_long,  0.0, 1.0))
        struct_short = float(np.clip(struct_short, 0.0, 1.0))

        struct_label = swing_structure
        if mss > 0:
            struct_label = "MSS_BULLISH"
        elif mss < 0:
            struct_label = "MSS_BEARISH"
        elif bos_bull:
            struct_label = "BOS_BULLISH"
        elif bos_bear:
            struct_label = "BOS_BEARISH"

        return dict(
            struct_long   = struct_long,
            struct_short  = struct_short,
            struct_label  = struct_label,
            bos_bull      = bool(bos_bull),
            bos_bear      = bool(bos_bear),
            mss           = int(mss),
            loc_support   = loc_support,
            loc_resist    = loc_resist,
            fvg_long      = fvg_long,
            fvg_short     = fvg_short,
        )

    def _analyze_swing_sequence(self, df: pd.DataFrame, i: int):
        """
        Extract recent confirmed swing highs and lows and classify the sequence.
        Returns (label, long_score, short_score).
        """
        lb = CFG["swing_sequence_lookback"]
        window = df.iloc[max(0, i - lb * 5): i + 1]

        # Gather confirmed swings (past-only)
        sh_mask = window.get("swing_high", pd.Series(False, index=window.index))
        sl_mask = window.get("swing_low",  pd.Series(False, index=window.index))

        sh_levels = window["swing_high_level"].dropna() if "swing_high_level" in window.columns \
                    else window["high"].where(sh_mask.values, np.nan).dropna()
        sl_levels = window["swing_low_level"].dropna() if "swing_low_level" in window.columns \
                    else window["low"].where(sl_mask.values, np.nan).dropna()

        # Need at least 2 highs and 2 lows
        if len(sh_levels) < 2 or len(sl_levels) < 2:
            return "UNDEFINED", 0.5, 0.5

        # Take last N swings
        n = min(lb, len(sh_levels))
        highs = sh_levels.values[-n:]
        n_l = min(lb, len(sl_levels))
        lows  = sl_levels.values[-n_l:]

        # Count HH / HL vs LH / LL
        hh_count = sum(1 for j in range(1, len(highs)) if highs[j] > highs[j-1])
        lh_count = sum(1 for j in range(1, len(highs)) if highs[j] < highs[j-1])
        hl_count = sum(1 for j in range(1, len(lows)) if lows[j] > lows[j-1])
        ll_count = sum(1 for j in range(1, len(lows)) if lows[j] < lows[j-1])

        total_swings = max(1, len(highs) + len(lows) - 2)
        bull_swings  = hh_count + hl_count
        bear_swings  = lh_count + ll_count

        long_score  = bull_swings / (bull_swings + bear_swings + 1e-6)
        short_score = bear_swings / (bull_swings + bear_swings + 1e-6)

        # Quality bonus: clear trend = high score; mixed = drag toward 0.5
        clarity = abs(long_score - short_score)
        long_score  = 0.5 + (long_score - 0.5) * clarity
        short_score = 0.5 + (short_score - 0.5) * clarity

        if long_score > 0.65:
            label = "UPTREND_HH_HL"
        elif short_score > 0.65:
            label = "DOWNTREND_LH_LL"
        elif clarity < 0.15:
            label = "MIXED_STRUCTURE"
        else:
            label = "WEAK_STRUCTURE"

        return label, float(long_score), float(short_score)

    def _neutral(self):
        return dict(
            struct_long=0.5, struct_short=0.5, struct_label="WARMUP",
            bos_bull=False, bos_bear=False, mss=0,
            loc_support=0.3, loc_resist=0.3,
            fvg_long=0.3, fvg_short=0.3,
        )
