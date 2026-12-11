"""
mtf.py — Multi-Timeframe Hierarchical Analysis Engine

Each timeframe answers a different, role-specific question.
No timeframe overrides another — they contribute weighted evidence.
The master engine combines all four into a single hierarchical confidence object.

────────────────────────────────────────────────────────────────────────
TIMEFRAME HIERARCHY

    4H  — CONTEXT TF   "What is the market trying to do?"
          Trend direction, major swing structure, dominant bias
          Weight: 0.30 | Never generates entries

    1H  — SETUP TF     "Where is the best opportunity?"
          BOS/CHoCH, pullback quality, structural location
          Weight: 0.35 | Primary analysis surface

    15M — CONFIRM TF   "Is the setup actually forming?"
          Momentum returning, rejection, sweep, pullback end
          Weight: 0.25 | Reduces false positives

    5M  — PRECISION TF "Is now a good moment?"
          Micro-structure, immediate pressure, entry quality
          Weight: 0.10 | Never overrides higher TFs

────────────────────────────────────────────────────────────────────────
DESIGN PRINCIPLES

  • Every engine is timeframe-agnostic: feed it 4H bars or 5M bars,
    it analyzes what it sees without knowing the timeframe label.
  • No hard-coded timeframe logic in any behavior engine.
  • Each TF produces a structured TimeframeContext object.
  • The MasterConfidence synthesizes all four via weighted evidence,
    contradiction detection, and alignment scoring.
  • The output is a set of multipliers for scoring.py — not a
    trade decision. The planner does not trade; it describes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from .perception import build_perception
from .regime     import build_regime
from .key_levels import add_key_levels
from . import utils as U


# ─── TIMEFRAME ROLE DEFINITIONS ───────────────────────────────────────────────

TF_ROLES = {
    "4H": dict(
        label      = "Context",
        question   = "What is the market trying to do?",
        weight     = 0.30,
        can_entry  = False,
        # Fourteen completed 4H bars give the ATR-scale structural context a
        # usable local baseline inside the live three-day (18-bar) window.
        # The 15M 60-bar warm-up must not be reused at this slower cadence.
        warmup_min = 14,
    ),
    "1H": dict(
        label      = "Setup",
        question   = "Where is the best opportunity?",
        weight     = 0.35,
        can_entry  = False,
        warmup_min = 40,
    ),
    "15M": dict(
        label      = "Confirmation",
        question   = "Is the setup actually forming?",
        weight     = 0.25,
        can_entry  = True,
        warmup_min = 50,
    ),
    "5M": dict(
        label      = "Precision",
        question   = "Is now a good moment?",
        weight     = 0.10,
        can_entry  = False,
        warmup_min = 30,
    ),
}

# Source data is timestamped at a candle's *open*.  A row may therefore only
# become visible to a lower timeframe after this much elapsed time.  Keeping
# availability separate from the chart timestamp prevents a completed 4H high
# or close leaking into a 15M decision made inside that 4H candle.
TF_DURATIONS = {
    "4H": pd.Timedelta(hours=4),
    "1H": pd.Timedelta(hours=1),
    "15M": pd.Timedelta(minutes=15),
    "5M": pd.Timedelta(minutes=5),
}


# ─── PER-TF CONTEXT OBJECT ────────────────────────────────────────────────────

@dataclass
class TimeframeContext:
    """
    Structured analysis output for a single timeframe.

    Every module that populates this may only DESCRIBE observations.
    It may NOT make trading decisions.
    """
    tf_name:    str  = ""
    role:       str  = ""
    question:   str  = ""
    weight:     float= 0.25

    # ── Trend (4H question) ──────────────────────────────────────────────────
    trend:            str   = "RANGING"    # BULLISH | BEARISH | RANGING
    trend_confidence: float = 0.5          # 0→1

    # ── Structure (1H question) ──────────────────────────────────────────────
    structure:            str   = "WEAK"   # STRONG | MODERATE | WEAK | BROKEN
    structure_confidence: float = 0.5

    # ── Behavior scores (all continuous 0→1) ────────────────────────────────
    momentum_long:  float = 0.5   # buyer momentum
    momentum_short: float = 0.5   # seller momentum
    rejection_long: float = 0.5   # bullish rejection
    rejection_short:float = 0.5   # bearish rejection
    exhaustion:     float = 0.5   # current move exhaustion
    compression:    float = 0.3   # energy building (squeeze)
    expansion:      float = 0.3   # energy releasing
    acceptance:     float = 0.5   # price accepting at current level

    # ── Liquidity ───────────────────────────────────────────────────────────
    sweep_active:    bool  = False
    sweep_direction: str   = ""     # BULLISH | BEARISH
    sweep_reclaim:   bool  = False

    # ── Location ────────────────────────────────────────────────────────────
    price_position:  float = 0.5   # 0=discount extreme, 1=premium extreme
    at_key_level:    bool  = False

    # ── Raw signal values ────────────────────────────────────────────────────
    lr_slope_z:      float = 0.0   # linear regression slope z-score
    lr_slope_pct:    float = 0.5   # 0=max down, 1=max up
    atr_expansion:   float = 0.5   # ATR percentile rank

    # ── Narrative ────────────────────────────────────────────────────────────
    narrative:       str   = ""

    @property
    def bullish_score(self) -> float:
        """How bullish is this timeframe? 0→1."""
        return (self.momentum_long * 0.30 + self.rejection_long * 0.25 +
                self.lr_slope_pct * 0.25 + (1 - self.exhaustion) * 0.10 +
                (1 - self.compression) * 0.05 + self.expansion * 0.05)

    @property
    def bearish_score(self) -> float:
        """How bearish is this timeframe? 0→1."""
        return (self.momentum_short * 0.30 + self.rejection_short * 0.25 +
                (1 - self.lr_slope_pct) * 0.25 + (1 - self.exhaustion) * 0.10 +
                (1 - self.compression) * 0.05 + self.expansion * 0.05)

    @property
    def directional_bias(self) -> str:
        bs, brs = self.bullish_score, self.bearish_score
        delta = bs - brs
        if delta > 0.15:   return "BULLISH"
        if delta < -0.15:  return "BEARISH"
        return "NEUTRAL"


# ─── MASTER CONFIDENCE OBJECT ─────────────────────────────────────────────────

@dataclass
class MasterConfidence:
    """
    Synthesized view across all timeframes.
    Provides multipliers for the scoring engine.
    """
    # All TF contexts
    contexts: dict = field(default_factory=dict)   # tf_name → TimeframeContext

    # Synthesized measures
    alignment:          float = 0.5    # how aligned are all TFs? 0→1
    contradiction:      float = 0.0    # severity of conflicts 0→1
    final_bias:         str   = "NEUTRAL"  # BULLISH | BEARISH | NEUTRAL
    final_confidence:   float = 0.5

    # Per-direction multipliers for scoring.py
    # 1.0 = neutral; >1.0 = boost; <1.0 = penalty
    long_mult:   float = 1.0
    short_mult:  float = 1.0

    # Layer-by-layer answers to the hierarchical questions
    q4h_answer:   str = ""   # "What is the market trying to do?"
    q1h_answer:   str = ""   # "Where is the best opportunity?"
    q15m_answer:  str = ""   # "Is the setup actually forming?"
    q5m_answer:   str = ""   # "Is now a good moment?"

    # Human narrative
    narrative: str = ""

    def get(self, tf_name: str) -> Optional[TimeframeContext]:
        return self.contexts.get(tf_name)


# ─── PER-TF CONTEXT BUILDER ───────────────────────────────────────────────────

def _build_context_from_row(row: pd.Series, tf_name: str) -> TimeframeContext:
    """
    Given a single row from a perception+regime DataFrame, build a TimeframeContext.
    The DataFrame must have been processed by build_perception + build_regime.
    """
    role_cfg = TF_ROLES.get(tf_name, TF_ROLES["1H"])

    def g(col, default=0.5):
        v = row.get(col, default)
        return float(v) if not (v != v) else default  # NaN → default

    # ── Trend direction from LR slope ────────────────────────────────────────
    lr_z   = g("lr_slope_z",   0.0)
    lr_pct = g("lr_slope_pct", 0.5)

    if lr_pct > 0.67:    trend, trend_conf = "BULLISH", min(1.0, lr_pct * 1.4)
    elif lr_pct < 0.33:  trend, trend_conf = "BEARISH", min(1.0, (1 - lr_pct) * 1.4)
    else:                trend, trend_conf = "RANGING", 0.5 + abs(lr_pct - 0.5)

    # ── Structure quality ─────────────────────────────────────────────────────
    bos_bull = g("bos_bull", 0.0)
    bos_bear = g("bos_bear", 0.0)
    main_reg = str(row.get("main_regime", ""))
    sub_clf  = str(row.get("sub_classifier", ""))

    struct_score = 0.5
    if bos_bull > 0.5:  struct_score = min(1.0, struct_score + bos_bull * 0.4)
    if bos_bear > 0.5:  struct_score = min(1.0, struct_score + bos_bear * 0.4)
    if "TRENDING" in main_reg:  struct_score = min(1.0, struct_score + 0.2)
    if "RETRACEMENT" in sub_clf: struct_score = min(1.0, struct_score + 0.15)

    if struct_score > 0.75:    structure = "STRONG"
    elif struct_score > 0.55:  structure = "MODERATE"
    elif struct_score > 0.35:  structure = "WEAK"
    else:                       structure = "BROKEN"

    # ── Behavior scores ────────────────────────────────────────────────────────
    momentum_long  = g("up_disp_score",      0.5)
    momentum_short = g("down_disp_score",    0.5)
    momentum_ratio = g("momentum_ratio",     1.0)
    fade_score     = g("momentum_fade_score",0.5)

    # Rejection: close position + wick dominance
    close_pos  = g("close_pos",  0.5)
    lower_wick = g("lower_wick_pct", 0.3)
    upper_wick = g("upper_wick_pct", 0.3)
    body_ratio_v = g("body_ratio", 0.5)
    rej_long   = (lower_wick * 0.50 + (close_pos * 0.30) + (1 - body_ratio_v) * 0.20)
    rej_short  = (upper_wick * 0.50 + ((1 - close_pos) * 0.30) + (1 - body_ratio_v) * 0.20)

    exhaustion = (fade_score * 0.60 + (1 - min(momentum_ratio, 1.0)) * 0.40)
    exhaustion = float(np.clip(exhaustion, 0.0, 1.0))

    compression = g("bb_squeeze_score", 0.3)
    # Expansion: ATR expansion relative to recent (high ATR pct = expanding)
    atr_pct     = g("range_atr_pct", 0.5)
    expansion   = atr_pct

    # Acceptance: price closing near extremes consistently
    avg_close_10 = g("avg_close_pos_10", 0.5)
    if trend == "BULLISH":
        acceptance = avg_close_10
    elif trend == "BEARISH":
        acceptance = 1.0 - avg_close_10
    else:
        acceptance = 0.5

    # ── Liquidity ──────────────────────────────────────────────────────────────
    sweep_type   = str(row.get("sweep_type", "NONE"))
    sweep_active = sweep_type not in ("NONE", "", "nan")
    liq_grab_bull= g("liq_grab_bull", 0.0)
    liq_grab_bear= g("liq_grab_bear", 0.0)
    if liq_grab_bull > 0.5:   sweep_direction = "BULLISH"
    elif liq_grab_bear > 0.5: sweep_direction = "BEARISH"
    elif "SSL" in sweep_type: sweep_direction = "BULLISH"   # swept sell-stops → bullish reaction
    elif "BSL" in sweep_type: sweep_direction = "BEARISH"   # swept buy-stops → bearish reaction
    else:                      sweep_direction = ""

    sweep_reclaim = bool(row.get("sweep_reclaim", False))

    # ── Location ───────────────────────────────────────────────────────────────
    price_pos = g("price_pos_50", 0.5)
    at_key    = bool(g("at_key_level", 0.0) > 0.5)

    # ── Narrative ─────────────────────────────────────────────────────────────
    narrative = _build_tf_narrative(
        tf_name, trend, structure, sweep_active, sweep_direction, sweep_reclaim,
        exhaustion, compression, expansion, sub_clf
    )

    return TimeframeContext(
        tf_name          = tf_name,
        role             = role_cfg["label"],
        question         = role_cfg["question"],
        weight           = role_cfg["weight"],
        trend            = trend,
        trend_confidence = round(trend_conf, 4),
        structure        = structure,
        structure_confidence = round(struct_score, 4),
        momentum_long    = round(float(np.clip(momentum_long, 0, 1)), 4),
        momentum_short   = round(float(np.clip(momentum_short, 0, 1)), 4),
        rejection_long   = round(float(np.clip(rej_long, 0, 1)), 4),
        rejection_short  = round(float(np.clip(rej_short, 0, 1)), 4),
        exhaustion       = round(exhaustion, 4),
        compression      = round(float(np.clip(compression, 0, 1)), 4),
        expansion        = round(float(np.clip(expansion, 0, 1)), 4),
        acceptance       = round(float(np.clip(acceptance, 0, 1)), 4),
        sweep_active     = sweep_active,
        sweep_direction  = sweep_direction,
        sweep_reclaim    = sweep_reclaim,
        price_position   = round(price_pos, 4),
        at_key_level     = at_key,
        lr_slope_z       = round(lr_z, 4),
        lr_slope_pct     = round(lr_pct, 4),
        atr_expansion    = round(atr_pct, 4),
        narrative        = narrative,
    )


def _build_tf_narrative(
    tf_name, trend, structure, sweep_active, sweep_dir, sweep_reclaim,
    exhaustion, compression, expansion, sub_clf
) -> str:
    role_q = TF_ROLES.get(tf_name, {}).get("question", "")
    parts  = []
    parts.append(f"{tf_name} [{role_q}]:")

    # Trend
    if trend == "BULLISH":   parts.append("market is bullish")
    elif trend == "BEARISH": parts.append("market is bearish")
    else:                    parts.append("market is ranging")

    # Structure
    parts.append(f"structure {structure.lower()}")

    # Regime
    if sub_clf and sub_clf not in ("nan", "WARMUP"):
        parts.append(sub_clf.lower().replace("_", " "))

    # Liquidity
    if sweep_active and sweep_reclaim:
        d = "bullish" if sweep_dir == "BULLISH" else "bearish"
        parts.append(f"sweep+reclaim ({d})")
    elif sweep_active:
        d = "bullish" if sweep_dir == "BULLISH" else "bearish"
        parts.append(f"liquidity swept ({d}, no reclaim)")

    # Energy state
    if compression > 0.65:  parts.append("energy compressing")
    elif expansion  > 0.65:  parts.append("expansion active")
    if exhaustion   > 0.70:  parts.append("move exhausting")

    return " | ".join(parts)


# ─── MASTER CONFIDENCE SYNTHESISER ───────────────────────────────────────────

class MultiTimeframeEngine:
    """
    Builds TimeframeContext for all four TFs,
    then synthesises them into a MasterConfidence object.

    Usage:
        engine = MultiTimeframeEngine()
        tf_dfs = engine.preprocess({"4H": df_4h, "1H": df_1h, "15M": df_15m, "5M": df_5m})
        df_primary_with_mtf = engine.align_to_primary(df_primary, tf_dfs)

    Then per-bar:
        confidence = engine.compute_confidence(bar_row)
    """

    def preprocess(self, tf_data: dict) -> dict:
        """
        Run perception + regime on each TF DataFrame.
        Returns {tf_name: processed_df}.
        """
        processed = {}
        for tf_name, df in tf_data.items():
            if df is None or len(df) < 10:
                continue
            print(f"    [MTF] Processing {tf_name}: {len(df)} bars ...")
            try:
                df_p = build_perception(df.copy())
                role_warmup = int(TF_ROLES.get(
                    tf_name, {}).get("warmup_min", 60))
                df_p = build_regime(
                    df_p,
                    warmup_bars=role_warmup,
                    rank_min_periods=min(20, max(1, role_warmup)),
                )
                # The CRT/APA level vocabulary is valid on every timeframe.
                # Mapping it here preserves each level's source timeframe;
                # primary alignment below then exposes only closed HTF levels.
                add_key_levels(df_p)
                processed[tf_name] = df_p
            except Exception as e:
                print(f"    [MTF] Warning: {tf_name} failed perception/regime: {e}")
        return processed

    def align_to_primary(
        self,
        df_primary: pd.DataFrame,
        tf_processed: dict,
    ) -> pd.DataFrame:
        """
        For each bar in df_primary, attach the most recent context from each TF.
        Adds columns with prefix: mtf_4h_*, mtf_1h_*, mtf_5m_*
        (15M is the primary — its columns already exist on df_primary)

        Uses the *availability time* (bar open + timeframe duration), rather
        than the chart timestamp, for lookahead-free alignment.  Input feeds
        are open-stamped OHLC candles, so joining their timestamp directly
        would expose a higher-timeframe close before that candle was closed.
        """
        df = df_primary.copy()

        # Ensure datetime column
        if "datetime" not in df.columns:
            df = df.reset_index()
        prim_dt = pd.to_datetime(df["datetime"], utc=True)

        # Columns to align from each TF (the ones the context builder uses)
        align_cols = [
            # Raw completed HTF range is needed by APA/CRT parent-outlook and
            # target logic.  It is merged on the source close availability
            # timestamp below, never the source candle-open timestamp.
            "open", "high", "low", "close",
            "lr_slope_z", "lr_slope_pct", "bos_bull", "bos_bear",
            "main_regime", "sub_classifier",
            "up_disp_score", "down_disp_score", "momentum_ratio",
            "momentum_fade_score", "bb_squeeze_score", "range_atr_pct",
            "avg_close_pos_10", "close_pos", "lower_wick_pct", "upper_wick_pct",
            "body_ratio", "price_pos_50", "liq_grab_bull", "liq_grab_bear",
            "sweep_type", "sweep_reclaim", "at_key_level",
            "kl_support", "kl_resistance", "kl_support_type", "kl_resistance_type",
            "kl_support_fresh", "kl_resistance_fresh",
        ]

        for tf_name, tf_df in tf_processed.items():
            if tf_name == "15M":
                continue  # Primary TF — columns already present
            prefix = f"mtf_{tf_name.lower().replace('m','m')}_"

            # Build the aligned columns
            if "datetime" not in tf_df.columns:
                tf_df = tf_df.reset_index()
            tf_dt = pd.to_datetime(tf_df["datetime"], utc=True)

            # Only align columns that exist in both dataframes
            available = [c for c in align_cols if c in tf_df.columns]

            tf_sub = tf_df[["datetime"] + available].copy()
            tf_sub["datetime"] = tf_dt + TF_DURATIONS.get(tf_name, pd.Timedelta(0))
            tf_sub = tf_sub.sort_values("datetime")

            # A primary bar is evaluated after it has closed, not at its open.
            prim_sub = pd.DataFrame({
                "datetime": prim_dt + TF_DURATIONS["15M"],
            }).sort_values("datetime")
            prim_sub["_orig_idx"] = range(len(prim_sub))

            merged = pd.merge_asof(
                prim_sub,
                tf_sub.rename(columns={c: f"{prefix}{c}" for c in available}),
                on="datetime",
                direction="backward",
            )
            merged = merged.sort_values("_orig_idx").reset_index(drop=True)

            for c in available:
                new_col = f"{prefix}{c}"
                df[new_col] = merged[new_col].values

        return df

    def compute_confidence(
        self,
        bar_row:    pd.Series,
        direction:  str = "LONG",
    ) -> MasterConfidence:
        """
        For a given primary-TF bar (with MTF columns already aligned),
        build the full MasterConfidence object.
        """
        # ── Build per-TF contexts ─────────────────────────────────────────────
        ctx_15m = _build_context_from_row(bar_row, "15M")
        ctx_1h  = _build_context_from_prefixed_row(bar_row, "1H",  "mtf_1h_")
        ctx_4h  = _build_context_from_prefixed_row(bar_row, "4H",  "mtf_4h_")
        ctx_5m  = _build_context_from_prefixed_row(bar_row, "5M",  "mtf_5m_")

        contexts = {"4H": ctx_4h, "1H": ctx_1h, "15M": ctx_15m, "5M": ctx_5m}

        # ── Compute alignment ─────────────────────────────────────────────────
        alignment, contradiction = _compute_alignment(
            ctx_4h, ctx_1h, ctx_15m, ctx_5m, direction
        )

        # ── Determine final bias ──────────────────────────────────────────────
        final_bias, final_conf = _determine_final_bias(
            ctx_4h, ctx_1h, ctx_15m, ctx_5m, alignment, contradiction
        )

        # ── Compute multipliers ───────────────────────────────────────────────
        long_mult, short_mult = _compute_multipliers(
            final_bias, alignment, contradiction,
            ctx_4h, ctx_1h, ctx_15m, ctx_5m,
        )

        # ── Answer role-based questions ───────────────────────────────────────
        q4h  = _answer_4h(ctx_4h)
        q1h  = _answer_1h(ctx_1h)
        q15m = _answer_15m(ctx_15m)
        q5m  = _answer_5m(ctx_5m)

        # ── Build human narrative ─────────────────────────────────────────────
        narrative = _build_master_narrative(
            final_bias, final_conf, alignment, contradiction,
            q4h, q1h, q15m, q5m,
            ctx_4h, ctx_1h, ctx_15m, ctx_5m,
        )

        return MasterConfidence(
            contexts         = contexts,
            alignment        = round(alignment, 4),
            contradiction    = round(contradiction, 4),
            final_bias       = final_bias,
            final_confidence = round(final_conf, 4),
            long_mult        = round(long_mult, 4),
            short_mult       = round(short_mult, 4),
            q4h_answer       = q4h,
            q1h_answer       = q1h,
            q15m_answer      = q15m,
            q5m_answer       = q5m,
            narrative        = narrative,
        )


def _build_context_from_prefixed_row(
    row: pd.Series, tf_name: str, prefix: str
) -> TimeframeContext:
    """
    Build a TimeframeContext from prefixed columns on the primary df row.
    Strips the prefix to produce a clean row-like dict.
    """
    stripped = {}
    for col in row.index:
        if col.startswith(prefix):
            stripped[col[len(prefix):]] = row[col]
        elif not col.startswith("mtf_"):
            # Keep primary TF columns as fallback for missing higher-TF cols
            if col not in stripped:
                stripped[col] = row[col]

    clean_row = pd.Series(stripped)
    return _build_context_from_row(clean_row, tf_name)


# ─── ALIGNMENT & BIAS COMPUTATION ────────────────────────────────────────────

def _compute_alignment(
    ctx_4h: TimeframeContext,
    ctx_1h: TimeframeContext,
    ctx_15m: TimeframeContext,
    ctx_5m:  TimeframeContext,
    direction: str,
) -> tuple[float, float]:
    """
    Compute:
    - alignment:     how consistently are all TFs pointing in direction? [0,1]
    - contradiction: how severely do higher TFs conflict?                 [0,1]
    """
    if direction == "LONG":
        votes = [
            ctx_4h.bullish_score,
            ctx_1h.bullish_score,
            ctx_15m.bullish_score,
            ctx_5m.bullish_score,
        ]
        weights = [
            TF_ROLES["4H"]["weight"],
            TF_ROLES["1H"]["weight"],
            TF_ROLES["15M"]["weight"],
            TF_ROLES["5M"]["weight"],
        ]
    else:
        votes = [
            ctx_4h.bearish_score,
            ctx_1h.bearish_score,
            ctx_15m.bearish_score,
            ctx_5m.bearish_score,
        ]
        weights = [
            TF_ROLES["4H"]["weight"],
            TF_ROLES["1H"]["weight"],
            TF_ROLES["15M"]["weight"],
            TF_ROLES["5M"]["weight"],
        ]

    weighted_score = sum(v * w for v, w in zip(votes, weights))
    variance       = float(np.std(votes))
    # Low variance = all TFs agree = high alignment
    alignment = float(np.clip(weighted_score + (0.15 - variance), 0.0, 1.0))

    # Contradiction: if 4H or 1H points opposite to 15M
    if direction == "LONG":
        major_conflict = (ctx_4h.bearish_score  > 0.65) or (ctx_1h.bearish_score  > 0.65)
        minor_conflict = (ctx_4h.bearish_score  > 0.50) or (ctx_1h.bearish_score  > 0.50)
    else:
        major_conflict = (ctx_4h.bullish_score  > 0.65) or (ctx_1h.bullish_score  > 0.65)
        minor_conflict = (ctx_4h.bullish_score  > 0.50) or (ctx_1h.bullish_score  > 0.50)

    if major_conflict:  contradiction = 0.70 + variance * 0.30
    elif minor_conflict: contradiction = 0.35 + variance * 0.25
    else:                contradiction = variance * 0.30

    return float(np.clip(alignment, 0.0, 1.0)), float(np.clip(contradiction, 0.0, 1.0))


def _determine_final_bias(
    ctx_4h, ctx_1h, ctx_15m, ctx_5m,
    alignment: float, contradiction: float,
) -> tuple[str, float]:
    """
    Final bias is determined by weighted vote, with 4H having veto power
    if it's extremely directional.
    """
    w4h, w1h, w15, w5m = (
        TF_ROLES["4H"]["weight"],
        TF_ROLES["1H"]["weight"],
        TF_ROLES["15M"]["weight"],
        TF_ROLES["5M"]["weight"],
    )

    long_score  = (ctx_4h.bullish_score * w4h + ctx_1h.bullish_score * w1h +
                   ctx_15m.bullish_score * w15 + ctx_5m.bullish_score * w5m)
    short_score = (ctx_4h.bearish_score * w4h + ctx_1h.bearish_score * w1h +
                   ctx_15m.bearish_score * w15 + ctx_5m.bearish_score * w5m)

    delta = long_score - short_score

    # 4H veto: if 4H is strongly bearish (> 0.75), final cannot be BULLISH
    if ctx_4h.bearish_score > 0.75 and delta > 0:
        delta = -0.05   # override to bearish lean
    if ctx_4h.bullish_score > 0.75 and delta < 0:
        delta = 0.05    # override to bullish lean

    if delta > 0.12:   bias = "BULLISH"
    elif delta < -0.12: bias = "BEARISH"
    else:               bias = "NEUTRAL"

    confidence = float(np.clip(
        max(long_score, short_score) * (1 - contradiction * 0.5),
        0.1, 0.99
    ))

    return bias, confidence


def _compute_multipliers(
    final_bias: str,
    alignment: float,
    contradiction: float,
    ctx_4h, ctx_1h, ctx_15m, ctx_5m,
) -> tuple[float, float]:
    """
    Compute long_mult and short_mult for the scoring engine.

    >1.0 = boost (all TFs aligned in this direction)
     1.0 = neutral
    <1.0 = penalty (higher TFs contradict)

    Range: [0.40, 1.60]
    """
    # Base multiplier from alignment
    alignment_bonus = (alignment - 0.5) * 0.80   # -0.40 to +0.40

    # Sweep+reclaim bonus (strong directional signal)
    sweep_bonus_long  = 0.20 if (ctx_1h.sweep_active  and ctx_1h.sweep_direction  == "BULLISH" and ctx_1h.sweep_reclaim)  else 0.0
    sweep_bonus_long  += 0.10 if (ctx_15m.sweep_active and ctx_15m.sweep_direction == "BULLISH" and ctx_15m.sweep_reclaim) else 0.0
    sweep_bonus_short = 0.20 if (ctx_1h.sweep_active  and ctx_1h.sweep_direction  == "BEARISH" and ctx_1h.sweep_reclaim)  else 0.0
    sweep_bonus_short += 0.10 if (ctx_15m.sweep_active and ctx_15m.sweep_direction == "BEARISH" and ctx_15m.sweep_reclaim) else 0.0

    # Exhaustion penalty (current move on 1H is exhausting)
    exh_penalty = ctx_1h.exhaustion * 0.25

    if final_bias == "BULLISH":
        long_mult  = 1.0 + alignment_bonus + sweep_bonus_long  - exh_penalty
        short_mult = 1.0 - alignment_bonus - contradiction * 0.40
    elif final_bias == "BEARISH":
        short_mult = 1.0 + alignment_bonus + sweep_bonus_short - exh_penalty
        long_mult  = 1.0 - alignment_bonus - contradiction * 0.40
    else:  # NEUTRAL
        long_mult  = 1.0 - contradiction * 0.25 + sweep_bonus_long
        short_mult = 1.0 - contradiction * 0.25 + sweep_bonus_short

    return (float(np.clip(long_mult, 0.40, 1.60)),
            float(np.clip(short_mult, 0.40, 1.60)))


# ─── ROLE-BASED QUESTION ANSWERERS ────────────────────────────────────────────

def _answer_4h(ctx: TimeframeContext) -> str:
    """4H: What is the market trying to do?"""
    if ctx.trend == "BULLISH":
        conf = f"({ctx.trend_confidence:.0%})"
        if ctx.structure in ("STRONG", "MODERATE"):
            return f"Market is in a bullish trend {conf} with {ctx.structure.lower()} structure. Higher highs and higher lows intact."
        else:
            return f"Market biased bullish {conf} but structure is {ctx.structure.lower()}. Transition possible."
    elif ctx.trend == "BEARISH":
        conf = f"({ctx.trend_confidence:.0%})"
        if ctx.structure in ("STRONG", "MODERATE"):
            return f"Market is in a bearish trend {conf} with {ctx.structure.lower()} structure. Lower lows and lower highs intact."
        else:
            return f"Market biased bearish {conf} but structure is {ctx.structure.lower()}."
    else:
        return f"Market is ranging without directional conviction. Price balancing between levels."


def _answer_1h(ctx: TimeframeContext) -> str:
    """1H: Where is the best opportunity?"""
    parts = []
    if ctx.structure == "STRONG":
        parts.append("Structure is clean with clear swing sequence.")
    elif ctx.structure == "MODERATE":
        parts.append("Structure is moderately defined.")
    else:
        parts.append("Structure is unclear or broken.")

    if ctx.sweep_active and ctx.sweep_reclaim:
        d = "buy-side" if ctx.sweep_direction == "BULLISH" else "sell-side"
        parts.append(f"Liquidity sweep ({d}) with immediate reclaim — strong institutional signal.")
    elif ctx.sweep_active:
        parts.append("Liquidity swept but no immediate reclaim — setup may be incomplete.")

    if ctx.compression > 0.60:
        parts.append(f"Price compressing ({ctx.compression:.0%}) — breakout energy building.")
    elif ctx.expansion > 0.60:
        parts.append(f"Range expanding ({ctx.expansion:.0%}) — directional move in progress.")

    loc = "premium" if ctx.price_position > 0.65 else "discount" if ctx.price_position < 0.35 else "fair value"
    parts.append(f"Price in {loc} zone ({ctx.price_position:.0%}).")

    return " ".join(parts)


def _answer_15m(ctx: TimeframeContext) -> str:
    """15M: Is the setup actually forming?"""
    parts = []

    # Momentum returning
    if ctx.momentum_long > 0.65:
        parts.append("Buyers taking control — momentum returning to upside.")
    elif ctx.momentum_short > 0.65:
        parts.append("Sellers taking control — downside momentum building.")
    else:
        parts.append("Momentum is mixed — no clear directional dominance yet.")

    # Rejection
    if ctx.rejection_long > 0.60:
        parts.append(f"Bullish rejection present ({ctx.rejection_long:.0%}).")
    elif ctx.rejection_short > 0.60:
        parts.append(f"Bearish rejection present ({ctx.rejection_short:.0%}).")

    # Structure shift
    if ctx.sweep_active and ctx.sweep_reclaim:
        parts.append("Sweep+reclaim confirms setup — structure has shifted.")

    # Exhaustion of pullback
    if ctx.exhaustion > 0.65:
        parts.append("Counter-move losing steam.")

    return " ".join(parts)


def _answer_5m(ctx: TimeframeContext) -> str:
    """5M: Is now a good moment?"""
    parts = []

    if ctx.momentum_long > 0.70:
        parts.append("Buyers in immediate control.")
    elif ctx.momentum_short > 0.70:
        parts.append("Sellers in immediate control.")
    else:
        parts.append("No decisive micro-momentum yet.")

    if ctx.compression > 0.65:
        parts.append("Micro-compression — move may accelerate.")
    if ctx.exhaustion > 0.65:
        parts.append("Current micro-move exhausting — timing may be off.")
    if ctx.acceptance > 0.65:
        parts.append(f"Price accepting at current level ({ctx.acceptance:.0%}).")

    return " ".join(parts) if parts else "5M context insufficient."


# ─── MASTER NARRATIVE BUILDER ─────────────────────────────────────────────────

def _build_master_narrative(
    final_bias, final_conf, alignment, contradiction,
    q4h, q1h, q15m, q5m,
    ctx_4h, ctx_1h, ctx_15m, ctx_5m,
) -> str:
    """
    Build the human-readable master narrative.
    Explains the hierarchical reasoning the way a discretionary trader would.
    """
    lines = []

    # Headline
    conf_str = f"{final_conf:.0%}"
    align_str = "high" if alignment > 0.65 else "moderate" if alignment > 0.45 else "low"
    lines.append(
        f"FINAL BIAS: {final_bias} | Confidence: {conf_str} | "
        f"TF Alignment: {align_str} ({alignment:.0%})"
    )

    if contradiction > 0.4:
        lines.append(f"⚠ CONTRADICTION DETECTED ({contradiction:.0%}): Higher timeframes conflict with entry signal.")

    # 4H context
    lines.append(f"\n4H (Context): {q4h}")
    # 1H setup
    lines.append(f"1H (Setup):   {q1h}")
    # 15M confirmation
    lines.append(f"15M (Confirm):{q15m}")
    # 5M precision
    lines.append(f"5M (Precision):{q5m}")

    # Conflict scenarios
    if ctx_4h.trend == "BULLISH" and ctx_1h.directional_bias == "BEARISH":
        lines.append(
            "\n→ 4H bullish + 1H bearish = current pullback inside larger uptrend. "
            "Wait for bullish confirmation at structure support before entering."
        )
    elif ctx_4h.trend == "BEARISH" and ctx_1h.directional_bias == "BULLISH":
        lines.append(
            "\n→ 4H bearish + 1H bullish = counter-trend bounce. "
            "Higher-risk setup — only take if structure clearly supports the entry."
        )
    elif ctx_4h.trend != "RANGING" and ctx_1h.directional_bias != "NEUTRAL":
        if ctx_4h.directional_bias == ctx_1h.directional_bias:
            lines.append(f"\n→ 4H and 1H aligned {ctx_4h.trend.lower()} = higher-probability continuation setup.")

    return "\n".join(lines)


# ─── CONVENIENCE: COMPUTE CONTEXT FROM ALIGNED ROW FOR SCORING ───────────────

def get_mtf_multipliers(
    bar_row:   pd.Series,
    direction: str,
    engine:    MultiTimeframeEngine,
) -> tuple[float, float, str]:
    """
    Convenience wrapper. Returns (long_mult, short_mult, narrative_summary).
    Used by scoring.py to get the MTF adjustment factor.
    """
    try:
        conf = engine.compute_confidence(bar_row, direction)
        return conf.long_mult, conf.short_mult, conf.narrative
    except Exception:
        return 1.0, 1.0, ""


# ─── 4H RESAMPLER ─────────────────────────────────────────────────────────────

def resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 4H OHLCV by resampling 1H data.
    Returns a DataFrame with the same format as other TF DataFrames.
    No lookahead: each 4H bar uses only closed 1H bars.
    """
    df = df_1h.copy()
    if "datetime" not in df.columns:
        df = df.reset_index()

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df = df.set_index("datetime").sort_index()

    ohlcv = df[["open", "high", "low", "close"]].resample("4h", closed="left", label="left").agg({
        "open":  "first",
        "high":  "max",
        "low":   "min",
        "close": "last",
    })
    if "volume" in df.columns:
        ohlcv["volume"] = df["volume"].resample("4h", closed="left", label="left").sum()
    else:
        ohlcv["volume"] = np.nan

    ohlcv = ohlcv.dropna(subset=["open", "high", "low", "close"])
    # Validate OHLC
    valid = (ohlcv["high"] >= ohlcv["open"]) & (ohlcv["high"] >= ohlcv["close"]) & \
            (ohlcv["low"]  <= ohlcv["open"]) & (ohlcv["low"]  <= ohlcv["close"])
    ohlcv = ohlcv[valid].reset_index()

    return ohlcv
