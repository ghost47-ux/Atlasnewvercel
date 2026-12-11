"""
decision.py — Trade Narrative Builder.

Takes the selected opportunity and produces:
  1. Human-readable narrative explanation
  2. Full market context report
  3. Structured trade parameters

The narrative describes what the market IS doing, not just what the
bot decided to do. It reasons like a discretionary trader.
"""

import numpy as np
import pandas as pd

from . import utils as U


class TradeNarrativeBuilder:
    """
    Generates a plain-English explanation of a trade setup.

    The narrative answers:
      - What is the market doing overall?
      - Where is price relative to key levels?
      - What behavior triggered this trade?
      - What contradicts this trade?
      - Why this direction and not the opposite?
      - How confident is the setup?
    """

    def build_narrative(self, trade: dict, df: pd.DataFrame) -> str:
        """
        Build a complete narrative for a trade.
        Returns a multi-line human-readable explanation.
        """
        i         = trade["bar_idx"]
        direction = trade["direction"]
        score     = trade["opportunity_score"]
        tier      = trade["setup_tier"]
        sub_clf   = trade["sub_classifier"]
        main_reg  = trade["main_regime"]
        detail    = {}  # detail embedded in trade dict keys

        lines = []

        # ── Market context ────────────────────────────────────────────────────
        lines.append("═" * 60)
        lines.append("MARKET INTELLIGENCE REPORT")
        lines.append(f"  Time:       {trade.get('bar_time', 'N/A')}")
        lines.append(f"  Session:    {trade.get('session_label', 'unknown')}")
        lines.append(f"  Regime:     {main_reg} / {sub_clf}")
        lines.append("─" * 60)

        # Market context description
        lines.append("\n📊 MARKET CONTEXT")
        lines.append(f"  {self._describe_regime(main_reg, sub_clf)}")

        # ── Structural context ────────────────────────────────────────────────
        lines.append("\n🏗  STRUCTURAL CONTEXT")
        struct_label = trade.get("struct_label", "")
        if struct_label:
            lines.append(f"  Structure: {self._describe_structure(struct_label)}")
        if trade.get("sweep_reclaim"):
            lines.append(f"  Liquidity: {self._describe_sweep(trade.get('sweep_type', 'NONE'))}")

        # ── Key levels ────────────────────────────────────────────────────────
        lines.append("\n📍 KEY LEVELS")
        if i < len(df):
            bar = df.iloc[i]
            lines.append(f"  Entry price:    {trade['entry_price']:.2f}")
            if not pd.isna(trade.get('stop_loss', np.nan)):
                lines.append(f"  Stop loss:      {trade['stop_loss']:.2f}")
            if not pd.isna(trade.get('take_profit', np.nan)):
                lines.append(f"  Take profit:    {trade['take_profit']:.2f}")
            pdh = U.safe_get(df, "pdh", i, None)
            pdl = U.safe_get(df, "pdl", i, None)
            if pdh and not pd.isna(pdh):
                lines.append(f"  Prior day high: {pdh:.2f}")
            if pdl and not pd.isna(pdl):
                lines.append(f"  Prior day low:  {pdl:.2f}")

        # ── Behavior reading ──────────────────────────────────────────────────
        lines.append("\n🔍 BEHAVIOR READING")
        lines.append(f"  Rejection:   {trade.get('rejection_label', 'N/A')}")
        lines.append(f"  Momentum:    {trade.get('momentum_label',  'N/A')}")
        lines.append(f"  Exhaustion:  {trade.get('exhaustion_label','N/A')}")
        lines.append(f"  Compression: {trade.get('compression_label','N/A')}")
        lines.append(f"  Expansion:   {trade.get('expansion_label', 'N/A')}")

        # ── Opportunity scores ────────────────────────────────────────────────
        lines.append("\n📈 OPPORTUNITY SCORES")
        lines.append(f"  Direction:   {direction}")
        lines.append(f"  LONG  score: {trade.get('rejection_long', 0.0):.3f} (rejection)")
        lines.append(f"  SHORT score: {trade.get('rejection_short', 0.0):.3f} (rejection)")
        lines.append(f"  Composite:   {score:.3f}")
        lines.append(f"  Tier:        {tier}")

        # ── Best setup explanation ────────────────────────────────────────────
        lines.append(f"\n✅ BEST SETUP: {direction}")
        lines.append(f"  Why this direction:")
        lines.append(f"  {self._explain_why(trade, direction)}")

        # ── Confidence and risk ────────────────────────────────────────────────
        lines.append(f"\n🎯 CONFIDENCE & RISK")
        lines.append(f"  Opportunity score: {score:.3f}")
        lines.append(f"  Confidence tier:   {tier} ({self._tier_description(tier)})")
        long_pen  = trade.get("long_penalty",  1.0)
        short_pen = trade.get("short_penalty", 1.0)
        pen = long_pen if direction == "LONG" else short_pen
        if pen < 0.95:
            lines.append(f"  ⚠ Contradiction penalty applied: {pen:.2f}x")
        nar = trade.get("narrative_mult", 1.0)
        if nar < 1.0:
            lines.append(f"  ⚠ Narrative conflict: {nar:.2f}x (multi-bar story unclear)")
        elif nar > 1.0:
            lines.append(f"  ✓ Narrative aligned:  {nar:.2f}x (multi-bar story confirms)")

        # ── Narrative explanation ─────────────────────────────────────────────
        lines.append(f"\n📝 NARRATIVE")
        lines.append(f"  {self._build_story(trade, direction)}")
        lines.append("\n" + "═" * 60)

        return "\n".join(lines)

    # ── Internal narrators ────────────────────────────────────────────────────

    def _describe_regime(self, main: str, sub: str) -> str:
        mapping = {
            "COMPRESSION_SQUEEZE":   "Market is coiling in a tight squeeze — energy building for a breakout.",
            "BALANCED_ROTATION":     "Price is rotating within a balanced range — look for fades at extremes.",
            "CHOPPY_WHIPSAW":        "Market is choppy and erratic — only the clearest setups are valid.",
            "LIQUIDITY_GRAB":        "Liquidity sweep detected — smart money likely repositioning.",
            "EXPANSION_INITIATION":  "Volatility is expanding — a directional move may be starting.",
            "ACCELERATING":          "Trend is accelerating — momentum chase is risky, wait for pullback.",
            "RETRACEMENT_IN_TREND":  "Healthy pullback within a trend — zone-hold is the primary setup.",
            "RESUMPTION":            "Trend resuming after a retracement — continuation setup.",
            "DECELERATING_EXHAUSTING":"Move is losing momentum — reversal evidence building.",
            "REGIME_SHIFT":          "Market structure is shifting — be alert for direction change.",
            "TRENDING":              "Market is in a trend — align with dominant direction.",
            "INSUFFICIENT_HISTORY":  "Insufficient data for reliable regime classification.",
        }
        return mapping.get(sub, f"{main} / {sub}")

    def _describe_structure(self, label: str) -> str:
        mapping = {
            "UPTREND_HH_HL":    "Clean uptrend: higher highs and higher lows confirmed.",
            "DOWNTREND_LH_LL":  "Clean downtrend: lower highs and lower lows confirmed.",
            "MIXED_STRUCTURE":  "Mixed swing sequence — no clear trend direction.",
            "WEAK_STRUCTURE":   "Structure is unclear — swing quality is poor.",
            "MSS_BULLISH":      "Bullish market structure shift — bears failed to continue.",
            "MSS_BEARISH":      "Bearish market structure shift — bulls failed to continue.",
            "BOS_BULLISH":      "Bullish break of structure — prior swing high broken.",
            "BOS_BEARISH":      "Bearish break of structure — prior swing low broken.",
        }
        return mapping.get(label, label)

    def _describe_sweep(self, sweep_type: str) -> str:
        if "SSL" in sweep_type:
            return f"Sell-side liquidity sweep ({sweep_type}) — sellers flushed, potential reversal up."
        elif "BSL" in sweep_type:
            return f"Buy-side liquidity sweep ({sweep_type}) — buyers flushed, potential reversal down."
        return f"Liquidity event: {sweep_type}"

    def _explain_why(self, trade: dict, direction: str) -> str:
        reasons = []
        if trade.get("rejection_label", "").startswith("BULL" if direction == "LONG" else "BEAR"):
            reasons.append(f"{trade['rejection_label'].lower().replace('_', ' ')}")
        if trade.get("sweep_reclaim"):
            sweep = trade.get("sweep_type", "liquidity sweep")
            reasons.append(f"sweep and reclaim of {sweep.lower().replace('_', ' ')}")
        if trade.get("struct_label", ""):
            sl = trade["struct_label"]
            if "MSS" in sl or "BOS" in sl:
                reasons.append(f"structural confirmation ({sl.lower().replace('_', ' ')})")
        if trade.get("momentum_label", "").startswith("BULL" if direction == "LONG" else "BEAR"):
            reasons.append("momentum aligned with direction")
        if not reasons:
            reasons.append("highest opportunity score in the session")
        return " + ".join(reasons)

    def _build_story(self, trade: dict, direction: str) -> str:
        parts = []

        # What the market did
        sub = trade.get("sub_classifier", "")
        if sub == "COMPRESSION_SQUEEZE":
            parts.append("Price compressed into a tight range")
        elif sub == "LIQUIDITY_GRAB":
            parts.append("Price swept a key liquidity level")
        elif sub in ("RETRACEMENT_IN_TREND", "RESUMPTION"):
            parts.append("Price pulled back to a structural level")
        elif sub == "DECELERATING_EXHAUSTING":
            parts.append("The prior move lost momentum and decelerated")
        else:
            parts.append("Price consolidated and produced a scoring signal")

        # What the behavior showed
        rej  = trade.get("rejection_label", "")
        exh  = trade.get("exhaustion_label", "")
        if "REJECTION" in rej:
            side = "bullish" if "BULL" in rej else "bearish"
            parts.append(f"showing {side} rejection")
        if "EXHAUSTION" in exh:
            side = "bearish" if trade.get("exhaustion_long", 0) > 0.5 else "bullish"
            parts.append(f"with {side} exhaustion building")

        # What confirmed
        if trade.get("sweep_reclaim"):
            st = trade.get("sweep_type", "a level")
            parts.append(f"before reclaiming {st.replace('_', ' ').lower()}")

        # Direction conclusion
        parts.append(f"suggesting {direction.lower()} pressure is dominant")

        return ", ".join(parts) + "."

    def _tier_description(self, tier: str) -> str:
        return {
            "A": "high conviction — full position size",
            "B": "moderate conviction — reduced position size",
            "C": "low conviction — minimum position size",
        }.get(tier, "unknown")


def build_market_summary(df: pd.DataFrame, i: int) -> dict:
    """
    Build a structured market summary at bar i.
    Used for the output report format specified in the requirements.
    """
    def g(col, default=None):
        return U.safe_get(df, col, i, default)

    return dict(
        market_regime    = g("main_regime", "UNKNOWN"),
        sub_classifier   = g("sub_classifier", "UNKNOWN"),
        lr_slope_z       = g("lr_slope_z",  0.0),
        bb_squeeze       = g("bb_squeeze_score", 0.5),
        structure_label  = g("struct_label", "UNKNOWN") if "struct_label" in df.columns else "N/A",
        pdh              = g("pdh", None),
        pdl              = g("pdl", None),
        strong_high      = g("strong_high", None),
        strong_low       = g("strong_low",  None),
        fvg_proximity_l  = g("fvg_proximity_long",  0.3),
        fvg_proximity_s  = g("fvg_proximity_short", 0.3),
        liq_grab_bull    = bool(g("liq_grab_bull", False)),
        liq_grab_bear    = bool(g("liq_grab_bear", False)),
        session_label    = g("session_label", "unknown"),
        momentum_fade    = g("momentum_fade_score", 0.5),
    )
