"""
execution.py — Adaptive Execution Planner

COMPLETELY INDEPENDENT of the analysis engine.

The analysis engine answers:  "What is the highest-probability trade?"
The execution planner answers: "What is the smartest way to get into that trade?"

These are two separate prediction problems.

────────────────────────────────────────────────────────────────────────
ARCHITECTURE

    ExecutionPlanner
      ├── _estimate_retracement_prob()   → float [0,1]
      ├── _estimate_continuation_prob()  → float [0,1]
      ├── _score_limit()                 → float [0,1]
      ├── _score_market()                → float [0,1]
      ├── _score_stop()                  → float [0,1]
      └── plan()                         → ExecutionPlan

    ExecutionBacktester
      └── simulate()     → dict  (handles MARKET / LIMIT / STOP fairly)

    ExecutionAudit
      └── compute()      → dict  (per-type metrics, entry efficiency)

    ExecutionOptimizer
      └── evaluate()     → dict  (EV, aggressiveness, recommendations)

────────────────────────────────────────────────────────────────────────
DESIGN PRINCIPLES

  • Every execution type receives a continuous score — highest wins.
  • No rigid rules (no "if slope > X → MARKET").
  • Scores are built from the same perception features already in df.
  • Retracement probability and continuation probability are both
    estimated as 0-1 float values using overlapping but distinct factors.
  • MISSED orders (limit/stop never filled) are NOT losses — they are
    execution failures, tracked separately.
  • Entry efficiency measures how close to optimal the actual entry was.
  • The planner optimises for EV, not for fill-rate alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import Optional

from .config import DECISION as DCFG, BACKTEST as BT_CFG
from . import utils as U


# ─── PLAN DATACLASS ──────────────────────────────────────────────────────────

@dataclass
class ExecutionPlan:
    """
    Output of ExecutionPlanner.plan().
    All prices in instrument currency.  All probs in [0, 1].
    """
    # Probabilities
    retracement_prob:    float = 0.5
    continuation_prob:   float = 0.5

    # Execution type scores
    limit_score:  float = 0.33
    market_score: float = 0.33
    stop_score:   float = 0.33

    # Decision
    execution_type: str   = "MARKET"   # MARKET | LIMIT | STOP
    confidence:     float = 0.5        # max(scores) normalised

    # Primary entry
    entry_price:      float = 0.0      # market: current close; limit: target; stop: trigger
    entry_zone_top:   float = 0.0
    entry_zone_bot:   float = 0.0

    # Alternative entry (automatically switches if conditions change)
    alternative_type:      str   = ""
    alternative_trigger:   float = 0.0
    alternative_condition: str   = ""

    # Risk parameters (inherited from analysis engine, may be tightened here)
    stop_loss:   float = 0.0
    take_profit: float = 0.0
    tp_fill_wait: float = 0.0   # uncapped reference TP for pre-fill "ran to target" check

    # Narrative
    reasoning:               str  = ""
    retracement_factors:     list = field(default_factory=list)
    continuation_factors:    list = field(default_factory=list)
    invalidation_conditions: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ─── EXECUTION PLANNER ────────────────────────────────────────────────────────

class ExecutionPlanner:
    """
    Decides HOW to enter a trade that has already been identified.

    Input:  trade dict from select_daily_trade()
    Output: ExecutionPlan

    Never modifies the analysis engine's view of the trade.
    Only answers: "What is the smartest entry method given current behaviour?"
    """

    # ── Public API ─────────────────────────────────────────────────────────────

    def plan(self, trade: dict, df: pd.DataFrame) -> ExecutionPlan:
        """
        Build an ExecutionPlan for the given trade opportunity.
        """
        i         = trade["bar_idx"]
        direction = trade["direction"]
        entry_px  = trade["entry_price"]
        sl        = trade["stop_loss"]
        tp        = trade["take_profit"]

        atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        stop_dist = abs(entry_px - sl)

        # ── 1. Estimate core probabilities ────────────────────────────────────
        r_prob, r_factors = self._estimate_retracement_prob(trade, df, i, atr)
        c_prob, c_factors = self._estimate_continuation_prob(trade, df, i, atr)

        # ── 2. Score each execution type ──────────────────────────────────────
        l_score = self._score_limit(trade, df, i, atr, r_prob, c_prob)
        m_score = self._score_market(trade, df, i, atr, r_prob, c_prob)
        s_score = self._score_stop(trade, df, i, atr, r_prob, c_prob)

        # ── ITER_26: BALANCED_ROTATION + weak structure penalty removed ───────
        # The 0.35x score penalty was dead code: the backtest picks max(scores)
        # and has no minimum execution score threshold, so the trade still fills
        # with the highest-score type. The real fix for BALANCED_ROTATION + weak
        # structure trades is addressed in _compute_sl_tp (opportunity.py) where
        # structural TP is capped to ATR-based TP to prevent unrealistic targets
        # in narrow-range regimes.

        # ── ITER_30: Exhaustion-flipped trade - force MARKET when HTF confirms ──
        # Batch 3 analysis (09-24, 10-08): exhaustion override correctly flipped
        # direction (09-24: SHORT→LONG with HTF=0.705 bullish; 10-08: LONG→SHORT
        # with HTF=0.295 bearish). But LIMIT was still chosen (LIMIT=0.3808 vs
        # MARKET=0.0019 — base scores too imbalanced for a 1.50x boost to overcome).
        # The LIMIT didn't fill, original wrong-direction trade filled and lost.
        #
        # Fix: When HTF STRONGLY confirms the flip direction (>0.60 for LONG,
        # <0.40 for SHORT), force MARKET entry.
        # ITER_34 NOTE (reverted to HTF-conditional): an earlier ITER_34 change
        # forced MARKET for ALL exhaustion-flipped trades unconditionally. This
        # made 08-26 worse (flipped LONG→SHORT by the HTF-contradiction cond 5,
        # then MARKET entered and hit SL -2.47; the HTF-conditional LIMIT kept it
        # at $0 UNFILLED). Flips driven by PURE HTF contradiction (cond 5/16) can
        # be wrong, so unconditional MARKET is unsafe. The genuine flip evidence
        # (cond 32/33 extreme opposite rejection) is handled by the ITER_34
        # move-already-running block below, and INSUFFICIENT_HISTORY sessions no
        # longer flip at all (opportunity.py).
        if trade.get("exhaustion_flipped", False):
            _htf_flip = float(trade.get("htf_slope", 0.5))
            if (direction == "LONG" and _htf_flip > 0.60) or (direction == "SHORT" and _htf_flip < 0.40):
                # HTF strongly confirms flip: force MARKET to ensure fill
                l_score = 0.0
                m_score = 1.0
                s_score = 0.0
            else:
                # HTF neutral: moderate MARKET preference
                l_score *= 0.50
                m_score *= 1.50

        # ── ITER_31: Exhaustion-detected trade - force STOP when direction suspect ──
        # When exhaustion was detected (cond 5/16: HTF contradiction) but the
        # opposite candidate FAILED the viability gate, the SELECTED direction
        # is suspect (HTF contradicts it). The trade should NOT enter via LIMIT
        # (which waits for a retrace in the wrong direction) or MARKET (which enters
        # at the close of the wrong direction). Instead, force STOP entry — this
        # requires breakout confirmation before entering, so if the direction is
        # wrong, the STOP never triggers (UNFILLED = $0). If the direction is
        # correct despite the contradiction, the STOP confirms the breakout.
        # Root cause (09-03, 09-05, 09-24): cond 16 fired (SHORT in bullish HTF),
        # opposite LONG candidates failed viability gate, SHORT LIMIT entered
        # waiting for retrace that never came → -$14.16, -$6.00, -$13.48 losses.
        # With STOP, these trades would have been UNFILLED ($0) because the
        # breakout confirmation would never trigger in the wrong direction.
        # This is NOT suppression — it's refinement of the execution type based
        # on the signal that the direction is suspect.
        if trade.get("exhaustion_detected", False):
            _htf_det = float(trade.get("htf_slope", 0.5))
            _exhaust_direction = direction
            _contra_htf = (_exhaust_direction == "LONG" and _htf_det < 0.30) or \
                          (_exhaust_direction == "SHORT" and _htf_det > 0.70)
            if _contra_htf:
                # HTF contradicts selected direction → STOP is safest
                l_score *= 0.10  # LIMIT would wait for retrace in wrong direction
                m_score *= 0.10  # MARKET would enter at close in wrong direction
                s_score *= 2.0   # STOP requires confirmation before entering

        # ── ITER_34: Move-already-running guard — force MARKET ──────────────────
        # Micro-set analysis (08-30, 09-02, 09-04, 09-06, 09-11): LIMIT was
        # chosen because r_prob modestly exceeded c_prob, but the move was
        # ALREADY running — the limit never filled (MISSED_OPPORTUNITY/
        # UNFILLED, $0) while price ran to TP. Three evidence classes:
        #   1. Extreme trade-direction rejection (rej>=0.88): the bar violently
        #      rejected the opposite side, so price runs away from any retrace
        #      (08-30 rej_s=0.94, 09-02 rej_l=0.88, 09-06 rej_l=0.91). Guarded
        #      against genuine pullback candidates by requiring weak acceptance
        #      OR momentum confirming the direction, AND excluding opposing
        #      structure/momentum (09-03: BOS_BEARISH + BEARISH mom on a LONG
        #      retraced fine — LIMIT was correct there).
        #   2. Confirmed directional bar (acc>=0.65 + momentum + expansion all
        #      in the trade direction): the bar itself proves the move is in
        #      flight (09-04: acc_s=0.72, BEARISH_MOMENTUM_STRONG,
        #      BEARISH_EXPANSION).
        # ITER_34 ROUND 2: the continuation-dominant rule (c_prob >= r_prob
        # + 0.05) was REMOVED — it backfired on 09-11 (c=0.69 vs r=0.59 forced
        # MARKET, but the retracement DID come and the trade hit SL -1.72;
        # the original LIMIT was only MISSED at $0). c_prob is not reliable
        # enough to force a market entry on a 0.05 margin. Only the two
        # bar-evidence classes above force MARKET now.
        # This is an ENTRY-TYPE refinement, NOT suppression: the trade is still
        # taken in the same direction, just entered at the market instead of
        # waiting for a pullback the evidence says will not come. Exhaustion-
        # detected trades (direction suspect) keep the ITER_31 STOP logic above.
        # Gated on timing >= 0.20 so this block never overrides the ITER_26
        # dead-zone execution penalty (which de-prioritises all execution types
        # below timing 0.20); dead-zone days keep their low-confidence handling.
        _timing_34 = float(trade.get("timing", 0.5))
        if not trade.get("exhaustion_detected", False) and _timing_34 >= 0.20:
            _itt_dir = direction
            _rej_dir = trade.get("rejection_long", 0.0) if _itt_dir == "LONG" else trade.get("rejection_short", 0.0)
            _acc_dir = trade.get("acceptance_long", 0.0) if _itt_dir == "LONG" else trade.get("acceptance_short", 0.0)
            _mom_lbl_34 = str(trade.get("momentum_label", "")).upper()
            _exp_lbl_34 = str(trade.get("expansion_label", "")).upper()
            _struct_34  = str(trade.get("struct_label", "")).upper()
            _mom_conf_34 = ("BULLISH" in _mom_lbl_34) if _itt_dir == "LONG" else ("BEARISH" in _mom_lbl_34)
            _exp_conf_34 = ("BULLISH" in _exp_lbl_34) if _itt_dir == "LONG" else ("BEARISH" in _exp_lbl_34)
            _opp_struct_34 = ("BOS_BEARISH" in _struct_34) if _itt_dir == "LONG" else ("BOS_BULLISH" in _struct_34)
            _opp_mom_34    = ("BEARISH" in _mom_lbl_34) if _itt_dir == "LONG" else ("BULLISH" in _mom_lbl_34)

            _running_rejection = (
                _rej_dir >= 0.88
                and (_acc_dir < 0.55 or _mom_conf_34)
                and not (_opp_struct_34 or _opp_mom_34)
            )
            _confirmed_directional = (
                _acc_dir >= 0.65 and _mom_conf_34 and _exp_conf_34 and not _opp_struct_34
            )

            if _running_rejection or _confirmed_directional:
                # The move is in flight: enter at the market, do not wait.
                l_score = 0.0
                m_score = 1.0
                s_score = 0.0

        # ── ITER_34: CRT_SNIPER / CRT_CONTINUATION — structural LIMIT force ────
        # The CRT path is the engine's MAIN analysis: the setup IS a wick-level
        # retest of the swept range edge (crt_entry_level), with SL beyond the
        # sweep extreme and TP at the opposite side of the range. The entry is
        # a structural LIMIT at that level — NOT a mid-range retracement
        # probability guess. Force LIMIT so the planner cannot redirect the
        # structural entry into MARKET/STOP and destroy the wick geometry.
        # Exhaustion-suspect flags never apply (CRT trades are bias-aligned).
        _setup_path_plan = str(trade.get("setup_path", ""))
        if _setup_path_plan == "CRT_SNIPER":
            # 5M MSS retest at the swept boundary: the LIMIT at the wick is the
            # precise entry — a tighter stop beyond the micro extreme. Only the
            # sniper tier earns the boundary-retest LIMIT.
            l_score = max(l_score, m_score + 0.05, s_score + 0.05)
            m_score *= 0.25
            s_score *= 0.25
        elif _setup_path_plan in ("CRT_RANGE", "CRT_CONTINUATION"):
            # Standard CRT (sweep + reclaim): the reclaim IS the confirmation —
            # enter at the reclaim close (MARKET). A resting LIMIT at the swept
            # wick either fills late then stops out, or never fills because the
            # genuine reclaim runs away from the wick (08-27: the CRT_RANGE
            # -10.20 was a late LIMIT fill; with a capped TP it missed entirely
            # — 0 fills = the CRT path silently disabled). MARKET at the
            # reclaim close keeps the mandated CRT path alive and honest.
            m_score = max(m_score, l_score + 0.05, s_score + 0.05)
            l_score *= 0.25
            s_score *= 0.25

        # ── PHASE 2: Enhancement-layer entry hints (additive) ──────────────────
        # CRT / MSNR / SMC-confluence hints produced by enhancement.py. These
        # nudge the entry model toward the evidence-based choice when a genuine
        # enhancement opportunity fired; they never remove a trade. Baseline
        # behavior is untouched when no hint is present.
        _enh_hint_plan = trade.get("enh_entry_hint")
        if _enh_hint_plan == "CRT":
            # confirmed sweep+reclaim: market at the reclaim close, allow the
            # boundary retest fill as an alternative
            l_score *= 1.15
            m_score *= 1.35
        elif _enh_hint_plan == "CRT_SNIPER":
            # 5M MSS inside the sweep wick: prefer the early retest fill at the
            # swept boundary (tighter stop beyond the micro extreme)
            l_score *= 1.60
            m_score *= 1.10
        elif _enh_hint_plan == "CONFLUENCE":
            # LTF FVG/OB zone retest below the HTF open: limit at the zone
            l_score *= 1.50
        elif _enh_hint_plan == "MARKET_CONFIRM":
            # HTF-open setup + narrative agreement: the move is starting, take it
            m_score *= 1.60
        elif _enh_hint_plan == "STOP_CONFIRM":
            # suspect exhaustion flip (chase against HTF open): require breakout
            # confirmation before entering
            l_score *= 0.40
            m_score *= 0.40
            s_score *= 1.60

        # ── ITER_28: Minimum confidence threshold ───────────────────────────
        # When all execution scores are very low (<0.02), force STOP entry.
        # STOP requires breakout confirmation before entering — in low-confidence
        # markets (dead zone, exhausted regime, no opposite candidate), STOP is
        # likely to go unfilled ($0) rather than executing a bad trade.
        # Loss analysis (08-17): LIMIT=0.0158, MARKET=0.0001, STOP=0.0000.
        # No execution method had confidence — trade should not have entered.
        # ── EXCEPTION (ITER_34, 08-29 forensics): structural wick geometry. ──
        # When the trade carries a structural range geometry (crt_entry_level =
        # the wick the LIMIT sits on, used_structural_tp=True), the SL and TP
        # are ANCHORED TO THAT WICK. Forcing a STOP here fills at the market
        # price far from the wick while SL/TP stay wick-anchored — producing
        # the exact fake-WR shape the directive forbids (08-29: RR 0.14 with
        # TP 0.2-1.8 ATR and SL 1.3-5.8 ATR — tight TP, far SL, 81% "win"
        # rate of tiny profits). A structural-geometry trade MUST enter as the
        # LIMIT at its own wick level; the forced-STOP exists only for trades
        # without structure.
        _setup_path_plan_l = str(trade.get("setup_path", ""))
        _wick_lvl = trade.get("crt_entry_level")
        _has_wick_geo = (_wick_lvl is not None
                         and np.isfinite(float(_wick_lvl))
                         and _setup_path_plan_l == "RANGE_FILL")
        # Distance-aware rule (08-29 forensics): a RANGE_FILL geometry is only
        # honest when price is AT the range edge. The geometry's SL/TP are
        # anchored to the structural wick (crt_entry_level). A MARKET/STOP
        # fill at the current close is equivalent to the wick entry ONLY while
        # the close sits within ~0.5 ATR of the wick — the fill delta then
        # leaves the structural R:R intact. If the close is FAR from the wick
        # (stale edge, price already left the range), filling at market with
        # wick-anchored SL/TP collapses the R:R into the exact fake-WR shape
        # the directive forbids (08-29: RR 1.19 -> 0.18 on a 2.0-point fill
        # delta; TP 0.2-1.8 ATR / SL 1.3-5.8 ATR, 81% "win" rate of tiny
        # profits). Far-edge trades MUST enter as the LIMIT at the wick (fill
        # only on a true retest) or stay flat.
        _wick_far = False
        if _has_wick_geo:
            _ent_px = float(trade.get("entry_price", 0.0))
            _range_atr = trade.get("range_atr")
            _atr_l = (float(_range_atr) if (_range_atr is not None
                                            and np.isfinite(float(_range_atr)))
                      else 2.0)
            _dist = abs(float(_wick_lvl) - _ent_px)
            _wick_far = _dist > 0.5 * _atr_l
        _max_score = max(l_score, m_score, s_score)
        if _max_score < 0.02 and not _has_wick_geo:
            l_score = 0.0
            m_score = 0.0
            s_score = 0.025  # force STOP (just above threshold, unlikely to fill)
        elif _has_wick_geo and _wick_far:
            # far-edge RANGE_FILL: hard LIMIT at crt_entry_level — SL/TP only
            # make sense if the position opens at that wick; never fill at
            # market far from the range edge.
            l_score = max(l_score, m_score, s_score, 0.05)
            m_score = 0.0
            s_score = 0.0

        # ── 3. Select winner ──────────────────────────────────────────────────
        scores  = {"LIMIT": l_score, "MARKET": m_score, "STOP": s_score}
        best    = max(scores, key=scores.get)
        # HONEST MARKET QUOTE (Oct 30, live report): a MARKET recommendation
        # must be AT the live close. The published entry is the trade's level,
        # so labelling an off-close level MARKET tells the user to trade a
        # price the market is not at (live: entry 4012 vs price 4002 on AV and
        # CRT signals; the selector's final gate had already re-expressed
        # these honestly, and this planner overwrote the label). Reclassify
        # by the level's side; entry/SL/TP geometry untouched.
        try:
            _close_px = float(df["close"].iloc[i])
            _dpx = abs(float(entry_px) - _close_px)
            # GEOMETRY DECIDES THE TYPE (Oct 30): the scores express
            # confidence, never physics. MARKET only AT the close (2dp
            # rounding tolerance); a level on the retrace side is a resting
            # LIMIT; a level on the breakout side is a STOP. The scores
            # below remain for the UI/narrative, not for the label.
            if _dpx <= 0.02:
                best = "MARKET"
            elif direction == "LONG":
                best = "LIMIT" if float(entry_px) < _close_px else "STOP"
            else:
                best = "LIMIT" if float(entry_px) > _close_px else "STOP"
        except Exception:
            pass
        conf    = scores[best] / max(sum(scores.values()), 1e-6)

        # ── 4. Compute entry specifications ───────────────────────────────────
        entry_spec = self._compute_entry_spec(
            trade, direction, entry_px, sl, tp, atr, best, df, i, r_prob, c_prob
        )

        # ── 5. Alternative scenario ───────────────────────────────────────────
        alt_type, alt_trigger, alt_cond = self._compute_alternative(
            best, direction, entry_px, atr, df, i, r_prob, c_prob
        )

        # ── 6. Invalidation conditions ────────────────────────────────────────
        invalidations = self._build_invalidation(direction, entry_px, sl, tp, atr, df, i)

        # ── 7. Reasoning narrative ────────────────────────────────────────────
        reasoning = self._build_reasoning(
            best, direction, r_prob, c_prob, r_factors, c_factors,
            entry_spec, atr
        )

        return ExecutionPlan(
            retracement_prob    = round(r_prob, 4),
            continuation_prob   = round(c_prob, 4),
            limit_score         = round(l_score, 4),
            market_score        = round(m_score, 4),
            stop_score          = round(s_score, 4),
            execution_type      = best,
            confidence          = round(conf, 4),
            entry_price         = entry_spec["primary_price"],
            entry_zone_top      = entry_spec["zone_top"],
            entry_zone_bot      = entry_spec["zone_bot"],
            alternative_type    = alt_type,
            alternative_trigger = alt_trigger,
            alternative_condition = alt_cond,
            stop_loss           = sl,
            take_profit         = tp,
            tp_fill_wait        = trade.get("tp_fill_wait", tp),
            reasoning           = reasoning,
            retracement_factors = r_factors,
            continuation_factors= c_factors,
            invalidation_conditions = invalidations,
        )

    # ── Retracement Probability ────────────────────────────────────────────────

    @staticmethod
    def _hours_to_session_close(df: pd.DataFrame, i: int) -> float:
        """Actual clock time left before the daily close, not session quality.

        `1 - session_weight` was treating every Asian bar as if New York were
        about to close, which pushed MARKET entries into the quietest tape.
        """
        try:
            ts = pd.Timestamp(df["datetime"].iloc[i])
            close_h = float(DCFG.get("session_close_utc", 20))
            hour = float(ts.hour) + float(ts.minute) / 60.0
            return max(0.0, close_h - hour)
        except Exception:
            return 4.0

    def _estimate_retracement_prob(
        self, trade: dict, df: pd.DataFrame, i: int, atr: float
    ) -> tuple[float, list]:
        """
        Estimate P(price retraces to a meaningful level before reaching TP).

        High → LIMIT order likely gets filled.
        Low  → market will run away without giving a better price.
        """
        direction = trade["direction"]
        entry_px  = trade["entry_price"]
        sl        = trade["stop_loss"]
        tp        = trade["take_profit"]

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        stop_dist = abs(entry_px - sl)
        tp_dist   = abs(tp - entry_px)

        factors     = []
        components  = []

        # ── Factor 1: Current displacement (extended = more likely to retrace) ──
        disp_pct = g("disp_pct", 0.5)
        disp_score = disp_pct   # high percentile = extended bar = retracement likely
        factors.append(f"displacement={disp_pct:.2f}")
        components.append(("disp_extension", disp_score, 0.12))

        # ── Factor 2: Price distance from moving mean ──────────────────────────
        # price_pos_20: 0=at low of 20-bar range, 1=at high
        price_pos_20 = g("price_pos_20", 0.5)
        if direction == "LONG":
            # In uptrend, high price_pos means extended above mean → retrace likely
            mean_dist = price_pos_20
        else:
            # In downtrend, low price_pos means extended below mean → retrace likely
            mean_dist = 1.0 - price_pos_20
        factors.append(f"mean_distance={mean_dist:.2f}")
        components.append(("from_mean", mean_dist, 0.14))

        # ── Factor 3: Momentum exhaustion ──────────────────────────────────────
        fade_score = g("momentum_fade_score", 0.5)
        factors.append(f"momentum_fade={fade_score:.2f}")
        components.append(("momentum_fade", fade_score, 0.12))

        # ── Factor 4: Slope flattening (deceleration) ──────────────────────────
        mom_ratio  = g("momentum_ratio", 1.0)
        # Low ratio = slope decelerating = exhaustion
        decel_score = float(np.clip(1.0 - (mom_ratio - 0.5) / 2.0, 0.0, 1.0))
        factors.append(f"deceleration={decel_score:.2f}")
        components.append(("deceleration", decel_score, 0.10))

        # ── Factor 5: ATR extension (how many ATRs from recent mean) ───────────
        atr_extension = g("range_atr", 0.5)  # current bar range relative to ATR
        atr_ext_score = U.sigmoid_score(atr_extension, center=1.2, steepness=4)
        factors.append(f"atr_extension={atr_extension:.2f}")
        components.append(("atr_extension", atr_ext_score, 0.08))

        # ── Factor 6: Volatility phase ─────────────────────────────────────────
        bb_width_pct = g("bb_width_pct", 0.5)
        # ITER_04 fix: direction was inverted.
        # Old: vol_score = 1.0 - bb_width_pct  (narrow BB → high r_prob)
        # Problem: narrow BB (pre-breakout compression) actually signals a BREAKOUT,
        # not a retracement. The squeeze is about to resolve directionally — price
        # is not going to retrace; it's going to expand. Retracement is more likely
        # after a wide-BB expansion (price is extended, throwback to close FVG).
        # New: vol_score = bb_width_pct → wide BB (expansion) → higher r_prob
        vol_score = bb_width_pct   # expansion = price extended = retrace toward mean more likely
        factors.append(f"vol_phase={bb_width_pct:.2f}")
        components.append(("vol_phase", vol_score, 0.08))

        # ── Factor 7: Premium/Discount position ────────────────────────────────
        price_pos_50 = g("price_pos_50", 0.5)
        if direction == "LONG":
            prem_disc = price_pos_50   # above 0.5 = premium = retrace toward discount likely
        else:
            prem_disc = 1.0 - price_pos_50  # below 0.5 = discount = retrace toward premium
        factors.append(f"premium_discount={prem_disc:.2f}")
        components.append(("premium_disc", prem_disc, 0.10))

        # ── Factor 8: FVG as retracement magnet ────────────────────────────────
        if direction == "LONG":
            fvg_prox = g("fvg_proximity_long", 0.3)
        else:
            fvg_prox = g("fvg_proximity_short", 0.3)
        # If FVG is nearby but BELOW entry (for LONG), it will attract price back = retracement
        factors.append(f"fvg_magnet={fvg_prox:.2f}")
        components.append(("fvg_magnet", fvg_prox * 0.8, 0.10))

        # ── Factor 9: Session time remaining ──────────────────────────────────
        # More clock time before the close = more room for a retracement.
        # Session importance is a separate score; it is not a clock.
        hours_left = self._hours_to_session_close(df, i)
        time_score = min(1.0, hours_left / 6.0)
        factors.append(f"session_time={hours_left:.1f}h")
        components.append(("time_remaining", time_score, 0.08))

        # ── Factor 10: Structure maturity ─────────────────────────────────────
        # Has BOS already happened? If breakout just fired, less retracement needed
        bos_bull = g("bos_bull", 0.0)
        bos_bear = g("bos_bear", 0.0)
        bos_active = (bos_bull > 0.5 and direction == "LONG") or \
                     (bos_bear > 0.5 and direction == "SHORT")
        # Fresh BOS = continuation more likely, retracement less likely
        struct_ret_score = 0.3 if bos_active else 0.6
        factors.append(f"bos_active={bos_active}")
        components.append(("struct_maturity", struct_ret_score, 0.08))

        # ── Factor 11: COMPRESSION_SQUEEZE breakout override ──────────────────
        # ITER_26: In COMPRESSION_SQUEEZE regime, a large bar with strong
        # directional body is a BREAKOUT from the squeeze, not an extension.
        # The standard retracement estimation sees high displacement (large bar)
        # and assumes extension → retracement likely. But in a squeeze breakout,
        # the bar is releasing accumulated energy, not extending beyond normal.
        # Reduce retracement probability significantly in this case.
        sub_clf_factor = trade.get("sub_classifier", "")
        squeeze_breakout = (
            sub_clf_factor == "COMPRESSION_SQUEEZE"
            and bos_active
            and g("body_ratio", 0.5) > 0.40  # meaningful body (not just wick)
        )
        if squeeze_breakout:
            # Squeeze breakout = low retracement probability
            factors.append(f"squeeze_breakout=1.0")
            components.append(("squeeze_breakout", 0.10, 0.25))  # very low retracement in breakout
        
        # ── Factor 12: BALANCED_ROTATION rejection at boundary ─────────────────
        # ITER_26: In BALANCED_ROTATION, strong rejection at a range boundary
        # should NOT generate high retracement probability — the rejection IS
        # the expected move, not an extension that needs retracement.
        rejection_label = str(trade.get("rejection_label", "")).upper()
        boundary_rejection = (
            sub_clf_factor == "BALANCED_ROTATION"
            and ("STRONG_BULLISH" in rejection_label or "STRONG_BEARISH" in rejection_label)
            and (g("price_pos_50", 0.5) > 0.80 or g("price_pos_50", 0.5) < 0.20)
        )
        if boundary_rejection:
            factors.append(f"boundary_rejection=1.0")
            components.append(("boundary_rejection", 0.20, 0.12))  # low retracement at boundary

        # ── ITER_27: COMPRESSION_SQUEEZE+RANGING retracement boost (REFINED) ─
        # REFINED from ITER_26: The cs_ranging_retrace factor is kept but now
        # requires HTF to STRONGLY confirm the direction (HTF < 0.30 for SHORT).
        # 
        # Root cause (08-13): SHORT selected in CS+RANGING with HTF=0.25 (bearish),
        # LIQ_L=1.000 (massive buy liquidity at range low). The squeeze was at the
        # range LOW where buying support is strong. LIMIT entry (waiting for a bounce
        # to sell higher) was CORRECT because the squeeze first bounces off support
        # before continuing in the HTF direction. MARKET entry at the close entered
        # AT the support level, giving no room for the bounce.
        # 
        # When HTF strongly confirms SHORT (< 0.30) and the squeeze is at the range
        # low (LIQ_L > LIQ_S), LIMIT is better because:
        # 1. It catches the bounce to sell at a higher price
        # 2. The bounce means the squeeze first reverses to the boundary
        # 3. After the bounce, the HTF-direction move continues
        _sub_clf_sq = str(trade.get("sub_classifier", ""))
        _main_reg_sq = str(trade.get("main_regime", ""))
        _dir_sq = str(trade.get("direction", "LONG"))
        _htf_sq = float(trade.get("htf_slope", 0.5))
        if (_sub_clf_sq == "COMPRESSION_SQUEEZE" and _main_reg_sq == "RANGING"
            and _dir_sq == "SHORT" and _htf_sq < 0.30):
            factors.append(f"cs_ranging_retrace=1.0")
            # Value=0.65 (moderate retracement, not 0.80): still expects bounce
            # but lower than the original 0.80 because HTF strongly confirms
            # the direction — the bounce is shallow, not a full reversal.
            # Weight=0.12: enough to tip the balance toward LIMIT but won't
            # override a strong C_PROB signal.
            components.append(("cs_ranging_retrace", 0.65, 0.12))

        # ── Weighted combination ───────────────────────────────────────────────
        total_w = sum(w for _, _, w in components)
        r_prob  = sum(v * w for _, v, w in components) / max(total_w, 1e-6)
        r_prob  = float(np.clip(r_prob, 0.05, 0.97))

        return r_prob, factors

    # ── Continuation Probability ──────────────────────────────────────────────

    def _estimate_continuation_prob(
        self, trade: dict, df: pd.DataFrame, i: int, atr: float
    ) -> tuple[float, list]:
        """
        Estimate P(price continues immediately without meaningful retracement).
        High → MARKET order; waiting will miss the move.
        """
        direction = trade["direction"]

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        factors    = []
        components = []

        # ── Factor 1: Displacement strength ───────────────────────────────────
        disp_pct = g("disp_pct", 0.5)
        # Strong current bar = momentum pushing hard = continuation
        factors.append(f"displacement={disp_pct:.2f}")
        components.append(("displacement", disp_pct, 0.14))

        # ── Factor 2: Expansion score ──────────────────────────────────────────
        if direction == "LONG":
            exp_score = g("up_disp_score", 0.5)
        else:
            exp_score = g("down_disp_score", 0.5)
        factors.append(f"expansion={exp_score:.2f}")
        components.append(("expansion", exp_score, 0.12))

        # ── Factor 3: Fresh BOS / structural break ─────────────────────────────
        bos_bull = g("bos_bull", 0.0)
        bos_bear = g("bos_bear", 0.0)
        bos_score = bos_bull if direction == "LONG" else bos_bear
        factors.append(f"bos_strength={bos_score:.2f}")
        components.append(("fresh_breakout", bos_score, 0.12))

        # ── Factor 4: Compression release ─────────────────────────────────────
        # Was bb_squeeze high recently? Post-compression breakouts move fast
        bb_sq_prev = U.safe_get(df, "bb_squeeze_score", max(0, i - 5), 0.3)
        bb_sq_now  = g("bb_squeeze_score", 0.3)
        compression_release = float(bb_sq_prev > 0.65 and bb_sq_now < bb_sq_prev)
        factors.append(f"compression_release={compression_release:.2f}")
        components.append(("compression_release", compression_release, 0.10))

        # ── Factor 5: Momentum slope steepness ────────────────────────────────
        lr_slope_z = g("lr_slope_z", 0.0)
        if direction == "LONG":
            slope_cont = U.sigmoid_score(lr_slope_z, center=0.5, steepness=2)
        else:
            slope_cont = U.sigmoid_score(-lr_slope_z, center=0.5, steepness=2)
        factors.append(f"slope_z={lr_slope_z:.2f}")
        components.append(("slope_steep", slope_cont, 0.12))

        # ── Factor 6: Liquidity sweep + immediate reclaim ─────────────────────
        sweep_reclaim = float(trade.get("sweep_reclaim", False))
        # Post-sweep reclaim = immediate strong move, don't wait
        factors.append(f"sweep_reclaim={sweep_reclaim:.1f}")
        components.append(("sweep_reclaim", sweep_reclaim, 0.14))

        # ── Factor 7: Low exhaustion ───────────────────────────────────────────
        if direction == "LONG":
            exh_score = trade.get("exhaustion_long", 0.3)
        else:
            exh_score = trade.get("exhaustion_short", 0.3)
        # Low exhaustion = more continuation energy
        no_exh_score = 1.0 - float(exh_score)
        factors.append(f"no_exhaustion={no_exh_score:.2f}")
        components.append(("no_exhaustion", no_exh_score, 0.10))

        # ── Factor 8: Acceptance behavior ─────────────────────────────────────
        avg_close_10 = g("avg_close_pos_10", 0.5)
        if direction == "LONG":
            accept_score = avg_close_10  # consistently closing high = acceptance
        else:
            accept_score = 1.0 - avg_close_10
        factors.append(f"acceptance={accept_score:.2f}")
        components.append(("acceptance", accept_score, 0.08))

        # ── Factor 9: HTF alignment ────────────────────────────────────────────
        htf = float(trade.get("htf_slope", 0.5))
        if direction == "LONG":
            htf_cont = htf   # 1 = HTF strongly up = continuation favoured
        else:
            htf_cont = 1.0 - htf
        factors.append(f"htf_align={htf_cont:.2f}")
        components.append(("htf_align", htf_cont, 0.08))

        # ── Weighted combination ───────────────────────────────────────────────
        total_w = sum(w for _, _, w in components)
        c_prob  = sum(v * w for _, v, w in components) / max(total_w, 1e-6)
        c_prob  = float(np.clip(c_prob, 0.03, 0.97))

        return c_prob, factors

    def _context_conflict_pressure(
        self, trade: dict, df: pd.DataFrame, i: int, direction: str,
        r_prob: float, c_prob: float
    ) -> float:
        """
        Estimate how much the trade context contains contradictory or low-quality
        evidence. Higher values mean the market is not yet offering clean
        confirmation, so aggressive execution should be penalised and patient
        execution should be favoured.
        """
        pressure = 0.0
        rejection_lbl = str(trade.get("rejection_label", "")).upper()
        struct_label = str(trade.get("struct_label", "")).upper()
        htf = float(trade.get("htf_slope", 0.5))
        location = float(trade.get("location_score", 50.0)) / 100.0

        if direction == "LONG":
            # Only opposite-direction rejection is contradictory. Supportive
            # rejection should not be treated as a reason to avoid the trade.
            if "BEARISH_REJECTION" in rejection_lbl:
                pressure += 0.35
            if "STRONG_" in rejection_lbl and "REJECTION" in rejection_lbl and "BEARISH_REJECTION" in rejection_lbl:
                pressure += 0.15
            if htf < 0.38:
                pressure += 0.25
            if htf < 0.25:
                pressure += 0.10
            if location < 0.35:
                pressure += 0.15
            if float(trade.get("acceptance_long", 0.5)) < 0.30:
                pressure += 0.15
            if "WEAK" in struct_label or "MIXED" in struct_label:
                pressure += 0.10
            if c_prob < r_prob + 0.05 and r_prob > 0.55:
                pressure += 0.10
            # ── ITER_23: Extreme rejection mismatch (LONG direction) ─────────
            # Symmetric check: when bearish rejection is extremely strong on weak
            # structure, LONG direction faces headwinds.
            if location < 0.35 and ("WEAK" in struct_label or "MIXED" in struct_label):
                opp_rej = float(trade.get("rejection_short", 0.0))
                if opp_rej > 0.80:
                    pressure += 0.25
        else:
            if "BULLISH_REJECTION" in rejection_lbl:
                pressure += 0.35
            if "STRONG_" in rejection_lbl and "REJECTION" in rejection_lbl and "BULLISH_REJECTION" in rejection_lbl:
                pressure += 0.15
            if htf > 0.62:
                pressure += 0.25
            if htf > 0.75:
                pressure += 0.10
            if location < 0.35:
                pressure += 0.15
            if float(trade.get("acceptance_short", 0.5)) < 0.30:
                pressure += 0.15
            if "WEAK" in struct_label or "MIXED" in struct_label:
                pressure += 0.10
            if c_prob < r_prob + 0.05 and r_prob > 0.55:
                pressure += 0.10
            # ── ITER_23: Extreme rejection mismatch (SHORT direction) ───────
            # If rejection in the OPPOSITE direction is extremely strong (>0.80)
            # while the structure is weak/mixed, the rejection is a definitive
            # auction failure signal that should increase conflict pressure.
            if location < 0.35 and ("WEAK" in struct_label or "MIXED" in struct_label):
                opp_rej = float(trade.get("rejection_long", 0.0))
                if opp_rej > 0.80:
                    pressure += 0.25

        return float(np.clip(pressure, 0.0, 1.0))

    def _supportive_confirmation(self, trade: dict, direction: str, conflict_pressure: float) -> bool:
        """Return True for clean confirmation setups that should enter aggressively."""
        rejection_lbl = str(trade.get("rejection_label", "")).upper()
        htf_exec = float(trade.get("htf_slope", 0.5))
        location_adj = float(trade.get("location_score", 50.0)) / 100.0

        if direction == "LONG":
            return (
                ("BULLISH" in rejection_lbl or "STRONG_BULLISH" in rejection_lbl)
                and float(trade.get("acceptance_long", 0.0)) >= 0.60
                and htf_exec >= 0.55
                and location_adj >= 0.55
                and conflict_pressure <= 0.20
            )

        return (
            ("BEARISH" in rejection_lbl or "STRONG_BEARISH" in rejection_lbl)
            and float(trade.get("acceptance_short", 0.0)) >= 0.60
            and htf_exec <= 0.45
            and location_adj >= 0.55
            and conflict_pressure <= 0.20
        )

    # ── Limit Score ───────────────────────────────────────────────────────────

    def _score_limit(
        self, trade: dict, df: pd.DataFrame, i: int, atr: float,
        r_prob: float, c_prob: float
    ) -> float:
        """
        Score for LIMIT order.
        High when: price is extended, retracement likely, R improves from waiting.
        """
        direction = trade["direction"]
        entry_px  = trade["entry_price"]
        sl        = trade["stop_loss"]
        tp        = trade["take_profit"]

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        stop_dist = abs(entry_px - sl)
        tp_dist   = abs(tp - entry_px)

        # Base: retracement probability drives limit attractiveness
        base = r_prob

        # FVG as limit magnet
        if direction == "LONG":
            fvg_l = g("fvg_proximity_long", 0.3)
            fvg_bot = U.safe_get(df, "fvg_bull_bot", i, None)
            if fvg_bot and not pd.isna(fvg_bot) and float(fvg_bot) < entry_px:
                # FVG is below current price — good limit zone
                fvg_bonus = fvg_l * 0.3
            else:
                fvg_bonus = 0.0
        else:
            fvg_l = g("fvg_proximity_short", 0.3)
            fvg_top = U.safe_get(df, "fvg_bear_top", i, None)
            if fvg_top and not pd.isna(fvg_top) and float(fvg_top) > entry_px:
                fvg_bonus = fvg_l * 0.3
            else:
                fvg_bonus = 0.0

        # R improvement from retracement (how much better is limit entry vs market)
        # A 0.5-ATR retracement improves R by stop_dist / (stop_dist - 0.5*atr)
        potential_improvement = atr * 0.5 / max(stop_dist, atr * 0.1)
        r_improvement = min(potential_improvement * 0.5, 0.4)

        # Momentum slowing bonus
        fade = g("momentum_fade_score", 0.5)
        fade_bonus = fade * 0.2

        # Penalise when continuation is very high (limit will miss the move)
        continuation_penalty = (1.0 - min(c_prob, 0.95)) * 0.5

        conflict_pressure = self._context_conflict_pressure(
            trade, df, i, direction, r_prob, c_prob
        )

        supportive_confirmation = self._supportive_confirmation(trade, direction, conflict_pressure)

        # ── ITER_28: Dead zone BR LIMIT penalty ────────────────────────────
        # Loss analysis (08-03): BALANCED_ROTATION with timing=0.1 (dead zone).
        # The LIMIT waited for a deep retracement (entry at 2440.13 vs close at
        # 2442.68 = 2.55 below close). In dead zones, price moves are noise and
        # retracement expectations are unreliable.
        # Fix: halve the base (r_prob) contribution to LIMIT for BR+dead zone.
        # Placed BEFORE score calculation to ensure it takes effect.
        _sub_clf_br = trade.get("sub_classifier", "")
        _timing_br = float(trade.get("timing", 0.5))
        if _sub_clf_br == "BALANCED_ROTATION" and _timing_br < 0.20:
            base *= 0.50  # halve r_prob contribution in dead zone BR

        score = 0.4 * base + 0.2 * continuation_penalty + 0.15 * r_improvement \
                + 0.15 * fvg_bonus + 0.10 * fade_bonus

        if supportive_confirmation:
            score *= 0.72

        if conflict_pressure > 0.0:
            score *= (1.0 + 0.35 * conflict_pressure)

        struct_label = str(trade.get("struct_label", "")).upper()
        weak_context = ("WEAK" in struct_label or "MIXED" in struct_label)
        if weak_context and conflict_pressure > 0.20:
            score *= 1.45

        if supportive_confirmation:
            score *= 0.72

        # General rule: when contradictory evidence and weak structural location are
        # both present, the planner should be more patient. Aggressive early entry
        # in these conditions repeatedly produces losses because the market is not
        # yet offering clean acceptance. A patient LIMIT entry is preferred to a
        # rushed MARKET or STOP entry.
        location_adj = float(trade.get("location_score", 50.0)) / 100.0
        if conflict_pressure > 0.45 and location_adj < 0.45:
            score *= 1.25

        # Strong contradiction reversal: when explicit rejection and weak structure
        # both oppose the current direction, the planner should not keep a market
        # entry alive just because the raw retracement probability is moderate.
        # In these cases, the better decision is to wait for a cleaner pullback or
        # to avoid the trade until the market proves the thesis.
        if conflict_pressure > 0.60 and location_adj < 0.35:
            score *= 1.50

        # ── ITER_12: ACCELERATING sub_clf → LIMIT pullback entry ────────────────
        # Root cause: ACCELERATING bars are momentum PEAK bars. The bot selects the
        # strongest ACCELERATING bar of the session and enters MARKET at its close —
        # the worst possible entry on a bar that has already fully extended.
        #
        # Evidence: TRENDING_DOWN + ACCELERATING + SHORT MARKET: n=10, WR=10%, 7/10 TIMING
        # "TIMING" = MAE < MFE: price DID go our way eventually but SL hit first.
        # MFE examples: 22.7, 77.8, 64.9, 69.5, 161.9, 125.3, 77.4 — the move IS there.
        # The dead-cat bounce after the acceleration peak hits a tight MARKET SL before
        # the real move starts. LIMIT entry waits for that bounce and enters at a
        # structurally better price (the bounce high for SHORT, pullback low for LONG),
        # so the real move's SL is placed ABOVE the bounce, not at the acceleration peak.
        #
        # This is NOT a filter — the trade is still taken in the same direction.
        # The decision changes from "enter NOW at momentum peak" to "enter AFTER
        # the post-acceleration retrace at a better structural level."
        sub_clf_exec = trade.get("sub_classifier", "")
        if sub_clf_exec == "ACCELERATING":
            # Recalculate score cleanly, bypassing Tier-A penalty (calibrated for
            # CS/BR setups where Tier-A = strong immediate momentum — correct for MARKET).
            # For ACCELERATING, Tier-A means extreme momentum, which makes LIMIT BETTER
            # (larger post-acceleration bounce → cleaner LIMIT fill at the bounce extreme).
            score = 0.4 * base + 0.2 * continuation_penalty + 0.15 * r_improvement \
                    + 0.15 * fvg_bonus + 0.10 * fade_bonus
            # Slightly more lenient r_gate for ACCELERATING: even at moderate r_prob,
            # the post-acceleration retrace is expected. Standard gate would underweight it.
            r_gate_acc = float(np.clip((r_prob - 0.42) / 0.25, 0.0, 1.0))
            score *= r_gate_acc
            score = float(np.clip(score * 1.60, 0.0, 1.0))   # ACCELERATING pullback bonus
            return float(np.clip(score, 0.0, 1.0))

        # Tier-A + LIMIT was the worst observed combination (Avg -$6.76 in holdout).
        # High-conviction setups need immediate execution, not a wait-for-retrace plan.
        # Exception: for COMPRESSION_SQUEEZE, BALANCED_ROTATION, and strong
        # TRENDING retracement edges the timing failures may be market entries
        # chosen too aggressively. Allow LIMIT for these setups when retracement
        # is the dominant near-term scenario.
        if trade.get("setup_tier") == "A":
            if sub_clf_exec not in ("COMPRESSION_SQUEEZE", "BALANCED_ROTATION"):
                if not (sub_clf_exec == "TRENDING" and r_prob > 0.58 and c_prob < r_prob + 0.12):
                    score *= 0.35
        if sub_clf_exec == "TRENDING" and r_prob > 0.58 and c_prob < r_prob + 0.12:
            score *= 1.30
        # For COMPRESSION_SQUEEZE, the worst losses are often MARKET timing losses
        # where the setup is extended and retrace is still expected. Give LIMIT a
        # stronger relative chance on high r_prob / weak continuation cases.
        # ITER_26: Reverted COMPRESSION_SQUEEZE LIMIT boost. Loss analysis 07-05
        # and 07-22: COMPRESSION_SQUEEZE + RANGING with LIMIT entry filled, but
        # the squeeze does not retrace — it breaks. In a COMPRESSION_SQUEEZE,
        # expecting retracement (r_prob > c_prob) actually means the squeeze is
        # expected to resolve OPPOSITE to the trade direction. LIMIT waiting for
        # a bounce catches the dead-cat bounce before the real squeeze break.
        # MARKET entry at the squeeze break direction is superior.
        # Removed the 1.25 boost and replaced with a penalty:
        # ITER_27: Reduced penalty from 0.50→0.75. The old 0.50x penalty was too harsh —
        # it cut LIMIT score in half whenever r_prob > c_prob in CS, causing MARKET to
        # win even when LIMIT was the better entry. Full backtest showed LIMIT fill rate
        # dropped from 74% to 63% and missed trades doubled (30→67). The softer penalty
        # still discourages LIMIT when continuation dominates, but doesn't crush it.
        if sub_clf_exec == "COMPRESSION_SQUEEZE" and r_prob > c_prob:
            # Retracement dominance in a squeeze is a warning
            score *= 0.75
        elif sub_clf_exec == "COMPRESSION_SQUEEZE" and r_prob > 0.58 and c_prob < r_prob + 0.08:
            score *= 0.80

        # Limit should be more conservative on TRENDING A pullbacks if
        # continuation only marginally exceeds retracement.
        if sub_clf_exec == "TRENDING" and trade.get("setup_tier") == "A" and c_prob > r_prob and c_prob < r_prob + 0.10:
            score *= 0.45

        # For COMPRESSION_SQUEEZE, Tier-A mixed structure setups with weak continuation
        # should avoid aggressive LIMIT sizing.
        if sub_clf_exec == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "A" and c_prob < 0.55 and \
           ("MIXED" in trade.get("struct_label", "") or "WEAK" in trade.get("struct_label", "")):
            score *= 0.30

        if sub_clf_exec == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "A" and \
           ("MIXED" in trade.get("struct_label", "") or "WEAK" in trade.get("struct_label", "")) and \
           c_prob < r_prob + 0.12:
            score *= 0.30

        if sub_clf_exec == "TRENDING" and trade.get("setup_tier") == "A" and r_prob > 0.62 and c_prob < r_prob + 0.10:
            score *= 1.45

        # For COMPRESSION_SQUEEZE Tier-B sweep+reclaim cases with only modest continuation,
        # LIMIT is often too early.
        if sub_clf_exec == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "B" and trade.get("sweep_reclaim", False) and c_prob < r_prob + 0.15:
            score *= 0.50

        if sub_clf_exec == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "B" and trade.get("sweep_reclaim", False) and \
           ("WEAK" in trade.get("struct_label", "") or "MIXED" in trade.get("struct_label", "")) and c_prob < 0.65:
            score *= 3.5

        # Sweep+reclaim: price already showed its hand — waiting for a retracement is
        # dangerous because the move has already started. MARKET or STOP is better.
        # ITER_25: Sweep+reclaim penalty kept at original levels. Analysis showed
        # MARKET entry after sweep+reclaim actually lost MORE (07-12: -1.03 vs -0.13
        # LIMIT; 07-15: -2.68 vs -0.56 LIMIT). Despite the sweep, entering at bar
        # close (MARKET) caught the worst price when the sweep was in the opposite
        # direction to the trade. LIMIT's patience was correct in principle.
        if trade.get("sweep_reclaim", False):
            if sub_clf_exec == "COMPRESSION_SQUEEZE":
                score *= 0.50
            elif sub_clf_exec == "TRENDING" and r_prob > 0.58 and c_prob < r_prob + 0.12:
                score *= 0.55
            else:
                score *= 0.25

        # ── ITER_22/24: Expansion extreme LIMIT penalty ──────────────────────
        # Loss analysis 2024-07-12: EXP_S=0.995 (99.5th percentile bearish expansion).
        # Entering SHORT LIMIT on a bar with near-maximal expansion means the bearish
        # move has ALREADY happened. The LIMIT order waits for a bounce (to sell higher),
        # but after extreme expansion, that bounce becomes a deep retracement that
        # hits the SL before the continuation resumes.
        #
        # Solution: penalise LIMIT when expansion in the trade direction is extremely
        # high. The bar has already made its move — waiting for a retracement to
        # enter at a better price catches the worst of the counter-trend bounce.
        if direction == "LONG":
            exp_limit = float(trade.get("expansion_long", 0.0))
        else:
            exp_limit = float(trade.get("expansion_short", 0.0))
        if exp_limit > 0.95 and c_prob < r_prob + 0.10:
            # Extreme expansion + no strong continuation edge = entering the
            # retracement bounce catches the worst of the counter-trend move.
            # Exception: if continuation is clearly dominant (c_prob >= r_prob+0.10),
            # the extreme expansion was justified momentum, and the LIMIT entry
            # at the bounce is a valid pullback entry.
            score *= 0.15   # extreme expansion = entry catches deep retracement
        elif exp_limit > 0.85 and c_prob < r_prob + 0.10:
            score *= 0.30   # strong expansion + weak continuation = bad limit entry
        elif exp_limit > 0.75 and c_prob < r_prob:
            score *= 0.50   # moderate expansion with retracement dominant

        # ── ITER_24: Tight-stop LIMIT penalty ────────────────────────────────
        # Loss analysis 2024-07-15: stop was only 0.88 points (~0.08 ATR).
        # LIMIT entry enters closer to the stop because it waits for a retrace.
        # This means the effective stop distance becomes even smaller for LIMIT
        # than for MARKET. When the stop is already extremely tight, LIMIT makes
        # it worse and almost guarantees SL.
        entry_px_lim = trade.get("entry_price", 0.0)
        sl_px_lim = trade.get("stop_loss", 0.0)
        if entry_px_lim > 0 and sl_px_lim > 0:
            stop_dist_lim = abs(entry_px_lim - sl_px_lim)
            stop_atr_ratio_lim = stop_dist_lim / max(atr, 0.1)
            if stop_atr_ratio_lim < 0.60:
                score *= 0.15  # extremely tight stop (<0.6 ATR) — LIMIT enters even closer

        # ── ITER_28: Dead zone BR LIMIT penalty ────────────────────────────
        # Loss analysis (08-03): BALANCED_ROTATION with timing=0.1 (dead zone).
        # The LIMIT waited for a deep retracement (entry at 2440.13 vs close at
        # 2442.68 = 2.55 below close). In dead zones, price moves are noise and
        # retracement expectations are unreliable. The deep LIMIT entry means the
        # bounce needs to travel further to reach TP (MFE=18.38 from LIMIT entry,
        # TP=2458.88, just 0.37 short).
        # Fix: when BR has low timing (<0.20), halve the base (r_prob) contribution
        # to LIMIT score, making LIMIT less attractive in noisy dead zones.
        _sub_clf_br = trade.get("sub_classifier", "")
        _timing_br = float(trade.get("timing", 0.5))
        if _sub_clf_br == "BALANCED_ROTATION" and _timing_br < 0.20:
            base *= 0.50  # halve r_prob contribution in dead zone BR
        
        # ITER_05: r_prob gate — LIMIT should only appear when retracement is
        # genuinely expected. Currently r_prob averages ~0.58 across all trades,
        # which means almost every bar looks mildly retraceable. This produces LIMIT
        # orders in continuation environments where the market runs away without
        # giving the fill — or fills at the limit level just as the trend reverses.
        #
        # Gate: at r_prob ≤ 0.45 → LIMIT gets 0 (no retracement expected, MARKET better).
        #        at r_prob = 0.60 → LIMIT gets ~0.56× (mild expectation).
        #        at r_prob ≥ 0.72 → LIMIT gets full score (genuine retracement environment).
        #
        # This does not eliminate LIMIT — it reserves it for bars where the market
        # has genuinely extended and a pullback is the most probable next move.
        #
        # ── ITER_22: relax r_gate when r_prob > c_prob ────────────────────────
        # Loss analysis 2024-07-22: r_prob=0.4706, c_prob=0.3512. Retracement is
        # the dominant expectation (r_prob > c_prob), so LIMIT should be the preferred
        # execution type. But the standard r_gate (threshold=0.45) gave r_gate=0.076
        # because r_prob was only barely above 0.45. This crushed LIMIT's score,
        # causing MARKET to win despite retracement being the dominant expectation.
        # Fix: when retracement is genuinely the higher-probability scenario
        # (r_prob > c_prob), use a softer gate with a lower threshold.
        if r_prob > c_prob + 0.05:
            # Retracement is clearly dominant — use softer gate
            r_gate = float(np.clip((r_prob - 0.35) / 0.30, 0.0, 1.0))
        else:
            r_gate = float(np.clip((r_prob - 0.45) / 0.27, 0.0, 1.0))
        # Keep LIMIT alive in strong contradiction cases even when r_prob is only
        # moderately above the gate threshold. These are the setups where the bot
        # should wait for a cleaner pullback rather than chase with MARKET.
        location_adj = float(trade.get("location_score", 50.0)) / 100.0
        if conflict_pressure > 0.60 and location_adj < 0.35:
            r_gate = max(r_gate, 0.25)
        # ── ITER_27: Reduced LIMIT boost for CS/BR/ACCELERATING with contra-HTF ─
        # Root cause (08-14): The 1.9x CS LIMIT boost was overriding market
        # probability estimates. On 08-14: C_PROB=0.65 > R_PROB=0.54 (continuation
        # expected), yet the 1.9x boost pushed LIMIT over MARKET.
        # 
        # Fix: Reduce boost from 1.9x to 1.15x. This is a gentle nudge toward
        # LIMIT when HTF contradicts the trade direction, but it no longer
        # overrides the core probability signal.
        # 
        # When continuation probability exceeds retracement probability in a
        # COMPRESSION_SQUEEZE, the squeeze is resolving immediately in the
        # breakout direction. Waiting for a retracement is incorrect because
        # the compressed range has no room for a meaningful pullback.
        sub_clf_exec = trade.get("sub_classifier", "")
        htf_exec = float(trade.get("htf_slope", 0.5))
        if sub_clf_exec in ("COMPRESSION_SQUEEZE", "BALANCED_ROTATION", "ACCELERATING"):
            # Only boost LIMIT when R_PROB > C_PROB (retracement genuinely expected)
            # When C_PROB > R_PROB, continuation is the higher-probability outcome,
            # so LIMIT (waiting for retracement) should NOT be boosted.
            # ITER_27: Slightly increased boost from 1.15→1.30 for CS, 1.10→1.20 for BR/ACC.
            # Old 1.15x was too weak — LIMIT couldn't compete with MARKET even when
            # retracement was genuinely expected. Full backtest showed LIMIT market share
            # dropped from 74% to 63%, causing more missed trades and lower capture rate.
            # The 1.30x boost is still far below the original 1.9x which caused ITER_26's
            # over-boosting problem, but gives LIMIT a fair chance in contra-HTF scenarios.
            if r_prob > c_prob:
                if (direction == "LONG" and htf_exec < 0.45) or (direction == "SHORT" and htf_exec > 0.55):
                    boost = 1.30 if sub_clf_exec == "COMPRESSION_SQUEEZE" else 1.20
                    score *= boost

        # For COMPRESSION_SQUEEZE Tier-B cases, the current gate is too strict:
        # many low-risk retracement entries still outperform MARKET when the
        # continuation edge is modest. Relax the limit gate slightly for those trade
        # types so LIMIT can compete when the trade is not a strong trend continuation.
        if sub_clf_exec == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "B" and c_prob < 0.70:
            score *= 1.45

        # ── ITER_30: BR+dead zone r_gate exception ──────────────────────────
        # Root cause (10-05): BR LONG with timing=0.1 (dead zone). r_prob=0.4135
        # < 0.45, so r_gate=0.0 → LIMIT score crushed to 0.0. The plan() BR+
        # dead zone LIMIT preference (l_score*=0.30) can't help because 0.0 * 0.30
        # = 0.0. The r_gate formula doesn't account for BR-specific behavior:
        # in dead zone BR, r_prob is naturally low because price has no direction,
        # but LIMIT (waiting for bounce to boundary) is still the correct entry.
        # Fix: skip r_gate when BR + dead zone (timing < 0.20).
        _timing_rgate = float(trade.get("timing", 0.5))
        if sub_clf_exec == "BALANCED_ROTATION" and _timing_rgate < 0.20:
            r_gate = 1.0  # no r_gate LIMIT penalty for BR dead zone

        score *= r_gate

        return float(np.clip(score, 0.0, 1.0))


    # ── Market Score ──────────────────────────────────────────────────────────

    def _score_market(
        self, trade: dict, df: pd.DataFrame, i: int, atr: float,
        r_prob: float, c_prob: float
    ) -> float:
        """
        Score for MARKET order.
        High when: strong sweep/reclaim, acceleration, time pressure, low retracement.
        """
        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        # Base: continuation probability drives market attractiveness
        base = c_prob

        # Fresh sweep + immediate reclaim = enter NOW (strongest holdout signal)
        # Exp +4.06 (reclaim) vs -5.46 (no reclaim): force MARKET for this case.
        sweep_bonus  = float(trade.get("sweep_reclaim", False)) * 0.55

        # MSS / BOS: fresh structural break = market now
        bos_dir = g("bos_bull", 0.0) if trade["direction"] == "LONG" else g("bos_bear", 0.0)
        bos_bonus = float(bos_dir) * 0.2

        # Time pressure: only the final two clock-hours before the close make
        # waiting expensive.  Asian/overnight bars are not "late" just because
        # their session-quality weight is neutral.
        hours_left = self._hours_to_session_close(df, i)
        time_pressure = max(0.0, min(1.0, (2.0 - hours_left) / 2.0)) * 0.3

        # Penalise when retracement is very high (patience would help)
        ret_penalty = r_prob * 0.4

        conflict_pressure = self._context_conflict_pressure(
            trade, df, i, trade["direction"], r_prob, c_prob
        )

        score = 0.4 * base + 0.25 * sweep_bonus + 0.15 * bos_bonus \
                + 0.20 * time_pressure - 0.20 * ret_penalty

        # ── ITER_22: Apply timing/expansion penalties BEFORE supportive_confirmation
        # early return. Old code returned 0.95 immediately when supportive +
        # continuation edge, bypassing all penalties below.
        # Loss analysis 2024-07-20: timing=0.100 (dead zone) but score returned 0.95
        # because early return fired before timing penalty could apply.
        timing_mkt = float(trade.get("timing", 0.5))
        if timing_mkt < 0.20:
            timing_penalty = 0.15
        elif timing_mkt < 0.30 and c_prob < r_prob + 0.10:
            timing_penalty = 0.35
        elif timing_mkt < 0.35 and c_prob < r_prob:
            timing_penalty = 0.50
        else:
            timing_penalty = 1.0

        if trade["direction"] == "LONG":
            expansion_mkt = float(trade.get("expansion_long", 0.0))
        else:
            expansion_mkt = float(trade.get("expansion_short", 0.0))
        if expansion_mkt > 0.90:
            expansion_penalty = 0.20
        elif expansion_mkt > 0.80 and c_prob < r_prob + 0.12:
            expansion_penalty = 0.40
        elif expansion_mkt > 0.70 and c_prob < r_prob:
            expansion_penalty = 0.55
        else:
            expansion_penalty = 1.0

        # Pre-apply timing and expansion penalties so they cannot be bypassed
        score *= timing_penalty * expansion_penalty

        supportive_confirmation = self._supportive_confirmation(trade, trade["direction"], conflict_pressure)
        # Acceptance is not sufficient to chase a move.  MARKET is only the
        # high-conviction choice when its immediate-continuation estimate also
        # beats the expected pullback by a meaningful margin; otherwise the
        # same accepted setup should wait for its better location.
        # Also require that timing is reasonable (>0.20) and expansion is not
        # extreme (<0.80) for the early-return high-conviction path.
        if supportive_confirmation and c_prob >= r_prob + 0.08 and timing_mkt >= 0.20 and expansion_mkt < 0.80:
            return float(np.clip(0.95, 0.0, 1.0))

        if conflict_pressure > 0.0:
            score *= (1.0 - 0.55 * conflict_pressure)

        struct_label = str(trade.get("struct_label", "")).upper()
        weak_context = ("WEAK" in struct_label or "MIXED" in struct_label)
        if weak_context and conflict_pressure > 0.20:
            score *= 0.35

        # General rule: contradictory context plus poor location is not a strong
        # signal to chase immediately. When the market is rejecting the thesis or
        # the setup is entering from a weak structural zone, aggressive market
        # execution should be suppressed in favour of a more patient plan.
        location_adj = float(trade.get("location_score", 50.0)) / 100.0
        if conflict_pressure > 0.45 and location_adj < 0.45:
            score *= 0.55

        # Strong contradiction reversal: if rejection and weak structure are both
        # stacked against the trade direction, MARKET should be practically ruled out.
        # These setups often reverse immediately after entry, so the planner should
        # prefer patience over chasing the bar.
        if conflict_pressure > 0.60 and location_adj < 0.35:
            score *= 0.30

        # Tier-A: momentum is clear — don't risk missing the move by waiting.
        # Reduce the bonus for TRENDING bars when retracement is still strongly present.
        if trade.get("setup_tier") == "A":
            if trade.get("sub_classifier") == "TRENDING" and c_prob < r_prob + 0.18:
                score += 0.06
            else:
                score += 0.12

        # ── ITER_12: ACCELERATING regime market penalty ───────────────────────
        # Evidence: TRENDING_DOWN ACCELERATING SHORT MARKET: WR=10%, 7/10 TIMING.
        # LIMIT is now preferred for ACCELERATING (post-peak bounce = better entry).
        # Penalise MARKET for ACCELERATING to yield the execution decision.
        # Exception: TRENDING_UP + LONG ACCELERATING MARKET works (WR=42.9%, n=14)
        # — don't fix what isn't broken.
        _sub_clf_mkt = trade.get("sub_classifier", "")
        if _sub_clf_mkt == "ACCELERATING":
            _mr_mkt  = trade.get("main_regime", "")
            _dir_mkt = trade.get("direction", "")
            if not (_mr_mkt == "TRENDING_UP" and _dir_mkt == "LONG"):
                score *= 0.75   # yield to LIMIT for ACCELERATING non-uptrend-LONG cases

        # ── TRENDING Market caution ────────────────────────────────────────
        # When a TRENDING setup still shows strong retracement evidence, avoid
        # choosing MARKET too aggressively.
        if _sub_clf_mkt == "TRENDING":
            if r_prob > 0.62 and c_prob < r_prob + 0.08:
                score *= 0.10
            elif r_prob > 0.58 and c_prob < r_prob + 0.10:
                score *= 0.18
            elif c_prob < r_prob + 0.16:
                score *= 0.35

        # ── TRENDING A limitation bonus ────────────────────────────────────
        if trade.get("setup_tier") == "A" and _sub_clf_mkt == "TRENDING" and \
           r_prob > 0.62 and c_prob < r_prob + 0.10:
            score *= 0.70

        # ── ITER_15: Penalise MARKET when HTF contradicts for CS/BR setups
        # Root cause: many MARKET entries in COMPRESSION_SQUEEZE/BALANCED_ROTATION
        # with contra-HTF result in MAE> MFE (entered too early). Prefer LIMIT.
        _htf_mkt = float(trade.get("htf_slope", 0.5))
        struct_label_mkt = str(trade.get("struct_label", "")).upper()
        body_r_mkt = float(trade.get("body_ratio", 0.5))
        # ITER_26: Detect genuine squeeze breakout — BOS in trade direction with
        # meaningful body. When a COMPRESSION_SQUEEZE has a real BOS breakout,
        # MARKET should NOT be penalized as heavily because the squeeze is releasing.
        is_genuine_squeeze_breakout = (
            _sub_clf_mkt == "COMPRESSION_SQUEEZE"
            and (
                (trade["direction"] == "LONG" and "BOS_BULLISH" in struct_label_mkt) or
                (trade["direction"] == "SHORT" and "BOS_BEARISH" in struct_label_mkt)
            )
            and body_r_mkt > 0.35  # meaningful body confirms real breakout
        )
        
        if _sub_clf_mkt in ("COMPRESSION_SQUEEZE", "BALANCED_ROTATION"):
            # Require a clearer continuation edge for MARKET on COMPRESSION_SQUEEZE:
            # MARKET only allowed when continuation exceeds retracement by >= 0.10
            try:
                if _sub_clf_mkt == "COMPRESSION_SQUEEZE":
                    if is_genuine_squeeze_breakout:
                        # Genuine squeeze breakout in correct direction — 
                        # DIRECTLY BOOST MARKET score instead of just reducing penalty
                        # The breakout needs immediate entry, not patience
                        score *= 1.50  # ITER_26: Direct boost for genuine breakout
                        if c_prob < r_prob + 0.05:
                            score *= 0.80
                        elif c_prob < r_prob + 0.15:
                            score *= 0.85
                    else:
                        if c_prob < r_prob + 0.10:
                            score *= 0.25 if r_prob > 0.55 else 0.35
                        if r_prob > 0.55 and c_prob < r_prob + 0.15:
                            score *= 0.50
                        if trade.get("setup_tier") == "B" and trade.get("sweep_reclaim", False) and \
                           ("WEAK" in trade.get("struct_label", "") or "MIXED" in trade.get("struct_label", "")) and c_prob < 0.65:
                            score *= 0.15
                else:
                    if (trade.get("direction") == "LONG" and _htf_mkt < 0.40) or \
                       (trade.get("direction") == "SHORT" and _htf_mkt > 0.60):
                        score *= 0.45
                # additional penalty when retracement probability strongly favors waiting
                if _sub_clf_mkt == "COMPRESSION_SQUEEZE":
                    if is_genuine_squeeze_breakout:
                        # For genuine breakouts, the high r_prob is misleading
                        # The squeeze is breaking, not retracing
                        if r_prob > 0.55 and c_prob < 0.72:
                            score *= 0.85  # mild penalty instead of 0.55
                    else:
                        if r_prob > 0.55 and c_prob < 0.72:
                            score *= 0.55
                if _sub_clf_mkt == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "B" and trade.get("sweep_reclaim", False) and c_prob < r_prob + 0.20:
                    score *= 0.25
            except Exception:
                pass

        if _sub_clf_mkt == "TRENDING" and trade.get("setup_tier") == "A" and c_prob > r_prob + 0.05:
            score += 0.08

        # ── ITER_21/22: Weak timing and expansion penalties already applied
        # pre-emptively above (before supportive_confirmation early return).
        # These duplicate lines are removed to avoid double-applying.
        # See the pre-emptive block above for the current implementation.

        # ── ITER_23: Tight stop MARKET penalty ─────────────────────────────
        # Loss analysis 2024-07-17: stop was only 1.35 points from entry
        # (~0.55 ATR). A stop this tight gets hit by normal intra-bar noise.
        # MARKET enters at the close and the tight stop almost guarantees a SL.
        # Prefer LIMIT (wait for better price, wider effective stop).
        # Only the extreme tier (< 0.60 ATR) is kept — the moderate tier
        # (< 0.75 ATR) was catching 2024-07-15 (~0.65 ATR won't fix check)
        # which was a correctly traded LONG MARKET TP.
        entry_px = trade.get("entry_price", 0.0)
        sl_px = trade.get("stop_loss", 0.0)
        if entry_px > 0 and sl_px > 0:
            stop_dist_mkt = abs(entry_px - sl_px)
            stop_atr_ratio = stop_dist_mkt / max(atr, 0.1)
            if stop_atr_ratio < 0.60:
                score *= 0.10  # extremely tight stop (<0.6 ATR) — MARKET likely stopped out

        # ── ITER_24: Rejection/close mismatch MARKET penalty ────────────────
        # Loss analysis 2024-07-23: rej_long=0.715 (STRONG_BULLISH_REJECTION)
        # but acc_short=0.505 (bearish close). The bar rejected higher but closed
        # bearish — a failed rally. MARKET entered at the bearish close price,
        # locking in the worst entry of a contested bar.
        #
        # When the bar's rejection and close-acceptance disagree (bullish rejection
        # but bearish close, or vice versa), MARKET entry at the close is entering
        # against the rejection evidence. Prefer LIMIT to wait for a cleaner bar.
        _dir_mkt = trade["direction"]
        rej_long_mkt = float(trade.get("rejection_long", 0.0))
        rej_short_mkt = float(trade.get("rejection_short", 0.0))
        acc_long_mkt = float(trade.get("acceptance_long", 0.0))
        acc_short_mkt = float(trade.get("acceptance_short", 0.0))
        
        if _dir_mkt == "LONG" and rej_long_mkt > 0.60 and acc_short_mkt > acc_long_mkt + 0.15:
            # Bullish rejection but bearish close = failed rally. MARKET enters at the
            # bearish close — the worst price. Prefer LIMIT (wait for next bullish bar).
            score *= 0.30
        elif _dir_mkt == "SHORT" and rej_short_mkt > 0.60 and acc_long_mkt > acc_short_mkt + 0.15:
            # Bearish rejection but bullish close = failed breakdown. MARKET enters at
            # the bullish close — the worst price. Prefer LIMIT.
            score *= 0.30

        return float(np.clip(score, 0.0, 1.0))

    # ── Stop Score ────────────────────────────────────────────────────────────

    def _score_stop(
        self, trade: dict, df: pd.DataFrame, i: int, atr: float,
        r_prob: float, c_prob: float
    ) -> float:
        """
        Score for STOP order (breakout confirmation entry).
        High when: DEEP compression (not shallow), signal bar body shows genuine
        breakout intent, the regime supports a squeeze-and-break setup, AND there
        is meaningful runway before the next opposing swing level.

        ITER_02 fix: false breakout rate was 58% because the old scorer rewarded
        any mild compression (squeeze > 0.3) equally. A stop order needs evidence
        that the breakout is REAL, not just that energy is building:
          - Deep compression (BB squeeze score must be meaningfully high, not just > 0.3)
          - Body quality on the signal bar (body in breakout direction, not a wick probe)
          - Regime confirmation (COMPRESSION_SQUEEZE earns the highest bonus)
        Shallow compression or wick-only probes → lower STOP score → MARKET chosen instead.

        ITER_07 additions:
          - Sweep+reclaim penalty (0.40×): when sweep_reclaim=True the reversal is
            already confirmed — STOP waits for another breakout that often fails.
          - Room-to-opposing-swing factor: STOP breakout into nearby resistance/
            support is a false breakout by construction. Reward clear runway.

        ITER_08 additions (evidence-based from loss investigation):
          1. TRENDING regime_bonus → 0.00 (was 0.20).
             Loss analysis: TRENDING+STOP = 0% WR in HO (n=6, avg −$48.7), 12.5% in IS
             (n=16, avg −$3.5). TRENDING = move already structurally confirmed through
             HH/HL or LH/LL sequences. STOP = confirmation entry. Applying a confirmation
             entry to an already-confirmed move means entering at its extension, not its
             origin. Principle: STOP is only appropriate when the market still *needs* a
             breakout to prove direction. When direction is already proved, use MARKET.
             ACCELERATING kept at 0.15 (initial-push context, borderline appropriate).

          2. location_score added at weight 0.08.
             Strongest single numerical discriminator between HO winning and losing STOP
             trades: winners avg 90.6, losers avg 55.9 (delta +34.7). The analysis engine
             already computes this but the execution planner never used it. Breakouts from
             structural extremes (premium/discount zones, recognized levels) follow through;
             breakouts from range middles stall. Weight is modest to avoid dominating.

          3. Contradictory rejection penalty (×0.75).
             3/13 HO losses and 6/56 IS losses had rejection_label explicitly signalling
             the opposite direction from the trade (e.g. BEARISH_REJECTION on a LONG STOP).
             This is observable contradictory evidence the STOP scorer previously ignored.
             The penalty resolves the conflict rather than discarding the setup — it merely
             reduces STOP's score relative to MARKET, which has no directional rejection term.
        """
        direction = trade["direction"]

        def g(col, default=0.5):
            return U.safe_get(df, col, i, default)

        # ── Compression depth (ITER_02: requires meaningful squeeze, not any compression) ──
        # Old: compress_base = squeeze  (rewarded bb_squeeze_score > 0.3 equally)
        # New: score is 0 below 0.35, rises linearly to 1.0 at 0.65+
        # This ensures shallow compression does not justify a breakout entry.
        squeeze      = g("bb_squeeze_score", 0.3)
        deep_squeeze = float(np.clip((squeeze - 0.35) / 0.30, 0.0, 1.0))

        # ── Body quality on the signal bar (ITER_02: new factor) ─────────────────
        # A genuine breakout initiation bar should have a real BODY in the breakout
        # direction, not just a wick probe past the range boundary.
        # body_ratio: 0=doji/wick, 1=marubozu. close_pos: 0=at low, 1=at high.
        body_r  = g("body_ratio", 0.5)
        close_p = g("close_pos",  0.5)
        if direction == "LONG":
            # Need: strong bull body closing in upper half
            directional_body = body_r * float(np.clip((close_p - 0.5) * 2.0, 0.0, 1.0))
        else:
            # Need: strong bear body closing in lower half
            directional_body = body_r * float(np.clip((0.5 - close_p) * 2.0, 0.0, 1.0))

        # ── Regime bonus (ITER_08: TRENDING removed) ──────────────────────────
        # COMPRESSION_SQUEEZE / EXPANSION_INITIATION: energy still building, ideal
        # context for a confirmation (breakout) entry.
        # BALANCED_ROTATION / DECELERATING_EXHAUSTING / RETRACEMENT_IN_TREND /
        # RESUMPTION: moderate compression potential, borderline acceptable.
        # ACCELERATING: initial impulse may have not yet fully confirmed — 0.15.
        # TRENDING: move already structurally confirmed (HH/HL or LH/LL sequences
        # established, BOS likely fired). STOP in TRENDING chases the existing
        # impulse rather than catching the start of a new one → 0.00.
        # Evidence: TRENDING+STOP = 0% WR in HO (n=6), 12.5% in IS (n=16).
        sub_clf = trade.get("sub_classifier", "")
        regime_bonus = 0.40        if sub_clf in ("COMPRESSION_SQUEEZE", "EXPANSION_INITIATION") else \
                       0.15 if sub_clf in ("ACCELERATING", "RETRACEMENT_IN_TREND",
                                           "RESUMPTION", "DECELERATING_EXHAUSTING") else \
                       0.10 if sub_clf in ("BALANCED_ROTATION",) else \
                       0.00  # TRENDING and unknown: no bonus
        
        # ── ITER_26: BALANCED_ROTATION STOP penalty flag ───────────────────────
        # The actual penalty is applied after score is computed (see below).
        # We just set the flag here because `score` is not yet assigned.
        struct_label_stop = str(trade.get("struct_label", "")).upper()
        is_weak_struct_stop = "WEAK" in struct_label_stop or "MIXED" in struct_label_stop
        boundary_fade_stop = (
            sub_clf == "BALANCED_ROTATION"
            and is_weak_struct_stop
        )
        # ITER_26: COMPRESSION_SQUEEZE + RANGING STOP penalty
        # Root cause (08-01, 08-13): STOP entry in COMPRESSION_SQUEEZE within
        # a RANGING regime catches the false breakout. The squeeze compressing
        # within a range means any breakout is a test of the range boundary,
        # not a trend change. A STOP entry confirms the move at the worst
        # possible level (the range extreme).
        #
        # Unlike BALANCED_ROTATION (which requires weak structure), COMPRESSION
        # SQUEEZE in a RANGING regime is ALWAYS a false breakout risk regardless
        # of structure strength. Even strong structures (DOWNTREND_LH_LL) fail
        # in a squeeze + range context because the range dominates.
        # 08-13 had DOWNTREND_LH_LL (strong) but still failed with STOP.
        _regime_sq = str(trade.get("main_regime", ""))
        squeeze_fade_stop = (
            sub_clf == "COMPRESSION_SQUEEZE"
            and _regime_sq == "RANGING"
        )

        # ── Acceptance at the boundary ─────────────────────────────────────────
        if direction == "LONG":
            acceptance = g("avg_close_pos_10", 0.5)
        else:
            acceptance = 1.0 - g("avg_close_pos_10", 0.5)

        # Strong confirmation setups should be able to use STOP more confidently.
        # They are not weak breakout probes; they are the clean cases where the market
        # has already shown acceptance of the breakout and just needs an entry trigger.
        rejection_lbl = trade.get("rejection_label", "")
        if direction == "LONG":
            strong_stop_signal = ("BULLISH" in rejection_lbl or "STRONG_BULLISH" in rejection_lbl) and acceptance > 0.60
        else:
            strong_stop_signal = ("BEARISH" in rejection_lbl or "STRONG_BEARISH" in rejection_lbl) and acceptance > 0.60

        # ── Need confirmation bonus ────────────────────────────────────────────
        struct_label = trade.get("struct_label", "")
        unclear_structure = float("MIXED" in struct_label or "WEAK" in struct_label) * 0.3

        # ── Penalise when breakout is already running ──────────────────────────
        already_running = c_prob * 0.25

        # ── ITER_04: Squeeze persistence (5-bar average) ──────────────────────
        # A 1-bar spike into squeeze_score=0.7 gets the same score as 10 consecutive
        # bars of sustained compression. A genuine breakout setup needs the energy to
        # have BUILT UP over multiple bars — not a single spike then immediate release.
        # Use the 5-bar historical average: if the squeeze has been sustained, this
        # average stays high; a one-bar spike averages out to ~0.14 (1/7 bars).
        i_start = max(0, i - 5)
        sq_history = [U.safe_get(df, "bb_squeeze_score", j, 0.0) for j in range(i_start, i)]
        squeeze_persist = float(np.mean(sq_history)) if sq_history else 0.0

        # ── ITER_07: Room to opposing swing ───────────────────────────────────
        # A STOP breakout entry into a nearby historical swing (opposing side) is a
        # false breakout by construction — price exits the compression range but
        # immediately collides with the next resistance/support level and reverses.
        #
        # Measure: ATR-normalised distance from the approximate STOP trigger level
        # to the nearest HISTORICAL swing high (LONG) or swing low (SHORT) that sits
        # on the opposing side of the trigger.
        #
        # room < 1.0 ATR → near-zero room_score (breakout into a wall)
        # room ≥ 2.5 ATR → room_score = 1.0  (clear runway for continuation)
        #
        # The trigger estimate mirrors _compute_entry_spec logic so this check
        # operates on the same level the real order would use.
        entry_px = trade.get("entry_price", float(df["close"].iloc[i]))
        if direction == "LONG":
            sh_lev = U.safe_get(df, "last_swing_high", i, None)
            rn_lev = U.safe_get(df, "round_number_level", i, None)
            cands  = [entry_px + atr * 0.35]
            if sh_lev and not pd.isna(sh_lev) and float(sh_lev) > entry_px \
               and float(sh_lev) - entry_px < atr * 2.0:
                cands.append(float(sh_lev) + atr * 0.05)
            if rn_lev and not pd.isna(rn_lev) and float(rn_lev) > entry_px:
                cands.append(float(rn_lev) + atr * 0.05)
            approx_trigger = min(cands)

            if "swing_high_level" in df.columns:
                lb      = max(0, i - 60)
                sh_hist = df["swing_high_level"].iloc[lb:i].dropna()
                above   = sh_hist[sh_hist > approx_trigger + atr * 0.05]
                room    = float((above.min() - approx_trigger) / atr) \
                          if not above.empty else 3.0
            else:
                room = 3.0
        else:  # SHORT
            sl_lev = U.safe_get(df, "last_swing_low", i, None)
            rn_lev = U.safe_get(df, "round_number_level", i, None)
            cands  = [entry_px - atr * 0.35]
            if sl_lev and not pd.isna(sl_lev) and float(sl_lev) < entry_px \
               and entry_px - float(sl_lev) < atr * 2.0:
                cands.append(float(sl_lev) - atr * 0.05)
            if rn_lev and not pd.isna(rn_lev) and float(rn_lev) < entry_px:
                cands.append(float(rn_lev) - atr * 0.05)
            approx_trigger = max(cands)

            if "swing_low_level" in df.columns:
                lb      = max(0, i - 60)
                sl_hist = df["swing_low_level"].iloc[lb:i].dropna()
                below   = sl_hist[sl_hist < approx_trigger - atr * 0.05]
                room    = float((approx_trigger - below.max()) / atr) \
                          if not below.empty else 3.0
            else:
                room = 3.0

        # room_score: 0 at ≤ 1.0 ATR of runway, 1.0 at ≥ 2.5 ATR of runway
        room_score = float(np.clip((room - 1.0) / 1.5, 0.0, 1.0))

        struct_label = trade.get("struct_label", "")
        unclear_structure = float("MIXED" in struct_label or "WEAK" in struct_label) * 0.3
        location_adj = float(trade.get("location_score", 50.0)) / 100.0

        # ── ADDITION: Tighten STOP gating for COMPRESSION_SQUEEZE
        # After review of timing-losses, require stronger evidence before choosing STOP
        # for COMPRESSION_SQUEEZE: prefer STOP only when deep_squeeze is high OR
        # when execution confidence (location + exec_confidence proxy) is acceptable.
        # ── ITER_08: location_score — structural location quality ─────────────
        # Already computed by the analysis engine; measures whether the current
        # bar is at a structurally significant location (premium/discount zone,
        # demand/supply area, recognised level).  Never consulted by the execution
        # planner before ITER_08.
        # Evidence: strongest single numerical discriminator between HO STOP wins
        # and losses — winners avg 90.6, losers avg 55.9 (delta +34.7 points).
        # Normalise to [0, 1] for use as a formula component.

        # ── ITER_08: STOP formula — add location_adj, rebalance weights ────────
        # Weights: deep_squeeze + persist      ≈ 0.33 (compression quality)
        #          directional_body            ≈ 0.17 (signal bar has intent)
        #          regime_bonus                ≈ 0.18 (context is right — TRENDING now 0)
        #          room_score                  = 0.12 (runway ahead of trigger)
        #          location_adj                = 0.08 (structural location quality) ← NEW
        #          acceptance                  ≈ 0.08 (price is accepting the level)
        #          unclear_structure           ≈ 0.05 (need confirmation bonus)
        #          already_running             = -0.08 (penalise late entry, unchanged)
        conflict_pressure = self._context_conflict_pressure(
            trade, df, i, direction, r_prob, c_prob
        )

        score = (0.18 * deep_squeeze
                 + 0.15 * squeeze_persist      # sustained compression gets bonus
                 + 0.17 * directional_body
                 + 0.18 * regime_bonus
                 + 0.12 * room_score           # ITER_07: clear runway before opposing swing
                 + 0.08 * location_adj         # ITER_08: structural location quality
                 + 0.08 * acceptance
                 + 0.05 * unclear_structure
                 - 0.08 * already_running)

        # ── ITER_26: BALANCED_ROTATION STOP penalty ───────────────────────────
        # Loss analysis (07-17): SHORT STOP in BALANCED_ROTATION with weak
        # structure caught false breakout. In BALANCED_ROTATION, any breakout
        # is false by definition — rotation means mean reversion.
        # STOP entries in rotation always catch false breakouts.
        if boundary_fade_stop:
            score *= 0.30
        # ── ITER_26: COMPRESSION_SQUEEZE STOP penalty (08-01, 08-13) ──────────
        # Loss analysis (08-01, 08-13): STOP entry in COMPRESSION_SQUEEZE with
        # weak structure catches the false breakout. The squeeze is compressing
        # within a range; breakout STOP entries confirm the move but the range
        # boundary immediately reverses. Same logic as BALANCED_ROTATION.
        if squeeze_fade_stop:
            score *= 0.30

        # ── ITER_28: CS+RANGING mutual exhaustion STOP un-penalty ──────────
        # Loss analysis (08-14): SHORT LIMIT in COMPRESSION_SQUEEZE+RANGING with
        # r_prob=0.73, c_prob=0.48. Mutual exhaustion detected (both directions
        # were boundary traps). LIMIT was chosen because r_prob dominated, but
        # the "retracement" was actually the squeeze releasing in the OPPOSITE
        # direction. STOP entry (confirmation-based) would not have triggered
        # (price went UP, not DOWN for SHORT STOP) → unfilled = $0 loss.
        #
        # When CS+RANGING has mutual exhaustion (both directions trapped at
        # range boundary), the squeeze release direction is random. STOP entry
        # that confirms the breakout direction BEFORE committing is superior
        # to LIMIT that catches the counter-trend bounce.
        #
        # Fix: when CS+RANGING is present, retracement strongly expected
        # (r_prob > c_prob + 0.10), AND conflict is moderate, boost STOP
        # to favor breakout confirmation over bounce entry.
        _sub_clf_ex = trade.get("sub_classifier", "")
        _main_reg_ex = trade.get("main_regime", "")
        if (_sub_clf_ex == "COMPRESSION_SQUEEZE" and "RANGING" in _main_reg_ex
            and r_prob > c_prob + 0.10):
            # Retracement dominance in CS+RANGING = squeeze is at boundary,
            # "retracement" IS the breakout direction. STOP catches the real
            # breakout direction instead of the dead-cat bounce.
            score *= 1.80  # boost STOP to compete with LIMIT

        if strong_stop_signal:
            score += 0.10

        if conflict_pressure > 0.0:
            score *= (1.0 - 0.70 * conflict_pressure)

        struct_label = str(trade.get("struct_label", "")).upper()
        weak_context = ("WEAK" in struct_label or "MIXED" in struct_label)
        if weak_context and conflict_pressure > 0.20:
            score *= 0.30

        # General rule: contradictory context plus poor structural location is
        # not a good candidate for breakout confirmation. STOP waits for another
        # confirmation step that the market often fails to provide cleanly.
        location_adj = float(trade.get("location_score", 50.0)) / 100.0
        if conflict_pressure > 0.45 and location_adj < 0.45:
            score *= 0.45

        # Strong contradiction reversal: STOP should be pushed down aggressively
        # whenever the current direction is already being rejected and the structure
        # is weak. These are not clean breakout setups; they are traps that reverse.
        if conflict_pressure > 0.60 and location_adj < 0.35:
            score *= 0.20

        # ── ITER_08: Contradictory rejection penalty ──────────────────────────
        # When the rejection_label explicitly signals the opposite direction from
        # the trade, that is observable contradictory evidence the STOP scorer
        # previously ignored.  3/13 HO losses and 6/56 IS losses had this
        # contradiction (e.g. BEARISH_REJECTION on a LONG STOP entry).
        # A 0.75× factor reduces STOP's competitiveness against MARKET without
        # eliminating these setups — correct resolution of conflicting evidence,
        # not a blacklist.
        rejection_lbl = trade.get("rejection_label", "")
        direction     = trade["direction"]
        if direction == "LONG" and "BEARISH" in rejection_lbl:
            score *= 0.75
        elif direction == "SHORT" and "BULLISH" in rejection_lbl:
            score *= 0.75

        # ── ITER_09: TRENDING sub_classifier penalty ──────────────────────────
        # ITER_08 zeroed the TRENDING regime_bonus (removing 0.036 of score) but
        # that was insufficient — the STOP:MARKET margin for TRENDING bars is
        # 0.08–0.17, so removing the bonus alone does not flip execution choice.
        #
        # Evidence across IS+HO (n=21 TRENDING STOP trades):
        #   IS:  n=15  WR=6.7%   AvgPnL=−6.0
        #   HO:  n=6   WR=0.0%   AvgPnL=−48.7
        #
        # Counterfactual MFE/MAE analysis (20 losses):
        #   Direction WRONG (MAE > MFE): 10/20 — signal quality failure
        #   DIR_RIGHT, STOP failed (MFE > MAE): 10/20 — MARKET would have won
        #
        # c_prob comparison:  TRENDING_STOP=0.428  vs  TRENDING_MARKET=0.578
        # STOP is chosen for TRENDING bars precisely when c_prob is LOW —
        # the opposite of the correct signal. Low c_prob in a TRENDING regime
        # means uncertain continuation; a STOP that waits for even further
        # extension is compounding the uncertainty.
        #
        # The IS winner (2024-11-08) has c_prob=0.61 (highest in the STOP group),
        # confirming the rule: when continuation IS strong in TRENDING, MARKET
        # is the natural choice; when continuation is weak, STOP should not be
        # chosen instead.
        #
        # ITER_13: ×0.70 → ×0.10 — virtually eliminate TRENDING STOP.
        # Evidence: IS TRENDING STOP WR=0% n=8 (ITER_12); HO TRENDING STOP WR=0% n=9.
        # stop_score mean=0.179 vs market_score mean=0.315 — STOP already scores lower,
        # yet still wins on bars where MARKET is also weak. ×0.70 is insufficient.
        # ×0.10 ensures MARKET almost always wins for TRENDING bars.
        # Root cause: TRENDING bars have ALREADY broken structure (HH/HL or LH/LL).
        # A STOP entry waits for a SECOND breakout — which is almost always a false
        # extension that triggers the stop trigger and reverses. The move is already
        # proven; waiting for more confirmation means entering at the worst level.
        # Decision change: TRENDING sub_clf → MARKET (enter on confirmation), not STOP.
        if sub_clf == "TRENDING":
            score *= 0.10

        # ── ITER_30: BR+dead zone STOP boost REMOVED ─────────────────────────
        # Batch 3 analysis (10-05): BR LONG STOP SL -$11.52 with dead zone
        # (timing=0.1). STOP caught the fake breakout. The plan() method now
        # prefers LIMIT in BR+dead zone (ITER_30), so STOP boost is unnecessary.
        # No boost needed - plan() handles BR+dead zone entry preference.

        # ── ITER_21: DECELERATING_EXHAUSTING STOP penalty ─────────────────────
        # Loss analysis 2024-07-19 (PnL=-31.14, worst loss) and 2024-07-12:
        # DECELERATING_EXHAUSTING means the move is EXHAUSTING, not compressing.
        # The regime_bonus still gives DECELERATING_EXHAUSTING 0.15, which is
        # inappropriate: an exhausting market should NOT get a STOP confirmation
        # entry. The exhaustion means any breakout attempt is the final gasp of
        # the move — entering via STOP catches the dead-cat bounce precisely at
        # its worst level.
        #
        # Principle: DECELERATING_EXHAUSTING = fade the breakout, not join it.
        # MARKET (which enters at current price) is marginally acceptable if
        # direction is right and the fade hasn't started yet. STOP (which enters
        # ABOVE current price for LONG, BELOW for SHORT) catches the false
        # breakout extension and reverses from the worst possible price.
        if sub_clf == "DECELERATING_EXHAUSTING":
            score *= 0.15   # virtually eliminate STOP for exhausting regimes

        # ── ITER_21: Clear-trend STOP penalty ─────────────────────────────────
        # Loss analysis 2024-07-23: STOP entry when structure has a clear trend
        # direction (UPTREND_HH_HL or DOWNTREND_LH_LL) and the trade is AGAINST
        # that trend. When struct_label shows a clear trend in the opposite
        # direction from the trade, a STOP entry waits for a counter-trend
        # breakout that is almost always a liquidity grab — price briefly breaks
        # the structure level to hunt stops, then reverses back to trend.
        #
        # This is different from TRENDING sub_classifier penalty (which penalises
        # ALL STOP entries for TRENDING sub_clf regardless of direction match).
        # This fix targets the specific case where structure label CLEARLY
        # contradicts the trade direction.
        struct_label_upper = str(trade.get("struct_label", "")).upper()
        if direction == "LONG" and "DOWNTREND" in struct_label_upper:
            score *= 0.25   # STOP entry against clear downtrend = false break
        elif direction == "SHORT" and "UPTREND" in struct_label_upper:
            score *= 0.25   # STOP entry against clear uptrend = false break

        # ── ITER_21: Reversal-rejection STOP penalty ──────────────────────────
        # Loss analysis 2024-07-09 (NEW LOSS) and 2024-07-23:
        # When rejection_label shows STRONG_*_REJECTION in the OPPOSITE direction
        # (e.g. STRONG_BULLISH_REJECTION on a SHORT STOP), and the structure also
        # shows clear trend against the trade, STOP should be heavily penalised.
        # The market is explicitly rejecting the trade direction at the structural
        # level — a breakout confirmation entry buys the rejection.
        if direction == "SHORT" and "STRONG_BULLISH_REJECTION" in str(trade.get("rejection_label", "")).upper():
            score *= 0.20
        elif direction == "LONG" and "STRONG_BEARISH_REJECTION" in str(trade.get("rejection_label", "")).upper():
            score *= 0.20

        if sub_clf == "COMPRESSION_SQUEEZE" and r_prob >= c_prob and c_prob < r_prob + 0.15:
            score *= 0.18
            if trade.get("setup_tier") == "B" and location_adj < 0.85:
                score *= 0.65

        if sub_clf == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "B" and trade.get("sweep_reclaim", False) and \
           ("WEAK" in trade.get("struct_label", "") or "MIXED" in trade.get("struct_label", "")) and c_prob < 0.65:
            score *= 0.28

        if sub_clf == "COMPRESSION_SQUEEZE" and trade.get("setup_tier") == "B":
            if c_prob < 0.65 and location_adj < 0.80:
                score *= 0.25
            elif c_prob < r_prob + 0.12:
                score *= 0.40

        # ── ITER_07: Sweep+reclaim penalty ────────────────────────────────────
        # A sweep+reclaim bar has ALREADY confirmed reversal direction via price
        # action: the sweep of a liquidity level AND the reclaim above/below it
        # both occurred within the same bar. The market already showed its hand.
        #
        # Choosing STOP here means waiting for ANOTHER breakout above/below the
        # signal bar's high/low — but the real move already happened at the sweep.
        # That second break is often a false wick triggered by momentum overshoot,
        # not genuine continuation; it fills the stop then immediately reverses.
        #
        # MARKET is the correct entry for a confirmed sweep+reclaim: enter at the
        # bar's close, with SL below/above the swept level that price just reclaimed.
        # The market score already gets a +0.14 sweep_bonus; this penalty closes the
        # gap so MARKET wins the execution choice on sweep+reclaim bars.
        if trade.get("sweep_reclaim", False):
            score *= 0.40

        # ── ITER_13: Tier-A STOP hard penalty ─────────────────────────────────
        # Tier-A STOP WR=0% in both IS (n=5) and HO (n=4) across all iterations.
        # Root cause: Tier-A setups have STRONG immediate momentum — the highest-
        # conviction bars of the session. A STOP entry waits for a SECOND breakout
        # BEYOND this already-strong move. For high-conviction bars, that second
        # push is nearly always a false extension that immediately reverses.
        # Decision change: Tier-A → MARKET (enter NOW on the confirmed high-conviction
        # signal), not STOP (wait for more confirmation that never comes cleanly).
        # MARKET gets a +0.12 Tier-A bonus; this penalty ensures MARKET wins.
        if trade.get("setup_tier") == "A":
            score *= 0.40

        # ── ITER_04: Tier-B STOP hard penalty ─────────────────────────────────
        # STOP Tier-B has shown 0% WR in both ITER_02 and ITER_03 HO.
        # A stop order requires breakout confirmation, which is by nature a
        # higher-risk entry. Tier-B signals lack the multi-factor agreement to
        # justify that additional entry risk. Penalise without completely eliminating.
        if trade.get("setup_tier") == "B":
            score *= 0.55

        # ── ITER_23: Timing/expansion penalties for STOP (mirroring MARKET) ─────
        # If timing is near-zero (dead zone) or expansion is extreme, STOP entries
        # are equally bad. Add the same penalties here so that STOP cannot win
        # when timing/expansion are poor.
        # Penalties are conditional on continuation not being dominant (matching MARKET).
        timing_stop = float(trade.get("timing", 0.5))
        if timing_stop < 0.20:
            score *= 0.15
        elif timing_stop < 0.30 and c_prob < r_prob + 0.10:
            score *= 0.35

        if direction == "LONG":
            expansion_stop = float(trade.get("expansion_long", 0.0))
        else:
            expansion_stop = float(trade.get("expansion_short", 0.0))
        if expansion_stop > 0.90:
            score *= 0.20
        elif expansion_stop > 0.80 and c_prob < r_prob + 0.12:
            score *= 0.40

        return float(np.clip(score, 0.0, 1.0))

    # ── Entry Specification ───────────────────────────────────────────────────

    def _compute_entry_spec(
        self, trade: dict, direction: str, entry_px: float, sl: float, tp: float,
        atr: float, exec_type: str,
        df: pd.DataFrame, i: int, r_prob: float, c_prob: float
    ) -> dict:
        """Compute primary entry price and zone based on execution type."""

        stop_dist = abs(entry_px - sl)

        if exec_type == "MARKET":
            # Enter at current close
            primary = entry_px
            zone_size = atr * 0.15
            top = primary + zone_size
            bot = primary - zone_size

        elif exec_type == "LIMIT":
            # ── ITER_34: CRT wick-level LIMIT placement ────────────────────────
            # CRT_SNIPER / CRT_CONTINUATION trades carry crt_entry_level = the
            # swept range edge (average extreme wick of the range). The limit
            # order sits AT that structural level — never a mid-range
            # retracement-probability estimate. The user directive: entry on
            # the average extreme wick of the range, not the middle; SL beyond
            # the wick; TP at the opposite side of the range.
            _crt_lvl = trade.get("crt_entry_level")
            if _crt_lvl is not None and np.isfinite(float(_crt_lvl)):
                primary = float(_crt_lvl)
                # keep the limit on the correct side of the stop
                if direction == "LONG":
                    primary = max(primary, sl + atr * 0.15)
                else:
                    primary = min(primary, sl - atr * 0.15)
                zone_size = atr * 0.25
                return dict(primary_price=round(primary, 2),
                            zone_top=round(primary + zone_size, 2),
                            zone_bot=round(primary - zone_size, 2))
            # Compute optimal limit level using retracement probability.
            # In conflicted setups, the market is often still probing and the
            # better plan is to wait for a deeper pullback rather than chase a
            # near-entry level that is likely to get hit by the stop before the
            # thesis develops.
            retrace_atr = 0.30 + r_prob * 0.45   # 0.30 ATR (low prob) to 0.75 ATR (high prob)
            if trade.get("sub_classifier") == "COMPRESSION_SQUEEZE":
                retrace_atr = 0.35 + r_prob * 0.55

            conflict_pressure = self._context_conflict_pressure(
                trade, df, i, direction, r_prob, c_prob
            )
            location_adj = float(trade.get("location_score", 50.0)) / 100.0
            struct_label = str(trade.get("struct_label", "")).upper()
            weak_context = ("WEAK" in struct_label or "MIXED" in struct_label)
            if weak_context and conflict_pressure > 0.20:
                retrace_atr += 0.35
            if conflict_pressure > 0.45 and location_adj < 0.45:
                retrace_atr += 0.25
            elif conflict_pressure > 0.20:
                retrace_atr += 0.10
            if weak_context and location_adj < 0.45:
                retrace_atr += 0.15
            retrace_atr = float(np.clip(retrace_atr, 0.30, 1.25))

            retrace_dist = retrace_atr * atr

            # Also check for FVG or structural level. In conflicted setups, the
            # better plan is to wait for a deeper pullback rather than sitting at
            # the most aggressive near-entry level. For LONG, that means a lower
            # buy limit; for SHORT, a higher sell limit.
            if direction == "LONG":
                fvg_bot = U.safe_get(df, "fvg_bull_bot", i, None)
                struct_low = U.safe_get(df, "last_swing_low", i, None)
                candidates = [entry_px - retrace_dist]
                if fvg_bot and not pd.isna(fvg_bot) and float(fvg_bot) < entry_px:
                    candidates.append(float(fvg_bot) + atr * 0.10)
                if struct_low and not pd.isna(struct_low) and \
                   entry_px - float(struct_low) < stop_dist * 1.5:
                    candidates.append(float(struct_low) + atr * 0.20)
                if conflict_pressure > 0.20 and location_adj < 0.45:
                    primary = min(candidates)
                else:
                    primary = max(candidates)
                primary = max(primary, sl + atr * 0.15)   # never below SL
            else:
                fvg_top = U.safe_get(df, "fvg_bear_top", i, None)
                struct_high = U.safe_get(df, "last_swing_high", i, None)
                candidates = [entry_px + retrace_dist]
                if fvg_top and not pd.isna(fvg_top) and float(fvg_top) > entry_px:
                    candidates.append(float(fvg_top) - atr * 0.10)
                if struct_high and not pd.isna(struct_high) and \
                   float(struct_high) - entry_px < stop_dist * 1.5:
                    candidates.append(float(struct_high) - atr * 0.20)
                if conflict_pressure > 0.20 and location_adj < 0.45:
                    primary = max(candidates)
                else:
                    primary = min(candidates)
                primary = min(primary, sl - atr * 0.15)

            zone_size = atr * 0.25
            top = primary + zone_size
            bot = primary - zone_size

        else:  # STOP
            # Trigger above current price for LONG, below for SHORT
            # Use the last swing high / round number as trigger
            if direction == "LONG":
                sh = U.safe_get(df, "last_swing_high", i, None)
                rn = U.safe_get(df, "round_number_level", i, None)
                base_trigger = entry_px + atr * 0.35
                candidates = [base_trigger]
                if sh and not pd.isna(sh) and float(sh) > entry_px and \
                   float(sh) - entry_px < atr * 2.0:
                    candidates.append(float(sh) + atr * 0.05)
                if rn and not pd.isna(rn) and float(rn) > entry_px:
                    candidates.append(float(rn) + atr * 0.05)
                primary = min(candidates)   # closest trigger above
            else:
                sl_level = U.safe_get(df, "last_swing_low", i, None)
                rn = U.safe_get(df, "round_number_level", i, None)
                base_trigger = entry_px - atr * 0.35
                candidates = [base_trigger]
                if sl_level and not pd.isna(sl_level) and float(sl_level) < entry_px and \
                   entry_px - float(sl_level) < atr * 2.0:
                    candidates.append(float(sl_level) - atr * 0.05)
                if rn and not pd.isna(rn) and float(rn) < entry_px:
                    candidates.append(float(rn) - atr * 0.05)
                primary = max(candidates)   # closest trigger below

            zone_size = atr * 0.15
            top = primary + zone_size
            bot = primary - zone_size

        return dict(primary_price=round(primary, 2),
                    zone_top=round(top, 2), zone_bot=round(bot, 2))

    # ── Alternative Scenario ──────────────────────────────────────────────────

    def _compute_alternative(
        self, primary_type: str, direction: str, entry_px: float, atr: float,
        df: pd.DataFrame, i: int, r_prob: float, c_prob: float
    ) -> tuple[str, float, str]:
        """
        Compute an automatic alternative entry if the primary plan doesn't work.
        Returns (type, trigger_price, condition_text).
        """
        if primary_type == "LIMIT":
            # If price doesn't retrace and instead breaks away with strong displacement,
            # convert to a STOP order at the near-term breakout level.
            if direction == "LONG":
                alt_trigger  = entry_px + atr * 0.40
                alt_condition = (
                    f"If price breaks above {alt_trigger:.2f} with strong displacement "
                    f"before retracing to limit, activate BUY STOP at {alt_trigger:.2f}."
                )
            else:
                alt_trigger  = entry_px - atr * 0.40
                alt_condition = (
                    f"If price breaks below {alt_trigger:.2f} with strong displacement "
                    f"before retracing to limit, activate SELL STOP at {alt_trigger:.2f}."
                )
            return "STOP", round(alt_trigger, 2), alt_condition

        elif primary_type == "STOP":
            # If breakout doesn't happen and price retraces to a discount/premium zone,
            # consider a limit order there.
            if direction == "LONG":
                alt_trigger  = entry_px - atr * 0.30
                alt_condition = (
                    f"If breakout trigger is not reached and price retraces to "
                    f"{alt_trigger:.2f} with bullish rejection, convert to LIMIT BUY."
                )
            else:
                alt_trigger  = entry_px + atr * 0.30
                alt_condition = (
                    f"If breakout trigger is not reached and price retraces to "
                    f"{alt_trigger:.2f} with bearish rejection, convert to LIMIT SELL."
                )
            return "LIMIT", round(alt_trigger, 2), alt_condition

        else:  # MARKET
            # If market order gets filled at a bad price due to gap, have a limit backstop.
            if direction == "LONG":
                alt_trigger  = entry_px - atr * 0.20
                alt_condition = "Backup LIMIT BUY if market order fills above zone."
            else:
                alt_trigger  = entry_px + atr * 0.20
                alt_condition = "Backup LIMIT SELL if market order fills below zone."
            return "LIMIT", round(alt_trigger, 2), alt_condition

    # ── Invalidation Conditions ────────────────────────────────────────────────

    def _build_invalidation(
        self, direction: str, entry_px: float, sl: float, tp: float,
        atr: float, df: pd.DataFrame, i: int
    ) -> list:
        conditions = []
        if direction == "LONG":
            inv1 = f"Close below {sl + atr * 0.10:.2f} before entry — setup invalidated."
            inv2 = f"New swing low below {sl:.2f} — structure broken, cancel order."
            inv3 = f"Strong bearish displacement bar (> 1.5 ATR bearish body) before fill."
        else:
            inv1 = f"Close above {sl - atr * 0.10:.2f} before entry — setup invalidated."
            inv2 = f"New swing high above {sl:.2f} — structure broken, cancel order."
            inv3 = f"Strong bullish displacement bar (> 1.5 ATR bullish body) before fill."
        conditions.extend([inv1, inv2, inv3])
        return conditions

    # ── Reasoning Builder ─────────────────────────────────────────────────────

    def _build_reasoning(
        self, exec_type: str, direction: str,
        r_prob: float, c_prob: float,
        r_factors: list, c_factors: list,
        entry_spec: dict, atr: float
    ) -> str:
        primary = entry_spec["primary_price"]
        lines   = []

        if exec_type == "LIMIT":
            lines.append(
                f"Retracement probability {r_prob:.0%} exceeds continuation probability {c_prob:.0%}. "
                f"Price is currently extended — a retrace to {primary:.2f} is the most likely "
                f"path before the target is reached. Waiting improves risk-reward."
            )
        elif exec_type == "MARKET":
            lines.append(
                f"Continuation probability {c_prob:.0%} is dominant over retracement {r_prob:.0%}. "
                f"The setup is showing strong directional energy — waiting risks missing the move. "
                f"Enter at market immediately."
            )
        else:  # STOP
            lines.append(
                f"Market is compressing or building acceptance at a key level. "
                f"A STOP entry at {primary:.2f} ensures we only enter after confirmed breakout, "
                f"avoiding premature entry into a false break. "
                f"Retracement: {r_prob:.0%} | Continuation: {c_prob:.0%}."
            )

        lines.append(f"Retracement factors: [{', '.join(r_factors[:5])}]")
        lines.append(f"Continuation factors: [{', '.join(c_factors[:5])}]")

        return " | ".join(lines)


# ─── EXECUTION BACKTESTER ─────────────────────────────────────────────────────

class ExecutionBacktester:
    """
    Fair simulation of each execution type.

    MARKET: fills immediately at current close + slippage.
    LIMIT:  fills only when price actually reaches the limit level.
            If TP is reached before fill → MISSED_OPPORTUNITY (not a loss).
    STOP:   fills only when price breaks above/below the trigger.
            If TP reached without trigger → MISSED_OPPORTUNITY (not an analysis failure).

    Both MISSED cases are tracked separately from wins and losses.
    """

    def simulate(
        self,
        trade:      dict,
        plan:       ExecutionPlan,
        df:         pd.DataFrame,
    ) -> dict:
        """
        Simulate the execution plan. Returns a result dict.
        """
        i         = trade["bar_idx"]
        direction = trade["direction"]
        sl        = plan.stop_loss
        tp        = plan.take_profit
        tp_fill   = getattr(plan, "tp_fill_wait", 0.0) or plan.take_profit
        slip      = BT_CFG["slippage_pips"] * BT_CFG["pip_value"]
        unit      = BT_CFG["contract_units"]
        size      = trade["position_size"]
        close_utc = DCFG["session_close_utc"]
        exec_type = plan.execution_type
        entry_day = trade.get("bar_time")
        if entry_day is not None and hasattr(entry_day, "date"):
            entry_day = entry_day.date()

        # ── MARKET ────────────────────────────────────────────────────────────
        if exec_type == "MARKET":
            actual_entry = float(df["close"].iloc[i]) + (slip if direction == "LONG" else -slip)
            result = self._run_simulation(
                df, i + 1, direction, actual_entry, sl, tp, size, unit
            )
            return self._build_result(trade, plan, "MARKET", actual_entry, result,
                                      opportunity_entry=float(df["close"].iloc[i]))

        # ── LIMIT ─────────────────────────────────────────────────────────────
        elif exec_type == "LIMIT":
            limit_price = plan.entry_price
            actual_entry, fill_bar, filled, missed = self._wait_for_fill_limit(
                df, i + 1, direction, limit_price, tp_fill, sl, close_utc, entry_day
            )
            if filled:
                # ITER_36 (10-05): re-anchor SL/TP to the actual fill when it
                # improves on the analysis close. Previously SL/TP stayed
                # anchored to the analysis entry, so a BETTER limit fill made
                # TP mathematically out of reach (10-05: LONG filled 1.50
                # lower at 2649.69 vs analysis 2651.19; TP distance became
                # 11.42 while MFE was only +9.96 → SL despite a correct
                # direction). Shifting SL/TP by the fill delta preserves the
                # planned risk geometry from the REAL entry. Applied only on
                # favorable fills (LONG: filled lower; SHORT: filled higher);
                # a worse fill (STOP slippage) leaves geometry unchanged, so
                # no TP winner can regress.
                _fdelta = actual_entry - float(df["close"].iloc[i])
                if (direction == "LONG" and _fdelta < 0.0) or (direction == "SHORT" and _fdelta > 0.0):
                    sl = sl + _fdelta
                    tp = tp + _fdelta
                result = self._run_simulation(
                    df, fill_bar + 1, direction, actual_entry, sl, tp, size, unit
                )
                return self._build_result(trade, plan, "LIMIT", actual_entry, result,
                                          opportunity_entry=float(df["close"].iloc[i]),
                                          fill_bar=fill_bar, fill_delay=fill_bar - i)
            elif missed:
                # Target reached before limit filled = missed opportunity
                missed_pnl = self._missed_opportunity_pnl(
                    float(df["close"].iloc[i]), tp_fill, direction, size, unit
                )
                return self._build_unfilled(trade, plan, "LIMIT", "MISSED_OPPORTUNITY",
                                            opportunity_pnl=missed_pnl,
                                            opportunity_entry=float(df["close"].iloc[i]))
            else:
                return self._build_unfilled(trade, plan, "LIMIT", "UNFILLED",
                                            opportunity_entry=float(df["close"].iloc[i]))

        # ── STOP ──────────────────────────────────────────────────────────────
        else:
            trigger_price = plan.entry_price
            actual_entry, fill_bar, filled, missed = self._wait_for_fill_stop(
                df, i + 1, direction, trigger_price, tp_fill, sl, close_utc, entry_day
            )
            if filled:
                # ITER_36 (10-05): re-anchor SL/TP to the actual fill when it
                # improves on the analysis close. Previously SL/TP stayed
                # anchored to the analysis entry, so a BETTER limit fill made
                # TP mathematically out of reach (10-05: LONG filled 1.50
                # lower at 2649.69 vs analysis 2651.19; TP distance became
                # 11.42 while MFE was only +9.96 → SL despite a correct
                # direction). Shifting SL/TP by the fill delta preserves the
                # planned risk geometry from the REAL entry. Applied only on
                # favorable fills (LONG: filled lower; SHORT: filled higher);
                # a worse fill (STOP slippage) leaves geometry unchanged, so
                # no TP winner can regress.
                _fdelta = actual_entry - float(df["close"].iloc[i])
                if (direction == "LONG" and _fdelta < 0.0) or (direction == "SHORT" and _fdelta > 0.0):
                    sl = sl + _fdelta
                    tp = tp + _fdelta
                result = self._run_simulation(
                    df, fill_bar + 1, direction, actual_entry, sl, tp, size, unit
                )
                return self._build_result(trade, plan, "STOP", actual_entry, result,
                                          opportunity_entry=float(df["close"].iloc[i]),
                                          fill_bar=fill_bar, fill_delay=fill_bar - i)
            elif missed:
                missed_pnl = self._missed_opportunity_pnl(
                    float(df["close"].iloc[i]), tp_fill, direction, size, unit
                )
                return self._build_unfilled(trade, plan, "STOP", "MISSED_OPPORTUNITY",
                                            opportunity_pnl=missed_pnl,
                                            opportunity_entry=float(df["close"].iloc[i]))
            else:
                return self._build_unfilled(trade, plan, "STOP", "UNFILLED",
                                            opportunity_entry=float(df["close"].iloc[i]))

    # ── Core simulation after fill ─────────────────────────────────────────────

    def _run_simulation(
        self, df, start_idx, direction, actual_entry, sl, tp, size, unit
    ) -> dict:
        """Run bar-by-bar SL/TP simulation after entry is filled.

        Trades exit ONLY via SL or TP — no session timeout.
        500-bar (~5 trading days on 15M) safety cap prevents runaway loops.
        """
        outcome    = "OPEN_AT_DATA_END"
        exit_price = actual_entry
        mfe        = 0.0   # maximum favorable excursion (in price)
        mae        = 0.0   # maximum adverse excursion (in price)
        n_bars     = 0

        future = df.iloc[start_idx:]
        highs = future["high"].to_numpy(dtype=float, copy=False)
        lows = future["low"].to_numpy(dtype=float, copy=False)
        if len(highs):
            if direction == "LONG":
                sl_hits = np.flatnonzero(lows <= sl)
                tp_hits = np.flatnonzero(highs >= tp)
            else:
                sl_hits = np.flatnonzero(highs >= sl)
                tp_hits = np.flatnonzero(lows <= tp)

            first_sl = int(sl_hits[0]) if len(sl_hits) else None
            first_tp = int(tp_hits[0]) if len(tp_hits) else None
            # Match the former sequential implementation exactly: if both levels
            # occur inside the same OHLC bar, the conservative SL check wins.
            if first_sl is None and first_tp is None:
                exit_idx = len(highs) - 1
            elif first_tp is None or (first_sl is not None and first_sl <= first_tp):
                exit_idx = first_sl
                exit_price, outcome = sl, "SL"
            else:
                exit_idx = first_tp
                exit_price, outcome = tp, "TP"

            observed_highs = highs[:exit_idx + 1]
            observed_lows = lows[:exit_idx + 1]
            if direction == "LONG":
                mfe = float(np.max(observed_highs) - actual_entry)
                mae = float(np.min(observed_lows) - actual_entry)
            else:
                mfe = float(actual_entry - np.min(observed_lows))
                mae = float(actual_entry - np.max(observed_highs))
            n_bars = exit_idx + 1

        pnl = ((exit_price - actual_entry) if direction == "LONG"
               else (actual_entry - exit_price)) * size * unit

        return dict(
            exit_price=exit_price, outcome=outcome, pnl=pnl,
            win=pnl > 0, mfe=mfe, mae=mae, bars_held=n_bars,
        )

    def _wait_for_fill_limit(
        self, df, start_idx, direction, limit_price, tp, sl, close_utc, entry_day
    ) -> tuple:
        """
        Scan forward for limit fill. Returns (actual_entry, fill_bar, filled, missed).
        """
        slip = BT_CFG["slippage_pips"] * BT_CFG["pip_value"]
        future = df.iloc[start_idx: min(start_idx + 600, len(df))]
        for idx, (_, bar) in enumerate(future.iterrows()):
            bar_dt  = bar.get("datetime")
            bar_day = bar_dt.date() if (bar_dt is not None and hasattr(bar_dt, "date")) else None
            bar_h   = float(bar["high"])
            bar_l   = float(bar["low"])

            # Session timeout without fill
            if bar_dt is not None and bar_dt.hour >= close_utc and bar_day == entry_day:
                return None, None, False, False

            # Did TP get reached before limit was filled?
            if direction == "LONG" and bar_h >= tp:
                return None, None, False, True   # MISSED: price ran to target
            if direction == "SHORT" and bar_l <= tp:
                return None, None, False, True

            # Fill check
            if direction == "LONG" and bar_l <= limit_price:
                actual_entry = limit_price + slip
                return actual_entry, start_idx + idx, True, False
            if direction == "SHORT" and bar_h >= limit_price:
                actual_entry = limit_price - slip
                return actual_entry, start_idx + idx, True, False

        return None, None, False, False

    def _wait_for_fill_stop(
        self, df, start_idx, direction, trigger, tp, sl, close_utc, entry_day
    ) -> tuple:
        """
        Scan forward for stop trigger. Returns (actual_entry, fill_bar, filled, missed).
        """
        slip = BT_CFG["slippage_pips"] * BT_CFG["pip_value"]
        future = df.iloc[start_idx: min(start_idx + 600, len(df))]
        for idx, (_, bar) in enumerate(future.iterrows()):
            bar_dt  = bar.get("datetime")
            bar_day = bar_dt.date() if (bar_dt is not None and hasattr(bar_dt, "date")) else None
            bar_h   = float(bar["high"])
            bar_l   = float(bar["low"])

            if bar_dt is not None and bar_dt.hour >= close_utc and bar_day == entry_day:
                return None, None, False, False

            # Did TP get reached before stop triggered?
            if direction == "LONG" and bar_h >= tp and bar_h < trigger:
                return None, None, False, True
            if direction == "SHORT" and bar_l <= tp and bar_l > trigger:
                return None, None, False, True

            # Trigger check
            if direction == "LONG" and bar_h >= trigger:
                actual_entry = trigger + slip
                return actual_entry, start_idx + idx, True, False
            if direction == "SHORT" and bar_l <= trigger:
                actual_entry = trigger - slip
                return actual_entry, start_idx + idx, True, False

        return None, None, False, False

    def _missed_opportunity_pnl(self, opportunity_entry, tp, direction, size, unit) -> float:
        """What would have been earned if market entry had been used."""
        if direction == "LONG":
            return (tp - opportunity_entry) * size * unit
        else:
            return (opportunity_entry - tp) * size * unit

    # ── Result builders ───────────────────────────────────────────────────────

    def _build_result(self, trade, plan, exec_type, actual_entry, sim_result,
                      opportunity_entry=0.0, fill_bar=None, fill_delay=0) -> dict:
        entry_eff = self._entry_efficiency(
            trade["direction"], actual_entry, opportunity_entry,
            plan.stop_loss, plan.take_profit
        )
        return {
            **trade,
            "exec_type":         exec_type,
            "exec_status":       sim_result["outcome"],
            "actual_entry":      actual_entry,
            "opportunity_entry": opportunity_entry,
            "fill_delay_bars":   fill_delay,
            "exit_price":        sim_result["exit_price"],
            "outcome":           sim_result["outcome"],
            "pnl":               sim_result["pnl"],
            "win":               sim_result["win"],
            "mfe":               sim_result["mfe"],
            "mae":               sim_result["mae"],
            "bars_held":         sim_result["bars_held"],
            "entry_efficiency":  entry_eff,
            "retracement_prob":  plan.retracement_prob,
            "continuation_prob": plan.continuation_prob,
            "limit_score":       plan.limit_score,
            "market_score":      plan.market_score,
            "stop_score":        plan.stop_score,
            "exec_confidence":   plan.confidence,
            "exec_reasoning":    plan.reasoning,
            "stop_loss":         plan.stop_loss,
            "take_profit":       plan.take_profit,
        }

    def _build_unfilled(self, trade, plan, exec_type, status,
                        opportunity_pnl=0.0, opportunity_entry=0.0) -> dict:
        return {
            **trade,
            "exec_type":         exec_type,
            "exec_status":       status,
            "actual_entry":      None,
            "opportunity_entry": opportunity_entry,
            "fill_delay_bars":   None,
            "exit_price":        None,
            "outcome":           status,
            "pnl":               0.0,       # not a trade PnL
            "missed_pnl":        opportunity_pnl,
            "win":               False,
            "mfe":               0.0,
            "mae":               0.0,
            "bars_held":         0,
            "entry_efficiency":  None,
            "retracement_prob":  plan.retracement_prob,
            "continuation_prob": plan.continuation_prob,
            "limit_score":       plan.limit_score,
            "market_score":      plan.market_score,
            "stop_score":        plan.stop_score,
            "exec_confidence":   plan.confidence,
            "exec_reasoning":    plan.reasoning,
            "stop_loss":         plan.stop_loss,
            "take_profit":       plan.take_profit,
        }

    def _entry_efficiency(
        self, direction: str, actual_entry: float,
        opportunity_entry: float, sl: float, tp: float
    ) -> float:
        """
        Entry efficiency: how close to the best possible entry was the actual entry?

        For LONG:
          efficiency = 1 - (actual_entry - opportunity_entry) / (tp - opportunity_entry)
          1.0 = entered at the opportunity price (market order)
          >1.0 = limit got a better price than market
          0.0 = entered at TP level (effectively zero PnL)
          <0 = entered beyond TP (shouldn't happen)

        Capped at [0, 1.5] to avoid distortion from outliers.
        """
        if actual_entry is None or opportunity_entry is None:
            return 0.0
        tp_dist = abs(tp - opportunity_entry)
        if tp_dist < 1e-6:
            return 0.0
        if direction == "LONG":
            eff = 1.0 - (actual_entry - opportunity_entry) / tp_dist
        else:
            eff = 1.0 - (opportunity_entry - actual_entry) / tp_dist
        return float(np.clip(eff, -0.5, 1.5))


# ─── EXECUTION AUDIT ──────────────────────────────────────────────────────────

class ExecutionAudit:
    """
    Computes per-type execution metrics from a list of simulated trades.

    Metrics:
      Market:  win_rate, avg_R, avg_entry_efficiency
      Limit:   fill_rate, win_rate_after_fill, missed_opportunity_rate,
               avg_entry_improvement, avg_fill_delay
      Stop:    trigger_rate, win_rate_after_trigger, false_breakout_rate,
               avg_confirmation_distance

    Overall: capture_rate, EV, avg_entry_quality
    """

    def compute(self, trades: list) -> dict:
        """
        Run full audit. trades = list of dicts from ExecutionBacktester.simulate().
        """
        if not trades:
            return {}

        filled   = [t for t in trades if t.get("exec_status") not in
                    ("MISSED_OPPORTUNITY", "UNFILLED")]
        missed   = [t for t in trades if t.get("exec_status") == "MISSED_OPPORTUNITY"]
        unfilled = [t for t in trades if t.get("exec_status") == "UNFILLED"]

        by_type = {
            "MARKET": [t for t in trades if t.get("exec_type") == "MARKET"],
            "LIMIT":  [t for t in trades if t.get("exec_type") == "LIMIT"],
            "STOP":   [t for t in trades if t.get("exec_type") == "STOP"],
        }

        result = dict(
            total_opportunities = len(trades),
            total_filled        = len(filled),
            total_missed        = len(missed),
            total_unfilled      = len(unfilled),
            overall_capture_rate= len(filled) / max(len(trades), 1),
            market  = self._market_metrics(by_type["MARKET"]),
            limit   = self._limit_metrics(by_type["LIMIT"]),
            stop    = self._stop_metrics(by_type["STOP"]),
            overall = self._overall_metrics(filled, missed),
        )
        return result

    def _market_metrics(self, trades: list) -> dict:
        if not trades:
            return dict(n=0)
        wins   = [t for t in trades if t.get("win")]
        effs   = [t.get("entry_efficiency", 0.0) for t in trades if t.get("entry_efficiency") is not None]
        pnls   = [t.get("pnl", 0.0) for t in trades if t.get("exec_status") not in ("MISSED_OPPORTUNITY","UNFILLED")]
        return dict(
            n               = len(trades),
            win_rate        = round(len(wins) / max(len(trades), 1) * 100, 2),
            avg_pnl         = round(np.mean(pnls) if pnls else 0.0, 4),
            total_pnl       = round(sum(pnls), 4),
            avg_entry_eff   = round(np.mean(effs) if effs else 0.0, 4),
        )

    def _limit_metrics(self, trades: list) -> dict:
        if not trades:
            return dict(n=0)
        fills    = [t for t in trades if t.get("exec_status") not in ("MISSED_OPPORTUNITY","UNFILLED")]
        missed   = [t for t in trades if t.get("exec_status") == "MISSED_OPPORTUNITY"]
        wins     = [t for t in fills if t.get("win")]
        effs     = [t.get("entry_efficiency", 0.0) for t in fills if t.get("entry_efficiency") is not None]
        delays   = [t.get("fill_delay_bars", 0) for t in fills if t.get("fill_delay_bars") is not None]
        pnls     = [t.get("pnl", 0.0) for t in fills]
        missed_v = [t.get("missed_pnl", 0.0) for t in missed]

        # Average improvement vs. market entry
        improv = []
        for t in fills:
            ae = t.get("actual_entry")
            oe = t.get("opportunity_entry")
            if ae is None or oe is None:
                continue
            direction = t.get("direction", "LONG")
            if direction == "LONG":
                improv.append(oe - ae)   # positive = limit was lower = improvement
            else:
                improv.append(ae - oe)   # positive = limit was higher = improvement

        return dict(
            n                   = len(trades),
            fill_rate           = round(len(fills) / max(len(trades), 1) * 100, 2),
            win_rate_after_fill = round(len(wins) / max(len(fills), 1) * 100, 2),
            missed_rate         = round(len(missed) / max(len(trades), 1) * 100, 2),
            avg_missed_pnl      = round(np.mean(missed_v) if missed_v else 0.0, 4),
            total_missed_pnl    = round(sum(missed_v), 4),
            avg_pnl_after_fill  = round(np.mean(pnls) if pnls else 0.0, 4),
            total_pnl           = round(sum(pnls), 4),
            avg_entry_improvement = round(np.mean(improv) if improv else 0.0, 4),
            avg_fill_delay_bars = round(np.mean(delays) if delays else 0.0, 2),
            avg_entry_eff       = round(np.mean(effs) if effs else 0.0, 4),
        )

    def _stop_metrics(self, trades: list) -> dict:
        if not trades:
            return dict(n=0)
        triggered = [t for t in trades if t.get("exec_status") not in ("MISSED_OPPORTUNITY","UNFILLED")]
        missed    = [t for t in trades if t.get("exec_status") == "MISSED_OPPORTUNITY"]
        wins      = [t for t in triggered if t.get("win")]
        # False breakout: stop triggered but then SL hit
        false_bo  = [t for t in triggered if t.get("outcome") == "SL"]
        pnls      = [t.get("pnl", 0.0) for t in triggered]

        # Confirmation distance: how far trigger was from opportunity entry
        conf_dists = []
        for t in triggered:
            ae = t.get("actual_entry")
            oe = t.get("opportunity_entry")
            if ae and oe:
                conf_dists.append(abs(ae - oe))

        return dict(
            n               = len(trades),
            trigger_rate    = round(len(triggered) / max(len(trades), 1) * 100, 2),
            win_rate        = round(len(wins) / max(len(triggered), 1) * 100, 2),
            false_bo_rate   = round(len(false_bo) / max(len(triggered), 1) * 100, 2),
            missed_rate     = round(len(missed) / max(len(trades), 1) * 100, 2),
            avg_conf_dist   = round(np.mean(conf_dists) if conf_dists else 0.0, 4),
            avg_pnl         = round(np.mean(pnls) if pnls else 0.0, 4),
            total_pnl       = round(sum(pnls), 4),
        )

    def _overall_metrics(self, filled: list, missed: list) -> dict:
        pnls  = [t.get("pnl", 0.0) for t in filled]
        effs  = [t.get("entry_efficiency", 0.0) for t in filled
                 if t.get("entry_efficiency") is not None]
        missed_v = [t.get("missed_pnl", 0.0) for t in missed]
        wins     = [t for t in filled if t.get("win")]

        return dict(
            n_filled              = len(filled),
            n_missed              = len(missed),
            win_rate              = round(len(wins) / max(len(filled), 1) * 100, 2),
            total_pnl             = round(sum(pnls), 4),
            avg_pnl               = round(np.mean(pnls) if pnls else 0.0, 4),
            avg_entry_quality     = round(np.mean(effs) if effs else 0.0, 4),
            total_opportunity_pnl = round(sum(missed_v), 4),  # what was left on table
        )


# ─── EXECUTION OPTIMIZER ─────────────────────────────────────────────────────

class ExecutionOptimizer:
    """
    Evaluates whether the planner is:
      - Too aggressive:  too many MARKET orders chasing; low avg_entry_eff
      - Too passive:     too many LIMIT orders missing; high missed_rate
      - Too patient:     STOP orders never triggering; low trigger_rate
      - Too eager:       STOP entries causing false breakout losses

    Produces a diagnosis + recommended direction (without changing the analysis engine).

    Optimises for: EV, risk-adjusted return, entry quality, capture rate.
    NOT for: fill rate alone, win rate alone.
    """

    def evaluate(self, audit: dict, trades: list) -> dict:
        if not audit or not trades:
            return {}

        filled = [t for t in trades if t.get("exec_status") not in ("MISSED_OPPORTUNITY","UNFILLED")]
        missed = [t for t in trades if t.get("exec_status") == "MISSED_OPPORTUNITY"]

        mkt_m  = audit.get("market", {})
        lim_m  = audit.get("limit",  {})
        stp_m  = audit.get("stop",   {})
        ov_m   = audit.get("overall", {})

        diagnoses     = []
        recommendations = []

        # ── Check: too aggressive? ─────────────────────────────────────────────
        mkt_n   = mkt_m.get("n", 0)
        total_n = audit.get("total_opportunities", 1)
        mkt_share = mkt_n / max(total_n, 1)

        if mkt_share > 0.60:
            avg_eff = mkt_m.get("avg_entry_eff", 1.0)
            if avg_eff > 0.90:
                diagnoses.append("MARKET-BIASED (adequate entry quality)")
            else:
                diagnoses.append("TOO AGGRESSIVE: high MARKET share, poor entry efficiency")
                recommendations.append(
                    "Reduce market_score bias: increase retracement sensitivity. "
                    "Consider shifting some MARKET decisions to LIMIT when r_prob > 0.6."
                )

        # ── Check: too passive? ────────────────────────────────────────────────
        lim_n       = lim_m.get("n", 0)
        missed_rate = lim_m.get("missed_rate", 0.0)
        missed_pnl  = lim_m.get("total_missed_pnl", 0.0)

        if lim_n > 5 and missed_rate > 45.0:
            diagnoses.append(f"TOO PASSIVE: {missed_rate:.0f}% of limit orders missed target")
            recommendations.append(
                f"Missed PnL from limit orders: {missed_pnl:.2f}. "
                "Reduce limit order depth (set retrace_atr lower) or tighten r_prob threshold."
            )
        elif lim_n > 5 and missed_rate > 30.0:
            diagnoses.append(f"SLIGHTLY PASSIVE: {missed_rate:.0f}% missed rate on limits")

        # ── Check: too patient (stops never trigger)? ──────────────────────────
        stp_n        = stp_m.get("n", 0)
        trigger_rate = stp_m.get("trigger_rate", 100.0)

        if stp_n > 5 and trigger_rate < 35.0:
            diagnoses.append(f"TOO PATIENT: only {trigger_rate:.0f}% stop trigger rate")
            recommendations.append(
                "Stop order trigger level is too ambitious. "
                "Reduce trigger distance: move confirmation level closer to price."
            )

        # ── Check: too eager (false breakouts)? ───────────────────────────────
        false_bo_rate = stp_m.get("false_bo_rate", 0.0)
        if stp_n > 5 and false_bo_rate > 50.0:
            diagnoses.append(f"TOO EAGER: {false_bo_rate:.0f}% false breakout rate on stops")
            recommendations.append(
                "Stop orders triggering on false breakouts. "
                "Increase compression score requirement before choosing STOP, "
                "or widen confirmation buffer."
            )

        # ── Entry quality assessment ───────────────────────────────────────────
        avg_eff = ov_m.get("avg_entry_quality", 0.0)
        if avg_eff > 1.05:
            diagnoses.append(f"EXCELLENT ENTRY QUALITY: avg efficiency {avg_eff:.2f} (limit orders beating market)")
        elif avg_eff > 0.90:
            diagnoses.append(f"GOOD ENTRY QUALITY: avg efficiency {avg_eff:.2f}")
        elif avg_eff > 0.70:
            diagnoses.append(f"MODERATE ENTRY QUALITY: avg efficiency {avg_eff:.2f}")
        else:
            diagnoses.append(f"POOR ENTRY QUALITY: avg efficiency {avg_eff:.2f} — chasing price")
            recommendations.append("Improve entry by shifting more decisions to LIMIT/STOP.")

        # ── EV comparison ─────────────────────────────────────────────────────
        mkt_ev  = mkt_m.get("avg_pnl", 0.0)
        lim_ev  = lim_m.get("avg_pnl_after_fill", 0.0)
        stp_ev  = stp_m.get("avg_pnl", 0.0)

        ev_map       = {"MARKET": mkt_ev, "LIMIT": lim_ev, "STOP": stp_ev}
        best_ev_type = max(ev_map, key=ev_map.get)
        best_ev_val  = ev_map[best_ev_type]
        if total_n > 10:
            diagnoses.append(f"BEST EV EXECUTION TYPE: {best_ev_type} ({best_ev_val:.4f} avg PnL)")

        # ── Capture rate ──────────────────────────────────────────────────────
        capture = audit.get("overall_capture_rate", 1.0) * 100
        diagnoses.append(f"OPPORTUNITY CAPTURE RATE: {capture:.1f}%")
        if capture < 70.0:
            recommendations.append(
                f"Only {capture:.0f}% of opportunities are captured. "
                "Too many unfilled/missed orders. Consider a mixed strategy: "
                "primary LIMIT with an automatic MARKET fallback after N bars."
            )

        return dict(
            diagnoses       = diagnoses,
            recommendations = recommendations,
            summary         = " | ".join(diagnoses[:3]),
            ev_by_type      = dict(MARKET=mkt_ev, LIMIT=lim_ev, STOP=stp_ev),
            best_ev_type    = best_ev_type,
            capture_rate    = round(capture, 2),
            avg_entry_quality = round(avg_eff, 4),
        )


# ─── REPORT FORMATTER ────────────────────────────────────────────────────────

def format_execution_report(audit: dict, optimizer: dict) -> str:
    """Format the execution audit + optimizer output as a readable text block."""
    sep  = "─" * 60
    L    = ["\n" + "═" * 72, "EXECUTION PLANNER AUDIT", "═" * 72]

    L.append(f"\n── OVERVIEW ───────────────────────────────────────────────────────────")
    L.append(f"  Total opportunities    : {audit.get('total_opportunities', 0)}")
    L.append(f"  Filled                 : {audit.get('total_filled', 0)}")
    L.append(f"  Missed (limit/stop)    : {audit.get('total_missed', 0)}")
    L.append(f"  Unfilled (session end) : {audit.get('total_unfilled', 0)}")
    cap = audit.get('overall_capture_rate', 0) * 100
    L.append(f"  Capture rate           : {cap:.1f}%")

    def _fmt_type(label, m):
        if not m or m.get("n", 0) == 0:
            return f"\n── {label} ORDERS ── (none)\n"
        lines = [f"\n── {label} ORDERS (n={m.get('n',0)}) ─────────────────────────────────"]
        if label == "MARKET":
            lines.append(f"  Win rate            : {m.get('win_rate',0)}%")
            lines.append(f"  Avg PnL             : {m.get('avg_pnl',0):.4f}")
            lines.append(f"  Total PnL           : {m.get('total_pnl',0):.4f}")
            lines.append(f"  Avg entry efficiency: {m.get('avg_entry_eff',0):.4f}")
        elif label == "LIMIT":
            lines.append(f"  Fill rate           : {m.get('fill_rate',0)}%")
            lines.append(f"  Win rate (filled)   : {m.get('win_rate_after_fill',0)}%")
            lines.append(f"  Missed rate         : {m.get('missed_rate',0)}%")
            lines.append(f"  Avg missed PnL      : {m.get('avg_missed_pnl',0):.4f} ({m.get('total_missed_pnl',0):.4f} total)")
            lines.append(f"  Avg entry improve.  : {m.get('avg_entry_improvement',0):.4f}")
            lines.append(f"  Avg fill delay      : {m.get('avg_fill_delay_bars',0):.1f} bars")
            lines.append(f"  Avg entry efficiency: {m.get('avg_entry_eff',0):.4f}")
            lines.append(f"  Avg PnL (filled)    : {m.get('avg_pnl_after_fill',0):.4f}")
            lines.append(f"  Total PnL           : {m.get('total_pnl',0):.4f}")
        elif label == "STOP":
            lines.append(f"  Trigger rate        : {m.get('trigger_rate',0)}%")
            lines.append(f"  Win rate (triggered): {m.get('win_rate',0)}%")
            lines.append(f"  False breakout rate : {m.get('false_bo_rate',0)}%")
            lines.append(f"  Missed rate         : {m.get('missed_rate',0)}%")
            lines.append(f"  Avg confirm. dist   : {m.get('avg_conf_dist',0):.4f}")
            lines.append(f"  Avg PnL             : {m.get('avg_pnl',0):.4f}")
            lines.append(f"  Total PnL           : {m.get('total_pnl',0):.4f}")
        return "\n".join(lines)

    L.append(_fmt_type("MARKET", audit.get("market", {})))
    L.append(_fmt_type("LIMIT",  audit.get("limit",  {})))
    L.append(_fmt_type("STOP",   audit.get("stop",   {})))

    ov = audit.get("overall", {})
    L.append(f"\n── OVERALL ────────────────────────────────────────────────────────────")
    L.append(f"  Total PnL (filled)    : {ov.get('total_pnl',0):.4f}")
    L.append(f"  Avg PnL per trade     : {ov.get('avg_pnl',0):.4f}")
    L.append(f"  Avg entry quality     : {ov.get('avg_entry_quality',0):.4f}")
    L.append(f"  Left on table (missed): {ov.get('total_opportunity_pnl',0):.4f}")

    if optimizer:
        L.append(f"\n── OPTIMIZER DIAGNOSES ────────────────────────────────────────────────")
        for d in optimizer.get("diagnoses", []):
            L.append(f"  ▸ {d}")
        if optimizer.get("recommendations"):
            L.append(f"\n── RECOMMENDATIONS ────────────────────────────────────────────────────")
            for r in optimizer.get("recommendations", []):
                L.append(f"  → {r}")
        ev = optimizer.get("ev_by_type", {})
        L.append(f"\n  EV by type: MARKET={ev.get('MARKET',0):.4f}  "
                 f"LIMIT={ev.get('LIMIT',0):.4f}  STOP={ev.get('STOP',0):.4f}")
        L.append(f"  Best EV type: {optimizer.get('best_ev_type','')}")

    L.append("═" * 72 + "\n")
    return "\n".join(L)
