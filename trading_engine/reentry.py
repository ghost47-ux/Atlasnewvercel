"""
reentry.py — Re-Entry / Pyramiding-Continuation Engine.

Works ON TOP of existing CRT/APA/Baseline strategy engines.
Purpose: AFTER Atlas has established a valid directional thesis, identify
NEW HIGH-QUALITY ENTRY OPPORTUNITIES when price temporarily retraces
and then resumes the same direction.

Key concepts:
  - Campaign: persistent directional thesis state (BULLISH/BEARISH/...)
  - Displacement: meaningful directional leg after which retracement creates opportunity
  - Retracement: controlled pullback against the campaign direction
  - Re-Entry: new structural entry within an active campaign
  - Invalidation: can be ENTRY-level (single re-entry) or CAMPAIGN-level (thesis dead)

Design principles (from spec):
  - Missing evidence weakens, contradictory evidence penalizes, invalidation kills
  - Pattern equivalence: behavioral equivalence, not exact geometry
  - Contextual compensation: strong evidence offsets missing secondary evidence
  - WATCH state: developing setups persist across candles
  - Campaign ≠ blind direction lock
"""
from __future__ import annotations

from enum import Enum
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd

try:
    from . import utils as U
except ImportError:
    U = None


class CampaignState(Enum):
    NONE = "NONE"
    BULLISH = "CAMPAIGN_BULLISH"
    BEARISH = "CAMPAIGN_BEARISH"
    PAUSED = "CAMPAIGN_PAUSED"
    INVALIDATED = "CAMPAIGN_INVALIDATED"
    EXPIRED = "CAMPAIGN_EXPIRED"


class RetracementType(Enum):
    CONTROLLED = "CONTROLLED"
    DEEP = "DEEP"
    AGGRESSIVE = "AGGRESSIVE"
    POTENTIAL_REVERSAL = "POTENTIAL_REVERSAL"


class DisplacementQuality(Enum):
    WEAK = 0
    MODERATE = 1
    STRONG = 2
    EXCEPTIONAL = 3


class ReentryState(Enum):
    WATCHING = "REENTRY_WATCHING"
    APPROACHING = "REENTRY_APPROACHING"
    READY = "REENTRY_READY"
    FILLED = "REENTRY_FILLED"
    CANCELLED = "REENTRY_CANCELLED"
    INVALIDATED = "REENTRY_INVALIDATED"


class Campaign:
    """Persistent directional thesis state."""

    def __init__(self, direction: str, origin: str, strategy_source: str,
                 entry_price: float, stop_loss: float, target: float,
                 htf_bias: float, bar_idx: int):
        self.direction = direction          # "LONG" or "SHORT"
        self.origin = origin                # "CRT", "APA", "BASELINE", etc.
        self.strategy_source = strategy_source
        self.initial_entry = entry_price
        self.initial_sl = stop_loss
        self.initial_target = target
        self.htf_bias = htf_bias
        self.start_bar = bar_idx

        # Campaign lifecycle
        self.state = CampaignState.BULLISH if direction == "LONG" \
            else CampaignState.BEARISH
        self.reentry_count = 0
        self.campaign_age = 0
        self.current_confidence = 1.0
        self.current_structure_quality = 0.5

        # Displacement tracking
        self.last_displacement_bar = bar_idx
        self.last_displacement_direction = direction
        self.last_displacement_quality = 0.5
        self.cumulative_extension = 0.0

        # Retracement tracking
        self.retracement_type = None
        self.retracement_start_bar = None

        # Zone tracking
        self.active_POIs: List[dict] = []
        self.used_POIs: List[float] = []
        self.invalidated_zones: List[float] = []

        # Exhaustion
        self.exhaustion_score = 0.0

    def is_active(self) -> bool:
        return self.state in (CampaignState.BULLISH, CampaignState.BEARISH)

    def invalidate(self):
        self.state = CampaignState.INVALIDATED

    def pause(self):
        self.state = CampaignState.PAUSED

    def age(self):
        self.campaign_age += 1
        # Gradual confidence decay
        self.current_confidence *= 0.995

    def record_reentry(self):
        self.reentry_count += 1


class ReentryCandidate:
    """A pending re-entry opportunity."""

    def __init__(self, campaign: Campaign, entry_price: float,
                 stop_loss: float, target: float, direction: str,
                 reentry_type: str, poi: float, bar_idx: int):
        self.campaign = campaign
        self.entry_price = entry_price
        self.stop_loss = stop_loss
        self.target = target
        self.direction = direction
        self.reentry_type = reentry_type
        self.poi = poi
        self.bar_idx = bar_idx
        self.state = ReentryState.WATCHING
        self.score = 0.0
        self.evidence: Dict[str, Any] = {}
        self.rejection_reasons: List[str] = []

    @property
    def rr(self) -> float:
        risk = abs(self.entry_price - self.stop_loss)
        if risk < 1e-9:
            return 0.0
        return abs(self.target - self.entry_price) / risk

    def to_signal_dict(self, df, i, main_reg, sub_clf) -> Optional[dict]:
        """Convert to the standard signal dict format used by select_daily_trade."""
        if self.state != ReentryState.READY:
            return None

        atr = 1.0
        try:
            atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
        except Exception:
            pass

        bar_time = None
        try:
            bar_time = df["datetime"].iloc[i] if "datetime" in df.columns else None
        except Exception:
            pass

        # TRIGGER-BAR TIMING (Sep 22 audit — 16:15 lesson): when the bar
        # that promotes this candidate CLOSED AGAINST the trade (the 16:15
        # RE_ENTRY went MARKET into a shallow drift-down and the next bar's
        # expansion stopped it instantly, MFE 0.00), the honest execution is
        # the campaign POI itself — a LIMIT at the structural level with the
        # re-entry's own stop (which sits beyond the POI). A continuation
        # entry without any rejection yet is the falling-knife pattern the
        # build prompt names; the POI limit means the fill only happens when
        # price actually returns to the structure. MARKET is kept when the
        # trigger bar closed in favor (rejection already happened — the
        # bounce is live).
        entry = float(self.entry_price)
        order_type = "MARKET"
        try:
            _tc = float(df["close"].iloc[i])
            _against = ((self.direction == "LONG" and _tc < float(df["open"].iloc[i]))
                        or (self.direction == "SHORT" and _tc > float(df["open"].iloc[i])))
            if _against:
                order_type = "LIMIT_POI"
                entry = float(self.poi)  # rest at the structural POI
        except Exception:
            pass

        return dict(
            bar_idx=int(i),
            bar_time=bar_time,
            direction=self.direction,
            entry_price=entry,
            stop_loss=self.stop_loss,
            take_profit=self.target,
            tp_fill_wait=self.target,
            position_size=0.02,
            order_type=order_type,
            exec_kind=("LIMIT" if order_type == "LIMIT_POI" else "MARKET"),
            execution_type=("LIMIT" if order_type == "LIMIT_POI" else "MARKET"),
            composite=self.score * 100.0,
            abs_composite=self.score * 100.0,
            opportunity_score=self.score,
            setup_tier="B",
            setup_scenario="RE_ENTRY_" + self.reentry_type,
            forced_low_confidence=False,
            degenerate_forced=False,
            used_structural_tp=True,
            setup_state="SCORED",
            setup_quality=int(round(self.score * 6)),
            zone_type="REENTRY",
            sweep_type="RE_ENTRY_" + self.reentry_type,
            sweep_reclaim=False,
            main_regime=main_reg,
            sub_classifier=sub_clf,
            regime_score=self.score,
            session_label="",
            rejection_long=0.0,
            rejection_short=0.0,
            rejection_label="",
            acceptance_long=0.0,
            acceptance_short=0.0,
            momentum_label="",
            exhaustion_label="",
            exhaustion_long=0.3,
            exhaustion_short=0.3,
            compression_label="",
            expansion_label="",
            expansion_long=0.0,
            expansion_short=0.0,
            timing=0.5,
            struct_label="REENTRY",
            structure_score=0.0,
            character_score=0.0,
            location_score=0.0,
            liquidity_score=0.0,
            exhaustion_score=0.0,
            long_penalty=1.0,
            short_penalty=1.0,
            narrative_mult=1.0,
            htf_slope=self.campaign.htf_bias,
            scorer_sub_clf=sub_clf,
            exhaustion_flipped=False,
            exhaustion_detected=False,
            enh_note="setup_path=RE_ENTRY_" + self.reentry_type,
            enh_entry_hint="RE_ENTRY",
            enh_target_src="REENTRY_STRUCTURE",
            enh_narrative="",
            enh_chase=False,
            enh_htfopen_setup=False,
            setup_path="RE_ENTRY_" + self.reentry_type,
            htf_bias_at_signal=self.campaign.direction,
            confluence_type=self.reentry_type,
            structural_rr=round(self.rr, 3),
            structural_defect_log=[],
            crt_entry_level=self.entry_price,
            reentry_number=self.campaign.reentry_count,
            campaign_id=id(self.campaign),
            signal_type="RE_ENTRY",
            strategy_source=self.campaign.strategy_source,
        )


class ReentryEngine:
    """
    Re-Entry / Pyramiding-Continuation Engine.

    Manages directional campaigns and identifies continuation entries
    after displacement + retracement within an active campaign.

    Works on every M15 decision cycle:
      1. Update campaign state
      2. Detect displacement legs
      3. Detect retracement
      4. Search for re-entry locations
      5. Score candidates
      6. Kill invalidated candidates
      7. Promote strong candidates
    """

    def __init__(self, max_reentries: int = 5):
        self.campaign: Optional[Campaign] = None
        self.pending_candidates: List[ReentryCandidate] = []
        self.max_reentries = max_reentries
        self._history: List[dict] = []

    def start_campaign(self, direction: str, strategy_source: str,
                       entry_price: float, stop_loss: float, target: float,
                       htf_bias: float, bar_idx: int, origin: str = "INITIAL"):
        """Begin a new directional campaign."""
        self.campaign = Campaign(
            direction=direction,
            origin=origin,
            strategy_source=strategy_source,
            entry_price=entry_price,
            stop_loss=stop_loss,
            target=target,
            htf_bias=htf_bias,
            bar_idx=bar_idx,
        )
        self.pending_candidates.clear()

    def update(self, df: pd.DataFrame, i: int, htf_slope_pct: float,
               registry=None) -> Optional[ReentryCandidate]:
        """
        Main cycle update. Returns a ready re-entry candidate, or None.

        Called on every M15 bar after the primary CRT/APA/baseline
        decision has been made.
        """
        if self.campaign is None or not self.campaign.is_active():
            return None
        if i < 0 or i >= len(df):
            return None

        self.campaign.age()
        self._check_invalidation(df, i, htf_slope_pct)
        if not self.campaign.is_active():
            return None

        # Exhaustion protection
        self._update_exhaustion(df, i)
        if self.campaign.exhaustion_score > 0.75:
            self.campaign.pause()
            return None

        # Limit re-entries based on campaign age/extension
        if self.campaign.reentry_count >= self.max_reentries:
            return None

        # Detect displacement
        disp_quality = self._detect_displacement(df, i)
        if disp_quality is not None:
            self.campaign.last_displacement_bar = i
            self.campaign.last_displacement_quality = disp_quality
            self.campaign.last_displacement_direction = \
                "LONG" if float(df["close"].iloc[i]) > float(df["open"].iloc[i]) else "SHORT"
            self.pending_candidates.clear()  # fresh candidates after new displacement

        # Only look for re-entries AFTER a displacement leg
        bars_since_disp = i - self.campaign.last_displacement_bar
        if bars_since_disp < 2:
            return None

        # Detect retracement
        ret_type = self._detect_retracement(df, i)
        if ret_type is None or ret_type == RetracementType.POTENTIAL_REVERSAL:
            return None
        self.campaign.retracement_type = ret_type

        # Score existing pending candidates
        for cand in self.pending_candidates:
            self._score_candidate(cand, df, i, htf_slope_pct, registry)

        # Check if any candidate is ready
        for cand in self.pending_candidates:
            if cand.state == ReentryState.READY and cand.score >= 0.45:
                return cand

        # Look for new re-entry locations
        new_cand = self._find_reentry_location(df, i, htf_slope_pct, registry)
        if new_cand is not None:
            self.pending_candidates.append(new_cand)
            self._score_candidate(new_cand, df, i, htf_slope_pct, registry)
            if new_cand.state == ReentryState.READY and new_cand.score >= 0.45:
                return new_cand

        return None

    def probe_reentry(self, df: pd.DataFrame, i: int, htf_slope_pct: float,
                      registry=None, min_score: float = 0.20,
                      **hints) -> Optional[ReentryCandidate]:
        """Geometry probe for a caller that already has the event in hand.

        `update()` is the cycle driver: it wants a fresh displacement and a
        clean retracement read before it looks for a location, which is right
        for the live loop but wrong for the plays layer -- that layer calls
        this on the exact bar where a swept base was reclaimed, with the
        campaign seeded right there.  The campaign lifecycle is still enforced
        (active, thesis not invalidated, not exhausted, inside the re-entry
        budget, retracement not reading as a reversal) and the same location
        and scoring machinery does the geometry; only the displacement timing
        gate is skipped.

        `hints` are passed through to `_find_reentry_location`
        (poi_hint / stop_hint / target_hint / min_rr).
        """
        try:
            if self.campaign is None or not self.campaign.is_active():
                return None
            if not (0 <= i < len(df)):
                return None
            self._check_invalidation(df, i, htf_slope_pct)
            if not self.campaign.is_active():
                return None
            self._update_exhaustion(df, i)
            if self.campaign.exhaustion_score > 0.75:
                self.campaign.pause()
                return None
            if self.campaign.reentry_count >= self.max_reentries:
                return None
            ret_type = self._detect_retracement(df, i)
            if ret_type is None or ret_type == RetracementType.POTENTIAL_REVERSAL:
                return None
            cand = self._find_reentry_location(df, i, htf_slope_pct, registry,
                                               **hints)
            if cand is None:
                return None
            self._score_candidate(cand, df, i, htf_slope_pct, registry)
            if cand.score < float(min_score):
                return None
            cand.state = ReentryState.READY
            return cand
        except Exception:
            return None

    def _check_invalidation(self, df, i, htf_slope_pct):
        """Check if the campaign thesis is invalidated."""
        campaign = self.campaign
        if not campaign.is_active():
            return

        # HTF direction reversal
        if htf_slope_pct is not None:
            if campaign.direction == "LONG" and htf_slope_pct < 0.35:
                campaign.invalidate()
                return
            if campaign.direction == "SHORT" and htf_slope_pct > 0.65:
                campaign.invalidate()
                return

        # Structural invalidation: price moved too far against the campaign
        try:
            close = float(df["close"].iloc[i])
            atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
            # If price has been beyond initial SL for multiple bars, campaign is dead
            if campaign.direction == "LONG" and close < campaign.initial_sl - 0.5 * atr:
                campaign.invalidate()
            elif campaign.direction == "SHORT" and close > campaign.initial_sl + 0.5 * atr:
                campaign.invalidate()
        except Exception:
            pass

    def _detect_displacement(self, df, i) -> Optional[float]:
        """Detect a meaningful directional displacement leg.
        Returns quality score (0-1) or None if no displacement."""
        if i < 3:
            return None
        try:
            close = float(df["close"].iloc[i])
            open_ = float(df["open"].iloc[i])
            atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0

            body = abs(close - open_)
            body_ratio = body / (atr + 1e-9)

            # Check for strong directional candle
            if body_ratio < 0.3:
                return None

            # Direction must match campaign
            candle_dir = "LONG" if close > open_ else "SHORT"
            if candle_dir != self.campaign.direction:
                return None

            # The M15 bar is the latest closed evidence.  Reading i+1 here
            # made the displacement score clairvoyant at decision time.
            # Quality classification
            if body_ratio >= 1.5:
                return min(1.0, body_ratio / 2.0)
            elif body_ratio >= 0.8:
                return 0.6
            else:
                return 0.3
        except Exception:
            return None

    def _detect_retracement(self, df, i) -> Optional[RetracementType]:
        """Detect if price is retracing against the campaign direction."""
        if i < 5:
            return None
        try:
            close = float(df["close"].iloc[i])
            atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0

            # Look at last 3-5 bars: are they moving against the campaign?
            retracement_bars = 0
            retracement_depth = 0.0

            for back in range(1, min(6, i)):
                idx = i - back
                if idx < 0:
                    break
                bar_close = float(df["close"].iloc[idx])
                bar_open = float(df["open"].iloc[idx])

                if self.campaign.direction == "LONG":
                    # Bearish bars = retracement
                    if bar_close < bar_open:
                        retracement_bars += 1
                        retracement_depth += abs(bar_close - bar_open)
                else:
                    if bar_close > bar_open:
                        retracement_bars += 1
                        retracement_depth += abs(bar_close - bar_open)

            if retracement_bars < 2:
                return None

            depth_ratio = retracement_depth / (atr + 1e-9)

            # Displacement leg size for context
            disp_bar = self.campaign.last_displacement_bar
            disp_quality = self.campaign.last_displacement_quality or 0.5

            if depth_ratio > 2.0 and retracement_bars >= 3:
                return RetracementType.AGGRESSIVE
            elif depth_ratio > 1.5:
                return RetracementType.DEEP
            elif depth_ratio > 0.3:
                return RetracementType.CONTROLLED
            else:
                return None
        except Exception:
            return None

    def _find_reentry_location(self, df, i, htf_slope_pct,
                               registry=None,
                               poi_hint: Optional[float] = None,
                               stop_hint: Optional[float] = None,
                               target_hint: Optional[float] = None,
                               min_rr: float = 1.0) -> Optional[ReentryCandidate]:
        """Find a structural re-entry location from existing Atlas primitives.

        `poi_hint` / `stop_hint` / `target_hint` let the caller (path_plays)
        hand in the level it read from the tape itself -- the swept-and-
        reclaimed base of the expansion leg -- so the machinery works on a bare
        OHLC frame too (backtest and chain replay carry no swing/FVG/zone
        columns).  `min_rr` is the caller's own floor (the engine's 1.2R
        contract).
        """
        if self.campaign is None:
            return None
        try:
            close = float(df["close"].iloc[i])
            open_ = float(df["open"].iloc[i])
            high_ = float(df["high"].iloc[i])
            low_ = float(df["low"].iloc[i])
            atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
            direction = self.campaign.direction

            # Check for retest of displacement origin / structure
            poi = None
            reentry_type = "REENTRY_STRUCTURE"
            sl_price = None

            # Source 0: the level the caller read off the tape (a swept base
            # that was just reclaimed).  Highest priority: it is the event the
            # re-entry exists for, and it is available without the enriched
            # frame's swing/FVG/zone columns.
            if poi_hint is not None:
                poi = float(poi_hint)
                reentry_type = "REENTRY_RECLAIM"
                sl_price = (float(stop_hint) if stop_hint is not None else
                            poi - (0.45 * atr if direction == "LONG" else -0.45 * atr))

            # Source 1: Previous displacement candle body base
            disp_bar = self.campaign.last_displacement_bar
            if poi is None and disp_bar is not None and 0 <= disp_bar < len(df):
                d_open = float(df["open"].iloc[disp_bar])
                d_close = float(df["close"].iloc[disp_bar])
                d_body_base = min(d_open, d_close) if direction == "LONG" else max(d_open, d_close)

                # Price retraced to body base?
                if direction == "LONG" and low_ <= d_body_base <= high_:
                    poi = d_body_base
                    reentry_type = "REENTRY_ORIGIN"
                    sl_price = d_body_base - 0.20 * atr

            # Source 2: SPS / swing level
            if poi is None:
                if direction == "LONG" and "swing_low_level" in df.columns:
                    sl_level = df["swing_low_level"].iloc[i]
                    if not pd.isna(sl_level) and float(sl_level) <= close and \
                       abs(close - float(sl_level)) < 1.5 * atr:
                        poi = float(sl_level)
                        reentry_type = "REENTRY_SPS"
                        sl_price = poi - 0.20 * atr
                elif direction == "SHORT" and "swing_high_level" in df.columns:
                    sh_level = df["swing_high_level"].iloc[i]
                    if not pd.isna(sh_level) and float(sh_level) >= close and \
                       abs(float(sh_level) - close) < 1.5 * atr:
                        poi = float(sh_level)
                        reentry_type = "REENTRY_SPS"
                        sl_price = poi + 0.20 * atr

            # Source 3: FVG / OB overlap
            if poi is None:
                if direction == "LONG" and "fvg_bull_bot" in df.columns:
                    fvg = df["fvg_bull_bot"].iloc[i]
                    if not pd.isna(fvg) and float(fvg) <= close and \
                       abs(close - float(fvg)) < 1.5 * atr:
                        poi = float(fvg)
                        reentry_type = "REENTRY_FVG"
                        sl_price = poi - 0.20 * atr
                elif direction == "SHORT" and "fvg_bear_top" in df.columns:
                    fvg = df["fvg_bear_top"].iloc[i]
                    if not pd.isna(fvg) and float(fvg) >= close and \
                       abs(float(fvg) - close) < 1.5 * atr:
                        poi = float(fvg)
                        reentry_type = "REENTRY_FVG"
                        sl_price = poi + 0.20 * atr

            # Source 4: Key level / zone from registry
            if poi is None and registry is not None:
                try:
                    from .zone_engine import ZoneEngine
                    ze = ZoneEngine(registry)
                    if ze.has_registry:
                        zone_poi = ze.nearest_zone_price(close, direction, atr)
                        if zone_poi is not None:
                            poi = zone_poi
                            reentry_type = "REENTRY_CONFLUENCE"
                            sl_price = ze.structural_stop(close, direction, atr)
                            if sl_price is None:
                                sl_price = poi - (0.20 * atr if direction == "LONG"
                                                  else -0.20 * atr)
                except Exception:
                    pass

            if poi is None or sl_price is None:
                return None

            # Compute TP: the caller's structural target, else the next zone
            # in direction, else the campaign target.
            target = float(target_hint) if target_hint is not None \
                else self.campaign.initial_target
            if registry is not None and target_hint is None:
                try:
                    from .zone_engine import ZoneEngine
                    ze = ZoneEngine(registry)
                    if ze.has_registry:
                        zone_tp = ze.best_target(poi, direction, atr)
                        if zone_tp is not None:
                            target = zone_tp
                except Exception:
                    pass

            # Geometry check
            if direction == "LONG":
                if not (sl_price < poi < target):
                    return None
            else:
                if not (target < poi < sl_price):
                    return None

            # RR check
            risk = abs(poi - sl_price)
            if risk < 1e-9:
                return None
            rr = abs(target - poi) / risk
            if rr < float(min_rr):
                return None

            # Don't re-enter used POIs
            for used in self.campaign.used_POIs:
                if abs(poi - used) < 0.10 * atr:
                    return None

            candidate = ReentryCandidate(
                campaign=self.campaign,
                entry_price=poi,
                stop_loss=sl_price,
                target=target,
                direction=direction,
                reentry_type=reentry_type,
                poi=poi,
                bar_idx=i,
            )

            # Track zone freshness
            self.campaign.active_POIs.append({
                "price": poi,
                "type": reentry_type,
                "bar": i,
            })

            return candidate
        except Exception:
            return None

    def _score_candidate(self, candidate: ReentryCandidate, df, i,
                         htf_slope_pct, registry=None):
        """Score a re-entry candidate using adaptive evidence model."""
        if candidate.state in (ReentryState.FILLED, ReentryState.CANCELLED,
                               ReentryState.INVALIDATED):
            return

        try:
            close = float(df["close"].iloc[i])
            atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0
            campaign = candidate.campaign

            # Positive evidence
            evidence = {}

            # Campaign quality
            evidence["campaign_quality"] = campaign.current_confidence * 0.8
            evidence["htf_alignment"] = 0.8 if (
                (campaign.direction == "LONG" and htf_slope_pct > 0.5) or
                (campaign.direction == "SHORT" and htf_slope_pct < 0.5)
            ) else 0.3

            # Displacement quality
            evidence["displacement_quality"] = campaign.last_displacement_quality

            # Retracement quality
            ret_map = {
                RetracementType.CONTROLLED: 0.85,
                RetracementType.DEEP: 0.55,
                RetracementType.AGGRESSIVE: 0.25,
            }
            evidence["retracement_quality"] = ret_map.get(
                campaign.retracement_type, 0.3)

            # Location quality (zone proximity)
            evidence["location_quality"] = 0.5
            if registry is not None:
                try:
                    from .zone_engine import ZoneEngine
                    ze = ZoneEngine(registry)
                    if ze.has_registry:
                        zp = ze.zone_proximity_score(
                            candidate.entry_price, candidate.direction, atr)
                        evidence["location_quality"] = max(0.5, zp)
                except Exception:
                    pass

            # Structure quality from perception columns
            if candidate.direction == "LONG":
                evidence["structure_quality"] = float(
                    U.safe_get(df, "struct_long", i, 0.5)) if U else 0.5
            else:
                evidence["structure_quality"] = float(
                    U.safe_get(df, "struct_short", i, 0.5)) if U else 0.5

            # RR quality
            rr = candidate.rr
            evidence["rr_quality"] = min(1.0, rr / 3.0)

            # Freshness: how recently was the displacement?
            bars_since_disp = i - campaign.last_displacement_bar
            evidence["freshness"] = max(0.2, 1.0 - 0.05 * bars_since_disp)

            # Narrative alignment
            evidence["narrative_alignment"] = 0.5  # neutral default

            # Re-entry number penalty (later re-entries need more evidence)
            reentry_penalty = 0.0
            if campaign.reentry_count >= 3:
                reentry_penalty = 0.15
            elif campaign.reentry_count >= 2:
                reentry_penalty = 0.08

            # Campaign age penalty
            age_penalty = min(0.10, 0.002 * campaign.campaign_age)

            # Contradictory evidence
            contradictions = 0.0

            # HTF contradiction
            if (candidate.direction == "LONG" and htf_slope_pct < 0.35) or \
               (candidate.direction == "SHORT" and htf_slope_pct > 0.65):
                contradictions += 0.3

            # Exhaustion
            contradictions += campaign.exhaustion_score * 0.2

            # Aggregate
            positive = sum(evidence.values()) / max(1, len(evidence))
            score = float(np.clip(
                positive - contradictions - reentry_penalty - age_penalty,
                0.0, 1.0))

            candidate.score = score
            candidate.evidence = evidence
            candidate.rejection_reasons = []

            # State transitions
            if score >= 0.45 and candidate.rr >= 1.0:
                candidate.state = ReentryState.READY
            elif score >= 0.30:
                candidate.state = ReentryState.WATCHING
            elif score < 0.20:
                candidate.state = ReentryState.CANCELLED
                candidate.rejection_reasons.append("REENTRY_SCORE_TOO_LOW")
            else:
                candidate.state = ReentryState.WATCHING

        except Exception:
            candidate.state = ReentryState.CANCELLED
            candidate.rejection_reasons.append("REENTRY_SCORING_ERROR")

    def _update_exhaustion(self, df, i):
        """Detect if the campaign move is becoming exhausted."""
        if self.campaign is None:
            return
        try:
            ext = 0.0
            close = float(df["close"].iloc[i])
            start = self.campaign.initial_entry
            atr = float(U.safe_get(df, "atr", i, 1.0)) or 1.0

            # Extension from entry
            ext = abs(close - start) / (atr + 1e-9)
            self.campaign.cumulative_extension = ext

            # Exhaustion: extreme extension + declining displacement
            exhaustion = 0.0
            if ext > 4.0:
                exhaustion += 0.3
            elif ext > 2.5:
                exhaustion += 0.1

            # Multiple failed re-entries
            if self.campaign.reentry_count >= 3:
                exhaustion += 0.2

            # Campaign age
            if self.campaign.campaign_age > 20:
                exhaustion += 0.15

            self.campaign.exhaustion_score = min(1.0, exhaustion)
        except Exception:
            pass

    def mark_filled(self, candidate: ReentryCandidate):
        """Mark a candidate as filled and update campaign state."""
        candidate.state = ReentryState.FILLED
        self.campaign.record_reentry()
        self.campaign.used_POIs.append(candidate.poi)
        self.campaign.last_displacement_bar = candidate.bar_idx
        self.pending_candidates = [
            c for c in self.pending_candidates
            if c.state not in (ReentryState.FILLED, ReentryState.CANCELLED)
        ]

    def get_status(self) -> dict:
        """Return diagnostic status."""
        if self.campaign is None:
            return {"campaign": None}
        return {
            "campaign": self.campaign.state.value,
            "direction": self.campaign.direction,
            "source": self.campaign.strategy_source,
            "reentry_count": self.campaign.reentry_count,
            "age": self.campaign.campaign_age,
            "confidence": round(self.campaign.current_confidence, 3),
            "exhaustion": round(self.campaign.exhaustion_score, 3),
            "extension": round(self.campaign.cumulative_extension, 2),
            "pending": len(self.pending_candidates),
        }
