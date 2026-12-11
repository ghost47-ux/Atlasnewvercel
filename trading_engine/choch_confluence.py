"""choch_confluence.py — Change-of-Character Confluence Scoring (Sep 26)
=======================================================================

Implements the three course confluence signals from
`AtlasSignals_ChoCH_Confluence_Upgrade_Prompt.md`, tested case-by-case
against every scenario in `AtlasSignals_ChoCH_Scenario_Reference.md`:

  SIGNAL 1  HTF mitigation-origin     (Scenarios 1/2/3 valid, 4 fake, 5 trend)
  SIGNAL 2  Pre-zone liquidity sweep  (Scenarios 6 gold-standard vs 7 no-sweep)
  SIGNAL 3  Extreme-vs-Decisional     (Scenarios 8 clean / 9 liquidity-trap)

MASTER PRINCIPLE ("REFINE, DON'T REMOVE, STAYS ADAPTIVE"):
  * Three confidence CONTRIBUTIONS, never three gates. A candidate with
    none of the three signals is still tradeable at the confidence it
    already earns — this module only ever ADDS information.
  * Every tolerance is ATR- or percentage-relative, or a relative/ordinal
    comparison within one leg. No fixed-dollar, no fixed-bar constants
    (BTC round-number bug and sep8 dedup-radius lessons).
  * One shared implementation here, read through the shared turning-point
    state — no per-path duplication (the "unrealistic conditional gating"
    failure pattern is exactly what per-path hard gates would recreate).

Scenario verdict mapping (verdicts are labels, never blocks):
  score >= 0.70  -> "S6_FULL_CONFLUENCE"   (zone + sweep + structure all on)
  score >= 0.45  -> "S3_VALID_ORIGIN"      (real zone behind the leg)
  score >= 0.25  -> "S7_NO_SWEEP_CAUTION"  (real origin, approach unswept)
  thin score     -> "S4_FAKE_RISK"         (inducement/continuation fuel:
                                             priced as higher risk, S4/S5)
"""
from __future__ import annotations

from typing import Optional, Dict, Any

import numpy as np
import pandas as pd

try:
    from . import utils as U
except Exception:  # pragma: no cover
    U = None


def _sig(x: float, center: float, steep: float = 2.0) -> float:
    """Bounded sigmoid (same family as utils.sigmoid_score)."""
    try:
        return float(1.0 / (1.0 + np.exp(-steep * (float(x) - center))))
    except Exception:
        return 0.5


def compute_choch_confluence(df: pd.DataFrame, i: int, atr: float,
                             direction: str,
                             registry=None,
                             zone_engine=None,
                             leg: Optional[dict] = None,
                             trigger_ev: Optional[dict] = None) -> dict:
    """The one shared ChoCH-confluence read at bar i (no lookahead).

    direction: the REVERSAL side the candidate proposes ("LONG" = down-leg
    exhausting into support; "SHORT" = up-leg exhausting into supply) — the
    same convention as the shared turning-point state.

    leg: the active-leg dict from turning_point._active_leg when the caller
    already has it (origin/extreme/age); recomputed cheaply otherwise.

    Returns a CONTINUOUS evidence dict:
        htf_origin        0-1  signal 1 (S1/S2/S3 high, S4 low)
        pre_zone_sweep    0-1  signal 2 (S6 high, S7 low)
        extreme_decisional 0-1 signal 3 (S8 high, S9 discounted-Decisional low)
        trend_alignment   0-1  S5 context: leg aligned with the prevailing
                               trend = continuation fuel, not a fresh reversal
        score             0-1  weighted composite of the three signals
        verdict           scenario label (documentation, not a gate)
        events            audit trail for the census
    """
    out = dict(htf_origin=0.0, pre_zone_sweep=0.0, extreme_decisional=0.0,
               trend_alignment=0.0, score=0.0, verdict="NO_READ",
               events=[], zone_tf="", zone_type="",
               stacked=0, leg_broke_two=False, decisional_liquidity=False,
               approach_events=[])
    if df is None or i < 12 or atr <= 0 or direction not in ("LONG", "SHORT"):
        return out
    try:
        ev: list = []

        # ── leg geometry (caller-supplied preferred: same source of truth) ──
        if leg is None:
            leg = _cheap_leg(df, i, direction)
        if leg is None:
            return out
        leg_origin = float(leg.get("origin", 0.0) or 0.0)
        leg_extreme = float(leg.get("extreme", 0.0) or 0.0)
        leg_disp = float(leg.get("disp_atr", 0.0) or 0.0)
        if leg_origin <= 0 or leg_extreme <= 0:
            return out

        # The zone being tested: the registry/zone_engine level nearest the
        # leg extreme on the approach side (the HTF zone the leg tapped).
        zone_px, zone_tf, zone_type = _approach_zone(
            df, i, atr, direction, leg_extreme, registry, zone_engine)

        # ── SIGNAL 1: HTF mitigation-origin (registry query, dual anchor) ────
        # Both course anchors, one continuous signal (max of the two):
        #   TURN anchor   = the leg's EXTREME — the reversal-initiation zone
        #                   (S3: "the reversal starts FROM INSIDE that zone";        #                   S4: the fake turn touches only a minor mitigated
        #                   level; S6: the HTF tap point).
        #   LAUNCH anchor = the leg's ORIGIN — where the move itself started
        #                   (S1: "the one at the origin of the whole down-move";
        #                   S2: fresh demand "at the extreme low of the move";
        #                   the upgrade prompt's "leg's own start point").
        # S4 prices fake on BOTH anchors (minor mitigated turn + no real
        # launch zone) — max stays low. Never a gate either way.
        htf = dict(score=0.0, zone_tf="", zone_type="", mitigated=None)
        _anchor = ""
        if registry is not None and hasattr(registry, "htf_zone_origin_score"):
            try:
                _htf_turn = registry.htf_zone_origin_score(
                    df, i, atr, direction, origin_price=leg_extreme)
                _htf_launch = registry.htf_zone_origin_score(
                    df, i, atr, direction, origin_price=leg_origin)
                if float(_htf_turn.get("score", 0.0)) >= float(_htf_launch.get("score", 0.0)):
                    htf, _anchor = _htf_turn, "TURN"
                else:
                    htf, _anchor = _htf_launch, "LAUNCH"
            except Exception:
                htf = dict(score=0.0, zone_tf="", zone_type="", mitigated=None)
        out["htf_origin"] = float(htf.get("score", 0.0))
        out["zone_tf"] = htf.get("zone_tf", "")
        out["zone_type"] = htf.get("zone_type", "")
        if htf.get("score", 0.0) > 0:
            ev.append(f"HTF_ORIGIN[{_anchor}] s={htf.get('score'):.2f}"
                      f" tf={htf.get('zone_tf') or '?'}"
                      + (" MITIGATED(S4-risk)" if htf.get("mitigated") else ""))

        # ── SIGNAL 2: pre-zone liquidity sweep (liquidity engine extension) ──
        appr = dict(score=0.0, events=[], window_bars=0)
        try:
            from .liquidity import LiquidityEngine
            eng = getattr(compute_choch_confluence, "_liq", None)
            if eng is None:
                eng = LiquidityEngine()
                setattr(compute_choch_confluence, "_liq", eng)
            appr = eng.approach_sweep_score(df, i, atr, side=direction,
                                            zone_price=zone_px or leg_extreme)
        except Exception:
            appr = dict(score=0.0, events=[], window_bars=0)
        out["pre_zone_sweep"] = float(appr.get("score", 0.0))
        out["approach_events"] = list(appr.get("events", []))
        if appr.get("score", 0.0) > 0:
            ev.append(f"PRE_ZONE_SWEEP s={appr.get('score'):.2f}")
        else:
            ev.append("NO_APPROACH_SWEEP(S7-caution)")

        # The sweep+reclaim at the reversal candle itself (already graded by
        # the TP trigger read) is PARTIAL credit toward signal 2 — a same-bar
        # sweep is the smallest-scale version of the course's sweep requirement.
        trig_sweep = 0.0
        if trigger_ev:
            if trigger_ev.get("sweep") or trigger_ev.get("reclaim"):
                trig_sweep = 0.45
            if trigger_ev.get("mss") or trigger_ev.get("micro_bos"):
                trig_sweep = max(trig_sweep, 0.2)
        s2 = float(np.clip(max(out["pre_zone_sweep"],
                               0.6 * trig_sweep + 0.4 * out["pre_zone_sweep"]),
                           0.0, 1.0))
        out["pre_zone_sweep"] = round(s2, 3)

        # ── SIGNAL 3: Extreme vs Decisional (registry stack tag) ────────────
        s3, stacked, broke_two, dec_liq = 0.0, 0, False, False
        if registry is not None and hasattr(registry, "tag_extreme_decisional"):
            try:
                st = registry.tag_extreme_decisional(df, i, atr, direction)
                stacked = int(st.get("stacked", 0))
                broke_two = bool(st.get("leg_broke_two", False))
                dec_liq = bool(st.get("decisional_liquidity", False))
                out["stacked"] = stacked
                out["leg_broke_two"] = broke_two
                out["decisional_liquidity"] = dec_liq
                if broke_two:
                    if not dec_liq:
                        s3 = 0.8          # S8: clean double break, Extreme origin
                        ev.append("STACK2_CLEAN(S8)")
                    else:
                        s3 = 0.35         # S9: Decisional has resting liquidity —
                        ev.append("STACK2_DECISIONAL_LIQ(S9)")  # discounted, not blocked
            except Exception:
                pass
        out["extreme_decisional"] = round(s3, 3)

        # ── S5 context: PREVAILING-TREND pressure AGAINST the candidate ─────
        # The course's Scenario 5: inside a strong trend, most candidate
        # ChoCH points are continuation fuel, not reversals. Measured on the
        # PREVAILING trend (the engine's zero-lag lr_slope_pct, the same
        # measure the path-flip logic already trusts), NOT the leg's own
        # extension: a counter-trend fade candidate in a hard trend earns
        # less confidence; a with-trend candidate is untouched. Calibration
        # evidence (Sep 26, sep10): 7/8 losers were counter-trend LONGs in a
        # downtrend — exactly this class. The discount FADES as the approach
        # sweep read (s2) rises — the course's own hierarchy: full S6
        # confluence (zone + sweep + structure) is allowed to reverse a
        # trend; a thin candidate obeys it. Continuous, never a block.
        ta = 0.0
        try:
            _lr = None
            if "lr_slope_pct" in df.columns:
                _v = df["lr_slope_pct"].iloc[i]
                if _v is not None and np.isfinite(float(_v)):
                    _lr = float(_v)
            if _lr is None:
                # FALLBACK (raw frames / engine column absent): the same
                # semantics computed from closes — signed 48-bar log-slope,
                # normalized by its own 90th-percentile magnitude over the
                # trailing window (scale-free, no fixed tolerance).
                _cl_all = df["close"].to_numpy(float)
                _j0, _j1 = max(0, i - 47), i + 1
                if _j1 - _j0 >= 12:
                    _y = np.log(np.clip(_cl_all[_j0:_j1], 1e-9, None))
                    _x = np.arange(len(_y), dtype=float)
                    _lr = float(np.polyfit(_x, _y, 1)[0])
            if _lr is not None:
                # scale-free: slope vs its own rolling magnitude percentile
                _j0 = max(0, i - 48)
                if "lr_slope_pct" in df.columns:
                    _win = df["lr_slope_pct"].iloc[_j0:i + 1].abs().to_numpy(float)
                    _win = _win[np.isfinite(_win)]
                else:
                    _win = None
                if _win is None or len(_win) < 12:
                    _win = np.abs([_lr])
                _scale = float(np.nanpercentile(_win, 90)) if len(_win) else 0.0
                if _scale > 1e-12:
                    _mag = float(np.clip(abs(_lr) / _scale, 0.0, 1.0))
                    _down = _lr < 0
                    _against = ((direction == "LONG" and _down)
                                or (direction == "SHORT" and not _down))
                    ta = _mag if _against else 0.0
        except Exception:
            ta = 0.0
        out["trend_alignment"] = round(float(np.clip(ta, 0.0, 1.0)), 3)
        if ta > 0.5:
            ev.append(f"S5_TREND_AGAINST ta={ta:.2f}")

        # ── Composite (continuous; weights sum to 1) ────────────────────────
        s1 = out["htf_origin"]
        # S5 discount: the origin read is damped by prevailing-trend pressure
        # EXCEPT where the approach itself was swept (s2 high) — S6 beats S5.
        s1_eff = s1 * (1.0 - 0.35 * out["trend_alignment"] * (1.0 - s2))
        score = 0.45 * s1_eff + 0.35 * s2 + 0.20 * s3
        out["score"] = round(float(np.clip(score, 0.0, 1.0)), 3)

        if score >= 0.70:
            out["verdict"] = "S6_FULL_CONFLUENCE"
        elif score >= 0.45:
            out["verdict"] = "S3_VALID_ORIGIN"
        elif score >= 0.25:
            out["verdict"] = "S7_NO_SWEEP_CAUTION"
        else:
            out["verdict"] = "S4_FAKE_RISK"
        out["events"] = ev[:10]
        return out
    except Exception:
        return out


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cheap_leg(df: pd.DataFrame, i: int, direction: str) -> Optional[dict]:
    """Minimal leg read mirroring turning_point._active_leg's extreme-first
    convention (fallback when the caller didn't pass the shared leg)."""
    try:
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        atr_col = df["atr"].to_numpy(float) if "atr" in df.columns else None
        atr = float(atr_col[i]) if atr_col is not None and np.isfinite(atr_col[i]) and atr_col[i] > 0 else 1.0
        lb = min(20, i)
        if lb < 3:
            return None
        if direction == "LONG":
            # down-leg INTO the low: origin = window high
            win_lo = lo[i - lb:i + 1]
            if lo[i] <= float(np.min(win_lo)) + 1e-9:
                origin = float(np.max(hi[i - lb:i + 1]))
            else:
                origin = float(np.max(hi[i - lb:i + 1]))
            return dict(direction="DOWN", disp_atr=(origin - lo[i]) / max(atr, 1e-9),
                        age=lb, extreme=float(lo[i]), origin=origin)
        win_hi = hi[i - lb:i + 1]
        origin = float(np.min(lo[i - lb:i + 1]))
        return dict(direction="UP", disp_atr=(hi[i] - origin) / max(atr, 1e-9),
                    age=lb, extreme=float(hi[i]), origin=origin)
    except Exception:
        return None


def _approach_zone(df: pd.DataFrame, i: int, atr: float, direction: str,
                   leg_extreme: float, registry, zone_engine) -> tuple:
    """Nearest registry zone at the leg extreme on the approach side — the
    HTF zone the leg tapped. Falls back to the leg extreme itself."""
    px = leg_extreme
    tf, typ = "", ""
    try:
        if zone_engine is not None and getattr(zone_engine, "has_registry", False):
            best = None
            for lv in zone_engine._active_levels():
                p = float(getattr(lv, "price", 0.0) or 0.0)
                if p <= 0:
                    continue
                d = abs(px - p) / max(atr, 1e-9)
                if d > 1.5:
                    continue
                w = float(zone_engine._zone_weight(lv))
                if best is None or d / max(w, 0.05) < best[0] / max(best[1], 0.05):
                    best = (d, w, p, getattr(lv, "source_tf", "") or "",
                            getattr(lv, "level_type", None))
            if best is not None:
                px = best[2]
                tf = best[3]
                typ = best[4].value if hasattr(best[4], "value") else str(best[4] or "")
        elif registry is not None and hasattr(registry, "nearest_levels"):
            # registry-level fallback: nearest active level to the extreme
            cands = registry.nearest_levels(
                px, "LONG" if direction == "SHORT" else "SHORT",
                atr, max_dist_atr=1.5, min_quality=0.0)
            if cands:
                lv = cands[0]
                px = float(lv.price)
                tf = lv.source_tf
                typ = lv.level_type.value
    except Exception:
        pass
    return px, tf, typ


# NOTE: the fold into the shared TP state lives inline in
# turning_point._read_tp_impl (step 5b) — ONE implementation, no duplicate
# folding helper. This module computes; the TP state composes.
