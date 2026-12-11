"""
turning_point.py — Shared Progressive Turning-Point State
==========================================================

THE CORE REFRAME (Bounce Intelligence build prompt, Sep 21):

A bounce is not a shape you recognize once it's finished. It's a sequence
you can read *while it's forming*. This module is the ONE SHARED STATE four
consumers (A/V, CRT, baseline, swing) read — "one source of truth, many
consumers", the same discipline as the zone map.

State progression (starting hypothesis — transitions are evidence-graded,
not booleans):

    NO_FORMATION -> APPROACHING_EDGE -> EXTENSION_BUILDING
    -> EXHAUSTION_EVIDENCE -> TERMINAL_ZONE -> REVERSAL_TRIGGER
    -> ENTRY -> EXPANSION -> TARGET / FAILURE

EVERY TRANSITION IS DRIVEN BY A MODULE THAT ALREADY EXISTS (wiring, not new
detectors):

    APPROACHING_EDGE   <- zone_engine.zone_proximity_score (real edge near)
    EXTENSION_BUILDING <- leg_analysis.detect_legs / sweep_detector.trace_leg
                          (active leg, age, ATR displacement)
    EXHAUSTION_EVIDENCE<- behavior.ExhaustionEngine + candlestick geometry
                          + candle_library counter-trend evidence (rising,
                          BEFORE any single reversal candle)
    TERMINAL_ZONE      <- zone_engine weight + confluence at the extreme
    REVERSAL_TRIGGER   <- sweep_detector.leg_sweep_at + mss_broke_leg_origin
                          (contextual MSS, reused — NOT reimplemented)

Design rules (build prompt guardrails):
  * No lookahead — every read uses bars <= i only.
  * No binary gate — each state carries a continuous confidence and the
    per-transition EVIDENCE SOURCE is logged (deliverable 1).
  * Failure reasoning included: `why_not` explains what a near-miss lacks
    (weak edge, no extension, cosmetic pattern, blocked room).
  * Consumers interpret the same state per their own role/timeframe.
  * This module NEVER trades. It describes.
"""
from __future__ import annotations

from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd

from . import utils as U

try:
    from . import candle_library as CLIB
except Exception:
    CLIB = None

try:
    from .zone_engine import ZoneEngine
except Exception:
    ZoneEngine = None

try:
    from .leg_analysis import detect_legs as _detect_legs
except Exception:
    _detect_legs = None

try:
    from .sweep_detector import leg_sweep_at, mss_broke_leg_origin
except Exception:
    leg_sweep_at = None
    mss_broke_leg_origin = None


# State names (ordered)
STATES = [
    "NO_FORMATION", "APPROACHING_EDGE", "EXTENSION_BUILDING",
    "EXHAUSTION_EVIDENCE", "TERMINAL_ZONE", "REVERSAL_TRIGGER",
]
_STATE_RANK = {s: k for k, s in enumerate(STATES)}


def _choch_disabled() -> bool:
    """Calibration kill-switch (ATLAS_DISABLE_CHOCH=1): the confluence read
    contributes exactly zero and the state is byte-identical to pre-ChoCH
    behavior — same pattern as ATLAS_DISABLE_VARIANT."""
    try:
        import os as _os
        return bool(_os.environ.get("ATLAS_DISABLE_CHOCH"))
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Core read
# ─────────────────────────────────────────────────────────────────────────────

# Bounded per-bar memo for the shared state ("one source of truth, many
# consumers" — the facade guarantees every consumer at the same bar reads
# the SAME single computation instead of each re-running ExhaustionEngine
# + the 68-pattern library). Keys are (frame identity, bar, frame length)
# so a re-sliced frame can never serve a stale read; bounded to the last
# 64 bars touched.
_TP_MEMO: dict = {}


def read_turning_point(df: pd.DataFrame, i: int,
                       registry=None,
                       zone_engine=None,
                       liquidity_levels: Optional[list] = None,
                       lookback: int = 20,
                       exhaustion_override: Optional[dict] = None) -> dict:
    """Memoized facade over _read_tp_impl (the full contract is documented
    there). Same (df, i, registry) -> same read, computed once per bar.
    """
    if df is None:
        return _read_tp_impl(df, i, registry, zone_engine, liquidity_levels,
                             lookback, exhaustion_override)
    try:
        key = (id(df), i, len(df))
        hit = _TP_MEMO.get(key)
        if hit is not None and not exhaustion_override:
            return hit
        res = _read_tp_impl(df, i, registry, zone_engine, liquidity_levels,
                             lookback, exhaustion_override)
        if not exhaustion_override:
            _TP_MEMO[key] = res
            # PERF (Sep 27, profiled): the daily decision cycle re-scans the
            # whole candidate pool every cycle, re-reading the SAME bars —
            # the old 64-entry cap thrashed (1,655 recomputes for ~113 unique
            # bars in the sep18 profile, 154s). The registry is built ONCE
            # before the decision loop (live parity), so (df, i) -> same read
            # all day; a pool-sized cache is exact parity, not a shortcut.
            if len(_TP_MEMO) > 2048:
                for _k in list(_TP_MEMO.keys())[:1024]:
                    _TP_MEMO.pop(_k, None)
        return res
    except Exception:
        return _read_tp_impl(df, i, registry, zone_engine, liquidity_levels,
                             lookback, exhaustion_override)


def _read_tp_impl(df: pd.DataFrame, i: int,
                  registry=None,
                  zone_engine=None,
                  liquidity_levels: Optional[list] = None,
                  lookback: int = 20,
                  exhaustion_override: Optional[dict] = None) -> dict:
    """Compute the shared progressive turning-point state at bar i.

    Reads ONLY bars <= i (no lookahead). Returns a dict the four paths
    interpret through their own role:

        state          — furthest evidenced state name
        direction      — "LONG" (down-leg exhausting → bounce up candidate)
                         or "SHORT"
        confidence     — 0-1 continuous strength of the whole read
        transition     — the weakest evidenced transition (bottleneck)
        evidence       — per-transition evidence dict (module + value)
        why_not        — failure reasoning for near-miss states
        leg            — active leg summary (direction, disp_atr, age)        zone          — nearest real edge dict (price, weight, dist_atr)
        exhaustion    — behavior exhaustion score for the state's direction
        library       — full pattern-library summary at i

    exhaustion_override: when the caller (scoring.py) has ALREADY run the
    behavior engines for this bar, pass {long, short} here so the state
    reuses that computation instead of re-running BehaviorScorer
    (no duplicate exhaustion logic — one source of truth).
    """
    n = len(df)
    out = dict(state="NO_FORMATION", direction="LONG", confidence=0.0,
               transition="", evidence={}, why_not=[], leg=None, zone=None,
               exhaustion=dict(long=0.5, short=0.5), library=None,
               choch=dict(score=0.0, verdict="NO_READ"))
    if df is None or i < 12 or i >= n:
        return out

    # ── ONE COMPUTATION PER BAR ("one shared state, many consumers") ──────
    # Implemented by the memoized read_turning_point() facade above; this
    # body (_read_tp_impl) is the single authoritative computation.

    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    op = df["open"].to_numpy(float)
    atr_col = df["atr"].to_numpy(float) if "atr" in df.columns else np.full(n, 1.0)
    atr = float(atr_col[i]) if np.isfinite(atr_col[i]) and atr_col[i] > 0 else 1.0

    # ── 1. ACTIVE LEG (extension source: leg_analysis) ──────────────────────
    leg = _active_leg(df, i, lookback)
    evidence: Dict[str, Any] = {}
    why: List[str] = []

    # Direction: the DIRECTION THE BOUNCE WOULD GO = against the active leg.
    # A down-leg exhausting is a LONG candidate; an up-leg, SHORT.
    if leg is not None:
        leg_disp = float(leg.get("disp_atr", 0.0))
        leg_age = int(leg.get("age", 0))
        leg_dir = str(leg.get("direction", ""))       # "DOWN" or "UP"
        tp_dir = "LONG" if leg_dir == "DOWN" else "SHORT"
    else:
        # No directional leg → state stays NO_FORMATION with reason
        out["why_not"] = ["NO_ACTIVE_LEG"]
        out["evidence"] = {"leg": None}
        return out

    leg_disp = float(leg.get("disp_atr", 0.0))
    leg_age = int(leg.get("age", 0))
    tp_dir = "LONG" if str(leg.get("direction")) == "DOWN" else "SHORT"

    # ── 2. APPROACHING_EDGE / TERMINAL_ZONE (zone_engine) ───────────────────
    zone = _nearest_edge(df, i, atr, tp_dir, registry, zone_engine)
    px = float(cl[i])
    if zone is not None:
        z_dist = float(zone.get("dist_atr", 99.0))
        z_weight = float(zone.get("weight", 0.0))
        # APPROACHING: an edge the leg is heading toward counts within 3 ATR
        # (calibrated Sep 21 smoke: with the strict 1.5 ATR window the state
        # machine starved — 79% NO_FORMATION even with real edges ahead).
        approaching = max(0.0, 1.0 - z_dist / 3.0) if z_dist <= 3.0 else 0.0
        # TERMINAL: actually AT the edge — tight window + real weight.
        terminal = max(0.0, 1.0 - z_dist / 0.6) if z_dist <= 0.6 else 0.0
        terminal *= float(np.clip(z_weight, 0.0, 1.0))
    else:
        z_dist, z_weight, approaching, terminal = 99.0, 0.0, 0.0, 0.0

    # ── 3. EXTENSION_BUILDING (leg displacement/age percentiles) ────────────
    # A leg past a displacement/age percentile IS extension building. The
    # thresholds read continuously (sigmoid), not pass/fail.
    ext_disp = U.sigmoid_score(leg_disp, center=1.8, steepness=2.0)
    ext_age = U.sigmoid_score(leg_age, center=4.0, steepness=1.5)
    extension = float(np.clip(0.65 * ext_disp + 0.35 * ext_age, 0.0, 1.0))

    # ── 4. EXHAUSTION_EVIDENCE (behavior + candle library) ──────────────────
    exhaustion, lib = _exhaustion_read(df, i, atr, leg_dir, liquidity_levels,
                                       override=exhaustion_override)
    exh_side = exhaustion.get("long", 0.5) if tp_dir == "LONG" else exhaustion.get("short", 0.5)
    # Extension IS exhaustion context (build prompt: the four gates are the
    # ingredients of a bounce). On raw frames where behavior's engineered
    # columns are absent the engine returns neutral 0.5 and the rung can
    # never rise — credit the leg's own extension as partial exhaustion
    # evidence (clamped small so it can only LIFT a starved rung, never
    # dominate a real read).
    _ext_credit = 0.12 * float(np.clip(leg_disp / 3.0, 0.0, 1.0))
    exh_side = float(np.clip(max(exh_side, 0.5 + _ext_credit), 0.0, 1.0))

    # ── 5. REVERSAL_TRIGGER (sweep_detector: sweep + contextual MSS) ────────
    trigger, trig_ev = _reversal_trigger(df, i, atr, leg, tp_dir, lookback)

    # ── 5b. CHOCH CONFLUENCE (course upgrade, Sep 26) ──────────────────────
    # The three course signals — HTF mitigation-origin (S1-S5), pre-zone
    # liquidity sweep (S6/S7), Extreme-vs-Decisional (S8/S9) — computed ONCE
    # per bar here and folded into the SAME state every consumer (A/V,
    # baseline, CRT hooks, swing) already reads. CONTRIBUTIONS, not gates:
    # they lift conf_terminal/confidence when they support the read and are
    # published as evidence; a thin read never blocks anything (the
    # "unrealistic conditional gating that never fires" failure is exactly
    # what three per-path hard gates would recreate). Kill-switch:
    # ATLAS_DISABLE_CHOCH=1 restores exact pre-ChoCH behavior.
    ch = dict(score=0.0, verdict="DISABLED")
    if not _choch_disabled():
        try:
            from .config import CHOCH_TP_TERMINAL_BLEND as _CTB
            from .choch_confluence import compute_choch_confluence
            ch = compute_choch_confluence(df, i, atr, tp_dir, registry=registry,
                                          zone_engine=zone_engine, leg=leg,
                                          trigger_ev=trig_ev)
            _ch_score = float(ch.get("score", 0.0))
            if _ch_score > 0.0:
                terminal = float(np.clip(terminal + _CTB * _ch_score, 0.0, 1.0))
        except Exception:
            ch = dict(score=0.0, verdict="ERR")

    # ── 6. STATE LADDER (furthest state with meaningful evidence) ───────────
    # Each rung needs its evidence to rise above a small floor. The ladder is
    # continuous: state = furthest evidenced rung; confidence = weighted sum.
    conf_approach = 0.30 + 0.70 * approaching          # edge known ahead
    conf_extend = 0.25 + 0.75 * extension              # leg has travelled
    conf_exhaust = float(np.clip(exh_side, 0.0, 1.0))
    conf_terminal = terminal                            # at a REAL edge now
    conf_trigger = trigger                              # edge started rejecting

    state = "NO_FORMATION"
    if conf_approach >= 0.45 and z_dist <= 3.0:
        state = "APPROACHING_EDGE"
    if state == "APPROACHING_EDGE" and conf_extend >= 0.45:
        state = "EXTENSION_BUILDING"
    if state == "EXTENSION_BUILDING" and conf_exhaust >= 0.55:
        state = "EXHAUSTION_EVIDENCE"
    if state == "EXHAUSTION_EVIDENCE" and conf_terminal >= 0.35:
        state = "TERMINAL_ZONE"
    if state == "TERMINAL_ZONE" and conf_trigger >= 0.45:
        state = "REVERSAL_TRIGGER"

    # Bottleneck: the first weak rung (failure reasoning)
    ladder = [("APPROACHING_EDGE", conf_approach, z_dist > 3.0 and "edge beyond 3 ATR" or ""),
              ("EXTENSION_BUILDING", conf_extend, extension < 0.45 and "leg not extended" or ""),
              ("EXHAUSTION_EVIDENCE", conf_exhaust, conf_exhaust < 0.55 and "no exhaustion evidence yet" or ""),
              ("TERMINAL_ZONE", conf_terminal, conf_terminal < 0.35 and "not at a real weighted edge" or ""),
              ("REVERSAL_TRIGGER", conf_trigger, conf_trigger < 0.45 and "no sweep/MSS rejection yet" or "")]
    bottleneck = ""
    for name, val, note in ladder:
        if val < 0.45:
            bottleneck = note or f"{name.lower()}_weak"
            break

    confidence = float(np.clip(
        0.15 * conf_approach + 0.20 * conf_extend + 0.25 * conf_exhaust
        + 0.20 * conf_terminal + 0.20 * conf_trigger, 0.0, 1.0))
    # ChoCH confluence credit (bounded, additive — same convention as the
    # weighted sum above; disabled read adds exactly 0.0)
    try:
        from .config import CHOCH_TP_CONF_BLEND as _CCB
        confidence = float(np.clip(
            confidence + _CCB * float(ch.get("score", 0.0)), 0.0, 1.0))
    except Exception:
        pass

    if state == "NO_FORMATION":
        why.append("NO_ACTIVE_LEG" if leg is None else "NO_EDGE_IN_RANGE")

    evidence.update({
        "approaching_edge": dict(module="zone_engine.zone_proximity",
                                 value=round(conf_approach, 3),
                                 dist_atr=round(z_dist, 2), weight=round(z_weight, 3)),
        "extension_building": dict(module="leg_analysis.detect_legs",
                                   value=round(conf_extend, 3),
                                   disp_atr=round(leg_disp, 2), age_bars=leg_age),
        "exhaustion_evidence": dict(module="behavior.ExhaustionEngine+candle_library",
                                    value=round(conf_exhaust, 3)),
        "terminal_zone": dict(module="zone_engine.weight*proximity",
                              value=round(conf_terminal, 3)),
        "reversal_trigger": dict(module="sweep_detector.leg_sweep_at+mss",
                                 value=round(conf_trigger, 3), **trig_ev),
        "choch_confluence": dict(module="choch_confluence.compute_choch_confluence",
                                 value=round(float(ch.get("score", 0.0)), 3),
                                 verdict=str(ch.get("verdict", "")),
                                 htf_origin=round(float(ch.get("htf_origin", 0.0)), 3),
                                 pre_zone_sweep=round(float(ch.get("pre_zone_sweep", 0.0)), 3),
                                 extreme_decisional=round(float(ch.get("extreme_decisional", 0.0)), 3),
                                 trend_alignment=round(float(ch.get("trend_alignment", 0.0)), 3)),
    })

    out.update(state=state, direction=tp_dir, confidence=round(confidence, 3),
               transition=bottleneck, evidence=evidence, why_not=why,
               leg=dict(direction=leg.get("direction"), disp_atr=round(leg_disp, 2),
                        age=leg_age, extreme=float(leg.get("extreme", 0.0)),
                        origin=float(leg.get("origin", 0.0))),
               zone=(None if zone is None else dict(
                   price=float(zone.get("price", 0.0)), weight=round(z_weight, 3),
                   dist_atr=round(z_dist, 2), name=str(zone.get("name", "")),
                   side=("support" if float(zone.get("price", 0.0)) <= px
                         else "resistance"))),
               exhaustion=exhaustion, library=lib,
               choch=ch)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Evidence helpers (each wraps ONE existing module)
# ─────────────────────────────────────────────────────────────────────────────

def _active_leg(df: pd.DataFrame, i: int, lookback: int) -> Optional[dict]:
    """Active leg ending at i via leg_analysis.detect_legs (existing module).

    Falls back to a minimal net-move read when leg_analysis is unavailable.
    Returns dict(direction="UP"/"DOWN", disp_atr, age, extreme, origin) or None.
    """
    n = len(df)
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    op = df["open"].to_numpy(float)
    atr_col = df["atr"].to_numpy(float) if "atr" in df.columns else np.full(n, 1.0)
    atr = float(atr_col[i]) if np.isfinite(atr_col[i]) and atr_col[i] > 0 else 1.0

    # EXTREME-FIRST DIRECTION (benchmark evidence, Sep 21): at the pivot bar
    # of a bounce the last candle often closes green (the reclaim starting),
    # and a last-candle heuristic then misreads the leg as UP — flipping the
    # bounce direction and hunting resistance while the REAL edge (the low
    # just swept) sits ignored (13/17 benchmark misses). The trader's read:
    # the leg INTO the extreme is the approach leg. When bar i IS the window
    # extreme, direction follows the extreme, not the candle body.
    _lb = min(lookback, i)
    _win_lo = lo[i - _lb:i + 1]
    _win_hi = hi[i - _lb:i + 1]
    if _lb >= 3 and lo[i] <= float(np.min(_win_lo)) + 1e-9:
        # sweeping lows: active leg is DOWN regardless of close direction
        origin = float(np.max(hi[i - _lb:i + 1]))
        disp = (origin - lo[i]) / max(atr, 1e-9)
        return dict(direction="DOWN", disp_atr=abs(disp), age=_lb,
                    extreme=float(lo[i]), origin=origin)
    if _lb >= 3 and hi[i] >= float(np.max(_win_hi)) - 1e-9:
        origin = float(np.min(lo[i - _lb:i + 1]))
        disp = (hi[i] - origin) / max(atr, 1e-9)
        return dict(direction="UP", disp_atr=abs(disp), age=_lb,
                    extreme=float(hi[i]), origin=origin)

    # LOCAL-LEG OVERRIDE (Sep 22 coverage audit, miss anatomy bar614/bar640):
    # when the 20-bar window crosses a session boundary, a deeper prior-day
    # extreme defeats the extreme-first check and the read falls through to
    # detect_legs/net-move — which then read the PRIOR DAY's up-move as the
    # active leg and flipped the bounce direction at exactly the two pivots
    # a trader would act on (Sep 17 02:45 3.5R and 09:15 10.2R, both read
    # dir=SHORT on down-flush LONG pivots). The trader's read is local: the
    # decline INTO this flush is the approach leg. When the current bar IS
    # the local (8-bar) extreme with >= 1 ATR of local displacement, that is
    # the active leg — the 1-ATR floor keeps a 1-bar dip inside a trend
    # from flipping the read. Pure look-left, no lookahead.
    _lb8 = min(8, i)
    if _lb8 >= 3:
        _win8_lo = lo[i - _lb8:i + 1]
        _win8_hi = hi[i - _lb8:i + 1]
        if lo[i] <= float(np.min(_win8_lo)) + 1e-9:
            _o8 = float(np.max(_win8_hi))
            _d8 = (_o8 - lo[i]) / max(atr, 1e-9)
            if _d8 >= 1.0:
                _o8_off = int(np.argmax(_win8_hi))
                return dict(direction="DOWN", disp_atr=_d8,
                            age=max(1, _lb8 - _o8_off),
                            extreme=float(lo[i]), origin=_o8)
        if hi[i] >= float(np.max(_win8_hi)) - 1e-9:
            _o8 = float(np.min(_win8_lo))
            _d8 = (hi[i] - _o8) / max(atr, 1e-9)
            if _d8 >= 1.0:
                _o8_off = int(np.argmin(_win8_lo))
                return dict(direction="UP", disp_atr=_d8,
                            age=max(1, _lb8 - _o8_off),
                            extreme=float(hi[i]), origin=_o8)

    if _detect_legs is not None:
        try:
            legs = _detect_legs(df, i, max_legs=1, min_candles=2)
            if legs:
                L = legs[0]
                d = "UP" if L.direction == "LONG" else "DOWN"
                return dict(direction=d, disp_atr=float(L.displacement_atr),
                            age=int(L.length), extreme=float(L.wick_extreme),
                            origin=float(L.leg_origin))
        except Exception:
            pass

    # Fallback: net move over the lookback window
    start = max(0, i - lookback)
    net = cl[i] - cl[start]
    if abs(net) < 0.8 * atr:
        return None
    age = lookback
    if net < 0:
        extreme = float(lo[start:i + 1].min())
        # origin: the high before the decline
        origin = float(hi[start:i + 1].max())
        return dict(direction="DOWN", disp_atr=abs(net) / atr, age=age,
                    extreme=extreme, origin=origin)
    extreme = float(hi[start:i + 1].max())
    origin = float(lo[start:i + 1].min())
    return dict(direction="UP", disp_atr=abs(net) / atr, age=age,
                extreme=extreme, origin=origin)


def _nearest_edge(df: pd.DataFrame, i: int, atr: float, tp_dir: str,
                  registry, zone_engine) -> Optional[dict]:
    """Nearest real edge in the bounce direction (zone_engine / registry)."""
    px = float(df["close"].iloc[i])
    ze = zone_engine
    if ze is None and registry is not None and ZoneEngine is not None:
        try:
            ze = ZoneEngine(registry)
        except Exception:
            ze = None
    if ze is not None and ze.has_registry:
        try:
            # zone_proximity_score answers "is price near a real edge in this
            # direction"; also need the LEVEL itself for distance — scan levels.
            # DIRECTION FIX (Sep 22 coverage audit): DIRECTION-AGNOSTIC
            # nearest-edge. The old per-side filters depended on how the leg
            # was read — but at fresh pivots the leg read itself flips (a V
            # bottom whose pivot bar closed bullish reads as an UP leg),
            # which excluded the pivot support and starved the ladder into
            # "edge beyond 3 ATR" on the day's biggest bounces (05:15 10.6R,
            # 02:45 8.0R, 11:30 10.0R). TERMINAL_ZONE means "price is AT a
            # real edge" — whichever side of price it sits on. At a V bottom
            # the pivot support is distance≈0 and wins; at an A top the
            # resistance does. Robust to leg-read flips by construction.
            best = None
            for lv in ze._active_levels():
                p = float(getattr(lv, "price", 0.0) or 0.0)
                if p <= 0:
                    continue
                d = abs(px - p) / max(atr, 1e-9)
                w = float(ze._zone_weight(lv))
                if best is None or d / max(w, 0.05) < best[0] / max(best[1], 0.05):
                    best = (d, w, p, getattr(lv, "level_type", "") or getattr(lv, "name", ""))
            if best is not None:
                name = str(best[3]) if best[3] else "REGISTRY_LEVEL"
                return dict(price=best[2], weight=best[1], dist_atr=best[0], name=name)
        except Exception:
            pass

    # Fallback: session/swing extremes + PDH/PDL + LOCAL swing pivots
    # (benchmark evidence, Sep 21: with only 96-bar extremes the fallback
    # starved — 15/17 benchmark bounces read "edge beyond 3 ATR" because a
    # 96-bar extreme can sit far away while the LOCAL pivot at the leg's
    # end is the actual edge being tested. Local 20-bar pivots close that
    # gap on any OHLC frame.)
    lo_all = df["low"].to_numpy(float)
    hi_all = df["high"].to_numpy(float)
    lo_n = lo_all[:i + 1]
    hi_n = hi_all[:i + 1]
    win20 = min(len(lo_n), 20)
    if win20 >= 5:
        cand_local_lo = float(np.min(lo_n[-win20:]))
        cand_local_hi = float(np.max(hi_n[-win20:]))
    win = min(len(lo_n), 96)
    cand = []
    for col, pol, nm in (("pdl", "support", "PDL"), ("pdh", "resistance", "PDH"),
                         ("session_low", "support", "SESSION_LOW"),
                         ("session_high", "resistance", "SESSION_HIGH")):
        if col in df.columns:
            v = df[col].iloc[i]
            if v is not None and not pd.isna(v):
                cand.append((float(v), pol, nm))
    # recent swing extremes
    if len(lo_n) >= win:
        cand.append((float(np.min(lo_n[-win:])), "support", "SWING_LOW_96"))
        cand.append((float(np.max(hi_n[-win:])), "resistance", "SWING_HIGH_96"))
    # LOCAL swing pivots (20-bar) — the edge the leg is actually testing
    if win20 >= 5:
        cand.append((cand_local_lo, "support", "SWING_LOW_20"))
        cand.append((cand_local_hi, "resistance", "SWING_HIGH_20"))
    # FLUSH extremes (last 3 bars, Sep 22 coverage audit): a fresh pivot's
    # wick IS the edge at distance≈0 — but it only enters the 20-bar menu
    # after later bars stop printing lower lows. Without it, the day's
    # biggest support reactions (05:15 10.6R, 02:45 8.0R) were invisible
    # for the exact bars a trader would act on them.
    if i >= 2:
        cand.append((float(np.min(lo_all[max(0, i - 2): i + 1])), "support", "FLUSH_LOW"))
        cand.append((float(np.max(hi_all[max(0, i - 2): i + 1])), "resistance", "FLUSH_HIGH"))
    best = None
    for p, pol, nm in cand:
        # DIRECTION-AGNOSTIC (Sep 22): nearest real edge on EITHER side.
        # At a fresh pivot the edge is the extreme just printed (distance≈0);
        # per-side polarity filters break exactly there when the leg read
        # flips. The rung below grades proximity/weight, not side.
        d = abs(px - p) / max(atr, 1e-9)
        if d > 3.0:
            continue
        w = 0.55  # session/swing extremes: real but unweighted here
        if best is None or d < best[0]:
            best = (d, w, p, nm)
    if best is None:
        return None
    return dict(price=best[2], weight=best[1], dist_atr=best[0], name=best[3])


def _exhaustion_read(df: pd.DataFrame, i: int, atr: float, leg_dir: str,
                     liquidity_levels: Optional[list],
                     override: Optional[dict] = None) -> tuple:
    """ExhaustionEngine + candle geometry + library counter-trend evidence.

    Reuses behavior's engines directly (no reimplementation). When the
    caller supplies `override` (its own already-computed exhaustion dict),
    that IS the read — behavior is not run twice. Returns
    (exhaustion_dict, library_summary_or_None).
    """
    if override is not None:
        try:
            return (dict(long=float(override.get("long", 0.5)),
                         short=float(override.get("short", 0.5))), None)
        except Exception:
            pass
    exh = dict(long=0.5, short=0.5)
    lib = None
    try:
        # VERIFICATION FIX (Sep 21 audit): this previously imported
        # 'BehaviorScorer', which does not exist — the ImportError was
        # swallowed and the ExhaustionEngine was NEVER read (the rung ran on
        # the extension-credit fallback only). BehaviorBundle is the real
        # entry point; its .score() already aggregates ExhaustionEngine +
        # candle geometry + the full library (A.8).
        from .behavior import BehaviorBundle
        scorer = getattr(_exhaustion_read, "_scorer", None)
        if scorer is None:
            scorer = BehaviorBundle()
            setattr(_exhaustion_read, "_scorer", scorer)
        res = scorer.score(df, i, liquidity_levels=liquidity_levels)
        exh = dict(long=float(res.get("exhaustion_long", 0.5)),
                   short=float(res.get("exhaustion_short", 0.5)))
        ce = res.get("candlestick_evidence") or {}
        lib = ce.get("library")
    except Exception:
        pass
    return exh, lib


def _reversal_trigger(df: pd.DataFrame, i: int, atr: float, leg: dict,
                      tp_dir: str, lookback: int) -> tuple:
    """Sweep + contextual-MSS via sweep_detector (existing module, reused).

    The trigger is GRADED: sweep quality (wick beyond level) x MSS evidence.
    Also credits a micro-BOS on the 5M-equivalent frame (last 3 closes beyond
    the leg origin on the engine frame) when the full MSS hasn't printed —
    the CRT_SNIPER early-trigger evidence, shared with the CRT path.
    """
    trig = 0.0
    ev: Dict[str, Any] = {}
    if leg_sweep_at is None or leg is None:
        return trig, ev

    extreme = float(leg.get("extreme", 0.0))
    origin = float(leg.get("origin", 0.0))
    if extreme <= 0 or origin <= 0:
        return trig, ev

    # Was the recent extreme a SWEEP of a real level? leg_sweep_at checks
    # the leg geometry INTO the level; use the level = the leg's own extreme
    # as tested against the prior structure (the sweep thesis).
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    # swept level = the pre-leg structure at the same side (min/max before leg start)
    age = int(leg.get("age", 0))
    start = max(1, i - max(age, 3) - 1)
    if tp_dir == "LONG":
        pre = lo[max(0, start - lookback):start]
        level = float(np.min(pre)) if len(pre) else extreme
        legdict = dict(leg_extreme=extreme, leg_origin=origin, leg_candles=max(age, 1))
        swept = leg_sweep_at(df, i, level, "LONG", atr, min_wick_ratio=0.25)
    else:
        pre = hi[max(0, start - lookback):start]
        level = float(np.max(pre)) if len(pre) else extreme
        legdict = dict(leg_extreme=extreme, leg_origin=origin, leg_candles=max(age, 1))
        swept = leg_sweep_at(df, i, level, "SHORT", atr, min_wick_ratio=0.25)

    if swept is not None:
        trig = 0.45
        ev["sweep"] = True
        ev["swept_level"] = round(level, 2)
        # reclaim evidence: close back beyond the level within last 2 bars
        if tp_dir == "LONG" and cl[i] > level:
            trig = max(trig, 0.6)
            ev["reclaim"] = True
        if tp_dir == "SHORT" and cl[i] < level:
            trig = max(trig, 0.6)
            ev["reclaim"] = True

    # Contextual MSS: the certification is a CLOSED bar beyond the leg
    # origin.  mss_broke_leg_origin scans i+1..i+3, which is empty live (so the
    # full-MSS grade could never fire in production) and lookahead in replay.
    # Read the same evidence from the last three CLOSED bars instead.
    recent = cl[max(0, i - 2):i + 1]
    if tp_dir == "LONG":
        full = bool(np.any(recent > origin))
    else:
        full = bool(np.any(recent < origin))
    if full:
        trig = max(trig, 0.85)
        ev["mss"] = True
    # graded micro-BOS fallback: last-3-bar close beyond origin
    if "mss" not in ev and age >= 2:
        recent = cl[max(0, i - 2):i + 1]
        if tp_dir == "LONG" and np.any(recent > origin):
            trig = max(trig, 0.7)
            ev["micro_bos"] = True
        elif tp_dir == "SHORT" and np.any(recent < origin):
            trig = max(trig, 0.7)
            ev["micro_bos"] = True

    return float(np.clip(trig, 0.0, 1.0)), ev


# ─────────────────────────────────────────────────────────────────────────────
# Consumer-facing convenience reads
# ─────────────────────────────────────────────────────────────────────────────

def tp_context_for_library(tp: dict) -> dict:
    """Project the shared state into the candle-library context axes."""
    ev = tp.get("evidence", {}) or {}
    ap = ev.get("approaching_edge", {}) or {}
    ex = ev.get("extension_building", {}) or {}
    liq = ev.get("reversal_trigger", {}) or {}
    bull = tp.get("direction") == "LONG"
    ext_v = float(ex.get("value", 0.0))
    liq_v = float(liq.get("value", 0.0))
    zone_v = float(ap.get("value", 0.0))
    return {
        ("zone_score_bull" if bull else "zone_score_bear"): zone_v,
        ("zone_score_bear" if bull else "zone_score_bull"): 0.3,
        ("extension_bull" if bull else "extension_bear"): ext_v,
        ("extension_bear" if bull else "extension_bull"): 0.3,
        ("liquidity_bull" if bull else "liquidity_bear"): liq_v,
        ("liquidity_bear" if bull else "liquidity_bull"): 0.3,
        ("structure_bull" if bull else "structure_bear"): float(
            np.clip(0.5 + 0.5 * float(tp.get("confidence", 0.0)), 0.0, 1.0)),
        ("structure_bear" if bull else "structure_bull"): 0.4,
    }
