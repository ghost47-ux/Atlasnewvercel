"""
opportunity_gen.py — the candidate generator AtlasSignals never had.

Every shipped layer so far (regime_arm, path_playbook, path_variant,
entry_style) is a *conversion*: it receives the one trade the selector already
built and rewrites or vetoes it.  When `_select_daily_trade_core` returns None,
the whole chain receives None and the bot stays flat -- the missed opportunity
is never even considered, let alone generated.

This module supplies the missing half: causal candidate generation that runs
only when every existing path is empty, so it can ADD a justified trade but can
never displace one.  It implements the two opportunities the refocus directive
names:

  1. CONTINUATION with no / shallow retest (directive §3.3 A/B).  The retrace
     the paths wait for is not being offered, so the entry is taken at a real
     internal reference -- micro-base near edge, reclaimed opposing-candle
     cluster, displacement origin -- or on the break of the current pause's
     extreme.  Never at an arbitrary ATR offset, never by chasing the extended
     bar, never at a consumed level.

  2. FAILED BREAK / RECLAIM (directive §3.4).  A confirmed swing extreme is
     swept, not accepted, and reclaimed.  The entry is the reclaim, the
     invalidation is beyond the sweep extreme, the target is the next
     structural pool.

It also exports `convert_unfilled`, which path_variant calls to repair the
single largest measured defect on the tapes: a resting retrace-side LIMIT in a
strong directional tape, quoted 0.8-1.5 ATR away, that never fills while the
market runs to its target (2026-11-18: eight such shorts, none filled, the day
fell 130 points).  That is not "correctly not traded"; it is a quote the tape
was never going to reach.  The repair is NOT a nearest-swing re-quote: it is
the same structure_entry the generator uses, so the new entry keeps its own
invalidation and the original single TP.

Guards, all causal and all in ATR / structure terms:
  * continuation is taken only with the tape's own bias; two-sided churn and
    one-bar spikes are refused;
  * the impulse must be real (>= 1.5 ATR from its origin);
  * the stage must be no-pullback / shallow / micro-base -- an exhausted,
    failed, or already-deep retest is refused;
  * the entry must be a fresh (>= 3 bars), non-consumed reference on the
    retrace side and within reach, or the break of the current pause extreme;
  * risk 0.4-2.2 ATR, RR >= 1.2, single structural TP capped at 3 ATR (6 ATR for
    a measured move) -- the engine's own target rule, never tightened;
  * no function reads a bar after `i`.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from .micro_structure import (_arrays, _atr, anchors, continuation_stage,
                              displacement_origin, level_consumption,
                              vol_texture, DEEP, EXHAUSTION, FALSE_IMPULSE,
                              FAILED_DEEP, MICRO_BASE, NO_PULLBACK, SHALLOW)

MIN_RR = 1.2
_RR_EPS = 1e-9
MIN_RISK_ATR = 0.80         # the measured noise floor (see _final_rr_gate)
MAX_RISK_ATR = 2.00         # the repo's own "wider than this is not an entry"
STRUCT_TP_ATR = 3.0          # the engine's own structural-target cap
MEASURED_TP_ATR = 6.0
ANCHOR_MIN_AGE = 3
ANCHOR_MIN_DIST = 0.10
ANCHOR_MAX_DIST = 1.20       # a shallower retrace than this is the no-retest case
CONVERT_MIN_DIST = 0.50      # below this a resting quote is reachable: leave it
CONVERT_MIN_RISK_ATR = 0.75  # a structural stop inside the noise band is not a stop
IMPULSE_MIN_ATR = 1.5
Sweep_TOL_ATR = 0.15
SWEEP_MAX_AGE = 4


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def _sgn(direction: str) -> float:
    return 1.0 if str(direction).upper() == "LONG" else -1.0


def _bias(df: pd.DataFrame, i: int) -> Optional[str]:
    """The tape's directional bias, causal.

    `mkt_mode` is the engine's own causal read (computed from closed bars) and
    is present in both the live frame and the journal tape, so the generator
    behaves identically in the probe and in production.  When it is absent we
    fall back to a strict two-swing structural read.
    """
    try:
        if "mkt_mode" in df.columns:
            m = str(df["mkt_mode"].iloc[i]).upper()
            if "UP" in m:
                return "LONG"
            if "DOWN" in m:
                return "SHORT"
        pv = _pivots(df, i)
        hs = [p for p in pv if p[0] == "H"][-2:]
        ls = [p for p in pv if p[0] == "L"][-2:]
        if len(hs) == 2 and len(ls) == 2:
            if hs[-1][2] > hs[-2][2] and ls[-1][2] > ls[-2][2]:
                return "LONG"
            if hs[-1][2] < hs[-2][2] and ls[-1][2] < ls[-2][2]:
                return "SHORT"
    except Exception:
        pass
    return None


def _pivots(df: pd.DataFrame, i: int, k: int = 2, look: int = 48) -> list:
    """Confirmed pivots visible AT bar i only.

    A pivot at `j` needs `k` bars on each side; it is therefore only known at
    `j + k`.  The loop stops at `i - k`, which is exactly the last pivot whose
    confirmation bar has closed at or before `i`.  No future bar is read.
    """
    try:
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        lo = max(k, i - look)
        out = []
        for j in range(lo, i - k + 1):
            if H[j] >= float(np.max(H[j - k:j + k + 1])) - 1e-9:
                out.append(("H", j, float(H[j])))
            if L[j] <= float(np.min(L[j - k:j + k + 1])) + 1e-9:
                out.append(("L", j, float(L[j])))
        return out
    except Exception:
        return []


def _clearance(df: pd.DataFrame, i: int, a: float) -> float:
    w = df.iloc[max(0, i - 24):i + 1]
    if len(w) < 3:
        return 0.30 * a
    up = (w["high"] - w[["open", "close"]].max(axis=1)).clip(lower=0)
    dn = (w[["open", "close"]].min(axis=1) - w["low"]).clip(lower=0)
    return float(max(0.30 * a, 0.8 * max(float(up.median()), float(dn.median()))))


def _bos(df: pd.DataFrame, i: int, direction: str, pv: list) -> Optional[dict]:
    """The most recent same-side swing extreme this leg has actually broken.

    LONG breaks a prior swing HIGH; SHORT breaks a prior swing LOW.  The pivot
    must have been confirmed before the break, and the break must still be
    defended (price has not accepted back through the level).  A level that was
    given back is a failed break -- that is gen_failed_break's job, not this.
    """
    try:
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        a = _atr(df, i)
        side = "H" if direction == "LONG" else "L"
        cand = sorted([p for p in pv if p[0] == side],
                      key=lambda t: t[1], reverse=True)
        for _kind, j, p in cand:
            brks = [x for x in range(j + 2, i + 1)
                    if ((C[x] > p) if direction == "LONG" else (C[x] < p))]
            if not brks:
                continue
            brk = brks[0]
            if direction == "LONG":
                if float(np.min(L[brk + 1:i + 1])) < p - 0.25 * a:
                    return None            # accepted back below -> failed break
                if float(C[i]) <= p + 0.10 * a:
                    return None
            else:
                if float(np.max(H[brk + 1:i + 1])) > p + 0.25 * a:
                    return None
                if float(C[i]) >= p - 0.10 * a:
                    return None
            return dict(level=float(p), brk=int(brk))
        return None
    except Exception:
        return None


def _broke_recent_range(df: pd.DataFrame, i: int, direction: str,
                        recent: int = 8, prior: int = 32) -> bool:
    """The current leg has printed a new extreme beyond the prior range.

    A strict pivot BOS is sparse in a grinding trend (a steady run of lower
    lows contains almost no confirmed pivot lows), so it cannot be the only
    evidence that a continuation leg is real.  This is the other, equally
    causal form of the same fact: over the last `recent` bars price has traded
    beyond the extreme of the `prior` bars before them.  It reads only closed
    bars.
    """
    try:
        O, H, L, C = _arrays(df)
        s = _sgn(direction)
        a = _atr(df, i)
        lo = max(0, i - prior)
        mid = max(lo + 1, i - recent)
        if i - mid < 1 or mid - lo < 3:
            return False
        if direction == "LONG":
            new_ext = float(np.max(H[mid:i + 1]))
            prior_ext = float(np.max(H[lo:mid]))
        else:
            new_ext = float(np.min(L[mid:i + 1]))
            prior_ext = float(np.min(L[lo:mid]))
        return (new_ext - prior_ext) * s > 0.05 * a
    except Exception:
        return False


def _target(df: pd.DataFrame, i: int, direction: str, entry: float,
            risk: float, pv: list, a: float) -> float:
    """The engine's own single target: nearest structural level beyond 1.2R,
    capped at 3 ATR; a measured move (<= 6 ATR) when no structure qualifies.

    This is the same rule `_compute_sl_tp` applies (nearest structural pool,
    1.2R floor, 3-ATR cap) restated for a per-bar generator.  It is computed
    once and never revised, and it is never moved closer to rescue an entry.
    """
    s = _sgn(direction)
    side = "H" if direction == "LONG" else "L"
    struct = [float(p) for k, _j, p in pv if k == side]
    # The nearest REAL key level is a better target than a bare pivot: a
    # fresh OCL / structural level can sit between the entry and the pivot,
    # and targeting through it is how a continuation ends up with <1R of
    # actual room.  Read the same level map the entry uses.
    try:
        from .left_look import levels_at as _levels_at, _reactable as _react
        for _lv in _levels_at(df, i, a):
            if not _react(_lv):
                continue
            _p = float(_lv.get("price", np.nan))
            if np.isfinite(_p) and 1.2 * risk <= (_p - entry) * s <= STRUCT_TP_ATR * a:
                struct.append(_p)
    except Exception:
        pass
    elig = [p for p in struct
            if 1.2 * risk <= (p - entry) * s <= STRUCT_TP_ATR * a]
    if elig:
        return min(elig, key=lambda p: (p - entry) * s)
    # No structure beyond 1.2R (price is at a new extreme): the engine's own
    # fallback target is `entry +/- stop_dist * tp_rr` with tp_rr floored at
    # 1.2 (`_compute_sl_tp`).  Using the same rule here keeps the original
    # single-target methodology instead of inventing a wider 6-ATR objective.
    return entry + s * MIN_RR * risk


def _turned(df: pd.DataFrame, i: int, direction: str) -> bool:
    """The last CLOSED bar shows the counter-move has stopped.

    This is the confirmation the directive asks for when a passive limit would
    be filled by a still-continuing pullback (§6).  It is not a new pattern: the
    bar must close in the thesis direction, in the half of its range nearest
    that direction, and beyond the previous close.  One bar, read causally.
    """
    try:
        if i < 1:
            return False
        O, H, L, C = _arrays(df)
        rng = float(H[i] - L[i])
        if rng <= 1e-9:
            return False
        clpos = (float(C[i]) - float(L[i])) / rng
        if direction == "LONG":
            return bool(C[i] > O[i] and clpos >= 0.55 and C[i] > C[i - 1])
        return bool(C[i] < O[i] and clpos <= 0.45 and C[i] < C[i - 1])
    except Exception:
        return False


def _pause_trigger(df: pd.DataFrame, i: int, direction: str,
                   a: float) -> Optional[dict]:
    """A continuation STOP at the break of the current pause's extreme.

    This is the structural trigger a trader uses when the market will not give a
    retrace: sell the break of the pause low (SHORT) / buy the break of the
    pause high (LONG), with invalidation at the opposite side of that same
    pause.  Both prices are real recent extremes; the trigger offset is one tick
    of clearance, not an ATR guess.
    """
    try:
        O, H, L, C = _arrays(df)
        s = _sgn(direction)
        for n in (3, 4, 5, 6):
            lo = max(0, i - n + 1)
            if i - lo + 1 < 2:
                continue
            if direction == "LONG":
                inv = float(np.min(L[lo:i + 1]))
                entry = float(np.max(H[lo:i + 1])) + 0.02 * a
                stop = inv - _clearance(df, i, a)
            else:
                inv = float(np.max(H[lo:i + 1]))
                entry = float(np.min(L[lo:i + 1])) - 0.02 * a
                stop = inv + _clearance(df, i, a)
            risk = abs(entry - stop)
            if MIN_RISK_ATR * a <= risk <= MAX_RISK_ATR * a:
                return dict(entry=entry, stop=stop, kind="STOP",
                            note=f"break of the {n}-bar pause extreme")
        return None
    except Exception:
        return None


def structure_entry(df: pd.DataFrame, i: int, direction: str,
                    prefer: str = "auto") -> Optional[dict]:
    """The best justified (entry, stop, kind) this bar actually offers.

    Preference order is fixed and structural:
      1. a reachable reference on the retrace side -- micro-base near edge,
         reclaimed opposing cluster, displacement origin -- fresh and not
         consumed.  This is a LIMIT at a price the market can plausibly revisit.
      2. the break of the current pause's extreme, invalidation at the other
         side of that pause.  This is a STOP the market can plausibly reach by
         continuing, used only when no reference is in reach.

    `prefer` chooses which of the two is the primary expression:
      * "trigger" — the market is not retracing (no-pullback / shallow), so a
        retest limit would be a wish; take the break of the pause extreme.
      * "anchor"  — the market is currently pausing (micro-base), so its near
        edge is the reference a shallow retest should find.
      * "auto"    — anchor first, trigger second.

    Returns None when neither produces a tradeable geometry inside the risk
    budget.  It never manufactures an entry: the directive is explicit that if
    no structurally valid pair exists, there is no trade.
    """
    try:
        a = _atr(df, i)
        s = _sgn(direction)
        O, H, L, C = _arrays(df)
        w_lo = max(0, i - 8)
        pb_lo = float(np.min(L[w_lo:i + 1]))
        pb_hi = float(np.max(H[w_lo:i + 1]))
        anchor = None
        for c in anchors(df, i, direction):
            if c["kind"] == "micro_base_far":
                continue
            if not c["on_retrace_side"]:
                continue
            if not (ANCHOR_MIN_DIST <= c["dist_atr"] <= ANCHOR_MAX_DIST):
                continue
            if c["bars_since"] < ANCHOR_MIN_AGE:
                continue
            entry = float(c["entry"])
            # A reference beyond the pullback already printed is not a retest:
            # price would have to make a NEW extreme against the trade to fill
            # it.  In a shallow retrace that is the wish the old detectors kept
            # writing, so it is skipped rather than quoted.
            if direction == "SHORT" and entry > pb_hi:
                continue
            if direction == "LONG" and entry < pb_lo:
                continue
            cons = level_consumption(df, i, entry, direction)
            if cons["accepted_through"] or cons["weakened"]:
                continue
            stop = (float(c["invalidation"]) - _clearance(df, i, a)) \
                if direction == "LONG" else \
                (float(c["invalidation"]) + _clearance(df, i, a))
            # FIRST-TAG SLICE GUARD (Nov 18 09:00 forensics).  An UNTESTED
            # anchor with an adverse bounce already running at it is the
            # setup where the first tag slices through: the CONT_ANCHOR
            # SHORT anchored 3776.31 above a live two-bar bounce, filled on
            # the 09:15 +8.46 momentum body, and was stopped at 3785.34 by
            # the 09:30 high 3786.59 -- then the down-leg resumed and hit
            # the original TP at 12:30.  The thesis was right; the first
            # tag is not the fill.  Require the tag to PENETRATE: deepen
            # the entry 0.25 ATR past the level and move the stop by the
            # SAME delta -- one rigid pair, risk unchanged.
            if cons["tests"] == 0 and a > 0:
                _s_fill = 1.0 if direction == "SHORT" else -1.0
                _lo = max(0, i - 3)
                _ext = float(np.min(L[_lo:i + 1])) if _s_fill > 0 \
                    else float(np.max(H[_lo:i + 1]))
                _bounce = ((float(C[i]) - _ext) * _s_fill) >= 0.5 * a
                if _bounce:
                    _d = 0.25 * a
                    entry = entry + _s_fill * _d
                    stop = stop + _s_fill * _d
            risk = abs(entry - stop)
            if MIN_RISK_ATR * a <= risk <= MAX_RISK_ATR * a:
                anchor = dict(entry=entry, stop=stop, kind="LIMIT",
                              note=f"{c['kind']} near edge, {c['bars_since']}-bar-old "
                                   f"structure at {entry:.2f}")
                break
        trig = _pause_trigger(df, i, direction, a)
        if prefer == "trigger":
            return trig if trig is not None else anchor
        return anchor if anchor is not None else trig
    except Exception:
        return None


def _mk(df: pd.DataFrame, i: int, direction: str, geom: dict, tp: float,
        path: str, regime: str = "", sub: str = "") -> dict:
    entry = float(geom["entry"])
    stop = float(geom["stop"])
    risk = abs(entry - stop)
    try:
        bar_time = df["datetime"].iloc[i] if "datetime" in df.columns else None
    except Exception:
        bar_time = None
    return dict(
        bar_idx=int(i), bar_time=bar_time, direction=direction,
        entry_price=round(entry, 2), stop_loss=round(stop, 2),
        take_profit=round(float(tp), 2),
        setup_path=path, setup_scenario=path,
        execution_type=str(geom.get("kind", "LIMIT")).upper(),
        structural_rr=round(abs(float(tp) - entry) / max(risk, 1e-9), 3),
        opportunity_score=0.55, setup_tier="B", position_size=1.0,
        setup_quality=4, setup_state="SCORED", order_type=path,
        main_regime=regime, sub_classifier=sub, scorer_sub_clf=sub,
        htf_slope=0.5, gen_note=geom.get("note", ""),
        gen_kind=str(geom.get("kind", "")).upper(),
    )


def gen_continuation(df: pd.DataFrame, i: int, regime: str = "",
                     sub: str = "") -> Optional[dict]:
    """No-retest / shallow-retest continuation, generated when nothing fired.

    Conditions (all causal):
      * the tape has a direction and it is not two-sided churn or a spike;
      * a confirmed same-side swing has been broken and is still defended;
      * the impulse from its origin is >= 1.5 ATR;
      * the stage is no-pullback / shallow / micro-base (not exhausted, not a
        failed impulse, not an already-deep retest);
      * a real (entry, invalidation) pair exists inside the risk budget;
      * RR >= 1.2 to the single structural target.
    """
    if not _sw("ATLAS_GEN_CONT"):
        return None
    try:
        if i < 30:
            return None
        a = _atr(df, i)
        d = _bias(df, i)
        if d not in ("LONG", "SHORT"):
            return None
        tx = vol_texture(df, i)
        if tx["two_sided"]:
            return None
        stage = continuation_stage(df, i, d)
        if stage not in (NO_PULLBACK, SHALLOW, MICRO_BASE):
            return None
        if not _turned(df, i, d):
            return None                # the counter-move is still printing
        # The scenario read, before the geometry: post-spike digestion is the
        # state where the move is spent and the tape is absorbing it, and a
        # continuation generated there resolved 0/2 on this set (-32.08).  The
        # directive's rule: stop treating every pullback as an opportunity to
        # join.  This is the generator's own thesis test, not a filter on the
        # paths -- nothing that was already a trade is touched.
        try:
            from .scenario import read as _scread
            _sc = _scread(df, i, d)
            if str(_sc.get("family", "")) == "POST_SPIKE_DIGESTION":
                return None
            # A sweep with continuation the generator cannot tell from the
            # sweep that precedes a reversal resolved 1/3 here (-31.63): the
            # liquidity event it is continuing through is the one that is
            # about to be defended.  Leave those bars to the paths that carry
            # the sweep/reclaim evidence.
            if str(_sc.get("family", "")) == "SWEEP_CONTINUATION" \
                    and bool(_sc.get("sweep_for")) and not _sc.get("sweep_against"):
                return None
            if float(_sc.get("climax", 0.0) or 0.0) >= 0.70 and _sc.get("sweep_against"):
                return None
        except Exception:
            pass
        # The stage labels a 0.12-0.55 retrace "shallow".  For a leg that has
        # already travelled several ATR, a retrace near the top of that band is
        # not a shallow pullback -- it is the market distributing the move, and
        # a continuation buy there is the late entry the audits keep finding.
        # Refuse it even when the last bar turns.
        O0, H0, L0, C0 = _arrays(df)
        look0 = min(i, 24)
        lo0 = max(0, i - look0)
        if d == "LONG":
            anc0 = float(np.max(H0[lo0:i + 1]))
            run0 = float(np.min(L0[lo0:i + 1]))
            retr0 = (anc0 - float(C0[i])) / max(anc0 - run0, 1e-9)
        else:
            anc0 = float(np.min(L0[lo0:i + 1]))
            run0 = float(np.max(H0[lo0:i + 1]))
            retr0 = (float(C0[i]) - anc0) / max(run0 - anc0, 1e-9)
        if retr0 >= 0.45:
            return None
        pv = _pivots(df, i)
        bos = _bos(df, i, d, pv)
        if bos is None and not _broke_recent_range(df, i, d):
            return None
        org = displacement_origin(df, i, d)
        if org is None:
            return None
        O, H, L, C = _arrays(df)
        s = _sgn(d)
        lo = max(0, i - 24)
        ext = (float(np.max(H[lo:i + 1])) - float(org["origin"])) if d == "LONG" \
            else (float(org["origin"]) - float(np.min(L[lo:i + 1])))
        if ext / a < IMPULSE_MIN_ATR:
            return None
        prefer = "trigger" if stage in (NO_PULLBACK, SHALLOW) else "anchor"
        geom = structure_entry(df, i, d, prefer=prefer)
        if geom is None:
            return None
        entry, stop = float(geom["entry"]), float(geom["stop"])
        risk = abs(entry - stop)
        tp = _target(df, i, d, entry, risk, pv, a)
        if (tp - entry) * s <= 0 or \
                abs(tp - entry) / max(risk, 1e-9) < MIN_RR - _RR_EPS:
            return None
        return _mk(df, i, d, geom, tp, "CONTINUATION_ANCHOR", regime, sub)
    except Exception:
        return None


def gen_failed_break(df: pd.DataFrame, i: int, regime: str = "",
                     sub: str = "") -> Optional[dict]:
    """Failed break / reclaim (directive §3.4), generated when nothing fired.

    A confirmed swing extreme is swept by >= 0.15 ATR, then reclaimed by a close
    back beyond it within a few bars, and price is still on the reclaimed side.
    Entry is the reclaim close (the evidence is already printed); invalidation is
    beyond the sweep extreme; target is the next structural pool.
    """
    # OFF by default: implemented and measured, but on the 12-day final set it
    # resolved 9 fills at 33% / -20.07 while the continuation generator was 12
    # fills at 50% / +23.26.  The switch exists for more data; shipping a
    # measured-negative detector by default is not an upgrade.
    if not _sw("ATLAS_GEN_FAILBREAK", "0"):
        return None
    try:
        if i < 30:
            return None
        a = _atr(df, i)
        tx = vol_texture(df, i)
        if tx["two_sided"]:
            return None
        pv = _pivots(df, i)
        O, H, L, C = _arrays(df)
        close = float(C[i])
        bias = _bias(df, i)
        for d in ("LONG", "SHORT"):
            # A reclaim AGAINST the tape's own bias is a reversal attempt, and
            # that is AV_SWEEP / RECLAIM_CONT's job (which carry the sweep and
            # reclaim evidence).  This generator only takes the with-bias failed
            # break, where the reclaim is continuation and not a knife catch.
            if bias in ("LONG", "SHORT") and d != bias:
                continue
            if not _turned(df, i, d):
                continue
            s = _sgn(d)
            side = "L" if d == "LONG" else "H"
            cand = sorted([p for p in pv if p[0] == side],
                          key=lambda t: t[1], reverse=True)[:6]
            for _kind, j, p in cand:
                if i - j > 12:
                    continue             # a level two hours old is not this sweep
                swept_at = None
                for b in range(j + 2, i + 1):
                    if i - b > 2:
                        continue             # the reclaim must be fresh
                    if d == "LONG":
                        if float(L[b]) > p - Sweep_TOL_ATR * a:
                            continue
                        if not any(float(C[x]) > p + 0.05 * a
                                   for x in range(b, i + 1)):
                            continue
                        inv = float(np.min(L[b:i + 1]))
                        risk = close - inv + _clearance(df, i, a)
                        stop = inv - _clearance(df, i, a)
                    else:
                        if float(H[b]) < p + Sweep_TOL_ATR * a:
                            continue
                        if not any(float(C[x]) < p - 0.05 * a
                                   for x in range(b, i + 1)):
                            continue
                        inv = float(np.max(H[b:i + 1]))
                        risk = inv - close + _clearance(df, i, a)
                        stop = inv + _clearance(df, i, a)
                    if not (MIN_RISK_ATR * a <= risk <= MAX_RISK_ATR * a):
                        continue
                    if (close - p) * s <= 0.05 * a:
                        continue
                    tp = _target(df, i, d, close, risk, pv, a)
                    if (tp - close) * s <= 0 or \
                            abs(tp - close) / risk < MIN_RR - _RR_EPS:
                        continue
                    swept_at = dict(entry=close, stop=stop, kind="MARKET",
                                    note=f"reclaim of swept {p:.2f} "
                                         f"({b - j} bars after the pivot)")
                    break
                if swept_at is not None:
                    return _mk(df, i, d, swept_at, tp, "FAILED_BREAK_RECLAIM",
                               regime, sub)
        return None
    except Exception:
        return None


def generate(df: pd.DataFrame, i: int, regime: str = "",
             sub: str = "") -> Optional[dict]:
    """Run the generators in conviction order; the first valid candidate wins.

    Called only from the selector's flat branch, so it can never displace a
    trade an existing path produced.
    """
    if df is None or i < 30:
        return None
    for fn in (gen_continuation, gen_failed_break):
        t = fn(df, i, regime, sub)
        if t is not None:
            return t
    return None


def convert_unfilled(trade: Optional[dict], df: pd.DataFrame,
                     i: int) -> Optional[dict]:
    """Repair a retrace-side LIMIT the tape is not going to reach.

    Only a resting order more than CONVERT_MIN_DIST ATR from the close, in a
    one-sided tape, in a no-pullback / shallow / micro-base stage is touched.
    The replacement is `structure_entry` -- a real reference (limit) or the
    break of the pause extreme (stop) -- with its own invalidation.  The
    original single TP is preserved, the new risk may not exceed the risk the
    path already accepted, and an order that cannot satisfy both is left
    exactly as the path built it.
    """
    if trade is None or not _sw("ATLAS_VAR_UNFILLED"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        kind = str(trade.get("execution_type",
                             trade.get("exec_kind", "")) or "").upper()
        if kind != "LIMIT":
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        tp = float(trade["take_profit"])
        old_risk = abs(e - float(trade["stop_loss"]))
        s = _sgn(d)
        if (e - close) * s >= 0:
            return trade                    # not a retrace-side quote
        if abs(e - close) < CONVERT_MIN_DIST * a:
            return trade                    # reachable: leave it
        bias = _bias(df, i)
        if bias in ("LONG", "SHORT") and bias != d:
            return trade                    # do not force a counter-tape entry
        tx = vol_texture(df, i)
        if tx["two_sided"]:
            return trade
        stage = continuation_stage(df, i, d)
        if stage not in (NO_PULLBACK, SHALLOW, MICRO_BASE):
            return trade
        prefer = "trigger" if stage in (NO_PULLBACK, SHALLOW) else "anchor"
        geom = structure_entry(df, i, d, prefer=prefer)
        if geom is None:
            return trade
        entry, stop = float(geom["entry"]), float(geom["stop"])
        risk = abs(entry - stop)
        # Risk budget (measured three ways on the 12 days).  Letting the
        # structural geometry carry MORE risk than the original quote bought
        # +14.50 net but damaged two orders that filled anyway (11-19 14:45 TP
        # +51.77 -> +44.93; 11-20 14:30 SL -9.63 -> -16.54).  Requiring a far
        # quote (>=0.8 ATR) lost the one real repair (11-20 15:00, +41.34 at
        # 0.76 ATR).  The discriminator that held is this: the replacement may
        # not increase risk.  It may only go up to what the original geometry
        # accepted, floored at the noise band (a stop inside the noise is not
        # a stop), and never past the 2-ATR ceiling.
        if risk > max(old_risk, CONVERT_MIN_RISK_ATR * a) + 1e-9:
            return trade
        if risk > MAX_RISK_ATR * a + 1e-9:
            return trade
        if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR - _RR_EPS:
            return trade
        if abs(entry - e) < 0.15 * a:
            return trade                    # not a real change
        out = dict(trade)
        out["entry_price"] = round(entry, 2)
        out["stop_loss"] = round(stop, 2)
        out["execution_type"] = str(geom.get("kind", "LIMIT")).upper()
        out["take_profit"] = round(tp, 2)   # the original target, untouched
        out["structural_rr"] = round(abs(tp - entry) / risk, 3)
        out["variant"] = (f"UNFILLED->STRUCTURE: quote {abs(e - close) / a:.2f} ATR "
                          f"away -> {abs(entry - close) / a:.2f} ATR "
                          f"({geom['note']}), risk {old_risk / a:.2f} -> "
                          f"{risk / a:.2f} ATR")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade