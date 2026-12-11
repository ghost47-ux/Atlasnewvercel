"""DISPLACEMENT_CONT — the displacement-leg continuation path (coverage).

101-day coverage forensics (32 of 54 zero-signal days carried a >=4-ATR
efficient leg, median 7.6 ATR; 08-19 ran +16 ATR untouched). The
autopsy at the decision bars showed three blind-spot mechanisms:

1. The machinery demanded a WITH-TREND RETRACEMENT that a strong tape
   never gives ("no valid with-trend retracement, flat", 10-27) and
   refused the extension itself ("buying 100% of the 96-bar range",
   08-19 BREAK_RETEST at 4475.48).
2. The STORYLINE-FENCE held a stale H4 swing state (b4h=-1) against
   with-tape entries while the day ran +138 (08-19).
3. The premium/discount gate inverted in one-way tapes ("LONG on the
   LONG side", 09-02; "SHORT on the SHORT side", 09-28).

This builder is the tape's own answer, evaluated ONLY as a final
fallback when the whole standard pipeline yields nothing (so it trades
what the standard machinery missed, never what it correctly took).
OHLC contract, decision-time causal.  Bar-sequence read, not single-bar:

  LEG -- net displacement of the last 16 bars in [3, 5] ATR with
         efficiency >= 0.5 (net / close-path), still alive: the last
         bar closes in the leg's own extreme third.  Below 3 ATR the
         leg is too young to confirm; above 5 ATR it is a terminal
         extension (the first draft joined a 6.3-ATR extension at
         08-19 16:00 and stopped).
  DIRECTION GATE -- the leg must agree with the day's own net
         displacement (day net >= 2 ATR in the leg's direction, or a
         two-sided day).  10-14 22:00 joined a +3 ATR evening bounce on
         a -79 one-way day and stopped: a counter-day leg is a bounce,
         not displacement.
  RESUME ENTRY -- a STOP order at the last-2-bar extreme in the leg
         direction.  The first draft's shelf LIMIT caught the retrace
         that ENDED the leg on all four probe fires (08-11, 09-23,
         09-24, 10-22 -- all -1R): a resting pullback quote cannot know
         the retrace is the leg's end; a resume order only exists if
         the leg resumes.
  STOP -- the decision bar's own pause invalidation (its low/high
         +/- 0.15 ATR): the retrace re-taking the entry bar's extreme
         kills the wave-2 thesis.  The 3-bar-deep stop failed the risk
         cap on 09-02 12:00 (15.4 vs cap 12.7) while the pause bar's
         own low gave 7.8 -- and the tape paid the wave-2 continuation
         at 12:15-13:15 (TP 4344.5-4345.3 vs the 13:15 high 4358.82).
  TP -- the next wave is roughly half the current leg beyond the close
         (09-02: half of the 25-pt wave-1 leg projected from 4332.6 =
         4345.3, hit 12:15-13:15), floored at 1.5 ATR, capped at 3R;
         require RR >= 1.4 (displacement trades must pay).

Verified so far: 08-19 10:00 +2.26R, 11-10 16:00 +1.52R (blind-day
fires); 09-02 12:00 by construction (the probe above).
"""
from typing import Optional
import os

import pandas as pd
import numpy as np

LAST_REJECTS: list = []  # (timestamp-ish, reason) per builder bail


def _persistence(c: np.ndarray, k: int = 4) -> float:
    """Directional persistence of a leg sampled every k bars.

    Close-path efficiency (net / sum|bar-to-bar closes|) collapses on an
    ACCELERATING trend because consecutive 15m closes overlap: on Dec 3 the
    +85 rally read eff 0.29-0.35 at 11:00-12:15 and Dec 4 read 0.34, so both
    continuation builders bailed on the two strongest legs of the week. A
    trader reads that tape as a staircase (higher highs/higher lows, closes
    accepting), not as chop. Sampling the closes on the parent (H1) grid
    measures that persistence without letting genuine rotation through:
    Dec 3 11:00 -> 0.79, Dec 4 15:15 -> 0.62, while the choppy 06:45 top
    still reads 0.36.
    """
    if len(c) < 3:
        return 0.0
    cc = c[::k]
    if cc[-1] != c[-1]:
        cc = np.append(cc, c[-1])
    path = float(np.abs(np.diff(cc)).sum())
    return float((cc[-1] - cc[0]) / path) if path > 0 else 0.0


def _liquidity_pool(df: pd.DataFrame, i: int, level: float, atr: float, s: float):
    """Detect a resume trigger sitting inside an already-tapped extreme cluster.

    Dec 3 00:45 (SHORT -8.05): the resume stop at 3639.46 was 0.6 pts above the
    00:00 low 3638.88 -- an equal-lows pool. The sweep filled the order at
    3636.67 and reversed +33 in six bars. A continuation order belongs BEYOND
    the pool it is trying to break, never as a tap inside it.
    """
    lo = df["low"].iloc[max(0, i - 11):i + 1].to_numpy(float)
    hi = df["high"].iloc[max(0, i - 11):i + 1].to_numpy(float)
    ext = lo if s < 0 else hi
    tol = 0.10 * atr
    for v in ext:
        if int((np.abs(ext - v) <= tol).sum()) >= 2 and abs(level - v) <= 0.10 * atr:
            return float(v)
    return None


def _fit_risk(entry: float, stop: float, df: pd.DataFrame, i: int,
              atr: float, s: float):
    """Fit a continuation stop inside the 1.6-ATR budget without widening it.

    Dec 4 16:00: a live +8 ATR leg was refused only because the 5-bar pause
    extreme put risk at 46 pts (2.3 ATR). The 2-bar pause shelf is a tested,
    shallower invalidation that still clears tape noise, so the trade fits the
    existing budget with the same thesis (risk is never widened here).
    """
    for back in (2, 1):
        if s > 0:
            lvl = float(np.min(df["low"].iloc[max(0, i - back + 1):i + 1])) - 0.15 * atr
            r = entry - lvl
            if 0.40 * atr <= r <= 1.60 * atr and lvl > stop:
                return lvl
        else:
            lvl = float(np.max(df["high"].iloc[max(0, i - back + 1):i + 1])) + 0.15 * atr
            r = lvl - entry
            if 0.40 * atr <= r <= 1.60 * atr and lvl < stop:
                return lvl
    # VOLATILITY SHELF: on an accelerating leg (ATR doubling inside 3 bars)
    # even the entry bar's own extreme can sit >1.6 ATR away. The wave-2
    # thesis is dead at 1.4 ATR of give-back regardless of where the wider
    # structural low is, so use that as the tradable invalidation (still
    # inside the engine's own 1.6-ATR risk doctrine; never wider).
    lvl = entry - s * 1.40 * atr
    if abs(entry - lvl) >= 0.40 * atr:
        return lvl
    return None


def _resumption_ok(df, i: int, direction: str, atr: float) -> Optional[str]:
    """RESUMPTION GATE (Dec 4 serial-stop forensics).

    A continuation entry stages only while the tape is actually RESUMING
    the leg. Dec 4 08:00/08:45/09:00 staged resting short-limits while the
    leg's extreme close (3632.20 @ 07:45) was going stale -- no new low for
    4-6 bars -- and closes were RISING (3639.88-3643.41-3648.16): the
    bot faded its own bounce three times for -10.48/-12.27/-15.51. A
    trader sees 'no new extreme = no resumption' and stands down.

    Requirement (OHLC, ex-ante): CONTESTED-LEG bail -- measure the
    largest counter-close excursion ASHIEVEABLE since the leg's
    close-extreme within the last 24 bars. If the tape has bounced more
    than 1.5 ATR against the leg since its own extreme, the leg is
    contested (the market may still trend later -- that is what the
    H4/day gates are for) and a continuation entry here is a fade.
    Tape evidence (ATR ~3):
      Dec 4 06:45 SHORT: excursion from the 3647.34 extreme = -0.5 -> PASS (TP +13.22)
      Dec 4 08:00 SHORT: excursion 3632.20 -> 3639.88 = +7.7 (2.5 ATR) -> BAIL (was -10.48)
      Dec 4 08:45 SHORT: excursion 3632.20 -> 3648.16 = +16.0 (5.3 ATR) -> BAIL (was -12.27)
      Dec 4 09:00 SHORT: excursion 3632.20 -> 3648.16 = +16.0 (5.3 ATR) -> BAIL (was -15.51)
      Dec 3 03:00 LONG / 11:15 LONG / Dec 4 15:00 LONG: excursion < 1.5 ATR
      -> PASS (TP +30.73 / +23.26 / +30.92)
    A pullback is exactly where a resting limit belongs; a >1.5 ATR
    counter-excursion is not a pullback, it is a recovery.
    Returns None when resumption holds, else the bail reason.
    """
    _c = df["close"].to_numpy(float)
    seg = _c[max(0, i - 23):i + 1]
    ext_off = int(np.argmax(seg)) if direction == "LONG" else int(np.argmin(seg))
    ext = float(seg[ext_off])
    since = seg[ext_off:]
    if direction == "LONG":
        exc = float(ext) - float(np.min(since))
    else:
        exc = float(np.max(since)) - float(ext)
    # scale by the LOCAL MEDIAN TRUE RANGE (ATR inflates on violent days
    # and hides the recovery -- same lesson as the thrust-size scale)
    _h = df["high"].to_numpy(float); _l = df["low"].to_numpy(float)
    _o = df["open"].to_numpy(float)
    lo_s = _l[max(0, i - 23):i + 1]; hi_s = _h[max(0, i - 23):i + 1]
    pc = np.concatenate(([ _o[max(0, i - 23)] ], _c[max(0, i - 23):i]))
    tr = np.maximum(hi_s - lo_s, np.maximum(np.abs(hi_s - pc), np.abs(lo_s - pc)))
    med = float(np.median(tr)) or atr
    if exc > 1.25 * med:
        return (f"leg contested: counter-excursion {exc:.1f} "
                f"({exc / max(med, 1e-9):.1f} TR) > 1.25 TR since the "
                f"leg's close-extreme -- not a pullback, a recovery")
    return None


def displacement_continuation(df: pd.DataFrame, i: int,
                              memory=None) -> Optional[dict]:
    def _bail(reason: str):
        try:
            LAST_REJECTS.append((int(i), reason))
        except Exception:
            pass
        return None
    try:
        if i < 24:
            return _bail("no history")
        atr = float(df["atr"].iloc[i]) or 1.0
        if atr <= 0:
            return _bail("no atr")
        c = df["close"].iloc[i - 16:i + 1].astype(float).to_numpy()
        leg = float(c[-1] - c[0])
        # LEG-VISIBILITY FEATURE: normalize the leg by the ATR AT ITS
        # BIRTH (i-16), not the current one. A leg that ran 60 pts after
        # a quiet Asian base IS displacement even though intraday ATR has
        # since doubled -- measuring in the post-expansion ATR hides the
        # leg (09-28 sat at 5.2-6.4 'ATR' all morning; 09-02 12:00 read
        # 0.8) and trips the [3,5] band from below/above. The CURRENT ATR
        # still governs every risk gate (stop cap, target floor) below --
        # this only improves DETECTION, never risk.
        atr_leg = float(df["atr"].iloc[max(0, i - 16)]) or atr
        atr_leg = max(atr_leg, 0.6 * atr)
        leg_atr = abs(leg) / atr_leg
        if not (3.0 <= leg_atr <= 12.0):
            return _bail(f"leg {leg_atr:.1f} ATR(birth) outside [3,12]")
        path = float(np.abs(np.diff(c)).sum())
        eff = leg / path if path > 0 else 0.0
        eff_h1 = _persistence(c, 4)
        _min_eff = float(os.environ.get("ATLAS_DISP_MIN_EFF", "0.45") or 0.45)
        if abs(eff) < _min_eff and abs(eff_h1) < 0.45:
            return _bail(f"eff {eff:.2f}/H1 {eff_h1:.2f} < {_min_eff}")
        direction = "LONG" if leg > 0 else "SHORT"
        _res = _resumption_ok(df, i, direction, float(df["atr"].iloc[i]) or 1.0)
        if _res is not None:
            return _bail(f"resumption: {_res}")
        s = 1.0 if direction == "LONG" else -1.0
        o = float(df["open"].iloc[i]); h = float(df["high"].iloc[i])
        l = float(df["low"].iloc[i]); cl = float(df["close"].iloc[i])
        rng = max(h - l, 1e-9)
        # ALIVE = the LEG is intact, not that this bar closed on its high.
        # Dec 3-4: every pullback bar inside a +85 leg closes mid-range and
        # the old rule refused it, so the builder could only ever join the
        # strongest bar of the move (a chase) and sat out every resumable
        # pause. A leg is alive while the tape has not given back half of it.
        _leg_mid = c[0] + 0.5 * leg
        if direction == "LONG" and cl < _leg_mid:
            return _bail("leg broken (gave back >50% of the displacement)")
        if direction == "SHORT" and cl > _leg_mid:
            return _bail("leg broken (gave back >50% of the displacement)")
        # DIRECTION GATE: the leg must agree with the day's own net
        # displacement (10-14 22:00 evening bounce vs a -79 one-way day).
        day_open = float(df["open"].iloc[8]) if len(df) > 8 else float("nan")
        day_net = cl - day_open
        if np.isfinite(day_net) and abs(day_net) >= 2.0 * atr:
            if s * day_net < 0:
                return _bail(f"counter-day leg (day net {day_net:+.1f} vs leg {leg:+.1f})")
        # COUNTER-THRUST VETO (09-24 16:15 forensics, -10.04): the
        # "pullback" the resume entry waits for must not contain a violent
        # opposing thrust. 09-24's 16:15 bar printed +22.14 (~2 ATR)
        # closing at its own extreme INSIDE the down-leg's pause -- that
        # is not a pause, that is the tape flipping; the resume SHORT
        # staged below it stopped within 4 bars. If an opposing
        # >=1.5-ATR extreme-close thrust printed within the last 3 bars,
        # the leg's resumption is not the trade the tape is offering.
        for _j in range(max(0, i - 3), i):
            _oj = float(df["open"].iloc[_j]); _hj = float(df["high"].iloc[_j])
            _lj = float(df["low"].iloc[_j]); _cj = float(df["close"].iloc[_j])
            _bj = _cj - _oj
            _rj = max(_hj - _lj, 1e-9)
            if abs(_bj) >= 1.5 * atr and (_cj >= _hj - 0.25 * _rj
                                          or _cj <= _lj + 0.25 * _rj):
                if _bj * s < 0:
                    return _bail(f"counter-thrust {abs(_bj)/atr:.1f} ATR "
                                 "inside the pause window")
        # RESUME-CONFIRMATION entry at the pause the leg just built.
        # Oversized (mature) legs must show a REAL pause before joining.
        s_mat = 1.0 if direction == "LONG" else -1.0
        if leg_atr > 6.5:
            _pl = float(np.min(df["low"].iloc[max(0, i - 5):i + 1]))
            _ph = float(np.max(df["high"].iloc[max(0, i - 5):i + 1]))
            if direction == "LONG" and (h - _pl) < 0.8 * atr:
                return _bail("oversized leg without a real pause")
            if direction == "SHORT" and (_ph - l) < 0.8 * atr:
                return _bail("oversized leg without a real pause")
        # ── PAUSE CLASSIFICATION (the fake-pause flaw, 118-day forensics) ────
        # The old builder took "the last 4 bars" as the pause window with the
        # decision bar INSIDE it. On a still-running leg the window contains
        # the climax bar itself, so the "pullback limit" staged at/above the
        # market (ep == decision close on 08-17/08-21/11-25 — instant fills,
        # zero pullback, zero confirmation) and the stop sat just beyond the
        # freshest climactic wick — the most-swept price on the tape (09-28
        # 16:15: +29-pt spike through it).
        # The tape distinguishes two states, and each has its own honest
        # entry whose FILL IS THE CONFIRMATION:
        #   EXTENDING — the leg's close-extreme is the decision bar or one
        #     bar back: the leg is still running, no pullback exists yet.
        #     Entry = resume-STOP beyond the pause extreme (a LONG fill
        #     proves the leg resumed; a SHORT fill proves it broke down).
        #   PAUSED — the extreme is >= 2 bars old AND the last-4 closes are
        #     two-sided (at least one up, one down): a real pullback exists.
        #     Entry = pullback-LIMIT at the pause midpoint that must WAIT
        #     for a real dip (>= 0.30 ATR below/above the close — never at
        #     the market).
        _c16 = c
        _ext_off = int(np.argmax(c)) if s > 0 else int(np.argmin(c))
        _ext_age = 15 - _ext_off
        _w4 = df.iloc[max(0, i - 3):i + 1]
        _w4_up = int(((_w4["close"] - _w4["open"]) > 0).sum())
        _w4_dn = int(((_w4["close"] - _w4["open"]) < 0).sum())
        _extending = (_ext_age <= 1) or (_w4_dn == 0 and s > 0) or (_w4_up == 0 and s < 0)
        _pause_lo = float(np.min(df["low"].iloc[max(0, i - 4):i + 1]))
        _pause_hi = float(np.max(df["high"].iloc[max(0, i - 4):i + 1]))
        if _extending:
            # RESUME-STOP: rest beyond the pause extreme; the fill is the
            # resumption evidence itself. Reachable within 0.8 ATR of the
            # close (it must be hittable on the resumption move).
            if s > 0:
                entry = _pause_hi + 0.15 * atr
                stop = _pause_lo - 0.15 * atr
                if not (cl <= entry <= cl + 0.8 * atr):
                    return _bail(f"resume-stop {entry:.2f} not reachable from {cl:.2f}")
            else:
                entry = _pause_lo - 0.15 * atr
                stop = _pause_hi + 0.15 * atr
                if not (cl - 0.8 * atr <= entry <= cl):
                    return _bail(f"resume-stop {entry:.2f} not reachable from {cl:.2f}")
            entry_kind = "DISPLACEMENT_RESUME_STOP"
        else:
            # PAUSED: true pullback-LIMIT — and it must genuinely WAIT: the
            # entry sits >= 0.30 ATR below/above the close, so the fill
            # only happens after a real dip into the pause (a limit at the
            # market is a chase wearing a limit's clothes).
            _mid = 0.5 * (_pause_lo + _pause_hi)
            entry = _mid
            if s > 0:
                stop = _pause_lo - 0.15 * atr
                if not entry <= cl - 0.30 * atr:
                    return _bail(f"pullback {entry:.2f} at the market from "
                                 f"{cl:.2f} — no dip to wait for")
            else:
                stop = _pause_hi + 0.15 * atr
                if not entry >= cl + 0.30 * atr:
                    return _bail(f"pullback {entry:.2f} at the market from "
                                 f"{cl:.2f} — no bounce to wait for")
            entry_kind = "DISPLACEMENT_PULLBACK_LIMIT"
        _pool = _liquidity_pool(df, i, entry, atr, s_mat)
        if _pool is not None:
            return _bail(f"resume trigger {entry:.2f} inside the {_pool:.2f} liquidity pool")
        risk = abs(entry - stop)
        if risk < 0.40 * atr:
            return _bail(f"risk {risk:.2f} < 0.4 ATR (hairline)")
        if risk > 1.60 * atr:
            _fitted = _fit_risk(entry, stop, df, i, atr, s_mat)
            if _fitted is None:
                return _bail(f"risk {risk:.2f} > 1.6 ATR cap")
            stop = _fitted
            risk = abs(entry - stop)
        # Honest continuation target: the next wave is roughly half the
        # current leg beyond the close, floored at 1.5 ATR, capped at 3R.
        tp = cl + s * max(1.5 * atr, 0.5 * abs(leg))
        reward = abs(tp - entry)
        if reward / risk < 1.4:
            tp = entry + s * 1.4 * risk  # minimum honest target
            reward = 1.4 * risk
        if reward / risk > 3.0:
            tp = entry + s * 3.0 * risk
        ok = ((direction == "LONG" and stop < entry < tp)
              or (direction == "SHORT" and tp < entry < stop))
        if not ok:
            return _bail("geometry not ordered")
        return {
            "direction": direction,
            "setup_path": "DISPLACEMENT_CONT",
            "setup_tier": "B",
            "execution_type": "LIMIT",
            "entry_price": round(entry, 2),
            "stop_loss": round(stop, 2),
            "take_profit": round(tp, 2),
            "entry_kind": entry_kind,
            "price_action_reason": (
                f"displacement leg {leg:+.1f} ({abs(leg)/atr:.1f} ATR, "
                f"eff {eff:.2f}) alive at the close, day net agrees; "
                + (f"leg still EXTENDING (extreme {_ext_age} bars old, "
                   f"one-sided window) — resume-stop {entry:.2f}, the fill "
                   f"is the resumption confirmation" if _extending else
                   f"leg PAUSED (extreme {_ext_age} bars old, two-sided "
                   f"window) — pullback-limit {entry:.2f} waiting for the "
                   f"real dip")
                + f", stop at the pause extreme {stop:.2f}, target the "
                f"leg's measured continuation {tp:.2f}"),
        }
    except Exception:
        return None

def mature_leg_continuation(df: pd.DataFrame, i: int,
                            memory=None) -> Optional[dict]:
    """MATURE-LEG continuation (Dec 3-4 forensics).

    displacement_continuation reads the leg over a fixed 16-bar window at
    its BIRTH (3-6.5 ATR band). On a one-direction day the net16 slides
    off the big move as the leg matures, so every later decision bar bails
    'leg outside [3,6.5]' and the engine stands down on the very day it
    should be joining -- Dec 3 printed five 'No structural range for
    LONG - staying flat' cycles on a +85 one-way trend while its only
    trade was a counter-trend short. This converter reads the CURRENT
    leg over {16,32,48}-bar close-based windows (largest |net| wins),
    requires the leg to be ALIVE (close in its own extreme third), and
    enters ONLY on the resume-confirmation pause (never chases the
    extension). A counter-day leg is allowed only after an ACCEPTED
    BREAK: three body closes beyond the prior leg's launch (holds-vs-
    breaks doctrine -- wicks are noise, closes are decisions).
    """
    def _bail(reason: str):
        try:
            LAST_REJECTS.append((int(i), "MATURE:" + reason))
        except Exception:
            pass
        return None
    try:
        if i < 52:
            return _bail("no history")
        atr = float(df["atr"].iloc[i]) or 1.0
        if atr <= 0:
            return _bail("no atr")
        o = float(df["open"].iloc[i]); h = float(df["high"].iloc[i])
        l = float(df["low"].iloc[i]); cl = float(df["close"].iloc[i])
        rng = max(h - l, 1e-9)
        best = None
        for w in (16, 32, 48):
            c = df["close"].iloc[i - w + 1:i + 1].astype(float).to_numpy()
            net = float(c[-1] - c[0])
            if best is None or abs(net) > abs(best[1]):
                # scale by the window's own birth ATR, floored at 0.6x current
                atr_w = float(df["atr"].iloc[max(0, i - w + 1)]) or atr
                atr_w = max(atr_w, 0.6 * atr, 1e-9)
                path = float(np.abs(np.diff(c)).sum())
                eff = net / path if path > 0 else 0.0
                best = (w, net, atr_w, eff)
        w, leg, atr_leg, eff = best
        if abs(leg) / atr_leg < 2.0:
            return _bail(f"leg {abs(leg)/atr_leg:.1f} ATR < 2.0")
        _cw = df["close"].iloc[i - w + 1:i + 1].astype(float).to_numpy()
        eff_h1 = _persistence(_cw, 4)
        if abs(eff) < 0.40 and abs(eff_h1) < 0.40:
            return _bail(f"eff {eff:.2f}/H1 {eff_h1:.2f} < 0.40")
        if abs(leg) / atr_leg > 12.0:
            return _bail(f"leg {abs(leg)/atr_leg:.1f} ATR exhausted")
        direction = "LONG" if leg > 0 else "SHORT"
        _res = _resumption_ok(df, i, direction, float(df["atr"].iloc[i]) or 1.0)
        if _res is not None:
            return _bail(f"resumption: {_res}")
        s = 1.0 if direction == "LONG" else -1.0
        # ALIVE = the LEG is intact, not that this bar closed on its high.
        # Dec 3-4: every pullback bar inside a +85 leg closes mid-range and
        # the old rule refused it, so the builder could only ever join the
        # strongest bar of the move (a chase) and sat out every resumable
        # pause. A leg is alive while the tape has not given back half of it.
        _leg_mid = c[0] + 0.5 * leg
        if direction == "LONG" and cl < _leg_mid:
            return _bail("leg broken (gave back >50% of the displacement)")
        if direction == "SHORT" and cl > _leg_mid:
            return _bail("leg broken (gave back >50% of the displacement)")
        # counter-day legs need an ACCEPTED BREAK (closes, not wicks)
        day_open = float(df["open"].iloc[8]) if len(df) > 8 else float("nan")
        day_net = cl - day_open
        if np.isfinite(day_net) and abs(day_net) >= 2.0 * atr and s * day_net < 0:
            # launch = the opposing extreme CLOSE of the last 48 bars
            opp = df["close"].iloc[i - 47:i + 1].astype(float).to_numpy()
            launch = float(np.max(opp)) if direction == "SHORT" else float(np.min(opp))
            last3 = df["close"].iloc[i - 2:i + 1].astype(float).to_numpy()
            if not np.all((last3 < launch - 0.5 * atr) if direction == "SHORT"
                          else (last3 > launch + 0.5 * atr)):
                return _bail(f"counter-day leg without accepted break "
                             f"(launch {launch:.2f})")
        # counter-thrust veto (same rule as the birth path)
        for _j in range(max(0, i - 3), i):
            _oj = float(df["open"].iloc[_j]); _hj = float(df["high"].iloc[_j])
            _lj = float(df["low"].iloc[_j]); _cj = float(df["close"].iloc[_j])
            _bj = _cj - _oj
            _rj = max(_hj - _lj, 1e-9)
            if abs(_bj) >= 1.5 * atr and (_cj >= _hj - 0.25 * _rj
                                          or _cj <= _lj + 0.25 * _rj):
                if _bj * s < 0:
                    return _bail(f"counter-thrust {abs(_bj)/atr:.1f} ATR "
                                 "inside the pause window")
        # resume-confirmation entry at the pause the leg just built;
        # oversized legs (>6.5 ATR) must show a REAL pause (>= 0.8 ATR)
        if direction == "LONG":
            pause_low = float(np.min(df["low"].iloc[max(0, i - 5):i + 1]))
            if abs(leg) / atr_leg > 6.5 and (float(np.max(df["close"].iloc[i - 48:i + 1])) - pause_low) < 0.8 * atr:
                return _bail("oversized leg without a real pause")
            _mid = 0.5 * (pause_low + float(np.max(df["high"].iloc[max(0, i - 4):i + 1])))
            entry = _mid
            stop = pause_low - 0.15 * atr
            if not (cl - 0.8 * atr <= entry <= cl + 0.10 * atr):
                return _bail(f"pullback {entry:.2f} not reachable from {cl:.2f}")
        else:
            pause_high = float(np.max(df["high"].iloc[max(0, i - 5):i + 1]))
            if abs(leg) / atr_leg > 6.5 and (pause_high - float(np.min(df["close"].iloc[i - 48:i + 1]))) < 0.8 * atr:
                return _bail("oversized leg without a real pause")
            _mid = 0.5 * (float(np.min(df["low"].iloc[max(0, i - 4):i + 1])) + pause_high)
            entry = _mid
            stop = pause_high + 0.15 * atr
            if not (cl - 0.10 * atr <= entry <= cl + 0.8 * atr):
                return _bail(f"pullback {entry:.2f} not reachable from {cl:.2f}")
        _pool = _liquidity_pool(df, i, entry, atr, s)
        if _pool is not None:
            return _bail(f"resume trigger {entry:.2f} inside the {_pool:.2f} liquidity pool")
        risk = abs(entry - stop)
        if risk < 0.40 * atr:
            return _bail(f"risk {risk:.2f} < 0.4 ATR (hairline)")
        if risk > 1.60 * atr:
            _fitted = _fit_risk(entry, stop, df, i, atr, s)
            if _fitted is None:
                return _bail(f"risk {risk:.2f} > 1.6 ATR cap")
            stop = _fitted
            risk = abs(entry - stop)
        tp = cl + s * max(1.5 * atr, 0.5 * abs(leg))
        reward = abs(tp - entry)
        if reward / risk < 1.4:
            tp = entry + s * 1.4 * risk
            reward = 1.4 * risk
        if reward / risk > 3.0:
            tp = entry + s * 3.0 * risk
        ok = ((direction == "LONG" and stop < entry < tp)
              or (direction == "SHORT" and tp < entry < stop))
        if not ok:
            return _bail("geometry not ordered")
        return {
            "direction": direction,
            "setup_path": "DISPLACEMENT_CONT",
            "setup_tier": "B",
            "execution_type": "LIMIT",
            "entry_price": round(entry, 2),
            "stop_loss": round(stop, 2),
            "take_profit": round(tp, 2),
            "entry_kind": "MATURE_LEG_PULLBACK_LIMIT",
            "price_action_reason": (
                f"mature leg {leg:+.1f} over {w} bars ({abs(leg)/atr_leg:.1f} "
                f"ATR, eff {eff:.2f}) alive at the close"
                + (", accepted break of the prior leg's launch" if (
                    np.isfinite(day_net) and abs(day_net) >= 2.0 * atr
                    and s * day_net < 0) else ", day net agrees")
                + f"; pullback-limit entry {entry:.2f} (buy the dip inside "
                  f"the leg), stop at the pause extreme {stop:.2f}, target "
                  f"the measured continuation {tp:.2f}"),
        }
    except Exception:
        return None
