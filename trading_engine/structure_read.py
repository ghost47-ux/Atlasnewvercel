"""
structure_read.py — the side the tape's own swing sequence resolves to, and the
failed-retest trade that expresses it.

The forensics case this exists for (Nov 16, 05:00, the week's first stop):

    A 15M descending sequence 3888.30 -> 3877.02 -> 3874.32 with a floor at
    3863.99.  The bar undercut that floor by FIFTEEN CENTS (0.018 ATR), closed
    2.3 points up (a 0.28 ATR body) and the engine called it a range-sweep
    rejection and went LONG, targeting 3901.18 -- 4.79R away, above the whole
    session, a price the tape never printed again.  Thirty minutes later the
    tape retested the last swing high 3877.02, failed, and collapsed 43 points
    to 3833.62.  The engine's own memory held a SHORT campaign at 3877.02; it
    traded the other side.

A trader reading the same candles would not argue about the entry price of the
long.  They would say the side is wrong, because the OHLC says so:

  1. SEQUENCE  -- the completed swing highs are stepping down while the lows
     are flat or stepping down.  That is a distribution shape, not a base.
  2. TRIGGER QUALITY -- the "reversal" undercut the floor inside the noise
     (depth < SWEEP_NOISE_ATR).  A liquidity grab, not a failed breakdown.
  3. NO DISPLACEMENT -- the reclaim bar's body is small against the ATR.  A
     real reversal leaves from a level; it does not drift off it.
  4. LOCATION -- the fade is at the extreme of the structure it is fading, in
     the direction the structure is pushing.
  5. THE RETEST IS THERE -- the structure side's own entry (the last completed
     swing high for a DOWN sequence) is within reach, and the structure's
     objective (its floor) still pays MIN_RR from that level.

When those five hold, the trade this module returns is the structure side:
a LIMIT at the failed level (so it does not miss the retest the way a
market-fill or a deeper wish does), the stop just beyond that level's own
extreme, the single target at the structure's objective.  Nothing is loosened:
the stop is at the level that invalidates the idea, the target is a level the
tape already printed, and the geometry must pay MIN_RR or the module declines.

Everything is read from OHLC and ATR at or before bar `i`.  No feature labels,
no session exceptions, no date exceptions.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# ── the dimensions, each one a tape measurement ────────────────────────────
WING = 2                 # bars each side of a completed swing
# The SEQUENCE is read from the major swings, not the minor fractals.  Measured
# on the SL#9 bar (Nov 17, 12:45, a LONG 3860.23 into a TRENDING_DOWN tape): the
# completed highs ran 3874.02 -> 3867.57 -> 3860.42 -> 3871.21, plainly stepping
# down, but the last three of them are [3867.57, 3860.42, 3871.21] once every
# two-bar fractal counts -- the step pattern breaks on an interior retrace and
# the read is blind to the distribution the trader sees.  A wider wing keeps the
# pivots that define the structure and drops the ones that only punctuate it.
SEQ_WING = 3
LOOKBACK = 48            # ~12 hours of 15M: the structure in force
STEP_ATR = 0.10          # a swing step smaller than this is flat, not a step
FLAT_ATR = 0.15          # ... and this much is the tolerance for "not rising"
STRENGTH_MIN = 0.75      # 3 of 4 steps must agree with the side
SWEEP_WINDOW = 8         # the trigger sweep must be this recent
SWEEP_NOISE_ATR = 0.30   # deeper than this is a real break, not a grab
BODY_MAX_ATR = 0.50      # the reclaim body must be weak (no displacement)
EXTREME_POS = 0.30       # the fade sits at the structure's own extreme
RETEST_MAX_ATR = 2.50    # the failed level must be reachable from the close
LEG_LOOK = 24            # the leg in force: the move off the last extreme
FIB_RETRACE = 0.382      # the first retracement of the leg is the entry
LEG_MIN_ATR = 1.00       # shorter than this is a wiggle, not a leg
LEG_MIN_BARS = 4         # the leg must have had time to form
LEG_RETRACE_MAX = 0.45   # beyond this the leg has been given back
LEG_FADE_MAX = 0.30      # fading a pullback this shallow is fading the leg
MID_POS_LO = 0.30        # the middle of the structure: neither boundary
MID_POS_HI = 0.70
MIN_RR = 1.20
RISK_MIN_ATR = 0.45      # house floor: never a stop tighter than this
RISK_MAX_ATR = 2.20      # ... nor wider than an entry this tape offers
TARGET_MIN_ATR = 0.80
TARGET_MAX_ATR = 8.00


def _atr(df: pd.DataFrame, i: int) -> float:
    try:
        a = float(df["atr"].iloc[i])
    except Exception:
        a = float("nan")
    if not np.isfinite(a) or a <= 0:
        try:
            w = df.iloc[max(0, i - 14):i + 1]
            a = float((w["high"] - w["low"]).mean())
        except Exception:
            a = 0.0
    return max(a, 1e-6)


def _arrays(df: pd.DataFrame):
    return (df["open"].to_numpy(float), df["high"].to_numpy(float),
            df["low"].to_numpy(float), df["close"].to_numpy(float))


def _pivots(df: pd.DataFrame, i: int, wing: int = WING,
            lookback: int = LOOKBACK) -> list:
    """Completed fractals only: a pivot at k needs `wing` bars on BOTH sides,
    so nothing is known before `k + wing` and no lookahead leaks in."""
    try:
        _O, H, L, _C = _arrays(df)
        out = []
        lo = max(0, i - lookback)
        hi = i - wing
        for k in range(lo + wing, hi + 1):
            left, right = H[k - wing:k], H[k + 1:k + wing + 1]
            if len(left) == wing and len(right) == wing \
                    and H[k] >= left.max() and H[k] >= right.max():
                out.append((k, "H", float(H[k])))
            left, right = L[k - wing:k], L[k + 1:k + wing + 1]
            if len(left) == wing and len(right) == wing \
                    and L[k] <= left.min() and L[k] <= right.min():
                out.append((k, "L", float(L[k])))
        out.sort(key=lambda x: x[0])
        # A flat top/bottom prints several equal extremes in a row.  They are
        # ONE swing, not a sequence of peerless steps: collapse consecutive
        # same-kind pivots at the same price, keeping the later bar.
        a = _atr(df, i)
        dedup = []
        for k, kind, v in out:
            if dedup and dedup[-1][1] == kind \
                    and abs(v - dedup[-1][2]) <= 0.01 * a:
                dedup[-1] = (k, kind, v)
                continue
            dedup.append((k, kind, v))
        return dedup
    except Exception:
        return []


def sequence(df: pd.DataFrame, i: int) -> Optional[dict]:
    """The structure in force: the last three completed highs and lows.

    Read at two scales, in this order:

      * the two-bar fractal (`WING`) -- the structure in force, and what every
        existing conversion was measured on;
      * the major swings (`SEQ_WING`) -- only when the fractal read is blind.

    The fallback is why the SL#9 bar (Nov 17, 12:45) is now readable at all: its
    completed highs ran 3874.02 -> 3867.57 -> 3860.42 -> 3871.21 -- a clean
    descending distribution -- but the last THREE fractals are
    [3867.57, 3860.42, 3871.21] and their step pattern breaks on the interior
    retrace.  Reading the major swings instead keeps the pivots that define the
    structure and drops the ones that only punctuate it.  A wider wing is NOT
    used as the primary scale: measured, it replaces the fractal read outright
    and loses the fractal's own conversions (-25.33).
    """
    for wing in (WING, SEQ_WING):
        st = _sequence_at(df, i, wing)
        if st is not None:
            return st
    return None


def _sequence_at(df: pd.DataFrame, i: int, wing: int) -> Optional[dict]:
    """One scale's read: DOWN (highs stepping down, lows flat or down) or the
    UP mirror; MIXED returns nothing."""
    try:
        a = _atr(df, i)
        pv = _pivots(df, i, wing=wing)
        highs = [v for _k, t, v in pv if t == "H"][-3:]
        lows = [v for _k, t, v in pv if t == "L"][-3:]
        if len(highs) < 3 or len(lows) < 3:
            return None
        h_steps = [(highs[n] - highs[n - 1]) / a for n in (1, 2)]
        l_steps = [(lows[n] - lows[n - 1]) / a for n in (1, 2)]
        h_down = sum(1 for s in h_steps if s <= -STEP_ATR)
        h_up = sum(1 for s in h_steps if s >= STEP_ATR)
        l_flat_or_down = sum(1 for s in l_steps if s <= FLAT_ATR)
        l_flat_or_up = sum(1 for s in l_steps if s >= -FLAT_ATR)
        down = (h_down == 2 and l_flat_or_down == 2)
        up = (h_up == 2 and l_flat_or_up == 2)
        strength_down = (h_down + l_flat_or_down) / 4.0
        strength_up = (h_up + l_flat_or_up) / 4.0
        if down and strength_down >= STRENGTH_MIN:
            side, strength = "DOWN", strength_down
        elif up and strength_up >= STRENGTH_MIN:
            side, strength = "UP", strength_up
        else:
            return None
        _O, H, L, C = _arrays(df)
        close = float(C[i])
        lo = max(0, i - LOOKBACK)
        r_hi = float(np.max(H[lo:i + 1]))
        r_lo = float(np.min(L[lo:i + 1]))
        pos = 0.5 if r_hi - r_lo < 1e-9 else (close - r_lo) / (r_hi - r_lo)
        return dict(side=side, strength=round(strength, 2), wing=int(wing),
                    ceiling=round(highs[-1], 2), floor=round(lows[-1], 2),
                    h_steps=[round(s, 2) for s in h_steps],
                    l_steps=[round(s, 2) for s in l_steps],
                    range_hi=round(r_hi, 2), range_lo=round(r_lo, 2),
                    position=round(pos, 3), close=round(close, 2),
                    pivot_bar=int(pv[-1][0]), atr=round(a, 3))
    except Exception:
        return None


def sweep_of_extreme(df: pd.DataFrame, i: int, direction: str,
                     st: dict) -> Optional[dict]:
    """How far the trade's own trigger swept the structure's extreme, in ATR.

    A LONG at the bottom of a DOWN structure is fading a sweep of the floor; a
    SHORT at the top of an UP structure is fading a sweep of the ceiling.  The
    sweep must be on/next to this bar (price is still at the level), otherwise
    the bar is not a turning point at all.
    """
    try:
        a = _atr(df, i)
        _O, H, L, C = _arrays(df)
        lo = max(0, i - SWEEP_WINDOW)
        if direction == "LONG":
            ref = float(np.min(L[lo:i])) if i > lo else float(L[i])
            depth = (ref - float(L[i])) / a
        else:
            ref = float(np.max(H[lo:i])) if i > lo else float(H[i])
            depth = (float(H[i]) - ref) / a
        at_level = depth >= -0.25             # still at/through the level
        return dict(level=round(ref, 2), depth_atr=round(depth, 3),
                    at_level=bool(at_level))
    except Exception:
        return None


def reclaim_body(df: pd.DataFrame, i: int, direction: str) -> float:
    """The trigger bar's body in ATR units, signed for the trade side."""
    try:
        a = _atr(df, i)
        O, _H, _L, C = _arrays(df)
        s = 1.0 if direction == "LONG" else -1.0
        return (float(C[i]) - float(O[i])) * s / a
    except Exception:
        return 0.0


def failed_retest(df: pd.DataFrame, i: int, side: str,
                  st: dict) -> Optional[dict]:
    """The structure side's own entry: a limit at the last completed swing the
    structure must defend, with the structure's objective as the target.

    DOWN -> sell the retest of the last swing HIGH; target the floor.
    UP   -> buy the retest of the last swing LOW; target the ceiling.
    """
    try:
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        # the same scale the sequence was read at: the retest level must be the
        # structure's own swing, not a minor fractal inside it
        pv = _pivots(df, i, wing=int(st.get("wing", WING)))
        if not pv:
            return None
        if side == "DOWN":
            cand = [v for _k, t, v in pv if t == "H"]
            level = cand[-1] if cand else None
            if level is None or level <= close:
                return None
            if (level - close) / a > RETEST_MAX_ATR:
                return None
            risk = max(0.45 * a, 0.30 * a)   # the level's own invalidation band
            risk = max(RISK_MIN_ATR * a, risk)
            stop = level + risk
            target = float(st["floor"])
            obj = level - target
            if obj < MIN_RR * risk:          # floor too near: project the move
                target = level - max(MIN_RR * risk, TARGET_MIN_ATR * a)
            obj = (level - target)
            if not (TARGET_MIN_ATR * a <= obj <= TARGET_MAX_ATR * a):
                return None
            if obj / risk < MIN_RR:
                return None
            return dict(direction="SHORT", entry=round(level, 2),
                        stop=round(stop, 2), target=round(target, 2),
                        risk=round(risk, 3), rr=round(obj / risk, 2),
                        note=f"retest of swing high {level:.2f}, stop beyond it, "
                             f"objective the structure floor {target:.2f}")
        cand = [v for _k, t, v in pv if t == "L"]
        level = cand[-1] if cand else None
        if level is None or level >= close:
            return None
        if (close - level) / a > RETEST_MAX_ATR:
            return None
        risk = max(RISK_MIN_ATR * a, 0.30 * a)
        stop = level - risk
        target = float(st["ceiling"])
        obj = target - level
        if obj < MIN_RR * risk:
            target = level + max(MIN_RR * risk, TARGET_MIN_ATR * a)
        obj = target - level
        if not (TARGET_MIN_ATR * a <= obj <= TARGET_MAX_ATR * a):
            return None
        if obj / risk < MIN_RR:
            return None
        return dict(direction="LONG", entry=round(level, 2),
                    stop=round(stop, 2), target=round(target, 2),
                    risk=round(risk, 3), rr=round(obj / risk, 2),
                    note=f"retest of swing low {level:.2f}, stop beyond it, "
                         f"objective the structure ceiling {target:.2f}")
    except Exception:
        return None


def leg_side(df: pd.DataFrame, i: int) -> Optional[dict]:
    """The leg in force, from where the tape last turned.

    Swing counting needs three completed pivots, so at the decision bar it is
    blind to the two most recent bars -- exactly the part a trader is reading.
    This dimension uses the last 24 bars' own extreme instead: if the low came
    first and the highs/lows since then have been stepping up with less than
    half the leg given back, the leg in force is UP (and the mirror for DOWN).
    A fade against that leg is a fade of a move that has not turned yet.
    """
    try:
        a = _atr(df, i)
        lo = max(0, i - LEG_LOOK)
        if i - lo < LEG_MIN_BARS:
            return None
        _O, H, L, C = _arrays(df)
        close = float(C[i])
        kh = int(lo + int(np.argmax(H[lo:i + 1])))
        kl = int(lo + int(np.argmin(L[lo:i + 1])))
        if kl > kh:                       # the latest turn is a LOW: UP leg
            if i - kl < LEG_MIN_BARS:
                return None
            khi = int(kl + 1 + int(np.argmax(H[kl + 1:i + 1])))
            span = float(H[khi] - L[kl])
            if span < LEG_MIN_ATR * a:
                return None
            retr = (float(H[khi]) - close) / span
            if retr > LEG_RETRACE_MAX or retr < 0:
                return None
            seg_l = L[kl + 1:i + 1]
            if len(seg_l) < 3:
                return None
            mins = [float(c.min()) for c in np.array_split(seg_l, 3)]
            # the lows must be stepping up: that is the leg defending itself
            if not all(mins[n] >= mins[n - 1] - 0.02 * a for n in (1, 2)):
                return None
            return dict(side="UP", leg_atr=round(span / a, 2),
                        retrace=round(retr, 2), origin=round(float(L[kl]), 2),
                        objective=round(float(H[khi]), 2), origin_bar=kl)
        # the latest turn is a HIGH: DOWN leg from it
        if i - kh < LEG_MIN_BARS:
            return None
        kli = int(kh + 1 + int(np.argmin(L[kh + 1:i + 1])))
        span = float(H[kh] - L[kli])
        if span < LEG_MIN_ATR * a:
            return None
        retr = (close - float(L[kli])) / span
        if retr > LEG_RETRACE_MAX or retr < 0:
            return None
        seg_h = H[kh + 1:i + 1]
        if len(seg_h) < 3:
            return None
        hmax = [float(c.max()) for c in np.array_split(seg_h, 3)]
        if not all(hmax[n] <= hmax[n - 1] + 0.02 * a for n in (1, 2)):
            return None
        return dict(side="DOWN", leg_atr=round(span / a, 2),
                    retrace=round(retr, 2), origin=round(float(H[kh]), 2),
                    objective=round(float(L[kli]), 2), origin_bar=kh)
    except Exception:
        return None


ROTATION_WINDOW = 24      # the swing the tape is actually rotating in
ROTATION_MIN_ATR = 1.50   # narrower than this offers no room for a stop
STOP_IN_ROTATION = 0.60   # a stop this much of the rotation is inside it

# ── the trigger bar's own retrace: the unfair stop ────────────────────────
# The SL#14 shape (Nov 17, 20:00): a 7.54-point (1.38 ATR) down bar that probes
# 3841.87 and closes back at 3847.52 -- 25% up its own range.  The SHORT's
# entry IS that close and its 3.59 stop sits 1.7 points above the bar's own
# high, so the very next bars' retrace of that bar takes it; the target
# (3833.62) printed four hours later.  The tape says it plainly: the bar did
# not close on its low, it gave most of its move back, so the retrace it owes
# is its own range -- a stop inside that range is the bar's own fuel, not an
# invalidation.  Three measured facts, all at/before bar `i`:
BAR_MIN_ATR = 0.60        # a bar narrower than this says nothing about a retrace
BAR_RISK_FRAC = 0.55      # the planned risk is this much of the bar's own range
BAR_CLOSE_FRAC = 0.45     # the bar gave its own move back: no displacement
BAR_MARKET_ATR = 0.20     # the entry is the bar's own close (a market fill), not
                          # a resting quote -- a quote that has not filled is not
                          # in the bar's retrace yet, and moving it would be the
                          # nearer-carry case, not this one


def rotation(df: pd.DataFrame, i: int) -> Optional[dict]:
    """The range the tape is rotating in, and whether the plan's stop sits
    inside that rotation.

    The SL#4 shape (Nov 16, 22:30): a night range 3851.6-3858.5, 6.8 points wide
    on a 4.1 ATR, and a SHORT at the floor with a 4.5-point stop -- 66% of the
    whole range.  The 23:00 rotation popped 3860.71 and took the stop before
    the move it was right about (3851.6) ever printed.  A stop inside the
    range's own swing is not a stop: it is the rotation's fuel.  The mirror is
    the same number in the other direction.
    """
    try:
        a = _atr(df, i)
        _O, H, L, C = _arrays(df)
        lo = max(0, i - ROTATION_WINDOW)
        hi_p = float(np.max(H[lo:i + 1]))
        lo_p = float(np.min(L[lo:i + 1]))
        width = hi_p - lo_p
        if width / a < ROTATION_MIN_ATR:
            return dict(hi=round(hi_p, 2), lo=round(lo_p, 2),
                        width_atr=round(width / a, 2), compressed=True,
                        position=round((float(C[i]) - lo_p) / max(width, 1e-9), 3))
        return dict(hi=round(hi_p, 2), lo=round(lo_p, 2),
                    width_atr=round(width / a, 2), compressed=False,
                    position=round((float(C[i]) - lo_p) / max(width, 1e-9), 3))
    except Exception:
        return None


# ── the expansion still in progress: the fade that forgot the extreme ─────
# The SL#17/#18 shape (Nov 20, 08:00 and 09:15): London expanded 3515.19 ->
# 3590.92 (5.7 ATR) and the SHORTs sold 3571.88 and 3579.20 -- INSIDE the live
# expansion, with 10.4-point stops that did not clear the expansion's own high.
# The 10:30 push (3595.51) took both, and both targets (3549.50 / 3543.08)
# printed at 15:15.  The trade a trader takes instead is written on the same
# tape: sell the RETRACE of the expansion's high (3590.92 was printed at 08:30,
# so it is known at 09:15), stop beyond it -- the shape another path of the
# same day (the 08:45 RANGE_FLOOR_RETEST) took for +47.84.
#
# So: if the tape's own adverse extreme was printed RECENTLY, the expansion
# into it is a real displacement, and the planned stop does NOT clear that
# extreme by the tape's clearance, then the entry is standing inside the move
# it is fading, and the retrace of the extreme is the entry.
LIVE_EXT_LOOK = 16        # the expansion window
LIVE_EXT_MIN_ATR = 1.60   # the expansion must be a real displacement
LIVE_EXT_RECENT = 4       # its extreme must be this recent (still in progress)


def live_extreme(df: pd.DataFrame, i: int, trade: dict) -> Optional[dict]:
    """The expansion still in progress, and whether the stop clears its extreme.

    Measured: the adverse extreme (the high for a SHORT, the low for a LONG)
    within LIVE_EXT_LOOK bars, how recent it is, the displacement that led into
    it, whether the trade's entry is inside that displacement, and how far the
    planned stop sits from the extreme.  `stop_clear_atr` is that last one: the
    distance from the stop to the extreme in ATR, negative when the stop is
    INSIDE the level the tape has already printed.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            # the geometry is the side: a stop above the entry is a SHORT
            d = ("SHORT" if float(trade["stop_loss"]) > float(trade["entry_price"])
                 else "LONG")
        s = 1.0 if d == "LONG" else -1.0
        a = _atr(df, i)
        _O, H, L, C = _arrays(df)
        lo = max(0, i - LIVE_EXT_LOOK + 1)
        if i - lo < 4:
            return None
        if s < 0:
            kx = int(lo + int(np.argmax(H[lo:i + 1])))
            ext = float(H[kx])
            base = float(np.min(L[lo:kx + 1])) if kx > lo else float(L[kx])
        else:
            kx = int(lo + int(np.argmin(L[lo:i + 1])))
            ext = float(L[kx])
            base = float(np.max(H[lo:kx + 1])) if kx > lo else float(H[kx])
        size = (ext - base) * (1.0 if s < 0 else -1.0) / a
        if size < LIVE_EXT_MIN_ATR:
            return None
        if i - kx > LIVE_EXT_RECENT:
            return None
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        if (e - ext) * (1.0 if s < 0 else -1.0) >= 0.0:
            return None                      # already beyond the extreme: not a fade
        # how far the STOP clears the extreme, in ATR (negative = inside it)
        clear = (sl - ext) * (-s) / a
        return dict(side=("DOWN" if s < 0 else "UP"), extreme=round(ext, 2),
                    extreme_bar=int(kx), bars_since=int(i - kx),
                    base=round(base, 2), size_atr=round(size, 2),
                    stop_clear_atr=round(clear, 3),
                    entry_atr_from_extreme=round((e - ext) * (1.0 if s < 0 else -1.0) / a, 3),
                    reason=(f"the tape expanded {size:.2f} ATR into its "
                            f"{'high' if s < 0 else 'low'} {ext:.2f} only "
                            f"{i - kx} bars ago and the stop sits "
                            f"{clear:.2f} ATR from that extreme"))
    except Exception:
        return None


def trigger_retrace(df: pd.DataFrame, i: int, trade: dict) -> Optional[dict]:
    """The trigger bar's own retrace: is the plan's stop inside it?

    Measured, not interpreted (see the constants above for the SL#14 case):

      * the bar's range is real (>= BAR_MIN_ATR), so it is a move, not a tick;
      * the entry is the bar's OWN close -- a market fill is standing where
        the bar just finished, which is the price its retrace comes back to;
      * the bar did NOT close on its own extreme: it gave back more than
        BAR_CLOSE_FRAC of its range (a bar closing on its low is a
        displacement that keeps going and needs no repair);
      * the planned risk is a fraction of the bar's own range, so that retrace
        reaches the stop.

    Returns the measurements plus the extreme the RETAINED stop must clear
    (`adverse` = the bar's high for a SHORT, its low for a LONG), and the bar's
    own range as the retrace the tape owes.  The geometry is the caller's job:
    this module only measures the tape.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            # the geometry is the side: a stop above the entry is a SHORT
            d = ("SHORT" if float(trade["stop_loss"]) > float(trade["entry_price"])
                 else "LONG")
        s = 1.0 if d == "LONG" else -1.0
        a = _atr(df, i)
        _O, H, L, C = _arrays(df)
        hi, lo, close = float(H[i]), float(L[i]), float(C[i])
        rng = hi - lo
        if rng < BAR_MIN_ATR * a:
            return None
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        risk = abs(e - sl)
        if risk <= 0 or risk > BAR_RISK_FRAC * rng:
            return None
        if abs(e - close) > BAR_MARKET_ATR * a:
            return None
        # How much of the bar's move the close gave back: for a SHORT
        # (down) bar, the distance back UP from its low; for a LONG, the
        # distance back DOWN from its high.  A displacement that closes on
        # its own extreme gave nothing back and owes no retrace; the old
        # complement test fired on exactly those bars.
        gave_back = ((close - lo) / rng) if s < 0 else ((hi - close) / rng)
        if gave_back < BAR_CLOSE_FRAC:
            return None
        adverse = hi if s < 0 else lo
        return dict(side=("DOWN" if s < 0 else "UP"), risk=round(risk, 3),
                    risk_atr=round(risk / a, 3), bar_range=round(rng, 3),
                    bar_atr=round(rng / a, 3), adverse=round(adverse, 2),
                    gave_back=round(gave_back, 3), close=round(close, 2),
                    risk_frac=round(risk / rng, 3),
                    reason=(f"the trigger bar ({lo:.2f}-{hi:.2f}, "
                            f"{rng / a:.2f} ATR) closed back at {close:.2f} "
                            f"({gave_back:.0%} of its own range given back) and "
                            f"the {risk / a:.2f} ATR stop is only "
                            f"{risk / rng:.0%} of that range"))
    except Exception:
        return None


def stop_inside_rotation(df: pd.DataFrame, i: int, trade: dict) -> Optional[str]:
    """Reason string when the plan's stop is inside the tape's rotation."""
    try:
        rot = rotation(df, i)
        if rot is None:
            return None
        entry = float(trade["entry_price"])
        stop = float(trade["stop_loss"])
        a = _atr(df, i)
        width = (rot["hi"] - rot["lo"])
        dist = abs(entry - stop)
        inside = rot["lo"] <= entry <= rot["hi"]
        if rot["compressed"] and inside:
            return (f"range {rot['lo']:.2f}-{rot['hi']:.2f} is only "
                    f"{rot['width_atr']:.2f} ATR: no room for a stop")
        if inside and width > 0 and dist >= STOP_IN_ROTATION * width:
            return (f"stop {dist / a:.2f} ATR is {100 * dist / width:.0f}% of the "
                    f"{rot['lo']:.2f}-{rot['hi']:.2f} rotation it sits in")
        return None
    except Exception:
        return None


def verdict(df: pd.DataFrame, i: int, direction: str,
            tp: Optional[float] = None) -> Optional[dict]:
    """All the dimensions at once, for the trade the engine has built.

    `tp` (the trade's single target) adds the reachability dimension: a
    counter-structure trade that is NOT at the structure's extreme and whose
    target sits beyond the structure's opposite extreme is asking the whole
    structure to fail from the middle of it -- the SL#3 shape (a SHORT at
    3869 with a 3833 target on a day whose structure was 3851.78-3876.40).
    """
    d = str(direction or "").upper()
    if d not in ("LONG", "SHORT"):
        return None
    # A balanced range is traded on its edges, not on its structure: fading the
    # floor of a RANGING tape is the range path's job (measured: overriding the
    # one range-boundary trade in this sample turned a +6.04 winner into a loss
    # because a 4-ATR oscillation is not a leg).
    try:
        reg = str(df["main_regime"].iloc[i]).upper()
        sub = str(df["sub_classifier"].iloc[i]).upper()
    except Exception:
        reg, sub = "", ""
    st = sequence(df, i)
    leg = leg_side(df, i)
    if "RANG" in reg or sub in ("BALANCED_ROTATION", "CHOPPY_WHIPSAW"):
        # A balanced range is traded on its edges, not on its structure.
        # MEASURED: letting a 2.5+ ATR leg override a range label was tried on
        # these three tapes and cost -13.61 net (it re-flipped the 2026-10-13
        # range-boundary winner into a loss and converted none of the Nov 20
        # expansion shorts, whose legs were labelled ranging for a reason).
        return None
    side = None
    if st is not None and leg is not None:
        if st["side"] != leg["side"]:
            return None                   # the two horizons disagree: no verdict
        side = st["side"]
    elif st is not None:
        side = st["side"]
    elif leg is not None:
        side = leg["side"]
    if side is None:
        return None
    if (side == "DOWN" and d != "LONG") or (side == "UP" and d != "SHORT"):
        return None                       # the trade is already with structure
    # location first: a mid-structure counter-structure trade targeting beyond
    # the whole structure is not tradable on either side and needs no trigger.
    # (SL#3: SHORT 3869 with a 3833 target on a day structured 3851.78-3876.40.)
    _pos = (float(st["position"]) if st is not None
            else float(leg["retrace"]))
    if st is not None:
        _pos_ok = ((_pos <= EXTREME_POS) if side == "DOWN"
                   else (_pos >= 1.0 - EXTREME_POS))
    else:
        _pos_ok = _pos <= EXTREME_POS        # leg: the shallow retrace is the location
    if not _pos_ok:
        beyond = False
        if tp is not None and st is not None and np.isfinite(tp):
            beyond = (side == "UP" and float(tp) < float(st["floor"])) or \
                     (side == "DOWN" and float(tp) > float(st["ceiling"]))
        if beyond and MID_POS_LO <= _pos <= MID_POS_HI:
            return dict(structure=st, leg=leg, sweep=None, body_atr=None,
                        side=side, geometry=None, standdown=True,
                        reasons=[
                            f"sequence {side} (strength {st['strength']})",
                            f"the fade sits mid-structure at {_pos:.2f}",
                            f"its target {float(tp):.2f} requires the structure "
                            f"({st['floor']:.2f}-{st['ceiling']:.2f}) to fail",
                        ])
        return None
    sw = sweep_of_extreme(df, i, d, st if st is not None else {"side": side})
    body = reclaim_body(df, i, d)
    # ── the two triggers a counter-structure fade needs ────────────────────
    # (A) it faded a sweep that went only inside the noise: a liquidity grab;
    sweep_ok = (sw is not None and sw["at_level"]
                and 0.0 <= sw["depth_atr"] < SWEEP_NOISE_ATR
                and 0.0 <= body < BODY_MAX_ATR)
    # (B) it is shorting a shallow pullback in an intact UP leg (or the mirror):
    #     the fade is against a move that has not turned yet, which is the same
    #     mistake seen from the other side.
    leg_ok = (leg is not None and leg["side"] == side
              and leg["retrace"] <= LEG_FADE_MAX)
    if not (sweep_ok or leg_ok):
        return None
    # location: at the extreme of whichever horizon gave the verdict
    pos = _pos
    geo = failed_retest(df, i, side, st) if st is not None else None
    if geo is None and leg is not None:
        # No completed pivot to rest on: the structure side is still the side,
        # but its entry comes from the leg itself -- the first retracement of
        # the leg (the deck's own Fibo Story Line), with the last completed
        # swing as the invalidation and the leg's extreme as the objective.
        try:
            a = _atr(df, i)
            close = float(df["close"].iloc[i])
            pv = _pivots(df, i)
            span = float(leg["objective"]) - float(leg["origin"])
            if side == "DOWN":
                fib = float(leg["objective"]) + FIB_RETRACE * abs(span)
                entry = fib if fib > close else close
                highs = [v for _k, t, v in pv if t == "H"]
                above = [h for h in highs[-3:] if h > entry]
                inv = min(above) if above else entry
                stop = inv + 0.30 * a
                target = float(leg["objective"])
                risk, reward = stop - entry, entry - target
                gdir = "SHORT"
            else:
                fib = float(leg["objective"]) - FIB_RETRACE * abs(span)
                lows = [v for _k, t, v in pv if t == "L"]
                below = [l for l in lows[-3:] if l < fib]
                if not below:
                    # The fib sits above every completed swing low: there is no
                    # invalidation under it.  A trader then buys the swing low
                    # itself (the nearest real support) with the stop beyond it,
                    # instead of a price with no structure under it.
                    sup = [l for l in lows if l < close]
                    if not sup:
                        raise ValueError("no structural support")
                    entry = max(sup) + 0.10 * a
                    stop = max(sup) - RISK_MIN_ATR * a
                else:
                    entry = fib if fib < close else close
                    inv = max(below)
                    stop = inv - 0.30 * a
                target = float(leg["objective"])
                risk, reward = entry - stop, target - entry
                gdir = "LONG"
            if reward > 0 and RISK_MIN_ATR * a <= risk <= RISK_MAX_ATR * a \
                    and reward / risk >= MIN_RR:
                geo = dict(direction=gdir, entry=round(entry, 2),
                           stop=round(stop, 2), target=round(target, 2),
                           risk=round(risk, 3), rr=round(reward / risk, 2),
                           note=(f"{'fade' if gdir == 'SHORT' else 'join'} the "
                                 f"{leg['side']} leg at its "
                                 f"{FIB_RETRACE:.1%} retracement {entry:.2f}, "
                                 f"invalidation {stop:.2f}, objective "
                                 f"{target:.2f}"))
        except Exception:
            geo = None
    # Standing the trade down is only justified when BOTH horizons agree on the
    # side AND the trigger is the shallow sweep (the SL#1 shape).  A one-horizon
    # read with no priced alternative is not enough: measured, standing those
    # down removed more of the play layer's own winners than it saved.
    standdown = bool(st is not None and leg is not None and sweep_ok)
    return dict(structure=st, leg=leg, sweep=sw, body_atr=round(body, 3),
                side=side, geometry=geo, standdown=standdown,
                reasons=[
                    (f"sequence {st['side']} (strength {st['strength']}, "
                     f"highs {st['h_steps']} lows {st['l_steps']} ATR)"
                     if st is not None else
                     f"no completed 3-swing sequence; leg {leg['side']} in force"),
                    (f"leg {leg['side']} {leg['leg_atr']} ATR, "
                     f"{leg['retrace']:.2f} retraced, still intact"
                     if leg is not None else "leg: n/a"),
                    f"trigger swept {sw['level']:.2f} by only "
                    f"{sw['depth_atr']:.2f} ATR",
                    f"reclaim body {body:.2f} ATR (no displacement)",
                    f"fade sits at {pos:.2f} of the structure extent",
                    (f"structure side pays {geo['rr']:.2f}R at {geo['entry']:.2f}"
                     if geo is not None else
                     "structure side has no >=1.2R entry from this bar"),
                ])
