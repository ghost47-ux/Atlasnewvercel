"""
price_action.py — the reasoning layer the directive asks for: how the movement
developed, whether the pullback is finished, whether the trend is losing force,
whether a level is still a level, and what the volatility texture permits.

The engine already classifies the market (`scenario.read`: family, efficiency,
retrace fraction, vol ratio) and already resolves a *side* from the swing
sequence (`structure_read`).  What it did not have is the dimension that decides
whether the entry it is about to rest is being placed into a pullback that is
still travelling — the measured shape of most dead-on-arrival losses:

    35 SL fills, median MFE 20% of planned reward, median MAE 0.76 of risk.
    The trades were not wrong about direction; they were filled while the
    counter-leg was still extending, so the stop (correctly placed beyond the
    structure) was reached before the thesis ever had a chance.

Everything here is measured from closed OHLC at or before bar `i`, ATR-relative
so it is identical on the live frame and on the journal tapes, and nothing is a
yes/no gate by itself: each function returns evidence plus an interpretable
state, and the caller decides.  No feature labels, no session exceptions, no
date exceptions.

  pullback()          — the counter-move's CHARACTER, not just its depth:
                        six ordered states from ADVANCING to INVALIDATING.
  pushes()            — directional progress per continuation attempt, and
                        whether successive attempts are achieving less.
  exhaustion()        — a PAUSE told apart from EXHAUSTION from actual OHLC.
  levels()            — a structural level's current state (fresh, defended,
                        weakening, swept-and-reclaimed, accepted, invalidated).
  vol_texture()       — one-bar shock vs sustained expansion, wick vs body,
                        directional vs two-sided.
  entry_timing()      — the decision this exists for: is the plan's entry being
                        filled into a pullback that has not finished, and if so
                        where does that pullback structurally complete?
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return str(os.environ.get(name, default)).strip().lower() not in (
        "0", "false", "no", "")


# ── dimensions (each one a tape measurement, documented at its use) ─────────
WING = 2                 # bars either side of a completed swing
LOOK = 48                # ~12h of 15M: the leg and the counter-move inside it
MIN_LEG_ATR = 1.00       # shorter than this is a wiggle, not a leg
COUNTER_ATR = 0.08       # a close this much against the leg is a counter bar
DEPTH_DONE = 0.50        # the depth at which a retracement is normally spent
DEPTH_DEAD = 0.62        # beyond this the leg has been given back
DECEL_SPENT = 0.65       # second-half counter bodies at this share of the first
PAUSE_ATR = 0.90         # a two-bar pause is no wider than this
REJECT_WICK = 0.35       # the rejecting wick's share of the bar
EXT_ATR = 2.50           # an extension worth calling exhaustion at all
MIN_RR = 1.20
RISK_MAX_ATR = 2.20
TIGHT_FLOOR_ATR = 0.35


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
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    try:
        O = df["open"].to_numpy(float)
    except Exception:
        O = np.concatenate(([C[0]], C[:-1]))
    return O, H, L, C


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        return float(min(hi, max(lo, x)))
    except Exception:
        return lo


def _sgn(direction: str) -> int:
    return 1 if str(direction).upper() == "LONG" else -1


def _pivots(df: pd.DataFrame, i: int, wing: int = WING,
            look: int = LOOK) -> list:
    """Completed fractals only (a pivot at k needs `wing` bars on both sides,
    so it is known at k + wing and never leaks a future candle)."""
    try:
        _O, H, L, _C = _arrays(df)
        out = []
        lo = max(0, i - look)
        for k in range(lo + wing, i - wing + 1):
            left, right = H[k - wing:k], H[k + 1:k + wing + 1]
            if len(left) == wing and len(right) == wing \
                    and H[k] >= left.max() and H[k] >= right.max():
                out.append((k, "H", float(H[k])))
            left, right = L[k - wing:k], L[k + 1:k + wing + 1]
            if len(left) == wing and len(right) == wing \
                    and L[k] <= left.min() and L[k] <= right.min():
                out.append((k, "L", float(L[k])))
        out.sort(key=lambda x: x[0])
        a = _atr(df, i)
        dedup = []
        for k, kind, v in out:
            if dedup and dedup[-1][1] == kind and abs(v - dedup[-1][2]) <= 0.15 * a:
                dedup[-1] = (k, kind, v)
                continue
            dedup.append((k, kind, v))
        return dedup
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# 1. the leg, and the character of the counter-move inside it
# ─────────────────────────────────────────────────────────────────────────────

def leg(df: pd.DataFrame, i: int, direction: str) -> Optional[dict]:
    """The impulse the thesis is riding: origin extreme -> latest extreme.

    For a LONG thesis the leg is the lowest low in the window up to the highest
    high after it (mirror for SHORT).  If price has since printed beyond the
    extreme the leg is still extending and there is no counter-move to read.
    """
    try:
        a = _atr(df, i)
        _O, H, L, C = _arrays(df)
        s = _sgn(direction)
        lo = max(0, i - LOOK)
        if i - lo < 6:
            return None
        close = float(C[i])
        if s > 0:
            ko = int(lo + int(np.argmin(L[lo:i + 1])))
            ke = int(ko + int(np.argmax(H[ko:i + 1])))
            origin, extreme = float(L[ko]), float(H[ke])
        else:
            ko = int(lo + int(np.argmax(H[lo:i + 1])))
            ke = int(ko + int(np.argmin(L[ko:i + 1])))
            origin, extreme = float(H[ko]), float(L[ke])
        span = (extreme - origin) * s
        if span < MIN_LEG_ATR * a:
            return None
        beyond = (close - extreme) * s
        return dict(direction=("LONG" if s > 0 else "SHORT"),
                    origin=round(origin, 2), extreme=round(extreme, 2),
                    origin_bar=int(ko), extreme_bar=int(ke),
                    size_atr=round(span / a, 2),
                    extending=bool(beyond > 0.10 * a),
                    close=round(close, 2), atr=round(a, 3))
    except Exception:
        return None


def pullback(df: pd.DataFrame, i: int, direction: str) -> Optional[dict]:
    """The counter-move's character: depth, force, decay, pause, rejection.

    Depth alone says nothing about whether a pullback is finished.  A 40%
    retracement made of three shrinking candles that has just paused and
    rejected is spent; a 25% retracement made of four expanding candles is
    still going.  The measures below are the ones a trader reads off the same
    candles:

      depth_frac   how much of the leg has been given back
      counters     how many bars have closed against the leg
      bodies       each counter bar's body in ATR, oldest first
      decel        second half of the counter bodies / first half
                   (< DECEL_SPENT means the counter-move is losing force)
      pause        the last bars are compressed and overlapping: the
                   counter-move has stopped making progress
      reject       the last bar wicked against the counter-move and closed
                   back in the leg's direction
      reclaim      the close is back through the counter-leg's own extreme
                   (the last structural point it had to defend)
      completion   0..1, how ready this pullback is to be entered
      state        ADVANCING / LOSING_FORCE / PAUSING / REJECTING /
                   COMPLETE_UNCONFIRMED / INVALIDATING
      shelf        where a pullback of this shape structurally completes (the
                   leg's 50% retracement, or the counter-leg's pause edge when
                   that is nearer) -- the price a patient bid belongs at
    """
    try:
        lg = leg(df, i, direction)
        if lg is None:
            return None
        if lg["extending"]:
            # price is making new extremes: there is no counter-move
            return dict(depth_frac=0.0, counters=0, bodies=[], decel=1.0,
                        pause=False, reject=False, reclaim=False,
                        completion=0.0, state="NONE", shelf=None, bars=0,
                        reason="the leg is still extending; no pullback yet")
        a = _atr(df, i)
        O, H, L, C = _arrays(df)
        s = _sgn(direction)
        ke = int(lg["extreme_bar"])
        span = abs(lg["extreme"] - lg["origin"])
        close = float(C[i])
        depth_px = (lg["extreme"] - close) * s
        depth_frac = _clamp(depth_px / max(span, 1e-9))
        bars = max(1, i - ke)

        # ── the counter bars, oldest first ───────────────────────────────────
        bodies, cnt_bars = [], 0
        for k in range(ke + 1, i + 1):
            step = (C[k] - C[k - 1]) * -s          # against the leg
            body = abs(C[k] - O[k]) / a
            if step > COUNTER_ATR * a:
                cnt_bars += 1
                bodies.append(round(float(body), 3))
        decel = 1.0
        if len(bodies) >= 2:
            half = max(1, len(bodies) // 2)
            first = float(np.mean(bodies[:half])) or 1e-9
            last = float(np.mean(bodies[half:]))
            decel = last / first

        # ── pause: compression with overlap, the counter-move stalling ──────
        pause = False
        if i - max(0, i - 2) >= 1:
            r = [(H[k] - L[k]) / a for k in range(max(0, i - 2), i + 1)]
            hi = max(H[max(0, i - 2):i + 1])
            lo = min(L[max(0, i - 2):i + 1])
            pause = bool(len(r) >= 2 and (hi - lo) / a <= PAUSE_ATR
                         and np.mean(r) <= 0.75)

        # ── reject: the last bar refuses the counter-move ───────────────────
        rng = max(H[i] - L[i], 1e-9)
        if s > 0:                                  # LONG: lower wick, upper close
            wick = (min(O[i], C[i]) - L[i]) / rng
            reject = bool(wick >= REJECT_WICK and (C[i] - L[i]) / rng >= 0.55)
        else:
            wick = (H[i] - max(O[i], C[i])) / rng
            reject = bool(wick >= REJECT_WICK and (H[i] - C[i]) / rng >= 0.55)

        # ── reclaim: back through the counter-leg's own extreme ─────────────
        reclaim = False
        if cnt_bars >= 1:
            if s > 0:
                ref = float(np.min(L[ke + 1:i + 1]))
                reclaim = bool(C[i] > ref + 0.10 * a and H[i] >= ref + 0.10 * a)
            else:
                ref = float(np.max(H[ke + 1:i + 1]))
                reclaim = bool(C[i] < ref - 0.10 * a and L[i] <= ref - 0.10 * a)

        # ── completion: how ready this pullback is to be entered ────────────
        depth_need = _clamp(depth_frac / DEPTH_DONE)
        completion = (
            0.30 * depth_need
            + 0.20 * _clamp((1.0 - decel) / (1.0 - DECEL_SPENT))
            + 0.15 * (1.0 if pause else 0.0)
            + 0.20 * (1.0 if reject else 0.0)
            + 0.15 * (1.0 if reclaim else 0.0)
        )
        completion = _clamp(completion)

        # ── shelf: where a pullback of this shape completes ─────────────────
        # The 50% retracement of the leg is the price a retracement of this
        # depth normally reaches; the counter-leg's own pause edge is nearer
        # when the counter-move has already stalled inside it.
        if s > 0:
            half = lg["extreme"] - 0.5 * span
            shelf = half
            if pause:
                shelf = max(half, float(np.min(L[max(0, i - 2):i + 1])))
            if shelf >= close:                     # never above the market: no wish
                shelf = close
        else:
            half = lg["extreme"] + 0.5 * span
            shelf = half
            if pause:
                shelf = min(half, float(np.max(H[max(0, i - 2):i + 1])))
            if shelf <= close:
                shelf = close

        # ── the ordered state ───────────────────────────────────────────────
        if depth_frac >= DEPTH_DEAD:
            state = "INVALIDATING"
        elif reject:
            state = "REJECTING"
        elif reclaim and (pause or decel <= 1.0):
            state = "COMPLETE_UNCONFIRMED"
        elif pause:
            state = "PAUSING"
        elif decel <= DECEL_SPENT and len(bodies) >= 2:
            state = "LOSING_FORCE"
        else:
            state = "ADVANCING"

        # the counter-leg's own extreme: the invalidation a pullback entry
        # actually rests on (the leg origin is the wider, later invalidation)
        counter_extreme = (float(np.min(L[ke + 1:i + 1])) if s > 0
                           else float(np.max(H[ke + 1:i + 1])))
        return dict(
            depth_frac=round(depth_frac, 3), counters=int(cnt_bars),
            bodies=bodies[-6:], decel=round(decel, 3), pause=bool(pause),
            reject=bool(reject), reclaim=bool(reclaim),
            completion=round(completion, 3), state=state,
            shelf=round(float(shelf), 2), bars=int(bars),
            counter_extreme=round(counter_extreme, 2),
            leg=lg, atr=round(a, 3),
            reason=(f"{state}: {depth_frac:.0%} of a {lg['size_atr']:.2f} ATR "
                    f"leg given back over {bars} bars, {cnt_bars} counter "
                    f"bars, force x{decel:.2f}, "
                    f"{'pausing ' if pause else ''}"
                    f"{'rejecting ' if reject else ''}"
                    f"{'reclaimed' if reclaim else ''}").strip())
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 2. directional progress per continuation attempt
# ─────────────────────────────────────────────────────────────────────────────

def pushes(df: pd.DataFrame, i: int, direction: str) -> Optional[dict]:
    """Whether successive continuation attempts are achieving less.

    Reads the completed swing extremes in the thesis direction (the highs for a
    LONG) and measures each *push* the way a trader does: how far beyond the
    previous swing the tape got, and how many bars it spent getting there.  A
    trend whose last two pushes add less than half of what its first two added,
    while spending more bars, is distributing even if the candles are still
    green -- that is the evidence the engine's efficiency ratio cannot express,
    because `eff` only measures net over gross, not the sequence.
    """
    try:
        a = _atr(df, i)
        _O, H, L, C = _arrays(df)
        s = _sgn(direction)
        pv = _pivots(df, i)
        kind = "H" if s > 0 else "L"
        pts = [(k, v) for k, t, v in pv if t == kind]
        if len(pts) < 3:
            return None
        adv, bars = [], []
        for (k0, v0), (k1, v1) in zip(pts[:-1], pts[1:]):
            adv.append(round((v1 - v0) * s / a, 3))
            bars.append(int(k1 - k0))
        # progress per bar of each attempt
        eff = [round(dd / max(1, bb), 3) for dd, bb in zip(adv, bars)]
        diminishing = None
        if len(eff) >= 4:
            first = float(np.mean(eff[:2]))
            last = float(np.mean(eff[-2:]))
            diminishing = bool(first > 1e-6 and last < 0.5 * first)
        elif len(eff) >= 3:
            diminishing = bool(eff[0] > 1e-6 and eff[-1] < 0.5 * eff[0])
        # the sign of the pushes themselves: is the sequence still stepping?
        stepping = bool(adv and adv[-1] * s > 0.10)
        return dict(advance_atr=adv[-5:], bars=bars[-5:], eff=eff[-5:],
                    diminishing=diminishing, stepping=stepping,
                    attempts=int(len(adv)))
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 3. exhaustion vs pause
# ─────────────────────────────────────────────────────────────────────────────

def exhaustion(df: pd.DataFrame, i: int, direction: str) -> dict:
    """A spent move, told apart from a pause and from a healthy trend.

    Exhaustion is not "the trend went far".  It needs evidence that the
    extension stopped being effective:

      E1 extension      the leg travelled >= EXT_ATR
      E2 diminishing    successive pushes advance less per bar (pushes())
      E3 opposition     the counter bodies over the last 4 bars are at least
                        as large as the continuation bodies
      E4 rejection      >= 2 of the last 3 bars closed away from their extreme
                        in the direction of travel (wick against the move)
      E5 failure        price closed back inside the previous extreme, i.e. the
                        break did not hold

    A pause is compression with NONE of E2-E5: the move is resting, not spent.
    """
    try:
        a = _atr(df, i)
        O, H, L, C = _arrays(df)
        s = _sgn(direction)
        lg = leg(df, i, direction)
        empty = dict(state="NONE", score=0.0, evidence=[])
        if lg is None:
            return empty
        ext = float(lg["size_atr"])
        if ext < EXT_ATR:
            return empty
        if lg["extending"]:
            # price is still printing beyond its own extreme: neither spent nor
            # pausing.  (Measured defect: a monotone trend with narrow bars was
            # being labelled PAUSE because compression alone was enough.)
            return dict(state="NONE", score=0.0, extension_atr=round(ext, 2),
                        evidence=["the leg is still extending"])
        ev = []
        score = 0.0
        if ext >= EXT_ATR:
            score += 0.15
            ev.append(f"leg {ext:.2f} ATR")
        p = pushes(df, i, direction)
        if p and p.get("diminishing"):
            score += 0.30
            ev.append(f"pushes fading ({p['eff'][-2:] if len(p['eff']) >= 2 else p['eff']} ATR/bar)")
        # bars 4 back to now: continuation vs counter bodies
        cont, cntr, ward = [], [], 0
        for k in range(max(0, i - 3), i + 1):
            body = abs(C[k] - O[k]) / a
            (cont if (C[k] - O[k]) * s > 0 else cntr).append(body)
            rng = max(H[k] - L[k], 1e-9)
            if s > 0:                              # LONG: wick above, close below high
                if (H[k] - max(O[k], C[k])) / rng >= 0.40:
                    ward += 1
            else:
                if (min(O[k], C[k]) - L[k]) / rng >= 0.40:
                    ward += 1
        if cont and cntr and float(np.mean(cntr)) >= float(np.mean(cont)):
            score += 0.25
            ev.append(f"opposition bodies {np.mean(cntr):.2f} >= {np.mean(cont):.2f} ATR")
        if ward >= 2:
            score += 0.25
            ev.append(f"{ward} of last 4 bars rejected the extension")
        # failure to hold: price back inside the prior extreme
        if s > 0:
            prior = float(np.max(H[max(0, i - 6):i])) if i >= 1 else float(H[i])
            failed = float(C[i]) < prior - 0.15 * a
        else:
            prior = float(np.min(L[max(0, i - 6):i])) if i >= 1 else float(L[i])
            failed = float(C[i]) > prior + 0.15 * a
        if failed:
            score += 0.20
            ev.append("the extension's extreme did not hold")
        score = _clamp(score)
        r = [(H[k] - L[k]) / a for k in range(max(0, i - 2), i + 1)]
        compressed = bool(len(r) >= 2 and np.mean(r) <= 0.75)
        # A pause is compression WITHOUT progress.  Compression alone is also
        # what a quiet grind looks like, and calling a trend that prints a new
        # extreme every bar "pausing" is the classification error this guards.
        prog = (float(C[i]) - float(C[max(0, i - 2)])) * s / a
        pausing = bool(compressed and prog <= 0.50)
        if score >= 0.55 and len(ev) >= 3:
            state = "EXHAUSTION"
        elif pausing and score < 0.35:
            state = "PAUSE"
        elif score >= 0.35:
            state = "WEAKENING"
        else:
            state = "HEALTHY"
        return dict(state=state, score=round(score, 3), evidence=ev,
                    extension_atr=round(ext, 2))
    except Exception:
        return dict(state="NONE", score=0.0, evidence=[])


# ─────────────────────────────────────────────────────────────────────────────
# 4. structural levels and their current state
# ─────────────────────────────────────────────────────────────────────────────

def levels(df: pd.DataFrame, i: int, tol_atr: float = 0.15) -> list:
    """The swing levels in force, each with what the tape has done to it.

    A level is not permanently important because it once mattered.  For each
    cluster of completed swing extremes this returns:

      touches     bars whose extreme came within `tol_atr` of the level
      state       FRESH (0-1 touches), DEFENDED (repeated touches with a real
                  reaction), WEAKENING (>= 3 touches and the last reaction is
                  small), SWEPT_RECLAIMED (penetrated then closed back),
                  ACCEPTED (>= 2 closes beyond it), INVALIDATED (the level was
                  consumed and price has not returned)
      reaction    the largest favourable excursion after the last touch, ATR
      side        H (a ceiling) or L (a floor)

    Consumers use it to stop resting orders on a level the tape has already
    consumed, and to prefer a level that is still being defended.
    """
    try:
        a = _atr(df, i)
        _O, H, L, C = _arrays(df)
        pv = _pivots(df, i)
        out, used = [], set()
        lo = max(0, i - LOOK)
        for k, kind, v in pv:
            key = (kind, round(v / (tol_atr * a)) if a > 0 else round(v))
            if key in used:
                continue
            used.add(key)
            band = tol_atr * a
            touches = [j for j in range(lo, i + 1)
                       if abs((H[j] if kind == "H" else L[j]) - v) <= band]
            if not touches:
                continue
            last = int(touches[-1])
            # Acceptance is a property of CLOSES, not of touches: a bar can
            # close through the level without ever printing its extreme inside
            # the tolerance (measured defect in the first version, which made
            # ACCEPTED unreachable).  Only closes after the level was formed
            # count, so the pivot bar itself cannot accept its own level.
            beyond_close = [j for j in range(max(lo, k + 1), i + 1)
                            if ((C[j] > v + band) if kind == "H"
                                else (C[j] < v - band))]
            swept = False
            for j in touches:
                if kind == "H":
                    if H[j] > v + 0.05 * a and C[j] < v - 0.05 * a:
                        swept = True
                else:
                    if L[j] < v - 0.05 * a and C[j] > v + 0.05 * a:
                        swept = True
            if len(beyond_close) >= 2:
                state = "ACCEPTED"
            elif swept and last >= i - 12:
                state = "SWEPT_RECLAIMED"
            else:
                # reaction after the last touch, in the direction away from it
                seg_end = min(i, last + 12)
                if kind == "H":
                    react = (v - float(np.min(L[last:seg_end + 1]))) / a
                else:
                    react = (float(np.max(H[last:seg_end + 1])) - v) / a
                if len(touches) >= 3 and react < 0.35:
                    state = "WEAKENING"
                elif len(touches) >= 2 and react >= 0.50:
                    state = "DEFENDED"
                else:
                    state = "FRESH"
                out.append(dict(price=round(float(v), 2), side=kind,
                                touches=int(len(touches)), last_bar=last,
                                reaction_atr=round(float(react), 2),
                                state=state, bars_since=int(i - last)))
                continue
            out.append(dict(price=round(float(v), 2), side=kind,
                            touches=int(len(touches)), last_bar=last,
                            reaction_atr=0.0, state=state,
                            bars_since=int(i - last)))
        out.sort(key=lambda d: -d["last_bar"])
        return out[:10]
    except Exception:
        return []


def level_at(df: pd.DataFrame, i: int, price: float,
             tol_atr: float = 0.25) -> Optional[dict]:
    """The state of the level nearest `price`, within `tol_atr`."""
    try:
        a = _atr(df, i)
        best = None
        for lv in levels(df, i):
            d = abs(lv["price"] - float(price)) / a
            if d <= tol_atr and (best is None or d < best[0]):
                best = (d, lv)
        return best[1] if best else None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 5. volatility texture
# ─────────────────────────────────────────────────────────────────────────────

def vol_texture(df: pd.DataFrame, i: int) -> dict:
    """What kind of volatility this is: a one-bar shock, a sustained expansion,
    a wick-driven move with no acceptance, or two-sided noise.

    The distinction matters for execution, not for a label: a one-bar shock
    with a small body is a probe, and the retrace of that bar is the entry; a
    sustained body-driven expansion is acceptance, and a shallow limit into it
    is a wish.
    """
    try:
        a = _atr(df, i)
        O, H, L, C = _arrays(df)
        lo = max(0, i - 5)
        rngs = np.array([(H[k] - L[k]) / a for k in range(lo, i + 1)])
        bodies = np.array([abs(C[k] - O[k]) / a for k in range(lo, i + 1)])
        med = float(np.median(rngs)) or 1e-9
        kmax = int(np.argmax(rngs))
        bar = lo + kmax
        shock = bool(rngs[kmax] >= 1.80 and rngs[kmax] >= 2.0 * med)
        body_share = float(bodies[kmax] / max(rngs[kmax], 1e-9))
        sustained = bool(len(rngs) >= 3 and float(np.mean(rngs[-3:])) >= 1.30 * med)
        ups = sum(1 for k in range(lo, i + 1) if C[k] > O[k])
        dn = sum(1 for k in range(lo, i + 1) if C[k] < O[k])
        directional = bool(max(ups, dn) >= 4 and abs(ups - dn) >= 3)
        hi, low = float(np.max(H[lo:i + 1])), float(np.min(L[lo:i + 1]))
        travel = hi - low
        two_sided = bool(travel >= 2.0 * a and not directional)
        if shock and body_share < 0.45:
            kind = "SHOCK"
        elif shock and body_share >= 0.60:
            kind = "EXPANSION"
        elif sustained and directional:
            kind = "EXPANSION"
        elif two_sided:
            kind = "TWO_SIDED"
        elif med <= 0.70:
            kind = "COMPRESSION"
        else:
            kind = "NORMAL"
        return dict(kind=kind, shock=shock, sustained=sustained,
                    directional=directional, body_share=round(body_share, 2),
                    range_atr=round(float(rngs[kmax]), 2),
                    median_atr=round(med, 2), bar=int(bar))
    except Exception:
        return dict(kind="NORMAL", shock=False, sustained=False,
                    directional=False, body_share=0.0, range_atr=0.0,
                    median_atr=0.0, bar=i)


# ─────────────────────────────────────────────────────────────────────────────
# 6. the whole read
# ─────────────────────────────────────────────────────────────────────────────

def read(df: pd.DataFrame, i: int, direction: str) -> dict:
    """Every dimension at once, for logs, journals and the selector."""
    if not _sw("ATLAS_PRICE_ACTION", "1"):
        return {}
    d = str(direction or "").upper()
    if d not in ("LONG", "SHORT"):
        return {}
    try:
        pb = pullback(df, i, d)
        ps = pushes(df, i, d)
        ex = exhaustion(df, i, d)
        vt = vol_texture(df, i)
        return dict(pullback=pb, pushes=ps, exhaustion=ex,
                    vol=vt, leg=(pb or {}).get("leg"),
                    say=say(pb, ex, vt))
    except Exception:
        return {}


def say(pb: Optional[dict], ex: Optional[dict], vt: Optional[dict]) -> str:
    """One trader sentence."""
    bits = []
    if pb:
        bits.append(pb.get("reason", ""))
    if ex and ex.get("state") not in (None, "NONE", "HEALTHY"):
        bits.append(f"{ex['state']} {ex['score']:.2f} ("
                    + ", ".join(ex.get("evidence") or []) + ")")
    if vt:
        bits.append(f"{vt['kind']} vol (x{vt['range_atr']}/"
                    f"{vt['median_atr']} ATR, body {vt['body_share']:.0%})")
    return "; ".join(b for b in bits if b)


# ─────────────────────────────────────────────────────────────────────────────
# 7. entry timing — the decision this layer exists for
# ─────────────────────────────────────────────────────────────────────────────

WAIT_ATR = 0.25          # a quote resting this far out waits for a DEEPER pullback
STOP_PAD_ATR = 0.35      # clearance beyond the pullback's own extreme
FINISHED = ("COMPLETE_UNCONFIRMED", "PAUSING", "REJECTING")


def invalidation(df: pd.DataFrame, i: int, trade: dict) -> Optional[dict]:
    """Where this trade is actually wrong -- priced from the pullback, not the leg.

    The measured defect: on the fills whose stop was taken, the plan's risk was
    1.5-2.4 ATR because the stop sat beyond the leg-wide counter extreme or a
    distant level, while the structure that would prove THIS read wrong -- the
    pullback's own extreme, the low the counter-move made and then failed to
    hold -- was 0.6-1.2 ATR away.  The stop was therefore not "structural", it
    was merely far: every loser paid for a wider risk than its thesis used.

    This prices the invalidation from that structure: the counter-leg's own
    extreme, plus the tape's clearance or 0.35 ATR (whichever is wider, so it is
    never a hairline stop inside ordinary movement).  It returns the reprice
    only when all of the following hold, so it can never become curve-fitting:

      * the pullback's extreme is on the stop side of the entry -- otherwise
        there is no structure here to price from and the plan is left alone;
      * the new risk is strictly SMALLER (a stop is never widened by this);
      * the new risk is still >= TIGHT_FLOOR_ATR (not a noise stop);
      * the unchanged single target still pays MIN_RR from the same entry.

    It never moves the entry and never touches the target.
    """
    if not _sw("ATLAS_PA_INVALIDATION", "1"):
        return None
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        pb = pullback(df, i, d)
        if not pb or pb.get("counter_extreme") is None:
            return None
        s = _sgn(d)
        a = _atr(df, i)
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        ce = float(pb["counter_extreme"])
        if (e - ce) * s <= 0:          # nothing structural on the stop side
            return None
        try:
            from .opportunity_gen import _clearance
            clear = max(float(_clearance(df, i, a)), STOP_PAD_ATR * a)
        except Exception:
            clear = STOP_PAD_ATR * a
        stop_new = ce - s * clear
        risk_new = abs(e - stop_new)
        risk_old = abs(e - sl)
        if risk_new <= 0 or risk_new >= risk_old - 1e-9:
            return None
        if risk_new < TIGHT_FLOOR_ATR * a:
            return None
        tp = float(trade.get("take_profit", np.nan))
        if not np.isfinite(tp) or (tp - e) * s <= 0:
            return None
        if abs(tp - e) / risk_new < MIN_RR:
            return None
        return dict(
            stop=round(float(stop_new), 2), risk=round(risk_new, 3),
            risk_old=round(risk_old, 3), counter_extreme=round(ce, 2),
            clearance=round(clear, 3), state=pb.get("state"),
            reason=(f"{pb.get('state')}: the pullback's own extreme {ce:.2f} is "
                    f"the invalidation ({clear / a:.2f} ATR clearance); stop "
                    f"{risk_old / a:.2f} -> {risk_new / a:.2f} ATR from the same "
                    f"entry {e:.2f}, target untouched"))
    except Exception:
        return None


def _entry_for_rr(tp: float, stop: float, rr: float = MIN_RR) -> float:
    """The entry price at which exactly `rr` is paid against `stop`.

    LONG:  (tp - e) / (e - stop) = rr
    SHORT: (e - tp) / (stop - e) = rr
    Both reduce to the same expression once the stop is on the invalidation
    side, which is why one formula prices both directions.
    """
    return (tp + rr * stop) / (1.0 + rr)


def paired_entry(df: pd.DataFrame, i: int, trade: dict) -> Optional[dict]:
    """A quote the tape never reached: re-pair the entry WITH the target.

    The measured defect (28 of 92 signals never filled): the plan's quote rests
    0.7-7.4 ATR on the retrace side and the pullback has already finished, so
    the order is a bet on a DEEPER retrace than the read allows -- i.e. on the
    read being wrong.  Moving the entry nearer on its own does not repair it:
    against the plan's wide stop, a nearer entry carries MORE risk and the
    unchanged target then pays under 1.2R.  Measured on the 12 development
    tapes, every "nearer entry, same stop" expression was refused by that
    arithmetic on all 28 cases.

    So the three prices are solved together, the way a trader prices the trade
    that is actually available:

      target  the plan's SINGLE target, carried unchanged (the leg's measured
              objective was also tested -- see `pa_pair_probe.py`: carrying the
              plan's target was the version that held up on both tape sets)
      stop    the pullback's OWN extreme -- the low/high the counter-move made
              and then failed to hold -- plus the tape's clearance or 0.35 ATR
              (whichever is wider), floored at 0.35 ATR of risk
      entry   the price NEAREST to the market at which that target still pays
              MIN_RR against that stop, capped at the market itself

    The entry is therefore derived, not chosen: it is the most conservative
    price that is still a 1.2R trade of this thesis.  It never becomes a chase
    past the market, never rests further out than the plan's own quote, and the
    target is never brought nearer.

    Risk is re-based from the plan's hypothetical risk to the house budget
    (`RISK_MAX_ATR`): the plan's quote never traded, so the stop distance it
    carried was measured from a price the market never printed.  The risk of
    the expression that DOES trade is still bounded by the same budget every
    other trade in the engine obeys, and is priced from the structure that
    decided the bar.  `ATLAS_PA_PAIRING=0` turns it off; the strict variant
    (risk never wider than the unfilled plan's) is measured in the probe and
    converts only 2 dev / 8 holdout cases.
    """
    # OFF BY DEFAULT, on measurement.  It is the one expression that converts
    # the never-filled theses on raw geometry (+101.04 dev / +104.25 holdout,
    # 12 of the 28 captured on each set) AND at the play layer (+60.88 dev /
    # +22.07 holdout), and it still fails the layer that decides live: the full
    # post-selection chain measures +1.53 dev and -69.90 holdout.  The cause is
    # mechanical, not statistical -- the paired geometry is a tighter stop with
    # a market/nearer entry, so `_band_judge` relocates or drops it, and the
    # winner it replaced (two holdout TPs, +50.44 and +53.33) is lost.  The
    # strict variant (risk never wider than the unfilled plan's,
    # `ATLAS_PA_PAIRING_PLAN_CAP=1`) is also negative at the chain (-6.81).
    # Requiring the stop to clear the noise envelope measured worse still
    # (-14.12 dev, -27.96 holdout): it asks for more risk to buy a trade the
    # tape never offered.  So the conversion stays wired, measured and OFF.
    if not _sw("ATLAS_PA_PAIRING", "0"):
        return None
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e0 = float(trade["entry_price"])
        tp = float(trade.get("take_profit", np.nan))
        if not np.isfinite(tp):
            return None
        waiting = (close - e0) * s
        if waiting <= WAIT_ATR * a:
            return None                    # the quote is at the tape: nothing to repair
        pb = pullback(df, i, d)
        if not pb or pb.get("state") not in FINISHED:
            return None                    # a deeper quote inside a live pullback is the path's own case
        # ...and the quote must be a WISH in the tape's own terms.  Measured at
        # the chain level: repairing a quote the tape does reach replaced two
        # winners (+50.44, +53.33 on the holdout tapes) with nothing.  The
        # fill probability is the engine's existing reachability read, and 0.55
        # is the threshold `finished_entry` already uses.
        try:
            from .entry_intel import fill_probability
            if float(fill_probability(df, i, d, e0)) >= 0.55:
                return None
        except Exception:
            return None
        ce = pb.get("counter_extreme")
        if ce is None:
            return None
        try:
            from .opportunity_gen import _clearance
            clear = max(float(_clearance(df, i, a)), STOP_PAD_ATR * a)
        except Exception:
            clear = STOP_PAD_ATR * a
        stop = float(ce) - s * clear
        if (close - stop) * s <= 0:        # nothing structural beyond the market
            return None
        # ── the target: carried, or EXTENDED with the nearer entry ────────
        # Carrying the plan's target while the entry comes nearer is what the
        # probe says fails at the chain: the nearer entry is often a market
        # fill, and the unchanged target then sits closer than the leg's own
        # measured objective.  Extending the target with the entry keeps the
        # trade a measured objective away instead of a rounding error away.
        # Never tightened (`(ext - tp) * s > 0` only), never a second target.
        tp_mode = os.environ.get("ATLAS_PA_PAIRING_TARGET", "plan")
        if tp_mode != "plan":
            lg = pb.get("leg") or {}
            ex, org = lg.get("extreme"), lg.get("origin")
            if ex is None or org is None:
                return None
            span = abs(float(ex) - float(org))
            ext = {"legx": float(ex),
                   "ext0.5": float(ex) + s * 0.5 * span,
                   "ext1.0": float(ex) + s * 1.0 * span}.get(tp_mode)
            if ext is None:
                return None
            if (ext - tp) * s > 0:
                tp = float(ext)
        if (tp - close) * s <= 0:          # the target is already through the tape
            return None
        e = _entry_for_rr(tp, stop, MIN_RR)
        e = min(e, close) if s > 0 else max(e, close)
        if (e - close) * s > 0:
            return None
        if abs(close - e) >= abs(close - e0):
            return None                    # never further out than the plan's quote
        market = bool(abs(close - e) < 0.10 * a)
        if market:
            e = close
        # round toward a HIGHER R so the rounded geometry still pays MIN_RR
        e = (np.floor(e * 100.0) / 100.0 if s > 0
             else np.ceil(e * 100.0) / 100.0)
        risk = abs(e - stop)
        if risk < TIGHT_FLOOR_ATR * a or risk > RISK_MAX_ATR * a:
            return None
        # STRICT MODE: never carry more risk than the unfilled plan did.  The
        # default re-bases the risk on the engine's own budget (see the
        # docstring); this switch measures the strict reading of the no-widening
        # rule on the same tapes.
        if _sw("ATLAS_PA_PAIRING_PLAN_CAP", "0"):
            if risk > abs(e0 - float(trade["stop_loss"])) + 1e-9:
                return None
        if (tp - e) * s / risk < MIN_RR - 1e-9:
            return None
        return dict(
            entry=round(float(e), 2), stop=round(float(stop), 2),
            target=round(float(tp), 2), risk=round(risk, 3),
            risk_old=round(abs(e0 - float(trade["stop_loss"])), 3),
            market=market, state=pb.get("state"), rr=(tp - e) * s / risk,
            reason=(f"{pb.get('state')}: the quote at {e0:.2f} rests "
                    f"{waiting / a:.2f} ATR out and the pullback is finished, "
                    f"so it only trades on a deeper retrace than the read "
                    f"allows; re-paired at {e:.2f} "
                    f"({'market' if market else 'limit'}) with the "
                    f"invalidation on the pullback's own extreme "
                    f"{float(ce):.2f} ({clear / a:.2f} ATR clearance, risk "
                    f"{risk / a:.2f} ATR) so the unchanged target "
                    f"{tp:.2f} still pays {abs(tp - e) / risk:.2f}R"))
    except Exception:
        return None


def finished_entry(df: pd.DataFrame, i: int, trade: dict) -> Optional[dict]:
    """A finished pullback taken where it is, not at a deeper retest.

    When the pullback has demonstrably finished (reclaimed, paused, or rejected
    and reclaimed) a quote resting further out is a bet on a DEEPER pullback --
    i.e. a bet that the read just made is wrong.  Such a quote fills precisely
    when the thesis has failed, which is the measured shape of the
    `REJECTING`/`COMPLETE` fills that waited 0.5-0.8 ATR for a retest and were
    then stopped: on the 12 tapes, two theses that never filled at all became
    winners when taken at the market, one winner paid 10 less, two losers lost
    more -- net +14.29, and nothing in the pool moved the wrong way per period.

    Refused when the market entry would exceed the risk budget, or when the
    unchanged target no longer pays MIN_RR from the market.  The stop and the
    single target are never moved by this function.
    """
    # OFF BY DEFAULT, on measurement.  It is positive on the raw plan geometry
    # (+49.15 across the 12 development tapes, +3.36 on the 93-signal holdout)
    # and exactly neutral on the live chain (+408.88 either way), but NEGATIVE
    # once `play()`'s own gears have already re-quoted the same trades
    # (+385.71 -> +379.51 on the play layer, i.e. -6.20): the gear's resting
    # limit fills better than the market fill this replaces.  The live path runs
    # `_settle` inside `play()`, so the play-layer number is the one that
    # describes live, and it is not positive.  Kept wired and measured
    # (`ATLAS_PA_FINISHED_ENTRY=1`) rather than shipped on.
    if not _sw("ATLAS_PA_FINISHED_ENTRY", "0"):
        return None
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        pb = pullback(df, i, d)
        if not pb or pb.get("state") not in FINISHED:
            return None
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade.get("take_profit", np.nan))
        waiting = (close - e) * s
        if waiting <= WAIT_ATR * a:
            return None                # already at the market: nothing to convert
        # ...and the quote must actually be a WISH.  If the tape's own fill
        # probability says this level gets traded, converting it throws away a
        # better price for nothing: measured, the conversion applied to every
        # waiting quote lost -10.41 on Nov while the wish-only version made
        # +24.96 and +13.24 on the two theses that never filled at all.
        try:
            from .entry_intel import fill_probability
            if float(fill_probability(df, i, d, e)) >= 0.55:
                return None
        except Exception:
            pass
        risk = abs(close - sl)
        if risk <= 0 or risk > RISK_MAX_ATR * a:
            return None
        if not np.isfinite(tp) or (tp - close) * s <= 0:
            return None
        if abs(tp - close) / risk < MIN_RR:
            return None
        return dict(
            entry=round(close, 2), risk=round(risk, 3),
            risk_old=round(abs(e - sl), 3), state=pb.get("state"),
            reason=(f"{pb.get('state')}: the pullback is finished and the quote "
                    f"rests {waiting / a:.2f} ATR away, i.e. it only fills on a "
                    f"deeper pullback than the read allows; taking it at "
                    f"{close:.2f} (risk {abs(e - sl) / a:.2f} -> "
                    f"{risk / a:.2f} ATR), same stop {sl:.2f}, "
                    f"target untouched"))
    except Exception:
        return None


def entry_timing(df: pd.DataFrame, i: int, trade: dict) -> Optional[dict]:
    """Is this plan's entry being filled into a pullback that has not finished?

    The measured failure this answers: 35 SL fills whose median MFE was 20% of
    planned reward and whose median MAE was 0.76 of risk.  Direction was not
    the problem — the fill was.  A limit resting on the retrace side fills as
    soon as the counter-move begins; if that counter-move is still ADVANCING,
    the fill happens mid-pullback and the stop (correctly beyond structure) is
    reached before the reaction the path was waiting for.

    Returns the read when the plan is premature, including `shelf`: where a
    pullback of this shape structurally completes, i.e. the price the patient
    version of the same order belongs at.  Returns None when the pullback is
    already spent (PAUSING/REJECTING/COMPLETE_UNCONFIRMED/INVALIDATING) or when
    there is no pullback at all — those are the path's own business.

    This function only measures.  The caller owns the conversion and the risk
    budget; nothing here widens a stop or moves a target.
    """
    if not _sw("ATLAS_PULLBACK_TIMING", "1"):
        return None
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        pb = pullback(df, i, d)
        if pb is None or pb["state"] != "ADVANCING":
            return None
        if pb["completion"] >= 0.35:
            return None
        # "still travelling" needs evidence that it travelled: a depth printed
        # by wicks alone (0 counter closes) is not a pullback to wait for.
        if pb["counters"] < 2:
            return None
        a = _atr(df, i)
        s = _sgn(d)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade.get("take_profit", np.nan))
        # Offsets are measured from the close ON THE RETRACE SIDE, so they are
        # positive for both directions: (close - entry) * s.
        # The plan must be an entry the advancing pullback will run into: a
        # retrace-side quote, or a market fill standing at the close (which is
        # mid-pullback by definition -- the counter-move has not finished).
        # A quote already BEYOND the market on the trade side is a breakout
        # entry, not a retrace entry, and is not this case.
        waiting = (close - e) * s
        if waiting < -0.10 * a or waiting > RISK_MAX_ATR * a:
            return None
        if np.isfinite(tp) and (tp - e) * s <= 0:
            return None
        risk = abs(e - sl)
        shelf = float(pb["shelf"])
        deeper = (close - shelf) * s - waiting     # how much further the shelf is
        if deeper <= 0.05 * a:
            # the shelf is not deeper than the quote: the pullback will not
            # reach a better price than the one already resting
            return None
        # the shelf must still be a structural entry: same stop, and the
        # reduced risk must still pay the house RR against the same target
        risk_new = abs(shelf - sl)
        if risk_new < TIGHT_FLOOR_ATR * a:
            return None
        if np.isfinite(tp) and abs(tp - shelf) / max(risk_new, 1e-9) < MIN_RR:
            return None
        return dict(pullback=pb, shelf=round(shelf, 2),
                    quote=round(e, 2), risk=round(risk, 3),
                    risk_new=round(risk_new, 3), deeper_atr=round(deeper / a, 2),
                    reason=(f"the pullback is still ADVANCING "
                            f"({pb['depth_frac']:.0%} of the leg, force x"
                            f"{pb['decel']:.2f}, {pb['counters']} counter bars): "
                            f"a fill at {e:.2f} is mid-pullback; the "
                            f"retracement completes at {shelf:.2f} "
                            f"({deeper / a:.2f} ATR deeper), same stop "
                            f"{sl:.2f}, risk {risk / a:.2f} -> "
                            f"{risk_new / a:.2f} ATR"))
    except Exception:
        return None
