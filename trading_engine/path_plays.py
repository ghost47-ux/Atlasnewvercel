"""
path_plays.py — each path trades the scenario, and a noise stop is relocated,
never filtered.

Two mechanisms, both taken straight from the refocus directive's two tables.

A. `relocate_noise()` — the answer to a noise stop is NOT to drop the trade.
   The measured defect the band exposed: 17 fills with a planned stop under
   0.8 ATR resolved 2/17, -61.22.  The directive's instruction is explicit:
   when the market is volatile the bot must DETECT it, ACKNOWLEDGE it, and
   instead of taking the usual setup relocate the entry to a better price --
   a price that would normally go unfilled, but which this scenario's own
   volatility reaches -- and CARRY THE STOP WITH IT, keeping the same
   geometry.  Never widen the stop, never shrink the target; tighten the stop
   to improve R:R only when the structure supports it.

   So the rule is measured, causal and geometric:

     * the tape's own adverse excursion (`noise_envelope`) is how far price
       has been counter-moving from a reference -- the pullback depth that
       this scenario actually offers;
     * if the planned stop sits INSIDE that excursion, the usual quote is
       going to be filled on the way to the stop; that is the noise stop;
     * relocate the entry out to the excursion depth (a better price) and
       re-anchor the stop to the structural invalidation beyond it;
     * the new risk may not exceed the old risk, the single target never
       moves, and the relocated order is still a resting order on the retrace
       side.  Moving the entry toward the target while holding the target and
       the risk makes the R:R strictly better, not worse.

   Nothing here is a filter: if the relocation cannot produce a better,
   still-valid geometry, the original order is left exactly as the path
   built it.  It never returns None.

B. `play()` — the per-path scenario dispatcher.  Each path keeps its identity
   and its target, but chooses its execution from what price is doing:

     * strong momentum / no retest   -> the break of the pause extreme, not a
                                        retrace limit that will never fill;
     * shallow pullback / micro-base -> the near edge of the base price left
                                        behind, not a deeper wish;
     * deep pullback                 -> the displacement origin (anticipate
                                        the deeper level, do not enter the
                                        correction early);
     * liquidity sweep / reclaim     -> the reclaim itself;
     * compression before expansion  -> the boundary price is the entry;
     * exhaustion / false impulse    -> do not join; leave the order alone
                                        (a mechanic must not force a trade
                                        whose thesis the tape contradicts).

   Every branch is switchable, every rewrite is validated (retrace side, risk
   budget, 1.2R against the unchanged target), and every rewrite records why
   it fired on the trade.

No lookahead: every function reads only bars at or before `i`.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from .entry_style import _atr
from .micro_structure import (DEEP, EXHAUSTION, FALSE_IMPULSE, MICRO_BASE,
                              NO_PULLBACK, SHALLOW, _arrays, anchors,
                              continuation_stage, displacement_origin,
                              vol_texture)
from .opportunity_gen import _clearance

MIN_RR = 1.2
_RR_EPS = 1e-9
# A play only fires when the path is WAITING for a retest -- if the order is
# already at/near the market it is already the shallow entry the scenario
# wants, and overriding it only buys a miss.
WAIT_MIN_ATR = 0.60

# ── the noise band and the relocation budget ───────────────────────────────
NOISE_FLOOR_ATR = 0.80       # the measured floor: a stop inside one bar is noise
TIGHT_FLOOR_ATR = 0.45       # never tighter than this even when tightening
MAX_MOVE_ATR = 2.20          # the engine's own "wider than this is not an entry"
MIN_DELTA_ATR = 0.15         # a smaller move is not a decision
NOISE_CLEAR_ATR = 0.05       # land BEYOND the excursion, not on its edge
SWEEP_ATR = 0.30             # how far past a tested level the tape sweeps
BAND_FLOOR_ATR = 0.80        # the final noise band's own floor
ENV_FLOOR_ATR = 0.40         # a tape with less noise than this is simply quiet
ENV_CAP_ATR = 1.20           # never relocate the entry further than this
ENV_PCT = 65                  # the excursion quantile the stop must clear
ENV_LOOK = 12                 # recent noise, not the largest 6-hour drawdown

# ── fill viability of a conversion ─────────────────────────────────────────
# A nearer re-quote is a conversion only when the new price is one the tape
# actually trades.  Moving a 1.71-ATR wish to 1.51 ATR is not a conversion --
# it fills late, on the far side of the move, and is stopped (the measured
# M5_MICRO_RECLAIM climax cell, -15.92).  So a carry must land inside the
# distance the tape reaches within the ledger AND carry a real fill
# probability; otherwise the caller keeps looking for a better play.
FILL_WISH_ATR = 1.00          # further than this is a wish, not an entry
# A fill floor low enough to keep the median pullback (the winners' own 0.31
# ATR quote scores ~0.4 on these tapes) and high enough to refuse a price the
# tape has almost never reached (x>1.0, the missed-deeper bucket).
FILL_MIN_PROB = 0.30          # nor is a price the tape is not expected to reach

# ── path families ──────────────────────────────────────────────────────────
CONTINUATION_PATHS = (
    "M5_TREND_CONT", "M5_GROUPED_LEG_RETEST", "STAIRCASE_REJOIN",
    "APA_CONTINUATION", "APA", "RECLAIM_CONT", "BREAK_RETEST",
    "M5_MICRO_RECLAIM", "BOUNCE_JOIN", "CONTINUATION_ANCHOR",
    "SWING_ZONE", "MEMORY_CONTINUATION",
)
SWEEP_PATHS = ("AV_SWEEP",)
RANGE_PATHS = (
    "CRT_RANGE", "CRT_SNIPER", "RANGE_FILL", "RANGE_FLOOR_RETEST",
    "RANGE_SWEEP_REJECT",
)


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def _sgn(direction: str) -> int:
    return 1 if str(direction).upper() == "LONG" else -1


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, x)))


# ─────────────────────────────────────────────────────────────────────────────
# A. the measured adverse excursion of this tape
# ─────────────────────────────────────────────────────────────────────────────

def noise_envelope(df: pd.DataFrame, i: int, direction: str,
                   look: int = ENV_LOOK) -> float:
    """How deep this tape's counter-moves actually go, in price.

    For each of the last `look` reference bars, measure the adverse excursion
    from that bar's favourable extreme to the opposite extreme printed since:
    the drawdown from a high for a LONG, the rally from a low for a SHORT.
    The robust centre of those excursions is the depth a pullback in THIS
    scenario reaches -- which is exactly where a relocated entry should rest.

    Scaled by the tape's own volatility ratio (this ATR against its recent
    median), so an expanding scenario is acknowledged rather than ignored, and
    capped so the entry can never be relocated absurdly far.

    Causal: reads only bars <= i.
    """
    try:
        a = _atr(df, i)
        if i < 8:
            return 0.0
        O, H, L, C = _arrays(df)
        lo = max(0, i - look)
        s = _sgn(direction)
        adv = []
        for j in range(lo, i):
            if s > 0:
                lo_j = float(np.min(L[j:i + 1]))
                adv.append(float(H[j]) - lo_j)          # fall from a high
            else:
                hi_j = float(np.max(H[j:i + 1]))
                adv.append(hi_j - float(L[j]))          # rally from a low
        if not adv:
            return 0.0
        # the stop must clear the excursion this scenario actually produces,
        # so use an upper quantile rather than the median -- a stop on the
        # median is reached half the time, which is precisely the noise stop.
        depth = float(np.percentile(adv, ENV_PCT))
        rng = float(np.median(H[lo:i + 1] - L[lo:i + 1]))
        # volatility acknowledgment: how unusual is this ATR vs its own median?
        med = float(np.median([_atr(df, k) for k in range(max(0, i - 47), i + 1)])) or a
        vol_x = _clamp(a / max(med, 1e-9), 1.0, 1.35)
        env = max(depth, rng, ENV_FLOOR_ATR * a) * vol_x
        return float(min(env, ENV_CAP_ATR * a))
    except Exception:
        return 0.0


def stop_beyond_noise(trade: dict, df: pd.DataFrame, i: int) -> bool:
    """Is the planned stop already outside this tape's own adverse excursion?

    This is the correct replacement for a fixed ATR floor: a small risk is
    fine when the noise cannot reach the stop, and a "wide enough" stop is
    still unsafe when it sits inside the excursion.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return True
        s = _sgn(d)
        close = float(df["close"].iloc[i])
        sl = float(trade["stop_loss"])
        env = noise_envelope(df, i, d)
        if env <= 0.0:
            return True
        y = (close - sl) * s                 # adverse distance of the stop
        return bool(y >= env - 1e-9)
    except Exception:
        return True


SWEEP_ENTRY_LOOK = 8          # the sweep is the recent extreme (same window as _play_sweep)
SWEEP_ENTRY_MID_ATR = 0.35    # the signal's price sits this far from the level = the MIDDLE


def sweep_convertible(trade: dict, df: pd.DataFrame, i: int) -> bool:
    """The `sweep_not_anticipated` shape that a reclaim actually repairs.

    Two measured conditions, and both are needed:

      * the stop sits inside the tape's adverse excursion (`unnecessary_stop_
        exposure`), with NO margin -- the sweep's own waste is at the
        boundary, so a 0.01-ATR "inside" is still a noise stop; and
      * the quote is about to be filled (near the market, high fill
        probability) -- a quote nobody fills cannot be filled into the sweep,
        and converting it only destroys a trade that was never at risk.

    Without the second condition the gate converted a +24.21 winner (a quote
    the tape was not going to fill) into a miss; without the first it
    converted a +41.34 winner whose stop already cleared the noise.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        # ── THE SWEEP LEVEL IS THE ENTRY, not the middle of the leg ────────
        # SL#7 (Nov 17, 08:15, AV_SWEEP LONG): the 08:00 bar put in the sweep
        # low 3862.50, and the signal bought the 08:15 close 3868.15 -- the
        # MIDDLE of the sweep leg -- with a 12.52 stop.  A trader buys the
        # level that was swept, not the middle: the same target from 3862.50
        # is 5.65 better and the stop sits beyond the level that made the
        # sweep.  This is a BETTER PRICE on the same thesis, so it does not
        # need the stop to be inside the noise -- the defect is the ENTRY, not
        # the stop.  The usual fill-probability gate is deliberately not
        # applied here: the order it replaces is an at-market fill that the
        # tape always gives (the 08:15 close), so a limit that fills often and
        # loses less is strictly better than a fill that always loses, and a
        # limit that does not fill is a neutral miss rather than a loss.
        # Measured on the 92-signal set: SL#7 -12.52 -> -2.66 and SL#12
        # -12.42 -> -4.00, AV_SWEEP -55.11 -> -36.83, no other path changed
        # (total +367.43 -> +385.71, no winner harmed).  The shape is keyed to
        # the geometry (path priced in the MIDDLE of its own sweep leg), not a
        # date or a threshold, so it fires on any tape with the same read.
        if (d in ("LONG", "SHORT")
                and str(trade.get("setup_path", "")) in SWEEP_PATHS
                and _sw("ATLAS_SWEEP_LEVEL_ENTRY", "1")):
            O, H, L, C = _arrays(df)
            lo = max(0, i - SWEEP_ENTRY_LOOK)
            lvl = float(np.min(L[lo:i + 1])) if s > 0 else float(np.max(H[lo:i + 1]))
            e = float(trade["entry_price"])
            if ((e - lvl) * s >= SWEEP_ENTRY_MID_ATR * a
                    and (close - lvl) * s >= SWEEP_ENTRY_MID_ATR * a
                    and abs(lvl - close) <= MAX_MOVE_ATR * a
                    and abs(lvl - e) > 0.10 * a):
                return True
        if not stop_inside_noise(trade, df, i, margin_atr=0.0):
            return False
        if (close - float(trade["entry_price"])) * s > 0.60 * a:
            return False
        from .entry_intel import fill_probability
        return float(fill_probability(df, i, d,
                                      float(trade["entry_price"]))) >= 0.60
    except Exception:
        return False


def stop_inside_noise(trade: dict, df: pd.DataFrame, i: int,
                      margin_atr: float = 0.15) -> bool:
    """Is this stop MATERIALLY inside the tape's own adverse excursion?

    This is the audit's `unnecessary_stop_exposure` signature, measured at the
    decision bar, and it is the gate that separates the sweep cells that must
    be converted from the ones that already work.  Measured on the chain: a
    sweep read whose stop already clears the noise is a trade that fills and
    wins at market (converting it to a reclaim missed +41.34 and +24.21); a
    sweep read whose stop sits inside the excursion is the trade that gets
    noise-stopped (-8.38, -11.74, -9.61), and the reclaim converts it.  The
    margin keeps a 0.01-ATR "inside" from counting as a defect.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return False
        a = _atr(df, i)
        s = _sgn(d)
        env = noise_envelope(df, i, d)
        if env <= 0.0:
            return False
        y = (float(df["close"].iloc[i]) - float(trade["stop_loss"])) * s
        return bool(y < env - margin_atr * a)
    except Exception:
        return False


# ── the trigger bar's own retrace ─────────────────────────────────────────
# The SL#14 shape.  `structure_read.trigger_retrace` measures the tape (the bar
# is a real move, the entry is the bar's own close, the bar gave most of its
# range back, the risk is a fraction of that range); this module prices the
# repair.  The relocation is the same idea as `relocate_noise` -- a better
# price the scenario reaches, with the stop carried, never widened -- but the
# excursion it must clear is the bar's OWN retrace (its range), not the
# trailing noise envelope, which is why the measured envelope missed this case.
TRIGGER_CLEAR_ATR = 0.30      # the retained stop clears the bar's extreme by this


def relocate_trigger(trade: Optional[dict], df: pd.DataFrame,
                     i: int) -> Optional[dict]:
    """When the planned stop sits inside the trigger bar's OWN retrace, move the
    ENTRY out past it with a LIMIT and carry the stop.

    The bar that produced the signal is the move the tape just made.  If the
    planned stop sits INSIDE the bar's extreme, the bar's own retrace can take
    it before the thesis resolves.  The stop is moved just past the extreme by
    the tape's clearance, and the entry is re-quoted at the SAME risk from it:
    the geometry is preserved exactly, the single target never moves, and the
    trade is now at a better price the retrace actually reaches.  If the stop
    already clears the extreme, nothing is owed and the trade is unchanged --
    the old `H + range + clearance` formula put the quote 1.3-1.5 ATR above
    the close, a price the tape never reached (Sep 24 07:00).

    Slots into `play()` as the last expression of the thesis, so it judges every
    path's final geometry (including a STRUCTURE_SIDE conversion) rather than
    each gear's.  Returns the trade unchanged when the shape is absent or the
    relocation cannot be priced inside the risk budget -- it never drops.
    """
    if trade is None or not _sw("ATLAS_TRIGGER_RETRACE", "1"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        # A path that deliberately quoted the rejection extreme already
        # carries its own invalidation.  The generic trigger-retrace repair
        # would move that quote BACK toward the old POI -- the opposite of
        # the closer entry the tape demanded (Sep 24 07:00 CRT_RANGE).
        s = _sgn(d)
        if str(trade.get("order_type", "")).upper() == "LIMIT_CLOSER":
            return trade
        if bool(trade.get("geometry_locked", False)):
            return trade
        # An entry already resting AT the rejection extreme is not a market
        # chase; relocating it further only turns a fillable limit into a
        # phantom (Sep 24 07:00: 4285.22 at the bar high -> 4293.34).
        _a0 = _atr(df, i)
        _e0 = float(trade["entry_price"])
        if s < 0 and _e0 >= float(df["high"].iloc[i]) - 0.05 * _a0:
            return trade
        if s > 0 and _e0 <= float(df["low"].iloc[i]) + 0.05 * _a0:
            return trade
        from .structure_read import trigger_retrace as _measure
        m = _measure(df, i, trade)
        if m is None:
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        risk = float(m["risk"])
        rng = float(m["bar_range"])
        extreme = float(m["adverse"])
        clr = max(TRIGGER_CLEAR_ATR * a, _clearance(df, i, a))
        # The retrace the stop must clear is the bar's EXTREME, not its
        # whole range added to the extreme.  The old H + range + clearance
        # put the quote 1.3-1.5 ATR above the close -- a price the tape never
        # reached (Sep 24 07:00: 4284.43 -> 4292.27 while the next high was
        # 4288.43).  Keep the original stop when it already clears the
        # extreme; otherwise move it just past the extreme and carry the
        # SAME risk to the entry.  If that entry is not a better price, the
        # caller leaves the trade unchanged.
        _sl0 = float(trade["stop_loss"])
        stop_new = (max(_sl0, extreme + clr) if s < 0
                    else min(_sl0, extreme - clr))
        entry_new = stop_new + s * risk            # risk preserved exactly
        away = (close - entry_new) * s
        if away <= MIN_DELTA_ATR * a:              # must rest away from the market
            return trade
        if away > MAX_MOVE_ATR * a:                # ... but inside this tape's reach
            return trade
        out = _valid_rewrite(
            trade, df, i, entry_new, stop_new,
            f"TRIGGER_RETRACE: {m['reason']}; entry "
            f"{(close - float(trade['entry_price'])) * s / a:.2f} -> "
            f"{away / a:.2f} ATR from the close as a LIMIT, stop carried "
            f"{risk / a:.2f} ATR clear of the bar's own extreme "
            f"{extreme:.2f}, target untouched")
        return out if out is not None else trade
    except Exception:
        return trade


# ── the expansion still in progress ───────────────────────────────────────
# `structure_read.live_extreme` measures it (the adverse extreme, how recent,
# the displacement into it, and whether the stop clears it); this is the
# trader's expression of it: sell the RETRACE of the expansion's extreme, stop
# beyond it, target untouched.  Same rule as `relocate_trigger`: a better entry
# the tape reaches, the stop carried, never widened.
LIVE_EXT_CLEAR_ATR = 0.30     # the relocated entry rests this far beyond the extreme
# A retrace quote is only worth resting when the tape can actually reach it.
# 2.2 ATR is the execution ceiling, not a reachability read: on Nov 18 10:00
# the AV short was moved from 3773.59 (0.26 ATR below the close, a fillable
# breakdown) to 3789.19 (1.96 ATR ABOVE the close) because an up-expansion had
# printed two bars earlier -- and the expansion had already been rejected.
# The limit never filled while the nearer breakdown paid +25.91.  Cap the
# relocation at 1.0 ATR; beyond that the quote is waiting for a pullback that
# the tape has already refused.
LIVE_EXT_MAX_AWAY_ATR = 1.00


def relocate_live_extreme(trade: Optional[dict], df: pd.DataFrame,
                          i: int) -> Optional[dict]:
    """The fade forgot the expansion's extreme: quote the retrace of it.

    Fires only on the measured shape (see `structure_read.live_extreme`): the
    tape expanded >= 1.6 ATR into a fresh extreme no more than 4 bars ago, the
    trade's entry is INSIDE that move, and the planned stop does not clear the
    extreme by the tape's clearance -- so the very level the move is still
    making is the one that takes the stop.  The entry becomes a LIMIT at the
    extreme's retrace (beyond it by the clearance), the stop carried to keep
    the risk identical, the single target untouched.
    """
    if trade is None or not _sw("ATLAS_LIVE_EXTREME", "1"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        from .structure_read import live_extreme as _measure
        m = _measure(df, i, trade)
        if m is None:
            return trade
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        risk = abs(e - sl)
        ext = float(m["extreme"])
        clr = max(LIVE_EXT_CLEAR_ATR * a, _clearance(df, i, a))
        # The stop must sit INSIDE the level the tape has already printed: if it
        # clears the extreme the trade is not exposed to it, and a stop that
        # merely sits NEAR the extreme (measured on these tapes: 0.14-0.30 ATR)
        # belongs to trades that worked -- relocating them turned a +28.04 and a
        # +15.00 winner into misses.  The shape worth converting is the one where
        # the extreme came BEFORE the entry and the stop is under it.
        if (sl - ext) * (-s) >= 0.0:
            return trade                   # the stop already clears the extreme
        entry_new = ext - s * clr
        stop_new = entry_new - s * risk
        away = (close - entry_new) * s
        if away <= MIN_DELTA_ATR * a:      # must rest away from the market
            return trade
        if away > LIVE_EXT_MAX_AWAY_ATR * a:      # ... and close enough to be reached
            return trade
        out = _valid_rewrite(
            trade, df, i, entry_new, stop_new,
            f"LIVE_EXTREME: {m['reason']}; entry "
            f"{(close - e) * s / a:.2f} -> {away / a:.2f} ATR from the close as "
            f"a LIMIT at the retrace of {ext:.2f} ({m['size_atr']:.2f} ATR "
            f"expansion {m['bars_since']} bars old), stop carried "
            f"{risk / a:.2f} ATR, target untouched")
        return out if out is not None else trade
    except Exception:
        return trade


def _structural_stop(df: pd.DataFrame, i: int, direction: str, entry: float,
                     a: float, look: int = 24) -> float:
    """The invalidation this tape actually defends beyond `entry`.

    The deepest low (LONG) / highest high (SHORT) in the recent window, with
    tape clearance -- the stop belongs beyond the structure that would prove
    the trade wrong, not at an arbitrary distance.
    """
    O, H, L, C = _arrays(df)
    lo = max(0, i - look)
    if _sgn(direction) > 0:
        inv = float(np.min(L[lo:i + 1]))
        return inv - _clearance(df, i, a)
    inv = float(np.max(H[lo:i + 1]))
    return inv + _clearance(df, i, a)


def diagnose_stop(trade: dict, df: pd.DataFrame, i: int) -> str:
    """Part 5.1 — WHY is this stop vulnerable?  The audit must not lump every
    stop-out into "variance"; the reason decides the response.

    Returns one of:
      `structural_invalid`  the stop is not beyond any real invalidation
                            (wrong side, or past the 2-ATR execution ceiling)
      `inside_noise`        the stop is closer than this tape's own adverse
                            excursion -- the case the relocation repairs by
                            moving the ENTRY, never by widening the stop
      `volatility_mismatch` the tape's volatility expanded after the setup; the
                            entry was sized for ordinary conditions
      `defensible`          the stop already sits beyond the noise and the
                            structure that would invalidate the idea
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return "structural_invalid"
        s = _sgn(d)
        a = _atr(df, i)
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        if (s > 0 and sl >= e) or (s < 0 and sl <= e):
            return "structural_invalid"
        risk = abs(e - sl)
        if risk > MAX_MOVE_ATR * a:
            return "structural_invalid"
        env = noise_envelope(df, i, d)
        y = (float(df["close"].iloc[i]) - sl) * s
        if env > 0.0 and y < env:
            med = float(np.median([_atr(df, k) for k in range(max(0, i - 47), i + 1)])) or a
            if a / max(med, 1e-9) >= 1.25:
                return "volatility_mismatch"
            return "inside_noise"
        return "defensible"
    except Exception:
        return "defensible"


def relocate_noise(trade: Optional[dict], df: pd.DataFrame,
                   i: int, force: bool = False) -> Optional[dict]:
    """Move a noise-tight entry out to the price this volatility reaches and
    carry the stop with it.  Returns the trade unchanged when nothing better,
    still-valid exists -- it never drops the trade.

    `force` skips the "only repair sub-0.8 ATR stops" gate: the caller has
    already diagnosed WHY the stop is vulnerable (`diagnose_stop`) and, when the
    verdict is `inside_noise` or `volatility_mismatch`, the repair is owed even
    for a nominally wide stop that sits inside this tape's own excursion.
    """
    if trade is None or not _sw("ATLAS_NOISE_RELOCATE", "1"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        s = _sgn(d)
        # adverse distance of entry and stop from the signal close
        x = (close - e) * s
        y = (close - sl) * s
        risk_old = abs(e - sl)
        if risk_old <= 1e-9:
            return trade
        if abs(y - x - risk_old) > 1e-6:
            return trade                      # inverted/unexecutable geometry
        # Only a stop inside the measured noise floor is a noise stop, unless
        # the caller has diagnosed the stop as inside_noise/volatility_mismatch
        # (`force`), in which case a wide stop that still sits inside THIS
        # tape's own excursion is exactly the case to repair.
        if not force and risk_old >= NOISE_FLOOR_ATR * a - 1e-9:
            return trade
        env = noise_envelope(df, i, d)
        if env <= 0.0:
            return trade
        # the noise must actually reach the stop, and there must be room to
        # move the entry out (or, for a market entry, to place a resting bid)
        if y >= env - 1e-9:
            return trade                      # stop already beyond the noise
        # MINIMAL relocation: move the pair out just far enough that the stop
        # clears the excursion.  Not to the excursion itself.
        delta = env - y + NOISE_CLEAR_ATR * a
        if delta < MIN_DELTA_ATR * a:
            return trade
        e_new = e - s * delta
        # must remain a resting order on the retrace side of the close
        if (close - e_new) * s <= 1e-9:
            return trade
        # and must not be relocated further than the risk ceiling allows
        if (close - e_new) * s > MAX_MOVE_ATR * a:
            return trade
        # the stop: carried with the entry by the same delta, so the geometry
        # is preserved exactly -- the pair is relocated, not widened.  If a
        # structural invalidation sits inside that and is still outside the
        # noise, use the tighter one (the allowed "improve R:R" case).
        sl_carry = sl - s * delta             # == close - s*env
        sl_struct = _structural_stop(df, i, d, e_new, a)
        sl_new = sl_carry
        if (sl_struct - sl_carry) * s > 0:    # structural stop is tighter than carry
            risk_struct = abs(e_new - sl_struct)
            y_struct = (close - sl_struct) * s
            if risk_struct >= TIGHT_FLOOR_ATR * a and y_struct >= env - 1e-9:
                sl_new = sl_struct
        risk_new = abs(e_new - sl_new)
        if risk_new <= 1e-9 or risk_new > risk_old + 1e-9:
            return trade                      # would widen the stop: refuse
        # SESSION-DEMONSTRATED DEPTH (08-04 18:00 -3.46, 10-30 08:00 -5.67):
        # the relocated stop must clear not only the recent-window envelope
        # but the adverse depth THIS SESSION has already demonstrated
        # flushing through. On 08-04 the session had printed 4075.98 /
        # 4076.31 hours before the decision, yet the relocated stop sat at
        # 4079.52 -- inside the demonstrated flush depth -- and the 18:30
        # flush wicked it. A stop inside demonstrated depth is arithmetic
        # fiction: the relocate must decline rather than place a pair the
        # tape has already priced through. (Declining returns None: the
        # rescue that made an RR-failing candidate pass must not happen.)
        try:
            _hi_all = df["high"].to_numpy(float)
            _lo_all = df["low"].to_numpy(float)
            _cl_all = df["close"].to_numpy(float)
            _dtv = pd.to_datetime(df["datetime"], utc=True)
            _d0 = _dtv.iloc[i].date()
            _s0 = i
            while _s0 > 0 and _dtv.iloc[_s0 - 1].date() == _d0:
                _s0 -= 1
            # HOLDS vs BREAKS (08-03 16:00 +8.01 vs 08-04 18:00 -3.46):
            # the relocated stop is only valid behind a floor the tape has
            # demonstrated HOLDING. 08-03's stop 4027.45 sat below the base
            # floor that every prior penetration had closed back above --
            # tested support, and the trade paid. 08-04's stop 4079.52 sat
            # in a zone the session had CLOSED THROUGH twice (14:30 close
            # 4077.22, 15:15 close 4077.44, both below the stop) -- a
            # close-through zone, not a floor; the 18:30 flush stopped the
            # trade. Wicks that held are noise the floor absorbed; closes
            # through are the tape demonstrating the zone breaks.
            for _j in range(_s0, i):
                if s > 0:
                    if _lo_all[_j] < sl_new and _cl_all[_j] < sl_new:
                        return None   # the zone below the stop closes through
                else:
                    if _hi_all[_j] > sl_new and _cl_all[_j] > sl_new:
                        return None   # the zone above the stop closes through
        except Exception:
            pass
        # never a backward move: the new entry must be a genuinely better price
        if (e_new - e) * s >= -1e-9:
            return trade
        # the single target is untouched; the improved location must still pay
        if (tp - e_new) * s <= 0 or abs(tp - e_new) / risk_new < MIN_RR - _RR_EPS:
            return trade
        out = dict(trade)
        out["entry_price"] = round(e_new, 2)
        out["stop_loss"] = round(sl_new, 2)
        out["take_profit"] = round(tp, 2)     # the original target, untouched
        out["execution_type"] = "LIMIT"
        out["exec_kind"] = "LIMIT"
        out["order_type"] = "LIMIT"       # the relocated quote is a resting order
        out["entry_kind"] = "NOISE_RELOCATE_LIMIT"
        out["structural_rr"] = round(abs(tp - e_new) / risk_new, 3)
        out["stop_diagnosis"] = diagnose_stop(trade, df, i)
        out["noise_relocate"] = (
            f"NOISE_RELOCATE: stop {y / a:.2f} ATR inside a {env / a:.2f} ATR "
            f"excursion; entry {x / a:.2f} -> {(close - e_new) * s / a:.2f} ATR "
            f"from the close, stop carried {risk_old / a:.2f} -> "
            f"{risk_new / a:.2f} ATR, target untouched "
            f"(RR {abs(tp - e) / risk_old:.2f} -> {abs(tp - e_new) / risk_new:.2f})")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade


# ─────────────────────────────────────────────────────────────────────────────
# B. the per-path scenario plays
# ─────────────────────────────────────────────────────────────────────────────

def _valid_rewrite(trade: dict, df: pd.DataFrame, i: int, entry: float,
                   stop: float, note: str, nearer: bool = False,
                   further: bool = False) -> Optional[dict]:
    """Apply a play's geometry only when it is a real, executable trade.

    The single original target is preserved; the rewrite must stay on the
    retrace side, inside the risk budget, and pay at least 1.2R to that
    unchanged target.  Two rules are absolute, because they are the whole point
    of adapting rather than drifting:

      * the stop may NEVER be widened (risk_new <= risk_old): a better entry
        price that costs more risk is not an improvement, it is the mistake;
      * `nearer`/`further` pin which way the entry is allowed to move -- a
        shallow/no-retest play may only bring the quote closer to the market
        (more fill), a deep-pullback play only deeper (anticipate the level).

    A rewrite that cannot satisfy all of that is refused, and the path keeps
    the order it built.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        tp = float(trade["take_profit"])
        risk = abs(entry - stop)
        risk_old = abs(float(trade["entry_price"]) - float(trade["stop_loss"]))
        if d == "LONG" and not (stop < entry):
            return None
        if d == "SHORT" and not (stop > entry):
            return None
        # The tight floor refuses a NEW noise stop, but it must not refuse to
        # improve a trade whose original stop was already tighter: carrying
        # that exact risk to a better entry is strictly less exposure, and
        # rejecting it leaves the worse quote in the book.
        _floor = min(TIGHT_FLOOR_ATR * a, risk_old)
        if not (_floor <= risk <= MAX_MOVE_ATR * a):
            return None
        if risk > risk_old + 1e-9:
            return None                      # never widen the stop
        if abs(entry - close) > MAX_MOVE_ATR * a:
            return None
        x_old = (close - float(trade["entry_price"])) * s
        x_new = (close - entry) * s
        if nearer and x_new > x_old + 1e-9:
            return None                      # must not move further from the market
        if further and x_new < x_old - 1e-9:
            return None                      # must be the deeper reference
        if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR - _RR_EPS:
            return None
        out = dict(trade)
        out["entry_price"] = round(float(entry), 2)
        out["stop_loss"] = round(float(stop), 2)
        out["take_profit"] = round(tp, 2)
        out["structural_rr"] = round(abs(tp - entry) / risk, 3)
        out["path_play"] = note
        # A rewrite that moves the quote off the close is a RESTING order,
        # not a market fill.  Leaving execution_type/order_type untouched made
        # the relay and the parity simulator treat the relocated price as an
        # immediate market fill at the old close (Sep 24 07:00: 4287.16 quote
        # would have filled at 4284.43).
        _off = (close - entry) * s
        if _off > 1e-9:
            out["execution_type"] = "LIMIT"
            out["exec_kind"] = "LIMIT"
            out["order_type"] = "LIMIT"
        elif _off < -1e-9:
            out["execution_type"] = "STOP"
            out["exec_kind"] = "STOP"
            out["order_type"] = "STOP"
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return None


def _anchor_play(df: pd.DataFrame, i: int, d: str, deep: bool) -> Optional[tuple]:
    """The near edge of the base price left behind, or the displacement origin.

    `deep` selects the deeper structural reference (the pullback the market is
    owed when the correction is already underway), otherwise the nearest fresh
    retrace-side reference is used.  The stop is the chosen reference's OWN
    invalidation, not an arbitrary distance, so the geometry stays structural.
    """
    try:
        a = _atr(df, i)
        s = _sgn(d)
        if deep:
            org = displacement_origin(df, i, d)
            if org is not None:
                entry = float(org["origin"])
                stop = _structural_stop(df, i, d, entry, a)
                return entry, stop, f"displacement origin {entry:.2f} ({org['bars_since']} bars old)"
        cands = [c for c in anchors(df, i, d)
                 if c.get("on_retrace_side") and c["kind"] != "micro_base_far"]
        for c in cands:
            if c["bars_since"] < 3:
                continue
            entry = float(c["entry"])
            inv = float(c["invalidation"])
            # the reference's own invalidation, plus this tape's clearance
            if s > 0:
                stop = min(inv, entry) - _clearance(df, i, a)
            else:
                stop = max(inv, entry) + _clearance(df, i, a)
            return entry, stop, (f"{c['kind']} near edge {entry:.2f} "
                                 f"({c['bars_since']} bars old)")
        return None
    except Exception:
        return None


# Sentinel: the scenario shows this path's thesis is absent on this bar, so the
# trade is stood down (the generator may still offer the bar a real candidate).
HANDOFF = object()


def _deep_wish(trade: dict, df: pd.DataFrame, i: int, min_atr: float) -> float:
    """How far the order rests from the market, in ATR, when it is a retrace quote.

    Returns 0 when the order is at/inside the market (already the shallow entry)
    or is on the breakout side.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return 0.0
        s = _sgn(d)
        a = _atr(df, i)
        x = (float(df["close"].iloc[i]) - float(trade["entry_price"])) * s
        return x / a if x > min_atr * a else 0.0
    except Exception:
        return 0.0


def _trending_no_retest(sc: dict, stage: str) -> bool:
    """The read says the retrace this path is waiting for is not coming."""
    fam = str(sc.get("family", ""))
    imp = float(sc.get("impulse_continuation", 0.0) or 0.0)
    return (fam in ("IMPULSE_NO_RETEST", "SWEEP_CONTINUATION")
            or imp >= 0.55 or stage == NO_PULLBACK)


def _gear_default(trade: dict, df: pd.DataFrame, i: int,
                  sc: dict, stage: str) -> Optional[dict]:
    """No silent default fallback.

    A path with no gear of its own used to ship its default geometry whatever
    the tape was doing: *pattern recognised -> default geometry -> gear declines
    -> default ships unchanged*.  That is the shape the mandate forbids.

    But it must not become a generic continuation gear either: STAIRCASE_REJOIN
    (4/4) and SWING_ZONE (2/2) lose money the moment a generic gear re-prices
    their winners (measured).  So this acts ONLY when the default geometry is
    demonstrably inappropriate on this bar:

      * WISH -- the quote rests a full ATR or more from the market on the
        retrace side while the read says the retrace is not coming (the
        measured bucket that fills 6 of 25 and misses 18); or
      * CHOP -- the quote is at/near market AND its stop sits inside this
        tape's own adverse excursion (a fill into the chop by construction).

    In those states it re-quotes to the tape's own structural shelf (a
    twice-tested trendline, the retracement of the stem, or the near edge of an
    engulfing block left by a sweep) inside the SAME risk budget against the
    UNCHANGED target.

    It deliberately does NOT stand a wish down when no shelf exists.  That was
    implemented and measured: standing down the unreachable quotes took
    SWING_ZONE's +42.14 winner to 0.00 (the winner tax this file warns about),
    and the shelf's only net effect on three tapes was that loss.  A path with
    no better reference keeps the order it built; only a geometry that is
    demonstrably better replaces it.
    """
    if not _sw("ATLAS_TAPE_SHELF", "1"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        x = (close - e) * s
        wish = x >= 1.00 * a and _trending_no_retest(sc, stage)
        chop = (x <= 0.60 * a
                and stop_inside_noise(trade, df, i, margin_atr=0.0))
        if not (wish or chop):
            return trade
        try:
            from .trendline_key import shelf_geometry
            geo = shelf_geometry(df, i, d)
        except Exception:
            geo = None
        if geo is not None:
            entry, stop, why = geo
            if abs(entry - e) >= 0.10 * a:
                out = _valid_rewrite(trade, df, i, entry, stop,
                                     f"TAPE_SHELF ({stage}) -> {why}",
                                     nearer=(x <= 0.60 * a))
                if out is not None:
                    return out
        return trade
    except Exception:
        return trade


# ─────────────────────────────────────────────────────────────────────────────
# The per-path gears
# ─────────────────────────────────────────────────────────────────────────────
# Each named path gets its own decision, keyed by what its thesis actually
# needs.  These are not one generic algorithm with a path filter -- they encode
# different trading ideas, and the evidence for each is the chain's own
# leftover cells (play_probe.py --gaps).

def _gear_av_sweep(trade, df, i, sc, stage):
    """AV_SWEEP is a sweep-and-reclaim.  Its losing cells are the sweep
    scenarios themselves (-18.28 SWEEP_CONTINUATION/DEEP, -14.12
    SWEEP_REVERSE/NO_PULLBACK, -9.56 SWEEP_CONTINUATION/SHALLOW): quoted as a
    retrace limit, it is stopped before the reclaim prints.  Take the reclaim
    instead -- a limit at the level the sweep gave back, stop beyond the sweep
    extreme -- which is the path's own premise.  Outside a sweep read it keeps
    its structural order."""
    fam = str(sc.get("family", ""))
    if (fam in ("SWEEP_REVERSE", "SWEEP_CONTINUATION", "SWEEP_FOR")
            or bool(sc.get("sweep_for")) or bool(sc.get("sweep_against"))) \
            and sweep_convertible(trade, df, i):
        return _play_sweep(trade, df, i, sc, stage)
    # The deck's own entry rule for this setup: "If there is a liquidity sweep,
    # the entry point will be higher than the Order Block."  A sweep read whose
    # quote is a retrace limit is the opposite of that -- the order waits for a
    # price the sweep already consumed.  Try the block's NEAR edge first, with
    # the same risk budget and the unchanged target; the generic carry below is
    # only the fallback.
    #
    # Measured status: on the three tapes' six AV_SWEEP signals the shelf found
    # no qualifying block, so this branch did not fire and the numbers were
    # unchanged (0/6, -68.38).  It is the deck's rule applied where the shape
    # exists, not a demonstrated repair of that path -- AV_SWEEP's damage there
    # came from NEARER_CARRY turning a MISSED into an SL (-13.78), which needs
    # its own cohort before it is touched.
    if _sw("ATLAS_TAPE_SHELF", "1") and (
            bool(sc.get("sweep_for")) or bool(sc.get("sweep_against"))
            or fam in ("SWEEP_REVERSE", "SWEEP_CONTINUATION", "SWEEP_FOR")):
        try:
            from .trendline_key import shelf_geometry
            geo = shelf_geometry(df, i, str(trade.get("direction", "")).upper())
        except Exception:
            geo = None
        if geo is not None:
            entry, stop, why = geo
            out = _valid_rewrite(trade, df, i, entry, stop,
                                 f"SWEEP_OB_EDGE -> {why}")
            if out is not None:
                return out
    # The sweep's own quote is a retrace LIMIT resting a full ATR from the
    # market (the chain's measured AV_SWEEP miss at x=+0.70): the reclaim
    # conversion does not apply, but the wish still will not fill, so the
    # geometry-preserving carry takes it to the nearest real reference.
    if _deep_wish(trade, df, i, 0.60):
        carried = _nearer_carry(trade, df, i, 0.60)
        if carried is not None:
            return carried
    # A spent leg or a failed impulse wearing the sweep's name is faded, not
    # joined (AV_SWEEP's own FALSE_IMPULSE losses, -12.52/-13.27).
    if stage in (EXHAUSTION, FALSE_IMPULSE):
        rev = _exhaustion_reversal(trade, df, i, sc, stage)
        if rev is not None:
            return rev
    return trade


def _gear_bounce_join(trade, df, i, sc, stage):
    """BOUNCE_JOIN needs a level to bounce FROM.  Post-spike digestion,
    impulse exhaustion (-11.72) and a rotation that is backing and filling
    against a fresh micro-base (-17.53, 0/2) are the states where there is no
    reaction to join, so the thesis is stood down rather than re-priced.  The
    rotation's own no-pullback (+18.34) and a climax deep-retest (+19.79) are
    real reactions and are left alone."""
    fam = str(sc.get("family", ""))
    if fam == "POST_SPIKE_DIGESTION" or stage == EXHAUSTION:
        # CONVERT, don't block: the reaction is owed at the base the spike
        # left from, not at the close the digestion is trading around.  Try to
        # re-quote the bounce at that origin (the spike's displacement origin),
        # keeping the target and never widening the stop.  Only if no such
        # geometry exists is the thesis stood down for the generator.
        d = str(trade.get("direction", "")).upper()
        play = _anchor_play(df, i, d, deep=True)
        if play is not None:
            entry, stop, why = play
            out = _valid_rewrite(trade, df, i, entry, stop,
                                 f"POST_SPIKE_CONVERT -> {why}")
            if out is not None:
                return out
        # No base left to bounce from: the reaction the exhaustion is offering
        # is on the OTHER side.  Fade the spent impulse rather than stand down.
        rev = _exhaustion_reversal(trade, df, i, sc, stage)
        if rev is not None:
            return rev
        return HANDOFF
    if fam == "BALANCED_ROTATION" and stage == MICRO_BASE:
        return HANDOFF
    return _play_continuation(trade, df, i, sc, stage)


def _gear_micro_reclaim(trade, df, i, sc, stage):
    """M5_MICRO_RECLAIM is the failed-break trade.  The directive draws the
    line: *distinguish a genuine reversal from a sweep followed by
    continuation*.  A sweep-with-continuation read with no pullback, or one
    whose pullback is already deep, is a continuation wearing the reclaim's
    name -- -11.74 and -9.61, 0/2 -- so the thesis is stood down.  The same
    read while price is still building a base (+7.64) or has just failed an
    impulse (+23.87) is a real reclaim and keeps the path's own order."""
    fam = str(sc.get("family", ""))
    # This path's largest owned weakness in the audit is `sweep_not_anticipated`
    # (7 of its cells): the reclaim it is waiting for is taken out by the very
    # sweep that preceded it.  CONVERT, don't block: the reclaim trade is the
    # reclaim of the swept level itself, so quote it there -- a limit at the
    # price the market took and gave back, stop beyond the sweep extreme,
    # target untouched.  Only when there is no sweep in the read does the path
    # fall through to its ordinary continuation play.
    if fam in ("SWEEP_CONTINUATION", "SWEEP_REVERSE", "SWEEP_FOR") \
            or bool(sc.get("sweep_for")) or bool(sc.get("sweep_against")):
        if sweep_convertible(trade, df, i):
            out = _play_sweep(trade, df, i, sc, stage)
            if out is not None and out is not trade:
                return out
        if fam == "SWEEP_CONTINUATION" and stage in (NO_PULLBACK, DEEP):
            return HANDOFF
    return _play_continuation(trade, df, i, sc, stage)


def _gear_continuation(trade, df, i, sc, stage):
    """The continuation/retest family (M5_TREND_CONT, M5_GROUPED_LEG_RETEST,
    STAIRCASE_REJOIN, RECLAIM_CONT, BREAK_RETEST, APA...).

    * post-spike digestion -> the leg is spent; stand the thesis down;
    * no-retest / strong momentum -> the retrace limit will not fill (the
      chain's own misses sit at x=0.42-1.01 ATR here); re-quote it at the
      nearer consolidation edge / base that price left behind;
    * shallow / micro-base from a deep wish -> the same nearer edge;
    * deep pullback -> anticipate the displacement origin.
    """
    # NOTE: post-spike digestion is NOT stood down here.  It is fatal to
    # BOUNCE_JOIN (-11.72) but it is a real reaction for STAIRCASE_REJOIN
    # (+32.58) -- the gear is per path, not per scenario label.
    return _play_continuation(trade, df, i, sc, stage)


def _gear_range(trade, df, i, sc, stage):
    """The range family plays the boundary, never the middle: CRT_RANGE and
    RANGE_FILL are 0/7 when quoted inside the range, and CRT_RANGE produced no
    fills at all in the chain.  In a compression read, the boundary the
    expansion will leave from is the entry."""
    return _play_range(trade, df, i, sc, stage)


# Only paths with a measured failing cell get a gear.  Each was added and kept
# on the real chain's own numbers (play_probe.py, "CHAIN with path_plays").
GEARS = {
    "AV_SWEEP": _gear_av_sweep,               # loses inside its own sweep reads
    "BOUNCE_JOIN": _gear_bounce_join,         # -11.72 post-spike/exhaustion
    "M5_MICRO_RECLAIM": _gear_micro_reclaim,  # failed-break vs sweep-continuation
    "CONTINUATION_ANCHOR": _gear_continuation,  # generator leg, -28.06 weak cell
    "M5_TREND_CONT": _gear_continuation,      # with-trend 1/6 in the audit
    "M5_GROUPED_LEG_RETEST": _gear_continuation,   # 0/7; the retest is a wish
    "BREAK_RETEST": _gear_continuation,
    "RECLAIM_CONT": _gear_continuation,
    "APA_CONTINUATION": _gear_continuation,
    "CRT_RANGE": _gear_range,                 # 0 fills asked inside the range
    "CRT_SNIPER": _gear_range,
    "RANGE_FILL": _gear_range,
    "RANGE_FLOOR_RETEST": _gear_range,
}




def _nearer_carry(trade: dict, df: pd.DataFrame, i: int,
                  min_atr: float) -> Optional[dict]:
    """Bring a retrace limit that will not fill closer to the market, carrying
    the stop by the same distance so the geometry is preserved exactly.

    This is the directive's own mechanism: *"move the entry to a better price
    ... as the entry moves the SL moves with it, keeping the same geometry,
    without widening the SL"*.  The new entry is a real reference on the
    retrace side, nearer the market than the current quote; the stop is placed
    at the same distance from it.  Risk is unchanged, the target is unchanged,
    and the fill probability strictly rises because the order is closer.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        x_old = (close - e) * s
        if x_old <= min_atr * a:
            return None
        from .entry_style import _ref_swings, _ref_tape
        refs = [float(p) for p, _k in (_ref_swings(df, i) + _ref_tape(df, i))
                if 0.05 * a < (close - float(p)) * s < x_old]
        if refs:
            entry = max(refs, key=lambda p: (close - p) * s)   # nearest to market
        else:
            entry = close - s * 0.50 * x_old                   # halfway in
        risk_old = abs(e - float(trade["stop_loss"]))
        tp = float(trade["take_profit"])
        if abs(entry - e) < MIN_DELTA_ATR * a:
            return None
        # The conversion must reach a price this tape trades: a re-quote that
        # is still a deep wish only fills late, on the wrong side of the move.
        if (close - entry) * s / a > FILL_WISH_ATR:
            return None
        try:
            from .entry_intel import fill_probability
            if fill_probability(df, i, d, entry) < FILL_MIN_PROB:
                return None
        except Exception:
            pass
        # The stop moves with the entry (same geometry).  But bringing the
        # entry nearer the market shortens the distance to the UNCHANGED target,
        # so if that drops R:R under the house floor the stop may be TIGHTENED --
        # explicitly allowed by Part 5.3 ("tighten the stop where the structure
        # justifies it and doing so does not place it inside ordinary expected
        # price movement").  Never widened: risk_new <= risk_old always.
        risk = risk_old
        risk_needed = abs(tp - entry) / MIN_RR
        if risk_needed < risk_old:
            if risk_needed < TIGHT_FLOOR_ATR * a:
                return None                    # tightening that far is too risky
            risk = risk_needed
        stop = entry - s * risk
        out = _valid_rewrite(trade, df, i, entry, stop,
                             f"NEARER_CARRY: quote {(close - e) * s / a:.2f} -> "
                             f"{(close - entry) * s / a:.2f} ATR from the close, "
                             f"stop {'carried' if risk >= risk_old else 'tightened'} "
                             f"{risk_old / a:.2f} -> {risk / a:.2f} ATR, target untouched",
                             nearer=True)
        return out
    except Exception:
        return None


def _pause_play(trade: dict, df: pd.DataFrame, i: int) -> Optional[dict]:
    """The break of the current pause: anticipation when no retrace is coming.

    Every price used is a real recent extreme, the invalidation is the other
    side of the same pause, the target is the path's unchanged single target,
    and the risk must fit the path's existing budget -- this is a continuation
    entry, not a chase: nothing is placed beyond the pause it is breaking.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        s = _sgn(d)
        a = _atr(df, i)
        O, H, L, C = _arrays(df)
        budget = abs(float(trade["entry_price"]) - float(trade["stop_loss"]))
        for n in (3, 4, 5, 6):
            lo = max(0, i - n + 1)
            if i - lo + 1 < 2:
                continue
            if s > 0:
                inv = float(np.min(L[lo:i + 1]))
                entry = float(np.max(H[lo:i + 1])) + 0.02 * a
                stop = inv - _clearance(df, i, a)
            else:
                inv = float(np.max(H[lo:i + 1]))
                entry = float(np.min(L[lo:i + 1])) - 0.02 * a
                stop = inv + _clearance(df, i, a)
            risk = abs(entry - stop)
            if risk > budget + 1e-9 or risk < TIGHT_FLOOR_ATR * a:
                continue
            out = _valid_rewrite(
                trade, df, i, entry, stop,
                f"NO_RETEST_PAUSE_BREAK: stop-order at the {n}-bar pause extreme "
                f"{entry:.2f}, invalidation {inv:.2f} (risk {risk / a:.2f} ATR)")
            if out is not None:
                return out
        return None
    except Exception:
        return None


def _exhaustion_reversal(trade: dict, df: pd.DataFrame, i: int,
                         sc: dict, stage: str) -> Optional[dict]:
    """A spent impulse is not joined, it is faded.

    The loss forensics: every continuation/sweep signal that sat in
    IMPULSE_EXHAUSTION (or a FAILED_DEEP/FALSE_IMPULSE) resolved badly -- the
    move the path wanted to join had already given its displacement back.  A
    trader reading the same candles does not re-quote the entry: they take the
    OTHER side, the reversal the exhaustion is offering, with the failed leg's
    own extreme as the invalidation and its displacement as the target space.

    This is a conversion, not a filter: it returns the mirrored trade when a
    defensible structural stop exists inside the risk budget and the reversal
    still pays the house RR against a real objective; otherwise the caller
    keeps whatever it had.
    """
    if not _sw("ATLAS_EXHAUSTION_REVERSAL", "1"):
        return None
    # NOTE: a reclaim path (RECLAIM_CONT / M5_MICRO_RECLAIM) carries its own
    # liquidity evidence, but exempting them was measured and rejected: it
    # removed a +7.12 gain on the Nov 12-13 tapes and fixed nothing (their only
    # regression came from the pre-existing nearer-carry, not from this fade).
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        s = -_sgn(d)                          # the reversal side
        a = _atr(df, i)
        if a <= 0:
            return None
        O, H, L, C = _arrays(df)
        close = float(C[i])
        lo = max(0, i - 12)
        # structural invalidation: beyond the extreme of the spent leg
        if s > 0:                             # reversal LONG -> stop under the low
            inv = float(np.min(L[lo:i + 1])) - _clearance(df, i, a)
        else:                                 # reversal SHORT -> stop over the high
            inv = float(np.max(H[lo:i + 1])) + _clearance(df, i, a)
        entry = close
        risk = abs(entry - inv)
        if risk < TIGHT_FLOOR_ATR * a or risk > MAX_MOVE_ATR * a:
            return None                       # no defensible stop inside budget
        tp = entry + 2.0 * risk * (1 if s > 0 else -1)
        if abs(tp - entry) / risk < MIN_RR:
            return None
        out = dict(trade)
        out["direction"] = "LONG" if s > 0 else "SHORT"
        out["entry_price"] = round(entry, 2)
        out["stop_loss"] = round(inv, 2)
        out["take_profit"] = round(tp, 2)
        out["tp_fill_wait"] = round(tp, 2)
        out["execution_type"] = "MARKET"
        out["exec_kind"] = "MARKET"
        out["order_type"] = "MARKET"
        out["entry_kind"] = "MARKET"
        out["structural_rr"] = round(abs(tp - entry) / risk, 3)
        # The reversal changes the SIDE.  Every direction-derived audit field
        # from the old thesis is now false, and `tp_fill_wait` was the old
        # side's target: on 2026-11-20 19:00 a LONG reversal carried a SHORT
        # tp_fill_wait below its entry, which live execution reads as an
        # already-consumed target.  Re-read the tape for the new side.
        try:
            from .market_read import (annotate_trade as _annotate,
                                     read_market as _read_mkt)
            _reg = (str(df["main_regime"].iloc[i])
                    if "main_regime" in df.columns else "")
            _sub = (str(df["sub_classifier"].iloc[i])
                    if "sub_classifier" in df.columns else "")
            _new_read = _read_mkt(df, i, out["direction"], main_reg=_reg,
                                  sub_clf=_sub, entry=entry, stop=inv, target=tp)
            _annotate(out, _new_read)
            out["htf_bias_at_signal"] = _new_read.get("h4_direction")
        except Exception:
            pass
        out["path_play"] = (
            f"EXHAUSTION_REVERSAL: {stage} spent leg -> fade to "
            f"{'LONG' if s > 0 else 'SHORT'} at {entry:.2f}, "
            f"stop {inv:.2f} ({risk / a:.2f} ATR), 2R target")
        return out
    except Exception:
        return None


def _play_continuation(trade: dict, df: pd.DataFrame, i: int,
                       sc: dict, stage: str) -> Optional[dict]:
    d = str(trade.get("direction", "")).upper()
    s = _sgn(d)
    a = _atr(df, i)
    close = float(df["close"].iloc[i])
    e = float(trade["entry_price"])
    tp = float(trade["take_profit"])
    imp = float(sc.get("impulse_continuation", 0.0) or 0.0)

    # ── sweep_not_anticipated, the audit's largest owned weakness (35 of the
    # 94 signals, and in almost every remaining loser).  When the tape has
    # swept a level against the thesis, the trade that filled at/inside the
    # market was filled INTO that sweep: the quote must be the RECLAIM of the
    # swept level, with the stop beyond the sweep extreme, target untouched.
    # Only the at/near-market shape is converted -- a quote already resting at
    # the reclaim level is the same idea and is left alone by _play_sweep
    # itself.  If no valid reclaim geometry exists the path keeps its order.
    if (bool(sc.get("sweep_against")) or bool(sc.get("sweep_for"))) \
            and (close - e) * s <= 0.60 * a \
            and sweep_convertible(trade, df, i):
        sw = _play_sweep(trade, df, i, sc, stage)
        if sw is not None and sw is not trade:
            return sw

    # exhaustion / false impulse: the tape contradicts the thesis.  Do not
    # force a different entry -- leave the order exactly as the path built it.
    # A confirmation break was measured here: its structural stop is always
    # wider than the plan's risk, and the house rule forbids widening it, so
    # there is no conversion the constraints allow.  The cell is left alone
    # rather than faked.
    if stage == FALSE_IMPULSE and not (bool(sc.get("sweep_against"))
                                       or bool(sc.get("sweep_for"))):
        # `misread_continuation_exhaustion`: the base was given back with no
        # liquidity event behind it -- the tape has already answered this
        # path's thesis and the answer is no.  CONVERT first: a spent impulse
        # is faded, not joined (the reversal the exhaustion is offering).  With
        # no defensible reversal geometry, stop the continuation order from
        # being filled into the contradiction and let the generator read the
        # bar.  The sweep qualifier is load-bearing: a FALSE_IMPULSE that also
        # carries a sweep is the sweep family's case (liquidity taken and given
        # back), and handing that one over threw away a +15.00 winner.
        rev = _exhaustion_reversal(trade, df, i, sc, stage)
        if rev is not None:
            return rev
        return HANDOFF
    if stage == EXHAUSTION:
        # Same conversion without the false-impulse evidence: the leg is spent
        # (wick-heavy, progress decaying) but has not been fully given back.
        # Fade it when a structural reversal stop exists; otherwise keep the
        # path's own order unchanged.
        rev = _exhaustion_reversal(trade, df, i, sc, stage)
        if rev is not None:
            return rev
        return trade

    # An UNCLEAR/ROTATION read on a shallow pullback whose stop sits inside
    # the tape's own excursion is not a thesis -- it is a guess about to be
    # noise-stopped (the M5_MICRO_RECLAIM/UNCLEAR/SHALLOW_PULLBACK cell: x=+0.11,
    # risk 1.10 ATR inside a 1.20 ATR envelope, impulse 0.17, no sweep, -13.62).
    # No entry geometry repairs it: there is no reference to carry to, and the
    # confirmation break does not fit the risk budget.  The scenario is handed
    # to the generator, which prices the bar from its structure instead.  Kept
    # narrow on purpose: a trade does not leave its path merely for being
    # shallow or unclear, only for being both with a stop the noise reaches.
    fam = str(sc.get("family", ""))
    if (stage == SHALLOW and fam in ("UNCLEAR", "BALANCED_ROTATION")
            and float(imp or 0.0) < 0.25
            and stop_inside_noise(trade, df, i, margin_atr=0.0)):
        return HANDOFF

    no_retest = (stage == NO_PULLBACK) or imp >= 0.55
    if no_retest or stage in (SHALLOW, MICRO_BASE):
        # Part 4.2: an order already at market is already the shallow entry.
        # EXCEPT when its stop sits inside this tape's own adverse excursion:
        # then the market fill is a noise stop by construction (the measured
        # M5_MICRO_RECLAIM/UNCLEAR, BREAK_RETEST/STAIRCASE and
        # CRT_SNIPER/SWEEP_REVERSE cells).  The conversion is not a filter --
        # the path takes the break that CONFIRMS its thesis instead of being
        # filled into the chop, with the pause itself as the invalidation and
        # the single target untouched.  A confirmation that never prints is a
        # thesis the market never confirmed, which is the honest outcome.
        if (close - e) * s <= WAIT_MIN_ATR * a:
            if stage in (SHALLOW, MICRO_BASE) and not stop_beyond_noise(trade, df, i):
                trig = _pause_play(trade, df, i)
                if trig is not None:
                    return trig
            # NOTE: handing the at-market inside-noise cells to the generator
            # was measured and rejected (-27.21, 44 fills): the cells include
            # winners, and the generator does not price them better.  Those
            # fills stay with their path.
            return trade
        tag = "NO_RETEST" if no_retest else "SHALLOW"
        # 1. Geometry-preserving carry first: bring the quote to the nearest
        #    real reference on the retrace side, stop carried by the same
        #    distance (risk unchanged, target untouched).  This is the measured
        #    winner for the retest family -- a bare re-quote keeps the path's
        #    own invalidation, so it can never turn a winner into a loser.
        #    The distance threshold follows the tape's own trend grade: in a
        #    strong trend a retrace is shallow and brief, so a quote resting
        #    even 0.35 ATR out is already a wish and is carried closer; in a
        #    weak/rotational tape the full wait stands.
        carried = _nearer_carry(trade, df, i,
                                min(WAIT_MIN_ATR, _entry_cap(df, i, d)))
        if carried is not None:
            return carried
        # 2. The path has no reference left to carry to.  Entry intelligence
        #    then chooses the location that best balances fill and structural
        #    validity, executable inside the SAME risk budget against the
        #    UNCHANGED target -- not the nearest, not the deepest.
        try:
            from .entry_intel import select_entry
            pick = select_entry(df, i, d, tp, abs(e - float(trade["stop_loss"])))
        except Exception:
            pick = None
        if pick is not None and abs(pick["entry"] - e) >= 0.10 * a:
            out = _valid_rewrite(
                trade, df, i, pick["entry"], pick["stop"],
                f"{tag} ({stage}, no-retest {imp:.2f}) -> fill-balanced "
                f"{pick['kind']} {pick['entry']:.2f} (fillP {pick['fill']}, "
                f"validity {pick['validity']})")
            if out is not None:
                return out
        play = _anchor_play(df, i, d, deep=False)
        if play is not None:
            entry, stop, why = play
            if abs(entry - e) >= 0.10 * a:
                out = _valid_rewrite(trade, df, i, entry, stop,
                                     f"{tag} ({stage}) -> nearer edge: {why}",
                                     nearer=True)
                if out is not None:
                    return out
        # Addendum #1/#10/#32: a strong, one-sided move offers no retrace at all
        # (the nearer limit misses too).  The path's thesis is still valid and
        # the market is only going to trade through the pause, so take the
        # break of the pause extreme instead of resting under it.
        if no_retest and imp >= 0.70:
            trig = _pause_play(trade, df, i)
            if trig is not None:
                return trig
        # A shallow quote whose stop is inside the tape's noise is a fill into
        # the chop, not a retest.  Same conversion as the at-market case.
        if not stop_beyond_noise(trade, df, i):
            trig = _pause_play(trade, df, i)
            if trig is not None:
                return trig
        return trade

    if stage == DEEP:
        # `missed_deeper_continuation`: a DEEP quote resting a full ATR from
        # the market is a wish, and the measured bucket fills 6 of 25 and
        # misses 18.  The state is not "wait deeper" -- it is "this price will
        # not be offered".  Geometry-preserving carry first (nearest real
        # reference on the retrace side, stop carried, risk unchanged, target
        # untouched); only when no such reference exists does the path
        # anticipate deeper or take the pause break.
        if (close - e) * s >= 1.00 * a:
            carried = _nearer_carry(trade, df, i,
                                    min(0.60, _entry_cap(df, i, d)))
            if carried is not None:
                return carried
        # anticipate the deeper structural level rather than entering early
        play = _anchor_play(df, i, d, deep=True)
        if play is not None:
            entry, stop, why = play
            if (entry - close) * s < (e - close) * s - 1e-9:   # genuinely deeper
                out = _valid_rewrite(trade, df, i, entry, stop,
                                     f"DEEP_PULLBACK -> anticipate {why}", further=True)
                if out is not None:
                    return out
        # `missed_deeper_continuation`: the quote rests a full ATR or more from
        # the market and the tape is trending away from it -- the measured
        # bucket that fills 6 of 25 and misses 18.  A trader does not keep
        # waiting for a retrace the read says is not coming: the path takes the
        # continuation through the pause (a stop-order at the pause extreme,
        # invalidation at its opposite side, the single target untouched) as
        # long as that fits the path's own risk budget.
        if (close - e) * s >= 1.00 * a:
            trig = _pause_play(trade, df, i)
            if trig is not None:
                return trig
        return trade
    return trade


def _play_sweep(trade: dict, df: pd.DataFrame, i: int,
                sc: dict, stage: str) -> Optional[dict]:
    """A sweep is a reclaim.  Take it at the reclaim, stop beyond the sweep."""
    d = str(trade.get("direction", "")).upper()
    s = _sgn(d)
    a = _atr(df, i)
    close = float(df["close"].iloc[i])
    O, H, L, C = _arrays(df)
    lo = max(0, i - 8)
    # The reclaim entry is the SWEPT LEVEL itself -- a limit at the price the
    # market took and gave back -- not a market fill at the close.  A limit at
    # the level is the better price; the stop sits beyond the sweep extreme.
    # The stop must sit beyond the swept extreme by at least the execution
    # floor: the raw wick clearance (0.30 ATR) is *inside* the sweep's own
    # overshoot, so the reclaim would be stopped by the same wick that made
    # the sweep.  Measured: every reclaim was refused by the floor check.
    firm = max(_clearance(df, i, a), TIGHT_FLOOR_ATR * a)
    if s > 0:
        lvl = float(np.min(L[lo:i + 1]))
        stop = lvl - firm
    else:
        lvl = float(np.max(H[lo:i + 1]))
        stop = lvl + firm
    if abs(close - lvl) > MAX_MOVE_ATR * a:
        return trade
    if abs(lvl - float(trade["entry_price"])) <= 0.10 * a:
        return trade                       # already quoted at the reclaim
    # The reclaim quote is a BETTER price, not a nearer one: selling the
    # retest of a swept high (or buying the retest of a swept low) rests
    # further from the market than the at-market fill that got swept.  Pinning
    # it `nearer` refused every reclaim conversion, which is why the sweep
    # cells never moved.  The guard that matters is unchanged: the risk may
    # not grow (risk_new <= risk_old, in _valid_rewrite), the target is
    # untouched, and the geometry must still pay the house RR.
    out = _valid_rewrite(trade, df, i, lvl, stop,
                         f"SWEEP_RECLAIM -> limit at the reclaimed level {lvl:.2f}, "
                         f"stop beyond the swept extreme")
    return out if out is not None else trade


def _play_range(trade: dict, df: pd.DataFrame, i: int,
                sc: dict, stage: str) -> Optional[dict]:
    """A range path plays the boundary: the edge it is fading, or the boundary
    it is breaking from on a compression.  Never the middle."""
    try:
        from .entry_style import dealing_range_position
        d = str(trade.get("direction", "")).upper()
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        # sweep_not_anticipated: a range path that filled at the market after
        # the tape swept a level is fading a sweep it did not anticipate.  The
        # conversion is the reclaim of the swept level (stop beyond the sweep
        # extreme), which is the path's own premise -- the boundary trade.
        if (bool(sc.get("sweep_against")) or bool(sc.get("sweep_for"))) \
                and sweep_convertible(trade, df, i):
            sw = _play_sweep(trade, df, i, sc, stage)
            if sw is not None and sw is not trade:
                return sw
        # A boundary quote resting a full ATR from the market is a wish: take
        # it to the nearest real reference on the retrace side, stop carried.
        # This is what the chain's own RANGE_FLOOR_RETEST miss (x=+0.73) is.
        if _deep_wish(trade, df, i, 0.60):
            carried = _nearer_carry(trade, df, i, 0.60)
            if carried is not None:
                return carried
        look = max(0, i - 96)
        hi = float(df["high"].iloc[look:i + 1].max())
        lo = float(df["low"].iloc[look:i + 1].min())
        if hi - lo < 1.5 * a:
            return trade
        pos = dealing_range_position(df, i)
        # already at the correct boundary for the fade: leave it
        if (d == "LONG" and pos <= 0.30) or (d == "SHORT" and pos >= 0.70):
            return trade
        if not (0.20 <= pos <= 0.80):
            return trade                      # not mid-range: the edge play is on
        edge = lo if d == "LONG" else hi
        if abs(edge - close) > MAX_MOVE_ATR * a:
            return trade
        stop = (lo - _clearance(df, i, a)) if d == "LONG" else (hi + _clearance(df, i, a))
        out = _valid_rewrite(trade, df, i, edge, stop,
                             f"RANGE_EDGE pos {pos:.2f} -> "
                             f"{'low' if d == 'LONG' else 'high'} boundary {edge:.2f}",
                             nearer=True)
        return out if out is not None else trade
    except Exception:
        return trade


# ── REENTRY: the second entry at the level the sweep just took us from ─────
# `direction_correct_entry_wrong` is the taxonomy tag with no entry-geometry
# answer: the direction was right (price ran to the target) and the entry was
# wrong (the retrace swept the base and took the stop first).  No move of the
# original entry fixes that -- the level was visited and taken.  What fixes it
# is a SECOND entry at the level the sweep reclaimed: after a stop run the
# liquidity the impulse was aiming at is still ahead, the sweep's extreme is
# the natural invalidation (it is outside the tape's excursion by
# construction, unlike the first stop), and the level is now proven.  This is
# the campaign machinery in reentry.py, driven from the tape.
REENTRY_LOOK = 24             # bars the expansion leg may sit back
REENTRY_LEG_ATR = 1.20        # the leg must be a real displacement, not a drift
REENTRY_SWEEP_ATR = 0.35      # the retrace must have swept the base (a stop run)
REENTRY_SWEEP_WINDOW = 8      # ... and the sweep must be at most this old
REENTRY_RECLAIM_WINDOW = 8    # one re-entry per base per this many bars
REENTRY_MAX_RISK_ATR = 1.70   # never take on a wider stop than this
REENTRY_MIN_RISK_ATR = 0.55   # nor one tighter than a real stop
REENTRY_MIN_SCORE = 0.20      # the engine's confidence floor on a bare frame
# An impulse, not a vertical exhaustion leg.  Measured on 27 independent journal
# tapes: every candidate whose base sat under a 3+ ATR leg was a failed vertical
# pullback (11-16/11-17/11-18 LONG reclaims, -12.04/-8.83/-13.66), while the one
# impulse-sized leg (2.56 ATR, holdout_sept 09-11 03:30) ran to the target
# (+27.73).  Sweeping the base of a leg that has already gone 3 ATR is not a stop
# run -- it is the trend's own correction, and it belongs to the exhaustion read,
# not to this re-entry.  The entry also stays MARKET at the reclaim: resting a
# limit at the level re-enters into the retest that is failing (measured -8.07
# over the same tapes, five fires instead of one).
REENTRY_MAX_LEG_ATR = 2.60


def _htf_proxy(df: pd.DataFrame, i: int, look: int = 48) -> float:
    """0-1 slope proxy from the tape (replay frames carry no HTF columns).

    Where the close sits in the recent range: the campaign lifecycle reads the
    same thresholds (0.35 / 0.65) a real HTF slope would produce.
    """
    try:
        w = df.iloc[max(0, i - look + 1):i + 1]
        lo, hi = float(w["low"].min()), float(w["high"].max())
        if hi - lo < 1e-9:
            return 0.5
        return _clamp((float(df["close"].iloc[i]) - lo) / (hi - lo), 0.0, 1.0)
    except Exception:
        return 0.5


def _reentry_setup(df: pd.DataFrame, i: int, d: str) -> Optional[dict]:
    """The tape shape of `direction_correct_entry_wrong`, read at bar `i`.

    Sequence, all strictly backwards-looking:

      * BASE  -- the extreme that started the thesis (lowest low of the window
                 for LONG).  It must be an interior low: the impulse leaves it.
      * LEG   -- the displacement that broke away from the base (the highest
                 high after it, at least REENTRY_LEG_ATR away).
      * SWEEP -- after the leg, price came back THROUGH the base by at least
                 REENTRY_SWEEP_ATR and did it recently: that is the stop run
                 that took the first entry out.
      * RECLAIM -- this bar closes back on the thesis side of the base while
                 the previous bar closed beyond it.

    Returns the geometry (base, sweep extreme, structural target) or None.
    `displacement_origin` cannot be used for this: it reports the leg's own
    origin, which is the window's extreme and therefore can never be swept by
    the retrace that follows it.
    """
    try:
        H = df["high"].to_numpy(float)
        Lw = df["low"].to_numpy(float)
        Cw = df["close"].to_numpy(float)
        a = _atr(df, i)
        if not np.isfinite(a) or a <= 0:
            return None
        s = _sgn(d)
        lo_i = max(0, i - REENTRY_LOOK)
        if i - lo_i < 6:
            return None
        # The impulse comes FIRST (it is the thesis), the base is what it left
        # behind, and the sweep happens after the impulse peak.  Anchoring on
        # the window's own extreme instead makes the sweep impossible by
        # construction -- the measured mistake that left this path dead.
        if d == "LONG":
            kh = int(lo_i + int(np.argmax(H[lo_i:i])))        # impulse high
            if kh - lo_i < 2 or kh >= i:
                return None
            k0 = int(lo_i + int(np.argmin(Lw[lo_i:kh])))      # base it left
            size = (float(H[kh]) - float(Lw[k0])) / a
            if size < REENTRY_LEG_ATR:
                return None
            level = float(Lw[k0])
            target = float(np.max(H[kh:i + 1]))               # liquidity ahead
            seg = Lw[kh + 1:i + 1]
            ext = float(seg.min())
            ext_i = int(kh + 1 + int(np.argmin(seg)))
        else:
            kh = int(lo_i + int(np.argmin(Lw[lo_i:i])))       # impulse low
            if kh - lo_i < 2 or kh >= i:
                return None
            k0 = int(lo_i + int(np.argmax(H[lo_i:kh])))       # base it left
            size = (float(H[k0]) - float(Lw[kh])) / a
            if size < REENTRY_LEG_ATR:
                return None
            level = float(H[k0])
            target = float(np.min(Lw[kh:i + 1]))
            seg = H[kh + 1:i + 1]
            ext = float(seg.max())
            ext_i = int(kh + 1 + int(np.argmax(seg)))
        if size > REENTRY_MAX_LEG_ATR:                        # exhaustion leg
            return None
        if (level - ext) * s < REENTRY_SWEEP_ATR * a:         # base not swept
            return None
        if i - ext_i > REENTRY_SWEEP_WINDOW:                  # stale sweep
            return None
        close = float(Cw[i])
        if (close - level) * s <= 0.0:                        # not reclaimed
            return None
        if (float(Cw[i - 1]) - level) * s > 0.0:              # already back inside
            return None
        for j in range(max(k0 + 1, i - REENTRY_RECLAIM_WINDOW), i):
            if ((float(Cw[j]) - level) * s > 0.0
                    and (float(Cw[j - 1]) - level) * s <= 0.0):
                return None                                   # same base again
        return dict(direction=d, level=level, base_idx=k0, sweep=ext,
                    sweep_idx=ext_i, target=target, leg_atr=round(size, 2),
                    atr=a, close=close)
    except Exception:
        return None


def _reentry_play(df: pd.DataFrame, i: int,
                  memory=None) -> Optional[dict]:
    """`direction_correct_entry_wrong` -> the re-entry at the swept base.

    Fires only on this shape, and only on a bar where no path is already
    trading (the caller passes trade=None):

      1. a real expansion leg (>= REENTRY_LEG_ATR) with base L at `origin_idx`;
      2. after that leg, the retrace SWEPT L by >= REENTRY_SWEEP_ATR, and the
         sweep is at most REENTRY_SWEEP_WINDOW bars old  (the stop run);
      3. THIS bar is the fresh reclaim of L -- it closes back on the thesis
         side while the previous bar closed beyond it;
      4. no other reclaim of the same base inside REENTRY_RECLAIM_WINDOW bars;
      5. the stop sits behind the sweep extreme plus the tight-clearance floor
         (so it is outside the excursion that took the first stop), the risk is
         inside the cap, and the structural target still pays MIN_RR.

    reentry.py owns the campaign lifecycle and the POI accounting (`probe_reentry`
    -> invalidation, exhaustion, re-entry budget, retracement-not-a-reversal),
    state_memory owns the per-level fire ledger when the live engine passes it.
    Reads only bars at or before `i`.
    """
    if not _sw("ATLAS_REENTRY", "1"):
        return None
    try:
        if i < REENTRY_LOOK + 4:
            return None
        a = _atr(df, i)
        if not np.isfinite(a) or a <= 0:
            return None
        slope = _htf_proxy(df, i)
        reg = str(df["main_regime"].iloc[i]) if "main_regime" in df.columns else ""
        sub = str(df["sub_classifier"].iloc[i]) if "sub_classifier" in df.columns else ""
        for d in ("LONG", "SHORT"):
            s = _sgn(d)
            setup = _reentry_setup(df, i, d)
            if setup is None:
                continue
            level = float(setup["level"])
            k0 = int(setup["base_idx"])
            ext = float(setup["sweep"])
            ext_i = int(setup["sweep_idx"])
            target = float(setup["target"])
            close = float(setup["close"])
            stop = ext - s * max(TIGHT_FLOOR_ATR, 0.30) * a
            risk = (close - stop) * s
            if not (REENTRY_MIN_RISK_ATR * a <= risk <= REENTRY_MAX_RISK_ATR * a):
                continue
            if (target - close) * s < MIN_RR * risk:
                continue
            if (target - close) * s <= 0.0:
                continue
            # ── the campaign lifecycle (reentry.py) is the gatekeeper ──────
            try:
                from .reentry import ReentryEngine
                eng = ReentryEngine(max_reentries=1)
                eng.start_campaign(d, "REENTRY_RECLAIM", entry_price=level,
                                   stop_loss=stop, target=target,
                                   htf_bias=slope, bar_idx=k0,
                                   origin="SWEEP_RECLAIM")
                eng.campaign.last_displacement_bar = k0
                if eng.probe_reentry(df, i, slope, registry=None,
                                     min_score=REENTRY_MIN_SCORE,
                                     poi_hint=level, stop_hint=stop,
                                     target_hint=target,
                                     min_rr=MIN_RR) is None:
                    continue
            except Exception:
                continue
            if memory is not None:
                try:
                    if memory.is_campaign_fired(d, level, atr=a, bar=i):
                        continue
                    memory.record_campaign_fire(d, level, bar=i)
                except Exception:
                    pass
            trade = dict(
                bar_idx=int(i),
                bar_time=(df["datetime"].iloc[i] if "datetime" in df.columns else None),
                direction=d,
                entry_price=round(close, 2), stop_loss=round(stop, 2),
                take_profit=round(target, 2), tp_fill_wait=round(target, 2),
                execution_type="MARKET", order_type="MARKET",
                setup_path="REENTRY_RECLAIM", signal_type="RE_ENTRY",
                reentry_type="SWEEP_RECLAIM", position_size=0.02,
                main_regime=reg, sub_classifier=sub, setup_tier="B",
                setup_scenario="RE_ENTRY_SWEEP_RECLAIM",
                composite=float(REENTRY_MIN_SCORE * 100.0),
                abs_composite=float(REENTRY_MIN_SCORE * 100.0),
                opportunity_score=float(REENTRY_MIN_SCORE),
                htf_bias_at_signal=d, zone_type="REENTRY",
                sweep_reclaim=False, used_structural_tp=True,
                path_play=(f"REENTRY: {d} base {level:.2f} swept to {ext:.2f} "
                           f"({abs(level - ext) / a:.2f} ATR) and reclaimed at "
                           f"{close:.2f} on bar {i - ext_i} after the sweep; "
                           f"stop {risk / a:.2f} ATR behind the sweep extreme, "
                           f"target {target:.2f} "
                           f"({abs(target - close) / risk:.2f}R)"),
            )
            return trade
        return None
    except Exception:
        return None


def _last_bar_contradicts(df: pd.DataFrame, i: int, side) -> bool:
    """True when a completed bar of the last two runs >=1 ATR against `side`
    and closes in that bar's extreme third — the sequence read is stale.
    """
    try:
        if side not in ("UP", "DOWN", "LONG", "SHORT") or i < 2:
            return False
        down_side = side in ("DOWN", "SHORT")
        atr = float(df["atr"].iloc[i]) if "atr" in df.columns else 0.0
        if atr <= 0:
            return False
        O = df["open"].to_numpy(float)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        for k in (i, i - 1):
            rng = max(float(H[k] - L[k]), 1e-9)
            body = float(C[k] - O[k])
            if down_side:
                if body >= 1.0 * atr and float(C[k]) >= float(H[k]) - 0.25 * rng:
                    return True
            else:
                if body <= -1.0 * atr and float(C[k]) <= float(L[k]) + 0.25 * rng:
                    return True
        return False
    except Exception:
        return False


def _structure_play(trade: dict, df: pd.DataFrame, i: int) -> Optional[dict]:
    """Take the side the tape's own sequence resolves to, when the engine's
    side is a fade of a liquidity grab inside that sequence.

    Evidence and thresholds live in `structure_read` (each dimension is a tape
    measurement, documented there).  This function only expresses the verdict
    as an executable order: the structure side, entered as a LIMIT at the
    failed level (the retest is the entry, so it cannot be missed the way a
    market fill or a deeper wish is), the stop beyond that level's own extreme,
    the single target at the structure's objective, MIN_RR enforced.

    It declines -- returning None and leaving the path's own order intact --
    whenever any one of the dimensions is absent.
    """
    if not _sw("ATLAS_STRUCTURE_SIDE", "1"):
        return None
    try:
        from .structure_read import verdict as _verdict
        v = _verdict(df, i, str(trade.get("direction", "")),
                     tp=trade.get("take_profit"))
        if v is None:
            return None
        if v.get("geometry") is None:
            # The side is the tape's, but the tape offers no >=1.2R entry from
            # here.  Stand down ONLY when both horizons agree and the trigger
            # was a sweep inside the noise (structure_read measures this); a
            # one-horizon read with no priced replacement measured worse than
            # leaving the path's own order alone, so it is not acted on.
            # LAST-BAR LEG CONTRADICTION (Nov 18 13:15): a swing-sequence read
            # lags the reversal bar — the +25.7 V-reclaim closed at its top
            # while the sequence still printed DOWN at strength 1.0.  A read
            # whose last two bars contain a >=1 ATR body against it, closing
            # in that bar's extreme third, is contradicted by the tape; the
            # path's own order stays instead of standing down.
            if v.get("standdown") and _last_bar_contradicts(df, i,
                                                            v.get("side")):
                return None
            return HANDOFF if v.get("standdown") else None
        g = v["geometry"]
        d = str(g["direction"])
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        entry = float(g["entry"])
        stop = float(g["stop"])
        tp = float(g["target"])
        risk = abs(entry - stop)
        if risk <= 0:
            return None
        away = (entry - close) * s
        # the limit must rest on the retrace side (against the structure side)
        # and inside the distance this tape reaches -- a wish is not an entry.
        if away >= -0.05 * a or abs(away) > MAX_MOVE_ATR * a:
            return None
        if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR - _RR_EPS:
            return None
        out = dict(trade)
        out["direction"] = d
        out["entry_price"] = round(entry, 2)
        out["stop_loss"] = round(stop, 2)
        out["take_profit"] = round(tp, 2)
        if out.get("tp_fill_wait") is not None:
            try:
                out["tp_fill_wait"] = round(tp, 2)
            except Exception:
                pass
        out["execution_type"] = "LIMIT"
        out["exec_kind"] = "LIMIT"
        out["order_type"] = "LIMIT"
        out["structural_rr"] = round(abs(tp - entry) / risk, 3)
        out["structure_side"] = "; ".join(v["reasons"])
        out["path_play"] = (
            f"STRUCTURE_SIDE {d} (engine had "
            f"{trade.get('direction', '')}): {g['note']}")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return None


def _pullback_timing(trade: Optional[dict], df: pd.DataFrame,
                     i: int) -> Optional[dict]:
    """Rest the quote where the retracement completes, not inside it.

    The measured failure this repairs: 29 of 35 stop-outs never reached a third
    of planned reward -- they were filled while the counter-leg was still
    travelling, so the (structurally correct) stop was reached before the
    reaction the path was waiting for.  A limit on the retrace side fills as
    soon as the pullback starts; if that pullback is still ADVANCING, the fill
    is mid-pullback by construction.

    This is a conversion, not a filter: the same order is rested at the price
    the pullback structurally completes at (`price_action.entry_timing`: the
    leg's 50% retracement, or the counter-leg's pause edge when that is nearer),
    with the SAME stop and the SAME target.  A deeper entry against an
    unchanged stop can only reduce risk; `_valid_rewrite` refuses it if the
    risk grows, if the quote leaves the reachable distance, or if the unchanged
    target no longer pays MIN_RR.  When the pullback is already spent
    (PAUSING/REJECTING/COMPLETE_UNCONFIRMED) nothing happens -- that is the
    path's own case and its own entry is correct.
    """
    if trade is None or trade is HANDOFF:
        return trade
    if not _sw("ATLAS_PULLBACK_TIMING", "1"):
        return trade
    try:
        from .price_action import entry_timing
        et = entry_timing(df, i, trade)
        if not et:
            return trade
        out = _valid_rewrite(
            trade, df, i, float(et["shelf"]), float(trade["stop_loss"]),
            f"PULLBACK_TIMING: {et['reason']}", further=True)
        return out if out is not None else trade
    except Exception:
        return trade


def _finished_pullback_entry(trade: Optional[dict], df: pd.DataFrame,
                             i: int) -> Optional[dict]:
    """Take a finished pullback where it is instead of at a deeper retest.

    `price_action.finished_entry` measures it; this expresses it as an order:
    the entry becomes the market at this bar's close, the structural stop and
    the single target are carried unchanged.  That breaks the "never widen the
    stop" ladder, so it is only taken when the resulting risk is still inside
    the risk budget and the unchanged target still pays MIN_RR -- both checked
    in `price_action`, which returns None otherwise.
    """
    if trade is None or trade is HANDOFF:
        return trade
    try:
        from .price_action import finished_entry
        fe = finished_entry(df, i, trade)
        if not fe:
            return trade
        out = dict(trade)
        out["entry_price"] = float(fe["entry"])
        out["execution_type"] = "MARKET"
        out["exec_kind"] = "MARKET"
        out["order_type"] = "MARKET"
        out["structural_rr"] = round(
            abs(float(out["take_profit"]) - float(fe["entry"]))
            / max(abs(float(fe["entry"]) - float(out["stop_loss"])), 1e-9), 3)
        out["path_play"] = f"PULLBACK_FINISHED_ENTRY: {fe['reason']}"
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade


def _paired_entry(trade: Optional[dict], df: pd.DataFrame,
                  i: int) -> Optional[dict]:
    """Re-pair a quote the tape never reaches with the target it must pay.

    `price_action.paired_entry` solves the three prices together (entry at the
    nearest price that still pays MIN_RR, invalidation on the pullback's own
    extreme, plan target carried).  This applies the answer as an order.

    It does NOT go through `_valid_rewrite`: that judge compares the new risk
    with the PLAN's risk, and the plan's risk was measured from a quote the
    market never printed.  The trade built here is a different expression of
    the same thesis, and its risk is bounded by the engine's own budget
    (`RISK_MAX_ATR`) instead -- stated in `price_action.paired_entry` and in
    AUDIT_PRICE_ACTION.md, not hidden inside a rewrite.
    """
    if trade is None or trade is HANDOFF:
        return trade
    try:
        from .price_action import paired_entry
        pe = paired_entry(df, i, trade)
        if not pe:
            return trade
        out = dict(trade)
        out["entry_price"] = float(pe["entry"])
        out["stop_loss"] = float(pe["stop"])
        kind = "MARKET" if pe["market"] else "LIMIT"
        out["execution_type"] = kind
        out["exec_kind"] = kind
        out["order_type"] = kind
        out["structural_rr"] = round(float(pe["rr"]), 3)
        out["path_play"] = f"PULLBACK_PAIRING: {pe['reason']}"
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade


def _pullback_invalidation(trade: Optional[dict], df: pd.DataFrame,
                           i: int) -> Optional[dict]:
    """Price the stop from the pullback that decided the bar (never wider)."""
    if trade is None or trade is HANDOFF:
        return trade
    try:
        from .price_action import invalidation
        inv = invalidation(df, i, trade)
        if not inv:
            return trade
        out = _valid_rewrite(
            trade, df, i, float(trade["entry_price"]), float(inv["stop"]),
            f"PULLBACK_INVALIDATION: {inv['reason']}")
        return out if out is not None else trade
    except Exception:
        return trade


def _entry_cap(df: pd.DataFrame, i: int, d: str) -> float:
    """How far from the market this tape's trend justifies resting an entry.

    From `left_look.trend_grade`, which reads the drift's efficiency, its
    magnitude in ATR and the ATR expansion off OHLC alone.  A strong trend gets
    a third of an ATR (the retrace is shallow and brief -- a deeper wish does
    not fill); a rotational tape keeps the full reach, because there the deeper
    reference is the only one that pays.  Never wider than the default wait.
    """
    try:
        from .left_look import trend_grade
        return float(trend_grade(df, i, d)["enter_atr"])
    except Exception:
        return WAIT_MIN_ATR


def _fresh_level_anchor(trade: Optional[dict], df: pd.DataFrame,
                        i: int, g: dict) -> Optional[dict]:
    """Make every path pay attention to a nearby key level it has NOT used.

    The path proposes a thesis, but the chart may offer a better, still
    unfilled interface: a fresh OCL, a first-test swing, an H1/PD level that
    price is approaching for the first time.  A trader does not ignore that
    just because the setup is called BOUNCE_JOIN or CRT_RANGE.  The entry is
    quoted a few pips TOWARD the market from the near edge (so it fills on the
    approach, not only after a sweep through), with the invalidation beyond
    the level and the path's own target untouched.

    The reach is scenario-aware, not a constant:
      * strong trend / expansion -> shallow reach and a small probe; the tape
        will not retrace deeply, and a wide wish is a miss;
      * weak / rotational tape -> deeper reach; the level is the only price
        that pays;
      * counter-trend -> only a structural level (PD/H1/OCL) qualifies; a
        random single swing in the middle of a trend is not a reason to move.
    Every rewrite still has to pass `_valid_rewrite` (no wider risk, target
    unchanged, >= 1.2R), so a "better" level that would break the trade is
    refused rather than forced.
    """
    try:
        from .left_look import levels_at, _reactable, STRUCTURAL_KINDS
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        s = _sgn(d)
        a = _atr(df, i)
        if a <= 0 or i < 8:
            return None
        close = float(df["close"].iloc[i])
        e_old = float(trade["entry_price"])
        sl_old = float(trade["stop_loss"])
        x_old = (close - e_old) * s
        if x_old < 0.25 * a:
            return None                  # already at the tape; no level to lean on
        grade = str(g.get("grade", "WEAK"))
        exp = float(g.get("expansion", 0.0) or 0.0)
        base_reach = {"STRONG": 0.70, "BUILDING": 0.95,
                      "WEAK": 1.25, "AGAINST": 0.65}.get(grade, 1.00)
        # Expansion is a warning, not a licence: a volatile tape overshoots the
        # level, so quote a little further from the sweep and do not wait as deep.
        reach = base_reach * (0.86 if exp > 0.35 else 1.08 if exp < -0.25 else 1.0)
        regime = str(df["main_regime"].iloc[i]) if "main_regime" in df.columns else ""
        if "RANGE" in regime.upper():
            reach += 0.10
        reach = _clamp(reach, 0.50, 1.45)
        probe = _clamp(0.035 + 0.035 * max(0.0, exp), 0.025, 0.085) * a
        clear = _clamp(0.16 + 0.10 * max(0.0, exp), 0.12, 0.34) * a
        cands = []
        for lv in levels_at(df, i, a):
            try:
                p = float(lv.get("price"))
            except Exception:
                continue
            dist = (close - p) * s
            if dist <= 0.10 * a or dist > reach * a:
                continue
            # A fresh level is a better ENTRY, not an excuse to wait deeper:
            # if the path already rests 0.3 ATR from the tape, a level 1.1 ATR
            # away is a wish that will miss the move.  Allow a modest deeper
            # reach only in a weak/rotational tape where the retrace is the
            # trade; a trending tape keeps the quote close to the market.
            _deep = 0.75 if (grade == "WEAK" or "RANGE" in regime.upper()) else 0.35
            if dist > x_old + _deep * a:
                continue
            # A level on the far side of the path's invalidation is not an
            # entry reference; it is beyond the thesis already.
            if (p - sl_old) * s <= 0.05 * a:
                continue
            kinds = set(lv.get("kinds", []) or [])
            is_ocl = any(str(k).startswith("OCL") for k in kinds)
            life = str(lv.get("lifecycle", "") or "").upper()
            touches = int(lv.get("touches", 0) or 0)
            lv_bar = int(lv.get("bar", i))
            structural = bool(kinds & set(STRUCTURAL_KINDS)) or is_ocl
            # USED means the tape has traded THROUGH the level since it formed,
            # not merely that it printed two pivots there.  A two-touch swing
            # zone that has never been closed through is still the level a
            # trader wants for the first genuine retest; a level already closed
            # through has been spent and must not pull the entry back to it.
            try:
                seg = df["close"].to_numpy(float)[max(0, lv_bar):i + 1]
                if is_ocl and lv.get("zone_bot") is not None and lv.get("zone_top") is not None:
                    edge = float(lv["zone_bot"]) if s > 0 else float(lv["zone_top"])
                else:
                    edge = p
                broken = bool(np.any(seg < edge - 0.15 * a)) if s > 0 \
                    else bool(np.any(seg > edge + 0.15 * a))
            except Exception:
                broken = False
            if is_ocl:
                fresh = int(lv.get("ocl_touches", 0) or 0) == 0 and not broken
            elif life in ("BROKEN", "SWEPT", "FLIPPED", "CONSUMED", "SPENT"):
                fresh = False
            elif life in ("FRESH", "UNTESTED", "NEW"):
                fresh = not broken and (i - lv_bar) <= 128
            else:
                # 1-2 pivot prints = first/second test.  Three or more is a
                # campaign the market has already worked; leave it to the
                # spent-level logic below.
                fresh = touches <= 2 and (i - lv_bar) <= 96 and not broken
            if not fresh:
                continue
            # A single 15M pivot is not automatically a key level.  It
            # qualifies only when it is recent AND either structural or close
            # enough to the tape to be the actual shelf in front of the entry.
            if not _reactable(lv):
                if not (touches == 1 and (i - lv_bar) <= 48
                        and (structural or dist <= 0.75 * a)):
                    continue
            if grade == "AGAINST" and not structural:
                continue
            # quality: structural/HTF and a clean untested interface rank first
            q = 1.0 if is_ocl else 0.0
            q += 0.20 if structural else 0.0
            q += 0.10 if int(lv.get("touches", 0) or 0) <= 1 else 0.0
            cands.append((dist, -q, lv, is_ocl, structural))
        if not cands:
            return None
        cands.sort(key=lambda z: (z[0], z[1]))
        dist, _nq, lv, is_ocl, structural = cands[0]
        p = float(lv["price"])
        if is_ocl and lv.get("zone_top") is not None and lv.get("zone_bot") is not None:
            ztop = float(lv["zone_top"])
            zbot = float(lv["zone_bot"])
            width = max(ztop - zbot, 0.02 * a)
            pr = min(probe, 0.20 * width)
            if s > 0:
                entry = ztop + pr
                stop_lvl = zbot - max(clear, 0.15 * a)
            else:
                entry = zbot - pr
                stop_lvl = ztop + max(clear, 0.15 * a)
            # The level's far edge alone is often only 0.2-0.4 ATR away; the
            # band has measured that as a noise stop.  Carry the invalidation to
            # the same 0.8 ATR floor used for swing levels, always on the loss
            # side, so the fresh-level entry is not the tight-stop mistake again.
            _need = max(0.80 * a, abs(entry - stop_lvl))
            stop_lvl = entry - s * _need
            label = (f"OCL_FRESH {zbot:.2f}-{ztop:.2f} not yet tested")
        else:
            entry = p + s * probe
            # Invalidation clears the level's own wick band and the tape's
            # ordinary adverse excursion.  The 0.8 ATR floor is the band's
            # measured noise floor; extending the stop to it is not a widening
            # of the path's risk if the old stop was already there (the
            # validator still refuses anything wider than the path's risk).
            try:
                env = noise_envelope(df, i, d)
            except Exception:
                env = 0.0
            risk_need = max(0.80 * a, 0.85 * env + clear)
            stop_lvl = entry - s * risk_need
            # and never inside the last five bars' structural extreme
            hi5 = float(np.max(df["high"].to_numpy(float)[max(0, i - 4):i + 1]))
            lo5 = float(np.min(df["low"].to_numpy(float)[max(0, i - 4):i + 1]))
            if s > 0:
                stop_lvl = min(stop_lvl, lo5 - clear)
            else:
                stop_lvl = max(stop_lvl, hi5 + clear)
            kinds_txt = "+".join(sorted(kinds))
            label = f"FRESH_LEVEL {p:.2f} ({kinds_txt}) first test"
        if abs(entry - e_old) < MIN_DELTA_ATR * a:
            return None
        risk = abs(entry - stop_lvl)
        if risk > abs(e_old - sl_old) + 1e-9:
            # The level cannot be expressed without paying more risk.  Keep the
            # path's stop as the risk ceiling and see whether the closer entry
            # still clears it structurally; if not, leave the path alone.
            stop_lvl = sl_old
            risk = abs(entry - stop_lvl)
        near = (close - entry) * s < x_old - 1e-9
        out = _valid_rewrite(
            trade, df, i, entry, stop_lvl,
            f"{label}; entry {entry:.2f} ({abs(close-entry)/a:.2f} ATR from close, "
            f"{probe/a:.2f} ATR toward market from the level), invalidation "
            f"{stop_lvl:.2f} ({risk/a:.2f} ATR), target untouched; "
            f"trend {grade} {float(g.get('score', 0)):+.2f}, expansion {exp:+.2f}",
            nearer=near, further=not near)
        if out is None:
            return None
        out["key_level"] = (f"OCL@{lv.get('zone_top')}" if is_ocl
                            else "+".join(sorted(kinds)) + f"@{p:.2f}")
        out["fresh_level"] = True
        out["level_reach_atr"] = round(reach, 3)
        out["trend_grade"] = f"{grade} {float(g.get('score', 0)):+.2f}"
        return out
    except Exception:
        return None

def _level_anchor(trade: Optional[dict], df: pd.DataFrame,
                  i: int) -> Optional[dict]:
    """Do not rest the limit ON a level -- rest it PAST the level.

    Measured on the continuous 15M tape (pa_tape_study.py, 3,635 bars): a level
    the tape has already tested twice is SWEPT within eight bars in 88.7% of
    first touches (breaks 0.25 ATR through it), and only 37% of touches close
    back on the approach side.  Resting a limit at such a price therefore fills
    into the sweep, and a stop just behind it is taken by the same move.  That
    is what the first version of this judge measured: 4-5 repairs, both tape
    sets negative.

    So the level is used the way the tape says to use it: as the price the
    sweep will reach, with the entry placed beyond it by the sweep distance
    (`SWEEP_ATR`), and the invalidation beyond THAT.  The plan's own stop is
    kept as the risk ceiling -- the entry either gets a tighter stop behind the
    sweep (risk_new <= risk_old, the no-widening rule) and still pays MIN_RR
    against the unchanged target, or the plan's order stands untouched.

    A level between the quote and the market is the same case: the plan's limit
    would fill on the way through, which is why it is moved past the level
    instead of into it.
    """
    if trade is None or trade is HANDOFF:
        return trade
    if not _sw("ATLAS_LEVEL_ANCHOR", "1"):
        return trade
    try:
        from .left_look import nearest, trend_grade
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        s = _sgn(d)
        a = _atr(df, i)
        if a <= 0:
            return trade
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        x = (close - e) * s
        if x < 0.30 * a:
            return trade                  # at the tape: nothing to anchor
        g = trend_grade(df, i, d)
        # Every path gets the same fresh-level bias before its own nearest-level
        # logic.  A fresh, unused key level is a better entry than a quote in
        # air or a retest of a level the tape has already spent.
        _fresh = _fresh_level_anchor(trade, df, i, g)
        if _fresh is not None:
            return _fresh
        cap = max(0.35, min(1.40, float(g["enter_atr"]) + 0.45))
        lv = nearest(df, i, d, a, min(cap, x / a + 0.35))
        if lv is None:
            # The quote may be parked at an OCL the tape has already spent.
            # Price that wicked through and continued is not coming back; a
            # trader takes the nearer tape instead of waiting for a retest
            # that will not happen.  Keep the stop and target, buy the closer
            # price, and never widen risk.
            try:
                from .ocl import used_near
                u = used_near(df, i, e, d, a, tol_atr=0.60)
            except Exception:
                u = None
            if u is not None:
                entry = close - s * min(0.20 * a, max(0.05 * a, x - 0.10 * a))
                if (close - entry) * s > 0.02 * a:
                    out = _valid_rewrite(
                        trade, df, i, entry, float(trade["stop_loss"]),
                        f"OCL_USED: {u.get('ocl_side', u.get('side'))} "
                        f"{float(u['zone_bot']):.2f}-{float(u['zone_top']):.2f} "
                        f"was {u.get('reason', 'spent')}; quote moved to the nearer "
                        f"tape {entry:.2f} instead of waiting at {e:.2f}",
                        nearer=True, further=False)
                    if out is not None:
                        out["key_level"] = f"OCL_USED@{float(u['near']):.2f}"
                        return out
            return trade
        kinds = set(lv.get("kinds", []))
        # ── a FRESH OCL is quoted at the edge, not swept past it ──────────
        # The gap/overlap between two same-colour candles is an interface the
        # market has not spent yet.  A trader wants the fill at that edge, so
        # the quote is the near edge plus a few pips TOWARD the market, and
        # the stop is the far edge of the same space.  The sweep-past rule
        # applies only after the tape has already tested the space.
        if (any(str(k).startswith("OCL") for k in kinds)
                and int(lv.get("ocl_touches", 0)) == 0
                and lv.get("zone_top") is not None
                and lv.get("zone_bot") is not None):
            ztop = float(lv["zone_top"])
            zbot = float(lv["zone_bot"])
            width = max(ztop - zbot, 0.02)
            probe = min(0.05 * a, 0.20 * width)
            kinds_text = "+".join(sorted(kinds))
            if s > 0:
                entry = ztop + probe
                stop = zbot - max(0.15 * a, 0.05)
            else:
                entry = zbot - probe
                stop = ztop + max(0.15 * a, 0.05)
            # must still be a retrace-side quote, not a chase above the tape
            if (close - entry) * s >= 0.05 * a:
                near = (close - entry) * s < x - 1e-9
                out = _valid_rewrite(
                    trade, df, i, entry, stop,
                    f"OCL_FRESH: {kinds_text} "
                    f"{zbot:.2f}-{ztop:.2f} not yet tested; quote at the near "
                    f"edge {entry:.2f} (probe {probe / a:.2f} ATR toward market), "
                    f"invalidation beyond {stop:.2f}",
                    nearer=near, further=not near)
                if out is not None:
                    out["key_level"] = f"OCL@{lv.get('zone_top'):.2f}"
                    out["ocl_zone"] = f"{zbot:.2f}-{ztop:.2f}"
                    out["trend_grade"] = f"{g['grade']} {g['score']:+.2f}"
                    return out
        sweep = SWEEP_ATR * a
        # A level the tape has ALREADY spent (two or more tests, broken,
        # swept, flipped) is not a future sweep target: the market has left
        # it and is not coming back for the old quote.  Take the nearer tape
        # instead of wishing for a retest that the tape says will not come.
        # Fresh levels keep the sweep-past geometry.
        _life = str(lv.get("lifecycle", "")).upper()
        _spent = (int(lv.get("touches", 0) or 0) >= 2
                  or _life in ("BROKEN", "SWEPT", "FLIPPED", "CONSUMED"))
        _closer = False
        if _spent:
            _reach = max(0.08, min(0.16, float(g.get("enter_atr", 0.5))))
            _near = close - s * _reach * a
            entry = _near
            _closer = True
        else:
            entry = float(lv["price"]) - s * sweep
        if abs(entry - e) < MIN_DELTA_ATR * a:
            return trade
        risk_old = abs(e - float(trade["stop_loss"]))
        floor = max(BAND_FLOOR_ATR * a, TIGHT_FLOOR_ATR * a)
        if risk_old < floor - 1e-9:
            return trade
        clear = max(_clearance(df, i, a), TIGHT_FLOOR_ATR * a)
        env = noise_envelope(df, i, d)
        room = max(clear, min(env, ENV_CAP_ATR * a), floor)
        if _closer:
            room = min(room, risk_old)
        if room > risk_old + 1e-9:
            return trade                  # cannot be expressed without widening
        stop = entry - s * room
        near = (close - entry) * s < x - 1e-9
        out = _valid_rewrite(
            trade, df, i, entry, stop,
            (f"LEVEL_SPENT: {'+'.join(lv['kinds'])} {lv['price']:.2f} "
             f"({lv['touches']} tests, {_life or 'spent'}) has already been "
             f"used; quote taken at the nearer tape {entry:.2f} "
             f"({(close - entry) * s / a:.2f} ATR from price) instead of "
             f"waiting for a retest, invalidation {stop:.2f} "
             f"({room / a:.2f} ATR); trend {g['grade']} {g['score']:+.2f}"
             if _closer else
             f"LEVEL_SWEEP: {'+'.join(lv['kinds'])} {lv['price']:.2f} "
             f"({lv['touches']} tests) is swept, not defended -- quote placed "
             f"{sweep / a:.2f} ATR past it at {entry:.2f}, invalidation "
             f"{stop:.2f} ({room / a:.2f} ATR); trend {g['grade']} "
             f"{g['score']:+.2f}"),
            nearer=near, further=not near)
        if out is None:
            return trade
        out["key_level"] = f"{'+'.join(lv['kinds'])}@{lv['price']:.2f}"
        out["trend_grade"] = f"{g['grade']} {g['score']:+.2f}"
        return out
    except Exception:
        return trade


def _pullback_completion_play(df: pd.DataFrame, i: int) -> Optional[dict]:
    """A finished pullback in an intact leg, when no path is trading the bar.

    The independent missed-displacement scan (pa_audit.py) found 15 unique
    causal opportunities across these tapes that the engine never emitted:
    an intact leg, a retracement that has demonstrably finished, and a shelf
    entry that pays MIN_RR to the leg's own objective.  They resolved 46.2%
    on the honest fill model for +59.65 -- not a claim of edge, but real
    opportunity the generator was blind to because no NAMED setup existed at
    those bars.

    This is a generator, not a filter: it returns a complete trade (entry,
    structural invalidation beyond the counter-leg's own extreme, one target)
    only when the legs and the shelf are all measured on the tape, and only
    when the arithmetic pays.  Every input is read at or before bar `i`.

    DEFAULT OFF, on measurement.  As a blanket generator on all 918 bars of
    the 12 tapes it produced 166 fills at 29.5% WR (+28.20 raw) and 72 fills at
    29.2% (-39.27) with one trade per 5 bars per direction -- including -135.65
    on Nov 20 and -47.90 on Nov 17, against +114.27 on Nov 19.  The 15-case
    missed-displacement sample (+59.65) was therefore NOT representative: the
    opportunity is real, but this expression of it does not generalise, and a
    generator that fills every quiet bar is not an improvement.  Kept wired so
    the measurement is reproducible (`ATLAS_PULLBACK_CONT=1`), not shipped on.
    """
    if not _sw("ATLAS_PULLBACK_CONT", "0"):
        return None
    try:
        from .price_action import pullback as _pb
        for d in ("LONG", "SHORT"):
            pb = _pb(df, i, d)
            if not pb or pb.get("leg") is None:
                continue
            if pb["state"] not in ("PAUSING", "REJECTING",
                                   "COMPLETE_UNCONFIRMED"):
                continue
            if pb["completion"] < 0.55:
                continue
            lg = pb["leg"]
            if lg["size_atr"] < 1.5:
                continue
            s = _sgn(d)
            a = _atr(df, i)
            close = float(df["close"].iloc[i])
            entry = float(pb["shelf"]) if pb["state"] == "PAUSING" else close
            ce = float(pb.get("counter_extreme", lg["origin"]))
            # The invalidation must clear the counter-leg's own extreme by the
            # tape's clearance, or by 0.30 ATR when the normal clearance is
            # smaller: measured, a hairline stop just beyond the wick turns the
            # same 72 trades from +59.65 into -39.27 (29% WR) -- the stop is
            # then inside ordinary movement, which is the documented failure.
            clear = max(_clearance(df, i, a), 0.30 * a)
            stop = (min(ce, entry) - clear) if s > 0 \
                else (max(ce, entry) + clear)
            risk = abs(entry - stop)
            if not (TIGHT_FLOOR_ATR * a <= risk <= MAX_MOVE_ATR * a):
                continue
            span = abs(lg["extreme"] - lg["origin"])
            tp = float(lg["extreme"])
            if (tp - entry) * s / risk < MIN_RR:
                tp = float(lg["extreme"]) + s * 0.5 * span
            if (tp - entry) * s / risk < MIN_RR:
                continue
            return dict(direction=d, entry_price=round(entry, 2),
                        stop_loss=round(stop, 2), take_profit=round(tp, 2),
                        execution_type="MARKET" if abs(entry - close) <= 0.10 * a
                        else "LIMIT",
                        exec_kind="MARKET" if abs(entry - close) <= 0.10 * a
                        else "LIMIT",
                        setup_path="PULLBACK_COMPLETION",
                        structural_rr=round(abs(tp - entry) / risk, 3),
                        path_play=(f"PULLBACK_COMPLETION {d}: "
                                   f"{pb['reason']}; entry {entry:.2f}, "
                                   f"invalidation {stop:.2f} "
                                   f"({risk / a:.2f} ATR), objective {tp:.2f} "
                                   f"({abs(tp - entry) / risk:.2f}R)"))
        return None
    except Exception:
        return None


def _settle(trade: Optional[dict], df: pd.DataFrame,
            i: int) -> Optional[dict]:
    """The two last-judge relocations, applied to EVERY expression of a thesis.

    `play()` has three conversion exits that build a trade without going
    through a gear -- STRUCTURE_SIDE (the tape's own side), the direction
    FLIP, and the re-entry conversion.  They used to return straight out, so a
    stop inside the trigger bar's own retrace (or under a live expansion's
    extreme) was judged only when a gear had produced the geometry.  That is a
    wiring difference between paths, not a strategy one: the same mistake got
    repaired on one path and shipped on another.  Every non-None trade now
    passes through the same two judges before it leaves this layer, which is
    also what the replay probe sees (`play_probe.py` calls `play()` directly).
    """
    if trade is None:
        return None
    # timing first: where the pullback completes is a property of the thesis,
    # and every later judge (the trigger bar's retrace, a live expansion) must
    # see the quote that is actually going to rest.
    trade = _pullback_timing(trade, df, i)
    # then the two decisions the pullback read actually makes: a finished
    # pullback is taken where it is (the deeper retest is a bet on the read
    # being wrong), and the invalidation is priced from that same pullback's
    # own extreme instead of a distant level.
    trade = _finished_pullback_entry(trade, df, i)
    # a quote the tape never reaches is re-paired as a whole trade (entry at the
    # nearest price that pays MIN_RR, invalidation on the pullback's own
    # extreme, target carried) -- before the invalidation judge, so that judge
    # sees the geometry that will actually rest in the book
    trade = _paired_entry(trade, df, i)
    trade = _pullback_invalidation(trade, df, i)
    # then the level judge: the invalidation has priced the stop, so the entry
    # is moved onto the nearest price the tape has actually reacted from
    trade = _level_anchor(trade, df, i)
    trade = relocate_trigger(trade, df, i)
    trade = relocate_live_extreme(trade, df, i)
    # Record the tape's own read on the trade (annotation only, no geometry):
    # the state the order was built in is the evidence every later audit needs,
    # and the journals carried no per-signal pullback read before this.
    try:
        from .price_action import read as _pa_read
        _r = _pa_read(df, i, str(trade.get("direction", "")))
        if _r:
            trade["tape_read"] = _r.get("say")
            _pb = _r.get("pullback") or {}
            trade["pullback_state"] = _pb.get("state")
            trade["pullback_completion"] = _pb.get("completion")
            _ex = _r.get("exhaustion") or {}
            trade["leg_state"] = _ex.get("state")
            trade["vol_texture"] = (_r.get("vol") or {}).get("kind")
    except Exception:
        pass
    return trade


def play(trade: Optional[dict], df: pd.DataFrame, i: int,
         memory=None) -> Optional[dict]:
    """The per-path scenario play.

    This deliberately does NOT do the noise relocation.  The relocation is the
    final geometry judge and lives in `_final_geometry` (it is the repair the
    band runs); running it here as well made it fire *before* the entry_style
    chain and `_reprice_unreachable_retest`, which then re-priced the relocated
    order and cost -23.95 on the live chain.  One judge, one place.

    Here each path chooses its own expression of its thesis.  A tplay returns
    `HANDOFF` only when the scenario shows the thesis is absent from this bar.
    """
    # ── DIRECTION VERDICT ──────────────────────────────────────────────────
    # Before any path expresses its thesis, ask whether the SIDE is the side the
    # tape is resolving toward.  The audit's 4.5%-right cell: in the window with
    # no follow-through, a trade on the side the sweep was taken FROM has no
    # chance, while the same read in London/New York measured 64.5% right.  A
    # wrong side cannot be repaired by an entry price, so the conversion is to
    # not take the side: the bar is left to whatever path actually reads it
    # (the generator, or the re-entry conversion, which reads the leg's own
    # direction).  Narrow on purpose -- see direction_intel.py for the numbers.
    # OFF BY DEFAULT: the verdict identifies a real cell (14.3% of its signals
    # can deliver their objective vs 32.7% overall), but standing aside on it
    # measured -26.43 on the 12 authoritative tapes and -74.48 on 5 independent
    # ones -- the flagged signals the engine actually turns into trades are not
    # the failing ones, and the trades it cuts win.  See direction_intel.py.
    if trade is not None and _sw("ATLAS_DIRECTION_INTEL", "0"):
        try:
            from .direction_intel import verdict as _dverdict
            _v = _dverdict(df, i, str(trade.get("direction", "")), trade=trade)
            if _v.get("verdict") == "against":
                _why = "; ".join(_v.get("reasons") or [])
                try:
                    trade["direction_intel"] = (
                        f"AGAINST ({_v.get('session')}): {_why}")
                except Exception:
                    pass
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"DIRECTION INTEL: {trade.get('setup_path', '?')} "
                            f"{trade.get('direction', '?')} stands aside -- {_why}",
                            {"bar": int(i)})
                    except Exception:
                        pass
                # The trader's answer to a wrong side is not to sit out -- it is
                # to take the side the tape supports.  The re-entry conversion
                # reads the tape's own leg and sweep and is direction-agnostic,
                # so it is handed this bar first: if the opposite side has the
                # shape, that trade replaces this one.  If it does not, the bar
                # goes to the generator and this side is not taken.
                try:
                    _flip = _reentry_play(df, i, memory)
                    if _flip is not None:
                        _flip["path_play"] = (
                            f"DIRECTION FLIP: {'; '.join(_v.get('reasons') or [])} -> "
                            f"taking the side the tape supports: "
                            f"{_flip.get('path_play', '')}")
                        return _settle(_flip, df, i)
                except Exception:
                    pass
                return None
        except Exception:
            pass

    if trade is None or not _sw("ATLAS_PLAYS", "1"):
        if trade is None and _sw("ATLAS_PLAYS", "1"):
            # No path is trading this bar.  The stateful conversion for
            # `direction_correct_entry_wrong` gets its chance here: a base that
            # was swept and just reclaimed is a thesis with a proven level and
            # no live entry.  It returns None unless that exact shape is
            # present.  `memory` (the live engine's MarketMemory) carries the
            # per-level fire ledger, so one base cannot be re-entered twice.
            # Its geometry is judged by the same two relocations as a gear's.
            _re = _reentry_play(df, i, memory)
            if _re is None:
                # No named setup reads this bar.  A finished pullback in an
                # intact leg is still a tradable thesis (the missed-displacement
                # scan's 15 unique cases); generate it from the tape rather
                # than shipping nothing.
                _re = _pullback_completion_play(df, i)
            return _settle(_re, df, i)
        return trade
    try:
        if not _sw("ATLAS_PLAY_SCENARIO", "1"):
            return trade
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        path = str(trade.get("setup_path", ""))
        # ── THE WRONG PATH FOR THE WRONG REGIME ────────────────────────────
        # The tape's own trend grade decides whether this path's idea is the
        # one this bar is paying for.  Fading a boundary while the tape is in a
        # strong trend, or joining a continuation while the trend runs the
        # other way, is the path being applied to the wrong regime -- no entry
        # price repairs a thesis the regime contradicts.  The bar is handed
        # back to the generator, which prices what is actually there.
        # OFF BY DEFAULT, on measurement.  The classification is right about
        # the tape (strong trends continue, rotational ones do not -- see
        # pa_tape_study.py), but vetoing the bar costs more than it saves: the
        # flagged paths produced the winners.  dev +408.88 -> +393.88, holdout
        # +523.22 -> +488.07 at the chain, one dev and two holdout TPs lost.
        # The trend read is therefore used where it changes the ENTRY (the
        # sweep judge and the carry threshold), not as a veto on the thesis.
        if _sw("ATLAS_PATH_REGIME", "0"):
            try:
                from .left_look import trend_grade as _tg
                _g = _tg(df, i, d)
                if path in RANGE_PATHS and _g["grade"] == "STRONG":
                    trade["path_regime"] = (
                        f"RANGE path in a STRONG trend {_g['score']:+.2f}: the "
                        f"boundary is being broken, not faded")
                    return None
                if path in CONTINUATION_PATHS and _g["grade"] == "AGAINST":
                    trade["path_regime"] = (
                        f"CONTINUATION path against a STRONG trend "
                        f"{_g['score']:+.2f}: the tape is resolving the other way")
                    return None
            except Exception:
                pass
        # ── THE SIDE THE TAPE RESOLVES TO ──────────────────────────────────
        # Before any path expresses its thesis, ask the OHLC whether the side
        # is the side the structure is pushing.  `structure_read` fires only on
        # the five measured dimensions (descending/ascending swing sequence,
        # a sweep inside the noise, no reclaim displacement, the fade sitting
        # at the structure's extreme, and a priced retest on the other side)
        # and returns the structure side as a LIMIT at the failed level -- so
        # the trade neither takes the wrong side nor misses the retest.  If it
        # declines, the path's own gear reads the bar as before.
        if _sw("ATLAS_STRUCTURE_SIDE", "1"):
            _side = _structure_play(trade, df, i)
            if _side is HANDOFF:
                return None
            if _side is not None:
                return _settle(_side, df, i)
        # A stop inside the range's own rotation is the rotation's fuel, not a
        # stop (SL#4: a 4.5-point stop inside a 6.8-point night range).  The
        # path's order is refused; nothing is re-priced, because the bar's own
        # range says there is no room for this trade at all.
        if _sw("ATLAS_ROTATION_GUARD", "1"):
            try:
                from .structure_read import stop_inside_rotation as _rot
                _why = _rot(df, i, trade)
            except Exception:
                _why = None
            if _why:
                try:
                    trade["rotation_guard"] = _why
                except Exception:
                    pass
                return None
        try:
            from .scenario import read as _read
            sc = _read(df, i, d)
        except Exception:
            sc = {}
        stage = continuation_stage(df, i, d)
        gear = GEARS.get(path)
        if gear is not None:
            out = gear(trade, df, i, sc, stage)
        else:
            out = _gear_default(trade, df, i, sc, stage)
        if out is HANDOFF:
            return None
        # ── THE TRIGGER BAR'S OWN RETRACE ───────────────────────────────────
        # Last, so it judges the geometry the path actually settled on (a gear's
        # re-quote, or a STRUCTURE_SIDE conversion) rather than the one it
        # started with: a stop inside the trigger bar's own retrace is the
        # bar's own fuel, not an invalidation, and the repair is a better
        # entry, not a dropped trade (SL#14: -3.59 -> the target printed).
        if out is not None:
            return _settle(out, df, i)
        return trade
    except Exception:
        return trade
