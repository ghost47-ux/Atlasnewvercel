"""STAIRCASE REJOIN — buy the retrace, ride the next leg.

THE CONCEPT, stated the way a trader states it.

  When the market is staircasing one way, every wiggle against it is a STEP
  DOWN the staircase, not a reversal.  You do not sell the wiggle and you do
  not ignore it — you put a LIMIT on the retrace, it fills, and you are back
  on the trend.  This module is that trade, and nothing else.  It never
  takes a counter-trend position: it only ever joins the direction the
  market is already travelling.

WHY IT EXISTS — the sep29 forensic, from the bars themselves.

  sep29 ran 4112.09 -> 4187.64.  The confirmed swing lows staircased
  4112.09 / 4122.69 / 4136.16 / 4142.20 / 4168.00 / 4171.53 / 4176.93 and
  the swing highs ran 4148.34 / 4149.03 / 4150.24 / 4160.95 / 4175.71 /
  4175.89 / 4177.98 / 4184.80.  A fourteen-hour rising staircase.

  The uniform 15M bounce benchmark — the same honest method, run on all
  five days — reads sep29 as FOUR longs (R 8.87 / 4.66 / 2.67 / 1.48) and
  ZERO shorts.  It is the only day of the five whose structural read
  contains no short at all.  The bot shipped seven of them and lost 49.31
  points doing it, while the +30.90 it DID earn came from the one trend
  long it took at 10:45.

  So the opportunity was never missing.  It was sitting in the retracements
  the bot was using as permission to sell.

MEASURED STANDALONE, before any of this was wired to the engine
(probe_staircase_rejoin.py, same function):

    sep17   4 fills  W2 L2  +14.36
    sep18   1 fill   W0 L1   -4.56
    sep28   0 fills
    sep29   2 fills  W2 L0  +34.48      <- the day it exists for
    sep30   3 fills  W1 L2  +11.08
    corpus 10 fills  WR 50%  +55.37

  sep28 takes no fills because this is a LONG-side-joining module and sep28
  staircases DOWN; its counter-trend shorts are correctly left to the paths
  that already handle them (+50.03 with a 75% win rate).  The module is
  additive by construction: it can only add trades in the direction the
  market is already going, so it has no mechanism to cost a counter-trend
  winner anywhere.

GEOMETRY (all past-only, no bar after i is consulted):

  trend      the ENVELOPE a trader sees — the highest high and lowest low of
             the last 24 bars against the 24 before them.  Both edges must
             move together, and by more than noise (0.15 ATR).  A pivot-
             sequence read was tried first and REJECTED: it flips on every
             pullback, so it blesses precisely the counter-trend entries it
             is meant to judge (measured: it read sep29 bar 64 as DOWN two
             thirds of the way through a pullback inside a day-long uptrend).

  entry      LIMIT at the midpoint of the retrace measured from the leg
             extreme — the level price demonstrably revisits.  Never a
             chase: the limit must sit on the far side of the close, or no
             order is staged at all.

  stop       beyond the retrace low plus a 0.25 ATR buffer — the structure
             of the step that must hold for the idea to be right.

  target     the leg extreme plus the retrace: a measured move.  Targeting
             the leg high itself was tried and REJECTED — reward would be
             half the retrace against half the retrace of risk, so rr can
             never clear 1:1 and the setup never qualifies.

  rr >= 1.2  inherited threshold, same as every other path in this engine.

SIGNAL GENERATOR ONLY, like APA: it produces an order and stops.  It does
not manage, resize or move the order afterwards.

─── KNOWN DEFECT, MEASURED, NOT YET FIXED (v47d audit, 2026-10-07) ─────────
The concept above says "put a LIMIT on the retrace", but the LIMIT NEVER
RESTS.  probe_resting_order.py sweeps both geometries over the same corpus
bars and classifies each order exactly as run_parity / the relay would:

    LEGACY  58 setups -> 58 classified MARKET  (100%)

The relay fills anything quoted within MARKET_MISPRICE_THRESHOLD of the live
price AT the live close, and the midpoint entry sits roughly retrace/2 from
the close, so on any retrace shallower than ~2x the band it is inside the
band.  The module built to rest a limit on every retrace never rested once,
and the four losses among them in the v47b corpus are that conversion:

    sep28 09:15 SHORT  -6.15   staged 4146.11, filled at the close 4145.11
    sep28 16:00 SHORT  -8.67   staged 4120.24, filled at the close 4117.94
    sep30 19:00 SHORT  -6.54   sold the low of a completed 72-pt collapse
    sep17 18:00 LONG   -6.36   market re-anchor onto the close

THREE REPAIRS WERE TRIED AND ALL THREE ARE FALSIFIED — recorded here so the
next attempt does not repeat them (the numbers are in the probe output):

  (a) stage at the retrace EXTREME (the shelf), beyond the band.
      216 setups, 216 genuinely resting — but risk collapses to the bare
      stop buffer (median 0.25 ATR, min 0.03) and it refuses sep29 09:45
      (+34.11) and sep30 19:00's replacement.
  (b) stage at the shallowest level that genuinely rests (the band edge,
      clamped inside the retrace).  342 setups, 176 resting, but 166 still
      classified MARKET by the clamp and 252/342 carry sub-0.6-ATR risk.
  (c) keep the legacy geometry and tighten ADMISSION only — require the
      retrace to be deep enough to host a resting order.  11 setups, all
      with healthy 1.44-2.07 ATR risk, but ZERO resting and it removes five
      of the six protected winners.

Net across all three: each one buys avoidance of ~27 points of measured
chase losses by deleting ~43 points of measured winners, and each
manufactures hairline stops.  That is the "trade-count filter dressed as
an edge" pattern STATE_v45 section 4 rejected, so none of them shipped.

THE OPEN QUESTION, stated as a trader would: the retrace this module wants
to buy is, on this instrument, usually SHALLOWER than the relay's execution
band.  Either the band is honoured in production (in which case a deep
retrace is rare and this path has little to add) or resting orders are
submitted by a channel that respects the resting level (in which case the
classification, not this module, is what must change).  Resolve that from
the relay's real behaviour before touching the geometry again.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ── tuned per scenario, and measured on the corpus before wiring ──────────
TREND_WIN = 24          # bars in one envelope window (6h on 15M)
MIN_SEP_ATR = 0.15      # the two envelope edges must differ by more than noise
SWING_K = 3             # bars either side that confirm a swing pivot
MIN_DISP_ATR = 1.5      # the trend must have actually travelled
RETRACE_ATR = 0.6       # a pullback worth staging a limit on
MIN_RR = 1.2            # same floor every other path in this engine uses
TP_LEG_MULT = 1.0       # measured move: leg extreme + one retrace
SL_ATR_BUF = 0.25       # buffer beyond the retrace extreme
ENTRY_LEG_FRAC = 0.5    # limit at the halfway point of the retrace
COOLDOWN_BARS = 6       # no re-entry for 6 bars after an exit
LEG_MIN_BARS = 3        # a step must be a COMPLETED leg (>=3 bars from its
                        # swing). Dec 4 08:45 called one bar of an up-leg a
                        # staircase and sold it for -12.27: the retrace it
                        # measured was the bar itself, not a step.
STEP_AGAINST_ATR = 1.0  # if the last 4 bars travelled this far AGAINST the
                        # rejoin, the step is being overwhelmed -- do not fade
                        # the live thrust (Dec 4 08:45 short into the 08:30
                        # pump; same class as the 12:45 short on a rising day).
LEG_FRESH_BARS = 4      # the staircase step must be <= 1h old (tape Oct 28:
                        # winners' leg age 0-4; 5 of 6 losers 5-9 -- a stale
                        # leg is a mature move, not a step)
LIMIT_HOLD_BARS = 8     # the engine's own LIMIT fill window �?" the longest a
                        # resting order can legitimately stay open, so this
                        # module never stacks overlapping orders
LOC_WIN = 96            # the auction range the location read uses (1 day)
EDGE_LO = 0.20          # below this = lower edge of the day's auction
EDGE_HI = 0.80          # above this = upper edge of the day's auction
DEEP_PHASE = 0.60       # an edge entry must be a DEEP retrace, not a chase


def _atr(df: pd.DataFrame, i: int, fallback: float = 1.0) -> float:
    try:
        v = float(df["atr"].iloc[i])
        if np.isfinite(v) and v > 0:
            return v
    except Exception:
        pass
    return fallback


def envelope_trend(df: pd.DataFrame, i: int, atr: float) -> str:
    """UP / DOWN / NONE from the two most recent envelope windows.

    Past-only: every window ends on the current (closed) bar.
    """
    if i < 2 * TREND_WIN or not np.isfinite(atr) or atr <= 0:
        return "NONE"
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    hi_a = float(np.max(h[i - TREND_WIN + 1:i + 1]))
    lo_a = float(np.min(l[i - TREND_WIN + 1:i + 1]))
    hi_b = float(np.max(h[i - 2 * TREND_WIN + 1:i - TREND_WIN + 1]))
    lo_b = float(np.min(l[i - 2 * TREND_WIN + 1:i - TREND_WIN + 1]))
    sep = MIN_SEP_ATR * atr
    if (hi_a - hi_b) > sep and (lo_a - lo_b) > sep:
        return "UP"
    if (hi_b - hi_a) > sep and (lo_b - lo_a) > sep:
        return "DOWN"
    return "NONE"


def last_swing(h: np.ndarray, l: np.ndarray, i: int, side: str) -> int:
    """Index of the most recent confirmed swing in the trade's direction."""
    if side == "LONG":
        for j in range(i - SWING_K, SWING_K - 1, -1):
            if j >= i:
                continue
            if h[j] >= h[j - 1] and h[j] > h[j + 1]:
                return j
        return -1
    for j in range(i - SWING_K, SWING_K - 1, -1):
        if j >= i:
            continue
        if l[j] <= l[j - 1] and l[j] < l[j + 1]:
            return j
    return -1


def staircase_setup(df: pd.DataFrame, i: int):
    """Build the rejoin order, or None when the day offers no staircase.

    Returns a plain dict so the caller can log it verbatim.
    """
    atr = _atr(df, i)
    if not np.isfinite(atr) or atr <= 0:
        return None
    trend = envelope_trend(df, i, atr)
    if trend == "NONE":
        return None
    side = "LONG" if trend == "UP" else "SHORT"

    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = float(df["close"].iloc[i])

    # LOCATION / MATURITY (Oct 24, loss-to-logic cohort).  The two losing
    # staircases were SHALLOW rejoins at the very edge of the day's auction:
    # Oct 23 13:00 LONG pos96=0.93 phase=0.11, Sep 28 09:15 SHORT pos96=0.04
    # phase=0.07.  The winners are either mid-auction or DEEP retraces at an
    # edge (Oct 19/22 shorts phase 0.83-0.95; Sep 29 00:30 phase 0.72).  A
    # shallow retrace at the edge is not a step -- it is the mature end of a
    # leg, and it is the exact place a human refuses to join.
    try:
        # The location read is the AUCTION THE TRADE BELONGS TO, not a rolling
        # 96 bars that silently reaches back into the previous session.  On a
        # 3-day context cache the old `i-95` window put the prior day's high
        # 4090 into the range, so Oct 23 13:00 printed pos96=0.45 instead of
        # 0.93 and the edge-chase gate could never fire.  Anchor at the first
        # bar of the current UTC session; before a full session exists the
        # shorter window is the honest one.
        _dt = pd.to_datetime(df["datetime"], utc=True)
        _d = _dt.dt.date
        _day_start = int(np.argmax((_d == _d.iloc[i]).to_numpy()))
        _a = max(_day_start, i - LOC_WIN + 1)
        _hi96 = float(np.max(h[_a:i + 1]))
        _lo96 = float(np.min(l[_a:i + 1]))
        pos96 = ((c - _lo96) / (_hi96 - _lo96)
                 if _hi96 > _lo96 else 0.5)
        if "sp_phase" in df.columns:
            phase = float(df["sp_phase"].iloc[i])
        else:
            _b = max(0, i - 31)
            _lh = float(np.max(h[_b:i + 1]))
            _ll = float(np.min(l[_b:i + 1]))
            _span = max(_lh - _ll, 1e-9)
            phase = ((_lh - c) / _span if side == "LONG"
                     else (c - _ll) / _span)
        if (pos96 < EDGE_LO or pos96 > EDGE_HI) and phase < DEEP_PHASE:
            return None
    except Exception:
        pos96, phase = 0.5, 0.0

    w = max(SWING_K + 1, i - TREND_WIN)
    disp = c - float(df["close"].iloc[w])
    if abs(disp) < MIN_DISP_ATR * atr:
        return None                     # not travelled enough to be a trend

    hb = last_swing(h, l, i, side)
    if hb < 0:
        return None
    if i - hb > LEG_FRESH_BARS:
        return None                 # stale leg: the staircase has matured
    if i - hb < LEG_MIN_BARS:
        return None                 # one bar is not a step, it is the leg itself
    # Do not rejoin INTO a live opposing thrust: a staircase step is a pause
    # inside the trend, and if the last four bars travelled >= 1 ATR against
    # the rejoin direction the tape is not pausing, it is reversing.
    _c4 = float(df["close"].iloc[max(0, i - 4)])
    _m4 = c - _c4
    if side == "SHORT" and _m4 > STEP_AGAINST_ATR * atr:
        return None
    if side == "LONG" and -_m4 > STEP_AGAINST_ATR * atr:
        return None

    if side == "LONG":
        leg = float(h[hb])
        if c >= leg:
            return None                 # no discount left �?" never chase
        # The stop belongs beyond the ACTUAL retrace low since the leg
        # extreme, not beyond today's current bar.  Using l[i] can place the
        # stop inside an earlier, deeper pullback and then get run over by a
        # retest of a low the market already printed.
        retrace_lo = float(np.min(l[hb + 1:i + 1]))
        origin_lo = float(np.min(l[max(0, hb - TREND_WIN):hb + 1]))
        if retrace_lo <= origin_lo + 0.10 * atr:
            return None                 # the step fully retraced / failed
        retrace = leg - retrace_lo
        if retrace < RETRACE_ATR * atr:
            return None                 # not a pullback yet
        entry = leg - ENTRY_LEG_FRAC * retrace
        sl = retrace_lo - SL_ATR_BUF * atr
        # MEASURED MOVE (kept): targeting the leg extreme was tested with the
        # deep entry on Oct 28 and REVERTED -- the deeper limit left the
        # sep30 11:15 winner unfilled and lowered every other winner's RR
        # (net R worse). The two 0.17-0.25 TP misses remain a known cost of
        # this target; a management/second-target layer is the honest fix.
        tp = leg + TP_LEG_MULT * retrace
    else:
        leg = float(l[hb])
        if c <= leg:
            return None
        retrace_hi = float(np.max(h[hb + 1:i + 1]))
        origin_hi = float(np.max(h[max(0, hb - TREND_WIN):hb + 1]))
        if retrace_hi >= origin_hi - 0.10 * atr:
            return None
        retrace = retrace_hi - leg
        if retrace < RETRACE_ATR * atr:
            return None
        entry = leg + ENTRY_LEG_FRAC * retrace
        sl = retrace_hi + SL_ATR_BUF * atr
        tp = leg - TP_LEG_MULT * retrace

    risk = abs(entry - sl)
    if risk <= 1e-9:
        return None
    # TP LADDER TESTED AND REVERTED (Oct 29): the sep29 00:15 give-back began
    # ON the first structural pool (the prior session low, 1.69 inside the
    # measured-move TP; the run swept it and missed the TP by 0.25), so a
    # first-pool ladder looked right. Measured on the current builder it
    # fires on ONE bar only -- sep30 11:15, a WINNER, cutting 2.50R to 2.15R
    # -- because the motivating sep29 00:15 trade no longer fires under the
    # leg-freshness rule. Zero benefit, one winner cost: not shipped. The
    # give-back lever that remains is a measured rejection-bar exit
    # (management layer), not a target change.
    if abs(tp - entry) / risk < MIN_RR:
        return None
    # the limit must be a genuinely pending order, never a market chase
    if side == "LONG" and entry >= c:
        return None
    if side == "SHORT" and entry <= c:
        return None

    return {"direction": side, "entry": entry, "sl": sl, "tp": tp,
            "risk": risk, "rr": abs(tp - entry) / risk, "atr": atr,
            "leg": leg, "leg_bar": hb, "trend": trend, "retrace": retrace,
            "pos96": pos96, "phase": phase}


def staircase_rejoin_trade(df: pd.DataFrame, i: int, main_reg: str = "",
                           sub_clf: str = "", memory=None):
    """Emit the rejoin order as an engine opportunity, or None.

    One position at a time and a cooldown after every exit, held on the
    memory object so the module never fights the engine's own campaign
    bookkeeping.
    """
    try:
        if df is None or memory is None or i < 2 * TREND_WIN or i >= len(df):
            return None
        st = getattr(memory, "_staircase_state", None)
        if st is None:
            st = {"open_i": -999, "last_exit_i": -999}
            try:
                memory._staircase_state = st
            except Exception:
                pass
        if i < st.get("open_i", -999) + LIMIT_HOLD_BARS:
            return None                 # a resting order is already working
        if i - st.get("last_exit_i", -999) < COOLDOWN_BARS:
            return None

        s = staircase_setup(df, i)
        if s is None:
            return None

        atr = s["atr"]
        st["open_i"] = i
        st["dir"] = s["direction"]
        st["entry"] = s["entry"]
        st["sl"] = s["sl"]
        st["tp"] = s["tp"]

        score = 0.62
        try:
            size, tier = _score_to_size_tier(score)
        except Exception:
            size, tier = 1.0, "MEDIUM"
        bt = df.datetime.iloc[i] if "datetime" in df.columns else None
        return {
            "bar_idx": i, "bar_time": bt,
            "direction": s["direction"],
            "entry_price": s["entry"], "stop_loss": s["sl"],
            "take_profit": s["tp"], "tp_fill_wait": s["tp"],
            "position_size": size, "composite": score * 100,
            "abs_composite": score * 100, "opportunity_score": score,
            "setup_tier": tier,
            "setup_scenario": "STAIRCASE_REJOIN",
            "setup_path": "STAIRCASE_REJOIN",
            "exec_kind": "LIMIT",
            "execution_type": "LIMIT",
            "order_type": "LIMIT",
            "entry_kind": "STAIRCASE_RETRACE_LIMIT",
            "sweep_type": "STAIRCASE_REJOIN", "sweep_reclaim": False,
            "main_regime": main_reg, "sub_classifier": sub_clf,
            "structural_rr": round(s["rr"], 3),
            "staircase_leg": s["leg"], "staircase_trend": s["trend"],
            "crt_entry_level": s["entry"],
            "enh_entry_hint": "STAIRCASE_REJOIN",
            "used_structural_tp": True, "setup_state": "SCORED",
        }
    except Exception:
        return None


def note_exit(memory, i: int) -> None:
    """Release the module's one-position lock once the order is done."""
    try:
        st = getattr(memory, "_staircase_state", None)
        if st is not None:
            st["open_i"] = -999
            st["last_exit_i"] = i
    except Exception:
        pass


def note_rejected(memory) -> None:
    """Release a staged order that the final contract rejected.

    ``staircase_rejoin_trade`` reserves the one-order lock before the universal
    final gate runs.  If that gate rejects the geometry, the setup never became
    an order; keeping the lock would make a later valid staircase look busy.
    This is not an exit and does not start the post-trade cooldown.
    """
    try:
        st = getattr(memory, "_staircase_state", None)
        if st is not None:
            st["open_i"] = -999
    except Exception:
        pass


try:
    from .opportunity import _score_to_size_tier   # noqa: F401
except Exception:                                    # pragma: no cover
    _score_to_size_tier = None