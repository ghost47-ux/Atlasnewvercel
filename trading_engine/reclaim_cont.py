"""FAILED-BREAKDOWN RECLAIM CONTINUATION (causal, structural).

TRADER CONCEPT
==============
The market makes a session low that BREAKS a prior confirmed swing low (a
real support, not the previous wiggle). If price then closes back above that
broken level with a displacement bar, the breakdown has FAILED: the sellers
who pressed the break are trapped, and the level that rejected them becomes
support. From that point a fade back into the range (a short join at a local
lower-high) is the wrong trade -- it sells into the recovery. The right trade
is the continuation: rest a LIMIT on the retest of the displacement bar's
origin (its low), stop beyond it, target the first real liquidity pool above.

This is the conversion the Oct 23 sequence demanded: five BOUNCE_JOIN shorts
at 4014-4024 (all stopped) while the defended base at 4009-4014 was the buy.
It is additive: it emits its OWN continuation long. The BOUNCE_JOIN builder
additionally refuses a SHORT while this state is active (the fade is the
contradicted side), which routes the same bar to the long continuation.

WHY THE DEPTH GUARD EXISTS
==========================
A crash day re-makes lower lows and bounces constantly; every bounce would
otherwise "reclaim" the micro swing low just above the new low and re-activate
the state (measured on sep28: it would have suppressed the day's three +3R
shorts). So the broken level must sit at least DEPTH_ATR (1.5) ATR above the
sweep low -- i.e., a REAL drop was reclaimed, not the last two-bar wiggle.

CAUSALITY
=========
Everything is read from bars at or before the decision bar. The swing low is
confirmed by its right-hand bar (j+1 <= sweep bar). The displacement is a
closed-bar body/close comparison. The entry is a resting LIMIT; fills happen
on later bars only (run_parity semantics). No lookahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEPTH_ATR = 1.5        # broken level must sit >= 1.5 ATR above the sweep low
BODY_ATR = 0.6         # reclaim displacement body
ENTRY_OFF = 0.75       # limit = displacement origin + 0.75 ATR
STOP_BUF = 0.5         # stop = origin - 0.5 ATR
MIN_RR = 1.2           # standing floor; higher is preferred, never capped
MAX_REST_BARS = 8      # the engine's own staged-order window
_RECLAIM_KEYS_ATTR = "_fired_events"   # serialized by memory_store (survives cold start)


def _atr(df, i):
    try:
        v = float(df["atr"].iloc[i])
        return v if np.isfinite(v) and v > 0 else None
    except Exception:
        return None


def _session_start(dt, i):
    d = dt.iloc[i].date()
    mask = (dt.dt.date == d).to_numpy()
    if not mask.any():
        return None
    return int(np.argmax(mask))


def breakdown_reclaim_state(df: pd.DataFrame, i: int) -> dict | None:
    """UP-reclaim state at the decision bar, or None.

    active      : close is above the broken swing low and the displacement
                  origin has not been closed through since.
    sweep_bar   : the session-low bar (js)
    broken      : the confirmed swing low (before js) that the low broke
    disp_bar    : the most recent up-displacement bar after js
    """
    try:
        if df is None or i < 8 or i >= len(df):
            return None
        atr = _atr(df, i)
        if atr is None:
            return None
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)
        dt = pd.to_datetime(df["datetime"], utc=True)
        s = _session_start(dt, i)
        if s is None or i - s < 6:
            return None
        # ABSOLUTE index: np.argmin over the session slice returns an offset
        # within the slice, not the frame index. With a prior-day prefix in
        # the frame (the live window always has one) the relative form pointed
        # at bars from the previous session.
        js = s + int(np.argmin(lo[s:i + 1]))
        if js - s < 4:
            return None
        # last CONFIRMED swing low before the sweep (right bar inside the
        # session and at/before the sweep bar -> causal)
        broken = None
        j_broken = None
        for j in range(js - 1, s + 1, -1):
            if lo[j] <= lo[j - 1] and lo[j] <= lo[j + 1]:
                broken = float(lo[j])
                j_broken = j
                break
        if broken is None:
            return None
        depth = broken - float(lo[js])
        if depth < DEPTH_ATR * atr:
            return None                      # micro wiggle, not a real break
        # THE RECLAIM IS AN EVENT, NOT A PER-BAR CONDITION (Oct 28):
        # once a close prints back above the broken level the failed
        # breakdown is established. It stays established while price RETESTS
        # that level -- which is the entry. Requiring every later close to sit
        # above it turned the state off exactly at the retest.
        r = None
        for b in range(js + 1, i + 1):
            if cl[b] > broken + 1e-9:
                r = b
                break
        if r is None:
            return None                      # never reclaimed
        # OVERSHOOT GATE (08-06 14:00 forensics, -14.22): the reclaim event
        # must not clear the ENTIRE pre-sweep structure. The 13:30 bar on
        # 08-06 reclaimed the broken low 4251.63 by +20 pts and closed at
        # 4272.02 -- ABOVE the pre-sweep session range top 4270.95. A
        # failed breakdown whose "reclaim" overshoots the structure it
        # broke has no draw left to relieve into: the two-sided snap
        # already paid the move the continuation wanted, and what remains
        # is a stall under the overshoot high (08-06: 90 minutes of
        # 4264-4277) followed by the second flush that stops the retest.
        # The retest thesis needs an UNPLAYED draw above the broken level.
        # the LOCAL swing top the flush broke out of: the highs between
        # the broken-low bar and the sweep bar. The SESSION high is the
        # wrong scale -- the day may have traded far higher before the
        # flush (08-06 ran 4290+ pre-dawn), and the whole-day top is not
        # the structure a failed breakdown relates to.
        pre_top = None
        if j_broken is not None and j_broken < js:
            pre_top = float(np.max(hi[j_broken:js + 1]))
        # the up-displacement at/after the reclaim (closed bars only)
        disp = None
        for d in range(r, i + 1):
            body = abs(cl[d] - op[d])
            if body < BODY_ATR * atr:
                continue
            # the displacement must clear the POST-SWEEP range; pre-sweep
            # highs belong to a different regime
            w0 = max(js + 1, d - 6)
            if d > w0 and cl[d] > cl[d - 1] and cl[d] > float(hi[w0:d].max()):
                disp = d
        if disp is None:
            return None
        # invalidated when a close prints through the displacement origin
        if np.any(cl[disp + 1:i + 1] < float(lo[disp]) - 1e-9):
            return None
        return dict(active=True, sweep_bar=js, broken=broken,
                    disp_bar=disp, atr=atr, session_start=s,
                    reclaim_bar=r, pre_top=pre_top)
    except Exception:
        return None


def _first_pool_above(df, i, s, entry):
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    # A level the market has ALREADY cleared is support, not an obstacle.
    # Measure the first pool ahead from the signal bar's own extreme as well
    # as the live close: a shelf inside the bar's range has already been
    # traded through (Oct 23: 4026.90 sat under the 05:30 high 4028.68, so it
    # was not a forward pool; the real ones were 4031.54/4032.26). This keeps
    # the target structural AND leaves the higher-RR level on the table.
    ref = max(float(entry), float(cl[i]), float(hi[i]))
    cands = [float(hi[s:i + 1].max())]
    # EVERY confirmed swing high in the window above the reference -- the
    # nearest one is the first real pool. (Breaking on the most recent swing
    # regardless of its price skipped the correct level and fell back to the
    # session high, e.g. a 9R "target" on sep28's crash bounce.)
    for j in range(i - 1, max(s, i - 40), -1):
        if hi[j] >= hi[j - 1] and hi[j] >= hi[j + 1] and hi[j] > ref:
            cands.append(float(hi[j]))
    for c in ("pdh", "strong_high"):
        if c in df.columns:
            try:
                v = float(df[c].iloc[i])
                if np.isfinite(v):
                    cands.append(v)
            except Exception:
                pass
    cands.append(float(hi[max(0, i - 96):i + 1].max()))
    # The level map carries fresh OCLs and structural shelves that the pivot
    # scan above can miss.  A target must be the FIRST real pool, not a
    # swing high behind a nearer key level (Nov 17 15:30 targeted 3901.18
    # through 3891.96, which was only 0.31R away).
    try:
        from .left_look import levels_at as _levels_at, _reactable as _react
        for _lv in _levels_at(df, i, atr):
            if _react(_lv):
                cands.append(float(_lv.get("price")))
    except Exception:
        pass
    ahead = sorted(c for c in cands if c > ref + 1e-9)
    return ahead[0] if ahead else None


def reclaim_continuation_long(df: pd.DataFrame, i: int, memory=None) -> dict | None:
    """The conversion trade: limit on the displacement retest, structural stop
    and target. Returns None unless the nearest pool pays >= 1.2R."""
    st = breakdown_reclaim_state(df, i)
    if not st:
        return None
    disp = st["disp_bar"]
    if i - disp > MAX_REST_BARS:
        return None                       # the staged window has played out
    atr = st["atr"]
    lo = df["low"].to_numpy(float)
    cl = df["close"].to_numpy(float)
    ref = float(lo[disp])
    entry = ref + ENTRY_OFF * atr
    stop = ref - STOP_BUF * atr
    kind = "LIMIT"
    if cl[i] <= entry:                    # already at the shelf: act now
        entry = float(cl[i])
        kind = "MARKET"
    # OVERSHOOT TAG (08-06 14:00 vs 08-14 12:00): when the reclaim event
    # closed ABOVE the local swing top the flush broke out of, the draw
    # the retest wants to relieve into is SPENT. The judgement belongs to
    # the FINAL EXPRESSION, not the staging: a staged LIMIT that stays
    # patient buys the second flush into a spent draw (08-06: filled at
    # 15:15 on the failing flush, stopped -14.22), but a LIMIT that the
    # decision-bar machinery converts to MARKET at the shelf pays
    # immediately (08-14: +18.08, 09-25: +21.05). The wrapper kills
    # LIMIT+overshoot only; the conversion to MARKET stands.
    if entry - stop <= 1e-9:
        return None
    pool = _first_pool_above(df, i, st["session_start"], entry)
    if pool is None:
        return None
    rr = (pool - entry) / (entry - stop)
    if rr < MIN_RR:
        return None                       # no room to the first real pool
    # ONE CONVERSION PER FAILED-BREAKDOWN EPISODE (the sweep bar), not per
    # displacement: a second displacement inside the same reclaim is the
    # range being chased, and its first real pool is often the prior-day
    # extreme (Oct 23 11:15 staged an 8.8R target after the range top was
    # already the signal bar's high). One thesis per episode.
    key = f"RC:{pd.Timestamp(df['datetime'].iloc[i]).date()}:{st['sweep_bar']}"
    if memory is not None:
        fired = getattr(memory, _RECLAIM_KEYS_ATTR, None)
        if fired is None:
            fired = set()
            try:
                setattr(memory, _RECLAIM_KEYS_ATTR, fired)
            except Exception:
                return None
        if key in fired:
            return None
        try:
            fired.add(key)
        except Exception:
            pass
    d = str(df["datetime"].iloc[i])
    return {
        "bar_idx": int(i), "bar_time": df["datetime"].iloc[i],
        "direction": "LONG", "entry_price": round(entry, 2),
        "stop_loss": round(stop, 2), "take_profit": round(pool, 2),
        "tp_fill_wait": float(pool), "position_size": 1,
        "composite": 68.0, "abs_composite": 68.0, "opportunity_score": 0.68,
        "setup_tier": "MEDIUM", "setup_scenario": "RECLAIM_CONT",
        "forced_low_confidence": False, "degenerate_forced": False,
        "used_structural_tp": True, "setup_state": "SCORED",
        "setup_quality": 5, "sweep_type": "FAILED_BREAKDOWN_RECLAIM",
        "sweep_reclaim": True,
        "execution_type": kind,
        "entry_kind": ("RECLAIM_RETEST_MARKET" if kind == "MARKET"
                       else "RECLAIM_RETEST_LIMIT"),
        "main_regime": str(df["main_regime"].iloc[i]) if "main_regime" in df.columns else "",
        "sub_classifier": str(df["sub_classifier"].iloc[i]) if "sub_classifier" in df.columns else "",
        "regime_score": 0.68, "setup_path": "RECLAIM_CONT",
        "structural_rr": round(float(rr), 3),
        "reclaim_sweep_bar": int(st["sweep_bar"]),
        "reclaim_broken_level": round(float(st["broken"]), 2),
        "reclaim_disp_bar": int(disp),
        "reclaim_key": key,
        "reclaim_overshoot": bool(
            st.get("pre_top") is not None
            and float(cl[st["reclaim_bar"]]) > st["pre_top"]),
        "price_action_reason": (
            f"failed breakdown: session low broke {st['broken']:.2f} by "
            f"{st['broken'] - float(np.min(lo[st['sweep_bar']:i + 1])):.2f}; "
            f"displacement reclaimed it; retest limit {entry:.2f} "
            f"stop {stop:.2f} target {pool:.2f} ({rr:.2f}R)"),
        "setup_time": d,
    }


def fade_contradicted(df: pd.DataFrame, i: int) -> bool:
    """True when a SHORT fade is the contradicted side of a failed breakdown.

    SEPARATE FROM THE CONVERSION STATE (Oct 28, tape-driven): the fade is
    contradicted from the moment a close prints back above the broken swing
    low (the reclaim EVENT). The conversion trade additionally needs a
    displacement bar to exist (that is what it stages against). Requiring the
    displacement for the suppression let the Oct23 03:00 RANGE_FILL short
    (close 4015.35 above the broken 4012.20, no displacement yet) ship into
    the recovery. The depth guard keeps crash-day bounces out: the broken
    level must sit >=1.5 ATR above the session low.
    """
    try:
        if df is None or i < 8 or i >= len(df):
            return False
        atr = _atr(df, i)
        if atr is None:
            return False
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        dt = pd.to_datetime(df["datetime"], utc=True)
        s = _session_start(dt, i)
        if s is None or i - s < 6:
            return False
        js = s + int(np.argmin(lo[s:i + 1]))
        if js - s < 4:
            return False
        broken = None
        for j in range(js - 1, s + 1, -1):
            if lo[j] <= lo[j - 1] and lo[j] <= lo[j + 1]:
                broken = float(lo[j])
                break
        if broken is None:
            return False
        if (broken - float(lo[js])) < DEPTH_ATR * atr:
            return False
        # the reclaim event: a close after the sweep back above the level,
        # and that level not invalidated by a new close below the sweep low
        reclaimed = any(cl[b] > broken + 1e-9 for b in range(js + 1, i + 1))
        if not reclaimed:
            return False
        if np.any(cl[js + 1:i + 1] < float(lo[js]) - 1e-9):
            return False
        # If a reclaim displacement exists and price has CLOSED through its
        # origin, the reclaim thesis died -- the fade is no longer
        # contradicted (mirror of breakdown_reclaim_state's invalidation).
        r = None
        for b in range(js + 1, i + 1):
            if cl[b] > broken + 1e-9:
                r = b
                break
        if r is not None:
            disp = None
            for d in range(r, i + 1):
                body = abs(cl[d] - cl[d - 1])  # placeholder, replaced below
            # reuse the canonical displacement test
            op = df["open"].to_numpy(float)
            for d in range(r, i + 1):
                if abs(cl[d] - op[d]) < BODY_ATR * atr:
                    continue
                w0 = max(js + 1, d - 6)
                if d > w0 and cl[d] > cl[d - 1] and cl[d] > float(hi[w0:d].max()):
                    disp = d
            if disp is not None and np.any(
                    cl[disp + 1:i + 1] < float(lo[disp]) - 1e-9):
                return False
        return True
    except Exception:
        return False


def short_fade_contradicted(df: pd.DataFrame, i: int) -> bool:
    """Compatibility alias used by the BOUNCE_JOIN builder."""
    return fade_contradicted(df, i)

def capitulation_reclaim(df: pd.DataFrame, i: int) -> bool:
    """Session-low sweep bar that closed at its high (a capitulation reclaim).

    Tape (Oct 28): oct23 14:30 swept the session low 3975.83 and closed at
    100% of a 2.1-ATR bar; the 15:30 CRT_RANGE SHORT then sold 3995 into that
    fresh demand and was stopped by the next bar. This is the LOCAL reclaim
    the broken-swing-low state cannot see (its reference level sat 3 ATR
    above). Active for 5 bars after the reclaim bar.
    """
    try:
        if df is None or i < 8 or i >= len(df):
            return False
        atr = _atr(df, i)
        if atr is None:
            return False
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        dt = pd.to_datetime(df["datetime"], utc=True)
        s = _session_start(dt, i)
        if s is None or i - s < 5:
            return False
        session_low = float(lo[s:i + 1].min())
        for j in range(max(s, i - 5), i + 1):
            rng = float(hi[j]) - float(lo[j])
            if rng <= 1e-9:
                continue
            if (abs(float(lo[j]) - session_low) <= 1e-9
                    and (float(cl[j]) - float(lo[j])) / rng >= 0.75
                    and rng >= 1.5 * atr):
                return True
        return False
    except Exception:
        return False
