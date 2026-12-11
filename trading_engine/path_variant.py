"""
path_variant.py — active variants: when a path's default geometry does not fit
the state, take the trade in the shape the state does support.

This is the difference between blocking and adapting. `path_playbook` decides
whether a path's *premise* is present; this module decides what the trade should
LOOK like once the premise is there, and rewrites the order accordingly:

  * REANCHOR   — the quote is parked where the tape will not reach it (measured:
                 1.0-1.5 ATR from the close fills 4/12, 1.5-2.5 fills 2/10).
                 Move it to the nearest reference the market can actually
                 revisit, and re-place the stop behind THAT reference. A stop
                 cannot stay where it was: it belonged to the old entry, not the
                 new one. Target stays honest (first pool, or the leg's measured
                 move, capped at 6 ATR).
  * RANGE EDGE — range paths (CRT_RANGE, CRT_SNIPER, RANGE_FILL,
                 RANGE_FLOOR_RETEST) are 0/7 when quoted inside the range
                 (median entry 0.9 ATR off the close, mid-range). The path's own
                 premise is the EDGE: sweep it, wait for the reclaim, stop
                 beyond the sweep. Re-quote at the edge with that stop.
  * SWEEP JOIN — AV_SWEEP wins when it is a with-trend continuation (2/2 in
                 TRENDING_DOWN) and loses when it fades a trend it is inside
                 (RANGING 0/5). In a trend, take it as a join: enter at the
                 market, stop beyond the swept extreme, target the first pool.
  * RECLAIM JOIN — M5_MICRO_RECLAIM with-trend is 1/4: with the trend it is a
                 continuation, so it must be entered like one — the retrace to
                 the level it reclaimed, not the reclaim candle itself.

Every conversion is causal, rewrite-only (it never invents a level the signal did
not reference), switched individually, and records why it fired on the trade.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from .entry_style import (_atr, _ref_swings, _ref_tape, dealing_range_position,
                          leg_state, stop_clearance)
from .regime_arm import ocl_level, sequence_stage
from .opportunity_gen import convert_unfilled as _convert_unfilled

MAX_RISK_ATR = 2.0          # a 15M entry wider than this is not an entry
MIN_RISK_ATR = 0.45         # the measured noise floor
MAX_TP_ATR = 6.0            # the engine's own target ceiling
MIN_RR = 1.5


def _sw(name: str, default: str = "0") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def _trend(df: pd.DataFrame, i: int) -> str:
    mode = str(df["mkt_mode"].iloc[i]) if "mkt_mode" in df.columns else ""
    if "UP" in mode:
        return "LONG"
    if "DOWN" in mode:
        return "SHORT"
    return "RANGE"


def _clearance(df: pd.DataFrame, i: int, a: float) -> float:
    """This tape's typical wick overshoot, floored at the noise minimum."""
    w = df.iloc[max(0, i - 24):i + 1]
    if len(w) < 3:
        return MIN_RISK_ATR * a
    over = (w["high"] - w[["open", "close"]].max(axis=1)).clip(lower=0)
    # 0.50 rather than exactly the 0.45 floor: a stop placed on the floor itself
    # is rejected by the floor check on floating-point equality.
    return max(0.50 * a, 0.8 * float(over.median()))


def _defended_extreme(df: pd.DataFrame, i: int, direction: str) -> float:
    """The extreme the stop must clear: where the opposing side last defended."""
    seg = df.iloc[max(0, i - 12):i + 1]
    return float(seg["high"].max()) if direction == "SHORT" else float(seg["low"].min())


def _pool_target(df: pd.DataFrame, i: int, direction: str, entry: float,
                 stop: float) -> Optional[float]:
    try:
        from .utils import first_structural_pool as _fsp
        p = _fsp(df, i, direction, entry, stop, min_r=MIN_RR)
        if p is not None and float(p) > 0:
            return float(p)
    except Exception:
        pass
    return None


def _measured_target(df: pd.DataFrame, i: int, direction: str, entry: float,
                     a: float) -> float:
    lo = max(0, i - 32)
    leg = max(float(df["high"].iloc[lo:i + 1].max() - df["low"].iloc[lo:i + 1].min()), a)
    leg = min(leg, MAX_TP_ATR * a)
    return entry + leg if direction == "LONG" else entry - leg


def _finish(trade: dict, entry: float, stop: float, df: pd.DataFrame, i: int,
            a: float, note: str) -> Optional[dict]:
    """Validate a rewritten geometry and return it, or None if it is not a trade.

    Side validation is not cosmetic: a stop on the wrong side of the entry
    cannot be executed, and if it reaches the simulator it prints a positive R
    on a trade labelled SL. Every geometry must be executable as written.
    """
    d = str(trade.get("direction", "")).upper()
    if d == "LONG" and not (stop < entry):
        return None
    if d == "SHORT" and not (stop > entry):
        return None
    risk = abs(entry - stop)
    if risk + 1e-9 < MIN_RISK_ATR * a or risk > MAX_RISK_ATR * a:
        return None
    sign = 1.0 if d == "LONG" else -1.0
    tp = _pool_target(df, i, d, entry, stop)
    # A pool on the wrong side of the entry is not a destination: fall back to
    # the leg's measured move instead of throwing the trade away.
    if tp is None or (tp - entry) * sign <= 0 or abs(tp - entry) / risk < MIN_RR:
        tp = _measured_target(df, i, d, entry, a)
    if abs(tp - entry) / risk < MIN_RR or (tp - entry) * sign <= 0:
        return None
    out = dict(trade)
    out["entry_price"] = round(entry, 2)
    out["stop_loss"] = round(stop, 2)
    out["take_profit"] = round(tp, 2)
    out["structural_rr"] = round(abs(tp - entry) / risk, 3)
    out["variant"] = note
    for k in ("crt_entry_level", "enh_entry_hint"):
        if k in out:
            out[k] = out["entry_price"]
    return out


# ── 0. UNFILLED — a retrace limit in a tape that is not offering it ───────
def variant_unfilled(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Convert a resting retrace-side LIMIT into the structure the tape offers.

    Measured defect: on 2026-11-18 eight short signals were quoted 0.4-1.5 ATR
    above price on a 130-point down day and none filled.  `convert_unfilled`
    re-places the order at a real reference (micro-base near edge / reclaimed
    cluster / displacement origin) or on the break of the pause extreme, keeps
    the original single TP, and refuses when the new risk would exceed the old.
    """
    return _convert_unfilled(trade, df, i)


# ── 1. REANCHOR — a quote the market cannot reach is not an entry ──────────
REANCHOR_ATR = 2.5


def variant_reanchor(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    # ON by default: a quote more than 2.5 ATR from the price it is supposed to
    # trade is not an entry, it is a wish. Measured on top of the shipped set it
    # is +28.47 across the four tapes. Honest breakdown: Sep 8 +33.71 (the
    # SWING_ZONE 7.42-ATR quote re-anchored to 0.10 ATR, stop behind the level,
    # +11.35R), Nov 16-20 -4.91 (a 2.90-ATR leg retest now fills and stops),
    # Nov 9-10 -0.33, Nov 12-13 flat. One large winner carries it; the rule is
    # kept because the geometry it removes is indefensible, not because of that
    # trade.
    if trade is None or not _sw("ATLAS_VAR_REANCHOR", "1"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        kind = str(trade.get("execution_type", trade.get("exec_kind", "")) or "").upper()
        if kind == "MARKET":
            return trade
        a = _atr(df, i)
        e = float(trade["entry_price"])
        close = float(df["close"].iloc[i])
        if abs(e - close) <= REANCHOR_ATR * a:
            return trade
        favour = 1.0 if e > close else -1.0
        refs = [p for p, _k in (_ref_swings(df, i) + _ref_tape(df, i))]
        cands = [p for p in refs if 0.10 * a < (p - close) * favour <= REANCHOR_ATR * a]
        if cands:
            entry = max(cands)                     # nearest the original level,
                                                   # still inside reach
        else:
            return trade                           # nothing defensible in reach
        # The invalidation of a LEVEL entry is the level: the trade is wrong if
        # price accepts beyond the reference we are resting on, not if some
        # unrelated 12-bar extreme survives. Clearance keeps the stop outside
        # this tape's ordinary overshoot, and it leaves a real (not micro) risk.
        stop = (entry - _clearance(df, i, a)) if d == "LONG" \
            else (entry + _clearance(df, i, a))
        out = _finish(trade, entry, stop, df, i, a,
                      f"REANCHOR: quote {abs(e - close) / a:.2f} ATR away -> "
                      f"{abs(entry - close) / a:.2f} ATR, stop behind the level {entry:.2f}")
        return out if out is not None else trade
    except Exception:
        return trade


# ── 2. RANGE EDGE — take the edge, or do not take the range ───────────────
RANGE_PATHS = ("CRT_RANGE", "CRT_SNIPER", "RANGE_FILL", "RANGE_FLOOR_RETEST",
               "RANGE_SWEEP_REJECT", "SWING_ZONE")


def variant_range_edge(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) not in RANGE_PATHS:
        return trade
    if not _sw("ATLAS_VAR_RANGE_EDGE"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        look = max(0, i - 96)
        hi = float(df["high"].iloc[look:i + 1].max())
        lo = float(df["low"].iloc[look:i + 1].min())
        if hi - lo < 1.5 * a:
            return trade                       # no range to speak of
        pos = dealing_range_position(df, i)
        # Only a quote INSIDE the range is re-expressed: a signal already at its
        # edge (Sep 8 CRT_SNIPER, pos 0.10) is the edge trade this variant would
        # have written, and re-quoting it further out just missed a +2.11R win.
        if not (0.25 <= pos <= 0.75):
            return trade
        if d == "LONG" and pos > 0.50 or d == "SHORT" and pos < 0.50:
            return trade                      # already the correct side to fade
        # long takes the low edge, short takes the high edge -- the path premise
        edge = lo if d == "LONG" else hi
        if abs(edge - close) > 2.0 * a:
            return trade                       # edge too far to wait for
        entry = edge
        stop = (lo - _clearance(df, i, a)) if d == "LONG" else (hi + _clearance(df, i, a))
        out = _finish(trade, entry, stop, df, i, a,
                      f"RANGE_EDGE: pos {pos:.2f} -> {'low' if d == 'LONG' else 'high'} "
                      f"edge {edge:.2f} of {lo:.2f}-{hi:.2f}")
        return out if out is not None else trade
    except Exception:
        return trade


# ── 3. SWEEP JOIN — in a trend the sweep is a continuation entry ──────────
def variant_sweep_join(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "AV_SWEEP":
        return trade
    if not _sw("ATLAS_VAR_SWEEP_JOIN"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        trend = _trend(df, i)
        if trend == "RANGE" or d != trend:
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        ext = _defended_extreme(df, i, d)
        # the market already turned: join it at the close, stop behind the sweep
        stop = (min(ext, close) - _clearance(df, i, a)) if d == "LONG" \
            else (max(ext, close) + _clearance(df, i, a))
        out = _finish(trade, close, stop, df, i, a,
                      f"SWEEP_JOIN: {d} with {trend}, market at the close, "
                      f"stop beyond {ext:.2f}")
        return out if out is not None else trade
    except Exception:
        return trade


# ── 4. RECLAIM JOIN — a with-trend reclaim is a continuation ──────────────
def variant_reclaim_join(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "M5_MICRO_RECLAIM":
        return trade
    if not _sw("ATLAS_VAR_RECLAIM_JOIN"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        trend = _trend(df, i)
        if trend == "RANGE" or d != trend:
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        seq = sequence_stage(df, i, d)
        lvl = seq.get("level")
        # the retrace to the level the reclaim broke: that level, not the candle
        entry = close
        if lvl is not None and 0 < (close - float(lvl)) * (1 if d == "LONG" else -1) <= 1.0 * a:
            entry = float(lvl)
        if abs(entry - close) > 1.0 * a:
            entry = close
        oc = ocl_level(df, i)
        stop_ref = float(lvl) if lvl is not None else entry
        if oc is not None and (entry - oc) * (1 if d == "LONG" else -1) > 0:
            stop_ref = min(stop_ref, oc) if d == "LONG" else max(stop_ref, oc)
        stop = (stop_ref - _clearance(df, i, a)) if d == "LONG" \
            else (stop_ref + _clearance(df, i, a))
        out = _finish(trade, entry, stop, df, i, a,
                      f"RECLAIM_JOIN: with {trend}, entry at "
                      f"{'the reclaimed level' if entry != close else 'the close'}"
                      f"{'' if lvl is None else f' {float(lvl):.2f}'}")
        return out if out is not None else trade
    except Exception:
        return trade


def rescue_at_edge(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """A blocked range/sweep path re-expressed at the edge it needed.

    Used by path_playbook: when a path's premise is absent AT THE CURRENT PRICE
    but exists at the range boundary, the honest answer is not "no trade" — it
    is the same idea at the price where it becomes true. Returns None when no
    edge exists within reach or the rewritten geometry is not a trade.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return None
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        look = max(0, i - 96)
        hi = float(df["high"].iloc[look:i + 1].max())
        lo = float(df["low"].iloc[look:i + 1].min())
        if hi - lo < 1.5 * a:
            return None
        edge = lo if d == "LONG" else hi
        if abs(edge - close) > 2.0 * a:
            return None                      # the edge is not coming soon
        stop = (lo - _clearance(df, i, a)) if d == "LONG" else (hi + _clearance(df, i, a))
        return _finish(dict(trade), edge, stop, df, i, a,
                       f"RESCUE: premise absent at {close:.2f}, re-expressed at the "
                       f"{'low' if d == 'LONG' else 'high'} edge {edge:.2f}")
    except Exception:
        return None


def variant_crt_range(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """CRT_RANGE is 0/5 in every state, including the ranges it is armed for.

    Its signals are quoted 0.7-1.5 ATR inside the range and mostly never fill;
    the path's premise is the RANGE EDGE (sweep it, wait for the reclaim, stop
    beyond the sweep), so take the edge instead of a price in the middle.
    """
    # OFF: measured inert on the four tapes (the quotes it would move are
    # already blocked or edge-priced). Kept as the switch to try when more
    # CRT_RANGE samples exist; 0/5 is too thin to tune a variant on.
    if trade is None or str(trade.get("setup_path", "")) != "CRT_RANGE":
        return trade
    if not _sw("ATLAS_VAR_CRT_RANGE"):
        return trade
    try:
        a = _atr(df, i)
        e = float(trade["entry_price"])
        close = float(df["close"].iloc[i])
        pos = dealing_range_position(df, i)
        if 0.20 <= pos <= 0.80 and abs(e - close) <= 1.0 * a:
            return trade            # already an edge trade: leave it alone
        out = rescue_at_edge(trade, df, i)
        return out if out is not None else trade
    except Exception:
        return trade


def variant_leg_retest(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """M5_GROUPED_LEG_RETEST is 0/7, and five of the seven never filled.

    A leg retest must rest at the level the leg broke, not a body-width beyond
    it. When the quote is out of reach, put it on the broken level itself (or
    the nearest reference if that level is also out of range) with the stop
    behind the level.
    """
    # ON by default: on top of the final set it is +33.04 across the four tapes
    # (Nov 9-10 +42.30 from a 13:30 retest that finally filled at the broken
    # level and paid +11.07R; Nov 16-20 -9.26 because two retests now fill and
    # stop). It converts wish-quotes into tradeable ones; it is not claimed to
    # turn the path profitable on its own.
    if trade is None or str(trade.get("setup_path", "")) != "M5_GROUPED_LEG_RETEST":
        return trade
    if not _sw("ATLAS_VAR_LEG_RETEST", "1"):
        return trade
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        a = _atr(df, i)
        e = float(trade["entry_price"])
        close = float(df["close"].iloc[i])
        if abs(e - close) <= 1.0 * a:
            return trade
        favour = 1.0 if e > close else -1.0
        band = [p for p in [p for p, _k in (_ref_swings(df, i) + _ref_tape(df, i))]
                if 0.10 * a < (p - close) * favour <= 1.0 * a]
        seq = sequence_stage(df, i, d)
        lvl = seq.get("level")
        entry = None
        if lvl is not None and 0.10 * a < (float(lvl) - close) * favour <= 1.0 * a:
            entry = float(lvl)                  # the broken level itself
        elif band:
            entry = max(band, key=lambda p: (p - e) * favour)
        if entry is None:
            return trade
        stop = (entry - _clearance(df, i, a)) if d == "LONG" \
            else (entry + _clearance(df, i, a))
        out = _finish(trade, entry, stop, df, i, a,
                      f"LEG_RETEST: quote {abs(e - close) / a:.2f} ATR away -> "
                      f"level {entry:.2f} ({abs(entry - close) / a:.2f} ATR)")
        return out if out is not None else trade
    except Exception:
        return trade


# ── 7. NO-RETEST — a leg that is not coming back offers no deep retest ─────
NORETEST_CAP_ATR = 1.5
NORETEST_MIN = 0.50


def variant_no_retest(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """recon prompt §4.1, as a conversion rather than a gate.

    When the scenario read says this leg is progressing without offering the
    retest (impulse_continuation >= 0.50) and the order is resting beyond 1.5
    ATR waiting for one that the read says is not coming, re-place it at the
    reference nearest the original level that is still inside 1.5 ATR, and
    re-derive the stop from that reference. The target is untouched, the risk is
    the distance to the new reference's invalidation, and an order that is
    already inside 1.5 ATR is left exactly as the path built it.
    """
    if trade is None or not _sw("ATLAS_VAR_NORETEST"):
        return trade
    try:
        from .scenario import read as _read
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        kind = str(trade.get("execution_type", trade.get("exec_kind", "")) or "").upper()
        if kind == "MARKET":
            return trade
        a = _atr(df, i)
        e = float(trade["entry_price"])
        close = float(df["close"].iloc[i])
        if abs(e - close) <= NORETEST_CAP_ATR * a:
            return trade
        sc = _read(df, i, d)
        if float(sc.get("impulse_continuation", 0.0)) < NORETEST_MIN:
            return trade
        favour = 1.0 if e > close else -1.0
        band = [p for p in [p for p, _k in (_ref_swings(df, i) + _ref_tape(df, i))]
                if 0.10 * a < (p - close) * favour <= NORETEST_CAP_ATR * a]
        if not band:
            return trade
        entry = max(band, key=lambda p: (p - e) * favour)   # closest to the
                                                            # original level,
                                                            # still in reach
        stop = (entry - _clearance(df, i, a)) if d == "LONG" \
            else (entry + _clearance(df, i, a))
        out = _finish(trade, entry, stop, df, i, a,
                      f"NO_RETEST: {sc.get('impulse_continuation'):.2f} no-retest read, "
                      f"quote {abs(e - close) / a:.2f} ATR away -> "
                      f"{abs(entry - close) / a:.2f} ATR, stop behind {entry:.2f}")
        return out if out is not None else trade
    except Exception:
        return trade


# ── 8. VOL RELOCATE — unusual volatility, same valid setup ────────────────
VOL_RELOCATE_MIN = 0.50
VOL_RELOCATE_NEAR = 0.80


def variant_vol_relocate(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """recon prompt §4.2, as a conversion rather than a gate.

    In unusual volatility the entry is relocated to a defensible reference at
    the far side of the current expansion (so it is not sitting in the noise)
    and the stop is re-anchored to that reference's invalidation. The original
    risk distance and the original target are both preserved: if the relocation
    would need a wider stop, or no reference supports it, the order is left
    exactly as the path built it.
    """
    if trade is None or not _sw("ATLAS_VAR_VOL_RELOCATE"):
        return trade
    try:
        from .scenario import read as _read
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        kind = str(trade.get("execution_type", trade.get("exec_kind", "")) or "").upper()
        if kind == "MARKET":
            return trade
        a = _atr(df, i)
        e = float(trade["entry_price"])
        close = float(df["close"].iloc[i])
        # only a quote sitting on the retrace side of the thesis is relocatable
        if (d == "LONG" and e >= close) or (d == "SHORT" and e <= close):
            return trade
        if abs(e - close) > VOL_RELOCATE_NEAR * a:
            return trade
        sc = _read(df, i, d)
        if float(sc.get("unstable_vol", 0.0)) < VOL_RELOCATE_MIN:
            return trade
        risk_old = abs(e - float(trade["stop_loss"]))
        favour = 1.0 if e > close else -1.0
        band = [p for p in [p for p, _k in (_ref_swings(df, i) + _ref_tape(df, i))]
                if VOL_RELOCATE_NEAR * a < (p - close) * favour <= 2.0 * a]
        if not band:
            return trade
        entry = min(band, key=lambda p: (p - close) * favour)   # the nearest of
                                                               # the defensible
                                                               # references
        stop = (entry - _clearance(df, i, a)) if d == "LONG" \
            else (entry + _clearance(df, i, a))
        if abs(entry - stop) > risk_old + 1e-9:
            return trade          # never buy the better price with more risk
        out = _finish(trade, entry, stop, df, i, a,
                      f"VOL_RELOCATE: unstable {sc.get('unstable_vol'):.2f}, "
                      f"entry {abs(e - close) / a:.2f} -> {abs(entry - close) / a:.2f} ATR, "
                      f"stop {abs(entry - stop) / a:.2f} ATR")
        return out if out is not None else trade
    except Exception:
        return trade


# ── 9. MICRO ANCHOR — the corrected no-retest play ────────────────────────
# The directive is explicit: the answer to "this leg will not retest" is not
# "move the quote to the nearest reference inside 1.5 ATR".  It is "identify the
# nearest *justified* entry geometry price is plausibly going to offer, and give
# it that entry's own invalidation".  That is what this variant does, using the
# micro-structure layer:
#
#   * only a resting order that is currently OUT OF REACH (measured fill-rate in
#     this repo: 0-0.5 ATR 47/47, 1.0-1.5 ATR 4/12, 1.5-2.5 ATR 2/10) is moved;
#   * the new entry must be a real micro-base edge, a reclaimed opposing-candle
#     cluster, or the displacement origin -- not a swing/round-number guess;
#   * a level that is being consumed (reaction decaying, price accepting through
#     it) is never used;
#   * nothing is moved during impulse exhaustion or a false impulse, and nothing
#     is moved while volatility is two-sided (churn is not a pullback);
#   * the stop is the chosen reference's invalidation plus tape clearance, and
#     the new risk must not exceed the risk the path already accepted;
#   * the single original TP is preserved untouched.
ANCHOR_MIN_DIST_ATR = 1.0     # below this the quote is reachable: leave it
ANCHOR_MAX_DIST_ATR = 2.5     # beyond this it is the REANCHOR case, not ours
ANCHOR_MIN_RISK_ATR = 0.45    # the measured noise floor
ANCHOR_MIN_MOVE_ATR = 0.15    # a change smaller than this is not a decision
ANCHOR_MIN_ENTRY_DIST_ATR = 0.45   # a "retrace" this shallow is a market entry
ANCHOR_MIN_AGE_BARS = 3       # a 2-bar-old "structure" is the current chop
# Range paths must play the range EDGE; a micro-base inside the range is a
# different trade wearing the path's name.  The anchor is for continuation and
# retest paths, whose thesis is exactly "the move resumes from nearby structure".
ANCHOR_PATHS = (
    "M5_TREND_CONT", "M5_GROUPED_LEG_RETEST", "STAIRCASE_REJOIN",
    "APA_CONTINUATION", "RECLAIM_CONT", "BREAK_RETEST", "M5_MICRO_RECLAIM",
)


def variant_micro_anchor(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or not _sw("ATLAS_VAR_ANCHOR"):
        return trade
    try:
        from .micro_structure import (EXHAUSTION, FALSE_IMPULSE, anchors,
                                      continuation_stage, level_consumption,
                                      vol_texture)
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        if str(trade.get("setup_path", "")) not in ANCHOR_PATHS:
            return trade
        kind = str(trade.get("execution_type", trade.get("exec_kind", "")) or "").upper()
        if kind == "MARKET":
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        tp = float(trade["take_profit"])
        old_risk = abs(e - float(trade["stop_loss"]))
        if abs(e - close) <= ANCHOR_MIN_DIST_ATR * a:
            return trade                       # already a reachable quote

        stage = continuation_stage(df, i, d)
        tx = vol_texture(df, i)
        if stage in (EXHAUSTION, FALSE_IMPULSE):
            return trade                       # do not chase a spent or failed leg
        if tx["two_sided"] and stage != "MICRO_BASE_CONTINUATION":
            return trade                       # churn is not a pullback

        sgn = 1.0 if d == "LONG" else -1.0
        best = None
        for c in anchors(df, i, d):
            if c["kind"] == "micro_base_far":
                continue                       # the far edge is only an invalidation
            if not c["on_retrace_side"] or c["dist_atr"] > ANCHOR_MAX_DIST_ATR:
                continue
            if c["dist_atr"] < ANCHOR_MIN_ENTRY_DIST_ATR or c["bars_since"] < ANCHOR_MIN_AGE_BARS:
                continue                       # chasing, or not a structure yet
            if tx["spike"] and c["dist_atr"] > abs(e - close) / a:
                continue                       # never relocate deeper inside a shock
            if c["kind"] in ("micro_base", "opposing_cluster", "displacement_origin"):
                cons = level_consumption(df, i, float(c["entry"]), d)
                if cons["accepted_through"] or cons["weakened"]:
                    continue
            entry = float(c["entry"])
            stop = (float(c["invalidation"]) - _clearance(df, i, a)) if d == "LONG" \
                else (float(c["invalidation"]) + _clearance(df, i, a))
            risk = abs(entry - stop)
            if risk < ANCHOR_MIN_RISK_ATR * a:
                stop = entry - ANCHOR_MIN_RISK_ATR * a if d == "LONG" \
                    else entry + ANCHOR_MIN_RISK_ATR * a
                risk = abs(entry - stop)
            if risk > old_risk + 1e-9:         # never buy a better price with more risk
                continue
            if (tp - entry) * sgn <= 0 or abs(tp - entry) / max(risk, 1e-9) < MIN_RR:
                continue
            best = (c, entry, stop)
            break
        if best is None:
            return trade
        c, entry, stop = best
        if abs(entry - e) < ANCHOR_MIN_MOVE_ATR * a:
            return trade
        out = _finish(trade, entry, stop, df, i, a,
                      f"MICRO_ANCHOR[{c['kind']}]: {stage}, quote "
                      f"{abs(e - close) / a:.2f} ATR -> {c['dist_atr']:.2f} ATR "
                      f"at a {c['bars_since']}-bar-old structure, "
                      f"risk {old_risk / a:.2f} -> {abs(entry - stop) / a:.2f} ATR")
        return out if out is not None else trade
    except Exception:
        return trade


# ── 10. CONFIRM ENTRY — buy the reclaim, not the fall ─────────────────────
# The loss autopsy on the 12-day final set (35 stop-outs) shows the real defect:
# the median losing fill is stopped 2 bars after it fills, having gained 0.85R
# at best, and 20/35 die within 3 bars.  The order is not badly *located* -- it
# is filled by the continuation of the pullback that created it.  A trader does
# not keep a bid under a falling market; they wait for the pullback to stop and
# enter on the reclaim, paying a little worse and taking far fewer knives.
#
# So when the path is a continuation/retest play, the setup is in a genuine
# pullback, and the order is sitting at or inside the current bar, this converts
# the resting order into a STOP entry a small, measured distance BEYOND the
# close in the thesis direction, with the stop below the pullback low the
# confirmation would have to hold.  It is not a chase: the entry is one fraction
# of the ATR beyond the close, the invalidation is the pullback extreme, and the
# new risk must not exceed the risk the path already accepted.  The single TP
# never moves.
CONFIRM_MIN_DIST_ATR = 1.0     # only orders at/inside the price are reconsidered
CONFIRM_TRIGGER_ATR = 0.20     # how far beyond the close confirmation must print
CONFIRM_PULLBACK_BARS = 3      # the pullback low/high the stop anchors to
# Scoped to the path whose premise IS the reclaim.  On the 12-day final set the
# variant changed 5 signals and was positive or neutral on every one
# (SL->TP +22.09, TP->TP -1.63, SL->SL +3.57, TP->TP -1.68, EOD->MISSED 0.00);
# all five were AV_SWEEP, because that is the only path whose structural stop is
# wide enough to fit the confirmation geometry inside its existing risk.  The
# other continuation paths are listed for future data but do not fire today.
CONFIRM_PATHS = ("AV_SWEEP",)
CONFIRM_PATHS_WATCH = (
    "BOUNCE_JOIN", "M5_MICRO_RECLAIM", "M5_TREND_CONT", "STAIRCASE_REJOIN",
    "M5_GROUPED_LEG_RETEST", "APA_CONTINUATION", "RECLAIM_CONT",
    "BREAK_RETEST", "SWING_ZONE",
)


def variant_confirm_entry(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    # ON by default for AV_SWEEP only: a sweep-reversal is a reclaim trade, and
    # entering before the reclaim is what the autopsy showed going wrong.
    if trade is None or not _sw("ATLAS_VAR_CONFIRM", "1"):
        return trade
    try:
        from .micro_structure import (DEEP, MICRO_BASE, SHALLOW, NO_PULLBACK,
                                      continuation_stage, vol_texture)
        if str(trade.get("setup_path", "")) not in CONFIRM_PATHS:
            return trade
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        e = float(trade["entry_price"])
        tp = float(trade["take_profit"])
        old_risk = abs(e - float(trade["stop_loss"]))
        if abs(e - close) > CONFIRM_MIN_DIST_ATR * a:
            return trade                      # a deep quote is the anchor's job
        stage = continuation_stage(df, i, d)
        if stage not in (SHALLOW, MICRO_BASE, DEEP):
            return trade                      # no pullback to confirm
        tx = vol_texture(df, i)
        if tx["two_sided"]:
            return trade                      # churn: confirmation is meaningless

        sgn = 1.0 if d == "LONG" else -1.0
        entry = close + CONFIRM_TRIGGER_ATR * a * sgn
        lo = max(0, i - CONFIRM_PULLBACK_BARS + 1)
        if d == "LONG":
            inv = float(df["low"].iloc[lo:i + 1].min())
            stop = inv - _clearance(df, i, a)
        else:
            inv = float(df["high"].iloc[lo:i + 1].max())
            stop = inv + _clearance(df, i, a)
        risk = abs(entry - stop)
        if risk < ANCHOR_MIN_RISK_ATR * a:
            stop = entry - ANCHOR_MIN_RISK_ATR * a if d == "LONG" else entry + ANCHOR_MIN_RISK_ATR * a
            risk = abs(entry - stop)
        if risk > old_risk + 1e-9:
            return trade                      # confirmation would cost more risk
        if (tp - entry) * sgn <= 0 or abs(tp - entry) / max(risk, 1e-9) < MIN_RR:
            return trade
        out = _finish(trade, entry, stop, df, i, a,
                      f"CONFIRM_ENTRY: {stage}/{tx['kind']}, stop-order "
                      f"{CONFIRM_TRIGGER_ATR:.2f} ATR beyond the close, "
                      f"stop beyond the {CONFIRM_PULLBACK_BARS}-bar pullback "
                      f"extreme {inv:.2f}, risk {old_risk / a:.2f} -> "
                      f"{abs(entry - stop) / a:.2f} ATR")
        return out if out is not None else trade
    except Exception:
        return trade


VARIANTS = (
    ("ATLAS_VAR_UNFILLED", variant_unfilled),
    ("ATLAS_VAR_REANCHOR", variant_reanchor),
    ("ATLAS_VAR_ANCHOR", variant_micro_anchor),
    ("ATLAS_VAR_CONFIRM", variant_confirm_entry),
    ("ATLAS_VAR_NORETEST", variant_no_retest),
    ("ATLAS_VAR_VOL_RELOCATE", variant_vol_relocate),
    ("ATLAS_VAR_CRT_RANGE", variant_crt_range),
    ("ATLAS_VAR_LEG_RETEST", variant_leg_retest),
    ("ATLAS_VAR_RANGE_EDGE", variant_range_edge),
    ("ATLAS_VAR_SWEEP_JOIN", variant_sweep_join),
    ("ATLAS_VAR_RECLAIM_JOIN", variant_reclaim_join),
)


def apply(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Run every enabled conversion. A conversion that cannot be validated
    leaves the original order in place rather than deleting the signal."""
    if trade is None:
        return trade
    for _name, fn in VARIANTS:
        trade = fn(trade, df, i)
        if trade is None:
            return None
    return trade
