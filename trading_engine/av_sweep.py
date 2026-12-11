"""
av_sweep.py — A/V Liquidity Sweep → New Opposite A/V → Retest Strategy

CORE IDEA:
  Find an A/V level. Wait for price to sweep it and reject.
  Identify the new opposite local A/V created by the reaction.
  Wait for price to retest that new level. Enter.

This is a STANDALONE strategy. It does NOT depend on CRT or APA.
It can receive bonus confluence from CRT/APA if they happen to agree.

Design:
  - Simple state machine
  - Minimal conditions
  - Structural SL/TP
  - Rejection funnel logging
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Tuple
import os

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════
# STATE MACHINE
# ═══════════════════════════════════════════════════════════════════════════

# Census sink for the v47j rejection-measure audit. Inert unless
# ATLAS_AV_REJ_CENSUS=1 is set; drained by probe_av_rej_census.py.
_REJ_CENSUS = []
# v47j attribution counters: is FLAT_RETEST failing to FIRE, or is the
# census hook simply not wired? These answer different problems and the
# difference decides whether the concept is missing or merely inert.
_AV_FLAT_STATS = {"calls": 0, "bars": 0, "levels": 0, "in_band": 0,
                  "touching": 0, "candidates": 0}

class AVState(Enum):
    NONE = "NONE"
    LEVEL_FOUND = "LEVEL_FOUND"
    SWEEP_DETECTED = "SWEEP_DETECTED"
    RECLAIMED = "RECLAIMED"
    NEW_AV_FORMED = "NEW_AV_FORMED"
    WAITING_RETEST = "WAITING_RETEST"
    READY = "READY"
    TRIGGERED = "TRIGGERED"
    INVALIDATED = "INVALIDATED"
    EXPIRED = "EXPIRED"


@dataclass
class AVCandidate:
    """Single A/V sweep candidate."""
    direction: str              # LONG or SHORT
    state: AVState = AVState.NONE
    created_bar: int = 0
    updated_bar: int = 0
    bars_alive: int = 0

    # Original level that was swept
    original_level: float = 0.0
    original_type: str = ""     # "A" or "V"

    # Sweep info
    sweep_bar: int = 0
    sweep_price: float = 0.0    # extreme price of the sweep
    sweep_depth_atr: float = 0.0

    # Reclaim info
    reclaim_bar: int = 0
    reclaim_price: float = 0.0

    # New opposite level (the actual entry zone)
    new_level: float = 0.0
    new_level_bar: int = 0
    new_level_type: str = ""    # "V" (bullish) or "A" (bearish)
    new_level_zone_top: float = 0.0
    new_level_zone_bot: float = 0.0

    # Entry info
    entry_price: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    rr: float = 0.0

    # Evidence
    rejection_quality: float = 0.0
    sweep_quality: float = 0.0
    structure_quality: float = 0.0
    htf_aligned: bool = False
    bonus_score: float = 0.0    # CRT/APA/BOS/etc confluence bonus

    # FM4: adaptive candlestick trigger evidence at the retest bar
    candle_trigger: str = "NONE"
    candle_trigger_strength: float = 0.0

    # Shared turning-point state evidence (Sep 21)
    tp_state: str = ""
    tp_confidence: float = 0.0

    # Rejection reason
    rejection_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "direction": self.direction,
            "state": self.state.value,
            "original_level": self.original_level,
            "original_type": self.original_type,
            "sweep_price": self.sweep_price,
            "sweep_depth_atr": self.sweep_depth_atr,
            "new_level": self.new_level,
            "new_level_type": self.new_level_type,
            "entry_price": self.entry_price,
            "sl": self.sl,
            "tp": self.tp,
            "rr": self.rr,
            "rejection_quality": self.rejection_quality,
            "sweep_quality": self.sweep_quality,
            "bars_alive": self.bars_alive,
            "htf_aligned": self.htf_aligned,
            "bonus_score": self.bonus_score,
            "candle_trigger": self.candle_trigger,
            "candle_trigger_strength": self.candle_trigger_strength,
            "tp_state": self.tp_state,
            "tp_confidence": self.tp_confidence,
        }


# ═══════════════════════════════════════════════════════════════════════════
# DETECTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def _find_av_levels(registry, bar: int, atr: float = 1.0) -> List[Tuple[str, float, float, str]]:
    """Find active A/V levels from the registry, deduplicated.
    
    Returns list of (level_id, price, zone_top, level_type_str).
    Deduplicates by price (within 0.1 ATR) — keeps highest quality.

    REVERTED Sep 25 (iteration-loop regression gate): an ATR-relative dedup
    (0.35 ATR) + 20-level cap was measured on Sep 18 and REGRESSED the day
    (WR 53.3->46.7, PnL +122.22->+107.86, MaxDD 12.42->20.00): the newly
    visible levels let two GRINDING-context fades ship with SHARP-grade
    timing (05:15 grind-top retrace short; 06:30 pre-top short stop-hunted
    before the real 09:00 ride). The supply fix is CORRECT (the fixed $0.5
    dedup contradicts this docstring and starved the funnel 22%) but it is
    only safe TOGETHER with variant-aware trigger patience (build prompt
    SHARP vs GRINDING) — next iteration, calibrated across days first.
    """
    if registry is None:
        return []
    
    raw = []
    for lid, level in registry.levels.items():
        if level.invalidated:
            continue
        if level.lifecycle.value in ("BROKEN", "INVALID"):
            continue
        if level.level_type.value not in ("A", "V"):
            continue
        if level.formed_bar > bar:
            continue
        raw.append((lid, level.price, level.zone_top, level.level_type.value, level.quality))
    
    # Sort by quality descending
    raw.sort(key=lambda x: x[4], reverse=True)
    
    # Deduplicate: keep one per price cluster (within 0.5 ATR)
    results = []
    seen_prices = []
    for lid, price, zt, lt, q in raw:
        is_dup = any(abs(price - sp) < 0.5 for sp in seen_prices)
        if not is_dup:
            results.append((lid, price, zt, lt))
            seen_prices.append(price)
        if len(results) >= 10:
            break
    
    return results


def _raw_av_levels(df: pd.DataFrame, bar: int, atr: float = 1.0,
                   look: int = 48) -> List[Tuple[str, float, float, str]]:
    """Recent confirmed swing highs/lows, independent of registry lifecycle.

    The registry invalidates an A/V the moment price sweeps it.  That is
    correct for an active support/resistance map, but the A/V strategy needs
    the swept level as the ORIGIN of the setup: sweep -> new opposite level ->
    retest.  If the origin is deleted on the sweep bar, `_recent_sweep` can
    only ever see a sweep on the same bar and no state machine can form.
    These raw pivots are only candidates for the sweep lookup; the active
    registry levels still supply the quality/zone data and take priority.
    """
    if df is None or bar < 3 or atr <= 0:
        return []
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    start = max(2, int(bar) - int(look))
    stop = min(int(bar), len(df) - 1)
    out = []
    for j in range(start, stop):
        if hi[j] > hi[j - 1] and hi[j] > hi[j + 1]:
            out.append((f"rawA{j}", float(hi[j]), float(hi[j]) + 0.30 * atr, "A"))
        if lo[j] < lo[j - 1] and lo[j] < lo[j + 1]:
            out.append((f"rawV{j}", float(lo[j]), float(lo[j]) - 0.30 * atr, "V"))
    return out


def _detect_sweep(df: pd.DataFrame, bar: int, level_price: float,
                  direction: str, atr: float) -> Optional[dict]:
    """Detect a sweep of `level_price` on ONE closed bar.

    A-level (resistance) swept from above: high > level + buffer, close below
    -> SHORT (the breakout failed).  V-level (support) swept from below:
    low < level - buffer, close above -> LONG (the breakdown failed).

    Returns dict with sweep info if detected, None otherwise.
    """
    if bar < 0 or bar >= len(df):
        return None
    
    hi = float(df["high"].iloc[bar])
    lo = float(df["low"].iloc[bar])
    cl = float(df["close"].iloc[bar])
    op = float(df["open"].iloc[bar])
    
    buf = max(0.10 * atr, 0.5)  # minimum buffer for sweep detection
    
    if direction == "SHORT":
        # A-level (resistance) swept: price trades above it and closes back
        # below.  A failed breakout above resistance is a SHORT, not a long.
        if hi > level_price + buf and cl < level_price:
            sweep_depth = (hi - level_price) / atr if atr > 0 else 0
            # Rejection quality: how far did price reject from the sweep?
            rejection = (hi - cl) / max(hi - lo, 1e-9)
            return {
                "sweep_bar": bar,
                "sweep_price": hi,
                "sweep_depth_atr": sweep_depth,
                "rejection_quality": float(np.clip(rejection, 0, 1)),
            }
    else:
        # V-level (support) swept: price trades below it and closes back
        # above.  A failed breakdown below support is a LONG.
        if lo < level_price - buf and cl > level_price:
            sweep_depth = (level_price - lo) / atr if atr > 0 else 0
            rejection = (cl - lo) / max(hi - lo, 1e-9)
            return {
                "sweep_bar": bar,
                "sweep_price": lo,
                "sweep_depth_atr": sweep_depth,
                "rejection_quality": float(np.clip(rejection, 0, 1)),
            }
    
    return None


# A sweep is an EVENT, not a one-bar condition.  The strategy is: sweep ->
# new opposite A/V forms on the reaction -> retest that new level.  Checking
# only the decision bar made the state machine impossible: the sweep bar and
# the retest bar are never the same bar, so the path could not fire.  Keep a
# short causal lookback for the most recent sweep and build the state from it.
SWEEP_LOOKBACK_BARS = 12


def _recent_sweep(df: pd.DataFrame, bar: int, level_price: float,
                  direction: str, atr: float,
                  lookback: int = SWEEP_LOOKBACK_BARS) -> Optional[dict]:
    """Most recent sweep of this level at or before `bar` (no future bars)."""
    floor = max(0, int(bar) - max(1, int(lookback)))
    for s in range(int(bar), floor - 1, -1):
        info = _detect_sweep(df, s, level_price, direction, atr)
        if info is not None:
            return info
    return None


def _find_new_opposite_av(df: pd.DataFrame, bar: int, direction: str,
                          atr: float, lookback: int = 15,
                          sweep_bar: Optional[int] = None,
                          sweep_price: Optional[float] = None) -> Optional[dict]:
    """The NEW opposite local A/V created by the reaction to the sweep.
    
    For a LONG (V support swept): the reaction makes a higher low (new V).
    For a SHORT (A resistance swept): the reaction makes a lower high (new A).
    
    The old code searched the whole prior window and picked the LOWEST low /
    HIGHEST high.  That is almost always the sweep extreme itself, so the
    "new opposite level" was the level that had just been swept and the entry
    was parked at a price the reaction had already left.  A new level must form
    AFTER the sweep, and the operative one is the most recent confirmed pivot.
    Only pivots with both neighbouring bars closed (j+1 <= bar) are used.
    """
    if bar < 3 or bar >= len(df):
        return None
    
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    
    start = max(1, (int(sweep_bar) + 1) if sweep_bar is not None else (bar - lookback))
    if start >= bar:
        return None
    
    if direction == "LONG":
        candidates = []
        for j in range(start, min(bar + 1, len(df) - 1)):
            if lo[j] < lo[j - 1] and lo[j] < lo[j + 1]:
                candidates.append((j, lo[j]))
        # A genuinely new V is a HIGHER low than the sweep extreme.
        higher = [c for c in candidates
                  if sweep_price is None or c[1] > float(sweep_price) + 1e-9]
        # A pivot BELOW the swept low is not "the new higher low"; it is the
        # old support being displaced.  Never fall back to it: use the reaction
        # low since the sweep, and let the sweep-holds guard reject displacement.
        if higher:
            best = max(higher, key=lambda x: x[0])  # most recent pivot
        else:
            if start >= bar:
                return None
            _lo = lo[start:bar]
            k = start + int(np.argmin(_lo))
            best = (k, float(lo[k]))
        if (sweep_price is not None
                and best[1] <= float(sweep_price) + 1e-9):
            return None
        return {
            "new_level": best[1],
            "new_level_bar": best[0],
            "new_level_type": "V",
            "zone_top": best[1] + 0.30 * atr,
            "zone_bot": best[1] - 0.30 * atr,
        }
    
    candidates = []
    for j in range(start, min(bar + 1, len(df) - 1)):
        if hi[j] > hi[j - 1] and hi[j] > hi[j + 1]:
            candidates.append((j, hi[j]))
    # A genuinely new A is a LOWER high than the sweep extreme.
    lower = [c for c in candidates
             if sweep_price is None or c[1] < float(sweep_price) - 1e-9]
    # A pivot ABOVE the swept high is displacement through the old level, not
    # the reaction's lower high.  Use the reaction high since the sweep instead.
    if lower:
        best = max(lower, key=lambda x: x[0])  # most recent pivot
    else:
        if start >= bar:
            return None
        _hi = hi[start:bar]
        k = start + int(np.argmax(_hi))
        best = (k, float(hi[k]))
    if (sweep_price is not None
            and best[1] >= float(sweep_price) - 1e-9):
        return None
    return {
        "new_level": best[1],
        "new_level_bar": best[0],
        "new_level_type": "A",
        "zone_top": best[1] + 0.30 * atr,
        "zone_bot": best[1] - 0.30 * atr,
    }


def _check_retest(df: pd.DataFrame, bar: int, new_level: float,
                  zone_top: float, zone_bot: float,
                  direction: str, atr: float = 1.0) -> bool:
    """Check if price retested the new level at this bar.
    
    For LONG: price low enters the V zone (or within tolerance)
    For SHORT: price high enters the A zone (or within tolerance)
    
    Tolerance: allow retest if price is within 0.3 ATR of the zone edge.
    This prevents missing retests where price briefly touches the zone.
    """
    if bar < 0 or bar >= len(df):
        return False
    
    lo = float(df["low"].iloc[bar])
    hi = float(df["high"].iloc[bar])
    cl = float(df["close"].iloc[bar])
    
    # A retest is a TAP, not a price somewhere near the zone.  The old
    # 0.30-ATR envelope let a quote fire almost three points early and then
    # call it a retest.  The wick must trade the zone; the close must not
    # accept through the far side.
    tol = 0.08 * atr
    
    if direction == "LONG":
        return (lo <= zone_top + tol) and (cl >= zone_bot)
    else:
        return (hi >= zone_bot - tol) and (cl <= zone_top)


def _compute_entry_sl_tp_one(df: pd.DataFrame, bar: int, direction: str,
                             new_level: float, zone_top: float, zone_bot: float,
                             atr: float, registry=None,
                             new_level_bar: Optional[int] = None,
                             entry_override: Optional[float] = None) -> Optional[dict]:
    """Compute entry, SL, and TP for the A/V sweep setup.
    
    Entry: at the new level zone
    SL: beyond the structural invalidation
    TP: next meaningful opposing level
    """
    if bar < 0 or bar >= len(df):
        return None
    
    cl = float(df["close"].iloc[bar])
    hi_b = float(df["high"].iloc[bar])
    lo_b = float(df["low"].iloc[bar])
    
    # FIX D — news-scale REASSESS: a trigger bar of 1.8x ATR range is
    # news chaos; no structural stop survives it. Skip (spec section 29).
    if atr > 0 and (hi_b - lo_b) >= 1.8 * atr:
        return None
    
    # Entry: the NEAR EDGE of the retest zone, never its body midpoint.
    # A trader who wants the fill quotes the first price the retrace reaches;
    # if price is already inside the space, the market itself is the only
    # honest fill. If it has left the space, rest at the edge and let it come
    # back (no chase).
    if entry_override is not None:
        entry = float(entry_override)
    else:
        if direction == "LONG":
            entry = min(zone_top, cl)
        else:
            entry = max(zone_bot, cl)

        # A zone price has already LEFT is spent, not a future retest target.
        # The old geometry parked the quote at the zone edge and waited for a
        # retrace that the tape says is not owed (Nov 18 10:00: quote 3778.08,
        # price topped at 3774.30 and ran to 3742).  When the last three closes
        # show the market has departed the zone, take the nearer tape -- still
        # on the retrace side of the close -- and keep the structural stop.
        _departed = 0
        for _j in range(max(0, bar - 2), bar + 1):
            _cj = float(df["close"].iloc[_j])
            if direction == "SHORT" and (zone_bot - _cj) >= 0.05 * atr:
                _departed += 1
            elif direction == "LONG" and (_cj - zone_top) >= 0.05 * atr:
                _departed += 1
        # The CURRENT close is the freshest evidence.  Waiting for two of
        # three closes let a one-bar sweep-and-leave (Sep 24 05:30: close 7.8
        # pts below the new A zone) quote the old zone edge 8 pts above the
        # tape, where the first support was only 1R away and the trade died.
        _close_beyond = (
            (direction == "SHORT" and (zone_bot - cl) >= 0.05 * atr)
            or (direction == "LONG" and (cl - zone_top) >= 0.05 * atr))
        if _close_beyond:
            _departed = max(_departed, 1)
        if _departed >= 2 or (_close_beyond and _departed >= 1):
            _cap = 0.20 * atr
            if direction == "SHORT" and entry - cl > _cap:
                entry = cl + _cap
            elif direction == "LONG" and cl - entry > _cap:
                entry = cl - _cap
    

    
    # SL: beyond the zone (structural invalidation) with VOLATILITY-AWARE buffer
    # FM1 fix: fixed 0.15*atr hair got clipped by pre-move volatility spikes
    # (Sep 8 losses #1/#2/#6/#20/#25 had MAE 1.5-6.0R with MFE up to 6.3R).
    _fast, _slow, _exp = _vol_state(df, bar)
    _sl_buf = _vol_aware_sl_buffer(atr, _fast, _exp)
    if direction == "LONG":
        sl = zone_bot - _sl_buf  # below the V zone
        # AUDIT FIX (Sep 21, L1 forensics): the ±0.30*ATR band is a RETEST
        # envelope, not the edge the thesis stands on. L1: zone_bot 4290.90
        # + 0.93 buffer = 4291.83 sat 7.4 pts ABOVE the 03:30 V extreme
        # (4284.40); the normal 05:15 higher-low flush (4285.50) killed the
        # trade before the +16 pt leg it was designed to ride. The thesis
        # dies only BELOW the reactive extreme. Extend the anchor to the
        # lowest recent low (the sweep/print that formed the level) + the
        # same buffer. Honest: risk recomputed, RR re-gated downstream.
        # FLAT RETEST IS NOT ACTIVE (v47r). The bare `lo`/`hi` that used to
        # appear here was a real NameError: this function raised on EVERY
        # call, so the half-formed FLAT RETEST branch had never once produced
        # a candidate, and every previous "zero candidates" census was an
        # artifact of the crash rather than a measurement.
        #
        # The bug was fixed and unit-tested (returns a candidate, no NameError).
        # It was then measured on the full five-day corpus and REGRESSED
        # -73.63:
        #
        #     sep17 +398.29  control, held exactly   sep18  144.21  -35.42
        #     sep28  +73.47  unchanged                sep29   76.29  -36.90
        #     sep30  +13.82  -1.31                    corpus  706.08 vs 779.71
        #
        # A route that has never traded carries no evidence, and switching it
        # on for the first time produced a loss -- so it stays off. The bug
        # fix is kept rather than reverted because the bug is real and the next
        # person to enable this route will need it fixed.
        #
        # To enable deliberately: set ATLAS_FLAT_RETEST=1, then re-run the
        # full corpus AND match its four entries against the benchmark corpus
        # before believing any result from it.
        # Anchor the invalidation to the NEW level's own reaction, not to
        # the old sweep.  A 5-bar min often reaches back into the sweep
        # extreme and produces a 2-ATR stop for a 0.3-ATR retest -- the
        # trade then either gets vetoed by the band or pays a stop far
        # wider than the thesis.  The level formed at `new_level_bar`;
        # only lows from that bar onward are its structure.
        _lo_arr = df["low"].to_numpy(float)
        _floor_i = int(new_level_bar) if new_level_bar is not None else max(0, bar - 5)
        _floor_i = max(0, min(_floor_i, bar))
        _recent_lo = float(np.min(_lo_arr[_floor_i: bar + 1]))
        if _recent_lo < zone_bot:
            _ext_sl = _recent_lo - _sl_buf
            if _ext_sl < sl:
                sl = _ext_sl
        # TP: next opposing level or swing high
        tp = _find_next_target(df, bar, direction, entry, atr, registry)
    else:
        sl = zone_top + _sl_buf  # above the A zone
        # AUDIT FIX (mirror of the LONG side): anchor beyond the reactive
        # HIGH that formed the A level, not the retest envelope edge.
        # Mirror: only highs from the NEW A level onward define its risk.
        _hi_arr = df["high"].to_numpy(float)
        _ceil_i = int(new_level_bar) if new_level_bar is not None else max(0, bar - 5)
        _ceil_i = max(0, min(_ceil_i, bar))
        _recent_hi = float(np.max(_hi_arr[_ceil_i: bar + 1]))
        if _recent_hi > zone_top:
            _ext_sl = _recent_hi + _sl_buf
            if _ext_sl > sl:
                sl = _ext_sl
        tp = _find_next_target(df, bar, direction, entry, atr, registry)
    
    if tp is None or abs(entry - sl) < 1e-9:
        return None
    # Geometry sign is not optional: a LONG target below entry (or a SHORT
    # target above it) is not a target, it is the other trade.  The old
    # abs() hid exactly that inversion.
    s = 1.0 if direction == "LONG" else -1.0
    if (tp - entry) * s <= 0 or (entry - sl) * s <= 0:
        return None
    
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    rr = reward / risk if risk > 0 else 0
    
    if rr < 1.2:  # minimum RR threshold (structural fallback contract)
        return None
    
    return {
        "entry_price": entry,
        "sl": sl,
        "tp": tp,
        "rr": rr,
    }


def _compute_entry_sl_tp(df: pd.DataFrame, bar: int, direction: str,
                         new_level: float, zone_top: float, zone_bot: float,
                         atr: float, registry=None,
                         new_level_bar: Optional[int] = None) -> Optional[dict]:
    """Quote the retest edge, but do not wait for a pullback already refused.

    Two honest quotes are possible: the zone edge (best price, needs a
    retrace) and the nearer tape (worse price, higher fill odds).  The old
    code always moved to the nearer tape once the close had left the zone,
    which on Sep 24 05:30 put the short 8 pts late with only 0.7R to the first
    support.  Quote both, then keep the nearer one only when the edge is more
    than half an ATR away AND the nearer quote still pays 1.2R.  Otherwise the
    edge quote is the trade; if neither pays, there is no trade.
    """
    if bar < 0 or bar >= len(df):
        return None
    cl = float(df["close"].iloc[bar])
    edge = min(zone_top, cl) if direction == "LONG" else max(zone_bot, cl)
    edge_geo = _compute_entry_sl_tp_one(
        df, bar, direction, new_level, zone_top, zone_bot, atr, registry,
        new_level_bar, entry_override=edge)
    _departed = 0
    for _j in range(max(0, bar - 2), bar + 1):
        _cj = float(df["close"].iloc[_j])
        if direction == "SHORT" and (zone_bot - _cj) >= 0.05 * atr:
            _departed += 1
        elif direction == "LONG" and (_cj - zone_top) >= 0.05 * atr:
            _departed += 1
    _close_beyond = (
        (direction == "SHORT" and (zone_bot - cl) >= 0.05 * atr)
        or (direction == "LONG" and (cl - zone_top) >= 0.05 * atr))
    # Candidate quotes, nearest to the tape first: the user's rule is to take
    # the closer entry when the level has already been used, but only if it
    # still pays.  Sep 24 05:30 showed why one extreme is not enough: the near
    # quote paid 0.71R, the edge quote had a 3.9-pt support 1R ahead, and the
    # midpoint 4286.2 paid 1.3R.  Quote the middle rather than skipping a real
    # level or paying for a quote with no room.
    quotes = []
    if _departed >= 2 or _close_beyond:
        cap = 0.20 * atr
        _near = cl - cap if direction == "LONG" else cl + cap
        if abs(edge - cl) > abs(_near - cl) + 1e-9:
            quotes.append(_near)
        _mid = 0.5 * (edge + cl)
        if abs(edge - cl) > 0.50 * atr:
            quotes.append(_mid)
    quotes.append(edge)
    _seen = []
    for q in quotes:
        if any(abs(q - p) < 1e-9 for p in _seen):
            continue
        _seen.append(q)
        geo = _compute_entry_sl_tp_one(
            df, bar, direction, new_level, zone_top, zone_bot, atr, registry,
            new_level_bar, entry_override=q)
        if geo is not None and float(geo.get("rr", 0)) >= 1.2:
            return geo
    return edge_geo


def _find_next_target(df: pd.DataFrame, bar: int, direction: str,
                      entry: float, atr: float, registry=None) -> Optional[float]:
    """No-lookahead target selection (HONESTY FIX, Sep 21).

    The old version scanned bars bar+1..bar+30 — FUTURE bars — so the
    backtest placed TPs at prices the chart was already destined to touch.
    That manufactured the AV instant-fill "wins" (bars=1, MFE=0.00) and
    made every loss look like bad luck. Live trading has no future bars:
    this rewrite reads only what a live trader could see at `bar`:
      1. Registry A/V structure in the trade direction (formed <= bar),
      2. Prior confirmed swing extremes within the lookback (bars <= bar),
      3. Fallback entry ± 1.5 ATR (identical to the old live fallback).
    """
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    n = len(df)

    # 1. Registry structure nearest to entry in the trade direction
    if registry is not None:
        best_t = None
        try:
            for lvl in registry.levels.values():
                if lvl.invalidated or lvl.formed_bar > bar:
                    continue
                lt = lvl.level_type.value
                p = float(lvl.price)
                # The target is the NEXT OPPOSING structure, not the same-
                # side level.  A long after an A-sweep runs into the next A
                # (resistance); a short after a V-sweep runs into the next V
                # (support).  Using V above a long and A below a short put
                # the "target" on the wrong side of the entry.
                if direction == "LONG" and lt == "A" and p > entry + 0.75 * atr:
                    if best_t is None or p < best_t:
                        best_t = p
                elif direction == "SHORT" and lt == "V" and p < entry - 0.75 * atr:
                    if best_t is None or p > best_t:
                        best_t = p
        except Exception:
            best_t = None
        if best_t is not None:
            return best_t

    # 2. Prior confirmed swing extreme in the lookback window (bars <= bar).
    # Pivot at j is confirmed by bar j+1 — allowed because j <= bar-1,
    # so j+1 <= bar (closed). Scan from the most recent bar backwards and
    # take the FIRST qualifying pivot = the nearest prior structure.
    start = max(2, bar - 30)
    if direction == "LONG":
        # LONG target = the nearest prior swing HIGH (ceiling) above entry.
        for j in range(bar - 1, start - 1, -1):
            if j >= 1 and j + 1 <= bar and hi[j] > hi[j - 1] and hi[j] > hi[j + 1] \
               and hi[j] > entry + 0.75 * atr:
                return float(hi[j])
        return entry + 1.5 * atr
    else:
        # SHORT target = the nearest prior swing LOW (floor) below entry.
        for j in range(bar - 1, start - 1, -1):
            if j >= 1 and j + 1 <= bar and lo[j] < lo[j - 1] and lo[j] < lo[j + 1] \
               and lo[j] < entry - 0.75 * atr:
                return float(lo[j])
        return entry - 1.5 * atr


# ═══════════════════════════════════════════════════════════════════════════
# VOLATILITY-AWARE SL + CANDLESTICK TRIGGERS (Sep 8 loss fixes)
# ═══════════════════════════════════════════════════════════════════════════

def _vol_state(df: pd.DataFrame, bar: int):
    """Return (fast_range, slow_range, expansion_ratio).

    fast = avg bar range over last 3 bars (the volatility that is HERE now)
    slow = avg bar range over last 20 bars (baseline volatility)
    expansion > 1.3 means a volatility spike is in progress — the pre-move
    churn that tight structural SLs do not survive.
    """
    hi = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    n = len(df)
    lo_i = max(0, bar - 2)
    fast = float(np.mean(hi[lo_i:bar + 1] - lo[lo_i:bar + 1]))
    lo_s = max(0, bar - 19)
    slow = float(np.mean(hi[lo_s:bar + 1] - lo[lo_s:bar + 1])) or 1e-9
    return fast, slow, fast / slow


def _vol_aware_sl_buffer(atr: float, fast: float, expansion: float) -> float:
    """SL buffer that accounts for pre-move volatility.

    Base: 0.15 ATR (original structural hair).
    When volatility expands, widen toward 0.45 * fast_range so the stop sits
    beyond the expected volatility spike, not inside it. Capped so SL never
    becomes absurd (> 0.6 ATR).
    """
    base = 0.15 * atr
    vol_buffer = 0.35 * fast * float(np.clip(expansion, 1.0, 2.0))
    return float(min(max(base, vol_buffer), 0.60 * atr))


def _candle_trigger(df: pd.DataFrame, bar: int, direction: str) -> tuple:
    """Adaptive candlestick entry trigger — reuses the behavioral concepts of
    CandlestickGeometryEngine (rejection / acceptance / momentum / exhaustion /
    compression->expansion) in lightweight closed-bar form.

    Returns (trigger_name, strength 0..1, detail_dict).
    """
    if bar < 4:
        return ("NONE", 0.0, {})
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    hi, lo_, op, cl = h[bar], l[bar], o[bar], c[bar]
    rng = max(hi - lo_, 1e-9)
    body = cl - op
    body_ratio = abs(body) / rng
    upper_wick = (hi - max(cl, op)) / rng
    lower_wick = (min(cl, op) - lo_) / rng
    detail = {}

    if direction == "LONG":
        rejection = lower_wick                       # wick rejected below
        acceptance = 1.0 if (body > 0 and body_ratio > 0.55) else body_ratio * 0.5
        momentum = max(0.0, body / rng) if body > 0 else 0.0
    else:
        rejection = upper_wick
        acceptance = 1.0 if (body < 0 and body_ratio > 0.55) else body_ratio * 0.5
        momentum = max(0.0, -body / rng) if body < 0 else 0.0

    # Exhaustion: 3-bar opposing momentum deceleration
    prev_dirs = []
    for j in range(bar - 3, bar):
        prev_dirs.append(c[j] - o[j])
    if direction == "LONG":
        opposing = [d for d in prev_dirs if d < 0]
        sizes = [abs(d) for d in prev_dirs]
        decel = (len(opposing) >= 2 and sizes[-1] < sizes[0])
    else:
        opposing = [d for d in prev_dirs if d > 0]
        sizes = [abs(d) for d in prev_dirs]
        decel = (len(opposing) >= 2 and sizes[-1] < sizes[0])
    exhaustion = 0.7 if decel else 0.0

    # Compression -> expansion: tight prior bars then current bar expands
    _, slow, _ = _vol_state(df, bar)
    prior_ranges = [h[j] - l[j] for j in range(bar - 3, bar)]
    compressed = np.mean(prior_ranges) < 0.7 * slow if prior_ranges else False
    expansion_now = (hi - lo_) > 1.2 * slow
    comp_exp = 0.6 if (compressed and expansion_now) else 0.0

    detail = dict(rejection=round(rejection, 2), acceptance=round(acceptance, 2),
                  momentum=round(momentum, 2), exhaustion=exhaustion,
                  compression_expansion=comp_exp)

    # Strength = best evidence available (behavioral, not binary)
    strength = max(rejection, acceptance * 0.9, momentum * 0.8,
                   exhaustion, comp_exp)
    name = "REJECTION" if strength == rejection and rejection > 0 else (
           "EXHAUSTION" if strength == exhaustion and exhaustion > 0 else (
           "ACCEPTANCE" if acceptance * 0.9 >= strength * 0.9 and acceptance > 0.5 else (
           "MOMENTUM" if momentum > 0.5 else "WEAK")))
    return (name, float(np.clip(strength, 0.0, 1.0)), detail)


def _grind_score(df: pd.DataFrame, bar: int, direction: str) -> float:
    """GRIND-score (Sep 25, variant calibration): how GRINDING (vs SHARP) is
    the market context at this candidate? Pure closed-bar geometry, reuses
    the G2/H2 conventions — no thresholds of its own, a continuous 0-1 read:

      1. fast/slow volatility (mean3 vs mean20 range) — LOW = compression
      2. 5-bar net ATR displacement (H2 convention) — LOW = no impulse
      3. mean5/mean20 absolute compression (H2 convention) — HIGH = vacuum

    SHARP = a fast, high-velocity climax with a visible sweep (build prompt):
    displacement is present, so grind falls. GRINDING = slow
    compression-into-reversal with no clean sweep: grind rises.
    """
    try:
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        n = len(df)
        if bar < 20:
            return 0.0
        def _mr(j):
            return float(hi[j]) - float(lo[j])
        mean20 = sum(_mr(j) for j in range(bar - 19, bar)) / 20.0
        if mean20 <= 0:
            return 0.0
        mean3 = sum(_mr(j) for j in range(bar - 2, bar + 1)) / 3.0
        fast = mean3 / mean20
        disp5 = abs(float(cl[bar]) - float(cl[bar - 5])) / mean20
        mean5 = sum(_mr(j) for j in range(bar - 4, bar + 1)) / 5.0
        comp5 = mean5 / mean20
        from math import exp
        _f = max(0.0, min(1.0, (0.75 - fast) / 0.45))
        _d = max(0.0, min(1.0, (2.0 - disp5) / 1.6))
        _c = max(0.0, min(1.0, (comp5 - 0.55) / 0.35))
        return float(1.0 - exp(-(_f + _d + _c) / 2.0))
    except Exception:
        return 0.0


def _sep9_gates(df: pd.DataFrame, bar: int, direction: str,
                entry: float, sl: float,
                trig_name: str, trig_strength: float) -> tuple:
    """Census wrapper around _sep9_gates_impl (Session 9 audit): records every
    verdict (gate name, pass/block, reason, bar, direction) to gate_census so
    the narrow-gates-vs-shared-TP overlap question is answerable with data.
    Zero behavior change — the impl result is returned untouched."""
    _ok, _tn, _ts, _why = _sep9_gates_impl(
        df, bar, direction, entry, sl, trig_name, trig_strength)
    try:
        from .gate_census import record_gate
        record_gate("sep9_gates", _ok, _why, df=df, bar=bar,
                    direction=direction, site="av_sweep._sep9_gates")
    except Exception:
        pass
    return _ok, _tn, _ts, _why


def _sep9_gates_impl(df: pd.DataFrame, bar: int, direction: str,
                     entry: float, sl: float,
                     trig_name: str, trig_strength: float) -> tuple:
    """Sep 9 per-loss gates (each loss diagnosed individually against its
    price path — see HANDOVER section 11.6). Returns (ok, trig_name,
    trig_strength, reason).

    E — never trade INTO an opposing momentum bar (#310, #361).
    F — volatility-scaled risk floor (#296/#301/#333/#338/#347/#356/#372).
    G — mature-move bounce guard for momentum entries (#369).
    """
    o = float(df["open"].iloc[bar]); c = float(df["close"].iloc[bar])
    h = float(df["high"].iloc[bar]); l = float(df["low"].iloc[bar])
    rng = max(h - l, 1e-9)
    body = c - o
    body_ratio = abs(body) / rng
    cpos = (c - l) / rng

    # E1 — exhaustion evidence is void when the trigger bar itself is a
    # strong expansion bar in the OPPOSITE direction of the trade.
    if trig_name == "EXHAUSTION":
        if (direction == "SHORT" and body > 0 and body_ratio >= 0.55) or \
           (direction == "LONG" and body < 0 and body_ratio >= 0.55):
            trig_name, trig_strength = "EXHAUSTION_VOIDED", 0.0

    # E2 — trigger bar closed at its extreme AGAINST the trade: the market
    # is still pushing the other way; there is no rejection to trade off.
    if (direction == "SHORT" and cpos >= 0.80 and body > 0 and body_ratio >= 0.50) or \
       (direction == "LONG" and cpos <= 0.20 and body < 0 and body_ratio >= 0.50):
        return (False, trig_name, trig_strength, "E_OPPOSING_CLOSE_EXTREME")

    # F — volatility-scaled risk floor: stop must sit outside the noise band
    # of recent bars (trigger bar excluded — it is the entry impulse).
    max_rng3 = max(
        float(df["high"].iloc[j]) - float(df["low"].iloc[j])
        for j in range(max(0, bar - 3), bar)
    ) if bar >= 1 else 0.0
    if max_rng3 > 0 and abs(entry - sl) < 0.60 * max_rng3:
        return (False, trig_name, trig_strength, "F_RISK_BELOW_NOISE")

    # H — dead-zone gate (relative form, #369-class): trigger bar barely
    # moved vs its own recent context AND closes inside the prior 3-bar
    # range — dead rotation, not a level test.
    if bar >= 3:
        _prev_rng = [float(df["high"].iloc[j]) - float(df["low"].iloc[j])
                     for j in range(bar - 3, bar)]
        _avg3 = sum(_prev_rng) / 3.0 if _prev_rng else 0.0
        _prior_hi = max(float(df["high"].iloc[j]) for j in range(bar - 3, bar))
        _prior_lo = min(float(df["low"].iloc[j]) for j in range(bar - 3, bar))
        if _avg3 > 0 and rng <= 0.35 * _avg3 and _prior_lo <= c <= _prior_hi:
            return (False, trig_name, trig_strength, "H_DEAD_ZONE")

        # H2 — ABSOLUTE compression dead-zone (#375): five consecutive
        # bars averaging a quarter of the normal range is a vacuum — no
        # level test can be meaningful inside it. Calibrated: loss bar 375
        # = 0.22, winner bar 376 (same zone, better entry) = 0.31.
        _w0 = max(0, bar - 19)
        _mean20 = sum(
            float(df["high"].iloc[j]) - float(df["low"].iloc[j])
            for j in range(_w0, bar)
        ) / max(1, bar - _w0)
        if _mean20 > 0:
            _mean5 = sum(
                float(df["high"].iloc[j]) - float(df["low"].iloc[j])
                for j in range(max(_w0, bar - 4), bar + 1)
            ) / min(5, bar - _w0 + 1)
            if _mean5 <= 0.25 * _mean20:
                return (False, trig_name, trig_strength, "H2_ABSOLUTE_DEAD_ZONE")

    # G — mature-move bounce guard, ALL triggers (G2, #369): >= 4 of the
    # last 6 closed bars (incl. trigger) already ran in trade direction AND
    # the trigger bar shut at the range extreme against the trade —
    # entering at the tip of an extended leg, bounce due. Calibrated:
    # loss #369 cpos=0.17 kills, winner #356 (ran=4 but cpos=0.66) keeps.
    sgn = 1.0 if direction == "LONG" else -1.0
    ran = sum(
        1 for j in range(max(0, bar - 5), bar + 1)
        if (float(df["close"].iloc[j]) - float(df["open"].iloc[j])) * sgn > 0
    )
    _at_extreme = (direction == "SHORT" and cpos <= 0.30) or \
                  (direction == "LONG" and cpos >= 0.70)
    if ran >= 4 and _at_extreme:
        return (False, trig_name, trig_strength, "G2_MATURE_MOVE")

    # J — unresolved-pullback gate (#303): the bot bought MID-pullback
    # after an expansion bar — mid-range close, entry far (>1.2x trigger
    # range) from the recent extreme, and an expansion bar (>= 1.3x mean20)
    # within the last 4 bars. The retracement hadn't resolved; the flush
    # came the next bar and the level-retest entry there won. Winners enter
    # AT the flushed level (far=False), so they survive.
    if bar >= 4:
        _w0j = max(0, bar - 19)
        _mean20j = sum(
            float(df["high"].iloc[j]) - float(df["low"].iloc[j])
            for j in range(_w0j, bar)
        ) / max(1, bar - _w0j)
        _exp4 = _mean20j > 0 and any(
            (float(df["high"].iloc[j]) - float(df["low"].iloc[j])) >= 1.3 * _mean20j
            for j in range(max(0, bar - 4), bar)
        )
        _extj = max(float(df["high"].iloc[j]) for j in range(bar - 3, bar)) if direction == "LONG" \
            else min(float(df["low"].iloc[j]) for j in range(bar - 3, bar))
        _farj = abs(entry - _extj) > 1.2 * rng
        _midj = 0.25 <= cpos <= 0.75
        if _exp4 and _farj and _midj:
            return (False, trig_name, trig_strength, "J_UNRESOLVED_PULLBACK")

    return (True, trig_name, trig_strength, "")


def _variant_patience_ok(df: pd.DataFrame, bar: int, direction: str,
                         trig_strength: float) -> tuple:
    """SHARP/GRINDING variant-aware trigger patience (build prompt: 'Two
    speeds, same underlying logic'; Sep 25 calibration protocol).

    The regression lesson (Sep 18 supply experiment): when supply fixes
    surfaced marginal levels, two GRINDING-context fades shipped with
    SHARP-grade single-bar timing. This gate restores what the context
    demands instead of what the supply allows:

      * grind <= AV_VARIANT_GRIND_MIN  -> SHARP regime: no requirement
        (continuity: behavior byte-identical to pre-variant)
      * grind >  MIN (GRINDING)        -> the trigger must be SUSTAINED:
        trig_strength >= AV_VARIANT_GRIND_PATIENCE (0.75: a high-quality
        rejection/acceptance trigger, not a WEAK momentum twitch)

    Behavioral, not binary: the requirement scales with context evidence
    (grind), never fires on SHARP contexts, and is recorded to the census
    so every verdict is auditable. Calibrated constants live in config.py.
    """
    try:
        # Calibration kill-switch: ATLAS_DISABLE_VARIANT=1 restores exact
        # pre-variant behavior (used to produce clean Phase-A baselines
        # while the gate exists in code).
        import os as _os
        if _os.environ.get("ATLAS_DISABLE_VARIANT"):
            return True, "", 0.0, "DISABLED"
        from .config import (AV_VARIANT_GRIND_MIN as _MIN,
                             AV_VARIANT_GRIND_PATIENCE as _PAT)
        g = _grind_score(df, bar, direction)
        if g <= _MIN:
            return True, f"SHARP g={g:.2f} trig={trig_strength:.2f}", g, "SHARP"
        ok = trig_strength >= _PAT
        reason = (f"GRIND_PASS g={g:.2f} trig={trig_strength:.2f}" if ok else
                  f"GRIND_PATIENCE g={g:.2f} trig={trig_strength:.2f} < {_PAT}")
        return ok, reason, g, "GRINDING"
    except Exception:
        return True, "", 0.0, "ERR"


# ═══════════════════════════════════════════════════════════════════════════
# MAIN UPDATE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def _tp_state_bonus(df: pd.DataFrame, bar: int, atr: float, direction: str) -> tuple:
    """TERMINAL-GEOMETRY BONUS via the shared turning-point state (Sep 21).

    Reuses the one shared state (leg/zone/exhaustion/trigger evidence) so
    A/V reads the SAME progressive read as CRT, baseline and swing — the
    completed-pattern recognition below stays the VALIDATION that the
    progressive read was correct, not the only trigger.

    Returns (bonus 0-0.15, evidence dict). BONUS ONLY — never a gate: a
    candidate that fails the state still goes through the funnel unchanged.
    """
    ev: dict = {}
    try:
        from .turning_point import read_turning_point
        tp = read_turning_point(df, bar, lookback=20)
        try:
            from .gate_census import record_tp_read
            record_tp_read(df, tp, bar=bar,
                           consumer="av_sweep._tp_state_bonus")
        except Exception:
            pass
    except Exception:
        return 0.0, ev
    if tp.get("state") in ("", "NO_FORMATION"):
        return 0.0, ev
    if str(tp.get("direction")) != str(direction):
        return 0.0, ev
    st = str(tp.get("state"))
    conf = float(tp.get("confidence", 0.0))
    bonus = 0.0
    if st in ("TERMINAL_ZONE", "REVERSAL_TRIGGER"):
        bonus = 0.15 if st == "REVERSAL_TRIGGER" else 0.10
    elif st == "EXHAUSTION_EVIDENCE":
        bonus = 0.06
    bonus *= float(np.clip(conf, 0.0, 1.0))
    ev = dict(tp_state=st, tp_confidence=round(conf, 3),
              tp_bottleneck=str(tp.get("transition", "")),
              tp_bonus=round(bonus, 3))

    # ── CHOCH CONFLUENCE BONUS (course upgrade, Sep 26) ────────────────────
    # An edge backed by real confluence is the course's high-confidence
    # climax; a thin one is the fake-ChoCH risk case. Bounded additive bonus
    # when the confluence supports THIS candidate's direction — never a
    # gate, never a new requirement (a thin read still trades, just without
    # the extra credit). GRINDING-context patience stays governed by the
    # existing variant gate — no double punishing of weak timing here.
    try:
        import os as _os
        if not _os.environ.get("ATLAS_DISABLE_CHOCH"):
            ch = tp.get("choch") or {}
            _ch_score = float(ch.get("score", 0.0))
            if _ch_score > 0.0:
                from .config import CHOCH_AV_BONUS as _CAB
                bonus += _CAB * _ch_score
                ev["choch_score"] = round(_ch_score, 3)
                ev["choch_verdict"] = str(ch.get("verdict", ""))
    except Exception:
        pass
    return float(np.clip(bonus, 0.0, 0.15)), ev


def _detect_flat_period_av(df: pd.DataFrame, bar: int, atr: float,
                          registry=None, htf_slope_pct: float = 0.5) -> List[dict]:
    """Detect A/V retest entries during flat periods (no CRT active).
    
    During flat periods, existing A/V levels act as support/resistance.
    When price approaches an A/V level and shows rejection, it's a valid entry.
    
    This is simpler than the full sweep+retest: just A/V proximity + rejection.
    """
    _AV_FLAT_STATS["calls"] += 1
    if bar < 3 or bar >= len(df) or registry is None:
        return []
    _AV_FLAT_STATS["bars"] += 1
    cl = float(df["close"].iloc[bar])
    hi = float(df["high"].iloc[bar])
    lo = float(df["low"].iloc[bar])
    op = float(df["open"].iloc[bar])
    
    candidates = []
    
    for lid, level in registry.levels.items():
        if level.invalidated:
            continue
        if level.lifecycle.value in ("BROKEN", "INVALID"):
            continue
        if level.level_type.value not in ("A", "V"):
            continue
        if level.formed_bar > bar:
            continue
        
        _AV_FLAT_STATS["levels"] += 1
        price = level.price
        zone_top = level.zone_top if hasattr(level, 'zone_top') else price + 0.30 * atr
        zone_bot = level.zone_bot if hasattr(level, 'zone_bot') else price - 0.30 * atr
        
        # Check if price is near this level (within 0.5 ATR)
        dist = abs(cl - price)
        if dist > 0.5 * atr:
            continue
        _AV_FLAT_STATS["in_band"] += 1
        
        # FIX A (flat path) — acceptance guard: if recent closes ACCEPTED
        # beyond the level with a large body, the level is broken, not
        # rejected — skip opposite-direction entries off it (loss #288).
        _acc_bad = False
        for _ab in range(max(0, bar - 2), bar + 1):
            _ao = float(df["open"].iloc[_ab])
            _ac = float(df["close"].iloc[_ab])
            _ah = float(df["high"].iloc[_ab])
            _al = float(df["low"].iloc[_ab])
            _arng = max(_ah - _al, 1e-9)
            if abs(_ac - _ao) / _arng < 0.60:
                continue
            _cpos = (_ac - _al) / _arng
            if level.level_type.value == "A" and _ac > price + 0.30 * atr \
               and _ac > _ao and _cpos >= 0.70:
                _acc_bad = True
                break
            if level.level_type.value == "V" and _ac < price - 0.30 * atr \
               and _ac < _ao and _cpos <= 0.30:
                _acc_bad = True
                break
        if _acc_bad:
            continue
        
        # Check for rejection at this level
        body = abs(cl - op)
        rng = max(hi - lo, 1e-9)
        body_ratio = body / rng

        # GENUINE-REJECTION MEASURE (v47j) — what this route was MEANT to
        # require, per its own concept: catch the bounce EARLY, once HALF the
        # A/V has formed and the probe has shown GENUINE rejection/exhaustion,
        # then trade the other half. "Genuine rejection" is a fact about the
        # probe: price was pushed THROUGH the level and came BACK. It is not
        # "the close is far from this bar's own extreme".
        #
        # `rejection` below has always been (cl - lo)/rng for a LONG and
        # (hi - cl)/rng for a SHORT — that measures the close's position inside
        # THIS bar's range, and it is satisfied by any bar that closes in the
        # favourable 70% of its range. That includes a bar that ran INTO the
        # level with momentum and never turned around. Measured on the
        # corpus (probe_av_geometry.py):
        #
        #     winners mean "rejection" 0.663   losers mean 0.705
        #
        # i.e. the score rises as the trade gets WORSE. On sep28 23:15 LONG
        # (-14.29) it read 0.907 on a bar whose level-side wick was 0.03 ATR:
        # price arrived at the V level and stalled exactly on it. That is an
        # arrival, not a rejection, and the number called it near-perfect.
        #
        # THE MEASURE BELOW IS THE WICK ON THE LEVEL SIDE, as a fraction of
        # the bar's range, which is what "price was pushed through and
        # rejected" actually looks like in the open. It is bounded 0..1 like
        # the field it replaces, is ATR-independent in spirit (range-normalised),
        # and is computed from the same OHLC the route already has.
        #
        # IMPORTANT SCOPE: `rejection_quality` (the value exported to the
        # scorer) is corrected. The `rejection > 0.3` GATE is deliberately
        # left reading its original variable, because changing what that
        # threshold measures would silently refuse trades on the strength of a
        # newly-invented number -- and three separate A/V separators have
        # already been falsified on this sample for exactly that reason.
        # Fixing a score that lies is safe. Re-deriving which trades exist is
        # not, and that has to earn its place on evidence first.
        _lvl_wick = ((min(op, cl) - lo) if level.level_type.value == "V"
                     else (hi - max(op, cl)))
        _genuine_rej = float(np.clip(_lvl_wick / rng, 0.0, 1.0)) if rng > 0 else 0.0
        _av_rej_census = os.environ.get("ATLAS_AV_REJ_CENSUS") == "1"

        if level.level_type.value == "A":
            # A-level = resistance: look for bearish rejection
            # Price touched zone and closed below
            if hi >= zone_bot and cl <= price:
                rejection = (hi - cl) / rng if rng > 0 else 0
                _trig_n, _trig_s, _trig_d = _candle_trigger(df, bar, "SHORT")
                _fast, _slow, _exp = _vol_state(df, bar)
                # Volatility-spike limit entry (user edge): when the bar spikes
                # with expanded range, expect a sharp reversal at the level —
                # stage a LIMIT at the level instead of entering at the close.
                _vol_spike = _exp > 1.4
                if _vol_spike and _trig_s < 0.4:
                    pass  # spike without rejection evidence — wait
                elif rejection > 0.3 or body_ratio < 0.4 or _trig_s >= 0.4:
                    # Entry: SHORT at zone (limit at level on vol spike)
                    entry = price if _vol_spike else price
                    sl = zone_top + _vol_aware_sl_buffer(atr, _fast, _exp)
                    # Target: next opposing level or swing low
                    tp = _find_next_target(df, bar, "SHORT", entry, atr)
                    if tp and entry > tp:
                        risk = sl - entry
                        reward = entry - tp
                        rr = reward / risk if risk > 0 else 0
                        _ok9, _trig_n, _trig_s, _why9 = _sep9_gates(
                            df, bar, "SHORT", entry, sl, _trig_n, _trig_s)
                        if not _ok9:
                            continue
                        # SHARP/GRINDING variant patience (build prompt)
                        _vok, _vwhy, _gsc, _vclass = _variant_patience_ok(
                            df, bar, "SHORT", _trig_s)
                        try:
                            from .gate_census import record_gate
                            record_gate("variant_patience", _vok, _vwhy,
                                        df=df, bar=bar, direction="SHORT",
                                        site=f"av_sweep.flat.{_vclass}")
                        except Exception:
                            pass
                        if not _vok:
                            continue
                        if rr >= 1.0:
                            candidates.append({
                                "direction": "SHORT",
                                "entry_price": entry,
                                "sl": sl,
                                "tp": tp,
                                "rr": rr,
                                "original_level": price,
                                "original_type": "A",
                                "sweep_price": hi,
                                "sweep_depth_atr": (hi - price) / atr if atr > 0 else 0,
                                "new_level": price,
                                "new_level_type": "A",
                                "rejection_quality": float(np.clip(_genuine_rej, 0, 1)),
                                "rejection_close_pos": float(np.clip(rejection, 0, 1)),
                                "bonus_score": (0.05 if htf_slope_pct < 0.55 else -0.10)
                                               + (0.05 if _trig_s >= 0.5 else 0),
                                "source": "FLAT_RETEST",
                                "candle_trigger": _trig_n,
                                "candle_trigger_strength": _trig_s,
                            })
        
        elif level.level_type.value == "V":
            # V-level = support: look for bullish rejection
            if lo <= zone_top and cl >= price:
                rejection = (cl - lo) / rng if rng > 0 else 0
                _trig_n, _trig_s, _trig_d = _candle_trigger(df, bar, "LONG")
                _fast, _slow, _exp = _vol_state(df, bar)
                _vol_spike = _exp > 1.4
                if _vol_spike and _trig_s < 0.4:
                    pass  # spike without rejection evidence — wait
                elif rejection > 0.3 or body_ratio < 0.4 or _trig_s >= 0.4:
                    entry = price
                    sl = zone_bot - _vol_aware_sl_buffer(atr, _fast, _exp)
                    tp = _find_next_target(df, bar, "LONG", entry, atr)
                    if tp and tp > entry:
                        risk = entry - sl
                        reward = tp - entry
                        rr = reward / risk if risk > 0 else 0
                        _ok9, _trig_n, _trig_s, _why9 = _sep9_gates(
                            df, bar, "LONG", entry, sl, _trig_n, _trig_s)
                        if not _ok9:
                            continue
                        # SHARP/GRINDING variant patience (build prompt)
                        _vok, _vwhy, _gsc, _vclass = _variant_patience_ok(
                            df, bar, "LONG", _trig_s)
                        try:
                            from .gate_census import record_gate
                            record_gate("variant_patience", _vok, _vwhy,
                                        df=df, bar=bar, direction="LONG",
                                        site=f"av_sweep.flat.{_vclass}")
                        except Exception:
                            pass
                        if not _vok:
                            continue
                        if rr >= 1.0:
                            candidates.append({
                                "direction": "LONG",
                                "entry_price": entry,
                                "sl": sl,
                                "tp": tp,
                                "rr": rr,
                                "original_level": price,
                                "original_type": "V",
                                "sweep_price": lo,
                                "sweep_depth_atr": (price - lo) / atr if atr > 0 else 0,
                                "new_level": price,
                                "new_level_type": "V",
                                "rejection_quality": float(np.clip(_genuine_rej, 0, 1)),
                                "rejection_close_pos": float(np.clip(rejection, 0, 1)),
                                "bonus_score": (0.05 if htf_slope_pct > 0.45 else -0.10)
                                               + (0.05 if _trig_s >= 0.5 else 0),
                                "source": "FLAT_RETEST",
                                "candle_trigger": _trig_n,
                                "candle_trigger_strength": _trig_s,
                            })
                if _av_rej_census:
                    _REJ_CENSUS.append((str(df["datetime"].iloc[bar]),
                                        "V", float(price), float(rejection),
                                        float(_genuine_rej), float(atr),
                                        "LONG"))
    
    _AV_FLAT_STATS["candidates"] += len(candidates)
    # Deduplicate: keep best RR per direction
    seen = {}
    for c in candidates:
        d = c["direction"]
        if d not in seen or c["rr"] > seen[d]["rr"]:
            seen[d] = c
    
    # Filter recently fired entries
    result = []
    for d, c in seen.items():
        key = (d, round(c["entry_price"], 1))
        is_fired = any(
            k[0] == d and abs(k[1] - c["entry_price"]) < 0.5 and bar - k[2] < 4
            for k in _av_fired_entries
        )
        if not is_fired:
            result.append(c)
            _av_fired_entries.add((d, round(c["entry_price"], 1), bar))
    
    # Clean old entries
    if len(_av_fired_entries) > 200:
        oldest = sorted(_av_fired_entries, key=lambda x: x[2])[:100]
        for k in oldest:
            _av_fired_entries.discard(k)
    
    return result


def _grind_pass(df: pd.DataFrame, bar: int, atr: float) -> Optional[dict]:
    """GRINDING climax variants (Sep 23 FIX F, 09:00 miss).

    A climax leg that never prints a wick-exhaustion bar: the leg extends
    by GRIND (12+ small overlapping bars, moderate net) and rolls over at
    the extreme on a SMALL bar, so the wick-exhaustion variants inside
    detect_half_leg_climax never see it (Sep 18 09:00: 12-bar window span
    3.35 ATR under the 07:45 high 4399.22, net +0.88 ATR, roll-over bar
    only 0.88 ATR — an ~8-9R short missed entirely). Detects the 12-bar
    grind window and anchors at the prior BODY structure (the retrace
    wick forms at the last with-trend body), SL beyond the WINDOW extreme
    + vol buffer. Adds the missing climax shape; removes nothing.
    """
    if bar < 14 or bar >= len(df) or atr <= 0:
        return None
    try:
        o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        c = df["close"].to_numpy(float)
    except Exception:
        return None
    hi_, lo_, op_, cl_ = h[bar], l[bar], o[bar], c[bar]
    rng_ = max(hi_ - lo_, 1e-9)
    cpos_ = (cl_ - lo_) / rng_
    _g_fast, _g_slow, _g_exp = _vol_state(df, bar)
    _buf = _vol_aware_sl_buffer(atr, _g_fast, _g_exp)

    def _tp_lookleft(direction: str, entry: float):
        # nearest prior body structure in the trade direction, min 1R away
        for _d in range(1, bar - 2):
            _j = bar - _d
            if direction == "SHORT":
                _lvl = max(o[_j], c[_j])
                if _lvl < entry - max(0.8 * atr, abs(entry - (hi_ + _buf)) * 1.0):
                    return _lvl
            else:
                _lvl = min(o[_j], c[_j])
                if _lvl > entry + max(0.8 * atr, abs((lo_ - _buf) - entry) * 1.0):
                    return _lvl
        return None

    def _variant(direction: str) -> Optional[dict]:
        _w = 12
        _gi = bar - _w
        _g_lo = float(np.min(l[_gi: bar + 1]))
        _g_hi = float(np.max(h[_gi: bar + 1]))
        _g_span = _g_hi - _g_lo
        if _g_span < 2.3 * atr:
            return None
        # THE FADE MUST BE AT THE EXTREME (Sep 23 empirics): a climax
        # reversal fades the day-session extreme, not a local 12-bar wiggle
        # deep inside the session range (Sep 18 losers faded 1.6-6.2 ATR
        # AWAY from the session extreme — 09:45/11:45/13:15/17:00, all
        # died; the winners faded AT it: 0.29-0.88 ATR).
        _s0 = max(0, bar - 95)
        if direction == "SHORT":
            _ses_ext = float(np.max(h[_s0: bar + 1]))
            if (cl_ + 0.0) < _ses_ext - 1.0 * atr:
                return None
        else:
            _ses_ext = float(np.min(l[_s0: bar + 1]))
            if cl_ > _ses_ext + 1.0 * atr:
                return None
        _g_net = cl_ - c[_gi]
        _g_cpos = (cl_ - _g_lo) / max(_g_span, 1e-9)
        # CLIMAX REQUIRES A LEFT-BEHIND EXTREME (Sep 23 empirics): the roll-
        # over read needs the window extreme to (a) BE the current bar's
        # read of a completed rejection, (b) have been left behind by a
        # recent pullback, or (c) have rolled over THIS bar. Fading at a
        # fresh mid-grind extreme (extreme = current bar, still making
        # highs) is knife-catching — 0W/4L on Sep 18 (05:00/11:45/17:00/
        # 09:45) vs the survivors: 09:00 (extreme left behind 5 bars),
        # 18:00 (rolled over THIS bar after a 1-bar-old extreme).
        _hi_age = bar - (_gi + int(np.argmax(h[_gi: bar + 1])))
        _lo_age = bar - (_gi + int(np.argmin(l[_gi: bar + 1])))
        if direction == "SHORT":
            if _hi_age == 0:
                # extreme IS the current bar: only a completed rollover
                # close (weak close, top 35%) counts — a strong close is
                # mid-grind continuation
                if _g_cpos < 0.65:
                    return None
                if cpos_ > 0.60:
                    return None
            elif not (_g_hi > hi_):
                # extreme NOT left behind and NOT current — still making
                # the window high inside a live grind: no reversal thesis
                return None
            if _hi_age > 8:
                return None   # stale window: climax played out long ago
            if _g_net < 0.8 * atr or _g_cpos < 0.65:
                return None
            # prior body TOP the grind overran → retrace-wick anchor
            _anchor = None
            for _d in range(1, _w + 1):
                _j = bar - _d
                _bt = max(o[_j], c[_j])
                if _g_hi > _bt > cl_:
                    _anchor = _bt
                    break
            _entry = _anchor if _anchor is not None else _g_hi - 0.12 * atr
            if _entry <= cl_:            # must rest ABOVE price
                return None
            _sl = _g_hi + _buf
            _tp = _tp_lookleft("SHORT", _entry) or (_entry - 2.5 * atr)
            _risk = abs(_entry - _sl)
            _rew = abs(_entry - _tp)
            _rr = _rew / _risk if _risk > 1e-9 else 0.0
            if _rr < 1.2:
                return None
            return dict(direction="SHORT", entry=round(_entry, 2),
                        sl=round(_sl, 2), tp=round(_tp, 2), rr=round(_rr, 3),
                        quality=min(0.9, _g_span / atr / 3.0),
                        leg_atr=round(_g_span / atr, 2),
                        climax_extreme=_g_hi, trigger="AV_CLIMAX_GRIND_A")
        # mirrored LONG: grinding DOWN into the window bottom
        if _lo_age == 0:
            if _g_cpos > 0.35:
                return None
            if cpos_ < 0.40:
                return None
        elif not (_g_lo < lo_):
            return None
        if _lo_age > 8:
            return None
        if _g_net > -0.8 * atr or _g_cpos > 0.35:
            return None
        _anchor = None
        for _d in range(1, _w + 1):
            _j = bar - _d
            _bb = min(o[_j], c[_j])
            if _g_lo < _bb < cl_:
                _anchor = _bb
                break
        _entry = _anchor if _anchor is not None else _g_lo + 0.12 * atr
        if _entry >= cl_:                # must rest BELOW price
            return None
        _sl = _g_lo - _buf
        _tp = _tp_lookleft("LONG", _entry) or (_entry + 2.5 * atr)
        _risk = abs(_sl - _entry)
        _rew = abs(_tp - _entry)
        _rr = _rew / _risk if _risk > 1e-9 else 0.0
        if _rr < 1.2:
            return None
        return dict(direction="LONG", entry=round(_entry, 2),
                    sl=round(_sl, 2), tp=round(_tp, 2), rr=round(_rr, 3),
                    quality=min(0.9, _g_span / atr / 3.0),
                    leg_atr=round(_g_span / atr, 2),
                    climax_extreme=_g_lo, trigger="AV_CLIMAX_GRIND_V")

    return _variant("SHORT") or _variant("LONG")


def detect_velocity_climax(df: pd.DataFrame, bar: int, atr: float) -> Optional[dict]:
    """VELOCITY CLIMAX variant (R8, Sep 27 audit — sep18 06:45 anatomy).

    The staircase climax: a near-vertical leg (>= 2.5 ATR net over 8 bars,
    ATR-relative — no fixed dollars) into fresh 8-bar extremes where NO
    single bar is an exhaustion bar (rng < 1.6 ATR) and no grind-window
    extreme is more than 2 bars old. The 09:00 grind pass catches the
    slow roll; THIS catches the fast one: bar prints the extreme with a
    STRONG close (momentum peak = where late chasers' stops stack), the
    first opposing body close is the entry trigger — staged as a LIMIT
    beyond the extreme (wick-body family), structural stop beyond the
    climax bar. The retrace-fill discipline keeps it from chasing.
    Continuous ATR-relative conditions; detection refined, nothing removed.
    """
    if bar < 14 or bar >= len(df) or atr <= 0:
        return None
    try:
        o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        c = df["close"].to_numpy(float)
        rng_b = h[bar] - l[bar]
        if rng_b >= 1.6 * atr:
            return None           # exhaustion-bar family: half-formed path owns it
        _ck_fast, _ck_slow, _ck_exp = _vol_state(df, bar)
        _buf = _vol_aware_sl_buffer(atr, _ck_fast, _ck_exp)

        def _tp_lookleft(direction: str, entry: float):
            for _d in range(1, bar - 2):
                _j = bar - _d
                if direction == "SHORT":
                    _bb = min(o[_j], c[_j])
                    if _bb < entry - 1.0 * atr:
                        return _bb
                else:
                    _bt = max(o[_j], c[_j])
                    if _bt > entry + 1.0 * atr:
                        return _bt
            return None

        def _variant(direction: str):
            w = 8
            s = max(0, bar - w + 1)
            net = c[bar] - c[s]
            if direction == "SHORT":
                if net < 2.5 * atr:
                    return None
                if h[bar] < float(np.max(h[s:bar + 1])) - 1e-9:
                    return None   # extreme must be THIS bar
                if (c[bar] - o[bar]) / max(rng_b, 1e-9) < 0.5:
                    return None   # strong close = momentum peak, not yet rolled
                _ex = h[bar]
                # prior body top the leg overran -> retrace-wick anchor
                _anchor = None
                for _d in range(1, w + 1):
                    _j = bar - _d
                    _bt = max(o[_j], c[_j])
                    if _ex > _bt > c[bar]:
                        _anchor = _bt
                        break
                _entry = _anchor if _anchor is not None else _ex - 0.12 * atr
                if _entry <= c[bar]:
                    return None
                _sl = _ex + _buf
                _tp = _tp_lookleft("SHORT", _entry) or (_entry - 2.5 * atr)
                _risk = abs(_entry - _sl)
                _rr = abs(_entry - _tp) / _risk if _risk > 1e-9 else 0.0
                if _rr < 1.2:
                    return None
                return dict(direction="SHORT", entry=round(_entry, 2),
                            sl=round(_sl, 2), tp=round(_tp, 2),
                            rr=round(_rr, 3),
                            quality=min(0.9, abs(net) / atr / 3.5),
                            leg_atr=round(abs(net) / atr, 2),
                            climax_extreme=_ex,
                            trigger="AV_CLIMAX_VELOCITY")
            if net > -2.5 * atr:
                return None
            if l[bar] > float(np.min(l[s:bar + 1])) + 1e-9:
                return None
            if (o[bar] - c[bar]) / max(rng_b, 1e-9) < 0.5:
                return None
            _ex = l[bar]
            _anchor = None
            for _d in range(1, w + 1):
                _j = bar - _d
                _bb = min(o[_j], c[_j])
                if c[bar] > _bb > _ex:
                    _anchor = _bb
                    break
            _entry = _anchor if _anchor is not None else _ex + 0.12 * atr
            if _entry >= c[bar]:
                return None
            _sl = _ex - _buf
            _tp = _tp_lookleft("LONG", _entry) or (_entry + 2.5 * atr)
            _risk = abs(_entry - _sl)
            _rr = abs(_tp - _entry) / _risk if _risk > 1e-9 else 0.0
            if _rr < 1.2:
                return None
            return dict(direction="LONG", entry=round(_entry, 2),
                        sl=round(_sl, 2), tp=round(_tp, 2), rr=round(_rr, 3),
                        quality=min(0.9, abs(net) / atr / 3.5),
                        leg_atr=round(abs(net) / atr, 2),
                        climax_extreme=_ex,
                        trigger="AV_CLIMAX_VELOCITY")

        # ── ROLLOVER mode ONLY (R8 revision, v4 forensics) ───────────────
        # The staged-at-extreme variant was tried first and REGRESSED the
        # day (sep18 05:45 stage filled 26 bars later for -16.15): a leg
        # mid-flight makes every bar a temporary extreme, so staging there
        # is the mid-grind chase in reversal clothing the G3 rule bans.
        # The human's trigger is the FIRST OPPOSING BODY CLOSE after the
        # velocity leg: extreme fresh (<= 2 bars), current bar closes
        # against the leg with a real body. Entry = that close (MARKET
        # honesty), stop beyond the spike (vol-aware buffer), target:
        # with-trend -> the leg's far pool when it pays >= 3R (the
        # benchmark's own >=5R anatomy), else the nearest prior body
        # >= 1.5R (counter-trend keeps FIX-C parity).
        def _rollover(direction: str):
            w = 8
            s = max(0, bar - w + 1)
            span = float(np.max(h[s:bar + 1]) - np.min(l[s:bar + 1]))
            if span < 2.5 * atr:
                return None
            if direction == "SHORT":
                # ABSOLUTE index (Oct 28): np.argmax over h[s:bar+1] returns
                # an OFFSET inside the slice. `bar - offset` made a FRESH
                # extreme read as 7 bars old (refused) and a STALE extreme read
                # as 0 (accepted) -- exactly inverted. Add the slice start.
                _ei = s + int(np.argmax(h[s:bar + 1]))
                if (bar - _ei) > 2:
                    return None            # extreme stale: not the turn
                body = o[bar] - c[bar]
                if body < 0.3 * atr:
                    return None            # not a real opposing close
                if c[bar] >= o[bar]:
                    return None
                _ex = float(np.max(h[s:bar + 1]))
                _sl = _ex + _buf
                _entry = c[bar]
                _risk = _sl - _entry
                if _risk < 0.6 * atr:
                    return None            # hairline: inside the spike wick
                _ct = False
                try:
                    if "htf4_bull" in df.columns and not pd.isna(df["htf4_bull"].iloc[bar]):
                        _ct = bool(df["htf4_bull"].iloc[bar])
                except Exception:
                    _ct = False
                _tp = None
                if not _ct:
                    try:
                        _opp = float(np.min(l[max(0, bar - 95):bar + 1]))
                        if "pdl" in df.columns and not pd.isna(df["pdl"].iloc[bar]):
                            _opp = min(_opp, float(df["pdl"].iloc[bar]))
                        # 10R reach cap (benchmark-derived: best live legs
                        # 8-9R; beyond that the target is a multi-day fantasy).
                        _opp = max(_opp, _entry - 10.0 * _risk)
                        if _opp < _entry and abs(_opp - _entry) / _risk >= 3.0:
                            _tp = _opp     # target the leg's far pool
                    except Exception:
                        _tp = None
                if _tp is None:
                    _tp = _tp_lookleft("SHORT", _entry)
                    if _tp is None or abs(_entry - _tp) / _risk < 1.5:
                        _tp = _entry - max(1.5 * _risk, 1.5 * atr)
                _rr = abs(_entry - _tp) / _risk
                if _rr < 1.2:
                    return None
                return dict(direction="SHORT", entry=round(_entry, 2),
                            sl=round(_sl, 2), tp=round(_tp, 2),
                            rr=round(_rr, 3),
                            quality=min(0.9, span / atr / 3.5),
                            leg_atr=round(span / atr, 2),
                            climax_extreme=_ex,
                            trigger="AV_CLIMAX_VELOCITY_ROLLOVER")
            # ABSOLUTE index -- mirror of the SHORT-side fix above.
            _ei = s + int(np.argmin(l[s:bar + 1]))
            if (bar - _ei) > 2:
                return None
            body = c[bar] - o[bar]
            if body < 0.3 * atr:
                return None
            _ex = float(np.min(l[s:bar + 1]))
            _sl = _ex - _buf
            _entry = c[bar]
            _risk = _entry - _sl
            if _risk < 0.6 * atr:
                return None
            _ct = False
            try:
                if "htf4_bull" in df.columns and not pd.isna(df["htf4_bull"].iloc[bar]):
                    _ct = not bool(df["htf4_bull"].iloc[bar])
            except Exception:
                _ct = False
            _tp = None
            if not _ct:
                try:
                    _opp = float(np.max(h[max(0, bar - 95):bar + 1]))
                    if "pdh" in df.columns and not pd.isna(df["pdh"].iloc[bar]):
                        _opp = max(_opp, float(df["pdh"].iloc[bar]))
                    _opp = min(_opp, _entry + 10.0 * _risk)   # 10R reach cap
                    if _opp > _entry and abs(_opp - _entry) / _risk >= 3.0:
                        _tp = _opp
                except Exception:
                    _tp = None
            if _tp is None:
                _tp = _tp_lookleft("LONG", _entry)
                if _tp is None or abs(_tp - _entry) / _risk < 1.5:
                    _tp = _entry + max(1.5 * _risk, 1.5 * atr)
            _rr = abs(_tp - _entry) / _risk
            if _rr < 1.2:
                return None
            return dict(direction="LONG", entry=round(_entry, 2),
                        sl=round(_sl, 2), tp=round(_tp, 2), rr=round(_rr, 3),
                        quality=min(0.9, span / atr / 3.5),
                        leg_atr=round(span / atr, 2),
                        climax_extreme=_ex,
                        trigger="AV_CLIMAX_VELOCITY_ROLLOVER")

        return _rollover("SHORT") or _rollover("LONG")
    except Exception:
        return None


def detect_half_leg_climax(df: pd.DataFrame, bar: int, atr: float) -> Optional[dict]:
    """HALF-FORMED A/V CLIMAX LIMIT (user directive, Sep 19).

    The confirmed A/V path waits for: sweep -> new opposite level -> retest.
    That full sequence only fires on a fraction of the real A/V sequences —
    many 15M climax bars never build a clean retest, yet the half-formed A/V
    they create is itself tradable. This detector stages a LIMIT at the
    climax of a half-formed A/V so we RIDE the reversal as the A/V sequence
    completes:

      * A half-formed: a vertical UP leg >= 2.2 ATR culminating in an
        exhaustion bar (range >= 1.6 ATR, directional wick >= 0.55 of range,
        small body) — stage a SHORT LIMIT above price at the climax wick so
        the retrace pop fills us at the extreme.
      * V half-formed: mirrored for LONG below price.

    WICK-BODY RULE: when the climax wick extends BEYOND the prior leg's
    nearest body structure, the next retrace wick tends to form AT THE
    PRIOR BODY level, not the wick tip — anchor the limit there (catch the
    next wick as it moves away). Otherwise anchor 0.12 ATR back inside
    from the wick tip.

    Returns dict(direction, entry, sl, tp, rr, quality, leg_atr,
    climax_extreme) or None. Closes only; no lookahead.
    """
    if bar < 12 or bar >= len(df) or atr <= 0:
        return None
    try:
        o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        c = df["close"].to_numpy(float)
    except Exception:
        return None
    hi_, lo_, op_, cl_ = h[bar], l[bar], o[bar], c[bar]
    rng_ = max(hi_ - lo_, 1e-9)
    body_ = abs(cl_ - op_) / rng_
    cpos_ = (cl_ - lo_) / rng_
    if rng_ < 1.6 * atr or body_ > 0.45:
        # NOT an exhaustion bar — but a GRIND top/bottom rolls over on a
        # SMALL bar (Sep 18 09:00: rng 0.88xa), so run the grind-window
        # pass before exiting; the wick variants below still require the
        # exhaustion bar. FIX F refines detection, removes nothing.
        return _grind_pass(df, bar, atr)
    net5 = cl_ - c[bar - 5]
    leg_lo = float(np.min(l[max(0, bar - 5): bar + 1]))
    leg_hi = float(np.max(h[max(0, bar - 5): bar + 1]))
    leg_span = leg_hi - leg_lo
    _ck_fast, _ck_slow, _ck_exp = _vol_state(df, bar)
    _buf = _vol_aware_sl_buffer(atr, _ck_fast, _ck_exp)

    def _tp_lookleft(direction: str, entry: float):
        # nearest prior body structure in the trade direction, min 1R away
        for _d in range(1, bar - 2):
            _j = bar - _d
            if direction == "SHORT":
                _lvl = max(o[_j], c[_j])
                if _lvl < entry - max(0.8 * atr, abs(entry - (hi_ + _buf)) * 1.0):
                    return _lvl
            else:
                _lvl = min(o[_j], c[_j])
                if _lvl > entry + max(0.8 * atr, abs((lo_ - _buf) - entry) * 1.0):
                    return _lvl
        return None

    # ── A half-formed: vertical up leg + upper-wick climax → SHORT limit ──
    up_wick = (hi_ - max(cl_, op_)) / rng_
    if (net5 >= 2.2 * atr and leg_span >= 2.5 * atr
            and up_wick >= 0.55 and cpos_ >= 0.60):
        # wick-body anchor: nearest prior body TOP the leg overran
        anchor = None
        for _d in range(2, min(bar, 10) + 1):
            _j = bar - _d
            _bt = max(o[_j], c[_j])
            if hi_ > _bt > cl_:
                anchor = _bt
                break
        entry = anchor if anchor is not None else hi_ - 0.12 * atr
        if entry <= cl_:                 # must rest ABOVE price (retrace side)
            entry = hi_ - 0.12 * atr
        if entry <= cl_:
            return None
        sl = hi_ + _buf
        tp = _tp_lookleft("SHORT", entry) or (entry - 2.5 * atr)
        risk = abs(entry - sl)
        reward = abs(entry - tp)
        rr = reward / risk if risk > 1e-9 else 0.0
        if rr < 1.2:
            return None
        return dict(direction="SHORT", entry=round(entry, 2), sl=round(sl, 2),
                    tp=round(tp, 2), rr=round(rr, 3), quality=up_wick,
                    leg_atr=round(leg_span / atr, 2), climax_extreme=hi_,
                    trigger="AV_CLIMAX_A")

    # ── V half-formed: vertical down leg + lower-wick climax → LONG limit ──
    dn_wick = (min(cl_, op_) - lo_) / rng_
    if (net5 <= -2.2 * atr and leg_span >= 2.5 * atr
            and dn_wick >= 0.55 and cpos_ <= 0.40):
        anchor = None
        for _d in range(2, min(bar, 10) + 1):
            _j = bar - _d
            _bb = min(o[_j], c[_j])
            if lo_ < _bb < cl_:
                anchor = _bb
                break
        entry = anchor if anchor is not None else lo_ + 0.12 * atr
        if entry >= cl_:                 # must rest BELOW price
            entry = lo_ + 0.12 * atr
        if entry >= cl_:
            return None
        sl = lo_ - _buf
        tp = _tp_lookleft("LONG", entry) or (entry + 2.5 * atr)
        risk = abs(sl - entry)
        reward = abs(tp - entry)
        rr = reward / risk if risk > 1e-9 else 0.0
        if rr < 1.2:
            return None
        return dict(direction="LONG", entry=round(entry, 2), sl=round(sl, 2),
                    tp=round(tp, 2), rr=round(rr, 3), quality=dn_wick,
                    leg_atr=round(leg_span / atr, 2), climax_extreme=lo_,
                    trigger="AV_CLIMAX_V")
    return None


def update_av_sweep(df: pd.DataFrame, bar: int, atr: float,
                    registry=None, memory=None,
                    htf_slope_pct: float = 0.5) -> List[dict]:
    """Advance A/V sweep candidates using only closed-bar information.
    
    Returns list of candidate dicts (all states, for audit trail).
    Called every M15 bar from select_daily_trade.
    """
    if bar < 5 or bar >= len(df):
        return []
    
    candidates = []

    # Closed-bar arrays for the sweep-holds validation below.  Those lines
    # indexed bare `h`/`l`, which are never bound in this function: the
    # NameError escaped update_av_sweep and the caller's bare except swallowed
    # it, so EVERY candidate sweep aborted and the standalone A/V path could
    # never emit a trade.  Indexed from closed bars only.
    _hi_arr = df["high"].to_numpy(float)
    _lo_arr = df["low"].to_numpy(float)

    if os.environ.get("ATLAS_AV_FIX", "1") == "0":
        # Pre-fix behaviour: the sweep-holds check below raised NameError on
        # the first candidate, so the function never returned a candidate.
        return []

    # ── Quick check: do we have A/V levels? ────────────────────────
    if registry is None:
        _AV_FUNNEL.log("rejected", "no_registry")
        return []
    has_av = any(l.level_type.value in ("A", "V") and not l.invalidated
                 for l in registry.levels.values())
    if not has_av:
        _AV_FUNNEL.log("rejected", "no_av_levels_in_registry")
        return []
    
    # ── Find active A/V levels ─────────────────────────────────────
    av_levels = list(_find_av_levels(registry, bar, atr=atr))
    # Keep recently swept pivots alive as setup ORIGINS even though the
    # registry has already invalidated them as active levels.  Without this
    # the sweep deletes its own origin and the retest state machine can never
    # advance past the sweep bar.
    for _raw in _raw_av_levels(df, bar, atr, look=24):
        _rp = float(_raw[1])
        if all(abs(_rp - float(_p[1])) > max(0.25 * atr, 0.5)
               for _p in av_levels):
            av_levels.append(_raw)
    if not av_levels:
        _AV_FUNNEL.log("rejected", "no_active_av_levels")
        return []
    
    for lid, level_price, zone_top, level_type in av_levels:
        _AV_FUNNEL.log("av_level")
        # FIX A — sweep ACCEPTANCE guard (A/V spec section 10):
        # A bar that closes beyond the level with a large body near its
        # extreme is breakout ACCEPTANCE, not a sweep-and-reject. Opposite-
        # direction setups off an accepted-through level fight a live leg
        # (Sep 8 loss #288: bar closed 9 pts above the A-level, 91% body,
        # then the bull leg resumed for +24 pts).
        _acc_blocked = False
        for _ab in range(max(0, bar - 2), bar + 1):
            _ao = float(df["open"].iloc[_ab])
            _ac = float(df["close"].iloc[_ab])
            _ah = float(df["high"].iloc[_ab])
            _al = float(df["low"].iloc[_ab])
            _arng = max(_ah - _al, 1e-9)
            _abody = abs(_ac - _ao) / _arng
            _cpos = (_ac - _al) / _arng
            if _abody < 0.60:
                continue
            # Acceptance ABOVE an A-level -> no SHORT off it
            if level_type == "A" and _ac > level_price + 0.30 * atr \
               and _ac > _ao and _cpos >= 0.70:
                _acc_blocked = True
                break
            # Acceptance BELOW a V-level -> no LONG off it
            if level_type == "V" and _ac < level_price - 0.30 * atr \
               and _ac < _ao and _cpos <= 0.30:
                _acc_blocked = True
                break
        if _acc_blocked:
            _AV_FUNNEL.log("rejected", "acceptance_guard")
            continue
        
        # A-level = resistance.  A sweep ABOVE it that closes back below is
        # a failed breakout: trapped longs are fuel for a SHORT.
        # V-level = support.  A sweep BELOW it that closes back above is a
        # failed breakdown: trapped shorts are fuel for a LONG.
        
        if level_type == "A":
            direction = "SHORT"
            sweep_info = _recent_sweep(df, bar, level_price, direction, atr)
        elif level_type == "V":
            direction = "LONG"
            sweep_info = _recent_sweep(df, bar, level_price, direction, atr)
        else:
            continue
        
        if sweep_info is None:
            _AV_FUNNEL.log("rejected", "no_sweep_at_level")
            continue
        _AV_FUNNEL.log("sweep")
        
        # ── Step 3: Find new opposite A/V ───────────────────────────
        new_av = _find_new_opposite_av(
            df, bar, direction, atr,
            sweep_bar=int(sweep_info["sweep_bar"]),
            sweep_price=float(sweep_info["sweep_price"]),
        )
        if new_av is None:
            _AV_FUNNEL.log("rejected", "no_new_opposite_av")
            continue
        _AV_FUNNEL.log("new_av")
        
        # ── Step 4: Check if price has retested the new level ───────
        # The new level was formed at new_av["new_level_bar"]
        # We need to check bars AFTER the new level formed
        if bar <= new_av["new_level_bar"]:
            _AV_FUNNEL.log("rejected", "new_level_just_formed")
            continue  # new level just formed, not yet retested
        
        retested = _check_retest(df, bar, new_av["new_level"],
                                 new_av["zone_top"], new_av["zone_bot"],
                                 direction, atr)
        
        if not retested:
            _AV_FUNNEL.log("rejected", "no_retest_yet")
            continue
        _AV_FUNNEL.log("retest")
        
        # ── Step 5: Compute entry/SL/TP ─────────────────────────────
        entry_info = _compute_entry_sl_tp(
            df, bar, direction, new_av["new_level"],
            new_av["zone_top"], new_av["zone_bot"],
            atr, registry, new_level_bar=int(new_av["new_level_bar"])
        )
        
        if entry_info is None:
            _AV_FUNNEL.log("rejected", "entry_geometry_failed")
            continue

        # ── SWEEP-HOLDS VALIDATION (Sep 23, concept-critical) ──────────
        # The A/V thesis IS "sweep -> reclaim -> retest": the sweep wick
        # must remain the EXTREME. If any bar after the sweep traded beyond
        # the sweep wick, the level was not swept — it was DISPLACED
        # THROUGH, and the "retest" fills into continuation (Sep 18: five
        # A/V losses 00:45/03:00/05:00/11:45/13:15/17:00 all showed
        # post-sweep violation; the three winners never did).
        _viol = False
        if direction == "LONG":
            for _vb in range(int(sweep_info["sweep_bar"]) + 1, bar + 1):
                if float(_lo_arr[_vb]) < float(sweep_info["sweep_price"]) - 1e-9:
                    _viol = True; break
        else:
            for _vb in range(int(sweep_info["sweep_bar"]) + 1, bar + 1):
                if float(_hi_arr[_vb]) > float(sweep_info["sweep_price"]) + 1e-9:
                    _viol = True; break
        if _viol:
            _AV_FUNNEL.log("rejected", "sweep_violated")
            continue
        
        # ── Step 6: Build candidate ─────────────────────────────────
        # Sweep depth quality
        sweep_quality = min(1.0, sweep_info["sweep_depth_atr"] / 1.0)
        
        # Rejection quality (from sweep detection)
        rejection_quality = sweep_info["rejection_quality"]
        
        # HTF alignment
        htf_aligned = (
            (direction == "LONG" and htf_slope_pct > 0.45) or
            (direction == "SHORT" and htf_slope_pct < 0.55)
        )
        
        # FM4: adaptive candlestick trigger at the retest bar
        trig_name, trig_strength, _trig_detail = _candle_trigger(df, bar, direction)

        # Sep 9 per-loss gates (E/F/G) — see _sep9_gates docstring
        _ok9, trig_name, trig_strength, _why9 = _sep9_gates(
            df, bar, direction, entry_info["entry_price"], entry_info["sl"],
            trig_name, trig_strength)
        if not _ok9:
            _AV_FUNNEL.log("rejected", f"sep9_gate_{_why9}")
            continue

        # SHARP/GRINDING variant patience (see _variant_patience_ok):
        # GRINDING-context candidates need SUSTAINED trigger evidence;
        # SHARP contexts pass untouched (continuity guarantee).
        _vok, _vwhy, _gsc, _vclass = _variant_patience_ok(
            df, bar, direction, trig_strength)
        try:
            from .gate_census import record_gate
            record_gate("variant_patience", _vok, _vwhy, df=df, bar=bar,
                        direction=direction,
                        site=f"av_sweep.{_vclass}")
        except Exception:
            pass
        if not _vok:
            _AV_FUNNEL.log("rejected", "variant_patience")
            continue
        
        # FM2: HTF weighting — contradiction penalizes AND requires genuine
        # rejection evidence; alignment keeps its bonus. Refine, not remove:
        # a strong sweep-rejection can still justify a counter-HTF entry.
        if not htf_aligned and trig_strength < 0.4:
            _AV_FUNNEL.log("rejected", "counter_htf_no_trigger")
            continue  # counter-HTF with no candlestick evidence — not tradeable
        
        # Simple bonus scoring
        bonus = 0.0
        if rejection_quality > 0.6:
            bonus += 0.05
        if sweep_quality > 0.5:
            bonus += 0.05
        if htf_aligned:
            bonus += 0.05
        else:
            bonus -= 0.10  # HTF contradiction penalty
        if trig_strength >= 0.5:
            bonus += 0.05  # strong candlestick trigger
        if entry_info["rr"] >= 2.0:
            bonus += 0.05
        # SHARED TURNING-POINT STATE (Sep 21): terminal-geometry recognition
        # — the completed A/V shape stays the VALIDATION; the progressive
        # state adds evidence when the read was forming EARLIER. Bonus only.
        _tp_bonus, _tp_ev = _tp_state_bonus(df, bar, atr, direction)
        bonus += _tp_bonus
        
        cand = AVCandidate(
            direction=direction,
            state=AVState.READY,
            created_bar=bar,
            updated_bar=bar,
            bars_alive=0,
            original_level=level_price,
            original_type=level_type,
            sweep_bar=sweep_info["sweep_bar"],
            sweep_price=sweep_info["sweep_price"],
            sweep_depth_atr=sweep_info["sweep_depth_atr"],
            new_level=new_av["new_level"],
            new_level_bar=new_av["new_level_bar"],
            new_level_type=new_av["new_level_type"],
            new_level_zone_top=new_av["zone_top"],
            new_level_zone_bot=new_av["zone_bot"],
            entry_price=entry_info["entry_price"],
            sl=entry_info["sl"],
            tp=entry_info["tp"],
            rr=entry_info["rr"],
            rejection_quality=rejection_quality,
            sweep_quality=sweep_quality,
            htf_aligned=htf_aligned,
            bonus_score=bonus,
            candle_trigger=trig_name,
            candle_trigger_strength=trig_strength,
        )
        if _tp_ev:
            cand.tp_state = _tp_ev.get("tp_state")
            cand.tp_confidence = _tp_ev.get("tp_confidence")
        
        candidates.append(cand.to_dict())
        _AV_FUNNEL.log("valid_entry")
    
    # ── Flat-period A/V retests (HALF-FORMED route) ───────────────────
    # OFF by default (v47r). This function used to raise NameError on every
    # call, so the route never traded. With the bug fixed it DOES trade, and
    # on the full five-day corpus it cost -73.63 (sep18 -35.42, sep29 -36.90)
    # while holding the sep17 control at +398.29 exactly. An unmeasured route
    # that has never traded is not evidence for itself, so it stays off until
    # someone opts in AND re-runs the corpus AND matches its entries against
    # the benchmark. See the long note in _compute_entry_sl_tp.
    _flat_enabled = os.environ.get("ATLAS_FLAT_RETEST") == "1"
    flat_cands = (_detect_flat_period_av(df, bar, atr, registry, htf_slope_pct)
                  if _flat_enabled else [])
    for fc in flat_cands:
        # Skip if zone-hot (A/V-specific)
        if memory is not None and memory.av_zone_hot(
                fc["direction"], fc["entry_price"], bar=bar):
            _AV_FUNNEL.log("rejected", "flat_av_zone_hot")
            continue
        # Skip if already have a candidate at this entry price
        existing_prices = [c.get("entry_price", 0) for c in candidates]
        if fc["entry_price"] not in existing_prices:
            candidates.append(fc)
            _AV_FUNNEL.log("valid_entry")
        else:
            _AV_FUNNEL.log("rejected", "flat_av_duplicate")
    
    return candidates


# ═══════════════════════════════════════════════════════════════════════════
# REJECTION FUNNEL
# ═══════════════════════════════════════════════════════════════════════════

# Track fired A/V entries to prevent re-fires
_av_fired_entries = set()  # (direction, rounded_entry, bar)

class AVFunnel:
    """Track the rejection funnel for A/V sweep strategy."""
    
    def __init__(self):
        self.av_levels_found = 0
        self.sweeps_found = 0
        self.reclaims = 0
        self.new_av_formed = 0
        self.retests = 0
        self.valid_entries = 0
        self.filled_trades = 0
        self.rejection_reasons = {}
    
    def log(self, stage: str, reason: str = ""):
        if stage == "av_level":
            self.av_levels_found += 1
        elif stage == "sweep":
            self.sweeps_found += 1
        elif stage == "reclaim":
            self.reclaims += 1
        elif stage == "new_av":
            self.new_av_formed += 1
        elif stage == "retest":
            self.retests += 1
        elif stage == "valid_entry":
            self.valid_entries += 1
        elif stage == "filled":
            self.filled_trades += 1
        elif stage == "rejected":
            self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
    
    def summary(self) -> dict:
        return {
            "av_levels": self.av_levels_found,
            "sweeps": self.sweeps_found,
            "reclaims": self.reclaims,
            "new_av": self.new_av_formed,
            "retests": self.retests,
            "valid_entries": self.valid_entries,
            "filled": self.filled_trades,
            "rejection_reasons": self.rejection_reasons,
        }


# LIVE REJECTION FUNNEL (spec s.22 — user directive Sep 23): the funnel was
# defined but never instantiated (dead decoration). It now records every
# stage of every candidate's life so the audit can answer WHY the strategy
# did or did not fire. reset_funnel() is called by day-boundary replays.
_AV_FUNNEL = AVFunnel()

def reset_funnel() -> None:
    """Reset the A/V rejection funnel (new backtest day / live session)."""
    global _AV_FUNNEL
    _AV_FUNNEL = AVFunnel()

def funnel_summary() -> dict:
    """Current A/V rejection funnel counts (spec s.22)."""
    return _AV_FUNNEL.summary()
