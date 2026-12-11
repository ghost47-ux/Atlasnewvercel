"""choch_state.py — zone-event classifier (Sep 30, ChoCH diagram spec, v2).

THREE states, one shared implementation, consumed by every path. The zone
is DERIVED FROM THE BROKEN STRUCTURE (diagram-faithful): the "latest demand
zone" is the consolidation AT the leg-origin low — the lowest confirmed
pivot low since the last major high in an up-leg — not an arbitrary old
impulse origin.

  VALID_CHOCH  candle BODY closed beyond the leg-origin extreme AND through
               its origin zone (diagram: "breaks & closes below the most
               recent major low & the latest demand zone"). The leg into the
               break is DEAD: joins resuming it are banned; the fade entry
               is the RETEST of the broken origin zone, TP at the next
               opposing zone (diagram: Buy Limit after CHOCH).
  SWEEP_HOLD   wick pierced the origin zone's far edge but the BODY closed
               back inside it (diagram: sweep, not ChoCH — liquidity grab).
               The reclaim side is favored; fading it is the stop-chase
               class (v16 audit: AV SHORT 4286.30 -17.24, SWING SHORT
               4311.85 -5.12 both sold a holding zone).
  BOS          body close beyond an INTERMEDIATE confirmed pivot (fake-
               ChoCH diagram: LL breaks inside a trend are continuation
               fuel). Joins stay fully live — the trend is intact.

Trend-leg discipline: in TREND_UP the bearish event needs the UP-LEG's
origin low (deepest confirmed pivot since the last major high); breaks of
intermediate higher-lows are BOS. Mirrored for TREND_DOWN. Past-only,
ATR-relative, no fixed-dollar constants.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd


def _confirmed_pivots(lo: np.ndarray, hi: np.ndarray, i: int,
                      kind: str, lookback: int = 60,
                      confirm: int = 2) -> list:
    """Confirmed pivot lows/highs (index, value) fully known at bar i."""
    out = []
    start = max(confirm + 1, i - lookback)
    for j in range(start, i - confirm):
        if kind == "low":
            if lo[j] <= lo[j - 1] and lo[j] <= lo[j + 1] \
                    and lo[j] <= lo[j + 2]:
                out.append((j, float(lo[j])))
        else:
            if hi[j] >= hi[j - 1] and hi[j] >= hi[j + 1] \
                    and hi[j] >= hi[j + 2]:
                out.append((j, float(hi[j])))
    return out


def _origin_and_zone(lo: np.ndarray, hi: np.ndarray, pivots: list,
                     kind: str) -> Tuple[Optional[float], Optional[float],
                                         Optional[float]]:
    """Leg-origin extreme + its formation zone (far_edge, near_edge).
    Bearish events (demand side): origin = DEEPEST pivot low; zone far edge
    = the zone's LOWER bound. Bullish events: origin = HIGHEST pivot high;
    far edge = the zone's UPPER bound. Zone = +/-2 bars around the pivot."""
    if not pivots:
        return None, None, None
    j0, v0 = (min(pivots, key=lambda p: p[1]) if kind == "low"
              else max(pivots, key=lambda p: p[1]))
    lo_b = float(np.min(lo[max(0, j0 - 2):j0 + 3]))
    hi_b = float(np.max(hi[max(0, j0 - 2):j0 + 3]))
    if kind == "low":
        return v0, lo_b, hi_b          # origin, far(lo), near(hi)
    return v0, hi_b, lo_b              # origin, far(hi), near(lo)


def classify(df: pd.DataFrame, i: int, atr: float) -> dict:
    """Zone-event state at bar i.

    Scan-back-until-event model (diagram semantics, offline-validated):
      * VALID_CHOCH is PERSISTENT — once the leg's body-close breaks the
        origin extreme + zone, that leg is dead until a NEW event restores
        it. The retest fade stays live while the broken zone holds.
      * SWEEP_HOLD / BOS are bar-events — fresh only within 6 bars.
    side = direction the event implies for the NEXT leg (reclaim direction
    for SWEEP_HOLD, break direction for VALID_CHOCH)."""
    out = dict(state="NONE", side="", zone=None, extreme=None, bars_since=99)
    if i < 10 or atr <= 0:
        return out
    lo = df["low"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    op = df["open"].to_numpy(float)
    cl = df["close"].to_numpy(float)

    # CHOCH PERSISTENCE (diagram semantics, offline-validated Sep 30): a
    # body-close through the leg-origin extreme + zone KILLS the leg until a
    # NEW structural event restores it — the retest fade entry stays live for
    # as long as the broken zone holds (sep17 bar 212's zombie joined 12 bars
    # after the event; a 6-bar window had classified it already-restored).
    # BOS/SWEEP stay short-horizon (6 bars) — they describe a bar, not a leg.
    for back in range(0, min(i - 7, 48) + 1):
        j = i - back
        if j < 8:
            break
        piv_lo = _confirmed_pivots(lo, hi, j, "low")
        piv_hi = _confirmed_pivots(lo, hi, j, "high")
        # ---------- bearish candidates (demand side of the up-leg) ----------
        origin, far, near = _origin_and_zone(lo, hi, piv_lo, "low")
        if origin is not None:
            wick_thru = lo[j] < far - 0.10 * atr
            body_thru = cl[j] < far
            body_break = cl[j] < origin
            if body_thru:                    return dict(state="VALID_CHOCH", side="SHORT",
                            zone=(near, far), extreme=origin, bars_since=back,
                            persistent=True)
            if wick_thru and cl[j] >= far:
                if back > 6:
                    continue
                return dict(state="SWEEP_HOLD", side="LONG",
                            zone=(near, far), extreme=far, bars_since=back)
            if body_break and cl[j] >= far:
                if back > 6:
                    continue
                # body below the structure but the ZONE HELD -> sweep class
                return dict(state="SWEEP_HOLD", side="LONG",
                            zone=(near, far), extreme=origin, bars_since=back)
            # body below the MOST RECENT intermediate pivot only -> BOS,
            # and ONLY inside a DOWN-LEG (falling confirmed highs) — a
            # counter-trend body-close below an HL inside an UP-leg is just
            # the pullback deepening, not an event (banning trend joins
            # there kills healthy staircase re-entries; sep18 bar 254).
            # fake-ChoCH diagram: intermediate breaks = continuation fuel.
            if len(piv_lo) >= 2 and len(piv_hi) >= 2 \
                    and piv_hi[-1][1] < piv_hi[-2][1]:
                pj, pv = piv_lo[-2]           # one before the origin pivot
                if pv > origin + 0.10 * atr and cl[j] < pv \
                        and cl[j] >= origin:
                    if back > 6:
                        continue
                    return dict(state="BOS", side="SHORT", zone=None,
                                extreme=pv, bars_since=back)
        # ---------- bullish candidates (supply side of the down-leg) --------
        origin_h, far_h, near_h = _origin_and_zone(lo, hi, piv_hi, "high")
        if origin_h is not None:
            wick_thru = hi[j] > far_h + 0.10 * atr
            body_thru = cl[j] > far_h
            body_break = cl[j] > origin_h
            if body_thru:                    return dict(state="VALID_CHOCH", side="LONG",
                            zone=(near_h, far_h), extreme=origin_h,
                            bars_since=back, persistent=True)
            if wick_thru and cl[j] <= far_h:
                if back > 6:
                    continue
                return dict(state="SWEEP_HOLD", side="SHORT",
                            zone=(near_h, far_h), extreme=far_h,
                            bars_since=back)
            if body_break and cl[j] <= far_h:
                if back > 6:
                    continue
                return dict(state="SWEEP_HOLD", side="SHORT",
                            zone=(near_h, far_h), extreme=origin_h,
                            bars_since=back)
            # BOS LONG only inside an UP-LEG (rising confirmed lows) —
            # mirrored discipline to the SHORT branch.
            if len(piv_hi) >= 2 and len(piv_lo) >= 2 \
                    and piv_lo[-1][1] > piv_lo[-2][1]:
                pj, pv = piv_hi[-2]
                if pv < origin_h - 0.10 * atr and cl[j] > pv \
                        and cl[j] <= origin_h:
                    if back > 6:
                        continue
                    return dict(state="BOS", side="LONG", zone=None,
                                extreme=pv, bars_since=back)
    return out


def fade_zone_context(df: pd.DataFrame, i: int, direction: str,
                      entry: float, atr: float) -> dict:
    """Zone-location context for a COUNTER-TREND fade order (diagram rule:
    the zone decides which side of the trade you are on).

    Returns dict with:
      origin_zone  (near, far) of the leg-origin zone OPPOSING the fade
                   (demand for a SHORT fade, supply for a LONG fade), or None
      inside_zone  True when the entry rests INSIDE that zone (selling
                   inside demand / buying inside supply = the stop-chase
                   side of the level; v16 audit losers 4286.30 / 4365.79 /
                   4356.64 all sold from inside demand)
      retest_of_choch  True when a VALID_CHOCH against the trend printed
                   within 6 bars and the entry now rests at the BROKEN
                   origin zone — the diagram's Buy-Limit-at-the-retest entry
    """
    out = dict(origin_zone=None, inside_zone=False, retest_of_choch=False)
    if i < 10 or atr <= 0:
        return out
    lo = df["low"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    if direction == "SHORT":
        piv = _confirmed_pivots(lo, hi, i, "low")
        origin, far, near = _origin_and_zone(lo, hi, piv, "low")
    else:
        piv = _confirmed_pivots(lo, hi, i, "high")
        origin, far, near = _origin_and_zone(lo, hi, piv, "high")
    if origin is None:
        return out
    out["origin_zone"] = (round(near, 2), round(far, 2))
    zlo, zhi = min(near, far), max(near, far)
    # inside = within the zone OR within 0.5 ATR of the fade-side near edge
    # (a limit resting just above demand / just below supply fills on the
    # same stop-run — the ledger's 4348.21 sat 0.32 ATR above, 4365.79
    # 0.48 ATR above; both died inside the zone's stop-run field).
    if zlo <= entry <= zhi:
        out["inside_zone"] = True
    elif direction == "SHORT" and zhi < entry <= zhi + 0.5 * atr:
        out["inside_zone"] = True
    elif direction == "LONG" and zlo - 0.5 * atr <= entry < zlo:
        out["inside_zone"] = True
    st = classify(df, i, atr)
    if st["state"] == "VALID_CHOCH" and st["side"] == direction \
            and st["zone"] is not None:
        czlo, czhi = min(st["zone"]), max(st["zone"])
        out["retest_of_choch"] = (czlo - 0.25 * atr <= entry
                                  <= czhi + 0.25 * atr)
    return out
