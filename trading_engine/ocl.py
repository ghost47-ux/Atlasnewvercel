"""ocl.py — the open/close level (OCL) as the tape actually draws it.

An OCL is NOT a candle body midpoint and NOT a rolling mean of midpoints.  It
is the interface between two consecutive candles of the same colour:

    two bullish candles   -> the demand space between the first close and the
                            second open (a gap up, or an overlap when the
                            second opens back inside the first body)
    two bearish candles  -> the supply space between the first close and the
                            second open

The zone is [min(prev_close, open), max(prev_close, open)].  A trader rests a
limit at the near edge of that space (the edge price reaches first), not at a
body average, and only while the space is still unused.

Freshness is causal and strict: every bar after formation is inspected for a
touch, a close through the far edge, or a wick through followed by acceptance.
A space price has already closed through is CONSUMED; a space price wicked
through, reclaimed, and then left behind is USED.  In both cases the market
has already spent the level, so the correct response is a nearer entry (or no
entry), never a limit waiting at a level that will not be revisited.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

LOOK = 96                 # 24 hours of 15M bars
MIN_WIDTH_ATR = 0.04      # below this the interface is noise, not a level
MAX_WIDTH_ATR = 1.50      # a full-day gap is context, not a 15M OCL
CONSUME_ATR = 0.05        # a close this far through the far edge consumes it
SWEEP_ATR = 0.12          # a wick this far through the far edge is a sweep
LEAVE_ATR = 0.50          # a swept level this far behind price is used
PROBE_ATR = 0.04          # quote a few pips toward the market for the fill


def _atr(df: pd.DataFrame, i: int, n: int = 14) -> float:
    try:
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        c = df["close"].to_numpy(float)
        lo = max(0, i - n)
        tr = np.maximum(h[lo + 1:i + 1] - l[lo + 1:i + 1],
                        np.maximum(np.abs(h[lo + 1:i + 1] - c[lo:i]),
                                   np.abs(l[lo + 1:i + 1] - c[lo:i])))
        return float(tr.mean()) if len(tr) else 0.0
    except Exception:
        return 0.0


def _pair(df: pd.DataFrame, j: int, a: float) -> Optional[dict]:
    """The OCL formed by the interface of bars j-1 and j."""
    if j < 1:
        return None
    try:
        o0 = float(df["open"].iloc[j - 1])
        c0 = float(df["close"].iloc[j - 1])
        o1 = float(df["open"].iloc[j])
        c1 = float(df["close"].iloc[j])
    except Exception:
        return None
    bull0, bull1 = c0 >= o0, c1 >= o1
    if bull0 != bull1:
        return None
    lo, hi = sorted((c0, o1))
    width = hi - lo
    if width < max(MIN_WIDTH_ATR * a, 0.02):
        return None
    if width > MAX_WIDTH_ATR * a:
        return None
    # demand = bullish pair; supply = bearish pair
    side = "DEMAND" if bull1 else "SUPPLY"
    return {
        "side": side,
        "direction": "LONG" if bull1 else "SHORT",
        "formed": int(j),
        "zone_top": float(hi),
        "zone_bot": float(lo),
        "width": float(width),
        "width_atr": float(width / a) if a > 0 else 0.0,
        # the edge price reaches first when it retraces into the space
        "near": float(hi if bull1 else lo),
        "far": float(lo if bull1 else hi),
    }


def _state(df: pd.DataFrame, z: dict, i: int, a: float) -> dict:
    """Causal lifecycle of one OCL from its formation through bar i."""
    out = dict(z)
    out.update(touches=0, consumed=False, swept=False, used=False,
               last_touch=None, reason="FRESH")
    lo, hi = float(z["zone_bot"]), float(z["zone_top"])
    demand = z["side"] == "DEMAND"
    try:
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
    except Exception:
        return out
    for k in range(int(z["formed"]) + 1, min(i, len(df) - 1) + 1):
        touched = H[k] >= lo and L[k] <= hi
        if touched:
            out["touches"] += 1
            out["last_touch"] = int(k)
        # a close through the far edge is acceptance, not a retest
        if demand and C[k] < lo - CONSUME_ATR * a:
            out["consumed"] = True
            out["reason"] = "CLOSED_THROUGH_DEMAND"
        if (not demand) and C[k] > hi + CONSUME_ATR * a:
            out["consumed"] = True
            out["reason"] = "CLOSED_THROUGH_SUPPLY"
        # a wick through the far edge that closes back is a sweep.  It is not
        # consumed by itself, but if price then leaves it behind it is used.
        if demand and L[k] < lo - SWEEP_ATR * a:
            out["swept"] = True
        if (not demand) and H[k] > hi + SWEEP_ATR * a:
            out["swept"] = True
    close = float(df["close"].iloc[i]) if 0 <= i < len(df) else float(z["near"])
    if out["swept"]:
        left = (close - hi) if demand else (lo - close)
        if left > LEAVE_ATR * a:
            out["used"] = True
            out["reason"] = "SWEPT_AND_LEFT_BEHIND"
    if out["consumed"]:
        out["used"] = True
    if out["touches"] == 0:
        out["reason"] = "FRESH"
    elif out["touches"] == 1 and not out["used"]:
        out["reason"] = "ONE_TEST"
    elif not out["used"]:
        out["reason"] = "REPEATEDLY_TESTED"
    return out


def zones(df: pd.DataFrame, i: int, atr: Optional[float] = None,
          look: int = LOOK) -> list:
    """All OCL spaces formed in the lookback, each with its causal state."""
    if i < 1:
        return []
    a = float(atr if atr is not None else _atr(df, i)) or 1.0
    out = []
    start = max(1, i - int(look))
    for j in range(start, i + 1):
        z = _pair(df, j, a)
        if z is not None:
            out.append(_state(df, z, i, a))
    return out


def best(df: pd.DataFrame, i: int, direction: str, atr: Optional[float] = None,
         max_atr: float = 2.5, allow_used: bool = False) -> Optional[dict]:
    """Nearest usable OCL on the retrace side, with the limit already placed.

    The quote is the near edge moved PROBE_ATR toward the market: a trader who
    wants the fill does not demand the exact edge when the level is fresh.  The
    stop is the far edge plus a small clearance, so the level itself is the
    thesis and the space is the invalidation.
    """
    if i < 2:
        return None
    a = float(atr if atr is not None else _atr(df, i)) or 1.0
    s = 1 if str(direction).upper() == "LONG" else -1
    close = float(df["close"].iloc[i])
    best_z = None
    for z in zones(df, i, a):
        if z["direction"] != str(direction).upper():
            continue
        if z["used"] and not allow_used:
            continue
        # the near edge must sit on the retrace side of the market
        d = (close - float(z["near"])) * s
        if d < 0.05 * a or d > max_atr * a:
            continue
        score = (0 if z["touches"] == 0 else (1 if z["touches"] == 1 else 2),
                 d, -float(z["formed"]))
        if best_z is None or score < best_z[0]:
            best_z = (score, z)
    if best_z is None:
        return None
    z = dict(best_z[1])
    probe = min(PROBE_ATR * a, 0.20 * float(z["width"]))
    if s > 0:
        entry = float(z["zone_top"]) + probe
        if entry >= close:
            entry = close - 0.05 * a
        stop = float(z["zone_bot"]) - max(0.12 * a, 0.05)
    else:
        entry = float(z["zone_bot"]) - probe
        if entry <= close:
            entry = close + 0.05 * a
        stop = float(z["zone_top"]) + max(0.12 * a, 0.05)
    z.update(entry_price=round(entry, 2), stop_loss=round(stop, 2),
             atr=a, probe=probe, near=float(z["near"]), far=float(z["far"]))
    z["risk"] = abs(entry - stop)
    z["risk_atr"] = z["risk"] / a if a > 0 else 0.0
    return z


def latest(df: pd.DataFrame, i: int, atr: Optional[float] = None) -> Optional[float]:
    """The near edge of the most recent usable OCL, for compatibility."""
    if i < 1:
        return None
    a = float(atr if atr is not None else _atr(df, i)) or 1.0
    for j in range(i, max(0, i - 12), -1):
        z = _pair(df, j, a)
        if z is None:
            continue
        st = _state(df, z, i, a)
        if not st["used"]:
            return float(st["near"])
    return None

def used_near(df: pd.DataFrame, i: int, price: float, direction: str,
              atr: Optional[float] = None, tol_atr: float = 0.60) -> Optional[dict]:
    """A spent OCL close to `price`, for the "do not wait for it" rule."""
    if i < 2:
        return None
    a = float(atr if atr is not None else _atr(df, i)) or 1.0
    best = None
    for z in zones(df, i, a):
        if z["direction"] != str(direction).upper() or not z["used"]:
            continue
        d = abs(float(price) - float(z["near"]))
        if d > tol_atr * a:
            continue
        if best is None or d < best[0]:
            best = (d, z)
    return dict(best[1]) if best is not None else None

