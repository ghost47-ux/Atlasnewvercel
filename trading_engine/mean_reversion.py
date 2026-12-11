"""RANGE-FADE mean-reversion path (Dec round, user charter).

The user's spec, implemented verbatim:
  * Runs when the regime is RANGING -- the range is ALWAYS BUILDABLE from
    the tape (the 'No structural range ... staying flat' hole dies here).
  * Entries fire at the WICKS -- a resting LIMIT at the boundary itself,
    placed after a wick-touch with a rejection close proves the edge is
    defended. Never at bodies.
  * Target is the range MIDPOINT (the rotation the range is paying).
  * The favoured side is the one that agrees with the LARGER multi-day
    context trend; the counter-side needs a stronger rejection to ship.
Trader logic: in a range, the edge is the boundary, not the body; in a
larger uptrend, buying the defended range LOW is the trade, shorting the
top must prove itself harder.
"""
from typing import Optional

_LAST_REJECTS = []

def range_fade(df, i: int, memory=None) -> Optional[dict]:
    def _bail(reason: str):
        try:
            _LAST_REJECTS.append((int(i), "MR:" + reason))
        except Exception:
            pass
        return None
    try:
        if i < 30:
            return _bail("no history")
        atr = float(df["atr"].iloc[i]) or 1.0
        if atr <= 0:
            return _bail("no atr")
        cl = float(df["close"].iloc[i])
        o = float(df["open"].iloc[i]); h = float(df["high"].iloc[i])
        l = float(df["low"].iloc[i])
        # -- THE RANGE IS ALWAYS BUILDABLE (coverage charter) ---------------
        # 24-bar tape range; the regime check is OBJECTIVE: the tape must
        # be rotating (midpoint crossed >= 2x in 24 bars) and not be in a
        # one-direction displacement (day net > 3 ATR = trend day; the
        # trend paths own that tape).
        w = 24
        hi = float(df["high"].iloc[i - w + 1:i + 1].max())
        lo = float(df["low"].iloc[i - w + 1:i + 1].min())
        mid = (hi + lo) / 2.0
        rng = hi - lo
        if rng < 2.0 * atr:
            return _bail(f"range {rng:.1f} < 2.0 ATR (not a tradeable range)")
        closes = df["close"].iloc[i - w + 1:i + 1].astype(float).to_numpy()
        crossings = int(((closes[:-1] < mid) != (closes[1:] < mid)).sum())
        if crossings < 2:
            return _bail(f"only {crossings} midpoint crossings (not rotating)")
        day_open = float(df["open"].iloc[8]) if len(df) > 8 else float("nan")
        day_net = cl - day_open
        if day_net == day_net and abs(day_net) > 3.0 * atr:
            return _bail(f"trend day (net {day_net:+.1f} > 3 ATR) -- trend paths own it")
        # -- MULTI-DAY CONTEXT SIDE (the user's charter) --------------------
        net3d = cl - float(df["close"].iloc[max(0, i - 3 * 96)])
        big_up = net3d >= 1.0 * atr
        big_dn = net3d <= -1.0 * atr
        # -- WICK-TOUCH ENTRY (never bodies) --------------------------------
        # A recent bar's WICK touched the boundary (within 0.10 ATR) and
        # its close rejected it.  The ENTRY is then a resting LIMIT at the
        # boundary itself -- entering AT the wick, as the charter says --
        # so the next rotation touch fills it instead of paying the full
        # wick-to-close distance as risk.  Stop beyond the boundary's
        # recent wick extreme (+0.15 ATR, capped 1.0 ATR total), target
        # the midpoint.
        rec = df.iloc[max(0, i - 3):i + 1]
        _touch_lo = bool((rec["low"] <= lo + 0.10 * atr).any())
        _touch_hi = bool((rec["high"] >= hi - 0.10 * atr).any())
        if _touch_lo and cl > lo + 0.10 * atr:
            direction = "LONG"
            entry = lo + 0.05 * atr
            wick_ext = float(rec["low"].min())
            stop = wick_ext - max(0.45 * atr,
                                  (entry - wick_ext) + 0.15 * atr)
            tp = mid
        elif _touch_hi and cl < hi - 0.10 * atr:
            direction = "SHORT"
            entry = hi - 0.05 * atr
            wick_ext = float(rec["high"].max())
            stop = wick_ext + max(0.45 * atr,
                                  (wick_ext - entry) + 0.15 * atr)
            tp = mid
        else:
            return _bail("no boundary wick-touch with rejection close")
        aligned = (direction == "LONG" and big_up) or \
                  (direction == "SHORT" and big_dn)
        if not aligned and not (big_up or big_dn):
            aligned = True  # no larger-trend context: both sides equal
        # mr_aligned rides the candidate: the wrapper's counter-trend
        # block exempts ONLY the side the larger tape actually supports
        # (wick rejection at the boundary IS the exhaustion evidence;
        # the counter side keeps the full block).
        # -- RISK / TARGET (no SL widening, honest geometry) ----------------
        risk = abs(entry - stop)
        if risk < 0.30 * atr:
            return _bail(f"risk {risk:.2f} < 0.30 ATR (stop hugs the "
                         f"boundary -- not beyond the wick)")
        if risk > 1.00 * atr:
            return _bail(f"risk {risk:.2f} > 1.0 ATR cap (stop too far "
                         f"beyond the boundary -- not a defended edge)")
        reward = abs(tp - entry)
        rr = reward / max(risk, 1e-9)
        floor = 1.0 if aligned else 1.3
        if rr < floor:
            return _bail(f"rr {rr:.2f} < {floor} ({'aligned' if aligned else 'counter'})")
        if not ((direction == "LONG" and stop < entry < tp)
                or (direction == "SHORT" and tp < entry < stop)):
            return _bail("geometry not ordered")
        return {
            "direction": direction,
            "setup_path": "RANGE_FADE",
            "setup_tier": "B",
            "execution_type": "LIMIT",
            # scoring contract: downstream consumers (live journal, Bybit
            # execution planner) read these off every candidate — the wick
            # rejection off a defended boundary with a ≥1.0R midpoint target
            # is a B-tier setup.
            "opportunity_score": 0.62 if aligned else 0.58,
            "setup_state": "SCORED",
            "setup_quality": 4 if aligned else 3,
            "bar_time": str(df["datetime"].iloc[i]) if "datetime" in df.columns else None,
            "entry_price": round(entry, 2),
            "stop_loss": round(stop, 2),
            "take_profit": round(tp, 2),
            "entry_kind": "RANGE_FADE_WICK_REJECT",
            "mr_aligned": bool(aligned),
            "price_action_reason": (
                f"range {lo:.2f}-{hi:.2f} rotating ({crossings} midpoint "
                f"crossings/24 bars); a WICK touched the "
                f"{'low' if direction == 'LONG' else 'high'} boundary "
                f"({'aligned with' if aligned else 'against'} the 3-day "
                f"context {net3d:+.1f}) and the close rejected it; resting "
                f"LIMIT at the boundary {entry:.2f}, stop beyond the wick "
                f"{stop:.2f}, target the range midpoint {tp:.2f}"),
        }
    except Exception:
        return None
