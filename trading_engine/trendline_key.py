"""
trendline_key.py — the deck's TL-Key: tested twice, the third test is the trade.

Source: the MSNR deck's "KEY TRENDLINE - TL" pages (six patterns, M15), read
from the diagrams rather than the machine-translated captions:

    "the trend line must have been tested twice. On the third test, we will
     enter the trendline point. Find the KEY point that aligns with the
     trendline to maximize the trend."

A bearish line joins descending swing HIGHS; a bullish line joins ascending
swing LOWS.  Two clean touches make the line real, the THIRD test is the trade,
and — this is the part the diagrams are explicit about — the order goes in when
that test REJECTS, not while price is still leaning on the line:

  * CONFIRM (default) — the test printed on one of the last two bars, and this
    bar closes beyond it in the trade's direction.  Market entry, stop beyond
    the test and the key level.  This is what the deck's "ENTRY 3" arrows show.
  * LIMIT — a resting order exactly at the line (the naive reading).  Kept for
    A/B: measured alone it is 0/7, because a line touched to the tick is where
    the probe goes through before the move starts.

The "KEY point" clause is load-bearing: the third test must land on a horizontal
level the tape already built, so a line touched in empty air is never traded.

Why this matters here: a tested trendline is structure the price itself drew, so
it can price a bar where the named-object pipeline has no CRT / session / swing
to work with (the measured "No structural range -> staying flat", 48-69 times a
day).

The same pages carry two execution shelves, used by the play layer as ENTRY
METHODS (not as new paths):

  * FIB STEM ("cut the stem and the leaves") — the retracement of an impulse is
    the entry zone, the stop is behind the retracement extreme, the target an
    extension of the whole stem.  Enter only on the bar that resumes the
    impulse: never rest a limit inside a retracement still running.
  * ENGULFING OB — after a sweep, "the entry point will be higher than the Order
    Block": the NEAR edge of the engulfing block is the entry, not its far edge,
    and never the sweep extreme.

No lookahead: every pivot is confirmed by bars that have already closed, and
`i` is always the decision bar.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from .entry_style import _atr

# ── the trendline itself ───────────────────────────────────────────────────
PIVOT_K = 3              # bars each side of a confirmed swing
TL_LOOK = 72             # the window a line may be drawn across
TOUCH_TOL_ATR = 0.28     # a swing "touches" the line within this
MIN_TOUCHES = 2          # the deck: tested twice before the entry
TEST_PROX_ATR = 0.55     # the third test must be reached, not wished for
MIN_SEP_BARS = 4         # two touches closer than this are one touch
MIN_LEG_ATR = 1.20       # a flat fit across noise is not a trendline
SL_BUF_ATR = 0.22
BODY_TOL_ATR = 0.10      # a close this far through the line is a break, not a test
# "Find the KEY point that aligns with the trendline": the third test must land
# on a horizontal level the tape already built, and the rejection must be real.
KEY_TOL_ATR = 0.35
MIN_REJECT_ATR = 0.25
TREND_LOOK = 24          # the higher-high / lower-low agreement window
TEST_AGE = 2             # the test may be this many bars old in CONFIRM mode

# ── the shelves ───────────────────────────────────────────────────────────
FIB_LOOK = 48
FIB_MIN_LEG_ATR = 2.00
FIB_MIN_DEPTH = 0.382
FIB_MAX_DEPTH = 0.786
OB_SWEEP_LOOK = 10
OB_SWEEP_PRIOR = 30
OB_SWEEP_ATR = 0.20
OB_BODY_ATR = 0.45
OB_LOOK = 2

# ── the house geometry ────────────────────────────────────────────────────
MIN_RR = 1.2
MIN_RISK_ATR = 0.45
MAX_RISK_ATR = 2.20
COOLDOWN_BARS = 16


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def _arrays(df: pd.DataFrame):
    return (df["open"].to_numpy(float), df["high"].to_numpy(float),
            df["low"].to_numpy(float), df["close"].to_numpy(float))


def _sgn(direction: str) -> int:
    return 1 if str(direction).upper() == "LONG" else -1


def _pivots(H, L, i: int, k: int = PIVOT_K, look: int = TL_LOOK):
    """Confirmed swing highs/lows.  A pivot at j needs bars j+1..j+k, so only
    j <= i-k is knowable at the decision bar — no repainting."""
    hi, lo = [], []
    start = max(k, i - look)
    for j in range(start, i - k + 1):
        if H[j] >= H[j - k:j + k + 1].max():
            hi.append(j)
        if L[j] <= L[j - k:j + k + 1].min():
            lo.append(j)
    return hi, lo


def _fit_line(xs, ys, atr: float):
    """The line that the MOST swings actually touch.

    A trendline is drawn through the extremes, not fitted to the average of
    every swing: one spurious pivot next to a real touch would otherwise pull a
    least-squares line off the two touches that define it (and then the third
    test is measured against the wrong price).  So every pair of swings is
    tried, the pair with the most inliers wins (widest span breaks a tie), and
    the line is refitted on those inliers.

    Returns slope, intercept, kept indices -- or None if no line is tested
    twice.
    """
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if len(x) < MIN_TOUCHES:
        return None
    tol = TOUCH_TOL_ATR * atr
    best = None
    n = len(x)
    for a in range(n):
        for b in range(a + 1, n):
            span = x[b] - x[a]
            if span < MIN_SEP_BARS:
                continue
            slope = (y[b] - y[a]) / span
            icpt = y[a] - slope * x[a]
            inl = np.abs(y - (slope * x + icpt)) <= tol
            k = int(inl.sum())
            if k < MIN_TOUCHES:
                continue
            key = (k, float(span))
            if best is None or key > best[0]:
                best = (key, slope, icpt, inl)
    if best is None:
        return None
    _, slope, icpt, inl = best
    xi, yi = x[inl], y[inl]
    if len(xi) >= 2:
        slope, icpt = np.polyfit(xi, yi, 1)
    return float(slope), float(icpt), [int(v) for v in xi]


def _line_setup(df: pd.DataFrame, i: int, atr: float, direction: str):
    """The twice-tested line, its key level and the trend agreement — the part
    of the decision that does not depend on WHERE the entry is taken."""
    try:
        s = _sgn(direction)
        O, H, L, C = _arrays(df)
        if i < PIVOT_K * 2 + MIN_SEP_BARS + TREND_LOOK:
            return None
        hi_idx, lo_idx = _pivots(H, L, i)
        pts = lo_idx if s > 0 else hi_idx
        if len(pts) < MIN_TOUCHES:
            return None
        ys = [float(L[j]) if s > 0 else float(H[j]) for j in pts]
        fit = _fit_line(pts, ys, atr)
        if fit is None:
            return None
        slope, icpt, kept = fit
        if s > 0 and slope <= 0:
            return None
        if s < 0 and slope >= 0:
            return None
        kept = sorted(kept)
        if len(kept) < MIN_TOUCHES or kept[-1] - kept[0] < MIN_SEP_BARS:
            return None
        leg = abs(slope) * (kept[-1] - kept[0])
        if leg < MIN_LEG_ATR * atr:
            return None
        # trend agreement: the deck's pattern is a trend, not a wedge in chop
        if s > 0:
            agreement = (float(np.max(H[i - TREND_LOOK:i + 1]))
                         > float(np.max(H[i - 2 * TREND_LOOK:i - TREND_LOOK])))
        else:
            agreement = (float(np.min(L[i - TREND_LOOK:i + 1]))
                         < float(np.min(L[i - 2 * TREND_LOOK:i - TREND_LOOK])))
        if not agreement:
            return None
        return dict(slope=slope, icpt=icpt, kept=kept, leg=leg,
                    hi_idx=hi_idx, lo_idx=lo_idx, atr=float(atr))
    except Exception:
        return None


def _key_aligned(st: dict, test_bar: int, s: int, H, L, atr: float):
    """The KEY point the line meets above/below the test, or None.

    The deck's "find the KEY point that aligns with the trendline" is the
    price where the line and a horizontal level coincide.  In OHLC terms that
    horizontal level IS the swing the line touches -- a swing sitting on the
    line is by definition a touch, so requiring a *separate* object at the same
    price is unsatisfiable (measured: it rejected every fixture).  What can be
    required, and is not vacuous, is that the test lands at a price the market
    has already reacted from at least twice: the two fitted touches, plus at
    least one OTHER bar that traded into this price and left it.  That is a
    re-test of an accepted level, not a fresh line drawn through noise.
    """
    try:
        px = st["slope"] * test_bar + st["icpt"]
        reactions = len(st["kept"])
        lo_j = max(0, test_bar - TL_LOOK)
        for j in range(lo_j, test_bar - 1):
            if int(j) in st["kept"]:
                continue
            if abs(float(H[j]) - px) <= KEY_TOL_ATR * atr \
                    or abs(float(L[j]) - px) <= KEY_TOL_ATR * atr:
                reactions += 1
                if reactions >= len(st["kept"]) + 1:
                    break
        if reactions < len(st["kept"]) + 1:
            return None
        return px
    except Exception:
        return None


def _finish(st: dict, s: int, entry: float, base: float, atr: float,
            H, L, i: int, why: str) -> Optional[dict]:
    """Shared geometry: structural stop, structural objective, house RR."""
    stop = base - s * SL_BUF_ATR * atr
    risk = abs(entry - stop)
    if risk < MIN_RISK_ATR * atr or risk > MAX_RISK_ATR * atr:
        return None
    win = max(0, i - TL_LOOK)
    prior = (float(np.max(H[win:i + 1])) if s > 0 else float(np.min(L[win:i + 1])))
    tp = prior
    if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR:
        tp = entry + s * st["leg"]
    if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR:
        return None
    if abs(tp - entry) > 8.0 * atr:            # an unreachable objective
        tp = entry + s * 3.0 * atr
        if abs(tp - entry) / risk < MIN_RR:
            return None
    return dict(kind="TRENDLINE_KEY", direction="LONG" if s > 0 else "SHORT",
                entry=float(entry), stop=float(stop), tp=float(tp),
                rr=round(abs(tp - entry) / risk, 3),
                risk_atr=round(risk / atr, 3),
                touches=len(st["kept"]), leg_atr=round(st["leg"] / atr, 2),
                slope=round(st["slope"], 5), atr=float(atr), why=why)


def trendline_key(df: pd.DataFrame, i: int, atr: float, direction: str,
                  mode: str = "confirm") -> Optional[dict]:
    """The third test of a twice-tested line.

    LONG  : a line across ascending swing LOWS; the third dip to it is the buy.
    SHORT : a line across descending swing HIGHS; the third rally is the sell.

    mode="confirm" (default) enters on the bar that rejects the test; mode
    ="limit" rests the order exactly at the line.
    """
    s = _sgn(direction)
    try:
        O, H, L, C = _arrays(df)
        st = _line_setup(df, i, atr, direction)
        if st is None:
            return None
        slope = st["slope"]
        if mode == "limit":
            t = i
            px = float(slope * t + st["icpt"])
            close = float(C[t])
            if (close - px) * s <= 0:
                return None
            if abs(close - px) > TEST_PROX_ATR * atr or abs(close - px) < 0.05 * atr:
                return None
            ext = float(L[t]) if s > 0 else float(H[t])
            if (ext - px) * s > TOUCH_TOL_ATR * atr:
                return None
            if (close - px) * s < MIN_REJECT_ATR * atr:
                return None
            key = _key_aligned(st, t, s, H, L, atr)
            if key is None:
                return None
            base = min(float(L[t]), px, key) if s > 0 else max(float(H[t]), px, key)
            return _finish(st, s, px, base, atr, H, L, i,
                           f"third test of a {len(st['kept'])}-touch "
                           f"{'rising-low' if s > 0 else 'falling-high'} line at "
                           f"{px:.2f} (limit on the line)")

        # ── CONFIRM: the test printed, THIS bar rejected it ────────────────
        for t in range(i - 1, max(i - 1 - TEST_AGE, 0) - 1, -1):
            px = float(slope * t + st["icpt"])
            close_t = float(C[t])
            if (close_t - px) * s <= 0:
                continue                       # closed through the line = break
            if abs(close_t - px) > TEST_PROX_ATR * atr:
                continue
            ext = float(L[t]) if s > 0 else float(H[t])
            if (ext - px) * s > TOUCH_TOL_ATR * atr:
                continue                       # never actually reached the line
            if (close_t - px) * s < MIN_REJECT_ATR * atr:
                continue                       # no visible rejection
            key = _key_aligned(st, t, s, H, L, atr)
            if key is None:
                continue
            # this bar must close beyond the test bar, in the trade's direction
            trig = (float(L[t]) if s < 0 else float(H[t]))
            if (float(C[i]) - trig) * s <= 0:
                return None
            base = (max(float(H[t]), px, key) if s < 0
                    else min(float(L[t]), px, key))
            return _finish(st, s, float(C[i]), base, atr, H, L, i,
                           f"third test ({t}) of a {len(st['kept'])}-touch "
                           f"{'rising-low' if s > 0 else 'falling-high'} line at "
                           f"{px:.2f} aligned with the key {key:.2f}; "
                           f"confirmed on bar {i}")
        return None
    except Exception:
        return None


def fib_shelf(df: pd.DataFrame, i: int, atr: float,
              direction: str) -> Optional[dict]:
    """'Cut the stem and the leaves': the retracement of an impulse is the entry.

    The stem is the impulse; the leaves are its internal waves.  A retracement
    that has reached 0.382-0.786 of the stem is the zone, but the entry is only
    taken on the bar that RESUMES the stem (a close back through the prior
    bar's extreme) — resting a limit inside a retracement still running is the
    measured way this system bought into unfinished continuation.

    Stop: behind the retracement extreme (the invalidation).  Target: the 0.272
    extension of the whole stem — the deck's own "target is an extension of the
    stem", not a fixed R multiple.
    """
    try:
        s = _sgn(direction)
        O, H, L, C = _arrays(df)
        lo_i = max(0, i - FIB_LOOK)
        if i - lo_i < 12:
            return None
        if s > 0:
            k0 = int(lo_i + int(np.argmin(L[lo_i:i + 1])))
            if k0 >= i - 2:
                return None
            kh = int(k0 + int(np.argmax(H[k0:i + 1])))
            if kh <= k0 + 1:
                return None
            leg = float(H[kh]) - float(L[k0])
            if leg < FIB_MIN_LEG_ATR * atr:
                return None
            ext = float(np.min(L[kh:i + 1]))
            depth = (float(H[kh]) - ext) / leg
            if not (FIB_MIN_DEPTH <= depth <= FIB_MAX_DEPTH):
                return None
            if not (float(C[i]) > float(O[i]) and float(C[i]) > float(H[i - 1])):
                return None
            entry = float(C[i])
            stop = ext - SL_BUF_ATR * atr
            tp = float(H[kh]) + 0.272 * leg
        else:
            k0 = int(lo_i + int(np.argmax(H[lo_i:i + 1])))
            if k0 >= i - 2:
                return None
            kh = int(k0 + int(np.argmin(L[k0:i + 1])))
            if kh <= k0 + 1:
                return None
            leg = float(H[k0]) - float(L[kh])
            if leg < FIB_MIN_LEG_ATR * atr:
                return None
            ext = float(np.max(H[kh:i + 1]))
            depth = (ext - float(L[kh])) / leg
            if not (FIB_MIN_DEPTH <= depth <= FIB_MAX_DEPTH):
                return None
            if not (float(C[i]) < float(O[i]) and float(C[i]) < float(L[i - 1])):
                return None
            entry = float(C[i])
            stop = ext + SL_BUF_ATR * atr
            tp = float(L[kh]) - 0.272 * leg
        risk = abs(entry - stop)
        if risk < MIN_RISK_ATR * atr or risk > MAX_RISK_ATR * atr:
            return None
        if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR:
            return None
        return dict(kind="FIB_STEM", direction="LONG" if s > 0 else "SHORT",
                    entry=float(entry), stop=float(stop), tp=float(tp),
                    rr=round(abs(tp - entry) / risk, 3),
                    risk_atr=round(risk / atr, 3),
                    depth=round(depth, 3), stem_atr=round(leg / atr, 2),
                    atr=float(atr),
                    why=(f"{depth:.2f} retracement of a {leg / atr:.2f} ATR stem, "
                         f"resumed on this close"))
    except Exception:
        return None


def engulfing_shelf(df: pd.DataFrame, i: int, atr: float,
                    direction: str) -> Optional[dict]:
    """Engulfing OB after a sweep: enter the NEAR edge of the block.

    The deck's rule: "If there is a liquidity sweep, the entry point will be
    higher than the Order Block."  The POI is a zone; the entry is the edge
    price reaches first, not the far structural level and not the sweep extreme.
    """
    try:
        s = _sgn(direction)
        O, H, L, C = _arrays(df)
        if i < OB_SWEEP_PRIOR + OB_SWEEP_LOOK + 2:
            return None
        p_end = i - OB_SWEEP_LOOK
        p_lo = float(np.min(L[p_end - OB_SWEEP_PRIOR:p_end + 1]))
        p_hi = float(np.max(H[p_end - OB_SWEEP_PRIOR:p_end + 1]))
        w0 = i - OB_SWEEP_LOOK
        sweep_i, sweep_ext = -1, 0.0
        for k in range(w0, i + 1):
            if s > 0 and float(L[k]) < p_lo - OB_SWEEP_ATR * atr \
                    and float(C[k]) > p_lo:
                if k >= sweep_i:
                    sweep_i, sweep_ext = k, float(L[k])
            if s < 0 and float(H[k]) > p_hi + OB_SWEEP_ATR * atr \
                    and float(C[k]) < p_hi:
                if k >= sweep_i:
                    sweep_i, sweep_ext = k, float(H[k])
        if sweep_i < 0 or sweep_i >= i:
            return None
        eng = None
        for j in (i, i - 1):
            if j <= max(sweep_i, 1) or i - j > OB_LOOK:
                continue
            bo = float(C[j]) - float(O[j])
            bp = float(C[j - 1]) - float(O[j - 1])
            rng = float(H[j]) - float(L[j])
            if rng <= 1e-9:
                continue
            clpos = (float(C[j]) - float(L[j])) / rng
            if s > 0:
                if bo > 0 and bp < 0 and float(C[j]) >= float(O[j - 1]) \
                        and float(O[j]) <= float(C[j - 1]) \
                        and bo >= OB_BODY_ATR * atr and clpos >= 0.55:
                    eng = j
                    break
            else:
                if bo < 0 and bp > 0 and float(C[j]) <= float(O[j - 1]) \
                        and float(O[j]) >= float(C[j - 1]) \
                        and -bo >= OB_BODY_ATR * atr and clpos <= 0.45:
                    eng = j
                    break
        if eng is None:
            return None
        ob_hi = max(float(O[eng - 1]), float(C[eng - 1]))
        ob_lo = min(float(O[eng - 1]), float(C[eng - 1]))
        close = float(C[i])
        if s > 0:
            entry = ob_hi
            if entry >= close:
                return None
            stop = sweep_ext - SL_BUF_ATR * atr
            tp = float(np.max(H[max(0, i - FIB_LOOK):i + 1]))
        else:
            entry = ob_lo
            if entry <= close:
                return None
            stop = sweep_ext + SL_BUF_ATR * atr
            tp = float(np.min(L[max(0, i - FIB_LOOK):i + 1]))
        risk = abs(entry - stop)
        if risk < MIN_RISK_ATR * atr or risk > MAX_RISK_ATR * atr:
            return None
        if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR:
            tp = entry + s * max(2.0 * risk, 2.0 * atr)
            if abs(tp - entry) / risk < MIN_RR:
                return None
        return dict(kind="ENGULFING_OB", direction="LONG" if s > 0 else "SHORT",
                    entry=float(entry), stop=float(stop), tp=float(tp),
                    rr=round(abs(tp - entry) / risk, 3),
                    risk_atr=round(risk / atr, 3),
                    block_hi=round(ob_hi, 2), block_lo=round(ob_lo, 2),
                    sweep=round(sweep_ext, 2), atr=float(atr),
                    why=(f"engulfing OB {ob_lo:.2f}-{ob_hi:.2f} after a sweep to "
                         f"{sweep_ext:.2f}; entry at the near edge {entry:.2f}"))
    except Exception:
        return None


def tape_shelf(df: pd.DataFrame, i: int, atr: float,
               direction: str) -> Optional[dict]:
    """The best tape-built entry for this bar, in the deck's own order of
    significance: a twice-tested line, then an engulfing block left by a sweep,
    then the stem's retracement."""
    for fn in (trendline_key, engulfing_shelf, fib_shelf):
        out = fn(df, i, atr, direction)
        if out is not None:
            return out
    return None


def shelf_geometry(df: pd.DataFrame, i: int, direction: str) -> Optional[tuple]:
    """(entry, stop, why) for the play layer, in the given direction."""
    a = _atr(df, i)
    if not np.isfinite(a) or a <= 0:
        return None
    sh = tape_shelf(df, i, a, direction)
    if sh is None:
        return None
    return float(sh["entry"]), float(sh["stop"]), f"{sh['kind']}: {sh['why']}"


def trendline_key_trade(df: pd.DataFrame, i: int, memory=None,
                        main_reg: str = "", sub_clf: str = "") -> Optional[dict]:
    """The generator entry point: a TL-Key trade built from the tape alone.

    This is the OHLC-derived structure fallback.  It is called on the bars where
    the named-object pipeline has no range to price, so it must stand on its own:
    a tested line, a structural invalidation and a real objective, or nothing.
    """
    try:
        a = _atr(df, i)
        if not np.isfinite(a) or a <= 0:
            return None
        mode = os.environ.get("ATLAS_TL_KEY_MODE", "confirm")
        best = None
        for d in ("LONG", "SHORT"):
            sh = trendline_key(df, i, a, d, mode=mode)
            if sh is None:
                continue
            if best is None or float(sh["rr"]) > float(best["rr"]):
                best = sh
        if best is None:
            return None
        d = best["direction"]
        entry = float(best["entry"])
        stop = float(best["stop"])
        tp = float(best["tp"])
        risk = abs(entry - stop)
        if risk <= 1e-9:
            return None
        if memory is not None:
            st = getattr(memory, "_trendline_key_state", None)
            if st is None:
                st = {"last": {"LONG": -999, "SHORT": -999}}
                try:
                    memory._trendline_key_state = st
                except Exception:
                    pass
            if i - int(st["last"].get(d, -999)) < COOLDOWN_BARS:
                return None
            try:
                if memory.is_campaign_fired(d, entry, a, bar=i):
                    return None
            except Exception:
                pass
            st["last"][d] = i
        bt = df["datetime"].iloc[i] if "datetime" in df.columns else None
        return {
            "bar_idx": int(i), "bar_time": bt,
            "direction": d,
            "entry_price": round(entry, 2), "stop_loss": round(stop, 2),
            "take_profit": round(tp, 2), "tp_fill_wait": round(tp, 2),
            "position_size": 1.0, "composite": 68.0, "abs_composite": 68.0,
            "opportunity_score": 0.68, "setup_tier": "MEDIUM",
            "setup_scenario": "TRENDLINE_KEY", "setup_path": "TRENDLINE_KEY",
            "sweep_type": "TRENDLINE_KEY", "sweep_reclaim": False,
            "main_regime": main_reg, "sub_classifier": sub_clf,
            "structural_rr": round(abs(tp - entry) / risk, 3),
            "execution_type": ("MARKET" if mode == "confirm" else "LIMIT"),
            "exec_kind": ("MARKET" if mode == "confirm" else "LIMIT"),
            "entry_kind": ("TRENDLINE_KEY_CONFIRM" if mode == "confirm"
                           else "TRENDLINE_KEY_LIMIT"),
            "crt_entry_level": round(entry, 2),
            "enh_entry_hint": "TRENDLINE_KEY",
            "used_structural_tp": True, "setup_state": "SCORED",
            "trendline_key": dict(best),
            "path_play": (f"TRENDLINE_KEY: {best['why']}; "
                          f"stop {best['risk_atr']:.2f} ATR beyond the test, "
                          f"target {tp:.2f} ({best['rr']:.2f}R)"),
        }
    except Exception:
        return None
