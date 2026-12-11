"""FRESH-PIVOT TIER -- confidence lift for extremes still being made.

THE EVIDENCE (PLAN 34.2, measured over the whole corpus on the engine frame,
5M sub-bars aligned correctly against each 15M bar):

    extreme formed in sub-bar 3 of 3   n=24   WR 70.8%   +489.97
    extreme formed in sub-bar 1-2      n=46   WR 52.2%   +274.03

        sep17  87.5% vs 63.6%      sep18  57.1% vs 53.8%
        sep28  66.7% vs 50.0%      sep29  60.0% vs 53.8%
        sep30 100.0% vs 20.0%

FIVE OF FIVE DAYS AGREE. The sign is the opposite of the intuition: an extreme
still being made at the bar's close is the BETTER trade.

THE MECHANISM, measured directly as `after_ext` -- how far price travelled away
from the extreme inside its own 15M bar:

    early (sub 1-2)   +0.55 ATR    the level was tested by 10 minutes of travel
    late  (sub 3)     +0.21 ATR    the level is fresh, barely moved from

A level that formed early has already been tested and price coming back to it
has already had its chance to be rejected. A level that formed in the last
third is where demand first appeared.

THIS IS A TIER, NEVER A GATE. Refusing sub-bar 3 would delete 17 of its 24
trades, all winners, worth +533.76. It is the same shape as the high-contact
tier (PLAN 31.5) and it earns the same treatment: MORE confidence, never
exclusion.

ARCHITECTURE. Computed at generation from the three 5M sub-bars that compose
the pivot's own 15M bar. All of them have printed at the 15M close, so there
is no lookahead and no second calendar. If no 5M frame is available the tier
does nothing.
"""
import numpy as np
import pandas as pd

FRESH_SUBBAR = 3          # the extreme formed in the last third
MAX_BOOST = 0.10          # confidence ceiling


def fresh_pivot_tier(df15: pd.DataFrame, pivot_bar: int, direction: str,
                     df5: pd.DataFrame = None):
    """(is_fresh, recovery_atr, detail).

    True when the pivot bar's own extreme was made in its LAST 5M sub-bar --
    i.e. still fresh at the 15M close. Returns False (never raises) when there
    is no usable 5M frame, so every caller keeps its prior behaviour exactly.
    """
    try:
        if df5 is None or df15 is None:
            return False, float("nan"), "no_5m_frame"
        if pivot_bar < 0 or pivot_bar >= len(df15):
            return False, float("nan"), "pivot_out_of_range"
        t0 = pd.Timestamp(df15["datetime"].iloc[pivot_bar])
        v = df5["datetime"].values.astype("datetime64[ns]").astype("int64")
        m = np.where((v >= t0.value)
                     & (v < t0.value + 15 * 60 * 10 ** 9))[0]
        if len(m) != 3:
            # partial or missing window -- never guess which third it was
            return False, float("nan"), f"subbars_{len(m)}_incomplete"
        lows = df5["low"].to_numpy(float)[m]
        highs = df5["high"].to_numpy(float)[m]
        closes = df5["close"].to_numpy(float)[m]
        long_ = str(direction).upper() == "LONG"
        ext = float(lows.min() if long_ else highs.max())
        pivot_px = float(df15["low"].iloc[pivot_bar] if long_
                         else df15["high"].iloc[pivot_bar])
        if abs(ext - pivot_px) > 1e-6:
            # the 15M extreme is not in this window -- refuse to guess
            return False, float("nan"), "extreme_outside_window"
        k = int(np.argmin(lows)) if long_ else int(np.argmax(highs))
        # how far price travelled away from the extreme inside its own bar
        rec = (float(closes[-1]) - ext) if long_ else (ext - float(closes[-1]))
        a = 0.0
        try:
            from trading_engine.config import ATR_COL
            av = pd.to_numeric(pd.Series([df15[ATR_COL].iloc[pivot_bar]]),
                               errors="coerce").iloc[0]
            a = float(av) if np.isfinite(av) else 0.0
        except Exception:
            try:
                av = pd.to_numeric(
                    pd.Series([df15["atr"].iloc[pivot_bar]]),
                    errors="coerce").iloc[0]
                a = float(av) if np.isfinite(av) else 0.0
            except Exception:
                a = 0.0
        if a <= 0:
            return False, float("nan"), "no_atr"
        fresh = (k + 1) >= FRESH_SUBBAR
        return bool(fresh), round(rec / a, 3), (
            f"fresh_pivot_sub{k+1}_of_3" if fresh
            else f"aged_pivot_sub{k+1}_of_3")
    except Exception:
        return False, float("nan"), "tier_error"


def tier_boost(score: float, is_fresh: bool) -> float:
    """Additive confidence lift, clipped. Never lowers, never refuses."""
    if not is_fresh:
        return float(score)
    return float(min(1.0, float(score) + MAX_BOOST))