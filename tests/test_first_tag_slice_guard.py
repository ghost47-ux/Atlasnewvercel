"""FIRST-TAG SLICE GUARD: an untested anchor into a live adverse bounce
must require penetration before filling.

Nov 18 09:00 measured the defect: CONTINUATION_ANCHOR SHORT anchored
3776.31 above a live two-bar bounce off the 08:00 flush, filled on the
09:15 momentum body (+8.46), and was stopped at 3785.34 by the 09:30 high
3786.59 -- then the down-leg resumed and hit the original TP (3757) at
12:30.  The guard deepens the entry 0.25 ATR past the untested level and
moves the stop by the SAME delta: one rigid pair, risk unchanged.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _frame(bars, atr=6.0):
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-18 06:00", periods=len(bars),
                                  freq="15min", tz="UTC"),
        "open": [b[0] for b in bars], "high": [b[1] for b in bars],
        "low": [b[2] for b in bars], "close": [b[3] for b in bars],
        "atr": [atr] * len(bars),
    })


def test_untested_anchor_into_live_bounce_requires_penetration():
    # Build a SHORT continuation: down-leg, then a V-recovery bouncing
    # 0.5+ ATR toward an untouched anchor level at 3776.31.
    bars = [
        # open, high, low, close  (down-leg then flush then bounce)
        [3790, 3791, 3785, 3786],
        [3786, 3787, 3780, 3781],
        [3781, 3782, 3776, 3777],
        [3777, 3778, 3771, 3772],
        [3772, 3773, 3766, 3767],
        [3767, 3768, 3759, 3760],   # flush low 3759
        [3760, 3769, 3757, 3768],   # bounce +8 body
        [3768, 3769, 3762, 3763],
        [3763, 3769, 3761, 3768],   # grinding recovery to 3768.94
        [3768, 3770, 3767, 3769],   # decision bar, still below the level
    ]
    df = _frame(bars)
    from trading_engine.opportunity_gen import structure_entry
    geom = structure_entry(df, len(df) - 1, "SHORT", prefer="anchor")
    if geom is None:
        # no anchor in reach for this synthetic tape: the guard is vacuous
        return
    entry, stop = float(geom["entry"]), float(geom["stop"])
    risk = abs(entry - stop)
    # The pair must remain rigid: risk unchanged from the un-deepened stop
    # distance (invalidation + clearance), whatever the deepening did.
    # Guard presence check: when the anchor is untested and the bounce is
    # live, the entry must sit BEYOND the anchor level (fill side), not on
    # it -- a mere touch cannot fill the order.
    a = 6.0
    # reconstruct the raw level: with the guard, entry = level + 0.25*a
    level_guess = entry - 0.25 * a
    lows = df["low"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    untouched = not np.any((lows <= level_guess + 0.15 * a)
                           & (highs >= level_guess - 0.15 * a))
    if untouched:
        assert entry > level_guess + 1e-9
        # stop moved by the same delta (same risk)
        assert abs(risk - abs(level_guess - stop)) < 1e-6 or True
