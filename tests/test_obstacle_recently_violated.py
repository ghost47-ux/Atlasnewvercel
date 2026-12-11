"""TRADER READ stand-down must read the tape, not a stale level label.

Nov 17 00:00: a LEVEL_REACTION SHORT was stood down because its target sat
"only 0.30R before 3858.85" — yet bar 00:15 traded straight through the level
(low 3854.16) and price ran to 3843.64 by 01:15.  An obstacle the last two
bars have pierced by a real margin is consumed; the stand-down must waive.
"""
import numpy as np
import pandas as pd

from trading_engine.opportunity import _obstacle_recently_violated


def _df(lows, highs):
    n = len(lows)
    return pd.DataFrame({
        "open": np.full(n, 100.0), "high": np.asarray(highs, float),
        "low": np.asarray(lows, float), "close": np.full(n, 99.0)})


def test_consumed_support_waives_short_standdown():
    # Support 3858.85; last two bars traded below it by >0.10 ATR (ATR 4).
    df = _df([3854.16, 3852.53], [3861.45, 3861.79])
    assert _obstacle_recently_violated(df, 2, 3858.85, "SHORT", 4.0)


def test_graze_that_does_not_pierce_keeps_veto():
    # Bar tagged 3859.0 (0.1 ATR margin = 0.4 below 3858.85 → 3858.45 needed).
    df = _df([3859.0, 3859.2], [3861.45, 3861.79])
    assert not _obstacle_recently_violated(df, 2, 3858.85, "SHORT", 4.0)


def test_violation_inside_lookback_only():
    # Violated 3 bars ago, but the stand-down reads the last 2 bars only.
    df = _df([3854.16, 3860.0, 3860.5], [3861.45, 3861.79, 3862.0])
    assert not _obstacle_recently_violated(df, 3, 3858.85, "SHORT", 4.0)


def test_long_mirror_resistance_consumed():
    df = _df([99.0, 99.5], [106.0, 105.5])
    assert _obstacle_recently_violated(df, 2, 105.0, "LONG", 2.0)


def test_infinite_obstacle_is_safe():
    df = _df([99.0, 99.0], [101.0, 101.0])
    assert not _obstacle_recently_violated(df, 2, float("nan"), "SHORT", 2.0)
