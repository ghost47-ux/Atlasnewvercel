import numpy as np
import pandas as pd

from trading_engine.av_sweep import _detect_sweep, _find_new_opposite_av


def _one(o, h, l, c):
    return pd.DataFrame({"open": [o], "high": [h], "low": [l], "close": [c]})


def test_a_sweep_is_a_short_not_a_long():
    df = _one(99.0, 101.5, 98.5, 99.2)
    assert _detect_sweep(df, 0, 100.0, "SHORT", 5.0) is not None
    assert _detect_sweep(df, 0, 100.0, "LONG", 5.0) is None


def test_v_sweep_is_a_long_not_a_short():
    df = _one(101.0, 101.5, 98.5, 100.4)
    assert _detect_sweep(df, 0, 100.0, "LONG", 5.0) is not None
    assert _detect_sweep(df, 0, 100.0, "SHORT", 5.0) is None


def test_new_level_is_the_reaction_pivot_not_the_sweep_extreme():
    n = 20
    low = np.full(n, 100.0)
    high = np.full(n, 101.0)
    low[5] = 90.0          # sweep extreme
    low[9] = 96.0
    low[10] = 95.0         # the new higher low
    low[11] = 96.0
    df = pd.DataFrame({"open": np.full(n, 100.0), "high": high,
                       "low": low, "close": np.full(n, 100.5)})
    out = _find_new_opposite_av(df, 15, "LONG", 5.0, sweep_bar=5, sweep_price=90.0)
    assert out is not None
    assert out["new_level"] == 95.0
    assert out["new_level_bar"] == 10


def test_new_opposite_level_must_form_after_the_sweep():
    n = 20
    low = np.full(n, 100.0)
    high = np.full(n, 101.0)
    low[5] = 90.0
    low[10] = 95.0
    df = pd.DataFrame({"open": np.full(n, 100.0), "high": high,
                       "low": low, "close": np.full(n, 100.5)})
    out = _find_new_opposite_av(df, 10, "LONG", 5.0, sweep_bar=5, sweep_price=90.0)
    # No confirmed pivot after the sweep yet: fallback is the sweep itself,
    # and the caller rejects it because bar <= new_level_bar or no retest.
    assert out is not None and out["new_level_bar"] == 10
