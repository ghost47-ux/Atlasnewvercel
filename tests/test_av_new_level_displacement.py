import numpy as np
import pandas as pd

from trading_engine.av_sweep import _find_new_opposite_av


def _frame():
    n = 20
    return pd.DataFrame({"open": np.full(n, 100.0), "high": np.full(n, 100.0),
                         "low": np.full(n, 100.0), "close": np.full(n, 100.0)})


def test_a_new_lower_high_is_used_after_the_sweep():
    df = _frame()
    df.loc[11, "high"] = 107.0
    df.loc[12, "high"] = 108.0
    df.loc[13, "high"] = 106.0
    out = _find_new_opposite_av(df, 14, "SHORT", 2.0, sweep_bar=10,
                                sweep_price=110.0)
    assert out is not None and out["new_level"] == 108.0


def test_displaced_new_high_is_not_called_a_lower_high():
    df = _frame()
    df.loc[11, "high"] = 107.0
    df.loc[12, "high"] = 112.0
    df.loc[13, "high"] = 106.0
    assert _find_new_opposite_av(df, 14, "SHORT", 2.0, sweep_bar=10,
                                 sweep_price=110.0) is None


def test_displaced_new_low_is_not_called_a_higher_low():
    df = _frame()
    df.loc[11, "low"] = 93.0
    df.loc[12, "low"] = 88.0
    df.loc[13, "low"] = 94.0
    assert _find_new_opposite_av(df, 14, "LONG", 2.0, sweep_bar=10,
                                 sweep_price=90.0) is None
