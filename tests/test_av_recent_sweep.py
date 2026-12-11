import numpy as np
import pandas as pd

from trading_engine.av_sweep import _recent_sweep


def _frame():
    n = 20
    return pd.DataFrame({"datetime": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
                         "open": np.full(n, 100.0), "high": np.full(n, 100.0),
                         "low": np.full(n, 100.0), "close": np.full(n, 100.0)})


def test_recent_a_sweep_is_found_after_the_event_bar():
    df = _frame()
    df.loc[10, ["open", "high", "low", "close"]] = [100.0, 103.0, 98.0, 99.0]
    assert _recent_sweep(df, 9, 100.0, "SHORT", 2.0) is None
    hit = _recent_sweep(df, 14, 100.0, "SHORT", 2.0)
    assert hit is not None and hit["sweep_bar"] == 10
    assert hit["sweep_price"] == 103.0


def test_recent_v_sweep_is_found_after_the_event_bar():
    df = _frame()
    df.loc[8, ["open", "high", "low", "close"]] = [100.0, 102.0, 97.0, 101.0]
    assert _recent_sweep(df, 7, 100.0, "LONG", 2.0) is None
    hit = _recent_sweep(df, 14, 100.0, "LONG", 2.0)
    assert hit is not None and hit["sweep_bar"] == 8
    assert hit["sweep_price"] == 97.0
