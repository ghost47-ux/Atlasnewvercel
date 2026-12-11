import numpy as np
import pandas as pd

from trading_engine.direction_flip import direction_flip, flip_stop_target


def _frame(n=110):
    return pd.DataFrame({"open": np.full(n, 110.0), "high": np.full(n, 120.0),
                         "low": np.full(n, 100.0), "close": np.full(n, 110.0)})


def test_only_the_late_side_is_flipped():
    df = _frame()
    flip, _, _ = direction_flip(df, 105, 118.0, "LONG", "BOUNCE_JOIN")
    assert flip is True
    flip, _, _ = direction_flip(df, 105, 118.0, "SHORT", "BOUNCE_JOIN")
    assert flip is False
    flip, _, _ = direction_flip(df, 105, 102.0, "SHORT", "BOUNCE_JOIN")
    assert flip is True
    flip, _, _ = direction_flip(df, 105, 102.0, "LONG", "BOUNCE_JOIN")
    assert flip is False


def test_flip_stop_is_on_the_loss_side():
    assert flip_stop_target(100.0, 2.0, 3.0, "LONG") == (98.0, 106.0)
    assert flip_stop_target(100.0, 2.0, 3.0, "SHORT") == (102.0, 94.0)
