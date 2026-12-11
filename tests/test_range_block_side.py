import numpy as np
import pandas as pd

from trading_engine.range_block import range_block


def _frame(n=110):
    return pd.DataFrame({"open": np.full(n, 110.0), "high": np.full(n, 120.0),
                         "low": np.full(n, 100.0), "close": np.full(n, 110.0),
                         "mkt_mode": ["RANGE"] * n})


def test_range_block_blocks_only_the_late_side():
    df = _frame()
    assert range_block(df, 105, 118.0, "LONG", "BOUNCE_JOIN")[0] is True
    assert range_block(df, 105, 118.0, "SHORT", "BOUNCE_JOIN")[0] is False
    assert range_block(df, 105, 102.0, "SHORT", "BOUNCE_JOIN")[0] is True
    assert range_block(df, 105, 102.0, "LONG", "BOUNCE_JOIN")[0] is False
