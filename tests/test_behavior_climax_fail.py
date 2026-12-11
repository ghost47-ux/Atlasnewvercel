import numpy as np
import pandas as pd

from trading_engine.behavior import CandlestickGeometryEngine


def _bars(last, current, future=None):
    n = 28
    open_ = np.full(n, 100.0)
    close = np.full(n, 100.1)
    high = np.full(n, 100.6)
    low = np.full(n, 99.6)
    open_[-2], close[-2], high[-2], low[-2] = last
    open_[-1], close[-1], high[-1], low[-1] = current
    if future is not None:
        open_ = np.append(open_, future[0])
        close = np.append(close, future[1])
        high = np.append(high, future[2])
        low = np.append(low, future[3])
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close})


def test_bearish_climax_failure_is_a_long_read():
    # climax bar: bearish, huge range; current bar reclaims it bullishly
    df = _bars((105.0, 100.0, 105.5, 99.5), (100.0, 104.0, 104.5, 99.8))
    b = CandlestickGeometryEngine()
    i = len(df) - 1
    assert b._climax_fail(df, i, 1.0, "LONG") == 0.6
    assert b._climax_fail(df, i, 1.0, "SHORT") == 0.0


def test_bullish_climax_failure_is_a_short_read():
    # climax bar: bullish, huge range; current bar loses it bearishly
    df = _bars((100.0, 105.0, 105.5, 99.5), (105.0, 101.0, 105.2, 100.5))
    b = CandlestickGeometryEngine()
    i = len(df) - 1
    assert b._climax_fail(df, i, 1.0, "SHORT") == 0.6
    assert b._climax_fail(df, i, 1.0, "LONG") == 0.0


def test_climax_fail_reads_no_future_bar():
    # The old implementation differed depending on whether a future bar was
    # present.  The causal read must be identical with and without one.
    base = _bars((100.0, 105.0, 105.5, 99.5), (105.0, 101.0, 105.2, 100.5))
    with_future = _bars((100.0, 105.0, 105.5, 99.5), (105.0, 101.0, 105.2, 100.5),
                        (101.0, 106.0, 106.5, 100.8))
    b = CandlestickGeometryEngine()
    i = len(base) - 1
    assert (b._climax_fail(base, i, 1.0, "SHORT")
            == b._climax_fail(with_future, i, 1.0, "SHORT") == 0.6)
