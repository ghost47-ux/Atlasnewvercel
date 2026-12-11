import numpy as np
import pandas as pd

from trading_engine.behavior import CandlestickGeometryEngine


def _frame(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"])


def test_followthrough_uses_only_prior_and_current_bars():
    b = CandlestickGeometryEngine()
    up = _frame([(100, 101, 99, 100), (100, 105, 99, 104), (104, 106, 103, 106)])
    assert b._followthrough_gate(up, 2, 1.0, "LONG") is True
    assert b._followthrough_gate(up, 2, 1.0, "SHORT") is False
    down = _frame([(100, 101, 99, 100), (100, 101, 95, 96), (96, 97, 94, 94)])
    assert b._followthrough_gate(down, 2, 1.0, "SHORT") is True
    assert b._followthrough_gate(down, 2, 1.0, "LONG") is False


def test_followthrough_does_not_change_when_a_future_bar_exists():
    b = CandlestickGeometryEngine()
    base = _frame([(100, 101, 99, 100), (100, 105, 99, 104), (104, 105, 103, 104)])
    future = _frame([(100, 101, 99, 100), (100, 105, 99, 104), (104, 105, 103, 104),
                     (104, 120, 103, 120)])
    assert (b._followthrough_gate(base, 2, 1.0, "LONG")
            == b._followthrough_gate(future, 2, 1.0, "LONG") is False)
