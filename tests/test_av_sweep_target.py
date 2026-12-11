"""The A/V path must target the OPPOSING structure, not its own level."""
from __future__ import annotations

import os
import sys
import types
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading_engine.av_sweep import (  # noqa: E402
    _compute_entry_sl_tp, _find_next_target)


class _L:
    def __init__(self, kind, price, formed):
        self.level_type = types.SimpleNamespace(value=kind)
        self.price = price
        self.formed_bar = formed
        self.invalidated = False


class _R:
    def __init__(self, levels):
        self.levels = {str(i): lv for i, lv in enumerate(levels)}


def df():
    # swing high 110 at j=6, swing low 90 at j=10
    c = [100.0] * 24
    h = [101.0] * 24
    l = [99.0] * 24
    h[6] = 110.0; c[6] = 108.0
    l[10] = 90.0; c[10] = 92.0
    return pd.DataFrame({"open": c, "high": h, "low": l, "close": c})


class TestTargetSide(unittest.TestCase):
    def test_long_targets_the_a_level_above(self):
        reg = _R([_L("V", 105.0, 2), _L("A", 108.0, 3), _L("A", 115.0, 4)])
        tp = _find_next_target(df(), 20, "LONG", 100.0, 10.0, reg)
        self.assertAlmostEqual(tp, 108.0)

    def test_short_targets_the_v_level_below(self):
        reg = _R([_L("A", 95.0, 2), _L("V", 92.0, 3), _L("V", 85.0, 4)])
        tp = _find_next_target(df(), 20, "SHORT", 100.0, 10.0, reg)
        self.assertAlmostEqual(tp, 92.0)

    def test_long_swing_fallback_uses_a_high_not_a_low(self):
        tp = _find_next_target(df(), 20, "LONG", 100.0, 10.0, None)
        self.assertGreater(tp, 100.0)

    def test_short_swing_fallback_uses_a_low_not_a_high(self):
        tp = _find_next_target(df(), 20, "SHORT", 100.0, 10.0, None)
        self.assertLess(tp, 100.0)


class TestEntryAfterDeparture(unittest.TestCase):
    def _frame(self):
        c = [100.0] * 24
        h = [101.0] * 24
        l = [99.0] * 24
        c[-3:] = [99.0, 98.0, 97.0]
        h[-3:] = [100.0, 99.0, 98.0]
        l[-3:] = [98.0, 97.0, 96.0]
        return pd.DataFrame({"open": c, "high": h, "low": l, "close": c})

    def test_departed_short_zone_quotes_nearer_than_the_edge(self):
        from unittest import mock
        with mock.patch("trading_engine.av_sweep._find_next_target",
                        return_value=80.0):
            out = _compute_entry_sl_tp(self._frame(), 23, "SHORT", 105.0,
                                       110.0, 105.0, 10.0)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out["entry_price"], 99.0, 2)
        self.assertLess(out["entry_price"], 105.0)
        self.assertGreater(out["sl"], out["entry_price"])


if __name__ == "__main__":
    unittest.main()
