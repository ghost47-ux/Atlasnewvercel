"""OCL is the gap/overlap SPACE between same-colour candles, not a body."""
from __future__ import annotations

import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading_engine import ocl  # noqa: E402


def frame(opens, closes, highs=None, lows=None):
    n = len(closes)
    highs = highs if highs is not None else [c + 0.5 for c in closes]
    lows = lows if lows is not None else [c - 0.5 for c in closes]
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
    })


class TestOclSpace(unittest.TestCase):
    def test_demand_zone_is_the_gap_interface_not_the_bodies(self):
        # two bullish candles: first closes 101.0, second opens 101.2
        df = frame([100.0, 101.2, 101.3, 101.3, 101.3],
                   [101.0, 102.0, 101.4, 101.4, 101.4])
        z = ocl.best(df, 4, "LONG", max_atr=3.0)
        self.assertIsNotNone(z)
        self.assertAlmostEqual(z["zone_bot"], 101.0, 2)
        self.assertAlmostEqual(z["zone_top"], 101.2, 2)
        # quote at the near edge, a few pips toward the market
        self.assertGreater(z["entry_price"], z["zone_top"])
        self.assertLess(z["entry_price"], z["zone_top"] + 0.1)
        self.assertLess(z["stop_loss"], z["zone_bot"])

    def test_overlap_uses_the_interface_not_the_body_midpoint(self):
        # first closes 101.0, second opens 100.6 -> overlap 100.6..101.0
        df = frame([100.0, 100.6, 100.8, 100.8, 100.8],
                   [101.0, 101.4, 100.9, 100.9, 100.9])
        z = [x for x in ocl.zones(df, 2) if x["formed"] == 1][0]
        self.assertAlmostEqual(z["zone_bot"], 100.6, 2)
        self.assertAlmostEqual(z["zone_top"], 101.0, 2)
        self.assertAlmostEqual(z["near"], 101.0, 2)

    def test_close_through_the_far_edge_consumes_the_space(self):
        df = frame([100.0, 101.2, 101.0, 100.2, 99.8],
                   [101.0, 102.0, 100.9, 100.2, 99.8])
        zones = ocl.zones(df, 4)
        demand = [z for z in zones if z["side"] == "DEMAND"]
        self.assertTrue(any(z["consumed"] for z in demand))
        self.assertIsNone(ocl.best(df, 4, "LONG", max_atr=3.0))

    def test_wick_through_and_leave_behind_is_used(self):
        # sweep below the space, reclaim, then run away from it
        df = frame([100.0, 101.2, 101.0, 102.0, 103.5],
                   [101.0, 102.0, 101.1, 102.2, 103.5],
                   highs=[100.5, 102.5, 101.4, 102.5, 103.8],
                   lows=[99.5, 101.1, 100.4, 101.8, 103.2])
        zones = ocl.zones(df, 4)
        first = [z for z in zones if z["formed"] == 1][0]
        self.assertTrue(first["swept"])
        self.assertTrue(first["used"])
        self.assertIn(first["reason"], ("SWEPT_AND_LEFT_BEHIND", "REPEATEDLY_TESTED"))


if __name__ == "__main__":
    unittest.main()
