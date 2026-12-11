"""Fresh, unused key levels bias every path's entry (not just one path)."""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trading_engine import path_plays as PP


def frame(bars, atr=2.0):
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-17 00:00", periods=len(bars), freq="15min", tz="UTC"),
        "open": [b[0] for b in bars], "high": [b[1] for b in bars],
        "low": [b[2] for b in bars], "close": [b[3] for b in bars],
        "atr": [atr] * len(bars), "main_regime": ["TREND"] * len(bars),
    })


class FreshLevelAnchorTest(unittest.TestCase):
    def _long(self):
        bars = []
        for k in range(30):
            c = 100.0 + 0.1 * k
            bars.append([c - 0.4, c + 0.8, c - 0.8, c])
        # a confirmed 15M swing low at 99.10, then price holds above it
        bars[10] = [100.0, 100.6, 99.10, 100.2]
        bars[9] = [100.2, 100.8, 99.8, 100.0]
        bars[11] = [100.1, 101.0, 99.7, 100.8]
        bars[-1] = [101.4, 102.3, 101.2, 102.0]
        return frame(bars)

    def _trade(self):
        return {"direction": "LONG", "setup_path": "BOUNCE_JOIN",
                "entry_price": 101.0, "stop_loss": 96.0,
                "take_profit": 110.0}

    def test_fresh_swing_low_is_favoured_over_an_entry_in_air(self):
        df = self._long()
        i = len(df) - 1
        g = {"grade": "WEAK", "score": -0.05, "expansion": 0.0, "enter_atr": 0.9}
        out = PP._fresh_level_anchor(self._trade(), df, i, g)
        self.assertIsNotNone(out)
        self.assertTrue(out.get("fresh_level"))
        self.assertLess(out["entry_price"], 101.0)
        self.assertGreaterEqual(out["structural_rr"], 1.2)
        self.assertTrue("SWING_L" in str(out.get("key_level", ""))
                        or "OCL" in str(out.get("key_level", "")))
        self.assertLessEqual(abs(out["entry_price"] - out["stop_loss"]),
                             abs(101.0 - 96.0) + 1e-9)

    def test_mirror_short_fresh_swing_high(self):
        bars = []
        for k in range(30):
            c = 110.0 - 0.1 * k
            bars.append([c + 0.4, c + 0.8, c - 0.8, c])
        bars[10] = [110.0, 110.9, 109.4, 109.8]
        bars[9] = [109.8, 110.2, 109.2, 110.0]
        bars[11] = [109.9, 110.3, 109.0, 109.2]
        bars[-1] = [108.6, 108.8, 107.7, 108.0]
        df = frame(bars)
        trade = {"direction": "SHORT", "setup_path": "FLAG_REJECT",
                 "entry_price": 109.0, "stop_loss": 114.0,
                 "take_profit": 100.0}
        g = {"grade": "WEAK", "score": -0.05, "expansion": 0.0, "enter_atr": 0.9}
        out = PP._fresh_level_anchor(trade, df, len(df) - 1, g)
        self.assertIsNotNone(out)
        self.assertTrue(out.get("fresh_level"))
        self.assertGreater(out["entry_price"], 109.0)
        self.assertTrue("SWING_H" in str(out.get("key_level", ""))
                        or "OCL" in str(out.get("key_level", "")))

    def test_no_fresh_level_leaves_the_path_alone(self):
        bars = [[100.0, 100.4, 99.6, 100.0] for _ in range(30)]
        df = frame(bars)
        out = PP._fresh_level_anchor(self._trade(), df, len(df) - 1,
                                     {"grade": "WEAK", "score": 0.0, "expansion": 0.0})
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()