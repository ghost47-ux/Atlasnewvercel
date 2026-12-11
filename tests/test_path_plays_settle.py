"""The sweep entry is the level, and every conversion leaves through the judges.

Two defects, both wiring shape rather than strategy:

  * SL#7 (Nov 17, 08:15) bought the close 3868.15 -- the MIDDLE of the sweep
    leg -- when the 08:00 bar had put the sweep low in at 3862.50.  The trade
    is a sweep path priced in the middle of its own sweep; the entry belongs
    at the swept level.
  * `play()` had three conversion exits (STRUCTURE_SIDE, the direction FLIP,
    re-entry) that returned without passing the trigger-retrace / live-extreme
    judges, so the same stop mistake was repaired on one path and shipped on
    another.
"""
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trading_engine import path_plays as PP  # noqa: E402


def frame(bars, atr=None):
    o = [b[0] for b in bars]
    h = [b[1] for b in bars]
    l = [b[2] for b in bars]
    c = [b[3] for b in bars]
    atr = ([float(atr)] * len(bars) if atr is not None
           else [max(0.5, (hi - lo) * 1.5) for _o, hi, lo, _c in bars])
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-17 00:00", periods=len(bars), freq="15min"),
        "open": o, "high": h, "low": l, "close": c, "atr": atr,
    })


class SweepLevelEntryTest(unittest.TestCase):
    """SL#7: the sweep low is the entry, not the close above it."""

    def _sweep_frame(self):
        # eight quiet bars, then the 08:00 sweep bar (low 3862.50)
        bars = [[3872.0, 3875.0, 3871.0, 3874.0] for _ in range(8)]
        bars.append([3871.85, 3871.85, 3862.50, 3866.06])
        # the signal bar: closes 3868.15, i.e. 5.65 back up inside the leg
        bars.append([3865.49, 3868.82, 3861.95, 3868.15])
        return frame(bars, atr=5.92)          # the tape's own ATR at 08:15

    def _trade(self):
        return {"direction": "LONG", "setup_path": "AV_SWEEP",
                "entry_price": 3868.15, "stop_loss": 3855.63,
                "take_profit": 3901.18}

    def test_a_sweep_path_priced_in_the_middle_is_convertible(self):
        df = self._sweep_frame()
        self.assertTrue(PP.sweep_convertible(self._trade(), df, len(df) - 1))

    def test_the_same_trade_at_the_swept_level_is_not_re_priced(self):
        df = self._sweep_frame()
        trade = self._trade()
        trade["entry_price"] = 3862.50
        self.assertFalse(PP.sweep_convertible(trade, df, len(df) - 1))

    def test_a_non_sweep_path_is_left_alone(self):
        df = self._sweep_frame()
        trade = self._trade()
        trade["setup_path"] = "BOUNCE_JOIN"
        self.assertFalse(PP.sweep_convertible(trade, df, len(df) - 1))

    def test_the_mirror_short_is_convertible(self):
        K = 8000.0
        bars = [[K - o, K - l, K - h, K - c] for o, h, l, c in
                [[3872.0, 3875.0, 3871.0, 3874.0] for _ in range(8)]
                + [[3871.85, 3871.85, 3862.50, 3866.06],
                   [3865.49, 3868.82, 3861.95, 3868.15]]]
        df = frame(bars, atr=5.92)
        trade = {"direction": "SHORT", "setup_path": "AV_SWEEP",
                 "entry_price": K - 3868.15, "stop_loss": K - 3855.63,
                 "take_profit": K - 3901.18}
        self.assertTrue(PP.sweep_convertible(trade, df, len(df) - 1))


class SettleExitTest(unittest.TestCase):
    """Every conversion leaves `play()` through the same two judges."""

    def test_settle_repairs_the_trigger_retrace_on_any_trade(self):
        # the SL#14 bar: a real down move that retraced 75% of its range,
        # with the stop INSIDE the bar high (the shape the repair exists for)
        df = frame([[3846.91, 3849.41, 3841.87, 3847.52]], atr=5.44)
        trade = {"direction": "SHORT", "setup_path": "STRUCTURE_SIDE",
                 "entry_price": 3847.52, "stop_loss": 3848.60,
                 "take_profit": 3833.62}
        out = PP._settle(trade, df, 0)
        self.assertIsNotNone(out)
        self.assertGreater(out["entry_price"], trade["entry_price"])
        self.assertAlmostEqual(out["entry_price"] - out["stop_loss"],
                               trade["entry_price"] - trade["stop_loss"])
        self.assertEqual(out["take_profit"], trade["take_profit"])
        self.assertTrue(str(out.get("path_play", "")).startswith("TRIGGER_RETRACE"))

    def test_settle_leaves_a_none_trade_none(self):
        df = frame([[3846.91, 3849.41, 3841.87, 3847.52]], atr=5.44)
        self.assertIsNone(PP._settle(None, df, 0))


if __name__ == "__main__":
    unittest.main()
