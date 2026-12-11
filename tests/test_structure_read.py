"""The structure verdict must read the tape, not the regime label.

The fixture is the Nov 16 shape that produced the week's first stop: a
descending sequence of swing highs with a floor, then a bar that undercuts the
floor by fifteen cents and closes back up on a small body.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trading_engine import structure_read as SR  # noqa: E402


def frame(bars, regime="TRENDING_DOWN", sub="ACCELERATING"):
    o = [b[0] for b in bars]
    h = [b[1] for b in bars]
    l = [b[2] for b in bars]
    c = [b[3] for b in bars]
    atr = [max(0.5, (hi - lo) * 1.5) for _o, hi, lo, _c in bars]
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-16 00:00", periods=len(bars), freq="15min"),
        "open": o, "high": h, "low": l, "close": c,
        "atr": atr, "main_regime": regime, "sub_classifier": sub,
    })


def staircase(lows, highs):
    """Four bars per swing: tag the low/high, then drift toward the next one."""
    bars = []
    prev = (lows[0] + highs[0]) / 2.0
    for lo, hi in zip(lows, highs):
        bars.append([prev, hi, lo, lo + (hi - lo) * 0.6])
        bars.append([lo + (hi - lo) * 0.6, hi, lo, hi - (hi - lo) * 0.4])
        bars.append([hi, hi, lo, lo + (hi - lo) * 0.5])
        bars.append([lo + (hi - lo) * 0.5, hi, lo, lo + (hi - lo) * 0.55])
        prev = lo + (hi - lo) * 0.55
    return bars


class StructureReadTest(unittest.TestCase):
    def test_descending_structure_with_shallow_sweep_flips_short(self):
        lows = [3870.0, 3868.0, 3866.0, 3864.0]
        highs = [3900.0, 3892.0, 3884.0, 3876.0]
        bars = staircase(lows, highs)
        # the decision bar: undercut the floor by 0.15, close back up on a small
        # body (open under the close, as the Nov 16 bar printed)
        bars.append([3867.0, 3870.2, 3863.85, 3869.5])
        df = frame(bars)
        i = len(df) - 1
        v = SR.verdict(df, i, "LONG")
        self.assertIsNotNone(v)
        self.assertEqual(v["side"], "DOWN")
        self.assertEqual(v["geometry"]["direction"], "SHORT")
        self.assertGreaterEqual(v["geometry"]["rr"], SR.MIN_RR)
        # entered at the failed swing high, not at the market
        self.assertGreater(v["geometry"]["entry"], float(df["close"].iloc[i]))

    def test_ascending_structure_with_shallow_sweep_flips_long(self):
        """The exact mirror of the Nov 16 case: a SHORT fading the ceiling of an
        ascending structure, swept only inside the noise."""
        lows = [3870.0, 3868.0, 3866.0, 3864.0]
        highs = [3900.0, 3892.0, 3884.0, 3876.0]
        bars = staircase(lows, highs)
        bars.append([3867.0, 3870.2, 3863.85, 3869.5])
        # an exact price mirror: every high becomes a low, opens and closes swap
        K = 8000.0
        bars = [[K - o, K - l, K - h, K - c] for o, h, l, c in bars]
        df = frame(bars, regime="TRENDING_UP", sub="ACCELERATING")
        i = len(df) - 1
        v = SR.verdict(df, i, "SHORT", tp=K - 3864.0)
        self.assertIsNotNone(v)
        self.assertEqual(v["side"], "UP")
        self.assertEqual(v["geometry"]["direction"], "LONG")
        self.assertGreaterEqual(v["geometry"]["rr"], SR.MIN_RR)
        self.assertLess(v["geometry"]["entry"], float(df["close"].iloc[i]))
        self.assertGreater(v["geometry"]["stop"], float(v["geometry"]["entry"]) - 6.0)

    def test_ranging_tape_is_left_to_the_range_paths(self):
        lows = [3870.0, 3868.0, 3866.0, 3864.0]
        highs = [3900.0, 3892.0, 3884.0, 3876.0]
        bars = staircase(lows, highs)
        bars.append([3867.0, 3870.2, 3863.85, 3869.5])
        df = frame(bars, regime="RANGING", sub="BALANCED_ROTATION")
        self.assertIsNone(SR.verdict(df, len(df) - 1, "LONG"))

    def test_deep_break_is_not_a_liquidity_grab(self):
        lows = [3870.0, 3868.0, 3866.0, 3864.0]
        highs = [3900.0, 3892.0, 3884.0, 3876.0]
        bars = staircase(lows, highs)
        bars.append([3867.0, 3870.2, 3852.0, 3855.0])
        df = frame(bars)
        self.assertIsNone(SR.verdict(df, len(df) - 1, "LONG"))

    def test_stop_inside_the_rotation_is_refused(self):
        """SL#4: a 4.5-point stop inside a 6.8-point night range."""
        bars = [[3850.0, 3850.6, 3849.6, 3850.2], [3850.2, 3851.2, 3849.5, 3851.0],
                [3851.0, 3852.4, 3850.5, 3852.0], [3852.0, 3853.4, 3851.4, 3852.8],
                [3852.8, 3854.2, 3852.0, 3853.6], [3853.6, 3855.2, 3853.0, 3854.8]]
        df = frame(bars, regime="RANGING", sub="BALANCED_ROTATION")
        i = len(df) - 1
        trade = {"entry_price": 3854.8, "stop_loss": 3859.3}
        self.assertIsNotNone(SR.stop_inside_rotation(df, i, trade))
        wide = {"entry_price": 3854.8, "stop_loss": 3857.0}
        self.assertIsNone(SR.stop_inside_rotation(df, i, wide))

    def test_sequence_falls_back_to_the_major_swings(self):
        """SL#9 (Nov 17, 12:45): the completed highs step down, but the last
        three two-bar fractals include an interior retrace, so the fractal read
        is blind.  The major swings are not."""
        bars = staircase([3870.0, 3865.0, 3858.0, 3852.0],
                         [3890.0, 3875.0, 3860.0, 3848.0])
        bars += [[3848.0, 3852.0, 3841.0, 3850.0],
                 [3850.0, 3862.0, 3846.0, 3860.0],
                 [3860.0, 3866.0, 3855.0, 3862.0],
                 [3862.0, 3846.0, 3840.0, 3842.0],
                 [3842.0, 3844.0, 3836.0, 3837.0]]
        df = frame(bars, regime="TRENDING_DOWN", sub="TRENDING")
        i = len(df) - 1
        self.assertIsNone(SR._sequence_at(df, i, SR.WING))
        major = SR._sequence_at(df, i, SR.SEQ_WING)
        self.assertIsNotNone(major)
        self.assertEqual(major["side"], "DOWN")
        st = SR.sequence(df, i)
        self.assertIsNotNone(st)
        self.assertEqual(st["side"], "DOWN")
        self.assertEqual(st["wing"], SR.SEQ_WING)
        # and the retest geometry is read on that same scale (the structure's
        # own swing high, not a minor fractal inside it)
        self.assertGreater(st["ceiling"], float(df["close"].iloc[i]))

    # ── the trigger bar's own retrace (SL#14) ──────────────────────────────
    def test_trigger_retrace_reads_the_bar_that_gave_its_move_back(self):
        """Nov 17, 20:00: a 7.54-point down bar that closed back 25% up its own
        range, with a SHORT entry at that close and a 3.59 stop only 48% of the
        bar's range."""
        bars = [[3846.91, 3849.41, 3841.87, 3847.52]]
        df = frame(bars, regime="TRENDING_DOWN", sub="ACCELERATING")
        i = 0
        trade = {"entry_price": 3847.52, "stop_loss": 3851.11}
        m = SR.trigger_retrace(df, i, trade)
        self.assertIsNotNone(m)
        self.assertEqual(m["adverse"], 3849.41)      # the bar's own high
        self.assertLess(m["risk_atr"], SR.BAR_RISK_FRAC * m["bar_atr"])
        self.assertGreater(m["gave_back"], SR.BAR_CLOSE_FRAC)

    def test_trigger_retrace_ignores_a_bar_closing_on_its_extreme(self):
        """The displacement that keeps going: the same range, but closing on its
        own low is not a bar that owes a retrace (the +42.14 SWING_ZONE shape)."""
        bars = [[3565.30, 3568.85, 3526.83, 3531.44]]
        df = frame(bars, regime="TRENDING_DOWN", sub="TRENDING")
        trade = {"entry_price": 3557.52, "stop_loss": 3571.67}
        self.assertIsNone(SR.trigger_retrace(df, 0, trade))

    def test_trigger_retrace_mirrors_for_a_long(self):
        K = 8000.0
        bars = [[K - 3846.91, K - 3841.87, K - 3849.41, K - 3847.52]]
        df = frame(bars, regime="TRENDING_UP", sub="ACCELERATING")
        trade = {"entry_price": K - 3847.52, "stop_loss": K - 3851.11}
        m = SR.trigger_retrace(df, 0, trade)
        self.assertIsNotNone(m)
        self.assertEqual(m["side"], "UP")
        self.assertEqual(m["adverse"], K - 3849.41)  # the bar's own low

    # ── the expansion still in progress (SL#17/#18) ────────────────────────
    def _expansion_frame(self):
        """16 bars: a 5.7-ATR London-style expansion off 3515.19 into a high at
        3590.92 three bars before the decision bar, then a pullback."""
        bars = [[3520, 3526.92, 3515.19, 3524]]
        walk = [3556.45, 3565.77, 3563.96, 3558.34, 3562.90, 3561.94, 3559.61,
                3555.93, 3576.37, 3578.59, 3586.75, 3590.92]   # bars 1..12
        prev = 3524.0
        for k, hi in enumerate(walk):
            lo = min(prev, hi) - 1.0
            bars.append([prev, hi, lo, hi - 1.5])
            prev = hi - 1.5
        bars.append([3584.36, 3587.25, 3580.12, 3584.0])      # bar 13
        bars.append([3584.0, 3587.25, 3582.0, 3585.0])        # bar 14
        # the decision bar: a small bar, so the 5.7-ATR expansion is many ATRs
        bars.append([3577.44, 3583.46, 3570.92, 3571.15])     # bar 15
        return frame(bars, regime="TRENDING_UP", sub="DECELERATING_EXHAUSTING")

    def test_live_extreme_reads_the_expansion_the_stop_sits_under(self):
        df = self._expansion_frame()
        i = len(df) - 1
        trade = {"entry_price": 3579.20, "stop_loss": 3589.63}   # SL#18
        m = SR.live_extreme(df, i, trade)
        self.assertIsNotNone(m)
        self.assertEqual(m["extreme"], 3590.92)
        self.assertEqual(m["bars_since"], 3)
        self.assertGreaterEqual(m["size_atr"], SR.LIVE_EXT_MIN_ATR)
        self.assertLess(m["stop_clear_atr"], 0.0)     # the stop is inside it

    def test_live_extreme_reports_a_stop_that_clears_the_extreme(self):
        """The same tape with the stop beyond the level (the 08:45 path's own
        +47.84 order): measured, but nothing to repair -- the caller skips it."""
        df = self._expansion_frame()
        i = len(df) - 1
        m = SR.live_extreme(df, i, {"entry_price": 3579.20, "stop_loss": 3600.00})
        self.assertIsNotNone(m)
        self.assertGreater(m["stop_clear_atr"], 0.0)
        # an entry already beyond the extreme is not a fade of the move at all
        self.assertIsNone(SR.live_extreme(df, i, {"entry_price": 3591.50,
                                                  "stop_loss": 3596.91}))

    def test_live_extreme_mirrors_for_a_long(self):
        K = 8000.0
        df = self._expansion_frame()
        df = pd.DataFrame({
            "datetime": df["datetime"],
            "open": K - df["open"], "high": K - df["low"],
            "low": K - df["high"], "close": K - df["close"],
            "atr": df["atr"], "main_regime": "TRENDING_DOWN",
            "sub_classifier": "DECELERATING_EXHAUSTING",
        })
        i = len(df) - 1
        trade = {"entry_price": K - 3579.20, "stop_loss": K - 3589.63}
        m = SR.live_extreme(df, i, trade)
        self.assertIsNotNone(m)
        self.assertEqual(m["side"], "UP")
        self.assertEqual(m["extreme"], K - 3590.92)
        self.assertLess(m["stop_clear_atr"], 0.0)

    def test_leg_side_reads_a_recovery(self):
        bars = [[4100, 4104, 4099, 4103], [4103, 4108, 4102, 4107],
                [4107, 4112, 4106, 4110], [4110, 4111, 4104, 4105],
                [4105, 4106, 4096, 4098], [4098, 4100, 4090, 4092],
                [4092, 4097, 4091, 4096], [4096, 4101, 4095, 4100],
                [4100, 4104, 4099, 4103], [4103, 4107, 4102, 4106],
                [4106, 4110, 4105, 4109], [4109, 4111, 4107, 4108]]
        leg = SR.leg_side(frame(bars, regime="TRENDING_UP"), len(bars) - 1)
        self.assertIsNotNone(leg)
        self.assertEqual(leg["side"], "UP")


if __name__ == "__main__":
    unittest.main()
