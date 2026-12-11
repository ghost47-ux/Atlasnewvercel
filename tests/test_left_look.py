"""Tests for the left-hand read and the level judge.

  left_look.levels_at     the prices the tape already built, clustered, causal
  left_look.nearest       only the reactable retrace-side level inside reach
  left_look.trend_grade   the signed OHLC trend read, and the entry distance it
                          justifies (strong trend -> nearer entry)
  path_plays._level_anchor  the limit goes PAST a tested level (the tape sweeps
                          them), with a stop behind the sweep that never carries
                          more risk than the plan's own.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading_engine import left_look as ll  # noqa: E402
from trading_engine import path_plays as pp  # noqa: E402

ATR = 2.0


def tape(prices, atr=ATR):
    close = np.asarray(prices, dtype=float)
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-17", periods=len(close), freq="15min"),
        "open": close, "high": close + 0.5, "low": close - 0.5,
        "close": close, "atr": np.full(len(close), atr),
    })


def levels_frame():
    """A tape with one price tested twice (1999.0) and one tested once."""
    c = np.full(80, 2000.0)
    c[30:36] = [2001, 2002, 2001, 2000, 2001, 2002]
    c[50:56] = [2001, 2002, 2001, 2000, 2001, 2002]
    df = tape(c)
    for j in (33, 53):                       # two confirmed lows at 1999.0
        df.loc[j, "low"] = 1999.0
        df.loc[j, "close"] = 2000.0
    return df


class TestLevels(unittest.TestCase):
    def test_clusters_repeated_price_into_one_level(self):
        df = levels_frame()
        lv = ll.levels_at(df, 70, atr=ATR)
        near = [x for x in lv if abs(x["price"] - 1999.0) < 0.5]
        self.assertEqual(len(near), 1)
        self.assertGreaterEqual(near[0]["touches"], 2)

    def test_is_causal(self):
        df = levels_frame()
        before = ll.levels_at(df, 60, atr=ATR)
        # bars after the decision bar cannot change what was knowable at it
        df2 = df.copy()
        df2.loc[61:, "low"] = 1900.0
        df2.loc[61:, "close"] = 1901.0
        after = ll.levels_at(df2, 60, atr=ATR)
        self.assertEqual([round(x["price"], 2) for x in before],
                         [round(x["price"], 2) for x in after])

    def test_nearest_only_returns_reactable_retrace_side_within_reach(self):
        df = tape([2000.0] * 60)
        levels = [dict(price=1999.0, touches=2, kinds=["SWING_L"], bar=10),
                  dict(price=1998.0, touches=1, kinds=["SWING_L"], bar=12),
                  dict(price=2001.0, touches=3, kinds=["SWING_H"], bar=14)]
        lv = ll.nearest(df, 59, "LONG", ATR, 1.0, levels=levels)
        self.assertIsNotNone(lv)
        self.assertEqual(lv["price"], 1999.0)      # reactable, and nearest
        # the once-tested level is not reactable on its own
        lv2 = ll.nearest(df, 59, "LONG", ATR, 1.0,
                         levels=[levels[1]])
        self.assertIsNone(lv2)
        # a level beyond the reach is not offered
        self.assertIsNone(ll.nearest(df, 59, "LONG", ATR, 0.2, levels=[levels[2]]))


class TestTrendGrade(unittest.TestCase):
    def test_a_clean_ramp_is_strong_with_the_trend_and_against_the_other_side(self):
        df = tape(np.linspace(2000, 2030, 80))
        long_ = ll.trend_grade(df, 79, "LONG")
        short_ = ll.trend_grade(df, 79, "SHORT")
        self.assertEqual(long_["grade"], "STRONG")
        self.assertEqual(short_["grade"], "AGAINST")
        self.assertLess(long_["enter_atr"], short_["enter_atr"])

    def test_a_flat_tape_is_weak_and_keeps_the_deeper_entry(self):
        df = tape([2000.0, 2000.4] * 40)
        g = ll.trend_grade(df, 79, "LONG")
        self.assertEqual(g["grade"], "WEAK")
        self.assertGreater(g["enter_atr"], 0.5)


class TestLevelAnchor(unittest.TestCase):
    def _trade(self, direction="LONG", entry=1999.2, stop=1996.4, tp=2005.0):
        return dict(direction=direction, entry_price=entry, stop_loss=stop,
                    take_profit=tp, take_profits=[tp], setup_path="M5_TREND_CONT")

    def _frame(self):
        # close 2000.0, ATR 2.0; noise envelope pinned so the arithmetic is exact
        return tape([2000.0] * 80)

    def test_long_spent_level_takes_the_nearer_tape(self):
        df = self._frame()
        lv = dict(price=1999.0, touches=3, kinds=["SWING_L"], distance_atr=0.5)
        with mock.patch("trading_engine.left_look.nearest", lambda *a, **k: lv), \
                mock.patch("trading_engine.path_plays.noise_envelope",
                           lambda *a, **k: 0.0), \
                mock.patch("trading_engine.opportunity_gen._clearance",
                           lambda *a, **k: 0.0):
            out = pp._level_anchor(self._trade(), df, 79)
        self.assertIsNotNone(out)
        # a level already tested three times is spent: quote between the
        # close and the level instead of waiting for a sweep that will not come
        self.assertLess(out["entry_price"], 2000.0)
        self.assertGreater(out["entry_price"], 1999.0)
        self.assertGreater(out["entry_price"], 1999.0 - pp.SWEEP_ATR * ATR)
        risk = out["entry_price"] - out["stop_loss"]
        self.assertGreaterEqual(risk + 1e-9, pp.BAND_FLOOR_ATR * ATR)
        self.assertLessEqual(risk, 1999.2 - 1996.4 + 1e-9)   # never wider
        self.assertAlmostEqual(out["take_profit"], 2005.0)   # target untouched

    def test_short_spent_level_mirrors(self):
        df = self._frame()
        lv = dict(price=2001.0, touches=3, kinds=["SWING_H"], distance_atr=0.5)
        t = self._trade("SHORT", entry=2000.8, stop=2003.6, tp=1995.0)
        with mock.patch("trading_engine.left_look.nearest", lambda *a, **k: lv), \
                mock.patch("trading_engine.path_plays.noise_envelope",
                           lambda *a, **k: 0.0), \
                mock.patch("trading_engine.opportunity_gen._clearance",
                           lambda *a, **k: 0.0):
            out = pp._level_anchor(t, df, 79)
        self.assertIsNotNone(out)
        self.assertGreater(out["entry_price"], 2000.0)
        self.assertLess(out["entry_price"], 2001.0)
        self.assertLess(out["entry_price"], 2001.0 + pp.SWEEP_ATR * ATR)
        risk = out["stop_loss"] - out["entry_price"]
        self.assertLessEqual(risk, 2003.6 - 2000.8 + 1e-9)

    def test_fresh_level_keeps_the_sweep_past_quote(self):
        df = self._frame()
        lv = dict(price=1999.0, touches=1, lifecycle="FRESH",
                  kinds=["SWING_L"], distance_atr=0.5)
        with mock.patch("trading_engine.left_look.nearest", lambda *a, **k: lv), \
                mock.patch("trading_engine.path_plays.noise_envelope",
                           lambda *a, **k: 0.0), \
                mock.patch("trading_engine.opportunity_gen._clearance",
                           lambda *a, **k: 0.0):
            out = pp._level_anchor(self._trade(), df, 79)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out["entry_price"], 1999.0 - pp.SWEEP_ATR * ATR, 2)

    def test_refuses_without_a_level(self):
        df = self._frame()
        with mock.patch("trading_engine.left_look.nearest", lambda *a, **k: None):
            out = pp._level_anchor(self._trade(), df, 79)
        self.assertEqual(out["entry_price"], 1999.2)

    def test_refuses_when_the_plan_risk_cannot_hold_the_band(self):
        df = self._frame()
        lv = dict(price=1999.0, touches=3, kinds=["SWING_L"], distance_atr=0.5)
        # plan risk 1.0 price units = 0.5 ATR, under the 0.80 ATR band floor
        t = self._trade(entry=1999.2, stop=1998.2)
        with mock.patch("trading_engine.left_look.nearest", lambda *a, **k: lv), \
                mock.patch("trading_engine.path_plays.noise_envelope",
                           lambda *a, **k: 0.0):
            out = pp._level_anchor(t, df, 79)
        self.assertEqual(out["entry_price"], 1999.2)

    def test_switch_off_is_a_no_op(self):
        df = self._frame()
        lv = dict(price=1999.0, touches=3, kinds=["SWING_L"], distance_atr=0.5)
        with mock.patch.dict(os.environ, {"ATLAS_LEVEL_ANCHOR": "0"}), \
                mock.patch("trading_engine.left_look.nearest", lambda *a, **k: lv):
            out = pp._level_anchor(self._trade(), df, 79)
        self.assertEqual(out["entry_price"], 1999.2)


if __name__ == "__main__":
    unittest.main()
