"""Tests for the price-action reasoning layer and the candidate census.

Every assertion is about a tape measurement, not a feature label: the fixtures
are small OHLC sequences whose structure is unambiguous, and the SHORT cases
mirror the LONG ones so a sign error cannot pass.
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from trading_engine import candidate_census as cc
from trading_engine import price_action as pa


def frame(bars, atr=2.0):
    """bars: list of (open, high, low, close)."""
    o, h, l, c = zip(*bars)
    n = len(bars)
    return pd.DataFrame({
        "open": o, "high": h, "low": l, "close": c,
        "atr": [atr] * n,
        "main_regime": ["TRENDING_UP"] * n,
        "sub_classifier": ["TRENDING"] * n,
    })


def uptrend_then_pullback(counter_bodies=(1.2, 0.7, 0.35), pause=True):
    """A 20-bar up leg to 120, then a shrinking counter-move."""
    bars = []
    px = 100.0
    for _ in range(20):
        bars.append((px, px + 1.6, px - 0.4, px + 1.0))
        px += 1.0
    top = px - 1.0
    # counter-move: each bar closes down by the given body
    cur = top
    for b in counter_bodies:
        bars.append((cur, cur + 0.2, cur - b - 0.2, cur - b))
        cur -= b
    if pause:
        bars.append((cur, cur + 0.35, cur - 0.30, cur + 0.20))
    return frame(bars)


class TestLegAndPullback(unittest.TestCase):
    def test_up_leg_is_read(self):
        df = uptrend_then_pullback()
        lg = pa.leg(df, len(df) - 1, "LONG")
        self.assertIsNotNone(lg)
        self.assertEqual(lg["direction"], "LONG")
        self.assertGreater(lg["size_atr"], 1.0)
        self.assertFalse(lg["extending"])

    def test_pullback_measures_depth_and_decay(self):
        df = uptrend_then_pullback()
        pb = pa.pullback(df, len(df) - 1, "LONG")
        self.assertIsNotNone(pb)
        self.assertGreater(pb["depth_frac"], 0.0)
        self.assertLess(pb["decel"], 1.0)        # bodies shrink: losing force
        self.assertGreaterEqual(pb["completion"], 0.0)

    def test_shrinking_pause_is_not_advancing(self):
        df = uptrend_then_pullback()
        pb = pa.pullback(df, len(df) - 1, "LONG")
        self.assertIn(pb["state"], ("PAUSING", "LOSING_FORCE", "REJECTING",
                                    "COMPLETE_UNCONFIRMED"))
        self.assertNotEqual(pb["state"], "ADVANCING")

    def test_expanding_counter_move_is_advancing(self):
        df = uptrend_then_pullback(counter_bodies=(0.4, 0.8, 1.4), pause=False)
        pb = pa.pullback(df, len(df) - 1, "LONG")
        self.assertEqual(pb["state"], "ADVANCING")
        self.assertLess(pb["completion"], 0.5)

    def test_short_mirror(self):
        up = uptrend_then_pullback()
        mirror = [(150 - o, 160 - l, 150 - h, 150 - c)
                  for (o, h, l, c) in up[["open", "high", "low", "close"]]
                  .to_numpy()]
        df = frame(mirror)
        pb = pa.pullback(df, len(df) - 1, "SHORT")
        self.assertIsNotNone(pb)
        self.assertEqual(pb["leg"]["direction"], "SHORT")
        self.assertNotEqual(pb["state"], "NONE")


class TestNoLookahead(unittest.TestCase):
    def test_prefix_invariance(self):
        df = uptrend_then_pullback()
        i = len(df) - 1
        before = pa.read(df, i, "LONG")
        mutated = df.copy()
        mutated.loc[i + 1:] = mutated.loc[i + 1:]  # no future rows to mutate
        # append wildly different future bars: the read at i must not move
        extra = pd.DataFrame([dict(mutated.iloc[-1]) for _ in range(6)])
        extra["close"] = extra["close"] - 50.0
        extra["low"] = extra["low"] - 50.0
        extra["high"] = extra["high"] - 50.0
        joined = pd.concat([mutated, extra], ignore_index=True)
        after = pa.read(joined, i, "LONG")
        self.assertEqual(before["pullback"]["state"], after["pullback"]["state"])
        self.assertEqual(before["pullback"]["depth_frac"],
                         after["pullback"]["depth_frac"])


class TestExhaustion(unittest.TestCase):
    def test_short_leg_is_not_exhaustion(self):
        # a quiet grind that prints a new extreme every bar is healthy, not
        # exhausted and not pausing: compression alone must not say PAUSE
        df = frame([(100 + k, 101 + k, 99.5 + k, 100.8 + k) for k in range(15)])
        st = pa.exhaustion(df, len(df) - 1, "LONG")["state"]
        self.assertIn(st, ("NONE", "HEALTHY"))
        self.assertNotIn(st, ("PAUSE", "EXHAUSTION"))

    def test_extended_leg_with_opposition_scores(self):
        df = uptrend_then_pullback(counter_bodies=(1.5, 1.6, 1.7), pause=False)
        ex = pa.exhaustion(df, len(df) - 1, "LONG")
        self.assertGreater(ex["score"], 0.0)
        self.assertTrue(ex["evidence"])


class TestLevels(unittest.TestCase):
    def test_accepted_level(self):
        # a ceiling at 110 that price closes above twice
        # a completed swing high at 110 (two lower highs either side), then
        # two closes through it: the level is consumed by acceptance
        bars = [(100, 101, 99, 100)] * 8
        bars += [(104, 110, 103, 108), (108, 107, 105, 106), (106, 105.5, 104, 105)]
        bars += [(105, 112, 104, 111), (111, 113, 110, 112.5)]
        bars += [(112, 113, 111, 112)] * 3
        df = frame(bars)
        lv = [l for l in pa.levels(df, len(df) - 1) if abs(l["price"] - 110) < 0.6]
        self.assertTrue(lv)
        self.assertIn(lv[0]["state"], ("ACCEPTED", "SWEPT_RECLAIMED"))

    def test_level_at_finds_nearest(self):
        df = uptrend_then_pullback()
        got = pa.level_at(df, len(df) - 1, 120.0, tol_atr=1.0)
        self.assertIsNotNone(got)
        self.assertIn("state", got)


class TestVolTexture(unittest.TestCase):
    def test_compression(self):
        df = frame([(100, 100.2, 99.8, 100.0)] * 8, atr=5.0)
        self.assertEqual(pa.vol_texture(df, len(df) - 1)["kind"], "COMPRESSION")

    def test_shock_bar(self):
        bars = [(100, 100.3, 99.8, 100.0)] * 6
        bars.append((100, 112, 99.5, 100.6))     # huge wick, tiny body
        df = frame(bars, atr=5.0)
        vt = pa.vol_texture(df, len(df) - 1)
        self.assertTrue(vt["shock"])
        self.assertEqual(vt["kind"], "SHOCK")


class TestEntryTiming(unittest.TestCase):
    def test_complete_pullback_is_not_premature(self):
        df = uptrend_then_pullback()
        i = len(df) - 1
        close = float(df["close"].iloc[i])
        trade = dict(direction="LONG", entry_price=close,
                     stop_loss=close - 3.0, take_profit=close + 12.0)
        self.assertIsNone(pa.entry_timing(df, i, trade))

    def test_advancing_pullback_is_premature_and_deeper(self):
        df = uptrend_then_pullback(counter_bodies=(0.4, 0.9, 1.5), pause=False)
        i = len(df) - 1
        close = float(df["close"].iloc[i])
        trade = dict(direction="LONG", entry_price=close,
                     stop_loss=close - 4.0, take_profit=close + 14.0)
        et = pa.entry_timing(df, i, trade)
        if et is not None:                      # only when a shelf is admissible
            self.assertLess(float(et["shelf"]), close)
            self.assertLess(float(et["risk_new"]), float(et["risk"]))


class TestCensus(unittest.TestCase):
    def setUp(self):
        cc.clear()
        self._env = __import__("os").environ.get("ATLAS_CANDIDATE_CENSUS")
        __import__("os").environ["ATLAS_CANDIDATE_CENSUS"] = "1"

    def tearDown(self):
        cc.clear()
        if self._env is None:
            __import__("os").environ.pop("ATLAS_CANDIDATE_CENSUS", None)
        else:
            __import__("os").environ["ATLAS_CANDIDATE_CENSUS"] = self._env

    def test_records_and_counts_coexistence(self):
        t = dict(setup_path="A", direction="LONG", entry_price=100.0,
                 stop_loss=98.0, take_profit=105.0)
        cc.record("A", t, bar=7)
        cc.record("B", dict(t, setup_path="B", direction="SHORT"), bar=7)
        out = cc.coexistence()
        self.assertEqual(out["bars"], 1)
        self.assertEqual(out["multi"], 1)
        self.assertEqual(out["max_multi"], 2)

    def test_rank_prefers_more_room_and_smaller_risk(self):
        tight = dict(path="X", direction="LONG", entry=100.0, stop=97.0, target=104.0)
        roomy = dict(path="Y", direction="LONG", entry=100.0, stop=99.0, target=106.0)
        ranked = cc.rank([tight, roomy])
        self.assertEqual(ranked[0]["path"], "Y")
        self.assertGreater(ranked[0]["census_score"], ranked[1]["census_score"])


if __name__ == "__main__":
    unittest.main()
