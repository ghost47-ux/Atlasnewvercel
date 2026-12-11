"""Tests for the two decisions the pullback read now makes.

  price_action.invalidation()     the stop is priced from the pullback's own
                                  extreme instead of a distant level -- and is
                                  never widened, never closer than the clearance
                                  pad, and must still pay MIN_RR to the
                                  unchanged target.
  price_action.finished_entry()   a finished pullback is taken where it is
                                  when the resting quote is a wish (fill
                                  probability below the gate).

Both are exercised in both directions, with the refusals asserted explicitly,
because the refusals are the whole risk discipline.  The frame is a flat tape
with ATR = 2.0, so one ATR is two price units and every threshold below is
stated in ATR.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trading_engine import price_action as pa  # noqa: E402

ATR = 2.0
PAD = pa.STOP_PAD_ATR * ATR          # 0.70 price units


def frame(n: int = 60, base: float = 2000.0) -> pd.DataFrame:
    close = np.full(n, base)
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-17", periods=n, freq="15min"),
        "open": close, "high": close + 1.0, "low": close - 1.0,
        "close": close, "atr": np.full(n, ATR),
        "main_regime": [""] * n, "sub_classifier": [""] * n,
        "mkt_mode": [""] * n,
    })


def pb(state="COMPLETE_UNCONFIRMED", counter_extreme=1990.0, shelf=1995.0):
    return dict(state=state, counter_extreme=counter_extreme, shelf=shelf,
                completion=0.7, counters=4, depth_frac=0.55, decel=0.6,
                pause=True, reject=True, reclaim=True, bars=4,
                leg=dict(direction="LONG", origin=1980.0, extreme=2010.0,
                         origin_bar=0, extreme_bar=10, size_atr=15.0,
                         extending=False, close=2000.0, atr=ATR),
                atr=ATR, reason="test")


def _zero_clearance():
    """Pin the tape clearance so the assertions are exact: the 0.35 ATR pad is
    then the only clearance in play."""
    return mock.patch("trading_engine.opportunity_gen._clearance",
                      lambda *a, **k: 0.0)


class TestInvalidation(unittest.TestCase):
    def setUp(self):
        self.df = frame()
        self.i = len(self.df) - 1

    def _long(self, entry=2005.0, sl=1980.0, tp=2040.0):
        return dict(direction="LONG", entry_price=entry, stop_loss=sl,
                    take_profit=tp, setup_path="TEST")

    def _short(self, entry=1995.0, sl=2020.0, tp=1960.0):
        return dict(direction="SHORT", entry_price=entry, stop_loss=sl,
                    take_profit=tp, setup_path="TEST")

    def test_tightens_to_the_pullback_extreme(self):
        with _zero_clearance(), mock.patch.object(pa, "pullback",
                                                  lambda *a, **k: pb()):
            r = pa.invalidation(self.df, self.i, self._long())
        self.assertIsNotNone(r)
        self.assertLess(r["risk"], r["risk_old"])
        # counter extreme 1990.00 minus the pad -> 1989.30, risk 15.70 < 25.00
        self.assertAlmostEqual(r["stop"], 1989.30, places=2)
        self.assertAlmostEqual(r["risk"], 15.70, places=2)

    def test_never_tighter_than_the_clearance_pad(self):
        with _zero_clearance(), mock.patch.object(
                pa, "pullback", lambda *a, **k: pb(counter_extreme=2004.0)):
            r = pa.invalidation(self.df, self.i, self._long())
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r["stop"], 2004.0 - PAD, places=2)

    def test_never_widens(self):
        # a plan whose stop already sits nearer than the pullback extreme
        with _zero_clearance(), mock.patch.object(
                pa, "pullback", lambda *a, **k: pb(counter_extreme=1998.0)):
            r = pa.invalidation(self.df, self.i,
                                self._long(entry=2005.0, sl=1999.0))
        self.assertIsNone(r)

    def test_refuses_when_the_unchanged_target_no_longer_pays(self):
        with _zero_clearance(), mock.patch.object(pa, "pullback",
                                                  lambda *a, **k: pb()):
            r = pa.invalidation(self.df, self.i,
                                self._long(entry=2005.0, tp=2006.0))
        self.assertIsNone(r)

    def test_short_mirror(self):
        with _zero_clearance(), mock.patch.object(
                pa, "pullback", lambda *a, **k: pb(counter_extreme=2010.0)):
            r = pa.invalidation(self.df, self.i, self._short())
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r["stop"], 2010.70, places=2)
        self.assertGreater(r["stop"], 2010.0)

    def test_refuses_when_the_extreme_is_not_on_the_stop_side(self):
        # LONG with the counter extreme ABOVE the entry: nothing to price from
        with _zero_clearance(), mock.patch.object(pa, "pullback",
                                                  lambda *a, **k: pb()):
            r = pa.invalidation(self.df, self.i,
                                self._long(entry=1985.0, sl=1980.0))
        self.assertIsNone(r)

    def test_no_pullback_means_no_change(self):
        with mock.patch.object(pa, "pullback", lambda *a, **k: None):
            self.assertIsNone(pa.invalidation(self.df, self.i, self._long()))

    def test_target_is_never_touched(self):
        with _zero_clearance(), mock.patch.object(pa, "pullback",
                                                  lambda *a, **k: pb()):
            r = pa.invalidation(self.df, self.i, self._long())
        self.assertIsNotNone(r)
        self.assertNotIn("take_profit", r)

    def test_prefix_invariance(self):
        with _zero_clearance(), mock.patch.object(pa, "pullback",
                                                  lambda *a, **k: pb()):
            full = pa.invalidation(self.df, self.i, self._long())
            pre = self.df.iloc[: self.i + 1].reset_index(drop=True)
            pref = pa.invalidation(pre, len(pre) - 1, self._long())
        self.assertIsNotNone(full)
        self.assertEqual(full, pref)


class TestFinishedEntry(unittest.TestCase):
    def setUp(self):
        self.df = frame()          # the market is 2000.00
        self.i = len(self.df) - 1
        self.trade = dict(direction="SHORT", entry_price=2003.0,
                          stop_loss=2004.0, take_profit=1994.0,
                          setup_path="TEST")

    def _prob(self, p):
        return mock.patch("trading_engine.entry_intel.fill_probability",
                          lambda *a, **k: p)

    def _on(self):
        return mock.patch.dict(os.environ, {"ATLAS_PA_FINISHED_ENTRY": "1"})

    def test_takes_a_wish_at_the_market(self):
        with self._on(), self._prob(0.20), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            r = pa.finished_entry(self.df, self.i, self.trade)
        self.assertIsNotNone(r)
        # SHORT: the quote waited 1.50 ATR above; the market entry carries
        # 2.00 ATR of risk against the same stop (it is a bigger risk, which is
        # why the chain must still accept it -- and it does, RR 1.5).
        self.assertAlmostEqual(r["entry"], 2000.0)
        self.assertAlmostEqual(r["risk"], 4.0)        # 2.00 ATR to the 2004 stop
        self.assertAlmostEqual(r["risk_old"], 1.0)
        self.assertGreater(r["risk"], r["risk_old"])

    def test_keeps_a_quote_the_tape_will_fill(self):
        with self._on(), self._prob(0.80), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            self.assertIsNone(pa.finished_entry(self.df, self.i, self.trade))

    def test_refuses_an_unfinished_pullback(self):
        with self._on(), self._prob(0.10), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="ADVANCING")):
            self.assertIsNone(pa.finished_entry(self.df, self.i, self.trade))

    def test_refuses_when_the_quote_is_already_at_the_market(self):
        t = dict(self.trade, entry_price=2000.4)
        with self._on(), self._prob(0.10), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            self.assertIsNone(pa.finished_entry(self.df, self.i, t))

    def test_refuses_a_budget_breaking_market_entry(self):
        t = dict(self.trade, stop_loss=2006.0)     # 3.00 ATR of risk
        with self._on(), self._prob(0.10), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            self.assertIsNone(pa.finished_entry(self.df, self.i, t))

    def test_refuses_when_the_target_no_longer_pays(self):
        t = dict(self.trade, take_profit=2000.5)
        with self._on(), self._prob(0.10), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            self.assertIsNone(pa.finished_entry(self.df, self.i, t))

    def test_never_moves_the_stop_or_the_target(self):
        with self._on(), self._prob(0.20), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            r = pa.finished_entry(self.df, self.i, self.trade)
        self.assertIsNotNone(r)
        self.assertNotIn("stop", r)
        self.assertNotIn("take_profit", r)

    def test_off_by_default(self):
        os.environ.pop("ATLAS_PA_FINISHED_ENTRY", None)
        with self._prob(0.10), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            self.assertIsNone(pa.finished_entry(self.df, self.i, self.trade))

    def test_prefix_invariance(self):
        with self._on(), self._prob(0.20), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="REJECTING")):
            full = pa.finished_entry(self.df, self.i, self.trade)
            pre = self.df.iloc[: self.i + 1].reset_index(drop=True)
            pref = pa.finished_entry(pre, len(pre) - 1, self.trade)
        self.assertIsNotNone(full)
        self.assertEqual(full, pref)


class TestPairedEntry(unittest.TestCase):
    """The entry-and-target pairing for a quote the tape never reaches.

    Shipped OFF (the full post-selection chain is negative on the holdout
    tapes); these tests pin the arithmetic and every refusal so the measurement
    stays reproducible and the conversion cannot drift if it is ever turned on.
    """

    def setUp(self):
        self.df = frame()
        self.i = len(self.df) - 1

    def _on(self, plan_cap=False):
        env = {"ATLAS_PA_PAIRING": "1"}
        if plan_cap:
            env["ATLAS_PA_PAIRING_PLAN_CAP"] = "1"
        return mock.patch.dict(os.environ, env)

    def _prob(self, p):
        return mock.patch("trading_engine.entry_intel.fill_probability",
                          lambda *a, **k: p)

    def _long(self, entry=1996.0, sl=1988.0, tp=2030.0):
        return dict(direction="LONG", entry_price=entry, stop_loss=sl,
                    take_profit=tp, setup_path="TEST")

    def _short(self, entry=2004.0, sl=2012.0, tp=1970.0):
        return dict(direction="SHORT", entry_price=entry, stop_loss=sl,
                    take_profit=tp, setup_path="TEST")

    def test_off_by_default(self):
        os.environ.pop("ATLAS_PA_PAIRING", None)
        with self._prob(0.20), mock.patch.object(
                pa, "pullback", lambda *a, **k: pb(counter_extreme=1997.0)):
            self.assertIsNone(pa.paired_entry(self.df, self.i, self._long()))

    def test_takes_the_market_when_it_already_pays(self):
        # target 2030 from the close against a stop at 1996.30 pays far more
        # than 1.2R, so the nearest price (the close) is the entry
        with self._on(), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=1997.0)):
            r = pa.paired_entry(self.df, self.i, self._long(tp=2030.0))
        self.assertIsNotNone(r)
        self.assertTrue(r["market"])
        self.assertAlmostEqual(r["entry"], 2000.0, places=2)
        self.assertAlmostEqual(r["stop"], 1996.30, places=2)
        self.assertAlmostEqual(r["target"], 2030.0, places=2)
        self.assertAlmostEqual(r["risk"], 3.70, places=2)

    def test_rests_a_limit_at_exactly_min_rr(self):
        # a nearer target makes the close pay under 1.2R, so the entry is
        # solved instead of chosen: the nearest price that still pays 1.2R
        with self._on(), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=1997.0)):
            r = pa.paired_entry(self.df, self.i, self._long(tp=2003.0))
        self.assertIsNotNone(r)
        self.assertFalse(r["market"])
        self.assertGreaterEqual(r["rr"], pa.MIN_RR - 1e-9)
        self.assertLess(r["entry"], 2000.0)
        self.assertAlmostEqual(r["target"], 2003.0, places=2)

    def test_refuses_a_quote_the_tape_will_fill(self):
        with self._on(), self._prob(0.90), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=1997.0)):
            self.assertIsNone(
                pa.paired_entry(self.df, self.i, self._long(tp=2003.0)))

    def test_refuses_an_unfinished_pullback(self):
        with self._on(), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(state="ADVANCING",
                                                     counter_extreme=1997.0)):
            self.assertIsNone(
                pa.paired_entry(self.df, self.i, self._long(tp=2003.0)))

    def test_refuses_a_quote_already_at_the_tape(self):
        with self._on(), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=1997.0)):
            self.assertIsNone(pa.paired_entry(
                self.df, self.i, self._long(entry=1999.9, sl=1995.0)))

    def test_refuses_when_the_solved_entry_is_further_out_than_the_plan(self):
        # the plan rests 0.30 ATR out; the 1.2R entry against the structural
        # stop would rest 0.90 ATR out, i.e. FURTHER -- a deeper wish
        with self._on(), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=1997.0)):
            self.assertIsNone(pa.paired_entry(
                self.df, self.i, self._long(entry=1999.40, sl=1998.0,
                                            tp=2000.50)))

    def test_plan_cap_refuses_a_wider_risk(self):
        # plan risk is 1.00 price units; the structural stop would carry 3.70
        with self._on(plan_cap=True), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=1997.0)):
            self.assertIsNone(pa.paired_entry(
                self.df, self.i, self._long(entry=1996.0, sl=1995.0,
                                            tp=2030.0)))

    def test_short_mirror(self):
        with self._on(), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=2003.0)):
            r = pa.paired_entry(self.df, self.i, self._short())
        self.assertIsNotNone(r)
        self.assertTrue(r["market"])
        self.assertAlmostEqual(r["stop"], 2003.70, places=2)
        self.assertAlmostEqual(r["target"], 1970.0, places=2)
        self.assertGreater(r["stop"], r["entry"])

    def test_prefix_invariance(self):
        with self._on(), self._prob(0.20), _zero_clearance(), \
                mock.patch.object(pa, "pullback",
                                  lambda *a, **k: pb(counter_extreme=1997.0)):
            full = pa.paired_entry(self.df, self.i, self._long(tp=2003.0))
            pre = self.df.iloc[: self.i + 1].reset_index(drop=True)
            pref = pa.paired_entry(pre, len(pre) - 1, self._long(tp=2003.0))
        self.assertIsNotNone(full)
        self.assertEqual(full, pref)


if __name__ == "__main__":
    unittest.main()
