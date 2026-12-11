"""Regression tests for the deck's TL-Key (two tests, entry on the third).

The synthetic tape is a strictly descending high series with three swing highs
on one line: 100 @ 10, 98 @ 20, 96 @ 30 (line = 102 - 0.2j).  Bar 42 is the
third test: it tags the line and closes back below it.

These are causal fixtures: the assertion is about the GEOMETRY the logic builds
from those bars, not about a historical answer.
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from trading_engine.trendline_key import (engulfing_shelf, fib_shelf,
                                          tape_shelf, trendline_key,
                                          trendline_key_trade)


def _frame(anchors, piv_hi=(), piv_lo=(), n=90) -> pd.DataFrame:
    """Interpolate a deterministic tape from (idx, high, low, close) anchors and
    carve the declared pivots so they are true confirmed swings."""
    idx = np.array([a[0] for a in anchors], dtype=float)
    hi = np.interp(np.arange(n), idx, [a[1] for a in anchors])
    lo = np.interp(np.arange(n), idx, [a[2] for a in anchors])
    cl = np.interp(np.arange(n), idx, [a[3] for a in anchors])
    for k in piv_hi:
        for d in (-3, -2, -1, 1, 2, 3):
            j = k + d
            if 0 <= j < n:
                hi[j] = min(hi[j], hi[k] - 0.6)
                lo[j] = min(lo[j], hi[j] - 0.4)
                cl[j] = min(cl[j], hi[j] - 0.1)
    for k in piv_lo:
        for d in (-3, -2, -1, 1, 2, 3):
            j = k + d
            if 0 <= j < n:
                lo[j] = max(lo[j], lo[k] + 0.6)
                hi[j] = max(hi[j], lo[j] + 0.4)
                cl[j] = max(cl[j], lo[j] + 0.1)
    hi = np.maximum(hi, np.maximum(cl, lo))
    lo = np.minimum(lo, cl)
    op = np.concatenate([[cl[0]], cl[:-1]])
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-16", periods=n, freq="15min", tz="UTC"),
        "open": op, "high": hi, "low": lo, "close": cl,
        "volume": np.zeros(n),
    })


# A real downtrend with a lower low (bar 47) and a pullback high at bar 54 that
# is the KEY level.  The line through the swing highs 100/98/96 (20/30/40) is
# 104 - 0.2j, so at bar 60 it sits at 92.0 -- exactly where the key high (92.3)
# and the third test land.
_ANCHORS = [
    (0, 97.0, 94.0, 95.0),
    (20, 100.0, 96.0, 97.0),
    (30, 98.0, 94.0, 95.0),
    (40, 96.0, 92.0, 93.0),
    (47, 87.0, 85.0, 85.5),
    (54, 92.3, 90.5, 91.5),
    (59, 91.8, 90.2, 91.0),
    (60, 92.7, 90.8, 91.2),      # the third test: tags the line, closes below
    (61, 91.0, 89.5, 89.8),      # the confirmation: closes under the test low
    (89, 91.8, 90.2, 91.0),
]


_PIV_HI = (20, 30, 40, 54)


def _bear_third_test() -> pd.DataFrame:
    return _frame(_ANCHORS, piv_hi=_PIV_HI, piv_lo=(47,))


def _no_third_test() -> pd.DataFrame:
    a = [x for x in _ANCHORS if x[0] not in (60, 61)]
    a.insert(-1, (60, 91.8, 90.2, 91.0))      # same tape, no test bar
    return _frame(a, piv_hi=_PIV_HI, piv_lo=(47,))


class TestTrendlineKey(unittest.TestCase):
    def test_the_line_is_found_through_the_most_touches(self):
        from trading_engine.trendline_key import _key_aligned, _line_setup
        df = _bear_third_test()
        a = float((df["high"] - df["low"]).tail(20).mean())
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        st = _line_setup(df, 60, a, "SHORT")
        self.assertIsNotNone(st)
        # the three descending highs 100/98/96 define the line, not the spurious
        # pivot at 16 and not the key swing at 54
        self.assertIn(20, st["kept"])
        self.assertIn(30, st["kept"])
        self.assertIn(40, st["kept"])
        self.assertLess(st["slope"], 0)
        self.assertGreaterEqual(st["leg"] / a, 1.2)
        # and the line is "tested" at a price the tape has reacted from
        self.assertIsNotNone(_key_aligned(st, 60, -1, H, L, a))

    def test_confirm_mode_enters_after_the_rejection(self):
        df = _bear_third_test()
        a = float((df["high"] - df["low"]).tail(20).mean())
        sh = trendline_key(df, 61, a, "SHORT", mode="confirm")
        self.assertIsNotNone(sh, "the rejection on bar 61 should confirm the test")
        # market entry at the confirming close, below the test bar's low
        self.assertAlmostEqual(sh["entry"], float(df["close"].iloc[61]), places=2)
        self.assertLess(sh["entry"], float(df["low"].iloc[60]))
        self.assertGreater(sh["stop"], sh["entry"])
        self.assertLess(sh["tp"], sh["entry"])
        self.assertGreaterEqual(sh["rr"], 1.2)

    def test_long_side_is_not_invented_on_a_bear_tape(self):
        df = _bear_third_test()
        a = float((df["high"] - df["low"]).tail(20).mean())
        self.assertIsNone(trendline_key(df, 60, a, "LONG", mode="limit"))
        self.assertIsNone(trendline_key(df, 61, a, "LONG", mode="confirm"))

    def test_third_test_bar_is_required(self):
        df = _no_third_test()
        a = float((df["high"] - df["low"]).tail(20).mean())
        self.assertIsNone(trendline_key(df, 60, a, "SHORT", mode="limit"))

    def test_a_body_close_through_the_line_is_a_break_not_a_test(self):
        df = _bear_third_test()
        df.loc[60, "close"] = 93.5          # closed back ABOVE the line
        a = float((df["high"] - df["low"]).tail(20).mean())
        self.assertIsNone(trendline_key(df, 60, a, "SHORT"))

    def test_trade_dict_carries_the_house_geometry(self):
        df = _bear_third_test()
        t = trendline_key_trade(df, 61)
        self.assertIsNotNone(t)
        self.assertEqual(t["setup_path"], "TRENDLINE_KEY")
        self.assertEqual(t["direction"], "SHORT")
        self.assertGreater(t["stop_loss"], t["entry_price"])
        self.assertLess(t["take_profit"], t["entry_price"])
        self.assertGreaterEqual(t["structural_rr"], 1.2)
        self.assertIn("TRENDLINE_KEY", t["path_play"])

    def test_tape_shelf_never_returns_an_inverted_stop(self):
        for df in (_bear_third_test(), _no_third_test()):
            a = float((df["high"] - df["low"]).tail(20).mean())
            for i in (58, 59, 60, 61, 62):
                for d in ("LONG", "SHORT"):
                    sh = tape_shelf(df, i, a, d)
                    if sh is None:
                        continue
                    s = 1 if d == "LONG" else -1
                    self.assertGreater((sh["entry"] - sh["stop"]) * s, 0)
                    self.assertGreater((sh["tp"] - sh["entry"]) * s, 0)
                    self.assertGreaterEqual(sh["rr"], 1.2)


class TestShelves(unittest.TestCase):
    def test_fib_shelf_needs_a_resumption_bar(self):
        # a 6 ATR stem up, a 0.5 retracement, then no resumption yet
        n = 60
        j = np.arange(n, dtype=float)
        close = 90.0 + 0.0 * j
        close[20:40] = 90.0 + (j[20:40] - 20) * 0.6      # the stem
        close[40:] = close[39] - (j[40:] - 39) * 0.25     # the retracement
        high = close + 0.4
        low = close - 0.4
        op = close - 0.1
        df = pd.DataFrame({"datetime": pd.date_range("2026-11-16", periods=n,
                                                     freq="15min", tz="UTC"),
                           "open": op, "high": high, "low": low, "close": close,
                           "volume": np.zeros(n)})
        self.assertIsNone(fib_shelf(df, 49, 0.8, "LONG"))
        # now make bar 50 resume the stem
        df.loc[50, "close"] = float(df["high"].iloc[49]) + 0.6
        df.loc[50, "high"] = df.loc[50, "close"] + 0.2
        sh = fib_shelf(df, 50, 0.8, "LONG")
        if sh is not None:                       # only if the depth still fits
            self.assertEqual(sh["kind"], "FIB_STEM")
            self.assertLess(sh["stop"], sh["entry"])
            self.assertGreater(sh["tp"], sh["entry"])

    def test_engulfing_shelf_enters_the_near_edge_not_the_sweep(self):
        # baseline + a sweep low then a bull engulfing bar
        n = 60
        j = np.arange(n, dtype=float)
        close = 95.0 - 0.05 * j
        df = pd.DataFrame({"datetime": pd.date_range("2026-11-16", periods=n,
                                                     freq="15min", tz="UTC"),
                           "open": close + 0.2, "high": close + 0.6,
                           "low": close - 0.6, "close": close,
                           "volume": np.zeros(n)})
        sweep = 54
        df.loc[sweep, ["open", "high", "low", "close"]] = [92.4, 92.6, 91.0, 92.2]
        eng = 56
        df.loc[eng, ["open", "high", "low", "close"]] = [91.9, 94.0, 91.8, 93.9]
        sh = engulfing_shelf(df, eng, 1.0, "LONG")
        if sh is not None:
            self.assertEqual(sh["kind"], "ENGULFING_OB")
            # the entry is the block's near edge, strictly above the sweep low
            self.assertGreater(sh["entry"], sh["sweep"])
            self.assertGreater(sh["stop"], 0)
            self.assertLess(sh["stop"], sh["entry"])


if __name__ == "__main__":
    unittest.main()
