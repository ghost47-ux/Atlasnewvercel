"""Swing wick, reclaim and retest are allowed on different 15M bars."""
import os
import sys
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from trading_engine import swing_path as SP


def frame(bars, atr=1.0):
    return pd.DataFrame({
        "datetime": pd.date_range("2026-11-17 00:00", periods=len(bars), freq="15min", tz="UTC"),
        "open": [b[0] for b in bars], "high": [b[1] for b in bars],
        "low": [b[2] for b in bars], "close": [b[3] for b in bars],
        "atr": [atr] * len(bars),
    })


ZONE = dict(name="SWING_LO_ZONE", polarity="support", origin="15M",
            edge_lo=98.7, edge_hi=99.3, core=99.0, weight=0.8,
            source="swing_cluster", touches=2, formed=20)


class RecentSwingInteractionTest(unittest.TestCase):
    def test_prior_bar_wick_is_found(self):
        bars = [[100.0, 100.4, 99.6, 100.0] for _ in range(30)]
        bars[28] = [100.0, 100.2, 98.5, 99.2]
        bars[29] = [99.3, 100.5, 99.2, 100.3]
        df = frame(bars)
        inter = dict(zone=ZONE, wick_extreme=98.5, penetration_atr=0.2,
                     zone_weight=0.8)
        with mock.patch.object(SP, "sweep_wick_interaction",
                               side_effect=lambda _df, j, *_a, **_k:
                               inter if j == 28 else None):
            out = SP.recent_sweep_interaction(df, 29, [ZONE], "LONG", 1.0, look=3)
        self.assertIsNotNone(out)
        self.assertEqual(out["interaction_bar"], 28)
        self.assertEqual(out["bars_since"], 1)

    def test_a_zone_formed_after_the_wick_is_not_used(self):
        bars = [[100.0, 100.4, 99.6, 100.0] for _ in range(30)]
        bars[28] = [100.0, 100.2, 98.5, 99.2]
        df = frame(bars)
        late = dict(ZONE, formed=29)
        inter = dict(zone=late, wick_extreme=98.5, penetration_atr=0.2,
                     zone_weight=0.8)
        with mock.patch.object(SP, "sweep_wick_interaction",
                               side_effect=lambda _df, j, *_a, **_k:
                               inter if j == 28 else None):
            out = SP.recent_sweep_interaction(df, 29, [late], "LONG", 1.0, look=3)
        self.assertIsNone(out)

    def test_builder_accepts_the_prior_interaction(self):
        bars = [[100.0, 100.4, 99.6, 100.0] for _ in range(30)]
        bars[29] = [99.8, 101.0, 99.7, 100.9]
        df = frame(bars)
        inter = dict(zone=ZONE, wick_extreme=98.4, penetration_atr=0.3,
                     zone_weight=0.8)
        with mock.patch.object(SP, "htf_zones", return_value=[ZONE]), \
                mock.patch.object(SP, "sweep_wick_interaction", return_value=None), \
                mock.patch.object(SP, "session_extreme_target", return_value=106.0):
            built = SP.build_swing_trade(df, 29, "LONG", 1.0, interaction=inter)
        self.assertIsNotNone(built)
        self.assertLess(built["sl"], 98.4)
        self.assertGreaterEqual(built["rr"], 1.5)

    def test_transform_does_not_re_detect_on_the_current_bar(self):
        bars = [[100.0, 100.4, 99.6, 100.0] for _ in range(30)]
        bars[28] = [100.0, 100.2, 98.5, 99.2]
        bars[29] = [99.8, 101.0, 99.7, 100.9]
        df = frame(bars)
        inter = dict(zone=ZONE, wick_extreme=98.5, penetration_atr=0.2,
                     zone_weight=0.8)
        trade = {"direction": "LONG", "entry_price": 100.5,
                 "stop_loss": 97.0, "take_profit": 104.0}
        seen = {}
        def _fake_build(_df, _i, _d, _a, interaction=None):
            seen["interaction"] = interaction
            return {"direction": _d, "entry": 99.0, "sl": 98.0, "tp": 106.0,
                    "rr": 7.0, "zone_name": ZONE["name"], "zone_weight": 0.8}
        with mock.patch.object(SP, "htf_zones", return_value=[ZONE]), \
                mock.patch.object(SP, "sweep_wick_interaction",
                                  side_effect=lambda _df, j, *_a, **_k:
                                  inter if j == 28 else None), \
                mock.patch.object(SP, "build_swing_trade", side_effect=_fake_build):
            out = SP.transform_baseline_trade(df, 29, trade, 1.0)
        self.assertIsNotNone(out)
        self.assertIsNotNone(seen.get("interaction"))


if __name__ == "__main__":
    unittest.main()