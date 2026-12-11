"""
test_direction_label.py — Regression tests for the signal direction label.

BUG: some engine paths reassign `direction` AFTER Entry/SL/TP were computed
from the original geometry (e.g. narrative/flow confirmation flip in the CRT
builder). The trade levels are correct; the displayed label is stale
(e.g. Entry 4643.35 / SL 4647.56 / TP 4607.66 = SELL, displayed as BUY).

CONTRACT UNDER TEST (presentation layer only):
  1. The relayed canonical event's `direction` always matches the geometry
     represented by the finalized Entry/SL/TP values.
  2. Trade levels are NEVER modified or reversed by the presentation layer.
  3. Dashboard-facing resolve_display_direction() agrees with the relayed
     event for both BUY and SELL signals.

Run:  python -m unittest tests.test_direction_label -v   (from Accumulator/)
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional in test env
    np = None

from signal_relay import (
    build_canonical_event,
    build_idempotency_key,
    direction_from_geometry,
    resolve_display_direction,
)


def make_signal(direction, entry, stop_loss, take_profit):
    return {
        "direction":       direction,
        "entry_price":     entry,
        "stop_loss":       stop_loss,
        "take_profit":     take_profit,
        "opportunity_score": 0.84,
        "setup_tier":      "A",
        "setup_scenario":  "CRT_SNIPER",
        "main_regime":     "TRENDING_UP",
        "sub_classifier":  "TRENDING",
        "bar_time":        None,
        "execution_type":  "LIMIT",
    }


class TestGeometryResolver(unittest.TestCase):

    def test_sell_geometry_resolves_to_buy(self):
        # SL below entry + TP above entry = BUY geometry.
        self.assertEqual(direction_from_geometry(100.0, 99.0, 104.0), "BUY")

    def test_short_geometry_resolves_to_sell(self):
        # SL above entry + TP below entry = SELL geometry.
        self.assertEqual(direction_from_geometry(100.0, 101.5, 96.0), "SELL")

    def test_degenerate_geometry_returns_none(self):
        # Flat/crossed levels are ambiguous -> caller must fall back.
        self.assertIsNone(direction_from_geometry(100.0, 100.0, 101.0))
        self.assertIsNone(direction_from_geometry(100.0, float("nan"), 99.0))
        self.assertIsNone(direction_from_geometry(None, 101.0, 99.0))


class TestCanonicalEventDirection(unittest.TestCase):

    def test_user_reported_case_stale_long_label_on_sell_geometry(self):
        """The exact reported bug: SELL levels carrying a LONG→BUY label."""
        sig = make_signal("LONG", entry=4643.35, stop_loss=4647.56,
                          take_profit=4607.66)
        event = build_canonical_event(sig)
        self.assertEqual(event["direction"], "SELL")
        # Levels must be untouched.
        self.assertEqual(event["entry"],       4643.35)
        self.assertEqual(event["stop_loss"],   4647.56)
        self.assertEqual(event["take_profit"], 4607.66)

    def test_opposite_mismatch_stale_short_label_on_buy_geometry(self):
        sig = make_signal("SHORT", entry=2500.00, stop_loss=2496.80,
                          take_profit=2511.20)
        event = build_canonical_event(sig)
        self.assertEqual(event["direction"], "BUY")
        self.assertEqual(event["entry"],       2500.00)
        self.assertEqual(event["stop_loss"],   2496.80)
        self.assertEqual(event["take_profit"], 2511.20)

    def test_agreeing_buy_signal_unchanged(self):
        sig = make_signal("LONG", entry=3365.42, stop_loss=3358.10,
                          take_profit=3378.90)
        event = build_canonical_event(sig)
        self.assertEqual(event["direction"], "BUY")
        self.assertEqual(event["stop_loss"],   3358.10)
        self.assertEqual(event["take_profit"], 3378.90)

    def test_agreeing_sell_signal_unchanged(self):
        sig = make_signal("SHORT", entry=2680.10, stop_loss=2685.40,
                          take_profit=2669.30)
        event = build_canonical_event(sig)
        self.assertEqual(event["direction"], "SELL")

    def test_numpy_scalar_levels_resolve_correctly(self):
        """Engine emits numpy scalars — geometry resolution must handle them."""
        if np is None:
            self.skipTest("numpy not installed")
        sig = make_signal("LONG",
                          entry=np.float64(4643.35),
                          stop_loss=np.float64(4647.56),
                          take_profit=np.float64(4607.66))
        event = build_canonical_event(sig)
        self.assertEqual(event["direction"], "SELL")


class TestDashboardAndIdempotencyConsistency(unittest.TestCase):

    def test_dashboard_helper_matches_relayed_event_both_sides(self):
        buy_sig  = make_signal("SHORT", entry=100.0, stop_loss=99.0,
                               take_profit=105.0)   # stale SHORT on BUY geom
        sell_sig = make_signal("LONG", entry=100.0, stop_loss=101.0,
                               take_profit=95.0)    # stale LONG on SELL geom
        for sig, expected in ((buy_sig, "BUY"), (sell_sig, "SELL")):
            self.assertEqual(resolve_display_direction(sig), expected)
            event = build_canonical_event(sig)
            self.assertEqual(event["direction"],
                             resolve_display_direction(sig))

    def test_fallback_when_geometry_unresolvable(self):
        sig = {"direction": "SHORT", "entry_price": 100.0,
               "stop_loss": 100.0, "take_profit": 99.0}  # ambiguous geometry
        self.assertEqual(resolve_display_direction(sig), "SELL")

    def test_idempotency_key_uses_corrected_direction(self):
        sig = make_signal("LONG", entry=4643.35, stop_loss=4647.56,
                          take_profit=4607.66)
        event = build_canonical_event(sig)
        expected = build_idempotency_key(sig, direction_override="SELL")
        self.assertEqual(event["idempotency_key"], expected)

    def test_idempotency_key_stable_across_calls(self):
        sig = make_signal("LONG", entry=4643.35, stop_loss=4647.56,
                          take_profit=4607.66)
        k1 = build_canonical_event(dict(sig))["idempotency_key"]
        k2 = build_canonical_event(dict(sig))["idempotency_key"]
        self.assertEqual(k1, k2)


if __name__ == "__main__":
    unittest.main()
