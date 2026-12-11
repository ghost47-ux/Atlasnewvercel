import numpy as np

from trading_engine.opportunity import _thin_room_into_unconsumed


def test_unconsumed_thin_room_with_extension_stands_down():
    # SHORT: entry 100, target 90, first support 97 (0.6R of 5 risk), current
    # tape 99.5 so the support is still in front; the move is extended.
    assert _thin_room_into_unconsumed(
        97.0, 0.6, "SHORT", 100.0, 90.0, 99.5, 2.0, [], 2.4)


def test_consumed_obstacle_does_not_veto():
    # Price already closed below the old support: it is behind the trade.
    assert not _thin_room_into_unconsumed(
        97.0, 0.6, "SHORT", 100.0, 90.0, 96.0, 2.0, ["momentum_fade"], 2.4)


def test_healthy_room_does_not_veto():
    assert not _thin_room_into_unconsumed(
        97.0, 1.1, "SHORT", 100.0, 90.0, 99.5, 2.0, ["momentum_fade"], 2.4)


def test_thin_room_without_extension_or_fade_is_a_breakout():
    assert not _thin_room_into_unconsumed(
        97.0, 0.6, "SHORT", 100.0, 90.0, 99.5, 2.0, ["tight_room"], 1.0)


def test_obstacle_between_close_and_target_still_counts():
    # LONG mirror: resistance ahead of the current close, before target.
    assert _thin_room_into_unconsumed(
        105.0, 0.5, "LONG", 100.0, 110.0, 104.0, 2.0, [], 2.0)
