import numpy as np
import pandas as pd

from trading_engine.level_geometry import apply, build_candidate, build_level_reaction


def _df(last):
    n = 40
    rows = []
    for k in range(n):
        c = 100.0 - 0.05 * (n - k)
        rows.append((c + 0.1, c + 0.2, c - 0.1, c, 1.0))
    rows[-2] = (100.5, 100.5, 99.9, 100.1, 1.0)
    rows[-1] = last
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "atr"])
    df["datetime"] = pd.date_range("2026-11-18 08:00", periods=n, freq="15min")
    return df


def _aged(last):
    n = 40
    rows = []
    for k in range(n):
        c = 99.0 + 0.005 * k
        rows.append((c - 0.2, c + 0.2, c - 0.2, c, 1.0))
    # A supply pair left behind at bars 33-34, then price stays below it.
    rows[33] = (100.0, 100.1, 99.9, 100.1, 1.0)
    rows[34] = (100.35, 100.4, 100.0, 100.05, 1.0)
    for k in range(35, 39):
        rows[k] = (99.9, 100.0, 99.6, 99.8, 1.0)
    rows[-1] = last
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "atr"])
    df["datetime"] = pd.date_range("2026-11-18 08:00", periods=n, freq="15min")
    return df


def _short_trade():
    return {"direction": "SHORT", "entry_price": 99.80, "stop_loss": 100.40,
            "take_profit": 97.50, "position_size": 1.0}


def test_short_retest_moves_to_near_edge_and_far_stop():
    # Last bar opens at 100.4 and closes 99.0: an OCL supply space 100.1-100.4.
    df = _df((100.4, 100.5, 98.9, 99.0, 1.0))
    out = apply(_short_trade(), df, len(df) - 1)
    assert out["direction"] == "SHORT"
    assert out["take_profit"] == 97.50
    # near edge minus a few pips toward the market
    assert 100.05 <= out["entry_price"] <= 100.20
    # stop beyond the far edge and at least 0.8 ATR from the entry
    assert out["stop_loss"] >= 100.85
    assert out["position_size"] <= 1.0
    assert "near edge" in out["level_geometry"]


def test_short_stop_in_front_of_ocl_is_pushed_beyond():
    # A fresh level too far to enter, but the old stop sits inside it.
    # Price is at the level, not 4 ATR away: the quote is reachable.
    df = _df((100.4, 100.4, 99.7, 99.8, 1.0))
    tr = {"direction": "SHORT", "entry_price": 100.2, "stop_loss": 100.35,
          "take_profit": 97.0, "position_size": 1.0}
    out = apply(tr, df, len(df) - 1)
    assert out["stop_loss"] > 100.5
    assert out["position_size"] < 1.0
    assert ("stop pushed beyond OCL" in out["level_geometry"]
            or "near edge" in out["level_geometry"])


def test_long_retest_uses_demand_near_edge():
    df = _df((99.0, 99.1, 98.9, 99.0, 1.0))
    # make a bullish OCL 99.6-99.9 at the last pair
    df.loc[38, ["open", "high", "low", "close"]] = [99.0, 99.2, 98.9, 99.5]
    df.loc[39, ["open", "high", "low", "close"]] = [99.7, 100.0, 99.5, 100.0]
    tr = {"direction": "LONG", "entry_price": 99.60, "stop_loss": 99.10,
          "take_profit": 102.0, "position_size": 1.0}
    out = apply(tr, df, len(df) - 1)
    assert out["entry_price"] >= 99.65
    assert out["stop_loss"] <= 99.0
    assert out["take_profit"] == 102.0


def test_candidate_only_when_level_is_near_and_fresh():
    df = _df((100.4, 100.4, 99.7, 99.8, 1.0))
    # close is 0.3 ATR below the level: at the interface, trend agrees
    out = build_candidate(df, len(df) - 1, "TRENDING_DOWN", "")
    assert out is not None
    assert out["direction"] == "SHORT"
    assert out["execution_type"] == "LIMIT"
    assert out["entry_price"] < out["stop_loss"]
    assert out["take_profit"] < out["entry_price"]


def test_stale_limit_multiple_atr_away_is_rejected():
    # No OCL to re-anchor to: a 4 ATR limit must not survive.
    df = pd.DataFrame([(100.0, 100.2, 99.8, 100.0, 1.0)] * 40,
                      columns=["open", "high", "low", "close", "atr"])
    df["datetime"] = pd.date_range("2026-11-18 08:00", periods=40, freq="15min")
    tr = {"direction": "SHORT", "entry_price": 104.0, "stop_loss": 105.0,
          "take_profit": 97.0, "position_size": 1.0,
          "execution_type": "LIMIT"}
    assert apply(tr, df, len(df) - 1) is None


def test_apply_does_not_convert_stop_into_retest_limit():
    # A continuation STOP is already the trigger.  Re-anchoring it to a fresh
    # OCL's near edge turns a breakout order into a retest that never fills.
    df = _df((100.4, 100.45, 99.95, 100.05, 1.0))
    tr = {"direction": "SHORT", "entry_price": 99.90, "stop_loss": 100.55,
          "take_profit": 97.50, "position_size": 1.0,
          "execution_type": "STOP", "exec_kind": "STOP"}
    out = apply(tr, df, len(df) - 1)
    assert out is not None
    assert out["execution_type"] == "STOP"
    assert out["entry_price"] == 99.90


def test_reaction_ignores_zone_formed_on_signal_bar():
    # The supply printed by the signal bar itself is not a level left on the
    # chart.  Entering its close is momentum chasing, so it must be ignored.
    df = _df((100.08, 100.25, 99.90, 99.99, 1.0))
    out = build_level_reaction(df, len(df) - 1, "TRENDING_DOWN", "")
    assert out is None


def test_candidate_rejects_wrong_trend_direction():
    df = _df((100.4, 100.5, 98.9, 99.0, 1.0))
    assert build_candidate(df, len(df) - 1, "TRENDING_UP", "") is None