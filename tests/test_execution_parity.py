"""Execution-parity regressions found by the two-week probe audit."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fast_parity import simulate
from trading_engine.entry_style import tp_floor
from trading_engine.market_read import read_market
from trading_engine.path_plays import _exhaustion_reversal


def _df(n=40, atr=1.0, px=100.0, hi=None, lo=None):
    hi = px + 1.0 if hi is None else hi
    lo = px - 1.0 if lo is None else lo
    return pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
        "open": np.full(n, px), "high": np.full(n, hi),
        "low": np.full(n, lo), "close": np.full(n, px),
        "atr": np.full(n, atr),
    })


def test_simulate_respects_a_resting_limit_inside_the_market_band():
    H = np.array([100.0, 101.0, 101.0])
    L = np.array([100.0, 99.5, 98.0])
    C = np.array([100.0, 100.0, 98.0])
    hinted = simulate(0, "SHORT", 101.0, 102.0, 98.0, H, L, C, 8, kind="LIMIT")
    inferred = simulate(0, "SHORT", 101.0, 102.0, 98.0, H, L, C, 8)
    assert hinted["exec_kind"] == "LIMIT"
    assert hinted["fill_price"] == 101.0
    # the old distance-only rule turned the same resting order into a market
    # fill at the close, one point better than the order the engine emitted.
    assert inferred["exec_kind"] == "MARKET"
    assert inferred["fill_price"] == 100.0


def test_tp_floor_keeps_a_target_that_already_pays_house_rr():
    df = _df(atr=2.0)
    trade = dict(direction="LONG", entry_price=100.0, stop_loss=99.0,
                 take_profit=101.5, tp_fill_wait=101.5)  # 1.5R, only 0.75 ATR
    out = tp_floor(trade, df, len(df) - 1)
    assert out is trade
    assert out["take_profit"] == 101.5


def test_tp_floor_extends_a_tiny_target_and_syncs_the_fill_reference():
    df = _df(atr=2.0)
    trade = dict(direction="LONG", entry_price=100.0, stop_loss=99.0,
                 take_profit=100.9, tp_fill_wait=100.9)  # 0.9R, 0.45 ATR
    out = tp_floor(trade, df, len(df) - 1)
    assert out is not trade
    assert out["take_profit"] == 102.0
    assert out["tp_fill_wait"] == 102.0


def test_exhaustion_reversal_reprices_the_flipped_side():
    df = _df(n=30, atr=1.0, px=100.0, hi=101.0, lo=99.0)
    short = dict(direction="SHORT", entry_price=101.0, stop_loss=102.0,
                 take_profit=90.0, tp_fill_wait=90.0, execution_type="LIMIT",
                 setup_path="BOUNCE_JOIN", setup_scenario="BOUNCE_JOIN",
                 main_regime="TRENDING_DOWN", sub_classifier="RESUMPTION")
    out = _exhaustion_reversal(short, df, len(df) - 1, {}, "IMPULSE_EXHAUSTION")
    assert out is not None and out["direction"] == "LONG"
    assert out["execution_type"] == "MARKET"
    assert out["take_profit"] == out["tp_fill_wait"]
    assert out["take_profit"] > out["entry_price"]
    assert out["stop_loss"] < out["entry_price"]
    assert out["trader_read"]["direction"] == "LONG"


def test_target_beyond_first_level_is_flagged_even_with_wide_room():
    n = 24
    df = pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
        "open": np.full(n, 100.0), "high": np.full(n, 100.5),
        "low": np.full(n, 99.5), "close": np.full(n, 100.0),
        "atr": np.full(n, 10.0), "dir_bias": np.full(n, 0.9),
        "sp_b4h": np.full(n, 0.5), "sp_b1h": np.full(n, 0.5),
        "mtf_4h_lr_slope_z": np.full(n, 1.0),
        "mtf_1h_lr_slope_z": np.full(n, 1.0),
        "main_regime": np.full(n, "TREND_UP"),
        "sub_classifier": np.full(n, "CONTINUATION"),
    })
    df.loc[4, "high"] = 125.0
    read = read_market(df, n - 1, "LONG", main_reg="TREND_UP",
                       sub_clf="CONTINUATION", entry=100.0, stop=90.0,
                       target=130.0)
    assert read["target_through_level"] is True
    assert read["no_room"] is False          # 2.5R of room
    assert "target_through_obstacle" in read["warnings"]
