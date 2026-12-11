import numpy as np
import pandas as pd
import pytest

from trading_engine.av_sweep import _candle_trigger
from trading_engine import entry_style as es
from trading_engine import path_plays as pp
from trading_engine import structure_read as sr


def _frame(n=60, atr=1.0):
    close = np.full(n, 100.0)
    open_ = np.full(n, 100.0)
    high = close + 0.5
    low = close - 0.5
    return pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close,
        "atr": np.full(n, atr),
    })


def test_candle_trigger_returns_a_real_read():
    """The trigger was returning None after its return block was misplaced."""
    o = np.linspace(100.0, 110.0, 30)
    c = o + 0.2
    df = pd.DataFrame({
        "open": o, "close": c,
        "high": np.maximum(o, c) + 0.5,
        "low": np.minimum(o, c) - 0.5,
    })
    for direction in ("LONG", "SHORT"):
        name, strength, detail = _candle_trigger(df, 25, direction)
        assert isinstance(name, str) and name
        assert 0.0 <= float(strength) <= 1.0
        assert isinstance(detail, dict) and detail


def test_reachable_entry_never_widens_risk(monkeypatch):
    """A closer quote may not leave the old stop behind and double the risk."""
    df = _frame(atr=1.0)
    i = len(df) - 1
    trade = dict(direction="SHORT", entry_price=101.5, stop_loss=102.5,
                 take_profit=96.0, execution_type="LIMIT")
    monkeypatch.setattr(es, "_ref_swings", lambda *a, **k: [(100.5, "swing")])
    monkeypatch.setattr(es, "_ref_tape", lambda *a, **k: [])
    out = es.reachable_entry(trade, df, i)
    assert out is trade
    assert out["entry_price"] == 101.5
    assert out["stop_loss"] == 102.5


def test_live_extreme_does_not_quote_a_far_retrace(monkeypatch):
    """A 2-ATR-away retrace is a wish, not a resting order (Nov 18 10:00)."""
    df = _frame(atr=2.0)
    i = len(df) - 1
    trade = dict(direction="SHORT", entry_price=102.0, stop_loss=103.0,
                 take_profit=96.0, execution_type="LIMIT")
    monkeypatch.setattr(sr, "live_extreme", lambda *a, **k: dict(
        extreme=103.5, reason="test expansion", size_atr=3.0, bars_since=2))
    out = pp.relocate_live_extreme(trade, df, i)
    assert out is trade
    assert out["entry_price"] == 102.0
