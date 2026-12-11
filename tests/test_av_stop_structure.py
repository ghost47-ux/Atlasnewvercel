import numpy as np
import pandas as pd

from trading_engine import av_sweep


def _frame():
    n = 22
    df = pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
        "open": np.full(n, 100.0), "high": np.full(n, 100.0),
        "low": np.full(n, 100.0), "close": np.full(n, 100.0),
    })
    # old sweep extreme at bar 9 (95.0) that a 5-bar window still sees at bar 13
    df.loc[9, ["open", "high", "low", "close"]] = [100.0, 101.0, 95.0, 100.0]
    # new V formed at bar 11 (97.5), retest at bar 13 (96.5)
    df.loc[10, ["open", "high", "low", "close"]] = [100.0, 100.0, 97.5, 99.0]
    df.loc[11, ["open", "high", "low", "close"]] = [99.0, 99.5, 97.5, 99.0]
    df.loc[12, ["open", "high", "low", "close"]] = [99.0, 99.5, 98.0, 99.0]
    df.loc[13, ["open", "high", "low", "close"]] = [99.0, 99.5, 96.5, 98.5]
    df.loc[7, ["open", "high", "low", "close"]] = [100.0, 106.0, 99.0, 100.0]
    return df


def test_av_stop_uses_the_new_level_not_the_old_sweep(monkeypatch):
    df = _frame()
    monkeypatch.setattr(av_sweep, "_find_next_target", lambda *a, **k: 106.0)
    out = av_sweep._compute_entry_sl_tp(
        df, 13, "LONG", 97.5, 98.1, 96.9, 2.0, None, new_level_bar=11)
    assert out is not None
    assert out["entry_price"] == 98.1
    assert out["sl"] > 95.0, out


def test_av_stop_without_new_level_bar_keeps_legacy_window(monkeypatch):
    df = _frame()
    monkeypatch.setattr(av_sweep, "_find_next_target", lambda *a, **k: 106.0)
    out = av_sweep._compute_entry_sl_tp(
        df, 13, "LONG", 97.5, 98.1, 96.9, 2.0, None)
    assert out is not None
    assert out["sl"] < 95.0, out
