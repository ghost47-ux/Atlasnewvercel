import pandas as pd

from trading_engine.opportunity import _take_missed_retest_at_market


def _df(close: float) -> pd.DataFrame:
    n = 30
    return pd.DataFrame({
        "open": [close] * n, "high": [close + 1] * n,
        "low": [close - 1] * n, "close": [close] * n,
        "atr": [2.0] * n})


def _short(**kw):
    t = dict(direction="SHORT", entry_price=100.0, stop_loss=101.0,
             take_profit=94.0, execution_type="LIMIT",
             main_regime="TRENDING_DOWN", sub_classifier="TRENDING")
    t.update(kw)
    return t


def test_trend_limit_that_ran_away_fills_at_market_when_rr_still_pays():
    t = _short()
    assert _take_missed_retest_at_market(t, _df(98.0), 29, 2.0)
    assert t["entry_price"] == 98.0
    assert t["execution_type"] == "MARKET"
    assert t["entry_kind"] == "MISSED_RETEST_MARKET"


def test_rotation_does_not_chase():
    t = _short(main_regime="RANGING", sub_classifier="BALANCED_ROTATION")
    assert not _take_missed_retest_at_market(t, _df(98.0), 29, 2.0)
    assert t["execution_type"] == "LIMIT"


def test_market_fill_that_no_longer_pays_is_refused():
    t = _short(take_profit=97.0)
    assert not _take_missed_retest_at_market(t, _df(98.0), 29, 2.0)


def test_limit_still_near_the_tape_is_not_converted():
    t = _short()
    assert not _take_missed_retest_at_market(t, _df(99.7), 29, 2.0)


def test_countertrend_limit_is_not_chased():
    t = _short(main_regime="TRENDING_UP", sub_classifier="ACCELERATING")
    assert not _take_missed_retest_at_market(t, _df(98.0), 29, 2.0)


def test_long_mirror_converts():
    t = dict(direction="LONG", entry_price=100.0, stop_loss=99.0,
             take_profit=106.0, execution_type="LIMIT",
             main_regime="TRENDING_UP", sub_classifier="ACCELERATING")
    assert _take_missed_retest_at_market(t, _df(102.0), 29, 2.0)
    assert t["entry_price"] == 102.0
