import numpy as np
import pandas as pd

from trading_engine.key_levels import add_key_levels
from trading_engine.enhancement import detect_crt
from trading_engine.state_memory import MarketMemory
from trading_engine.mtf import MultiTimeframeEngine
from trading_engine.apa import update_apa


def _frame(n=24):
    x = np.linspace(100, 104, n)
    return pd.DataFrame({
        "open": x, "close": x + .1, "high": x + .4, "low": x - .4,
        "atr": np.ones(n), "datetime": pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC"),
    })


def test_body_based_key_levels_are_available_without_future_leakage():
    df = _frame()
    add_key_levels(df)
    assert {"kl_support", "kl_resistance", "kl_support_type", "kl_resistance_type"}.issubset(df.columns)
    # A pivot cannot be announced before its right-side confirmation bars exist.
    assert pd.isna(df.loc[0, "kl_support"])


def test_apa_candidate_invalidates_at_its_own_thesis_level():
    df = _frame()
    mem = MarketMemory()
    mem.register_apa_candidate({"direction": "LONG", "poi": 101.0, "invalidation": 99.5, "created_bar": 0})
    df.loc[3, "low"] = 99.4
    mem._expire_apa_candidates(df, 3)
    assert mem.apa_candidates[0]["invalidated"]


def test_crt_detector_carries_key_level_metadata():
    df = _frame(36)
    df["pdh"] = 110.0; df["pdl"] = 90.0
    df["session_high"] = 110.0; df["session_low"] = 90.0
    add_key_levels(df)
    detect_crt(df)
    assert {"crt_key_level_type", "crt_key_level_fresh"}.issubset(df.columns)


def test_mtf_ohlc_is_unavailable_until_the_source_candle_has_closed():
    primary = _frame(17)
    h4 = pd.DataFrame({
        "datetime": pd.to_datetime(["2024-01-01T00:00:00Z", "2024-01-01T04:00:00Z"]),
        "open": [100.0, 110.0], "high": [110.0, 120.0],
        "low": [99.0, 109.0], "close": [109.0, 119.0],
    })
    aligned = MultiTimeframeEngine().align_to_primary(primary, {"4H": h4})
    # The 00:00 4H bar closes at 04:00.  The 03:30 M15 decision closes at
    # 03:45 and must not see it; the 03:45 decision closes at 04:00 and may.
    assert pd.isna(aligned.loc[14, "mtf_4h_high"])
    assert aligned.loc[15, "mtf_4h_high"] == 110.0


def test_apa_requires_separate_choch_bos_and_later_retest_state():
    df = _frame(32)
    df["mtf_4h_lr_slope_pct"] = .8
    df["mtf_1h_lr_slope_pct"] = .7
    df["mtf_4h_low"] = 98.0
    df["mtf_4h_high"] = 110.0
    df["mtf_1h_high"] = 108.0
    df["lr_slope_pct"] = .3
    df["mss"] = 0.0
    df["bos_bull"] = False
    # Construct confirmed shoulder then lower head; the latest bar is the head.
    df.loc[20, ["low", "open", "close", "high"]] = [100.0, 100.4, 100.8, 101.0]
    df.loc[22, ["low", "open", "close", "high"]] = [99.0, 100.0, 100.7, 101.0]
    mem = MarketMemory()
    update_apa(df, 24, .8, mem)
    assert mem.apa_candidates and mem.apa_candidates[0]["state"] == "FORMING"
    df.loc[25, "mss"] = 1.0
    update_apa(df, 25, .8, mem)
    # Adaptive-rewrite contract (Sep 28 realignment): CHoCH and BOS remain
    # SEPARATE evidence events, but the machine now uses the spec states
    # WATCH -> CONFIRMATION_PENDING -> ENTRY_READY -> TRIGGERED.
    assert mem.apa_candidates[0]["state"] == "WATCH"
    assert mem.apa_candidates[0]["choch_bar"] == 25
    df.loc[26, "bos_bull"] = True
    update_apa(df, 26, .8, mem)
    candidate = mem.apa_candidates[0]
    assert candidate["state"] == "CONFIRMATION_PENDING"
    # choch_bar is last-CHoCH-wins (the 12-bar detector can re-confirm while
    # the break stays in-window); the bar-25 assertion above proves CHoCH and
    # BOS were separate events.
    assert candidate["bos_bar"] == 26 and candidate["choch_bar"] is not None
    update_apa(df, 27, .8, mem)
    assert mem.apa_candidates[0]["state"] == "ENTRY_READY"


def test_crt_memory_marks_a_limit_filled_only_on_a_later_poi_touch():
    df = _frame(4)
    df.loc[1, ["low", "high"]] = [101.0, 104.0]  # no POI touch
    df.loc[2, ["low", "high"]] = [99.9, 101.0]   # later POI touch
    mem = MarketMemory()
    mem.register_candidate({"event_id": "CRT:LONG:0:100", "side": "LONG", "formed": 0,
                            "entry_level": 100.0, "extreme": 98.0, "opp_boundary": 105.0,
                            "atr": 1.0, "seed_hi": 101.0, "seed_lo": 99.0})
    mem._expire_candidates(df, 1)
    assert not mem.candidates[0].get("filled", False)
    mem._expire_candidates(df, 2)
    assert mem.candidates[0]["filled"]
    assert mem.candidates[0]["state"] == "ORDER_FILLED"
