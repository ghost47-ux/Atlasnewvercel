"""FLAG REJECT — lower-high / higher-low rejection after an external break.

Research derivation (bounce-flat map, Oct 22): the lowest-trade day sep28
opened with a prior-day-low break at 00:30 and then sat blind while the
market printed 4210 -> 4139.  The old CPOUT 5R bounce script caught the
04:30 lower high as a 7.2R short; the engine had no path for it.  This path
is that trade, expressed causally.

The setup is a continuation, not a fade:
  * the 24/24-bar envelope trend is DOWN (or UP),
  * price has closed beyond the prior-day low (high) by >= 0.25 ATR,
  * a 6-bar flag is tight (<= 1.5 ATR) and its high (low) sits below
    (above) the impulse extreme that preceded it,
  * the last bar is a confirmed pivot high (low) and closes back through
    it by >= 0.2 ATR in the trend direction,
  * entry is that close, stop is the pivot extreme +/- 0.5 ATR, target 4R.

Past-only: every bar referenced is <= i, and the pivot at i-1 is confirmed
by the close of i.  Signal generator only; no management.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FLAG_N = 6
TREND_WIN = 24
BUF_ATR = 0.5
REJECT_ATR = 0.2
BREAK_ATR = 0.25
FLAG_MAX_ATR = 1.5
MIN_RISK_ATR = 0.8
MAX_RISK_ATR = 2.5
OUT_R = 4.0
COOLDOWN_BARS = 24


def _atr(df: pd.DataFrame, i: int, n: int = 14) -> float:
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    a, b = max(0, i - n), i
    if b <= a:
        return 0.0
    tr = np.maximum(h[a + 1:b + 1] - l[a + 1:b + 1],
                    np.maximum(np.abs(h[a + 1:b + 1] - c[a:b]),
                               np.abs(l[a + 1:b + 1] - c[a:b])))
    v = float(np.mean(tr)) if len(tr) else 0.0
    return v if np.isfinite(v) and v > 0 else 0.0


def envelope_trend(df: pd.DataFrame, i: int, atr: float) -> str:
    if i < 2 * TREND_WIN or atr <= 0:
        return "NONE"
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    hi_a = float(np.max(h[i - TREND_WIN + 1:i + 1]))
    lo_a = float(np.min(l[i - TREND_WIN + 1:i + 1]))
    hi_b = float(np.max(h[i - 2 * TREND_WIN + 1:i - TREND_WIN + 1]))
    lo_b = float(np.min(l[i - 2 * TREND_WIN + 1:i - TREND_WIN + 1]))
    sep = 0.15 * atr
    if hi_a - hi_b > sep and lo_a - lo_b > sep:
        return "UP"
    if hi_b - hi_a > sep and lo_b - lo_a > sep:
        return "DOWN"
    return "NONE"


def _prior_day_levels(df: pd.DataFrame, i: int):
    """High/low of the last COMPLETED session before bar i.

    A fixed `day - 1` misses Mondays (the previous calendar day is Sunday
    with no futures session) and any holiday.  The prior reference is the
    most recent date that actually printed bars before the current day.
    """
    dt = pd.to_datetime(df["datetime"], utc=True)
    day = pd.Timestamp(dt.iloc[i]).normalize()
    prior_dates = sorted(set(dt[dt < day].dt.date))
    if not prior_dates:
        return None
    prev_date = prior_dates[-1]
    m = dt.dt.date == prev_date
    if not bool(m.any()):
        return None
    return float(df.loc[m, "high"].max()), float(df.loc[m, "low"].min())


def flag_reject_setup(df: pd.DataFrame, i: int):
    if df is None or i < 2 * TREND_WIN + 1 or i >= len(df):
        return None
    atr = _atr(df, i)
    if atr <= 0:
        return None
    trend = envelope_trend(df, i, atr)
    if trend not in ("UP", "DOWN"):
        return None
    levels = _prior_day_levels(df, i)
    if levels is None:
        return None
    pdh, pdl = levels
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    side = "SHORT" if trend == "DOWN" else "LONG"

    if side == "SHORT":
        if c[i] > pdl - BREAK_ATR * atr:
            return None
        if not (h[i - 1] >= h[i - 2] and h[i - 1] >= h[i]):
            return None
        pivot = float(h[i - 1])
        flag = h[i - FLAG_N:i]
        flag_l = l[i - FLAG_N:i]
        prior = h[max(0, i - 2 * FLAG_N):i - FLAG_N]
        if not len(flag) or not len(prior):
            return None
        if float(np.max(flag)) - float(np.min(flag_l)) > FLAG_MAX_ATR * atr:
            return None
        if float(np.max(prior)) - float(np.max(flag)) < REJECT_ATR * atr:
            return None
        if not (c[i] < pivot - REJECT_ATR * atr and c[i] < o[i]):
            return None
        entry = float(c[i])
        _rng_i = max(float(h[i]) - float(l[i]), 1e-9)
        _cpos_i = (float(c[i]) - float(l[i])) / _rng_i
        # A rejection bar that closes on its own low is already the
        # breakdown: the invalidation is THIS bar's high, not the older
        # pivot high.  Waiting for a retrace to the pivot gives the market
        # time to reclaim the whole flag (Sep 22 07:30: quote 7.8 pts above
        # a close-at-low bar filled into the reversal and stopped).
        _mom_close = _cpos_i <= 0.30
        sl = (float(h[i]) + 0.20 * atr) if _mom_close else (pivot + BUF_ATR * atr)
        risk = sl - entry
        tp = entry - OUT_R * risk
    else:
        if c[i] < pdh + BREAK_ATR * atr:
            return None
        if not (l[i - 1] <= l[i - 2] and l[i - 1] <= l[i]):
            return None
        pivot = float(l[i - 1])
        flag = h[i - FLAG_N:i]
        flag_l = l[i - FLAG_N:i]
        prior = l[max(0, i - 2 * FLAG_N):i - FLAG_N]
        if not len(flag) or not len(prior):
            return None
        if float(np.max(flag)) - float(np.min(flag_l)) > FLAG_MAX_ATR * atr:
            return None
        if float(np.min(flag_l)) - float(np.min(prior)) < REJECT_ATR * atr:
            return None
        if not (c[i] > pivot + REJECT_ATR * atr and c[i] > o[i]):
            return None
        entry = float(c[i])
        _rng_i = max(float(h[i]) - float(l[i]), 1e-9)
        _cpos_i = (float(c[i]) - float(l[i])) / _rng_i
        _mom_close = _cpos_i >= 0.70
        sl = (float(l[i]) - 0.20 * atr) if _mom_close else (pivot - BUF_ATR * atr)
        risk = entry - sl
        tp = entry + OUT_R * risk

    if risk <= 0:
        return None
    # STRUCTURAL TARGET (Oct 28): when a real pool ahead pays at least the
    # 4R measured move, target the pool; otherwise keep the measured move.
    try:
        from .utils import first_structural_pool as _fsp
        # A momentum close has already left the level: take the first real
        # pool that pays at least 1.5R instead of a 4R measured move through
        # it.  A retrace entry keeps the wider 4R structural objective.
        _pool = _fsp(df, i, side, entry, sl, 1.5 if _mom_close else OUT_R)
        if _pool is not None:
            tp = _pool
    except Exception:
        pass
    if not (MIN_RISK_ATR * atr <= risk <= MAX_RISK_ATR * atr):
        return None
    _rr = abs(tp - entry) / risk if risk > 1e-9 else 0.0
    return {
        "direction": side,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "risk": risk,
        "rr": round(float(_rr), 3),
        "atr": atr,
        "pivot": pivot,
        "flag_atr": (float(np.max(flag)) - float(np.min(flag_l))) / atr,
        "risk_atr": risk / atr,
        "trend": trend,
        "pdh": pdh,
        "pdl": pdl,
        "entry_kind": "MOMENTUM_CLOSE" if _mom_close else "FLAG_RETRACE",
        "geometry_locked": bool(_mom_close),
    }


def flag_reject_trade(df: pd.DataFrame, i: int, memory=None,
                      main_reg: str = "", sub_clf: str = ""):
    try:
        if memory is not None:
            st = getattr(memory, "_flag_reject_state", None)
            if st is None:
                st = {"last": {"LONG": -999, "SHORT": -999}}
                try:
                    memory._flag_reject_state = st
                except Exception:
                    pass
            s = flag_reject_setup(df, i)
            if s is None:
                return None
            side = s["direction"]
            if i - int(st["last"].get(side, -999)) < COOLDOWN_BARS:
                return None
            if memory.is_campaign_fired(side, s["entry"], s["atr"], bar=i):
                return None
            st["last"][side] = i
        else:
            s = flag_reject_setup(df, i)
            if s is None:
                return None

        bt = df["datetime"].iloc[i] if "datetime" in df.columns else None
        return {
            "bar_idx": i, "bar_time": bt,
            "direction": s["direction"],
            "entry_price": s["entry"], "stop_loss": s["sl"],
            "take_profit": s["tp"], "tp_fill_wait": s["tp"],
            "position_size": 1.0, "composite": 72.0, "abs_composite": 72.0,
            "opportunity_score": 0.72, "setup_tier": "MEDIUM",
            "setup_scenario": "FLAG_REJECT",
            "setup_path": "FLAG_REJECT",
            "sweep_type": "FLAG_REJECT", "sweep_reclaim": False,
            "main_regime": main_reg, "sub_classifier": sub_clf,
            "structural_rr": s["rr"],
            "flag_pivot": s["pivot"],
            "flag_atr": round(s["flag_atr"], 3),
            "risk_atr": round(s["risk_atr"], 3),
            "flag_trend": s["trend"],
            "crt_entry_level": s["entry"],
            "enh_entry_hint": "FLAG_REJECT",
            "entry_kind": s["entry_kind"],
            "geometry_locked": True,
            "execution_type": "MARKET",
            "exec_kind": "MARKET",
            "used_structural_tp": True, "setup_state": "SCORED",
        }
    except Exception:
        return None
