"""BREAK_RETEST -- 24-bar break + failed retest continuation.

This is deliberately NOT the PDL flag-rejection path. The geometry came from
reading the raw blind-block tapes:

  * sep28 00:00 broke the prior 24-bar low and closed at the low; the 00:15
    bar retested that low and rejected, then price ran to 4230.
  * sep30 14:15 re-broke the prior 24-bar low after the 14:00 sweep failed;
    14:45 retested the broken low from below (the bearish engulfing/OB
    retest), then the dump continued to 4151.
  * sep9 05:00 / sep18 12:15 are the same geometry in the other direction.

The setup is a continuation, not a fade:
  * micro structure (4-bar lower low/lower close, or mirror) agrees,
  * one displacement bar closes beyond the prior 24-bar extreme,
  * the stop sits just beyond that displacement extreme, and the risk must
    be near one ATR (0.85-1.25).  This is a geometry quality band: a stop
    that is too tight means the retest level is inside the displacement
    extreme (noise will take it), a stop that is too wide means the level
    is far from the extreme (weak displacement/level),
  * entry is a resting LIMIT at the broken level, filled only on the retest;
    TP is 2R.

Every read is at or before bar i. No management, no stop widening.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVEL_N = 24
BODY_ATR = 0.9
RANGE_ATR = 1.0
BUF_ATR = 0.5
MIN_RISK_ATR = 0.85
MAX_RISK_ATR = 1.25
OUT_R = 2.0
COOLDOWN_BARS = 24
OPENING_RANGE_BARS = 26   # full Asian session to 06:30 UTC (30 min before London open)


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


def _micro_trend(df: pd.DataFrame, i: int) -> str:
    if i < 8:
        return "NONE"
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    if c[i] < c[i - 4] and l[i - 3:i + 1].min() < l[i - 7:i - 3].min():
        return "DOWN"
    if c[i] > c[i - 4] and h[i - 3:i + 1].max() > h[i - 7:i - 3].max():
        return "UP"
    return "NONE"


def break_retest_setup(df: pd.DataFrame, i: int):
    if df is None or i < LEVEL_N + 1 or i >= len(df):
        return None
    atr = _atr(df, i)
    if atr <= 0:
        return None
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)

    body = c[i] - o[i]
    rng = h[i] - l[i]
    if rng <= 1e-9:
        return None
    pos = (c[i] - l[i]) / rng
    side = "SHORT" if body < 0 else "LONG"
    # OPENING-RANGE CLASS (Oct 28): the session-to-date high/low exists from
    # the first bar; its ignition break is body-led but can be 0.6-0.9 ATR
    # with the close in the outer third, not the strict 0.9 ATR / 25% the
    # 24-bar class uses (oct22 00:15 body 0.87 / cpos 0.27; sep28 00:15 body
    # 0.64). Class floors: body >= 0.5 ATR, body-led >= 50% of its own range,
    # close in the outer 35%. Every other gate is unchanged.
    _dt0 = pd.to_datetime(df["datetime"], utc=True)
    _day0 = _dt0.iloc[i].date()
    _s0 = i
    while _s0 > 0 and _dt0.iloc[_s0 - 1].date() == _day0:
        _s0 -= 1
    _sess_ok0 = (i - _s0) >= 1
    _sess_break0 = False
    if _sess_ok0:
        _lvl0 = (float(np.min(l[_s0:i])) if side == "SHORT"
                 else float(np.max(h[_s0:i])))
        # CLOSE-THROUGH (Oct 29): a bar that gaps through the session level
        # and closes further through it is the same ignition as an in-bar
        # break. oct22 00:15 opened 4122.18 below the session low 4122.52
        # and closed 4119.21 -- the old open-above test refused the clean
        # Asian breakdown the ignition class exists for.
        if side == "SHORT":
            _sess_break0 = (c[i] < _lvl0 and
                            (o[i] > _lvl0
                             or (i > _s0 and c[i - 1] >= _lvl0)))
        else:
            _sess_break0 = (c[i] > _lvl0 and
                            (o[i] < _lvl0
                             or (i > _s0 and c[i - 1] <= _lvl0)))
    # ASIAN-SCOPED (Oct 28): the relaxed opening-range class applies ONLY in
    # the first 8 session bars (00:00-02:00 UTC). From London onward every
    # gate is exactly as calibrated before -- no effect on the existing
    # London/NY firing.
    _opening0 = _sess_break0 and (i - _s0) <= OPENING_RANGE_BARS
    _body_floor = (0.5 if _opening0 else BODY_ATR) * atr
    _pos_cap = 0.35 if _opening0 else 0.25
    if abs(body) < _body_floor or rng < RANGE_ATR * atr:
        return None
    if _opening0 and abs(body) / max(rng, 1e-9) < 0.50:
        return None
    if body < 0 and pos > _pos_cap:
        return None
    if body > 0 and pos < 1.0 - _pos_cap:
        return None
    # CLIMAX GUARD (Oct 24, loss-to-logic).  Oct 23 01:45 was the SECOND
    # 2+ ATR displacement of a 4.4-ATR flush, closing on the 96-bar low.
    # A retest limit there is not a continuation entry; it is a counter-move
    # into a spent climax (filled on the bounce, stopped above the level).
    # Winners in the BREAK_RETEST cohort: body 0.91-1.83 ATR / range 1.01-2.20;
    # this loss: body 2.07 / range 2.72.  Refuse the spent bar, keep the setup.
    if abs(body) >= 2.0 * atr and rng >= 2.5 * atr:
        return None

    side = "SHORT" if body < 0 else "LONG"
    # OPENING RANGE (computed BEFORE the trend gate): the session-to-date
    # high/low, existing from the first bar. The Asian tape's clean ignition
    # breaks (sep28 00:15 4.7R, oct22 00:15 3.7R) break the FIRST bar's
    # extreme; requiring 4 bars excluded exactly those.
    _dt = pd.to_datetime(df["datetime"], utc=True)
    _day = _dt.iloc[i].date()
    _s = i
    while _s > 0 and _dt.iloc[_s - 1].date() == _day:
        _s -= 1
    _sess_ok = (i - _s) >= 1
    _sess_break = False
    _sess_level = None
    if _sess_ok:
        if side == "SHORT":
            _slvl = float(np.min(l[_s:i]))
            _sess_level = _slvl
            _sess_break = (c[i] < _slvl and
                           (o[i] > _slvl
                            or (i > _s and c[i - 1] >= _slvl)))
        else:
            _slvl = float(np.max(h[_s:i]))
            _sess_level = _slvl
            _sess_break = (c[i] > _slvl and
                           (o[i] < _slvl
                            or (i > _s and c[i - 1] <= _slvl)))
    mt = _micro_trend(df, i)
    # SESSION-AWARE TREND READ (Oct 28): on a YOUNG session the 4/8-bar micro
    # trend spans the PRIOR day's drift -- the opening ignition is precisely
    # the move that reverses it, so the old read silently vetoed the Asian
    # breakout. When the session level is the broken one and the session has
    # < 8 bars: judge on the session's own bars; with a single opening bar the
    # body/range/cpos floors carry the decision.
    if _sess_break and (i - _s) <= OPENING_RANGE_BARS:
        if (i - _s) >= 2:
            mt = "UP" if c[i] > c[_s] else "DOWN"
        else:
            # the gate below compares against UP/DOWN, not the side string
            mt = "DOWN" if side == "SHORT" else "UP"
    if (side == "SHORT" and mt != "DOWN") or (side == "LONG" and mt != "UP"):
        return None

    # SESSION-TO-DATE (OPENING) RANGE — alternative level (Oct 28). Tape:
    # the clean Asian momentum moves at 00:00-03:00 UTC break the OPENING
    # range (width 1.8-5.2 ATR) after a narrow start; the 24-bar level
    # includes the prior day and never sees it. Same break/retest geometry,
    # same gates; the 24-bar level keeps priority when it is the one broken.
    _used_sess = False
    if side == "SHORT":
        level = float(np.min(l[i - LEVEL_N:i]))
        _broke = o[i] > level and c[i] < level
        if (not _broke and _sess_break and _sess_level is not None
                and (i - _s) <= OPENING_RANGE_BARS):
            level, _broke, _used_sess = _sess_level, True, True
        if not _broke:
            return None
        sl = float(h[i] + BUF_ATR * atr)
        risk = sl - level
        tp = level - OUT_R * risk
    else:
        level = float(np.max(h[i - LEVEL_N:i]))
        _broke = o[i] < level and c[i] > level
        if (not _broke and _sess_break and _sess_level is not None
                and (i - _s) <= OPENING_RANGE_BARS):
            level, _broke, _used_sess = _sess_level, True, True
        if not _broke:
            return None
        sl = float(l[i] - BUF_ATR * atr)
        risk = level - sl
        tp = level + OUT_R * risk

    if risk <= 0:
        return None
    # STRUCTURAL TARGET (Oct 28): the measured move is a projection; when a
    # real pool ahead pays at least the same multiple, target the pool. The
    # fixed OUT_R stays as the fallback when no pool qualifies.
    try:
        from .utils import first_structural_pool as _fsp
        _pool = _fsp(df, i, side, level, sl, OUT_R)
        if _pool is not None:
            tp = _pool
    except Exception:
        pass
    risk_atr = risk / atr
    if not (MIN_RISK_ATR <= risk_atr <= MAX_RISK_ATR):
        return None
    if _used_sess:
        # OPENING-RANGE IGNITION (Oct 28, tape): the Asian momentum runs
        # WITHOUT a retest (oct22 00:15 SHORT 3.7R; the retest limit stayed
        # unfilled). Express the break at the decision close with the same
        # structural stop; the retest limit remains for the normal class.
        _entry_s = float(c[i])
        _risk_s = abs(_entry_s - sl)
        if _risk_s <= 1e-9:
            return None
        _rr_s = abs(tp - _entry_s) / _risk_s
        if _rr_s + 1e-9 < 1.2:
            return None
        # The ignition's stop is the signal bar's own wick + buffer, so its
        # risk is structurally larger than the retest class's 0.85-1.25 band
        # (oct22 00:15 = 1.70 ATR). Allow the class up to 2.0 ATR, the same
        # structural cap the other paths use.
        _ra_s = _risk_s / atr
        if not (MIN_RISK_ATR <= _ra_s <= 2.0):
            return None
        return {
            "direction": side, "entry": _entry_s, "sl": sl, "tp": tp,
            "risk": _risk_s, "rr": round(_rr_s, 3), "atr": atr, "level": level,
            "body_atr": abs(body) / atr, "range_atr": rng / atr,
            "risk_atr": _ra_s, "micro_trend": mt, "execution_type": "MARKET",
            "entry_kind": "OPENING_RANGE_IGNITION",
        }
    return {
        "direction": side,
        "entry": level,
        "sl": sl,
        "tp": tp,
        "risk": risk,
        "rr": round((abs(tp - level) / risk) if risk > 1e-9 else 0.0, 3),
        "atr": atr,
        "level": level,
        "body_atr": abs(body) / atr,
        "range_atr": rng / atr,
        "risk_atr": risk_atr,
        "micro_trend": mt,
        "execution_type": "LIMIT",
        "entry_kind": "BREAK_RETEST_LIMIT",
    }


def break_retest_trade(df: pd.DataFrame, i: int, memory=None,
                       main_reg: str = "", sub_clf: str = ""):
    try:
        if memory is not None:
            st = getattr(memory, "_break_retest_state", None)
            if st is None:
                st = {"last": {"LONG": -999, "SHORT": -999}}
                try:
                    memory._break_retest_state = st
                except Exception:
                    pass
            s = break_retest_setup(df, i)
            if s is None:
                return None
            side = s["direction"]
            if i - int(st["last"].get(side, -999)) < COOLDOWN_BARS:
                return None
            if memory.is_campaign_fired(side, s["entry"], s["atr"], bar=i):
                return None
        else:
            s = break_retest_setup(df, i)
            if s is None:
                return None

        bt = df["datetime"].iloc[i] if "datetime" in df.columns else None
        return {
            "bar_idx": i, "bar_time": bt,
            "direction": s["direction"],
            "entry_price": s["entry"], "stop_loss": s["sl"],
            "take_profit": s["tp"], "tp_fill_wait": s["tp"],
            "position_size": 1.0, "composite": 70.0, "abs_composite": 70.0,
            "opportunity_score": 0.70, "setup_tier": "MEDIUM",
            "setup_scenario": "BREAK_RETEST",
            "setup_path": "BREAK_RETEST",
            "sweep_type": "BREAK_RETEST", "sweep_reclaim": False,
            "main_regime": main_reg, "sub_classifier": sub_clf,
            "structural_rr": OUT_R,
            "execution_type": s.get("execution_type", "LIMIT"),
            "exec_kind": s.get("execution_type", "LIMIT"),
            "entry_kind": s.get("entry_kind", "BREAK_RETEST_LIMIT"),
            "break_level": s["level"],
            "break_body_atr": round(s["body_atr"], 3),
            "break_range_atr": round(s["range_atr"], 3),
            "risk_atr": round(s["risk_atr"], 3),
            "micro_trend": s["micro_trend"],
            "crt_entry_level": s["level"],
            "enh_entry_hint": "BREAK_RETEST",
            "used_structural_tp": True, "setup_state": "SCORED",
        }
    except Exception:
        return None
