"""Causal trader read shared by every signal path.

The engine already computes excellent raw features.  This module turns them
into the hierarchy a discretionary trader uses at an M15 close: higher-
timeframe intent, location in the auction, liquidity taken, trigger quality,
available room, and the order expression that fits that evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import utils as U


def _f(row, key, default=0.0):
    try:
        value = float(row.get(key, default))
        return value if np.isfinite(value) else float(default)
    except Exception:
        return float(default)


def _b(row, key):
    try:
        return bool(row.get(key, False))
    except Exception:
        return False


def _clip(value, lo=0.0, hi=1.0):
    return float(np.clip(value, lo, hi))


def _nearest_above(values, price):
    vals = [float(v) for v in values
            if v is not None and np.isfinite(v) and float(v) > price + 1e-9]
    return min(vals) if vals else None


def _nearest_below(values, price):
    vals = [float(v) for v in values
            if v is not None and np.isfinite(v) and float(v) < price - 1e-9]
    return max(vals) if vals else None


def _asian_range(df, i):
    try:
        dt = pd.to_datetime(df["datetime"].iloc[i], utc=True)
        day = dt.normalize()
        start = day
        end = day + pd.Timedelta(hours=7)
        mask = (pd.to_datetime(df["datetime"], utc=True) >= start) & \
               (pd.to_datetime(df["datetime"], utc=True) < end)
        mask.iloc[i + 1:] = False
        if not mask.any():
            return None, None
        return float(df.loc[mask, "high"].max()), \
            float(df.loc[mask, "low"].min())
    except Exception:
        return None, None


def _htf_read(row):
    bias = _clip((_f(row, "dir_bias", 0.0) + 1.0) / 2.0)
    score = 0.0
    score += (_clip((bias - 0.5) * 2.0, -1.0, 1.0)) * 0.35
    score += _f(row, "sp_b4h", 0.0) * 0.25
    score += _f(row, "sp_b1h", 0.0) * 0.20
    mode = str(row.get("mkt_mode", "") or "").upper()
    if mode == "TREND_UP":
        score += 0.20
    elif mode == "TREND_DOWN":
        score -= 0.20
    score += np.clip(_f(row, "mtf_4h_lr_slope_z", 0.0) / 4.0, -0.15, 0.15)
    score += np.clip(_f(row, "mtf_1h_lr_slope_z", 0.0) / 5.0, -0.10, 0.10)
    score = float(np.clip(score, -1.0, 1.0))
    if score > 0.12:
        direction = "LONG"
    elif score < -0.12:
        direction = "SHORT"
    else:
        direction = "NEUTRAL"
    return direction, abs(score), score


def read_market(df: pd.DataFrame, i: int, direction: str,
                main_reg: str = "", sub_clf: str = "",
                entry: float | None = None,
                stop: float | None = None,
                target: float | None = None) -> dict:
    if df is None or i < 0 or i >= len(df):
        return {"available": False, "quality": 0.0, "warnings": ["no_bar"],
                "scenario": "UNKNOWN", "preferred_order": "MARKET",
                "hard_contradiction": False}
    try:
        row = df.iloc[i]
        close = _f(row, "close", 0.0)
        atr = _f(row, "atr", 0.0)
        if atr <= 0:
            atr = max(abs(close) * 1e-4, 1.0)
        entry = float(entry) if entry is not None and np.isfinite(entry) else close
        risk = abs(entry - float(stop)) if stop is not None and np.isfinite(stop) else atr
        if risk <= 1e-9:
            risk = atr

        h4_dir, h4_strength, h4_score = _htf_read(row)
        h4_regime = str(row.get("mtf_4h_main_regime", "") or "")
        h1_regime = str(row.get("mtf_1h_main_regime", "") or "")
        regime = str(main_reg or row.get("main_regime", "") or "")
        sub = str(sub_clf or row.get("sub_classifier", "") or "")

        look = 96
        lo96 = float(df["low"].iloc[max(0, i - look + 1):i + 1].min())
        hi96 = float(df["high"].iloc[max(0, i - look + 1):i + 1].max())
        rng96 = max(hi96 - lo96, 1e-9)
        range_pos = _clip((close - lo96) / rng96)
        premium = _clip((range_pos - 0.5) * 2.0)
        discount = _clip((0.5 - range_pos) * 2.0)

        pdh = _f(row, "pdh", np.nan)
        pdl = _f(row, "pdl", np.nan)
        session_high = _f(row, "session_high", np.nan)
        session_low = _f(row, "session_low", np.nan)
        strong_high = _f(row, "strong_high", np.nan)
        strong_low = _f(row, "strong_low", np.nan)
        last_swing_high = _f(row, "last_swing_high", np.nan)
        last_swing_low = _f(row, "last_swing_low", np.nan)
        asian_high, asian_low = _asian_range(df, i)

        bos_bull = _f(row, "bos_bull", 0.0) > 0.5
        bos_bear = _f(row, "bos_bear", 0.0) > 0.5
        mss = abs(_f(row, "mss", 0.0)) > 0.5
        liq_bull = _b(row, "liq_grab_bull") or _f(row, "m5_ssl_sweep", 0.0) > 0.5
        liq_bear = _b(row, "liq_grab_bear") or _f(row, "m5_bsl_sweep", 0.0) > 0.5
        sweep_for = liq_bull if direction == "LONG" else liq_bear
        sweep_against = liq_bear if direction == "LONG" else liq_bull

        body_atr = _f(row, "body_atr", 0.0)
        close_pos = _f(row, "close_pos", 0.5)
        disp_pct = _f(row, "disp_pct", 0.5)
        momentum_fade = _f(row, "momentum_fade_score", 0.0)
        m5_align = _f(row, "mtf_5m_bos_bull" if direction == "LONG"
                      else "mtf_5m_bos_bear", 0.0)
        trigger_align = ((direction == "LONG" and (bos_bull or close_pos >= 0.60))
                         or (direction == "SHORT" and (bos_bear or close_pos <= 0.40)))

        origin_lo = float(df["low"].iloc[max(0, i - 11):i + 1].min())
        origin_hi = float(df["high"].iloc[max(0, i - 11):i + 1].max())
        extension = ((entry - origin_lo) if direction == "LONG"
                     else (origin_hi - entry)) / atr
        extension = max(0.0, extension)

        # A level within a quarter-ATR of the entry is the price the trade is
        # already standing on (usually the low it is breaking, or the high it
        # is reclaiming), not a barrier in front of the move.  Including it made
        # every momentum break report "thin room" against the trigger level
        # itself (Sep 22 07:30 FLAG: first_obstacle 4309.12 only 0.07R below a
        # 4310.02 short), and made a real support 0.6 ATR ahead look identical.
        _min_obstacle = 0.25 * atr
        if direction == "LONG":
            obstacle_candidates = [c for c in (strong_high, pdh, session_high,
                                   last_swing_high, asian_high, hi96)
                                   if c is not None and np.isfinite(c)
                                   and (float(c) - entry) >= _min_obstacle]
            obstacle = _nearest_above(obstacle_candidates, entry)
            location_better = discount >= 0.25
        else:
            obstacle_candidates = [c for c in (strong_low, pdl, session_low,
                                   last_swing_low, asian_low, lo96)
                                   if c is not None and np.isfinite(c)
                                   and (entry - float(c)) >= _min_obstacle]
            obstacle = _nearest_below(obstacle_candidates, entry)
            location_better = premium >= 0.25
        room = abs((obstacle or entry) - entry)
        room_r = room / risk if risk > 1e-9 else 0.0

        htf_aligned = h4_dir == direction
        htf_against = h4_dir in ("LONG", "SHORT") and h4_dir != direction
        reversal_evidence = sweep_for or mss or (
            bos_bull if direction == "LONG" else bos_bear)
        at_range_edge = (range_pos <= 0.25 if direction == "LONG"
                         else range_pos >= 0.75)
        mid_range = 0.35 <= range_pos <= 0.65

        if mss or regime == "TRANSITIONAL":
            scenario = "TRANSITION"
        elif htf_aligned and trigger_align and location_better:
            scenario = "TREND_PULLBACK_CONTINUATION"
        elif htf_aligned and (bos_bull if direction == "LONG" else bos_bear) \
                and extension <= 1.8:
            scenario = "BREAKOUT_RETEST"
        elif htf_against and at_range_edge and sweep_for:
            scenario = "RANGE_REVERSAL"
        elif mid_range:
            scenario = "RANGE_ROTATION"
        elif htf_against:
            scenario = "COUNTERTREND_FADE"
        else:
            scenario = "TRANSITION"

        quality = 0.45
        quality += 0.16 if htf_aligned else 0.0
        quality += 0.09 if trigger_align else 0.0
        quality += 0.08 if location_better else 0.0
        quality += 0.07 if sweep_for else 0.0
        quality += 0.05 if body_atr >= 0.35 and close_pos not in (0.5,) else 0.0
        quality -= 0.14 if htf_against else 0.0
        quality -= 0.08 if mid_range else 0.0
        quality -= 0.12 if extension > 2.0 else 0.0
        quality -= 0.06 if momentum_fade >= 0.75 and not trigger_align else 0.0
        quality = _clip(quality, 0.05, 0.95)

        hard_contradiction = bool(
            htf_against and h4_strength >= 0.50 and not reversal_evidence
            and not at_range_edge and not trigger_align)
        # Two different conflicts: the target sits past the first level at all,
        # and it sits past it with less than one R of room to get there.  The
        # old code collapsed both into `no_room`, so a 1.5R target through a
        # level was reported as clean.  Keep `no_room` for the tight case and
        # expose the broader conflict separately; the execution layer can then
        # see the level without being forced into a veto.
        target_through = bool(
            target is not None and np.isfinite(target)
            and obstacle is not None
            and ((direction == "LONG" and target > obstacle)
                 or (direction == "SHORT" and target < obstacle)))
        no_room = bool(target_through and room_r < 1.0)
        late_chase = bool(extension > 2.2 and trigger_align is False)
        if extension > 1.5:
            preferred_order = "LIMIT"
        elif at_range_edge and sweep_for:
            preferred_order = "MARKET"
        elif (bos_bull if direction == "LONG" else bos_bear) and extension <= 1.2:
            preferred_order = "MARKET"
        else:
            preferred_order = "LIMIT" if extension > 1.0 else "MARKET"

        warnings = []
        if htf_against:
            warnings.append("against_h4")
        if mid_range:
            warnings.append("mid_range")
        if extension > 2.0:
            warnings.append("extended")
        if momentum_fade >= 0.75:
            warnings.append("momentum_fade")
        if obstacle is not None and room_r < 1.2:
            warnings.append("tight_room")
        if target_through:
            warnings.append("target_through_obstacle")
        if hard_contradiction:
            warnings.append("hard_contradiction")
        if late_chase:
            warnings.append("late_chase")

        return {
            "available": True,
            "direction": direction,
            "h4_direction": h4_dir,
            "h4_strength": round(float(h4_strength), 3),
            "h4_score": round(float(h4_score), 3),
            "h4_regime": h4_regime,
            "h1_regime": h1_regime,
            "regime": regime,
            "sub_classifier": sub,
            "scenario": scenario,
            "quality": round(float(quality), 3),
            "entry": round(float(entry), 2),
            "stop": round(float(stop), 2) if stop is not None else None,
            "target": round(float(target), 2) if target is not None else None,
            "range_high": round(hi96, 2),
            "range_low": round(lo96, 2),
            "range_position": round(range_pos, 3),
            "premium": round(premium, 3),
            "discount": round(discount, 3),
            "location_better": bool(location_better),
            "at_range_edge": bool(at_range_edge),
            "mid_range": bool(mid_range),
            "first_obstacle": round(float(obstacle), 2) if obstacle else None,
            "room_r": round(float(room_r), 3),
            "extension_atr": round(float(extension), 3),
            "sweep_for": bool(sweep_for),
            "sweep_against": bool(sweep_against),
            "trigger_align": bool(trigger_align),
            "m5_aligned": m5_align > 0.5,
            "asian_high": round(asian_high, 2) if asian_high else None,
            "asian_low": round(asian_low, 2) if asian_low else None,
            "session_label": str(row.get("session_label", "") or ""),
            "preferred_order": preferred_order,
            "hard_contradiction": hard_contradiction,
            "no_room": no_room,
            "target_through_level": target_through,
            "late_chase": late_chase,
            "warnings": warnings,
        }
    except Exception as exc:
        return {"available": False, "quality": 0.0,
                "scenario": "UNKNOWN", "preferred_order": "MARKET",
                "hard_contradiction": False, "warnings": [type(exc).__name__]}


def annotate_trade(trade: dict, read: dict) -> None:
    if not isinstance(trade, dict):
        return
    trade["trader_read"] = read
    trade["analysis_scenario"] = read.get("scenario", "UNKNOWN")
    trade["analysis_quality"] = read.get("quality", 0.0)
    trade["analysis_warnings"] = list(read.get("warnings", []))
    trade["preferred_order"] = read.get("preferred_order", "")
    trade["first_obstacle"] = read.get("first_obstacle")
    trade["room_r"] = read.get("room_r")
    trade["no_room"] = read.get("no_room")
    trade["target_through_level"] = read.get("target_through_level")
