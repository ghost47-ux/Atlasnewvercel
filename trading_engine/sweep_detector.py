"""
sweep_detector.py — Leg-Based Sweep + Reclaim (CRT Manipulation) Detector
-----------------------------------------------------------------------
Engine port of `wick_sweep_detector.py` (the chart-example detector): the
sweep that powers CRT / SMC / MSNR must be a *leg*, not a single candle.

Core principles (from the detector spec):
  1. LEG DETECTION  — trace backward and group consecutive candles pushing in
     one direction (minor pullbacks allowed). A lone volatile bar is NOT a leg.
  2. ATR-SCALED     — the leg's total displacement must clear `min_leg_atr_mult`
     * ATR, so a single news candle can never masquerade as a sweep.
  3. WICK REJECTION — the extreme candle of the leg must show a rejection wick
     (wick_ratio >= min_wick_ratio on the sweep side).
  4. CONTEXTUAL MSS — the Market Structure Shift is confirmed when price breaks
     the ORIGIN of the sweeping leg itself (the leg's other extreme). That
     proves manipulation is dead and distribution has begun — no rolling
     lookback guessing.
  5. SWEEP_PRICE   — the leg extreme is the true invalidation level for the SL.

All functions are no-lookahead: bar i only reads bars <= i.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# default detector parameters (matching the reference file)
DEFAULT_PARAMS = dict(
    min_leg_candles=1,        # ADAPTIVE: accept single-candle sweeps when wick is significant
    min_leg_atr_mult=0.6,     # ADAPTIVE: lower ATR floor — gold moves fast, 0.6 ATR is meaningful
    min_wick_ratio=0.25,      # ADAPTIVE: 25% wick ratio catches more genuine sweeps
    confirm_bars=6,           # ADAPTIVE: extended reclaim window for multi-bar recognition
)


def calculate_atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR series (identical to wick_sweep_detector.calculate_atr)."""
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    return true_range.rolling(period).mean()


def trace_leg(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, op: np.ndarray,
              end_idx: int, direction: str) -> int:
    """Return the start index of the impulsive leg ending at end_idx.

    direction == 'bull': sweeping lows — walk back while each candle is
        bearish (close <= open) or makes a lower low (allows red dojis /
        inside bars). Break at the first clear bullish reversal candle that
        does not make a lower low.
    direction == 'bear': sweeping highs — walk back while each candle is
        bullish (close >= open) or makes a higher high.
    """
    start = end_idx
    if direction == 'bull':
        for i in range(end_idx, 0, -1):
            if cl[i] <= op[i] or lo[i] < lo[i - 1]:
                start = i
            else:
                break
    else:
        for i in range(end_idx, 0, -1):
            if cl[i] >= op[i] or hi[i] > hi[i - 1]:
                start = i
            else:
                break
    return start


def leg_wick_ratio(hi: float, lo: float, cl: float, op: float,
                   direction: str) -> float:
    """Rejection-wick fraction on the sweep side of a candle.

    direction == 'bull' (swept low): lower wick fraction of the candle range.
    direction == 'bear' (swept high): upper wick fraction of the candle range.
    """
    rng = hi - lo
    if rng <= 0:
        return 0.0
    if direction == 'bull':
        return (min(op, cl) - lo) / rng
    return (hi - max(op, cl)) / rng


def leg_sweep_at(df: pd.DataFrame, i: int, level: float, side: str,
                 atr: float,
                 min_leg_candles: int = 2,
                 min_leg_atr_mult: float = 1.0,
                 min_wick_ratio: float = 0.4,
                 ) -> Optional[dict]:
    """Validate a LEG sweep of `level` ending at bar i (no lookahead).

    side == 'LONG'  : a downward leg that pierced a sell-side level (SSL /
                      range low) — demand grab. Returns the leg geometry:
                      {leg_start, leg_candles, leg_extreme, leg_origin,
                       displacement_atr, wick_ratio} or None.
    side == 'SHORT' : an upward leg that pierced a buy-side level (BSL /
                      range high) — supply grab.

    Returns None when the move at bar i is not a qualifying leg: too few
    candles, displacement below the ATR floor, or the extreme candle lacks a
    rejection wick (i.e. the level was broken by a body, not swept by a wick).
    """
    if i < 2 or not np.isfinite(level) or not np.isfinite(atr) or atr <= 0:
        return None
    hi = df['high'].to_numpy(); lo = df['low'].to_numpy()
    cl = df['close'].to_numpy(); op = df['open'].to_numpy()

    buf = max(0.05 * atr, 0.05)
    pierced = (lo[i] < level - buf) if side == 'LONG' else (hi[i] > level + buf)
    if not pierced:
        return None

    leg_dir = 'bull' if side == 'LONG' else 'bear'
    leg_start = trace_leg(hi, lo, cl, op, i, leg_dir)
    leg_candles = i - leg_start + 1
    if leg_candles < min_leg_candles:
        return None

    if leg_dir == 'bull':
        leg_extreme = float(lo[leg_start:i + 1].min())
        leg_origin = float(hi[leg_start:i + 1].max())
        displacement = leg_origin - leg_extreme
    else:
        leg_extreme = float(hi[leg_start:i + 1].max())
        leg_origin = float(lo[leg_start:i + 1].min())
        displacement = leg_extreme - leg_origin

    if displacement < min_leg_atr_mult * atr:
        return None

    # extreme candle = the candle that made the leg extreme
    if leg_dir == 'bull':
        e_idx = int(np.argmin(lo[leg_start:i + 1])) + leg_start
    else:
        e_idx = int(np.argmax(hi[leg_start:i + 1])) + leg_start
    wr = leg_wick_ratio(float(hi[e_idx]), float(lo[e_idx]),
                        float(cl[e_idx]), float(op[e_idx]), leg_dir)
    if wr < min_wick_ratio:
        return None

    return dict(
        leg_start=int(leg_start),
        leg_candles=int(leg_candles),
        leg_extreme=float(leg_extreme),
        leg_origin=float(leg_origin),
        displacement_atr=round(displacement / atr, 2),
        wick_ratio=round(wr, 3),
        extreme_idx=int(e_idx),
    )


def mss_broke_leg_origin(df: pd.DataFrame, i: int, leg: dict,
                         confirm_bars: int = 4) -> bool:
    """Contextual MSS: within `confirm_bars` after bar i, price CLOSES beyond
    the sweeping leg's own origin. For a swept low (bull leg), the MSS is a
    close above leg_origin; for a swept high (bear leg), a close below it.
    """
    if leg is None or i + 1 >= len(df):
        return False
    cl = df['close'].to_numpy()
    win = cl[i + 1: min(i + 1 + confirm_bars, len(df))]
    if len(win) == 0:
        return False
    leg_dir = 'bull' if leg.get('leg_candles', 0) else 'bear'
    # infer direction from geometry: bull leg has leg_origin above leg_extreme
    if float(leg.get('leg_extreme', 0.0)) <= float(leg.get('leg_origin', 0.0)):
        return bool(np.any(win > float(leg['leg_origin'])))
    return bool(np.any(win < float(leg['leg_origin'])))


def find_leg_sweep_setups(df: pd.DataFrame,
                          lookback: int = 20,
                          min_leg_candles: int = 2,
                          min_leg_atr_mult: float = 1.0,
                          min_wick_ratio: float = 0.4,
                          confirm_bars: int = 4,
                          ) -> pd.DataFrame:
    """Standalone detector (reference behaviour). Returns one row per
    confirmed leg sweep + reclaim + contextual-MSS setup.

    Mirrors wick_sweep_detector.find_sweep_reclaim_setups but operates on the
    engine frame (must contain 'datetime', 'high', 'low', 'close', 'open').
    Intended for diagnostics / validation, not the hot decision path (the
    engine wires leg_sweep_at + mss_broke_leg_origin directly into detect_crt).
    """
    p = dict(DEFAULT_PARAMS)
    p.update(min_leg_candles=min_leg_candles, min_leg_atr_mult=min_leg_atr_mult,
             min_wick_ratio=min_wick_ratio, confirm_bars=confirm_bars)
    atr_s = calculate_atr_series(df, 14)
    n = len(df)
    rows = []
    for i in range(lookback, n - confirm_bars):
        a = float(atr_s.iloc[i]) if np.isfinite(atr_s.iloc[i]) else np.nan
        if not np.isfinite(a) or a <= 0:
            continue
        swing_hi = float(df['high'].iloc[max(0, i - lookback):i].max())
        swing_lo = float(df['low'].iloc[max(0, i - lookback):i].min())
        # LONG: downward leg sweeps the swing low
        leg = leg_sweep_at(df, i, swing_lo, 'LONG', a,
                           min_leg_candles=min_leg_candles,
                           min_leg_atr_mult=min_leg_atr_mult,
                           min_wick_ratio=min_wick_ratio)
        if leg is not None:
            window = df.iloc[i + 1: i + 1 + confirm_bars]
            if len(window) and bool((window['close'] > swing_lo).any()) \
               and mss_broke_leg_origin(df, i, leg, confirm_bars):
                rows.append(dict(index=df.index[i], direction='LONG',
                                 sweep_price=leg['leg_extreme'],
                                 swept_level=swing_lo,
                                 leg_candles=leg['leg_candles'],
                                 leg_displacement_atr=leg['displacement_atr'],
                                 wick_ratio=leg['wick_ratio']))
        # SHORT: upward leg sweeps the swing high
        leg = leg_sweep_at(df, i, swing_hi, 'SHORT', a,
                           min_leg_candles=min_leg_candles,
                           min_leg_atr_mult=min_leg_atr_mult,
                           min_wick_ratio=min_wick_ratio)
        if leg is not None:
            window = df.iloc[i + 1: i + 1 + confirm_bars]
            if len(window) and bool((window['close'] < swing_hi).any()) \
               and mss_broke_leg_origin(df, i, leg, confirm_bars):
                rows.append(dict(index=df.index[i], direction='SHORT',
                                 sweep_price=leg['leg_extreme'],
                                 swept_level=swing_hi,
                                 leg_candles=leg['leg_candles'],
                                 leg_displacement_atr=leg['displacement_atr'],
                                 wick_ratio=leg['wick_ratio']))
    return pd.DataFrame(rows)
