"""
utils.py — Shared mathematical primitives used across all engine layers.

All functions are vectorised (pandas/numpy) and produce no lookahead bias.
Rolling computations always use only past data.
"""

import numpy as np
import pandas as pd
from typing import Optional


# ─── ATR ─────────────────────────────────────────────────────────────────────

def rolling_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """True-range ATR. Uses prior close, so no lookahead."""
    h, l = df["high"], df["low"]
    pc   = df["close"].shift(1)
    tr   = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=max(1, window // 2)).mean()


# ─── Z-SCORE (rolling) ────────────────────────────────────────────────────────

def rolling_z(series: pd.Series, window: int, min_p: int = 2) -> pd.Series:
    """Rolling z-score. Output clipped to ±4."""
    m  = series.rolling(window, min_periods=min_p).mean()
    sd = series.rolling(window, min_periods=min_p).std().replace(0, np.nan)
    return ((series - m) / sd).clip(-4.0, 4.0).fillna(0.0)


# ─── PERCENTILE RANK (rolling) ────────────────────────────────────────────────

def rolling_pct_rank(series: pd.Series, window: int, min_p: int = 10) -> pd.Series:
    """Rolling percentile rank [0, 1]. Past-only."""
    return series.rolling(window, min_periods=min_p).rank(pct=True).fillna(0.5)


# ─── TANH SQUASH → [0, 1] ─────────────────────────────────────────────────────

def tanh_score(z: pd.Series, scale: float = 1.0) -> pd.Series:
    """Map z-score to [0, 1] via tanh. scale controls sensitivity."""
    return (0.5 + 0.5 * np.tanh(z * scale)).clip(0.0, 1.0)


def tanh_score_long(z: pd.Series, scale: float = 0.6) -> pd.Series:
    """Positive z → high long score."""
    return tanh_score(z, scale)


def tanh_score_short(z: pd.Series, scale: float = 0.6) -> pd.Series:
    """Negative z → high short score (inverted)."""
    return tanh_score(-z, scale)


# ─── LINEAR REGRESSION SLOPE ─────────────────────────────────────────────────

def rolling_lr_slope_pct(close: pd.Series, window: int, min_p: Optional[int] = None) -> pd.Series:
    """
    Rolling linear regression slope as % of current price.
    Zero-lag: captures current trajectory instantly.
    """
    if min_p is None:
        min_p = max(3, window // 2)

    # The x-axis is fixed for every full window, so a regression slope has the
    # closed form dot(x - mean(x), y) / dot(x - mean(x), x - mean(x)).  Calling
    # np.polyfit from rolling.apply once per candle was the dominant preparation
    # cost (and is repeated on the 5m, 15m, and 4h frames).  This vectorised
    # convolution is mathematically identical for full windows and keeps the
    # short warm-up section explicit.
    values = close.astype(float).to_numpy(copy=False)
    n = len(values)
    result = np.zeros(n, dtype=float)
    if n == 0:
        return pd.Series(result, index=close.index, dtype=float)

    first_full = min(window, n)
    # `end` is the exclusive sample count for the partial regression. Include
    # the available endpoint itself when n < window; otherwise the newest
    # (most actionable) partial-window slope is silently left at the zero
    # initializer. The full-window branch below still owns n >= window.
    for end in range(min_p, first_full + 1):
        y = values[:end]
        if np.isfinite(y).all() and abs(y[-1]) >= 1e-10:
            x = np.arange(end, dtype=float)
            centered_x = x - x.mean()
            denominator = float(np.dot(centered_x, centered_x))
            if denominator > 0.0:
                result[end - 1] = float(np.dot(centered_x, y) / denominator / abs(y[-1]) * 100.0)

    if n >= window:
        x = np.arange(window, dtype=float)
        centered_x = x - x.mean()
        denominator = float(np.dot(centered_x, centered_x))
        numerators = np.convolve(values, centered_x[::-1], mode="valid")
        endpoints = values[window - 1:]
        valid = np.isfinite(numerators) & np.isfinite(endpoints) & (np.abs(endpoints) >= 1e-10)
        full_slopes = np.zeros_like(endpoints, dtype=float)
        full_slopes[valid] = numerators[valid] / denominator / np.abs(endpoints[valid]) * 100.0
        result[window - 1:] = full_slopes

    return pd.Series(result, index=close.index, dtype=float)


# ─── BOLLINGER BAND WIDTH ─────────────────────────────────────────────────────

def bb_width(close: pd.Series, period: int = 20) -> pd.Series:
    """BB Width = (upper - lower) / SMA. Higher = wider = more volatile."""
    sma = close.rolling(period, min_periods=period // 2).mean()
    std = close.rolling(period, min_periods=period // 2).std().fillna(0.0)
    return ((4.0 * std) / sma.replace(0, np.nan)).fillna(0.0)


# ─── BAR FEATURES ────────────────────────────────────────────────────────────

def candle_body(df: pd.DataFrame) -> pd.Series:
    """Absolute body size."""
    return (df["close"] - df["open"]).abs()


def candle_range(df: pd.DataFrame) -> pd.Series:
    """Full range (high - low), floor at 1e-10."""
    return (df["high"] - df["low"]).replace(0, np.nan).fillna(1e-10)


def upper_wick(df: pd.DataFrame) -> pd.Series:
    """Upper wick size."""
    return df["high"] - df[["open", "close"]].max(axis=1)


def lower_wick(df: pd.DataFrame) -> pd.Series:
    """Lower wick size."""
    return df[["open", "close"]].min(axis=1) - df["low"]


def close_position_in_range(df: pd.DataFrame) -> pd.Series:
    """
    Close position within the bar's range: 0 = at low, 1 = at high.
    Useful for rejection/acceptance scoring.
    """
    rng = candle_range(df)
    return ((df["close"] - df["low"]) / rng).clip(0.0, 1.0)


def body_ratio(df: pd.DataFrame) -> pd.Series:
    """Body / Full range. 1 = marubozu, 0 = doji."""
    return (candle_body(df) / candle_range(df)).clip(0.0, 1.0)


def candle_direction(df: pd.DataFrame) -> pd.Series:
    """1 = bullish, -1 = bearish, 0 = doji."""
    return np.sign(df["close"] - df["open"])


# ─── SOFT SIGMOID SCORE ──────────────────────────────────────────────────────

def sigmoid_score(x: float, center: float = 0.5, steepness: float = 10.0) -> float:
    """Soft binary gate: smoothly transitions from 0 to 1 around center."""
    return float(1.0 / (1.0 + np.exp(-steepness * (x - center))))


# ─── PERCENTILE SCORE (single value in rolling window) ────────────────────────

def value_pct_rank(value: float, series_window: pd.Series) -> float:
    """Return the percentile rank of value within series_window."""
    arr = series_window.dropna().values
    if len(arr) == 0:
        return 0.5
    return float((arr < value).sum() / len(arr))


# ─── SAFE FILL ────────────────────────────────────────────────────────────────

_col_cache: dict = {}  # id(df) -> (weakref(df), {col: numpy array})


def _col_arr(df: pd.DataFrame, col: str):
    """Cached numpy view of df[col], keyed by frame identity.

    Frames are treated as read-only after their build (the engine never
    rewrites an existing column mid-decision), so one conversion per
    (frame, column) is exact and turns ~60us Series round-trips into
    ~0.2us array reads. Weak refs keep the cache from pinning frames.
    """
    import weakref as _wr
    key = id(df)
    entry = _col_cache.get(key)
    if entry is None or entry[0]() is not df:
        entry = (_wr.ref(df), {})
        _col_cache[key] = entry
        if len(_col_cache) > 128:
            for k in [k for k, v in _col_cache.items() if v[0]() is None]:
                _col_cache.pop(k, None)
    arrs = entry[1]
    arr = arrs.get(col)
    if arr is None:
        arr = df[col].to_numpy()
        arrs[col] = arr
    return arr


def safe_get(df: pd.DataFrame, col: str, i: int, default: float = 0.5) -> float:
    """Safely get df[col].iloc[i] with NaN protection.

    Dec speed round: served from a per-frame numpy cache (exact -- same
    values, no semantics change); ~100x faster than the Series round-trip.
    """
    try:
        arr = _col_arr(df, col)
    except Exception:
        if col not in df.columns:
            return default
        v = df[col].iloc[i]
        return float(v) if not pd.isna(v) else default
    if i < 0 or i >= len(arr):
        return default
    v = arr[i]
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if v != v else v  # NaN check without pd.isna overhead


# ─── DIRECTION-SPLIT SCORE ────────────────────────────────────────────────────

def direction_split(score: pd.Series, direction: pd.Series) -> tuple:
    """
    Given a symmetric signal, split into long and short variants.
    score > 0 means bullish, score < 0 means bearish.
    Returns (long_score [0,1], short_score [0,1]).
    """
    long_s  = score.clip(lower=0.0)    # positive = bullish evidence
    short_s = (-score).clip(lower=0.0) # negative = bearish evidence (flipped)

    # Normalize to [0, 1] using tanh
    long_norm  = tanh_score(long_s,  scale=1.0)
    short_norm = tanh_score(short_s, scale=1.0)
    return long_norm, short_norm


# ─── CONTRADICTIONS ──────────────────────────────────────────────────────────

def penalty_multiplier(conditions: list, penalties: dict) -> float:
    """
    Apply multiplicative penalties for contradictions.
    conditions: list of (bool_flag, penalty_key) tuples.
    penalties: dict from config.
    Returns a single multiplier in (0, 1].
    """
    mult = 1.0
    for flag, key in conditions:
        if flag and key in penalties:
            mult *= penalties[key]
    return max(0.05, mult)   # floor to avoid complete zeroing


# ─── NARRATIVE ALIGNMENT ─────────────────────────────────────────────────────

def narrative_alignment_score(scores_at_windows: list) -> float:
    """
    Given opportunity scores at multiple lookback windows [s5, s10, s20],
    return a narrative coherence multiplier.
    - All aligned (all > 0.5 or all < 0.5) → boost
    - Mixed → penalty
    """
    if not scores_at_windows:
        return 1.0
    directions = [1 if s > 0.5 else -1 for s in scores_at_windows]
    agreement = abs(sum(directions)) / len(directions)  # 1 = all agree, 0 = split
    # Map to [0.85, 1.15]
    return 0.85 + 0.30 * agreement


# ─── RESPONSIVE MULTI-TF DIRECTIONAL BIAS (Sep 28, foundation upgrade) ───────

def directional_bias(close: pd.Series, highs: pd.Series, lows: pd.Series,
                     window: int = 48,
                     thresholds: str = "adaptive") -> pd.Series:
    """Fast, fine-grained directional bias in [0, 1]; 0.5 = neutral.

    Foundation upgrade (Sep 28): the legacy chain — 4H closes ffilled onto
    15M bars, LR-slope over 20 samples of that STEP function, then a 200-bar
    percentile rank — was mathematically incapable of registering a trend: a
    step function's windowed slope is quantized noise hugging zero, so a
    200-point crash day (sep28: 4315 -> 4111, eleven consecutive lower
    4H closes) percentile-ranked ~0.52 "neutral" while APA then bought the
    crash ten times. The bot makes decisions FROM this number; a lagging
    foundation means every downstream upgrade inherits the blindness.

    This estimator reads ALL timeframes the bot already carries, is
    past-only, and reacts within one bar:

      1. Multi-TF EMA cross (36/96 on 15M, plus 4H EMA 5/20 resampled onto
         15M, ffilled — same completed-bar discipline as the MTF engine).
         Sign of the multi-TF stack = the trend's spine.
      2. Leg structure (adaptive window 12..window): HH/HL ladder vs
         LL/LH ladder from closed-bar pivots.
      3. Close position in the rolling range: where price LIVES inside its
         own window range — a market closing in the bottom decile for hours
         is not neutral, whatever the slope rank says.

    Each component maps to [-1, 1]; the signed max dominates (a violent
    leg is not diluted by quiet agreement elsewhere), and the composite
    maps through a smooth [0, 1] curve whose threshold band NARROWS with
    volatility (ATR % of close): high vol = decisions needed faster =
    smaller neutral zone.

    thresholds="fixed" keeps the legacy 0.45/0.55 bands (used by tests and
    by callers that want byte-stable behavior).
    """
    c = close.astype(float)
    hi = highs.astype(float)
    lo = lows.astype(float)

    # ── 1. Multi-TF EMA stack ──────────────────────────────────────────
    ema_f = c.ewm(span=36, adjust=False).mean()
    ema_s = c.ewm(span=96, adjust=False).mean()
    ema_sign = np.sign(ema_f - ema_s)
    # separation scaled by ATR% -> magnitude in [-1, 1]
    atr_pct = (hi - lo).rolling(14, min_periods=5).mean() / c
    # ffill, never bfill (Oct 28): backfilling pulls FUTURE values into the
    # leading warm-up bars. Decisions start long after warm-up, but a causal
    # feature must not read forward even in its own warm-up.
    atr_pct = atr_pct.ffill().fillna(0.002).clip(0.0005, 0.05)
    sep = ((ema_f - ema_s) / (c * atr_pct)).clip(-2, 2) / 2.0

    # 4H spine: EMA 5/20 over 4-hour closes resampled from the 15M frame
    # (completed 4H buckets only — the bucket containing the current bar is
    # excluded, no intra-candle leak), ffilled to 15M cadence. Run frames
    # carry a RangeIndex + datetime COLUMN, so the integer-cadence fallback
    # (16-bar block ends = 4 hours at 15M) keeps this dependency-free.
    if isinstance(c.index, pd.DatetimeIndex):
        _h4r = c.resample("4h").last()
        _h4c = _h4r.shift(1)                 # completed buckets only
        _h4f = _h4c.ewm(span=5, adjust=False).mean()
        _h4s = _h4c.ewm(span=20, adjust=False).mean()
        _h4sep = ((_h4f - _h4s) / (_h4c.abs() * 0.004)).clip(-2, 2) / 2.0
        h4_spine = _h4sep.reindex(c.index, method="ffill").fillna(0.0)
    else:
        n_bars = len(c)
        _c_v = c.to_numpy(copy=False)
        _blk = _c_v[15::16]                  # block-end closes
        _blk_c = np.concatenate(([np.nan], _blk[:-1]))  # completed only
        _bs = pd.Series(_blk_c)
        _bf = _bs.ewm(span=5, adjust=False).mean()
        _b4 = _bs.ewm(span=20, adjust=False).mean()
        _bsep = ((_bf - _b4) / (_bs.abs() * 0.004)).clip(-2, 2) / 2.0
        # expand block values back to bar cadence (block k covers bars 16k..16k+15)
        _h4_spine = np.zeros(n_bars, dtype=float)
        _bsep_v = _bsep.to_numpy(copy=False)
        for k in range(len(_blk)):
            _a, _b = 16 * k, min(16 * (k + 1), n_bars)
            if k < len(_bsep_v) and np.isfinite(_bsep_v[k]):
                _h4_spine[_a:_b] = _bsep_v[k]
        h4_spine = pd.Series(_h4_spine, index=c.index)

    # ── 2. Leg structure (adaptive) ────────────────────────────────────
    n = len(c)
    hi_v = hi.to_numpy(copy=False)
    lo_v = lo.to_numpy(copy=False)
    c_v = c.to_numpy(copy=False)
    leg = np.zeros(n, dtype=float)
    win = max(12, min(window, 24))
    for i in range(n):
        a = max(0, i - win)
        if i - a < 6:
            continue
        hh = hi_v[a:i + 1].argmax() == (i - a)
        ll = lo_v[a:i + 1].argmin() == (i - a)
        chg = (c_v[i] / c_v[a] - 1.0) / max(atr_pct.iloc[i], 1e-9)
        if hh and chg > 0.5:
            leg[i] = min(1.0, chg / 6.0)          # making new highs = up leg
        elif ll and chg < -0.5:
            leg[i] = max(-1.0, chg / 6.0)         # making new lows = down leg

    # ── 3. Range residency ─────────────────────────────────────────────
    hh_roll = hi.rolling(window, min_periods=window // 2).max()
    ll_roll = lo.rolling(window, min_periods=window // 2).min()
    pos = ((c - ll_roll) / (hh_roll - ll_roll).replace(0, np.nan) - 0.5) * 2.0
    pos = pos.clip(-1, 1).fillna(0.0)

    # ── Composite: signed max dominates, rest corroborates ────────────
    parts = np.vstack([
        (0.55 * ema_sign.to_numpy() + 0.45 * sep.to_numpy()) + 0.35 * h4_spine.to_numpy(),
        leg,
        pos.to_numpy(),
    ])
    signs = np.sign(parts)
    lead = parts[np.abs(parts).argmax(axis=0), np.arange(n)]
    comp = signs.sum(axis=0) / 3.0
    comp = np.where(np.abs(lead) >= 0.5, 0.55 * lead + 0.45 * comp, comp)
    comp = np.clip(comp, -1.0, 1.0)

    bias = 0.5 + 0.5 * np.tanh(2.2 * comp)

    if thresholds == "fixed":
        return pd.Series(bias, index=c.index).clip(0.0, 1.0)

    # Adaptive neutral band: wider when quiet, narrower when violent —
    # decisions must come faster exactly when the market is moving.
    half_band = (0.06 * (1.0 - np.clip((atr_pct / 0.006 - 1.0), 0.0, 1.5))
                 ).to_numpy() if hasattr(atr_pct, "to_numpy") else 0.06
    half_band = np.clip(np.asarray(half_band, dtype=float), 0.025, 0.08)
    cent = np.asarray(bias, dtype=float)
    stretched = np.where(cent > 0.5 + half_band, 1.0,
                         np.where(cent < 0.5 - half_band, 0.0, 0.5))
    out = np.where(cent > 0.5, np.maximum(cent, stretched), np.minimum(cent, stretched))
    return pd.Series(out, index=c.index).clip(0.0, 1.0)


def market_mode(bias: pd.Series, sustain: int = 12, need: int = 8,
                up_th: float = 0.60, dn_th: float = 0.40) -> pd.Series:
    """Per-bar market mode: TREND_UP / TREND_DOWN / RANGE (Sep 28).

    Path governance needs a mode that a human would agree with: a trend is
    a SUSTAINED directional read, not one hot bar. Counts the last
    `sustain` bars beyond the directional thresholds; TREND requires `need`
    of them. On the calibration days: sep18 (rally) pins 1.0 -> TREND_UP,
    sep28 (crash) pins 0.0 -> TREND_DOWN, sep17 (mixed) resolves per
    segment. RANGE keeps the existing playbook untouched.
    """
    b = bias.astype(float)
    up_cnt = (b > up_th).rolling(sustain, min_periods=1).sum()
    dn_cnt = (b < dn_th).rolling(sustain, min_periods=1).sum()
    mode = np.where(up_cnt >= need, "TREND_UP",
                    np.where(dn_cnt >= need, "TREND_DOWN", "RANGE"))
    return pd.Series(mode, index=b.index)

def first_structural_pool(df, i, direction, entry, stop, min_r=2.0,
                          lookback=96, ref=None):
    """Nearest structural pool AHEAD of the live price paying >= min_r.

    Pools (all causal, bars <= i): the 96-bar extreme, every confirmed 2-bar
    15M swing in the last 40 bars, prior-day high/low and strong levels when
    present, and the expanding session extreme. A level the market has
    already traded through is not an obstacle: the reference defaults to
    max(entry, close, high[i]) for LONG and the mirror for SHORT. A resting
    order may pass its own reference price instead (the signal bar's wick
    does not consume a pool for a fill that happens later).
    Returns the pool price or None (caller keeps its measured-move target).
    """
    try:
        hi = df["high"].to_numpy(float)
        lo = df["low"].to_numpy(float)
        cl = df["close"].to_numpy(float)
        risk = abs(float(entry) - float(stop))
        if risk <= 1e-9:
            return None
        s0 = max(0, i - lookback)
        if ref is None:
            if direction == "LONG":
                ref = max(float(entry), float(cl[i]), float(hi[i]))
            else:
                ref = min(float(entry), float(cl[i]), float(lo[i]))
        ref = float(ref)
        cands = set()
        cands.add(float(hi[s0:i + 1].max()) if direction == "LONG"
                  else float(lo[s0:i + 1].min()))
        for j in range(max(1, i - 40), i):
            if direction == "LONG":
                if hi[j] >= hi[j - 1] and hi[j] >= hi[j + 1]:
                    cands.add(float(hi[j]))
            else:
                if lo[j] <= lo[j - 1] and lo[j] <= lo[j + 1]:
                    cands.add(float(lo[j]))
        for c in (("pdh", "strong_high") if direction == "LONG"
                  else ("pdl", "strong_low")):
            if c in df.columns:
                try:
                    v = float(df[c].iloc[i])
                    if np.isfinite(v):
                        cands.add(v)
                except Exception:
                    pass
        sc = "session_high" if direction == "LONG" else "session_low"
        if sc in df.columns:
            try:
                v = float(df[sc].iloc[i])
                if np.isfinite(v):
                    cands.add(v)
            except Exception:
                pass
        ahead = []
        for c in cands:
            if direction == "LONG" and c > ref + 1e-9:
                ahead.append((c - ref, c))
            elif direction == "SHORT" and c < ref - 1e-9:
                ahead.append((ref - c, c))
        ahead.sort()
        for _, c in ahead:
            rr = abs(c - float(entry)) / risk
            if rr >= min_r:
                return float(c)
        return None
    except Exception:
        return None
