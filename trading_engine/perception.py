"""
perception.py — Layer 1: Raw feature extraction from OHLCV data.

Produces ALL normalized features that behavior engines consume.
Every computation is vectorised. No lookahead bias.

Principles:
  - No fixed thresholds (all relative to rolling distributions)
  - ATR-normalized bar features
  - Z-scores and percentile ranks for all continuous values
  - FVG (imbalance zones) — vectorised
  - Swing points (past-only: detected after N-bar confirmation)
  - Key structural levels: PDH/PDL, equal H/L clusters, strong swings
  - Session timing features
  - Multi-bar narrative windows (5, 10, 20, 50 bars)
"""

import numpy as np
import pandas as pd

from .config import PERCEPTION as CFG
from . import utils as U


# ─── FULL PERCEPTION PIPELINE ────────────────────────────────────────────────

def build_perception(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full perception pipeline. Returns df with all feature columns added.
    Call this once on the full DataFrame before any behavior engine.
    """
    df = df.copy()

    # ITER_34 fix: materialise a datetime COLUMN from the index.
    # load_csv returns the datetime as the index; _add_key_levels (PDH/PDL),
    # _add_session (session_label/high/low) and downstream consumers only
    # compute when "datetime" is a column — so PDH/PDL/session levels were NaN
    # in the whole live/station pipeline, silently disabling PDH/PDL sweeps and
    # session timing. Materialising the index into a column restores them
    # without changing semantics (same values, no lookahead).
    if "datetime" not in df.columns:
        idx = df.index
        if isinstance(idx, pd.DatetimeIndex):
            df = df.reset_index()
        elif idx.name in ("datetime", "date", "time", "timestamp"):
            df = df.reset_index()

    # Layer 1a: Core bar features
    df = _add_bar_features(df)

    # Layer 1b: ATR and normalization
    df = _add_atr_normalization(df)

    # Layer 1c: Momentum and trend
    df = _add_momentum_trend(df)

    # Layer 1d: Volatility phase (BB Width)
    df = _add_volatility_phase(df)

    # Layer 1e: Swing points (past-only)
    df = _add_swings(df)

    # Layer 1f: FVG (imbalance zones)
    df = _add_fvg(df)

    # Layer 1g: Key levels (PDH/PDL, strong highs/lows, equal H/L)
    df = _add_key_levels(df)

    # Layer 1h: Session timing
    df = _add_session(df)

    # Layer 1i: Multi-bar rolling narratives
    df = _add_rolling_narratives(df)

    # Layer 1j: Structural breaks (BOS, MSS)
    df = _add_structural_breaks(df)

    return df


# ─── BAR FEATURES ────────────────────────────────────────────────────────────

def _add_bar_features(df: pd.DataFrame) -> pd.DataFrame:
    body   = U.candle_body(df)
    rng    = U.candle_range(df)
    b_rat  = U.body_ratio(df)
    c_pos  = U.close_position_in_range(df)
    u_wick = U.upper_wick(df)
    l_wick = U.lower_wick(df)
    c_dir  = U.candle_direction(df)
    o_pos  = ((df["open"] - df["low"]) / rng).clip(0.0, 1.0)   # open position in bar

    # Wick ratios relative to body (NaN-safe)
    uw_body = (u_wick / body.replace(0, np.nan)).fillna(0.0)
    lw_body = (l_wick / body.replace(0, np.nan)).fillna(0.0)
    uw_rng  = (u_wick / rng).clip(0.0, 1.0)
    lw_rng  = (l_wick / rng).clip(0.0, 1.0)
    total_wick = u_wick + l_wick

    df["body"]         = body
    df["full_range"]   = rng
    df["body_ratio"]   = b_rat
    df["close_pos"]    = c_pos
    df["open_pos"]     = o_pos
    df["upper_wick"]   = u_wick
    df["lower_wick"]   = l_wick
    df["upper_wick_body"] = uw_body
    df["lower_wick_body"] = lw_body
    df["upper_wick_range"] = uw_rng
    df["lower_wick_range"] = lw_rng
    df["total_wick"]   = total_wick
    df["candle_dir"]   = c_dir

    return df


# ─── ATR NORMALIZATION ────────────────────────────────────────────────────────

def _add_atr_normalization(df: pd.DataFrame) -> pd.DataFrame:
    atr_w = CFG["atr_window"]
    atr   = U.rolling_atr(df, atr_w).replace(0, np.nan)
    df["atr"] = atr

    # ATR-normalized features
    df["body_atr"]       = (df["body"]       / atr).fillna(0.0)
    df["range_atr"]      = (df["full_range"]  / atr).fillna(0.0)
    df["upper_wick_atr"] = (df["upper_wick"]  / atr).fillna(0.0)
    df["lower_wick_atr"] = (df["lower_wick"]  / atr).fillna(0.0)
    df["total_wick_atr"] = (df["total_wick"]  / atr).fillna(0.0)

    # Rolling percentile ranks (body, wick, range)
    hw = CFG["hist_window"]
    df["body_pct"]       = U.rolling_pct_rank(df["body_atr"],       hw)
    df["range_pct"]      = U.rolling_pct_rank(df["range_atr"],      hw)
    df["upper_wick_pct"] = U.rolling_pct_rank(df["upper_wick_atr"], hw)
    df["lower_wick_pct"] = U.rolling_pct_rank(df["lower_wick_atr"], hw)
    df["body_z"]         = U.rolling_z(df["body_atr"],  hw)
    df["wick_z"]         = U.rolling_z(df["total_wick_atr"], hw)

    return df


# ─── MOMENTUM AND TREND ───────────────────────────────────────────────────────

def _add_momentum_trend(df: pd.DataFrame) -> pd.DataFrame:
    lr_w  = CFG["lr_slope_window"]
    lr_hw = CFG["lr_hist_window"]
    m_w   = CFG["momentum_window"]
    m_hw  = CFG["momentum_window"] * 10

    # Linear regression slope (zero-lag trend signal)
    lr_slope_pct = U.rolling_lr_slope_pct(df["close"], lr_w)
    df["lr_slope_pct"] = lr_slope_pct

    # Z-score of LR slope
    lr_slope_z = U.rolling_z(lr_slope_pct, lr_hw)
    df["lr_slope_z"] = lr_slope_z

    # Direction-aligned long/short scores via tanh
    df["lr_align_long"]  = U.tanh_score_long(lr_slope_z,  scale=0.6)
    df["lr_align_short"] = U.tanh_score_short(lr_slope_z, scale=0.6)

    # Slope percentile rank (0=strongly down, 1=strongly up)
    df["lr_slope_pct_rank"] = U.rolling_pct_rank(lr_slope_pct, lr_hw)

    # Momentum: price rate of change
    price_roc  = df["close"].pct_change(m_w)
    range_roc  = df["full_range"].pct_change(m_w)
    df["price_roc"] = price_roc
    df["range_roc"] = range_roc
    df["price_z"]   = U.rolling_z(price_roc, m_hw)
    df["range_z"]   = U.rolling_z(range_roc, m_hw)

    # Price position in recent range (location / overextension signal)
    for w in [CFG["trend_window"], CFG["structure_window"]]:
        roll_hi = df["high"].rolling(w, min_periods=3).max()
        roll_lo = df["low"].rolling(w,  min_periods=3).min()
        rng     = (roll_hi - roll_lo).replace(0, np.nan)
        col     = f"price_pos_{w}"
        df[col] = ((df["close"] - roll_lo) / rng).clip(0.0, 1.0)

    # Displacement percentile rank
    hw = CFG["hist_window"]
    df["disp_pct"] = U.rolling_pct_rank(df["range_atr"], hw)

    # Directional displacement (bullish vs bearish bar magnitude)
    down_disp = ((df["open"] - df["close"]) / df["atr"].replace(0, np.nan)).clip(lower=0.0)
    up_disp   = ((df["close"] - df["open"]) / df["atr"].replace(0, np.nan)).clip(lower=0.0)
    df["down_disp_score"] = U.rolling_pct_rank(down_disp.fillna(0), hw)
    df["up_disp_score"]   = U.rolling_pct_rank(up_disp.fillna(0),   hw)

    # Momentum fade: displacement slowing at this bar (reversal precursor)
    bar_disp   = df["range_atr"].fillna(0.0)
    disp_prior = bar_disp.shift(1).rolling(3, min_periods=1).mean().fillna(0.0)
    raw_fade   = ((disp_prior - bar_disp) / (disp_prior + 0.01)).clip(0.0, 1.0)
    df["momentum_fade_score"] = U.rolling_pct_rank(raw_fade, hw)

    # Prior slope for acceleration detection
    prior_slope = lr_slope_pct.shift(lr_w)
    df["momentum_ratio"] = (lr_slope_pct.abs() / (prior_slope.abs() + 1e-10)).clip(0.0, 5.0)

    return df


# ─── VOLATILITY PHASE ────────────────────────────────────────────────────────

def _add_volatility_phase(df: pd.DataFrame) -> pd.DataFrame:
    bb_w  = CFG["bb_period"]
    bb_hw = CFG["bb_hist_window"]

    bb = U.bb_width(df["close"], bb_w)
    df["bb_width"] = bb

    # Percentile rank of BB width
    bb_pct = U.rolling_pct_rank(bb, bb_hw)
    df["bb_width_pct"] = bb_pct

    # Squeeze score: high = compressed = pre-breakout
    df["bb_squeeze_score"] = (1.0 - bb_pct).clip(0.0, 1.0)

    # Expansion score: high = volatile = post-breakout
    df["bb_expansion_score"] = bb_pct.clip(0.0, 1.0)

    return df


# ─── SWING POINTS (past-only, no lookahead) ───────────────────────────────────

def _add_swings(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorised fractal swing detection with N-bar lag.
    A swing high at bar j is known only after bar j+w.
    We record the swing info shifted forward by w bars.
    """
    w = CFG["swing_window"]
    highs = df["high"]
    lows  = df["low"]

    roll_max = highs.rolling(2 * w + 1, min_periods=2 * w + 1).max()
    roll_min = lows.rolling(2 * w + 1,  min_periods=2 * w + 1).min()

    swing_high = (highs.shift(w) == roll_max)
    swing_low  = (lows.shift(w)  == roll_min)

    df["swing_high"]       = swing_high.fillna(False)
    df["swing_low"]        = swing_low.fillna(False)
    df["swing_high_level"] = highs.shift(w).where(swing_high, np.nan)
    df["swing_low_level"]  = lows.shift(w).where(swing_low,   np.nan)

    # Forward-fill last known swing level (past-only carry-forward)
    df["last_swing_high"] = df["swing_high_level"].ffill()
    df["last_swing_low"]  = df["swing_low_level"].ffill()

    return df


# ─── FAIR VALUE GAPS ─────────────────────────────────────────────────────────

def _add_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bullish FVG: bar[i].low > bar[i-2].high  (gap in upward displacement)
    Bearish FVG: bar[i].high < bar[i-2].low  (gap in downward displacement)
    Size is ATR-normalized. Excludes news-spike gaps.
    """
    atr     = df["atr"]
    fvg_min = CFG["fvg_min_atr_mult"]
    fvg_max = CFG["fvg_max_atr_mult"]

    h2 = df["high"].shift(2)
    l2 = df["low"].shift(2)
    h  = df["high"]
    l  = df["low"]

    bull_gap  = l - h2
    bull_fvg  = (bull_gap > atr * fvg_min) & (bull_gap < atr * fvg_max)

    bear_gap  = l2 - h
    bear_fvg  = (bear_gap > atr * fvg_min) & (bear_gap < atr * fvg_max)

    df["fvg_bull"]     = bull_fvg.fillna(False)
    df["fvg_bear"]     = bear_fvg.fillna(False)
    df["fvg_bull_bot"] = h2.where(bull_fvg, np.nan)
    df["fvg_bull_top"] = l.where(bull_fvg,  np.nan)
    df["fvg_bull_mid"] = (df["fvg_bull_bot"] + df["fvg_bull_top"]) / 2
    df["fvg_bull_size"]= bull_gap.where(bull_fvg, 0.0).fillna(0.0)
    df["fvg_bear_bot"] = h.where(bear_fvg,  np.nan)
    df["fvg_bear_top"] = l2.where(bear_fvg, np.nan)
    df["fvg_bear_mid"] = (df["fvg_bear_bot"] + df["fvg_bear_top"]) / 2
    df["fvg_bear_size"]= bear_gap.where(bear_fvg, 0.0).fillna(0.0)

    # Proximity to most recent FVG (shifted to avoid same-bar lookahead)
    recent_bull_fvg = df["fvg_bull_mid"].ffill().shift(1)
    recent_bear_fvg = df["fvg_bear_mid"].ffill().shift(1)
    prox_atr        = CFG["fvg_proximity_atr"]

    dist_long  = ((df["close"] - recent_bull_fvg).abs() / df["atr"].replace(0, np.nan)).fillna(prox_atr)
    dist_short = ((df["close"] - recent_bear_fvg).abs() / df["atr"].replace(0, np.nan)).fillna(prox_atr)

    df["fvg_proximity_long"]  = (1.0 / (1.0 + dist_long  * 0.5)).clip(0.0, 1.0)
    df["fvg_proximity_short"] = (1.0 / (1.0 + dist_short * 0.5)).clip(0.0, 1.0)

    return df


# ─── KEY STRUCTURAL LEVELS ────────────────────────────────────────────────────

def _add_key_levels(df: pd.DataFrame) -> pd.DataFrame:
    lb  = CFG["strong_level_lookback"]
    atr = df["atr"].replace(0, np.nan)

    # Strong swing levels (rolling max/min of confirmed swing levels)
    if "swing_high_level" in df.columns:
        sh = df["swing_high_level"]
        sl = df["swing_low_level"]
    else:
        sh = df["high"].where(df.get("swing_high", pd.Series(False, index=df.index)), np.nan)
        sl = df["low"].where(df.get("swing_low",   pd.Series(False, index=df.index)), np.nan)

    df["strong_high"] = sh.rolling(lb, min_periods=1).max()
    df["strong_low"]  = sl.rolling(lb, min_periods=1).min()

    # Distance to strong levels (ATR normalized)
    dist_sh = ((df["close"] - df["strong_high"]).abs() / atr).fillna(5.0)
    dist_sl = ((df["close"] - df["strong_low"]).abs()  / atr).fillna(5.0)
    df["structural_resistance_score"] = (1.0 / (1.0 + dist_sh * 0.8)).clip(0.0, 1.0)
    df["structural_support_score"]    = (1.0 / (1.0 + dist_sl * 0.8)).clip(0.0, 1.0)

    # Equal Highs / Equal Lows detection (liquidity pool indicator)
    tol = CFG["eqh_eql_tolerance_atr"]
    sh_std = sh.rolling(lb, min_periods=2).std().fillna(np.inf)
    sl_std = sl.rolling(lb, min_periods=2).std().fillna(np.inf)
    df["eqh_pool"] = (sh_std < atr * tol) & sh.notna()
    df["eql_pool"] = (sl_std < atr * tol) & sl.notna()

    # Prior Day High/Low (PDH/PDL)
    if "datetime" in df.columns:
        bar_date = pd.to_datetime(df["datetime"]).dt.date
        daily_hl = df.groupby(bar_date).agg(
            day_high=("high", "max"),
            day_low =("low",  "min"),
        )
        daily_hl.index = pd.to_datetime(daily_hl.index)
        # Shift by 1 day to get PRIOR day's H/L (no lookahead)
        daily_hl_prev = daily_hl.shift(1)
        date_norm = pd.to_datetime(pd.Series(bar_date.values, index=df.index)).dt.normalize()
        df["pdh"] = date_norm.map(daily_hl_prev["day_high"])
        df["pdl"] = date_norm.map(daily_hl_prev["day_low"])
    else:
        df["pdh"] = np.nan
        df["pdl"] = np.nan

    # Session High/Low (intraday reference levels)
    if "datetime" in df.columns:
        dts       = pd.to_datetime(df["datetime"])
        session_day_group = dts.dt.date.astype(str) + "_" + dts.dt.hour.apply(
            lambda h: "london" if 7 <= h < 12 else ("ny" if 12 <= h < 20 else "off")
        )
        df["_sess_group"] = session_day_group
        df["session_high"] = df.groupby("_sess_group")["high"].cummax().shift(1)
        df["session_low"]  = df.groupby("_sess_group")["low"].cummin().shift(1)
        df.drop(columns=["_sess_group"], inplace=True, errors="ignore")
    else:
        df["session_high"] = np.nan
        df["session_low"]  = np.nan

    # Round number proximity (XAU/USD: $50 increments)
    rn_inc  = 50.0
    close   = df["close"]
    nearest_rn = (close / rn_inc).round() * rn_inc
    dist_rn    = (close - nearest_rn).abs()
    df["round_number_level"]   = nearest_rn
    df["round_number_dist_atr"]= (dist_rn / atr).fillna(1.0)
    df["near_round_number"]    = df["round_number_dist_atr"] < 0.20

    return df


# ─── SESSION TIMING ───────────────────────────────────────────────────────────

def _add_session(df: pd.DataFrame) -> pd.DataFrame:
    if "datetime" not in df.columns:
        df["session_label"]  = "default"
        df["session_weight"] = 0.5
        return df

    dt = pd.to_datetime(df["datetime"])
    h  = dt.dt.hour
    m  = dt.dt.minute

    label = pd.Series("default", index=df.index)

    lo_s = CFG["london_open_start"]
    lo_e = CFG["london_open_end"]
    lm_e = CFG["london_main_end"]
    ov_e = CFG["overlap_end"]
    ny_s = CFG["ny_open_start"]
    ny_e = CFG["ny_open_end"]
    ny_m = CFG["ny_main_end"]
    nl_s = CFG["ny_late_start"]

    # Asian and NY-late are descriptive sessions, not exclusions.  Removing
    # these bars from scoring made the engine blind for eleven hours a day.
    label[h < lo_s]                                          = "asian"
    label[(h >= lo_s) & (h < lo_e)]                          = "london_open"
    label[(h >= lo_e) & (h < lm_e)]                          = "london_main"
    label[(h >= lm_e) & (h < ov_e)]                          = "overlap"
    label[(h >= ny_s) & (h < ny_e)]                          = "ny_open"
    label[(h >= ny_e) & (h < ny_m)]                          = "ny_main"
    label[h >= nl_s]                                         = "ny_late"

    B = __import__("trading_engine.config", fromlist=["BEHAVIOR"]).BEHAVIOR
    weights = dict(
        london_open = B["timing_boost_london_open"],
        london_main = B["timing_boost_london_main"],
        overlap     = B["timing_boost_overlap"],
        ny_open     = B["timing_boost_ny_open"],
        ny_main     = B["timing_boost_ny_main"],
        default     = B["timing_boost_default"],
    )
    weight = label.map(weights).fillna(B["timing_boost_default"])

    df["session_label"]  = label
    df["session_weight"] = weight
    return df


# ─── ROLLING NARRATIVE WINDOWS ────────────────────────────────────────────────

def _add_rolling_narratives(df: pd.DataFrame) -> pd.DataFrame:
    """
    Multi-bar story logic: compute behavioral summaries over 5, 10, 20 bars.
    These feed into the behavior engines and scoring layer.
    """
    for w in [5, 10, 20]:
        # Rolling close direction (net bullish vs bearish over window)
        net_dir = df["candle_dir"].rolling(w, min_periods=2).sum() / w
        df[f"net_dir_{w}"]  = net_dir    # +1 = all bullish, -1 = all bearish

        # Rolling avg body size (ATR-normalized) — trend strength
        df[f"avg_body_atr_{w}"] = df["body_atr"].rolling(w, min_periods=2).mean()

        # Rolling avg wick size (ATR-normalized) — rejection/exhaustion
        df[f"avg_wick_atr_{w}"] = df["total_wick_atr"].rolling(w, min_periods=2).mean()

        # Rolling avg close position — acceptance above/below
        df[f"avg_close_pos_{w}"] = df["close_pos"].rolling(w, min_periods=2).mean()

        # Rolling momentum fade trend — is fade accelerating?
        df[f"avg_fade_{w}"] = df["momentum_fade_score"].rolling(w, min_periods=2).mean()

        # Range trend — expanding or contracting?
        range_slope = df["full_range"].rolling(w, min_periods=2).apply(
            lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) >= 2 else 0.0,
            raw=True
        )
        df[f"range_slope_{w}"] = range_slope   # positive = expanding

        # Body trend — bodies getting bigger or smaller?
        body_slope = df["body"].rolling(w, min_periods=2).apply(
            lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) >= 2 else 0.0,
            raw=True
        )
        df[f"body_slope_{w}"] = body_slope

    return df


# ─── STRUCTURAL BREAKS (BOS / MSS / ChoCh) ───────────────────────────────────

def _add_structural_breaks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorised BOS and MSS using rolling swing levels.
    Uses past-only swing levels (swing_high_level / swing_low_level).
    """
    lb    = CFG["structure_window"]
    close = df["close"]

    sh_levels = df.get("last_swing_high", df["high"])
    sl_levels = df.get("last_swing_low",  df["low"])

    prior_sh = sh_levels.shift(1).rolling(lb, min_periods=1).max()
    prior_sl = sl_levels.shift(1).rolling(lb, min_periods=1).min()

    bos_bull = (close > prior_sh).astype(int)
    bos_bear = (close < prior_sl).astype(int)

    # MSS: bullish BOS after bearish BOS (or vice versa)
    confirm   = 1
    mss_series = pd.Series(0, index=df.index)
    bull_recent = bos_bull.shift(1).rolling(confirm, min_periods=1).max().astype(bool)
    bear_recent = bos_bear.shift(1).rolling(confirm, min_periods=1).max().astype(bool)
    mss_series  = mss_series.where(~(bos_bear.astype(bool) & bull_recent), -1)
    mss_series  = mss_series.where(~(bos_bull.astype(bool) & bear_recent),  1)

    df["bos_bull"] = bos_bull
    df["bos_bear"] = bos_bear
    df["mss"]      = mss_series

    # Retracement depth: how far price pulled back from recent extreme
    # Positive = pulling back in bullish trend, Negative = pulling back in bearish trend
    ret_lb    = 20
    roll_high = df["high"].rolling(ret_lb, min_periods=3).max()
    roll_low  = df["low"].rolling(ret_lb,  min_periods=3).min()
    price_rng = (roll_high - roll_low).replace(0, np.nan)

    pullback_up   = (roll_high - close) / price_rng    # high fraction pulled back
    pullback_down = (close - roll_low)  / price_rng    # low fraction pulled back

    # Combined retracement: positive in uptrend, negative in downtrend
    slope_dir = np.sign(df.get("lr_slope_pct", pd.Series(0.0, index=df.index)).fillna(0.0))
    df["retracement_depth"] = (
        pullback_up.where(slope_dir > 0, -pullback_down)
    ).fillna(0.0)

    return df
