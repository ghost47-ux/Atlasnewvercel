"""
regime.py — Market Regime Classifier.

Classifies the current market condition into a regime.
Returns SOFT regime scores (not hard gates).

Regime does THREE things:
  1. Identifies the market condition (trend, range, compression, etc.)
  2. Provides a sub-classifier for DynamicScorer weight adjustment
  3. Provides a regime confidence score (how clearly is this regime expressed?)

CRITICAL: Regime does NOT block trades. It adjusts feature weights.

Two-tier classification:
  main_regime: TRENDING / RANGING / TRANSITIONAL / WARMUP
  sub_classifier: detailed condition within main regime

Vectorised for speed — processes the entire DataFrame at once.
"""

import numpy as np
import pandas as pd

from .config import REGIME as CFG, PERCEPTION as PCFG
from . import utils as U


def build_regime(df: pd.DataFrame, *, warmup_bars: int | None = None,
                 rank_min_periods: int | None = None) -> pd.DataFrame:
    """
    Classify market regime for every bar.
    Adds columns: main_regime, sub_classifier, regime_score,
                  regime_direction, slope_pct, width_pct
    """
    tw  = PCFG["trend_window"]
    vw  = PCFG["bb_period"]
    dw  = PCFG["hist_window"]
    # The default remains the primary 15M signal warm-up. MTF callers pass a
    # timeframe-specific minimum; applying the 15M count to 4H made every row
    # in a three-day (18-bar) H4 context look like WARMUP.
    wu = PCFG["warmup_bars"] if warmup_bars is None else max(0, int(warmup_bars))
    rank_min = 20 if rank_min_periods is None else max(1, int(rank_min_periods))

    close = df["close"]

    # LR slope percentile rank (how strong is the trend?)
    slope_norm = U.rolling_lr_slope_pct(close, tw)
    slope_pct  = slope_norm.abs().rolling(dw, min_periods=rank_min).rank(pct=True)

    # BB width percentile rank (how compressed/expanded?)
    width = U.bb_width(close, vw)
    width_pct = width.rolling(dw, min_periods=rank_min).rank(pct=True)

    # Slope direction
    direction = np.sign(slope_norm).map({1.0: "UP", -1.0: "DOWN", 0.0: "UP"})

    # ── Zone proximity corroboration (SPEC 15.1) ──────────────────────────────
    # Zone engine proximity can corroborate COMPRESSION_SQUEEZE vs EXPANSION
    # When price is near high-weight zones, the regime is more likely ranging
    # When price is far from zones, the regime is more likely trending
    df["_zone_proximity"] = 0.5  # default neutral
    try:
        from .zone_engine import ZoneEngine
        from .key_level_registry import KeyLevelRegistry
        # Zone proximity is computed per-bar in the scoring layer
        # Here we just mark that zone data is available for regime corroboration
        df["_zone_available"] = True
    except Exception:
        df["_zone_available"] = False

    # ── Liquidity grab detection ───────────────────────────────────────────────
    lb_liq = 20
    if "swing_high_level" in df.columns:
        sh_fwd = df["swing_high_level"].ffill().shift(1)
        sl_fwd = df["swing_low_level"].ffill().shift(1)
    else:
        sh_col = df.get("swing_high", pd.Series(False, index=df.index))
        sl_col = df.get("swing_low",  pd.Series(False, index=df.index))
        sh_fwd = df["high"].where(sh_col, np.nan).ffill().shift(1)
        sl_fwd = df["low"].where(sl_col,  np.nan).ffill().shift(1)

    recent_sh = sh_fwd.rolling(lb_liq, min_periods=1).max()
    recent_sl = sl_fwd.rolling(lb_liq, min_periods=1).min()

    liq_bull  = (df["low"]  < recent_sl) & (df["close"] > recent_sl)
    liq_bear  = (df["high"] > recent_sh) & (df["close"] < recent_sh)

    # ── ITER_34: LEG-CONFIRMED liquidity grabs (wick_sweep_detector port) ──
    # The sweep detector spec: MSNR may only enter the SWEEP_TAKEN narrative
    # when a genuine LEG of candles pierced the level with a rejection wick
    # and ATR-scaled displacement — never a single volatile bar. The regime's
    # liq_grab_* flags feed MSNR's SWEEP_TAKEN, so they must be leg-confirmed
    # too. The vectorized check above is the cheap pre-filter; only the bars
    # that pierce a swing level get validated by leg_sweep_at (rare, so the
    # pass stays fast on a 5-6k bar frame).
    try:
        from .sweep_detector import leg_sweep_at as _leg_sweep_at
        _atr_arr = df["atr"].replace(0, np.nan).to_numpy() if "atr" in df.columns \
            else np.full(len(df), np.nan)
        _lo = df["low"].to_numpy(); _hi = df["high"].to_numpy()
        _sl_arr = recent_sl.to_numpy(); _sh_arr = recent_sh.to_numpy()
        _lb = liq_bull.to_numpy().copy(); _br = liq_bear.to_numpy().copy()
        for _i in range(len(df)):
            _a = _atr_arr[_i]
            if not np.isfinite(_a) or _a <= 0:
                continue
            if _lb[_i] and np.isfinite(_sl_arr[_i]):
                if _leg_sweep_at(df, _i, float(_sl_arr[_i]), "LONG", float(_a),
                                 min_leg_candles=2, min_leg_atr_mult=0.8,
                                 min_wick_ratio=0.30) is None:
                    _lb[_i] = False
            if _br[_i] and np.isfinite(_sh_arr[_i]):
                if _leg_sweep_at(df, _i, float(_sh_arr[_i]), "SHORT", float(_a),
                                 min_leg_candles=2, min_leg_atr_mult=0.8,
                                 min_wick_ratio=0.30) is None:
                    _br[_i] = False
        liq_bull = pd.Series(_lb, index=df.index)
        liq_bear = pd.Series(_br, index=df.index)
    except Exception:
        pass  # detector unavailable -> keep the vectorized pre-filter flags
    liq_grab  = liq_bull | liq_bear

    # ── MSS detection ─────────────────────────────────────────────────────────
    mss_raw    = df.get("mss", pd.Series(0, index=df.index))
    mss_recent = mss_raw.abs().rolling(3, min_periods=1).max().astype(bool)

    # ── Retracement detection ─────────────────────────────────────────────────
    lb_ret    = 20
    roll_high = df["high"].rolling(lb_ret, min_periods=3).max()
    roll_low  = df["low"].rolling(lb_ret,  min_periods=3).min()
    price_rng = (roll_high - roll_low).replace(0, np.nan)

    pullback_up   = (roll_high - close) / price_rng
    pullback_down = (close - roll_low)  / price_rng
    is_ret_up     = (pullback_up   > 0.10) & (pullback_up   < CFG["retracement_max_depth"]) & (slope_norm > 0)
    is_ret_down   = (pullback_down > 0.10) & (pullback_down < CFG["retracement_max_depth"]) & (slope_norm < 0)
    is_retracement = is_ret_up | is_ret_down

    # ── Momentum ratio (acceleration / deceleration) ──────────────────────────
    prior_slope    = slope_norm.shift(tw)
    momentum_ratio = (slope_norm.abs() / (prior_slope.abs() + 1e-10)).clip(0.0, 5.0)

    # ── Vectorised regime assignment (order matters — later overwrites earlier) ─
    main_regime    = pd.Series("RANGING",           index=df.index)
    sub_classifier = pd.Series("BALANCED_ROTATION", index=df.index)
    regime_score   = pd.Series(0.50,                index=df.index)

    t_slope  = CFG["trending_slope_pct"]
    c_width  = CFG["compression_width_pct"]
    ch_slope = CFG["choppy_slope_pct"]
    ch_width = CFG["choppy_width_pct"]
    ex_width = CFG["expansion_width_pct"]

    # 1. Balanced rotation (default range)

    # 2. Expansion initiation
    cond_exp = (width_pct > ex_width) & (slope_pct > 0.45) & ~liq_grab & ~mss_recent
    sub_classifier = sub_classifier.where(~cond_exp, "EXPANSION_INITIATION")
    regime_score   = regime_score.where(~cond_exp, 0.60)

    # 3. Choppy / whipsaw
    cond_chop = (slope_pct < ch_slope) & (width_pct > ch_width)
    sub_classifier = sub_classifier.where(~cond_chop, "CHOPPY_WHIPSAW")
    regime_score   = regime_score.where(~cond_chop, 0.15)

    # 4. Compression / squeeze
    cond_comp = (width_pct < c_width)
    sub_classifier = sub_classifier.where(~cond_comp, "COMPRESSION_SQUEEZE")
    regime_score   = regime_score.where(~cond_comp, 0.70)

    # 4b. Persistent trend with pullback
    # Days where slope has been consistently directional but a pullback temporarily reduced
    # the absolute slope magnitude below the trending threshold → stop mislabelling as BALANCED.
    slope_pos_count = (slope_norm > 0).rolling(10, min_periods=5).sum()
    slope_neg_count = (slope_norm < 0).rolling(10, min_periods=5).sum()
    slope_pers_up   = slope_pos_count >= 7    # ≥70% of last 10 bars positive slope
    slope_pers_down = slope_neg_count >= 7    # ≥70% of last 10 bars negative slope

    cond_trend_pers = (
        ((slope_pers_up   & (slope_norm > 0)) |
         (slope_pers_down & (slope_norm < 0))) &
        (slope_pct > 0.45) &   # moderate slope (was 0.65 for full trend)
        (width_pct > 0.25) &   # not in extreme compression
        ~liq_grab & ~mss_recent
    )
    trend_mr_pers  = ("TRENDING_" + direction).where(cond_trend_pers, main_regime)
    main_regime    = main_regime.where(~cond_trend_pers, trend_mr_pers)
    sub_classifier = sub_classifier.where(~cond_trend_pers, "TRENDING")
    regime_score   = regime_score.where(~cond_trend_pers, 0.62)

    # 5. Trending (base — higher threshold, overrides persistent-trend if slope is truly strong)
    cond_trend = (slope_pct > t_slope) & (width_pct > 0.35)
    trend_mr   = ("TRENDING_" + direction).where(cond_trend, main_regime)
    main_regime    = main_regime.where(~cond_trend, trend_mr)
    sub_classifier = sub_classifier.where(~cond_trend, "TRENDING")
    regime_score   = regime_score.where(~cond_trend, 0.72)

    # 5a. Retracement within trend
    cond_ret = cond_trend & is_retracement
    sub_classifier = sub_classifier.where(~cond_ret, "RETRACEMENT_IN_TREND")
    regime_score   = regime_score.where(~cond_ret, 0.68)

    # 5b. Resumption (prior bar was retracement, now resuming)
    prev_was_ret  = is_retracement.shift(1).fillna(False)
    resuming_up   = (slope_norm > 0) & (close > close.shift(1))
    resuming_down = (slope_norm < 0) & (close < close.shift(1))
    cond_res      = cond_trend & prev_was_ret & (resuming_up | resuming_down)
    sub_classifier = sub_classifier.where(~cond_res, "RESUMPTION")
    regime_score   = regime_score.where(~cond_res, 0.78)

    # 5c. Decelerating / exhausting
    cond_decel = cond_trend & (momentum_ratio < CFG["decel_ratio_max"])
    sub_classifier = sub_classifier.where(~cond_decel, "DECELERATING_EXHAUSTING")
    regime_score   = regime_score.where(~cond_decel, 0.62)

    # 5d. Accelerating
    cond_acc = cond_trend & (slope_pct > 0.85) & (momentum_ratio > CFG["acceleration_ratio_min"])
    sub_classifier = sub_classifier.where(~cond_acc, "ACCELERATING")
    regime_score   = regime_score.where(~cond_acc, 0.65)

    # 6. Transitional: regime shift (MSS)
    main_regime    = main_regime.where(~mss_recent, "TRANSITIONAL")
    sub_classifier = sub_classifier.where(~mss_recent, "REGIME_SHIFT")
    regime_score   = regime_score.where(~mss_recent, 0.50)

    # 7. Transitional: liquidity grab (highest priority — overrides all except warmup)
    main_regime    = main_regime.where(~liq_grab, "TRANSITIONAL")
    sub_classifier = sub_classifier.where(~liq_grab, "LIQUIDITY_GRAB")
    regime_score   = regime_score.where(~liq_grab, 0.65)

    # 8. WARMUP — insufficient history
    wu_mask = pd.Series(False, index=df.index)
    wu_mask.iloc[:wu] = True
    main_regime    = main_regime.where(~wu_mask, "WARMUP")
    sub_classifier = sub_classifier.where(~wu_mask, "INSUFFICIENT_HISTORY")
    regime_score   = regime_score.where(~wu_mask, 0.0)

    df = df.copy()
    df["main_regime"]    = main_regime
    df["sub_classifier"] = sub_classifier
    df["regime_score"]   = regime_score
    df["regime_dir"]     = direction
    df["slope_pct_reg"]  = slope_pct
    df["width_pct_reg"]  = width_pct
    df["liq_grab_bull"]  = liq_bull.fillna(False)
    df["liq_grab_bear"]  = liq_bear.fillna(False)

    return df
