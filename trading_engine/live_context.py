"""
live_context.py — ONE context builder for live and backtest.

Both callers must see the same information set at a decision bar:

    primary 15M   384 bars loaded, features built, then trimmed to 288
    1H            96 bars   (4 days)
    4H            24 bars   (4 days)
    5M            864 bars  (3 days)

Every frame is cut causally at ``as_of`` (the decision bar's close) BEFORE any
feature is built, so nothing after the decision can leak into it. Order of
operations matches the deployed loop exactly:

    trim -> perception -> regime -> MTF(4H/1H/5M) -> trend spine ->
    enhancement(CRT/MSNR/SMC + key-level registry) -> HTF slope

The deployed Space used 288/72/18/864 and built its 15M features on 288 bars
only; that is narrower than the measured backtest and left the first day of
every window warm-up-degraded. This module is the single source of truth for
those windows; live_bot and fast_parity both import it.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

# ── THE windows (bars). Change here and both live and backtest change. ──────
CONTEXT = {
    "primary_warmup_bars": 384,   # 15M loaded before feature build
    "primary_bars": 288,          # 15M handed to the selector (3 days)
    "h1_bars": 96,                # 1H  (4 days)
    "h4_bars": 24,                # 4H  (4 days)
    "m5_bars": 864,               # 5M  (3 days)
}


def _norm(df: Optional[pd.DataFrame], as_of=None) -> Optional[pd.DataFrame]:
    """Normalise an OHLC frame and cut it causally at ``as_of``."""
    if df is None or len(df) == 0:
        return None
    d = df.copy()
    if "datetime" not in d.columns:
        d = d.reset_index()
        if "datetime" not in d.columns:
            d = d.rename(columns={d.columns[0]: "datetime"})
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True, errors="coerce")
    d = d.dropna(subset=["datetime"])
    d = d.drop_duplicates(subset="datetime", keep="first")
    d = d.sort_values("datetime")
    if as_of is not None:
        d = d[d["datetime"] <= pd.Timestamp(as_of)]
    return d.reset_index(drop=True)


def compute_htf_slope(df_primary: pd.DataFrame, df_htf: pd.DataFrame) -> pd.Series:
    """Legacy HTF slope chain — identical to backtest.prepare_data."""
    from .data_loader import align_htf_to_primary
    from .utils import rolling_lr_slope_pct, rolling_pct_rank

    htf_close_aligned = align_htf_to_primary(df_primary, df_htf)
    htf_series = pd.Series(htf_close_aligned, index=df_primary.index).ffill()
    htf_slope_raw = rolling_lr_slope_pct(htf_series, window=20)
    htf_slope_pct = rolling_pct_rank(htf_slope_raw, window=200)
    return htf_slope_pct.fillna(0.5)


def prepare_live_context(df_15m: pd.DataFrame,
                         df_1h: pd.DataFrame,
                         df_4h: Optional[pd.DataFrame] = None,
                         df_5m: Optional[pd.DataFrame] = None,
                         as_of=None,
                         logger=None,
                         snapshot_bars=None,
                         state_horizon_bars=None,
                         keep_full_frame=False) -> Optional[tuple]:
    """
    Build the exact frame the selector consumes.

    Returns ``(df_15m_processed, htf_slope_series)`` or ``None`` when there is
    not enough history. ``as_of`` is the decision bar's close time; pass it in
    both live (latest closed bar) and backtest (each decision bar).
    """
    from .perception import build_perception
    from .regime import build_regime
    from .config import PERCEPTION as PCFG

    def log(level, msg, *a):
        if logger is not None:
            getattr(logger, level)(msg, *a)

    c = CONTEXT
    d15 = _norm(df_15m, as_of)
    d1h = _norm(df_1h, as_of)
    if d15 is None or d1h is None or len(d15) == 0:
        return None

    # warm-up window: features are built with history behind every kept bar
    d15 = d15.tail(c["primary_warmup_bars"]).copy()
    d1h = d1h.tail(c["h1_bars"]).copy()

    if len(d15) < PCFG["warmup_bars"]:
        log("warning", "[Engine] Insufficient 15M bars: %s < %s",
            len(d15), PCFG["warmup_bars"])
        return None

    log("info", "[Engine] Context window: 15M %s/%s, 1H %s, 4H %s, 5M %s (as_of=%s)",
        len(d15), c["primary_bars"], len(d1h), c["h4_bars"], c["m5_bars"], as_of)

    d15 = build_perception(d15)
    d15 = build_regime(d15)

    # the selector sees the trimmed window; features above were built on warm-up
    if not keep_full_frame and len(d15) > c["primary_bars"]:
        d15 = d15.tail(c["primary_bars"]).reset_index(drop=True)

    d4 = _norm(df_4h, as_of)
    d5 = _norm(df_5m, as_of)
    if d4 is not None:
        d4 = d4.tail(c["h4_bars"]).copy()
    if d5 is not None:
        d5 = d5.tail(c["m5_bars"]).copy()

    if d4 is not None and d5 is not None and len(d4) and len(d5):
        try:
            from .mtf import MultiTimeframeEngine
            mtf = MultiTimeframeEngine()
            tf_processed = mtf.preprocess({"4H": d4, "1H": d1h,
                                           "15M": d15, "5M": d5})
            d15 = mtf.align_to_primary(d15, tf_processed)
            n_cols = sum(1 for x in d15.columns if x.startswith("mtf_"))
            log("info", "[Engine] MTF: %s context columns attached (4H + 1H + 5M).",
                n_cols)
        except Exception as e:
            log("warning", "[Engine] MTF skipped: %s — continuing without MTF context.", e)
    else:
        log("warning", "[Engine] 4H or 5M missing — running without MTF context.")

    htf_slope = compute_htf_slope(d15, d1h)

    # causal structural spine — reads only closed bars
    try:
        from .trend_spine import attach_trend_spine
        d15 = attach_trend_spine(d15, d1h, d4, d5)
    except Exception as e:
        log("warning", "[Engine] Trend spine skipped: %s — regime read retained.", e)

    # additive enhancement layer (CRT/MSNR/SMC/HTF-open + key-level registry)
    try:
        from . import enhancement as _E
        if _E.enabled():
            registry = None
            try:
                from .key_level_registry import KeyLevelRegistry
                registry = KeyLevelRegistry(
                    max_levels=200,
                    max_age_bars=int(state_horizon_bars)
                                  if state_horizon_bars else 500)
            except ImportError:
                registry = None
            if registry is not None and snapshot_bars:
                registry._snapshots = dict.fromkeys(snapshot_bars)
            _h4 = d4.set_index("datetime") if d4 is not None and len(d4) else None
            _m5 = d5.set_index("datetime") if d5 is not None and len(d5) else None
            _E.build_enhancement(d15, _h4, _m5, htf_slope, registry=registry)
            globals()["LAST_REGISTRY"] = registry
            n_enh = sum(1 for x in d15.columns
                        if x.startswith(("htf4", "crt_", "narr", "narrative",
                                         "nb_", "na_")))
            log("info", "[Engine] Enhancement layer: %s columns attached.", n_enh)
    except Exception as e:
        log("warning", "[Engine] Enhancement layer skipped: %s — baseline engine.", e)

    return d15, htf_slope


def last_registry():
    """KeyLevelRegistry built by the most recent prepare_live_context call."""
    return globals().get("LAST_REGISTRY")
