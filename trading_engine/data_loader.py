"""
data_loader.py — Load and validate OHLCV data from CSV files.
Supports the cached CSV format from both the attached_assets and cache directories.
Also supports live fetching from Twelve Data API with parallel multi-key fetching.
"""

import os
import time
import logging
import threading
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple
from pathlib import Path

from . import config as cfg

logger = logging.getLogger(__name__)


# ─── CSV LOADING ──────────────────────────────────────────────────────────────

def load_csv(filepath: str) -> pd.DataFrame:
    """
    Load OHLCV data from a CSV file.
    Handles both 'datetime' and index-as-datetime formats.
    Returns sorted, validated DataFrame with UTC datetime index.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    logger.info(f"Loading {filepath}")

    # Try reading with datetime column first
    # Delimiter resolution (Sep 25): TwelveData exports sometimes arrive
    # semicolon-delimited (the sep8/sep9/sep10 cache era). Try the sniffer
    # first, then explicit ';' and ',', and accept the first parse that
    # actually yields the OHLC columns — a wrong sniff returns a single
    # mangled column WITHOUT raising, so it must be validated explicitly.
    df = None
    for _sep, _engine in ((None, "python"), (";", "c"), (",", "c")):
        try:
            _cand = pd.read_csv(filepath, low_memory=False, sep=_sep, engine=_engine)
            _cols = {c.lower().strip() for c in _cand.columns}
            if {"open", "high", "low", "close"}.issubset(_cols):
                df = _cand
                break
        except Exception:
            continue
    if df is None:
        df = pd.read_csv(filepath, low_memory=False)
    df.columns = [c.lower().strip() for c in df.columns]

    # Identify datetime column
    dt_col = None
    for candidate in ["datetime", "date", "time", "timestamp"]:
        if candidate in df.columns:
            dt_col = candidate
            break

    if dt_col is None:
        # Try the first column
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        df.columns = [c.lower().strip() for c in df.columns]
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
        df.index.name = "datetime"
    else:
        df[dt_col] = pd.to_datetime(df[dt_col], utc=True, errors="coerce")
        df = df.set_index(dt_col)
        df.index.name = "datetime"

    # Ensure numeric OHLCV columns
    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' missing from {filepath}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "volume" not in df.columns:
        df["volume"] = np.nan
    else:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = _validate_ohlc(df)

    logger.info(f"  Loaded {len(df)} bars | {df.index[0]} → {df.index[-1]}")
    return df


def _validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where OHLC integrity is violated."""
    before = len(df)
    mask = (
        (df["open"]  > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0) &
        (df["high"]  >= df["open"])  & (df["high"] >= df["close"]) &
        (df["low"]   <= df["open"])  & (df["low"]  <= df["close"])
    )
    df = df[mask].copy()
    dropped = before - len(df)
    if dropped > 0:
        logger.warning(f"  Dropped {dropped} invalid OHLC rows")
    return df


def filter_date_range(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Filter DataFrame to [start, end] inclusive."""
    s = pd.Timestamp(start, tz="UTC")
    e = pd.Timestamp(end,   tz="UTC") + pd.Timedelta(days=1)
    return df[(df.index >= s) & (df.index < e)].copy().reset_index()


# ─── MULTI-TF LOADER ──────────────────────────────────────────────────────────

def load_data(
    start: str = None,
    end: str   = None,
    primary_file: str  = None,
    htf_file: str      = None,
    verbose: bool      = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load primary (15min) and HTF (1h) DataFrames.
    Returns (df_primary, df_htf).

    Falls back through several file path candidates automatically.
    """
    start = start or cfg.INSAMPLE_START
    end   = end   or cfg.INSAMPLE_END

    primary_candidates = [
        primary_file,
        cfg.DATA_FILE_15MIN,
        "attached_assets/ltr_cache_XAUUSD_15min_1784085813549.csv",
        cfg.DATA_FILE_5MIN_FALLBACK,
        "attached_assets/cache/XAU_USD_5min_2024-01-01_2026-5-31.csv",
        # cache/ directory (when run from trading_project/)
        "ltr_cache_XAUUSD_15min_1784085813549_(1)_1784337426789.csv",
        "ltr_cache_XAUUSD_15min_1784085813549_1784271759192_1784337427056.csv",
        "cache/XAU_USD_5min_2024-01-01_2026-5-31.csv",
    ]
    htf_candidates = [
        htf_file,
        cfg.DATA_FILE_1H,
        "attached_assets/ltr_cache_XAUUSD_1h_1784085813647.csv",
        "attached_assets/cache/XAU_USD_1h_2024-01-01_2026-5-31.csv",
        # cache/ directory (when run from trading_project/)
        "cache/XAU_USD_1h_2024-01-01_2026-5-31.csv",
    ]

    def _load_with_fallback(candidates, label):
        for path in candidates:
            if path and Path(path).exists():
                return load_csv(path)
        raise FileNotFoundError(
            f"No {label} data file found. Tried: {[c for c in candidates if c]}"
        )

    df_primary = _load_with_fallback(primary_candidates, "primary")
    df_htf     = _load_with_fallback(htf_candidates, "HTF")

    # Filter to date range
    df_primary = filter_date_range(df_primary, start, end)
    df_htf     = filter_date_range(df_htf,     start, end)

    if verbose:
        print(f"\n{'='*60}")
        print(f"DATA LOADER — {cfg.SYMBOL}")
        print(f"Range: {start} -> {end}")
        print(f"{'='*60}")
        print(f"Primary TF: {len(df_primary)} bars  [{df_primary['datetime'].iloc[0]} -> {df_primary['datetime'].iloc[-1]}]")
        print(f"HTF:        {len(df_htf)} bars  [{df_htf['datetime'].iloc[0]} -> {df_htf['datetime'].iloc[-1]}]")

    return df_primary, df_htf


# ─── HTF ALIGNMENT ────────────────────────────────────────────────────────────

def align_htf_to_primary(df_primary: pd.DataFrame, df_htf: pd.DataFrame) -> pd.Series:
    """
    For each primary-TF bar, find the corresponding HTF close.
    Returns a Series aligned to df_primary's index.

    Uses merge_asof to find the last HTF bar at or before each primary bar.
    This is fully forward-fill safe (no lookahead).
    """
    if "datetime" not in df_primary.columns:
        # datetime is the index
        prim = df_primary.reset_index()
    else:
        prim = df_primary.copy()

    htf = df_htf.copy()
    if "datetime" not in htf.columns:
        htf = htf.reset_index()

    prim_dt = pd.to_datetime(prim["datetime"], utc=True)
    htf_dt  = pd.to_datetime(htf["datetime"],  utc=True)

    htf_sorted = htf[["datetime", "close"]].copy()
    htf_sorted["datetime"] = htf_dt
    htf_sorted = htf_sorted.sort_values("datetime")

    prim_sorted = prim[["datetime"]].copy()
    prim_sorted["datetime"] = prim_dt
    prim_sorted = prim_sorted.sort_values("datetime")

    merged = pd.merge_asof(
        prim_sorted,
        htf_sorted.rename(columns={"close": "htf_close"}),
        on="datetime",
        direction="backward"
    )

    return merged["htf_close"].values


# ─── LIVE FETCH (optional, uses API keys from config) ─────────────────────────

def fetch_from_api(
    symbol: str,
    interval: str,
    start: str,
    end: str,
) -> Optional[pd.DataFrame]:
    """
    Fetch OHLCV data from Twelve Data API with parallel multi-key fetching.
    Returns None on failure. Used only when cached CSV is unavailable.
    """
    try:
        import requests
    except ImportError:
        logger.error("requests not installed — cannot fetch live data")
        return None

    api_keys = cfg.API["api_keys"]
    base_url = cfg.API["base_url"]
    max_ret  = cfg.API["max_retries"]
    delay    = cfg.API["retry_delay_s"]

    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt   = datetime.strptime(end,   "%Y-%m-%d").replace(hour=23, minute=59)

    # Estimate segments needed
    total_min  = (end_dt - start_dt).total_seconds() / 60
    interval_m = {"1min": 1, "5min": 5, "15min": 15, "30min": 30,
                  "1h": 60, "4h": 240, "1day": 1440}.get(interval, 15)
    est_bars   = int(total_min / interval_m * 0.6)   # ~60% of calendar time is trading
    n_segs     = max(1, min(len(api_keys), (est_bars // cfg.API["output_size"]) + 1))

    seg_total  = (end_dt - start_dt).total_seconds() / n_segs
    segments   = [
        (start_dt + timedelta(seconds=i * seg_total),
         start_dt + timedelta(seconds=(i + 1) * seg_total if i < n_segs - 1 else (end_dt - start_dt).total_seconds()))
        for i in range(n_segs)
    ]

    results = [None] * n_segs

    def _fetch(idx, seg_s, seg_e, key):
        params = dict(
            symbol=symbol, interval=interval,
            start_date=seg_s.strftime("%Y-%m-%d %H:%M:%S"),
            end_date=seg_e.strftime("%Y-%m-%d %H:%M:%S"),
            outputsize=cfg.API["output_size"],
            timezone="UTC", format="JSON", apikey=key,
        )
        time.sleep(idx * 0.5)
        for attempt in range(max_ret):
            try:
                r = requests.get(base_url, params=params, timeout=30)
                r.raise_for_status()
                data = r.json()
                if data.get("status") == "error":
                    logger.error(f"API error: {data.get('message')}")
                    return
                vals = data.get("values", [])
                if not vals:
                    results[idx] = pd.DataFrame()
                    return
                df = pd.DataFrame(vals)
                df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
                df = df.set_index("datetime")
                for col in ["open", "high", "low", "close"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                results[idx] = df.sort_index()
                return
            except Exception as ex:
                logger.warning(f"Segment {idx} attempt {attempt+1}: {ex}")
                time.sleep(delay * (attempt + 1))

    threads = [
        threading.Thread(target=_fetch, args=(i, seg_s, seg_e, api_keys[i % len(api_keys)]))
        for i, (seg_s, seg_e) in enumerate(segments)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    valid = [r for r in results if r is not None and len(r) > 0]
    if not valid:
        return None

    df = pd.concat(valid).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return _validate_ohlc(df.reset_index())
