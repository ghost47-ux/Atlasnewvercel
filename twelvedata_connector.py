"""
twelvedata_connector.py — Twelve Data API fallback for XAU/USD OHLCV data.

Used automatically when Bybit data fetch fails (geo-block, network error, etc.).
Fetches live OHLCV from Twelve Data using the API keys already in config.py.

Timing note: this module has no scheduling logic of its own — it is invoked
by bybit_connector.update_cache(), which live_bot's 15M trigger loop calls
exactly 5 seconds after each 15M UTC close. So whichever provider actually
serves the candle (Bybit or this Twelve Data fallback), the same post-close
buffer applies. This module only guarantees it never returns the still-forming
candle (see the `< current_bar_start` filter below); the "wait 5s after close"
timing itself lives in live_bot.py's scheduler, not here.

Writes cache files in the EXACT same format as bybit_connector.py so the
engine pipeline is completely unaffected — drop-in replacement.

Symbol: XAU/USD
Timeframes: 15min, 1h, 4h, 5min
"""

from __future__ import annotations

import time
import logging
import requests
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

TWELVE_DATA_BASE = "https://api.twelvedata.com/time_series"
SYMBOL = "XAU/USD"

# Engine TF → Twelve Data interval string
TF_MAP = {
    "15min": "15min",
    "1h":    "1h",
    "4h":    "4h",
    "5min":  "5min",
}

# Max single-request output size for Twelve Data free/paid keys
TWELVE_DATA_MAX_OUTPUT = 5000


def _get_api_keys() -> list[str]:
    """Load Twelve Data API keys from trading_engine config."""
    try:
        from trading_engine.config import API as API_CFG
        keys = API_CFG.get("api_keys", [])
        if keys:
            return keys
    except Exception as e:
        logger.warning(f"[TwelveData] Could not load keys from config: {e}")
    return []


def _floor_to_interval(dt: datetime, interval_minutes: int) -> datetime:
    """Floor a datetime to the start of the current bar (no lookahead)."""
    total_minutes = dt.hour * 60 + dt.minute
    floored_minutes = (total_minutes // interval_minutes) * interval_minutes
    return dt.replace(
        hour=floored_minutes // 60,
        minute=floored_minutes % 60,
        second=0,
        microsecond=0,
    )


def fetch_candles_twelvedata(
    interval_key: str,
    n_bars: int = 2000,
) -> Optional[pd.DataFrame]:
    """
    Fetch the most recent closed candles for XAU/USD at the given interval.

    Rotates through all configured Twelve Data API keys on failure.
    Returns a DataFrame: [datetime, open, high, low, close, volume] sorted
    ascending (oldest first), or None if all keys fail.
    """
    interval = TF_MAP.get(interval_key)
    if not interval:
        logger.error(f"[TwelveData] Unknown interval key: {interval_key}")
        return None

    api_keys = _get_api_keys()
    if not api_keys:
        logger.error("[TwelveData] No API keys available.")
        return None

    output_size = min(n_bars, TWELVE_DATA_MAX_OUTPUT)
    interval_minutes = {"15min": 15, "1h": 60, "4h": 240, "5min": 5}.get(interval_key, 15)

    for idx, key in enumerate(api_keys):
        try:
            params = {
                "symbol":     SYMBOL,
                "interval":   interval,
                "outputsize": output_size,
                "timezone":   "UTC",
                "format":     "JSON",
                "apikey":     key,
            }

            resp = requests.get(TWELVE_DATA_BASE, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") == "error":
                msg = data.get("message", "unknown")
                logger.warning(f"[TwelveData] API error (key {idx+1}/{len(api_keys)}): {msg}")
                if idx < len(api_keys) - 1:
                    time.sleep(0.5)
                continue

            values = data.get("values", [])
            if not values:
                logger.warning(f"[TwelveData] No values returned for {interval_key} (key {idx+1})")
                continue

            df = pd.DataFrame(values)
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            for col in ["open", "high", "low", "close"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            if "volume" in df.columns:
                df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
            else:
                df["volume"] = 0.0

            df = df[["datetime", "open", "high", "low", "close", "volume"]]
            df = df.sort_values("datetime").reset_index(drop=True)
            df = df.drop_duplicates(subset=["datetime"])

            # Drop the current (incomplete) candle — closed bars only
            now_utc = datetime.now(timezone.utc)
            current_bar_start = _floor_to_interval(now_utc, interval_minutes)
            df = df[df["datetime"] < current_bar_start]

            if df.empty:
                logger.warning(f"[TwelveData] Empty DataFrame after filtering for {interval_key}")
                continue

            logger.info(
                f"[TwelveData] Fetched {len(df)} closed {interval_key} bars via key {idx+1} | "
                f"{df['datetime'].iloc[0]} → {df['datetime'].iloc[-1]}"
            )
            return df

        except requests.exceptions.Timeout:
            logger.warning(f"[TwelveData] Timeout (key {idx+1}/{len(api_keys)}) for {interval_key}")
        except requests.exceptions.HTTPError as e:
            logger.error(f"[TwelveData] HTTP error (key {idx+1}): {e}")
        except Exception as e:
            logger.warning(f"[TwelveData] Error (key {idx+1}): {e}")

        if idx < len(api_keys) - 1:
            time.sleep(1.0)

    logger.error(f"[TwelveData] All {len(api_keys)} API keys exhausted for {interval_key}.")
    return None


def update_cache_twelvedata(
    interval_key: str,
    cache_file_map: dict,
    rolling_window: dict,
    n_bars: int = 2000,
) -> Optional[str]:
    """
    Fetch from Twelve Data and write/merge into the cache CSV.

    Uses the same cache file paths as bybit_connector for drop-in compatibility.
    Returns the cache file path on success, None on failure.
    """
    cache_path = Path(cache_file_map.get(interval_key, f"cache/XAU_USD_{interval_key}_live.csv"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    fresh = fetch_candles_twelvedata(interval_key, n_bars=n_bars)
    if fresh is None:
        logger.warning(f"[TwelveData] Fetch failed for {interval_key} — keeping existing cache.")
        return str(cache_path) if cache_path.exists() else None

    # Merge with existing cache (preserve history)
    if cache_path.exists():
        try:
            existing = pd.read_csv(cache_path)
            existing["datetime"] = pd.to_datetime(existing["datetime"], utc=True)
            combined = pd.concat([existing, fresh], ignore_index=True)
        except Exception as e:
            logger.warning(f"[TwelveData] Could not read existing cache: {e} — using fresh data only.")
            combined = fresh
    else:
        combined = fresh

    combined = combined.sort_values("datetime").drop_duplicates(subset=["datetime"])
    max_bars = rolling_window.get(interval_key, n_bars)
    combined = combined.tail(max_bars).reset_index(drop=True)

    combined.to_csv(cache_path, index=False)
    logger.info(f"[TwelveData] {interval_key} cache updated: {len(combined)} bars → {cache_path}")
    return str(cache_path)
