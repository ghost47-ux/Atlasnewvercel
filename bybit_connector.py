"""
bybit_connector.py — Bybit V5 live market data adapter for XAUUSD+.

Responsibilities:
  • Fetch OHLCV candles from Bybit V5 REST API for XAUUSD+.
  • Support 15M, 1H, 4H, 5M timeframes.
  • Write cache CSV files in the format expected by the trading engine's
    data_loader.load_csv() — columns: datetime (UTC), open, high, low, close, volume.
  • Maintain rolling windows: keep the most recent N bars, drop stale data.
  • Never modify any engine logic — this is a pure data adapter.

Fallback strategy (in order):
  1. Bybit V5 REST API — category=linear, symbol=XAUUSD+
  2. Twelve Data API   — XAU/USD via twelvedata_connector.py
  3. Existing cache    — stale but keeps the analysis loop alive

Bybit V5 API reference:
  GET /v5/market/kline
  Parameters:
    category  — "linear" for USDT perpetuals / TradFi CFDs
    symbol    — "XAUUSD+"  (Bybit TradFi Gold CFD)
    interval  — "5" | "15" | "60" | "240"
    start     — start timestamp (ms)
    end       — end timestamp (ms)
    limit     — max 1000 candles per request

Response list fields (per candle, newest first):
  [startTime_ms, open, high, low, close, volume, turnover]
"""

from __future__ import annotations

import os
import time
import logging
import threading
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ─── CONSTANTS ────────────────────────────────────────────────────────────────

BYBIT_BASE_URL = "https://api.bybit.com"
BYBIT_KLINE    = "/v5/market/kline"

# TradFi symbol — Bybit API does NOT accept the UI display name "XAUUSD+".
# Tight-Spread Mode accounts use "XAUUSD"; Zero-Fee Mode accounts use "XAUUSD.s".
# The connector auto-detects which is active on first successful fetch.
SYMBOL_TIGHT   = "XAUUSD"     # Tight-Spread / ECN mode (most common)
SYMBOL_ZEROFEE = "XAUUSD.s"   # Zero-Fee mode
SYMBOL         = "XAUUSD"     # Start with Tight-Spread; auto-switches if needed
CATEGORY       = "linear"     # TradFi routes through the standard linear category

# Runtime-detected working symbol (updated after first successful fetch)
_detected_symbol: str = SYMBOL_TIGHT
_symbol_detected: bool = False

# Engine TF → Bybit interval string
TF_MAP = {
    "15min": "15",
    "1h":    "60",
    "4h":    "240",
    "5min":  "5",
}

# Engine TF → cache filename pattern
# Vercel serverless: the deploy filesystem is read-only; cache lives in /tmp
# (env-configurable so research and live can point it anywhere).
_CACHE_ROOT = os.environ.get("ATLAS_CACHE_DIR", "cache").rstrip("/")
os.makedirs(_CACHE_ROOT, exist_ok=True)
CACHE_FILE_MAP = {
    "15min": f"{_CACHE_ROOT}/XAU_USD_15min_live.csv",
    "1h":    f"{_CACHE_ROOT}/XAU_USD_1h_live.csv",
    "4h":    f"{_CACHE_ROOT}/XAU_USD_4h_live.csv",
    "5min":  f"{_CACHE_ROOT}/XAU_USD_5min_live.csv",
}

# How many bars of history to maintain per timeframe
# Engine needs 200 bars for percentile windows + 60 for warm-up
ROLLING_WINDOW = {
    "15min": 4000,   # ~40 trading days
    "1h":    1000,
    "4h":    500,
    "5min":  5000,
}

# Bybit max per request
MAX_LIMIT = 1000

# Retry settings
MAX_RETRIES   = 3
RETRY_DELAY_S = 2.0

# Scheduled hydration and manual Gradio actions may overlap.  Serialize cache
# publication so the engine only reads complete snapshots.
_CACHE_LOCK = threading.RLock()


def _get_api_key() -> str:
    return os.environ.get("BYBIT_API_KEY", "")


def _get_secret() -> str:
    return os.environ.get("BYBIT_SECRET_KEY", "")


# ─── SYMBOL AUTO-DETECTION ────────────────────────────────────────────────────

def _probe_symbol(symbol_candidate: str, interval: str = "15") -> bool:
    """
    Test whether a given TradFi symbol is valid on this account.
    Returns True if the API responds with candle data (retCode=0, list non-empty).
    Never retries on failure — this is a cheap one-shot probe.
    """
    url = BYBIT_BASE_URL + BYBIT_KLINE
    params = {
        "category": CATEGORY,
        "symbol":   symbol_candidate,
        "interval": interval,
        "limit":    1,
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 403:
            # Geo-blocked — cannot probe from this environment.
            # Caller will fall through to Twelve Data.
            return False
        resp.raise_for_status()
        data = resp.json()
        if data.get("retCode") != 0:
            return False
        return len(data.get("result", {}).get("list", [])) > 0
    except Exception:
        return False


def _resolve_symbol() -> str:
    """
    Return the working Bybit symbol for this account's fee mode.

    Priority:
      1. Already detected this session → return cached value.
      2. Env var BYBIT_TRADFI_SYMBOL → use explicitly (e.g. "XAUUSD.s").
      3. Probe XAUUSD  (Tight-Spread / ECN mode).
      4. Probe XAUUSD.s (Zero-Fee mode).
      5. Default to XAUUSD (connector will fall back to Twelve Data anyway).
    """
    global _detected_symbol, _symbol_detected

    if _symbol_detected:
        return _detected_symbol

    # Explicit override via env var (e.g. set BYBIT_TRADFI_SYMBOL=XAUUSD.s)
    env_sym = os.environ.get("BYBIT_TRADFI_SYMBOL", "").strip()
    if env_sym:
        _detected_symbol = env_sym
        _symbol_detected = True
        logger.info(f"[Bybit] Using symbol from env: {_detected_symbol}")
        return _detected_symbol

    # Auto-probe
    logger.info("[Bybit] Probing TradFi symbol (XAUUSD vs XAUUSD.s) ...")
    for candidate in [SYMBOL_TIGHT, SYMBOL_ZEROFEE]:
        if _probe_symbol(candidate):
            _detected_symbol = candidate
            _symbol_detected = True
            logger.info(f"[Bybit] ✅ Symbol detected: {_detected_symbol}")
            return _detected_symbol

    # Could not confirm either — Bybit likely geo-blocked from this IP.
    # Twelve Data fallback will handle data; keep default for executor.
    logger.warning(
        "[Bybit] Symbol probe inconclusive (possible geo-block). "
        f"Using default: {SYMBOL_TIGHT}. Twelve Data fallback is active."
    )
    _detected_symbol = SYMBOL_TIGHT
    _symbol_detected = True
    return _detected_symbol


# ─── FETCH ────────────────────────────────────────────────────────────────────

def fetch_candles(
    interval_key: str,
    n_bars: int = 2000,
) -> Optional[pd.DataFrame]:
    """
    Fetch the most recent `n_bars` closed candles for XAU/USD at the given interval.

    Uses the auto-detected TradFi symbol (XAUUSD or XAUUSD.s depending on account
    fee mode). The broken "XAUUSD+" display name is never sent to the API.

    Returns a DataFrame with columns [datetime (UTC), open, high, low, close, volume]
    sorted ascending (oldest first), ready for the engine's data_loader.

    Returns None on failure (caller will try Twelve Data fallback).
    """
    bybit_interval = TF_MAP.get(interval_key)
    if not bybit_interval:
        logger.error(f"[Bybit] Unknown interval key: {interval_key}")
        return None

    active_symbol = _resolve_symbol()

    all_candles: list[list] = []
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    pages_needed = max(1, int(np.ceil(n_bars / MAX_LIMIT)))

    for page in range(pages_needed):
        params = {
            "category": CATEGORY,
            "symbol":   active_symbol,
            "interval": bybit_interval,
            "end":      end_ms,
            "limit":    MAX_LIMIT,
        }

        data = _request_with_retry(params)
        if data is None:
            break

        # If symbol is wrong for this account, Bybit returns retCode 10001
        ret_code = data.get("retCode", -1)
        if ret_code == 10001:
            # Try the alternate symbol (flip between tight-spread and zero-fee)
            alt = SYMBOL_ZEROFEE if active_symbol == SYMBOL_TIGHT else SYMBOL_TIGHT
            logger.warning(
                f"[Bybit] retCode 10001 (invalid symbol) for {active_symbol}. "
                f"Switching to {alt} ..."
            )
            global _detected_symbol, _symbol_detected
            _detected_symbol = alt
            _symbol_detected = True
            active_symbol = alt
            params["symbol"] = active_symbol
            data = _request_with_retry(params)
            if data is None:
                break

        result_list = data.get("result", {}).get("list", [])
        if not result_list:
            break

        all_candles.extend(result_list)

        oldest_ms = int(result_list[-1][0])
        end_ms    = oldest_ms - 1

        if len(all_candles) >= n_bars:
            break

    if not all_candles:
        logger.warning(f"[Bybit] No candles returned for {interval_key} (symbol={active_symbol})")
        return None

    # Build DataFrame
    # Bybit response: [startTime_ms, open, high, low, close, volume, turnover]
    df = pd.DataFrame(all_candles, columns=[
        "ts_ms", "open", "high", "low", "close", "volume", "turnover"
    ])

    df["datetime"] = pd.to_datetime(df["ts_ms"].astype(float), unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[["datetime", "open", "high", "low", "close", "volume"]]
    df = df.sort_values("datetime").reset_index(drop=True)
    df = df.drop_duplicates(subset=["datetime"])

    # Drop the current (incomplete) candle — only use closed bars
    now_utc  = datetime.now(timezone.utc)
    # Determine the start of the current bar (floor to interval)
    interval_minutes = int(bybit_interval)
    current_bar_start = _floor_to_interval(now_utc, interval_minutes)
    df = df[df["datetime"] < current_bar_start]

    # Keep only the most recent n_bars
    df = df.tail(ROLLING_WINDOW.get(interval_key, n_bars)).reset_index(drop=True)

    logger.info(f"[Bybit] Fetched {len(df)} closed {interval_key} bars | "
                f"{df['datetime'].iloc[0]} → {df['datetime'].iloc[-1]}")
    return df


def _floor_to_interval(dt: datetime, interval_minutes: int) -> datetime:
    """Floor a datetime to the start of the current bar."""
    total_minutes = dt.hour * 60 + dt.minute
    floored_minutes = (total_minutes // interval_minutes) * interval_minutes
    return dt.replace(
        hour=floored_minutes // 60,
        minute=floored_minutes % 60,
        second=0,
        microsecond=0,
    )


def _request_with_retry(params: dict) -> Optional[dict]:
    """
    Make a Bybit API request with retry logic.

    Returns the full parsed JSON dict on any valid HTTP 200 response — including
    non-zero retCodes such as 10001 (invalid symbol). The caller inspects retCode
    and can switch symbols accordingly.

    Returns None only on network errors, timeouts, or HTTP 4xx/5xx.
    """
    url = BYBIT_BASE_URL + BYBIT_KLINE
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            ret_code = data.get("retCode", -1)
            if ret_code != 0:
                # Return the JSON so callers can inspect retCode (e.g. 10001 = bad symbol)
                logger.warning(f"[Bybit] retCode={ret_code}: {data.get('retMsg')} (symbol={params.get('symbol')})")
            return data
        except requests.exceptions.Timeout:
            logger.warning(f"[Bybit] Timeout on attempt {attempt+1}/{MAX_RETRIES}")
        except requests.exceptions.HTTPError as e:
            # 403 = geo-blocked — no point retrying
            logger.error(f"[Bybit] HTTP error: {e}")
            return None
        except Exception as e:
            logger.warning(f"[Bybit] Request error attempt {attempt+1}: {e}")

        if attempt < MAX_RETRIES - 1:
            time.sleep(RETRY_DELAY_S * (attempt + 1))

    logger.error("[Bybit] All retries exhausted.")
    return None


# ─── TWELVE DATA FALLBACK ─────────────────────────────────────────────────────

def _fetch_via_twelvedata(interval_key: str, n_bars: int) -> Optional[pd.DataFrame]:
    """
    Internal helper: try Twelve Data when Bybit fails.
    Returns DataFrame on success, None on failure.
    """
    try:
        from twelvedata_connector import fetch_candles_twelvedata
        logger.info(f"[Cache] Trying Twelve Data fallback for {interval_key} ...")
        df = fetch_candles_twelvedata(interval_key, n_bars=n_bars)
        if df is not None:
            logger.info(f"[Cache] Twelve Data fallback succeeded for {interval_key}.")
        return df
    except Exception as e:
        logger.warning(f"[Cache] Twelve Data fallback error for {interval_key}: {e}")
        return None


# ─── CACHE MANAGEMENT ─────────────────────────────────────────────────────────

def update_cache(interval_key: str, n_bars: int = 2000) -> Optional[str]:
    """Refresh one cache while preventing overlapping provider requests."""
    with _CACHE_LOCK:
        return _update_cache(interval_key, n_bars=n_bars)


def _update_cache(interval_key: str, n_bars: int = 2000) -> Optional[str]:
    """
    Fetch the latest candles and write/merge into the cache CSV.

    Source priority:
      1. Bybit V5 REST API
      2. Twelve Data API (automatic fallback when Bybit fails)
      3. Existing cache file (keeps analysis loop alive even if both sources fail)

    Merge strategy:
      1. Read existing cache (if any).
      2. Fetch fresh candles from best available source.
      3. Concatenate and deduplicate by datetime.
      4. Keep only the most recent ROLLING_WINDOW[interval_key] bars.
      5. Write back to the cache file.

    Returns the cache file path on success, None on failure.
    """
    cache_path = Path(CACHE_FILE_MAP.get(interval_key, f"cache/XAU_USD_{interval_key}_live.csv"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    existing_before = _read_cache(cache_path)
    before_latest = (
        existing_before["datetime"].max()
        if existing_before is not None and not existing_before.empty
        else None
    )
    logger.info(
        f"[Hydration] {interval_key}: last candle before hydration={before_latest}"
    )

    # ── Try Bybit first ───────────────────────────────────────────────────────
    fresh = fetch_candles(interval_key, n_bars=n_bars)

    # ── Twelve Data fallback ──────────────────────────────────────────────────
    if fresh is None:
        fresh = _fetch_via_twelvedata(interval_key, n_bars)

    # ── Both failed — keep existing cache ────────────────────────────────────
    if fresh is None:
        logger.warning(
            f"[Cache] All sources failed for {interval_key} — "
            "keeping existing cache to preserve analysis loop."
        )
        return str(cache_path) if cache_path.exists() else None

    with _CACHE_LOCK:
        # Reload after the network request so an older in-flight fetch cannot
        # overwrite a newer cache snapshot.
        existing = _read_cache(cache_path)
        if existing is None:
            existing = pd.DataFrame(columns=fresh.columns)

        rows_before = len(existing)
        existing_times = set(existing["datetime"].dropna())
        fresh_times = set(fresh["datetime"].dropna())
        new_timestamps = fresh_times - existing_times

        # Providers may revise the most recent closed candle.  Keep the fresh
        # duplicate, not the old cached row, so OHLC values cannot go stale.
        combined = (
            pd.concat([existing, fresh], ignore_index=True)
            .sort_values("datetime")
            .drop_duplicates(subset=["datetime"], keep="last")
        )
        logger.info(
            f"[Cache] {interval_key}: existing={rows_before} bars, "
            f"fresh={len(fresh)} bars fetched, "
            f"new candles appended={len(new_timestamps)}, "
            f"revised candles replaced={len(fresh_times & existing_times)}"
        )

        max_bars = ROLLING_WINDOW.get(interval_key, n_bars)
        rows_before_trim = len(combined)
        combined = combined.tail(max_bars).reset_index(drop=True)
        rows_trimmed = rows_before_trim - len(combined)
        logger.info(
            f"[Cache] {interval_key}: trimmed={rows_trimmed} bars "
            f"(rolling window={max_bars})"
        )

        latest_dt = combined["datetime"].iloc[-1] if len(combined) > 0 else None
        logger.info(
            f"[Cache] {interval_key}: DataFrame length after refresh={len(combined)} | "
            f"last candle after hydration={latest_dt}"
        )

        # Atomic publication prevents load_csv from reading a partial file.
        tmp_path = cache_path.with_name(
            f".{cache_path.name}.tmp-{os.getpid()}-{threading.get_ident()}"
        )
        try:
            combined.to_csv(tmp_path, index=False)
            os.replace(tmp_path, cache_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        logger.info(f"[Cache] {interval_key}: cache file written={cache_path}")
    return str(cache_path)


def _read_cache(cache_path: Path) -> Optional[pd.DataFrame]:
    """Read one cache snapshot with normalized UTC timestamps."""
    if not cache_path.exists():
        return None
    try:
        df = pd.read_csv(cache_path)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df
    except Exception as e:
        logger.warning(f"[Cache] Could not read {cache_path}: {e}")
        return None


# ── Provider budget guard ────────────────────────────────────────────────────
# Twelve Data's free tier is 800 requests/day. Refreshing all four TFs every
# 5 minutes is ~1,150 requests/day and exhausted the keys, after which the 15M
# cache stops advancing, _handle_15m_close skips every cycle and the bot goes
# silent (the "no signal since Tuesday" failure). A timeframe is only refetched
# once its newest CLOSED bar has rolled: 15M 96 + 5M 288 + 1H 24 + 4H 6 = ~414
# requests/day, comfortably inside one key.
_TF_PERIOD_S = {"15min": 15 * 60, "5min": 5 * 60, "1h": 60 * 60, "4h": 4 * 60 * 60}


def _last_closed_bar_start(interval_key: str, now: Optional[datetime] = None) -> datetime:
    """Start time (UTC) of the most recent COMPLETED bar for that timeframe."""
    now = now or datetime.now(timezone.utc)
    period = _TF_PERIOD_S.get(interval_key, 900)
    epoch = int(now.timestamp())
    return datetime.fromtimestamp((epoch // period) * period - period, tz=timezone.utc)


def _market_open_at(t: datetime) -> bool:
    """Market-hours test for an arbitrary UTC instant (same rules as is_market_hours)."""
    wd = t.weekday()
    if wd == 5:
        return False
    if wd == 6:
        return t.hour >= 22
    if wd == 4:
        return t.hour < 22
    return True


def _market_reference_time(now: Optional[datetime] = None) -> datetime:
    """Clock used for "has the bar rolled?". While the market is shut this is
    the last instant it was open — otherwise every weekend would look like a
    missing bar and the bot would spend its whole API budget refetching a
    market that is not printing."""
    t = now or datetime.now(timezone.utc)
    if _market_open_at(t):
        return t
    for _ in range(4 * 24 * 4):          # at most 4 days of 15-minute steps
        t -= timedelta(minutes=15)
        if _market_open_at(t):
            return t
    return t


def _cache_is_current(interval_key: str, now: Optional[datetime] = None) -> bool:
    """True when the cache already holds the latest closed bar for the TF."""
    now = _market_reference_time(now)
    path = Path(CACHE_FILE_MAP.get(interval_key, ""))
    if not interval_key or not path.exists():
        return False
    try:
        df = _read_cache(path)
        if df is None or df.empty or "datetime" not in df.columns:
            return False
        latest = pd.to_datetime(df["datetime"], utc=True, errors="coerce").max()
        if latest is None or pd.isna(latest):
            return False
        return latest >= pd.Timestamp(_last_closed_bar_start(interval_key, now))
    except Exception:
        return False


def update_all_caches(force: bool = False) -> dict[str, Optional[str]]:
    """
    Update cache files for all four timeframes.

    Refetches a timeframe only when its newest closed bar has rolled over
    (`force=True` bypasses the check). Returns dict of interval_key → cache_path
    (or None on failure). Each timeframe independently falls back to Twelve
    Data if Bybit fails.
    """
    results = {}
    # Parallel refresh: each timeframe is an independent HTTP fetch; on a
    # serverless tick the wall-clock is the p95 of the four fetches, not
    # their sum (performance-parity requirement vs the always-on Space).
    import concurrent.futures as _cf
    with _cf.ThreadPoolExecutor(max_workers=4) as _pool:
        futs = {}
        for tf in ["15min", "1h", "4h", "5min"]:
            if not force and _cache_is_current(tf):
                results[tf] = str(Path(CACHE_FILE_MAP[tf]))
                logger.info(f"[Cache] {tf}: cache already holds the latest closed bar — no fetch (quota guard).")
                continue
            logger.info(f"[Cache] Refreshing {tf} ...")
            futs[_pool.submit(update_cache, tf)] = tf
        for fut, tf in futs.items():
            results[tf] = fut.result()
    return results


def get_cache_paths() -> dict[str, str]:
    """Return the expected cache file paths for all timeframes."""
    return {k: str(Path(v).resolve()) for k, v in CACHE_FILE_MAP.items()}


def get_latest_closed_15m_bar_time() -> Optional[datetime]:
    """
    Return the timestamp of the most recent closed 15M bar.
    Used by the live loop to detect when a new 15M candle has closed.
    """
    cache_path = Path(CACHE_FILE_MAP["15min"])
    if not cache_path.exists():
        return None
    try:
        df = pd.read_csv(cache_path, usecols=["datetime"])
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df["datetime"].max().to_pydatetime()
    except Exception as e:
        logger.warning(f"[Bybit] Could not read 15M cache: {e}")
        return None


def is_market_hours() -> bool:
    """
    Return True when the XAU/USD forex market is open.

    Gold (XAU/USD) trades on the OTC/forex market 24 hours a day, 5 days a week:
      Opens:  Sunday  22:00 UTC
      Closes: Friday  22:00 UTC
      Closed: Saturday 00:00 → Sunday 22:00 UTC (approx. 48-hour weekend gap)

    weekday() → 0=Mon 1=Tue 2=Wed 3=Thu 4=Fri 5=Sat 6=Sun
    """
    now = datetime.now(timezone.utc)
    wd  = now.weekday()

    if wd == 5:          # Saturday — always closed
        return False
    if wd == 6:          # Sunday — open only from 22:00 UTC onward
        return now.hour >= 22
    if wd == 4:          # Friday — closes at 22:00 UTC
        return now.hour < 22
    return True          # Mon–Thu — open all day


def is_session_open() -> bool:
    """
    Alias for is_market_hours() — session is now the full forex trading week.
    The previous 06:00–20:00 UTC window has been removed per user preference.
    Analysis runs continuously whenever the market is open.
    """
    return is_market_hours()
