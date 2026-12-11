"""Range fetch for probe data: Twelve Data OHLC, chunked and key-rotated.

Covers the September-November 2026 audit window plus the original two
weeks.  The 5M/15M ranges are larger than one vendor response, so each
timeframe is fetched in bounded date chunks and merged; output stays in the
same `probe_data/<window>/XAUUSD_<tf>.csv` layout the replay already reads.
Keys are read from config and never printed.
"""
from __future__ import annotations
import sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests
from trading_engine import config as cfg

RANGES = {
    # warm-up starts in August so 1 September has a full 384-bar 15M context;
    # the replay window itself is September-November.
    "q4_2026": ("2026-08-01", "2026-11-26"),
    "nov_last_week": ("2026-11-08", "2026-11-22"),
    "sep_last_week": ("2026-09-13", "2026-09-27"),
}
TFS = ("15min", "1h", "4h", "5min")
# Vendor outputsize cap is 5000.  Stay well below it so a missing weekend
# cannot silently truncate the end of a chunk.
CHUNK_DAYS = {"15min": 10, "5min": 3, "1h": 60, "4h": 180}
OUT = Path("probe_data")
RATE_SECONDS = 2.0

_PACE_LOCK = threading.Lock()
_LAST_CALL = [0.0]
_KEY_LOCK = threading.Lock()
_KEYS = list(dict.fromkeys(cfg.API["api_keys"]))
_KEY_I = [0]


def _next_key() -> str:
    with _KEY_LOCK:
        k = _KEYS[_KEY_I[0] % len(_KEYS)]
        _KEY_I[0] += 1
        return k


def _pace(extra: float = 0.0) -> None:
    """Keep the aggregate request rate under the vendor per-key allowance."""
    with _PACE_LOCK:
        now = time.monotonic()
        wait = _LAST_CALL[0] + RATE_SECONDS + extra - now
        if wait > 0:
            time.sleep(wait)
            now = time.monotonic()
        _LAST_CALL[0] = now


def _chunks(start: str, end: str, days: int):
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    while s < e:
        nxt = min(e, s + pd.Timedelta(days=days))
        yield s.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        s = nxt


def _fetch_chunk(interval: str, start: str, end: str) -> pd.DataFrame:
    last_msg = "failed"
    for attempt in range(8):
        key = _next_key()
        # The vendor currently publishes through 2026-11-26 12:00 UTC; a query
        # that reaches past that returns HTTP 400 and loses the whole series.
        _end = f"{end} 23:59:59"
        if pd.Timestamp(end) >= pd.Timestamp("2026-11-26"):
            _end = "2026-11-26 12:00:00"
        params = dict(symbol="XAU/USD", interval=interval,
                      start_date=f"{start} 00:00:00",
                      end_date=_end, outputsize=5000,
                      timezone="UTC", format="JSON", apikey=key)
        try:
            _pace()
            r = requests.get(cfg.API["base_url"], params=params, timeout=90)
            if r.status_code == 429:
                last_msg = "http 429"
                _pace(12.0)
                continue
            r.raise_for_status()
            d = r.json()
            if d.get("status") == "error":
                last_msg = str(d.get("message"))[:180]
                low = last_msg.lower()
                if "limit" in low or "credits" in low or "too many" in low:
                    _pace(15.0)
                    continue
                time.sleep(2 * (attempt + 1))
                continue
            vals = d.get("values", [])
            if not vals:
                return pd.DataFrame()
            df = pd.DataFrame(vals)
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            for c in ("open", "high", "low", "close"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.dropna(subset=["open", "high", "low", "close"])
            df = df.sort_values("datetime").drop_duplicates("datetime", keep="first")
            cols = ["datetime", "open", "high", "low", "close"]
            if "volume" in df.columns and df["volume"].notna().any():
                cols.append("volume")
            return df[cols]
        except Exception as exc:
            last_msg = f"{type(exc).__name__}: {exc}"[:180]
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{interval} {start}..{end}: {last_msg}")


def fetch_series(name: str, tf: str, start: str, end: str) -> tuple[str, int, str]:
    out = OUT / name / f"XAUUSD_{tf}.csv"
    if out.exists():
        try:
            old = pd.read_csv(out)
            old["datetime"] = pd.to_datetime(old["datetime"], utc=True)
            if (old["datetime"].min() <= pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=1)
                    and old["datetime"].max() >= pd.Timestamp(end, tz="UTC") - pd.Timedelta(days=1)):
                return (tf, len(old), f"cached {old.datetime.iloc[0]} -> {old.datetime.iloc[-1]}")
        except Exception:
            pass
    parts = []
    for a, b in _chunks(start, end, CHUNK_DAYS[tf]):
        try:
            d = _fetch_chunk(tf, a, b)
        except Exception as exc:
            return (tf, 0, str(exc))
        if not d.empty:
            parts.append(d)
    if not parts:
        return (tf, 0, "empty")
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("datetime").drop_duplicates("datetime", keep="first")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return (tf, len(df), f"{df.datetime.iloc[0]} -> {df.datetime.iloc[-1]}")


def main():
    print(f"keys available: {len(_KEYS)}")
    jobs = [(name, tf, start, end)
            for name, (start, end) in RANGES.items()
            for tf in TFS]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_series, *j): j for j in jobs}
        for f in as_completed(futs):
            name, tf, _s, _e = futs[f]
            try:
                _tf, n, msg = f.result()
                print(f"{name:14s} {tf:6s} {n:6d} {msg}", flush=True)
            except Exception as exc:
                print(f"{name:14s} {tf:6s} FAILED {exc}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())