"""Fetch Sep 8, 2026 + context data from TwelveData for the parity backtest."""
import warnings
warnings.filterwarnings('ignore')
import sys, time, json
import urllib.request, urllib.parse
sys.stdout.reconfigure(encoding='utf-8')

import polars as pl
print(f"polars {pl.__version__} loaded")

sys.path.insert(0, '.')
from trading_engine.config import API

KEYS = API["api_keys"]
BASE = API["base_url"]
KEY_IDX = 0

def td_fetch(interval, start, end, symbol="XAU/USD"):
    global KEY_IDX
    for attempt in range(len(KEYS) * 2):
        key = KEYS[KEY_IDX % len(KEYS)]
        params = {
            "symbol": symbol, "interval": interval,
            "start_date": start, "end_date": end,
            "format": "CSV", "timezone": "UTC",
            "outputsize": 5000, "apikey": key,
        }
        url = BASE + "?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read().decode('utf-8')
            if data.lstrip().startswith("{"):
                # JSON error — maybe rate limit, rotate key
                try:
                    err = json.loads(data)
                    code = err.get("code", 0)
                except Exception:
                    code = 0
                print(f"  [{interval}] key#{KEY_IDX % len(KEYS)} error: {data[:120]}")
                KEY_IDX += 1
                time.sleep(1.0)
                continue
            return data
        except Exception as e:
            print(f"  [{interval}] fetch fail: {e}")
            KEY_IDX += 1
            time.sleep(1.0)
    return None

def save_csv(raw, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(raw)
    # Verify with polars fast parse
    df = pl.read_csv(path)
    print(f"  saved {path}: {df.height} rows")
    return df.height

# Context: 20 days back for 15M (parity with live 4000-bar window), extra for 4H/1H
TARGET = "2026-09-08"
CTX_15M_START = "2026-08-19"
CTX_4H_START  = "2026-06-01"
END = "2026-09-09"

t0 = time.time()
jobs = [
    ("15min", CTX_15M_START, END, "cache/sep8_15m.csv"),
    ("1h",    CTX_4H_START, END, "cache/sep8_1h.csv"),
    ("4h",    "2026-05-01",  END, "cache/sep8_4h.csv"),
    ("5min",  "2026-08-29",  END, "cache/sep8_5m.csv"),
]
import os
os.makedirs("cache", exist_ok=True)
results = {}
for interval, start, end, path in jobs:
    print(f"Fetching {interval} {start} → {end} ...")
    raw = td_fetch(interval, start, end)
    if raw is None:
        print(f"  FAILED: {interval}")
        results[interval] = 0
        continue
    results[interval] = save_csv(raw, path)

print(f"\nDone in {time.time()-t0:.1f}s: {results}")
