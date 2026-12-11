"""Fetch Sep 17, 2026 XAU/USD (FX CFD) data + context from TwelveData.

Outputs comma-delimited CSVs in cache/ so trading_engine.data_loader can read
them directly. Delimiter is normalized (TwelveData sometimes returns ';').
"""
import warnings
warnings.filterwarnings('ignore')
import sys, time, json, os
import urllib.request, urllib.parse
sys.stdout.reconfigure(encoding='utf-8')

sys.path.insert(0, '.')
from trading_engine.config import API

KEYS = API["api_keys"]
BASE = API["base_url"]
KEY_IDX = 0
SYMBOL = "XAU/USD"   # CHART DISCIPLINE: this bot trades the XAUUSD FX CFD only.

def td_fetch(interval, start, end):
    global KEY_IDX
    for attempt in range(len(KEYS) * 2):
        key = KEYS[KEY_IDX % len(KEYS)]
        params = {
            "symbol": SYMBOL, "interval": interval,
            "start_date": start, "end_date": end,
            "format": "CSV", "timezone": "UTC",
            "outputsize": 5000, "apikey": key,
        }
        url = BASE + "?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read().decode('utf-8')
            if data.lstrip().startswith("{"):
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
    # Normalize delimiter to comma (engine's loader is comma-based).
    first = raw.splitlines()[0]
    if ";" in first:
        raw = raw.replace(";", ",")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(raw)
    import pandas as pd
    df = pd.read_csv(path)
    df.columns = [c.lower().strip() for c in df.columns]
    print(f"  saved {path}: {len(df)} rows [{df['datetime'].iloc[0] if 'datetime' in df.columns else df.iloc[0,0]} -> ...]")
    return len(df)

# Sep 17 target. Context needs Sep 14 onward (3 days); warmup padding on top.
TARGET = "2026-09-17"
CTX_15M_START = "2026-09-11"   # warmup + 3-day window
CTX_1H_START  = "2026-09-01"   # slope/structure windows
CTX_4H_START  = "2026-08-15"
CTX_5M_START  = "2026-09-14"   # 3 days x 288 bars + target day
END = "2026-09-18"

os.makedirs("cache", exist_ok=True)
jobs = [
    ("15min", CTX_15M_START, END, "cache/sep17_15m.csv"),
    ("1h",    CTX_1H_START,  END, "cache/sep17_1h.csv"),
    ("4h",    CTX_4H_START,  END, "cache/sep17_4h.csv"),
    ("5min",  CTX_5M_START,  END, "cache/sep17_5m.csv"),
]
t0 = time.time()
results = {}
for interval, start, end, path in jobs:
    print(f"Fetching {interval} {start} -> {end} ...")
    raw = td_fetch(interval, start, end)
    if raw is None:
        print(f"  FAILED: {interval}")
        results[interval] = 0
        continue
    results[interval] = save_csv(raw, path)

print(f"\nDone in {time.time()-t0:.1f}s: {results}")
