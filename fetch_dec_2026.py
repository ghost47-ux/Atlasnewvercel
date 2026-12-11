"""Fetch Dec 3-4, 2026 (+ warmup context) from TwelveData into probe_data/dec_2026."""
import warnings
warnings.filterwarnings('ignore')
import sys, time, json, os
import urllib.request, urllib.parse
sys.stdout.reconfigure(encoding='utf-8')
import polars as pl

sys.path.insert(0, '.')
from trading_engine.config import API

KEYS = API["api_keys"]
BASE = API["base_url"]
KEY_IDX = 0

def td_fetch(interval, start, end, symbol="XAU/USD"):
    global KEY_IDX
    for attempt in range(len(KEYS) * 3):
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
                try:
                    err = json.loads(data)
                    print("  err:", str(err)[:160], "key", KEY_IDX % len(KEYS))
                except Exception:
                    print("  non-csv response:", data[:120])
                KEY_IDX += 1
                time.sleep(1.0)
                continue
            from io import StringIO
            df = pl.read_csv(StringIO(data))
            if df.height == 0:
                KEY_IDX += 1
                continue
            # normalize to the q4_2026 column order
            cols = df.columns
            print(f"  {interval}: {df.height} rows {df[cols[0]].min()} -> {df[cols[0]].max()}")
            return df
        except Exception as e:
            print("  fetch fail:", str(e)[:100], "key", KEY_IDX % len(KEYS))
            KEY_IDX += 1
            time.sleep(1.0)
    return None

os.makedirs("probe_data/dec_2026", exist_ok=True)
# match the existing CSV schema: peek at q4_2026 15min header
import csv
with open("probe_data/q4_2026/XAUUSD_15min.csv") as fh:
    ref_cols = next(csv.reader(fh))
print("reference columns:", ref_cols)

for tf, fname in [("15min", "XAUUSD_15min.csv"), ("1h", "XAUUSD_1h.csv"),
                  ("4h", "XAUUSD_4h.csv"), ("5min", "XAUUSD_5min.csv")]:
    out = f"probe_data/dec_2026/{fname}"
    if os.path.exists(out):
        print(fname, "exists, skipping")
        continue
    df = td_fetch(tf, "2026-11-24 00:00:00", "2026-12-05 00:00:00")
    if df is None:
        print(fname, "FETCH FAILED")
        continue
    # align columns to the reference where possible
    lower = {c.lower(): c for c in df.columns}
    ren = {}
    for rc in ref_cols:
        rl = rc.lower()
        if rl in lower:
            ren[lower[rl]] = rc
    df = df.rename(dict(ren))
    have = [c for c in ref_cols if c in df.columns]
    df = df.select(have)
    df.write_csv(out)
    print("wrote", out, df.height, "rows")
print("DONE")