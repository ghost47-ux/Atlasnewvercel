"""Build a factual inventory of every context column the selector can see.

Reads one real live-context frame (production builder), then counts where each
column is referenced in the engine source.  A column with zero consumers is
either a producer-only diagnostic or a decorative dimension; the CSV keeps the
raw evidence so the classification is auditable rather than asserted.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from trading_engine.live_context import prepare_live_context


FAMILIES = [
    ("mtf_4h", "MTF 4H context"), ("mtf_1h", "MTF 1H context"),
    ("mtf_5m", "MTF 5M context"), ("mtf_", "MTF other"),
    ("regime", "Regime"), ("sub_classifier", "Regime"), ("perception", "Perception"),
    ("atr", "Volatility"), ("adx", "Volatility"), ("bb_", "Volatility"),
    ("rsi", "Momentum"), ("macd", "Momentum"), ("stoch", "Momentum"),
    ("ema", "Trend"), ("sma", "Trend"), ("slope", "Trend"),
    ("swing", "Structure"), ("bos", "Structure"), ("choch", "Structure"),
    ("fvg", "SMC zone"), ("ob_", "SMC zone"), ("breaker", "SMC zone"),
    ("crt", "CRT"), ("msnr", "MSNR"), ("key_", "Key levels"),
    ("pdh", "Prior day"), ("pdl", "Prior day"), ("session_", "Session"),
    ("asian", "Session"), ("htf", "HTF"), ("vol_", "Volume/proxy"),
    ("body", "Candle"), ("wick", "Candle"), ("range", "Candle"),
    ("open", "OHLC"), ("high", "OHLC"), ("low", "OHLC"), ("close", "OHLC"),
]


def family(col: str) -> str:
    for pref, name in FAMILIES:
        if col == pref or col.startswith(pref):
            return name
    return "Other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="probe_data/sep_last_week")
    ap.add_argument("--as-of", default="2026-09-22T15:30:00+00:00")
    ap.add_argument("--out", default="ATLAS_FEATURE_INVENTORY.csv")
    args = ap.parse_args()

    root = Path(args.data)
    raw = {}
    for tf in ("15min", "1h", "4h", "5min"):
        d = pd.read_csv(root / f"XAUUSD_{tf}.csv")
        d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
        raw[tf] = d.sort_values("datetime").drop_duplicates("datetime")
    ctx = prepare_live_context(raw["15min"], raw["1h"], raw["4h"], raw["5min"],
                               as_of=pd.Timestamp(args.as_of))
    if ctx is None:
        raise SystemExit("no context")
    df, _ = ctx

    src = []
    for p in sorted(Path(".").glob("*.py")) + sorted(Path("trading_engine").glob("*.py")):
        try:
            src.append((p.name, p.read_text(encoding="utf-8", errors="ignore")))
        except Exception:
            pass

    rows = []
    for col in df.columns:
        s = df[col]
        refs = []
        for name, text in src:
            n = len(re.findall(rf"[\"\']{re.escape(col)}[\"\']", text))
            if n:
                refs.append((name, n))
        refs.sort(key=lambda x: -x[1])
        consumers = [(n, c) for n, c in refs if c]
        rows.append({
            "column": col,
            "family": family(col),
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "last_value": (None if pd.isna(s.iloc[-1]) else
                           (round(float(s.iloc[-1]), 5)
                            if isinstance(s.iloc[-1], (int, float)) else str(s.iloc[-1]))),
            "refs": sum(c for _, c in consumers),
            "files": len(consumers),
            "consumer_files": ";".join(f"{n}:{c}" for n, c in consumers[:6]),
            "status": ("used" if consumers else
                       "producer/diagnostic only (no string consumer found)"),
        })

    rows.sort(key=lambda r: (r["family"], r["column"]))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fam = Counter(r["family"] for r in rows)
    used = sum(1 for r in rows if r["status"] == "used")
    summary = {
        "as_of": args.as_of, "bars": len(df), "columns": len(rows),
        "used_columns": used, "no_consumer": len(rows) - used,
        "families": dict(sorted(fam.items(), key=lambda kv: -kv[1])),
        "no_consumer_columns": [r["column"] for r in rows if r["status"] != "used"],
    }
    Path("ATLAS_FEATURE_INVENTORY.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1)[:6000])
    print("wrote", args.out, "and ATLAS_FEATURE_INVENTORY.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())