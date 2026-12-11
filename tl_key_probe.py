"""tl_key_probe.py — measure the TL-Key generator on cached tapes, fast.

Walks the 15M OHLC, calls `trendline_key_trade` at every decision bar with no
lookahead, and simulates it with the same honesty as the parity harness:

  * the entry is a resting LIMIT at the line; it fills only when a later bar
    trades the level, inside an 8-bar ledger window;
  * TP traded before the fill is MISSED (the order never got in);
  * SL beats TP inside one bar, and TP is never awarded on the fill bar;
  * one position at a time, 16-bar cooldown per direction.

Optionally cross-references a journal directory to report how many of the new
signals land on bars the baseline left flat (the untraded-displacement metric).

Usage:
    python3 tl_key_probe.py --dir cache/recent
    python3 tl_key_probe.py --dir cache/unseen_oct
    python3 tl_key_probe.py --all
"""
from __future__ import annotations

import argparse
import glob
import os
from collections import Counter

import numpy as np
import pandas as pd

from trading_engine.trendline_key import COOLDOWN_BARS, trendline_key_trade

LEDGER = 8


def load(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
    return d.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)


def simulate(df: pd.DataFrame, i: int, sig: dict) -> dict:
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    d = sig["direction"]
    e, sl, tp = float(sig["entry_price"]), float(sig["stop_loss"]), float(sig["take_profit"])
    s = 1 if d == "LONG" else -1
    fill = None
    for j in range(i + 1, min(i + 1 + LEDGER, len(df))):
        if s > 0 and L[j] <= e:
            fill = j
            break
        if s < 0 and H[j] >= e:
            fill = j
            break
    if fill is None:
        return dict(out="WINDOW_EXPIRED", pnl=0.0, bars=0)
    # fill bar: TP is never awarded here, SL is
    if (s > 0 and L[fill] <= sl) or (s < 0 and H[fill] >= sl):
        return dict(out="SL", pnl=round((sl - e) * s, 2), bars=1)
    for k in range(fill + 1, len(df)):
        hit_sl = (L[k] <= sl) if s > 0 else (H[k] >= sl)
        hit_tp = (H[k] >= tp) if s > 0 else (L[k] <= tp)
        if hit_sl:
            return dict(out="SL", pnl=round((sl - e) * s, 2), bars=k - fill)
        if hit_tp:
            return dict(out="TP", pnl=round((tp - e) * s, 2), bars=k - fill)
    return dict(out="EOD", pnl=round((C[-1] - e) * s, 2), bars=len(df) - 1 - fill)


def flat_bars(journal_dir: str | None) -> set:
    """Timestamps where the baseline decided NOT to trade."""
    out = set()
    if not journal_dir or not os.path.isdir(journal_dir):
        return out
    for p in glob.glob(os.path.join(journal_dir, "*.journal.jsonl")):
        for line in open(p, encoding="utf-8"):
            try:
                import json
                row = json.loads(line)
                if not row.get("decision"):
                    out.add(str(row.get("datetime") or row.get("t") or ""))
            except Exception:
                continue
    return out


def run_dir(d: str, journal_dir: str | None = None) -> None:
    path = os.path.join(d, "XAUUSD_15min.csv")
    if not os.path.exists(path):
        print(f"{d}: no 15M csv")
        return
    df = load(path)
    flats = flat_bars(journal_dir)
    last = {"LONG": -999, "SHORT": -999}
    nxt = {"LONG": -999, "SHORT": -999}
    rows = []
    for i in range(80, len(df)):
        sig = trendline_key_trade(df, i)
        if sig is None:
            continue
        side = sig["direction"]
        if i - last[side] < COOLDOWN_BARS or i < nxt[side]:
            continue
        out = simulate(df, i, sig)
        last[side] = i
        if out["out"] in ("TP", "SL", "EOD"):
            nxt[side] = i + out["bars"]
        t = str(df["datetime"].iloc[i])
        rows.append(dict(t=t, i=i, date=t[:10], **{k: sig[k] for k in
                    ("direction", "entry_price", "stop_loss", "take_profit")},
                    out=out["out"], pnl=out["pnl"],
                    on_flat=(t in flats) if flats else None))
    if not rows:
        print(f"{d}: no TL-Key signals")
        return
    r = pd.DataFrame(rows)
    filled = r[r.out.isin(["TP", "SL", "EOD"])]
    wins = filled[filled.pnl > 0]
    top = r[r.out == "TP"]
    print(f"\n=== {d} ===")
    print(f"signals {len(r)}  filled {len(filled)}  "
          f"WR {100 * len(wins) / max(len(filled), 1):.1f}%  "
          f"PnL {r.pnl.sum():+.2f}  avg/trade {r.pnl.mean():+.2f}")
    print(f"exits {dict(Counter(r.out))}")
    if flats:
        of = r[r.on_flat == True]  # noqa: E712
        print(f"on bars the baseline left flat: {len(of)}/{len(r)} "
              f"({100 * len(of) / len(r):.0f}%), PnL {of.pnl.sum():+.2f}")
    by = r.groupby("date").agg(n=("pnl", "size"), pnl=("pnl", "sum"))
    print(by.to_string())
    for _, x in r.iterrows():
        print(f"  {x.t[5:16]} {x.direction:<5} e={x.entry_price:8.2f} "
              f"sl={x.stop_loss:8.2f} tp={x.take_profit:8.2f} -> {x.out:<14} {x.pnl:+8.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", default=[])
    ap.add_argument("--journal-dir", default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    dirs = list(a.dir)
    if a.all:
        dirs = ["cache/recent", "cache/unseen_oct", "cache/sept"]
    for d in dirs:
        jd = a.journal_dir or ("results/nov16_20" if d == "cache/recent" else None)
        run_dir(d, jd)


if __name__ == "__main__":
    main()
