"""Re-simulate stored probe signals with explicit production order semantics.

This isolates the fill model from the decision engine.  The old simulator
inferred the order type from the distance to the close, so a deliberate
retrace LIMIT within $5 of the close was silently filled as a MARKET at the
close.  That is not what `execution.py` does with a resting order.

No engine decision is recomputed here: the same stored entry/stop/target is
replayed under both fill rules, so the delta is purely execution parity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fast_parity import metrics, simulate


def _order_kind(sig: dict) -> str:
    raw = str(sig.get("execution_type") or "").strip().upper()
    if raw in ("MARKET", "LIMIT", "STOP"):
        return raw
    for key in ("exec_kind", "order_type", "entry_kind"):
        v = str(sig.get(key) or "").upper()
        if "LIMIT" in v:
            return "LIMIT"
        if "STOP" in v:
            return "STOP"
        if v == "MARKET":
            return "MARKET"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="probe_out")
    ap.add_argument("--window", action="append", default=[])
    ap.add_argument("--ledger-window", type=int, default=8)
    args = ap.parse_args()
    windows = args.window or ["baseline_nov", "baseline_sep"]

    for label in windows:
        data = Path("probe_data") / ("nov_last_week" if label.endswith("nov")
                                     else "sep_last_week") / "XAUUSD_15min.csv"
        raw = pd.read_csv(data)
        raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True)
        raw = raw.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
        H = raw["high"].to_numpy(float)
        L = raw["low"].to_numpy(float)
        C = raw["close"].to_numpy(float)
        pos = {ts.isoformat(): j for j, ts in enumerate(raw["datetime"])}

        old_rows, new_rows, changed = [], [], []
        for f in sorted((Path(args.root) / label).glob("????-??-??.json")):
            if f.name.endswith("summary.json"):
                continue
            day = json.loads(f.read_text(encoding="utf-8"))
            ts = pd.Timestamp(day["day"], tz="UTC")
            day_ix = np.flatnonzero(raw["datetime"].dt.date == ts.date())
            if not len(day_ix):
                continue
            n_day = int(day_ix[-1]) + 1
            hd, ld, cd = H[:n_day], L[:n_day], C[:n_day]
            for sig in day.get("signals", []):
                gidx = pos.get(pd.Timestamp(sig["bar_time"]).isoformat())
                if gidx is None:
                    continue
                kind = _order_kind(sig)
                base = (int(gidx), str(sig["direction"]),
                        float(sig["entry_price"]), float(sig["stop_loss"]),
                        float(sig["take_profit"]), hd, ld, cd,
                        args.ledger_window)
                o_old = simulate(*base)
                o_new = simulate(*base, kind=kind or None)
                old_rows.append(o_old)
                new_rows.append(o_new)
                if (o_old["outcome"], o_old.get("fill_price"), o_old["pnl"]) != \
                        (o_new["outcome"], o_new.get("fill_price"), o_new["pnl"]):
                    changed.append({
                        "day": day["day"], "time": str(sig["bar_time"])[11:16],
                        "path": sig.get("setup_path"), "direction": sig["direction"],
                        "order": kind, "entry": sig["entry_price"],
                        "close": o_old["signal_price"],
                        "old": {k: o_old.get(k) for k in
                                ("exec_kind", "outcome", "reason", "fill_price",
                                 "exit_price", "pnl", "bars_held")},
                        "new": {k: o_new.get(k) for k in
                                ("exec_kind", "outcome", "reason", "fill_price",
                                 "exit_price", "pnl", "bars_held")},
                    })

        print(f"\n=== {label} ===")
        print("old", metrics(old_rows))
        print("new", metrics(new_rows))
        print(f"changed {len(changed)}/{len(old_rows)}")
        for c in changed:
            print(f"  {c['day']} {c['time']} {c['path']} {c['direction']} {c['order']} "
                  f"entry {c['entry']} close {c['close']}: "
                  f"{c['old']['outcome']}/{c['old']['pnl']:+.2f}/fill {c['old']['fill_price']} -> "
                  f"{c['new']['outcome']}/{c['new']['pnl']:+.2f}/fill {c['new']['fill_price']}")
        out = Path(args.root) / label / "sim_correction.json"
        out.write_text(json.dumps({"old": metrics(old_rows), "new": metrics(new_rows),
                                   "changed": changed}, indent=1))
        print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())