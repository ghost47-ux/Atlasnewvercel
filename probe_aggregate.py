"""Aggregate a production-replay label into an honest performance read.

Reads only the day JSON files written by probe_replay.py; no recomputation,
no hindsight.  Reports overall/segment metrics, path attribution, misses and
the largest winners/losses so the weak paths cannot hide inside a total.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from fast_parity import metrics


def _load(label: str):
    out = Path("probe_out") / label
    days = []
    for f in sorted(out.glob("????-??-??.json")):
        try:
            days.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    return days


def _seg(rows, key):
    buckets = {}
    for r in rows:
        buckets.setdefault(str(r.get(key) or "?"), []).append(r)
    return {k: metrics(v) for k, v in sorted(buckets.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    days = _load(a.label)
    rows = [s for d in days for s in d.get("signals", [])]
    m = metrics(rows)
    filled = [r for r in rows if r.get("outcome") in ("TP", "SL", "EOD")]
    misses = [r for r in rows if r.get("outcome") == "MISSED"]
    by_path = _seg(rows, "setup_path")
    by_month = _seg([dict(r, month=str(r.get("bar_time", ""))[:7]) for r in rows],
                    "month")
    by_dir = _seg(rows, "direction")
    by_scn = _seg([dict(r, scenario=r.get("analysis_scenario") or
                        r.get("scenario") or "?") for r in rows], "scenario")
    worst = sorted([r for r in filled if float(r.get("pnl") or 0) < 0],
                   key=lambda r: float(r.get("pnl") or 0))[:15]
    best = sorted(filled, key=lambda r: float(r.get("pnl") or 0), reverse=True)[:15]
    payload = {
        "label": a.label, "days": [d.get("day") for d in days],
        "decisions": sum(int(d.get("decisions") or 0) for d in days),
        "overall": m, "by_path": by_path, "by_month": by_month,
        "by_direction": by_dir, "by_scenario": by_scn,
        "miss_reasons": dict(Counter(str(r.get("reason")) for r in misses)),
        "missed_by_path": dict(Counter(str(r.get("setup_path")) for r in misses)),
        "worst": [{k: r.get(k) for k in (
            "bar_time", "setup_path", "direction", "entry_price", "stop_loss",
            "take_profit", "structural_rr", "pnl", "outcome", "reason",
            "analysis_scenario")} for r in worst],
        "best": [{k: r.get(k) for k in (
            "bar_time", "setup_path", "direction", "entry_price", "stop_loss",
            "take_profit", "structural_rr", "pnl", "outcome", "reason",
            "analysis_scenario")} for r in best],
    }
    out = Path(a.out or (Path("probe_out") / f"{a.label}_audit.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    print("OVERALL", m)
    print("BY_PATH")
    for k, v in by_path.items():
        print(f"  {k:24s} n={v['signals']:3d} fill={v['filled']:3d} "
              f"wr={v['wr']:5.1f} pnl={v['pnl']:8.2f} pf={v['pf']} dd={v['dd']:.2f}")
    print("BY_MONTH", {k: (v["signals"], v["pnl"], v["wr"]) for k, v in by_month.items()})
    print("MISSES", dict(Counter(str(r.get("reason")) for r in misses)))
    print("worst", [(r.get("bar_time"), r.get("setup_path"), r.get("pnl")) for r in worst])
    print("wrote", out)


if __name__ == "__main__":
    main()