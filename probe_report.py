"""Re-score the stored two-week probes under production order semantics.

Decision signals are not recomputed.  Each stored signal is replayed through
`fast_parity.simulate` with its FINAL execution type, then aggregated into the
artifacts the report uses.  This is the honest bridge between the old probe
(distance-inferred order type) and the live execution contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fast_parity import metrics, simulate
from probe_replay import _load_raw, _sim_inputs, WINDOWS


def order_kind(sig: dict) -> str:
    raw = str(sig.get("execution_type") or "").upper()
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


def replay(label: str, window: str, root: Path) -> list[dict]:
    raw = _load_raw(str(root))
    H, L, C, O, DTS = _sim_inputs(raw)
    r15 = raw["15min"].reset_index(drop=True)
    rows = []
    for f in sorted((Path("probe_out") / label).glob("????-??-??.json")):
        if f.name.endswith("summary.json"):
            continue
        day = json.loads(f.read_text(encoding="utf-8"))
        day_ix = np.flatnonzero(r15["datetime"].dt.strftime("%Y-%m-%d").to_numpy()
                                == day["day"])
        if not len(day_ix):
            continue
        n_day = int(day_ix[-1]) + 1
        hd, ld, cd = H[:n_day], L[:n_day], C[:n_day]
        for sig in day.get("signals", []):
            gidx = sig.get("decision_bar")
            if gidx is None:
                continue
            kind = order_kind(sig)
            out = simulate(int(gidx), str(sig["direction"]),
                           float(sig["entry_price"]), float(sig["stop_loss"]),
                           float(sig["take_profit"]), hd, ld, cd, 8,
                           kind=kind or None)
            rows.append({
                "window": window, "day": day["day"],
                "time": str(sig["bar_time"]), "path": sig.get("setup_path"),
                "direction": sig["direction"], "order": kind,
                "entry": round(float(sig["entry_price"]), 2),
                "stop": round(float(sig["stop_loss"]), 2),
                "tp": round(float(sig["take_profit"]), 2),
                "score": sig.get("opportunity_score"),
                "rr": sig.get("structural_rr"),
                "room_r": sig.get("room_r"),
                "obstacle": sig.get("first_obstacle"),
                "regime": sig.get("main_regime"),
                "scenario": sig.get("analysis_scenario"),
                "outcome": out.get("outcome"), "reason": out.get("reason"),
                "pnl": round(float(out.get("pnl") or 0.0), 2),
                "r": out.get("r_multiple"),
                "fill": out.get("fill_price"), "fill_kind": out.get("exec_kind"),
                "exit": out.get("exit_price"), "exit_time": out.get("exit_time"),
                "mfe": out.get("mfe"), "mae": out.get("mae"),
                "bars": out.get("bars_held"),
            })
    rows.sort(key=lambda r: r["time"])
    return rows


def main() -> int:
    all_rows = []
    for label, window in (("baseline_nov", "nov_last_week"),
                          ("baseline_sep", "sep_last_week")):
        rows = replay(label, window, Path("probe_data") / window)
        all_rows += rows
        m = metrics(rows)
        print(label, m)
        (Path("probe_out") / f"corrected_{label}.json").write_text(
            json.dumps({"rows": rows, "metrics": m}, indent=1), encoding="utf-8")
    m = metrics(all_rows)
    equity, cum = [], 0.0
    for r in all_rows:
        if r["outcome"] in ("TP", "SL", "EOD"):
            cum += r["pnl"]
            equity.append({"time": r["time"], "cum": round(cum, 2),
                           "pnl": r["pnl"], "path": r["path"]})
    by_path = {}
    for r in all_rows:
        by_path.setdefault(r["path"] or "?", []).append(r)
    payload = {
        "rows": all_rows, "metrics": m, "equity": equity,
        "by_path": {k: metrics(v) for k, v in sorted(by_path.items())},
        "by_window": {w: metrics([r for r in all_rows if r["window"] == w])
                      for w in ("nov_last_week", "sep_last_week")},
    }
    Path("probe_out/corrected_metrics.json").write_text(
        json.dumps(payload, indent=1), encoding="utf-8")
    print("TOTAL", m)
    print("BY_PATH", {k: (v["signals"], v["filled"], v["wr"], v["pnl"])
                       for k, v in payload["by_path"].items()})
    print("wrote probe_out/corrected_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())