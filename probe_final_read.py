
"""Recompute the chart read on the FINAL geometry for every stored signal."""
from __future__ import annotations
import io, json, warnings
from contextlib import redirect_stdout
from pathlib import Path
import pandas as pd
from probe_replay import _load_raw
from trading_engine.live_context import prepare_live_context
from trading_engine.market_read import read_market

warnings.filterwarnings("ignore")
D = json.loads(Path("probe_out/corrected_metrics.json").read_text(encoding="utf-8"))
raws = {w: _load_raw(f"probe_data/{w}") for w in ("nov_last_week", "sep_last_week")}
out = []
for n, r in enumerate(D["rows"], 1):
    raw = raws[r["window"]]
    as_of = pd.Timestamp(r["time"])
    try:
        with redirect_stdout(io.StringIO()):
            ctx = prepare_live_context(raw["15min"], raw["1h"], raw["4h"],
                                       raw["5min"], as_of=as_of)
        df, _ = ctx
        i = len(df) - 1
        read = read_market(
            df, i, r["direction"],
            main_reg=str(df["main_regime"].iloc[i]),
            sub_clf=str(df["sub_classifier"].iloc[i]),
            entry=float(r["entry"]), stop=float(r["stop"]),
            target=float(r["tp"]))
        r2 = dict(r)
        r2.update({
            "room_r_final": read.get("room_r"),
            "obstacle_final": read.get("first_obstacle"),
            "no_room_final": read.get("no_room"),
            "scenario_final": read.get("scenario"),
            "quality_final": read.get("quality"),
            "warnings_final": read.get("warnings"),
            "htf_final": read.get("h4_direction"),
        })
    except Exception as e:
        r2 = dict(r)
        r2["read_error"] = f"{type(e).__name__}:{e}"
    out.append(r2)
    print(n, len(out), r["time"][:16], r2.get("room_r_final"), r2.get("obstacle_final"),
          r2.get("no_room_final"), flush=True)

D["rows"] = out
Path("probe_out/corrected_metrics.json").write_text(
    json.dumps(D, indent=1), encoding="utf-8")
print("updated")
