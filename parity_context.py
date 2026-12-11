"""Parity check: one full-day context vs per-bar contexts (causal?)."""
import io, sys
from contextlib import redirect_stdout
import numpy as np, pandas as pd
from probe_replay import _load_raw
from trading_engine.live_context import prepare_live_context


def vals(df, i):
    keys = [k for k in df.columns if k in ("atr","main_regime","sub_classifier",
            "regime_score","session_label","mkt_mode","htf_slope") or k.startswith(("mtf_","trend_","spine_"))]
    return {k: df[k].iloc[i] for k in keys}


def main(day="2026-11-18", *times):
    times = times or ("09:00", "13:00")
    raw = _load_raw("probe_data/nov_last_week")
    r15 = raw["15min"].reset_index(drop=True)
    pos = np.flatnonzero(r15["datetime"].dt.strftime("%Y-%m-%d").to_numpy() == day)
    end = r15["datetime"].iloc[pos[-1]]
    with redirect_stdout(io.StringIO()):
        full, fullh = prepare_live_context(raw["15min"], raw["1h"], raw["4h"], raw["5min"], as_of=end)
    # full context is tail(288); map its datetimes to global positions
    idx = {t: j for j, t in enumerate(full["datetime"])}
    for hhmm in times:
        as_of = pd.Timestamp(f"{day} {hhmm}", tz="UTC")
        g = r15.index[r15["datetime"] == as_of]
        if len(g) == 0:
            print("missing", as_of); continue
        with redirect_stdout(io.StringIO()):
            one, oneh = prepare_live_context(raw["15min"], raw["1h"], raw["4h"], raw["5min"], as_of=as_of)
        j = idx.get(as_of)
        if j is None:
            print("not in full", as_of); continue
        a, b = vals(full, j), vals(one, len(one)-1)
        diffs = []
        for k in sorted(set(a) | set(b)):
            x, y = a.get(k), b.get(k)
            try:
                if isinstance(x, (int,float,np.number)) and isinstance(y, (int,float,np.number)):
                    if not np.allclose(float(x), float(y), equal_nan=True):
                        diffs.append((k, x, y))
                elif str(x) != str(y):
                    diffs.append((k, x, y))
            except Exception:
                if str(x) != str(y): diffs.append((k, x, y))
        print(as_of, "bars", len(one), "diffs", len(diffs))
        for d in diffs[:12]: print("  ", d)


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["2026-11-18", "09:00", "13:00"]))