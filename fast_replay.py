"""Fast production-parity replay: parallel context build, sequential decisions."""
from __future__ import annotations
import argparse, io, json, time, warnings
from contextlib import redirect_stdout
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
_RAW = None

def _init(root):
    global _RAW
    from probe_replay import _load_raw
    _RAW = _load_raw(root)

def _ctx(job):
    day, gidx = job
    from trading_engine.live_context import prepare_live_context, last_registry
    raw = _RAW
    as_of = raw["15min"]["datetime"].iloc[gidx]
    try:
        with redirect_stdout(io.StringIO()):
            ctx = prepare_live_context(raw["15min"], raw["1h"], raw["4h"],
                                       raw["5min"], as_of=as_of)
        if ctx is None:
            return day, gidx, None, None, None
        df, htf = ctx
        return day, gidx, df, htf, last_registry()
    except Exception as e:
        return day, gidx, None, None, str(type(e).__name__) + ":" + str(e)


def _day_worker(job):
    """Run one full day in one process.

    Days are independent (fresh MarketMemory, fresh registry per context
    build), so parallelising ACROSS days keeps the exact sequential
    decision/memory semantics a day needs while removing the two costs that
    made the old per-bar pool slow: (a) pickling a 333-column DataFrame per
    bar back to the parent, and (b) 5 fresh processes racing to load raw
    data for every day batch.  The per-day decision loop below is the SAME
    sequence of calls as the previous single-day path, in the same order.
    """
    import json as _json
    import os as _os
    day, stride, ledger_window = job
    import numpy as _np
    import pandas as _pd
    from pathlib import Path as _Path
    from probe_replay import _sim_inputs
    from trading_engine.opportunity import (select_daily_trade,
                                            _resolve_trade_order_kind)
    from trading_engine.state_memory import MarketMemory
    from trading_engine.live_context import prepare_live_context, last_registry
    from trading_engine.config import PERCEPTION as PCFG
    from fast_parity import simulate, metrics, _j as _fj
    raw = _RAW
    H, L, C, O, DTS = _sim_inputs(raw)
    r15 = raw["15min"].reset_index(drop=True)
    pos = _np.flatnonzero(r15["datetime"].dt.strftime("%Y-%m-%d").to_numpy()
                          == day).tolist()
    if not pos:
        return day, [], [], 0.0
    positions = pos[::max(1, stride)]
    # RESEARCH WINDOW: ATLAS_FAST_WINDOW=HH:MM-HH:MM limits the decision bars
    # so a multi-hour slice can be measured in seconds instead of a full day
    # (same code path, same memory sequence, earlier bars skipped).
    _win = _os.environ.get("ATLAS_FAST_WINDOW")
    if _win and "-" in _win:
        _a, _b = _win.split("-", 1)
        _hm = r15["datetime"].dt.strftime("%H:%M").to_numpy()
        positions = [g for g in positions if _a <= _hm[g] <= _b]
    day_end = pos[-1]
    Hl, Ll, Cl = H[:day_end + 1], L[:day_end + 1], C[:day_end + 1]
    warm = max(int(PCFG["warmup_bars"]), 8)
    memory = MarketMemory()
    signals, rows, seen = [], [], set()
    t0 = time.time()
    # ── ONE-PASS DAY CONTEXT (Dec speed mandate, parity-preserving) ────────
    # Every feature in the stack is prefix-stable (rolling/shift/ffill look
    # backward only) and the stateful scans (registry/APA/turning-point) are
    # cumulative over a forward pass, so building the context ONCE at the
    # day's last bar and snapshotting the registry at each decision bar is
    # bit-identical to rebuilding per decision -- at 1/Nth the cost.
    # Parity is verified before this path ships; any mismatch falls back.
    _df_full = _htf_full = _reg_full = None
    _local_ok = bool(_os.environ.get("ATLAS_FAST_DAY"))
    try:
        from trading_engine.config import PERCEPTION as _PC
        _cap = int(_PC.get("primary_warmup_bars", 864))
    except Exception:
        _cap = 864
    _offset = max(0, (day_end + 1) - _cap) if _local_ok else -1
    try:
        if _local_ok:
            _local_pos = {int(g) - _offset for g in positions}
            if min(_local_pos) < 0:
                _local_ok = False
        if _local_ok:
            with redirect_stdout(io.StringIO()):
                _ctx_full = prepare_live_context(
                    raw["15min"], raw["1h"], raw["4h"], raw["5min"],
                    as_of=r15["datetime"].iloc[day_end],
                    snapshot_bars=_local_pos,
                    state_horizon_bars=max(1, int(PCFG["primary_bars"]) - 1),
                    keep_full_frame=True)
        else:
            _ctx_full = None
        if _ctx_full is not None:
            _df_full, _htf_full = _ctx_full
            _reg_full = last_registry()
            # verify the constant-offset mapping row-for-row before trusting it
            _local_ok = (len(_df_full) == day_end + 1 - _offset)
            if _local_ok:
                _dt_full = pd.to_datetime(_df_full["datetime"]).to_numpy()
                _raw_dt = pd.to_datetime(r15["datetime"]).iloc[_offset:day_end + 1].to_numpy()
                _local_ok = bool((_dt_full == _raw_dt).all())
            if not _local_ok:
                _df_full = None
        else:
            _local_ok = False
    except Exception:
        _local_ok = False
        _df_full = None
    if _local_ok:
        _recs_full = []
        for j in range(warm, len(_df_full)):
            _recs_full.append(dict(
                bar_idx=j, bar_time=_df_full["datetime"].iloc[j],
                main_regime=str(_df_full["main_regime"].iloc[j]),
                sub_classifier=str(_df_full["sub_classifier"].iloc[j]),
                regime_score=float(_df_full["regime_score"].iloc[j]),
                session_label=str(_df_full["session_label"].iloc[j])
                               if "session_label" in _df_full.columns else "default"))
    for gidx in positions:
        if _local_ok:
            i = int(gidx) - _offset
            reg = (_reg_full._snapshots or {}).get(i) if _reg_full is not None else None
            if reg is None:
                reg = _reg_full
            _base = max(0, i - (int(PCFG["primary_bars"]) - 1))
            df = _df_full.iloc[_base:i + 1]
            htf = _htf_full.iloc[_base:i + 1]
            i = len(df) - 1
            post = list(range(warm, len(df)))
            if len(post) < 8:
                continue
            recs = [dict(r, bar_idx=r["bar_idx"] - _base)
                    for r in _recs_full
                    if _base + warm <= r["bar_idx"] <= i + _base]
            med = float(htf.iloc[post[-96:]].median()) if post else 0.5
        else:
            try:
                with redirect_stdout(io.StringIO()):
                    ctx = prepare_live_context(raw["15min"], raw["1h"], raw["4h"],
                                               raw["5min"],
                                               as_of=r15["datetime"].iloc[gidx])
            except Exception as e:
                rows.append(dict(t=str(r15["datetime"].iloc[gidx]),
                                 error=str(type(e).__name__) + ":" + str(e)))
                continue
            if ctx is None:
                continue
            df, htf = ctx
            reg = last_registry()
            i = len(df) - 1
            post = [j for j in range(len(df)) if j >= warm]
            if len(post) < 8:
                continue
            recs = []
            for j in post:
                recs.append(dict(bar_idx=j, bar_time=df["datetime"].iloc[j],
                                 main_regime=str(df["main_regime"].iloc[j]),
                                 sub_classifier=str(df["sub_classifier"].iloc[j]),
                                 regime_score=float(df["regime_score"].iloc[j]),
                                 session_label=str(df["session_label"].iloc[j])
                                              if "session_label" in df.columns else "default"))
            med = float(htf.iloc[post[-96:]].median()) if post else 0.5
        try:
            with redirect_stdout(io.StringIO()):
                trade = select_daily_trade(day_records=recs, df=df,
                                           htf_slope_pct=med, analysis_bar_idx=i,
                                           memory=memory, registry=reg)
        except Exception as e:
            rows.append(dict(t=str(r15["datetime"].iloc[gidx]),
                             error=str(type(e).__name__) + ":" + str(e)))
            continue
        base = dict(t=str(r15["datetime"].iloc[gidx]), bar=gidx,
                    close=round(float(C[gidx]), 2),
                    atr=round(float(df["atr"].iloc[i]), 3),
                    regime=str(df["main_regime"].iloc[i]),
                    decision="NO_TRADE")
        try:
            _dl = [str(e.get("defect"))[:220] for e in memory.defect_log]
            if _dl:
                base["defects"] = _dl[-40:]
        except Exception:
            pass
        if trade is None:
            rows.append(base)
            continue
        sig = _fj(dict(trade))
        key = (str(sig.get("direction")), str(sig.get("setup_path")),
               round(float(sig.get("entry_price") or 0), 1),
               round(float(sig.get("stop_loss") or 0), 1))
        base["decision"] = "SIGNAL"
        base["signal"] = {k: sig.get(k) for k in (
            "direction", "setup_path", "execution_type", "entry_price",
            "stop_loss", "take_profit", "structural_rr", "bar_time",
            "level_geometry")}
        rows.append(base)
        if key in seen:
            continue
        seen.add(key)
        sig["decision_bar"] = gidx
        sim = simulate(gidx, str(sig["direction"]), float(sig["entry_price"]),
                       float(sig["stop_loss"]), float(sig["take_profit"]),
                       Hl, Ll, Cl,
                       ledger_window=ledger_window,
                       kind=_resolve_trade_order_kind(sig))
        sig.update({k: sim[k] for k in sim})
        signals.append(sig)
    return day, rows, signals, time.time() - t0

def _j(o):
    from fast_parity import _j as f
    return f(o)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="nov_last_week")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--days", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="probe_out")
    ap.add_argument("--label", default="fast")
    ap.add_argument("--ledger-window", type=int, default=8)
    a = ap.parse_args()
    root = a.data_root or "probe_data/" + a.window
    day_list = a.days.split(",")
    all_signals = []
    t_all = time.time()
    out = Path(a.out) / a.label
    out.mkdir(parents=True, exist_ok=True)
    from probe_replay import _load_raw
    _load_raw(root)   # warm this process too; workers warm via initializer
    from fast_parity import metrics
    # Days are independent work units: one day per worker, sequential
    # decisions inside the worker.  With N days and N workers the wall time
    # is one day's CPU cost, not the sum — the previous per-bar pool paid
    # DataFrame pickling for every bar and reloaded raw data per batch.
    with ProcessPoolExecutor(max_workers=min(a.workers, len(day_list)),
                             initializer=_init, initargs=(root,)) as ex:
        futs = [ex.submit(_day_worker, (d, a.stride, a.ledger_window))
                for d in day_list]
        for f in as_completed(futs):
            day, rows, signals, secs = f.result()
            with (out / (day + ".jsonl")).open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, default=str) + "\n")
            summary = dict(day=day, decisions=len(rows), signals=signals,
                           metrics=metrics(signals), seconds=round(secs, 1))
            (out / (day + ".json")).write_text(
                json.dumps(summary, indent=1, default=str))
            print("  [" + day + "] decisions=" + str(len(rows))
                  + " signals=" + str(len(signals))
                  + " metrics=" + json.dumps(summary["metrics"], default=str)
                  + " (" + str(summary["seconds"]) + "s)", flush=True)
            all_signals.extend(signals)
    m = metrics(all_signals)
    out = Path(a.out) / a.label
    (out / "summary.json").write_text(json.dumps(dict(
        window=a.window, label=a.label, days=day_list, stride=a.stride,
        metrics=m, elapsed_s=round(time.time() - t_all, 1)), indent=1, default=str))
    print("TOTAL", json.dumps(m, default=str))

if __name__ == "__main__":
    main()