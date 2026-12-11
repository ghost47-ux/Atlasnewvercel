"""ENGINE-REPLAY DIAGNOSTIC — Sep 18 morning (why zero signals 03:00-11:45?).

Mirrors run_parity's cycle loop exactly (same load, same htf_val, same
select_daily_trade signature) but tracer-wraps every strategy-path factory
and the shared gates to capture per-cycle evidence:

  - what each path produced (or None), per cycle
  - the FINAL verdict chain: evidence -> gate -> returned trade

No lookahead: replays decisions at frozen bars, exactly like the harness.
"""
import warnings
warnings.filterwarnings("ignore")
import os
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
import sys
sys.stdout.reconfigure(encoding="utf-8")

import trading_engine.config as C
C.DATA_FILE_15MIN = "cache/sep18_15m.csv"
C.DATA_FILE_1H    = "cache/sep18_1h.csv"
C.DATA_FILE_4H    = "cache/sep18_4h.csv"
C.DATA_FILE_5MIN  = "cache/sep18_5m.csv"

from run_parity import load_context
import pandas as pd
import trading_engine.opportunity as opp

TRACE = []          # list of dicts: {cycle, bar_idx, time, path, event, detail}

def _wrap(mod, name, path_label):
    fn = getattr(mod, name)
    def wrapper(*a, **k):
        try:
            out = fn(*a, **k)
        except Exception as e:
            TRACE.append(dict(path=path_label, event="EXC", detail=f"{type(e).__name__}: {e}"))
            raise
        d = dict(a[3] if False else {}, **{})
        if isinstance(out, dict):
            TRACE.append(dict(
                path=path_label, event="TRADE",
                detail=(f"dir={out.get('direction')} entry={out.get('entry_price')} "
                        f"score={out.get('opportunity_score')} rr={out.get('structural_rr')} "
                        f"exec={out.get('execution_type', out.get('exec_kind', 'MARKET'))}")))
        elif isinstance(out, list) and out:
            for t in out:
                if isinstance(t, dict):
                    TRACE.append(dict(
                        path=path_label, event="CAND",
                        detail=(f"dir={t.get('direction')} entry={t.get('entry_price')} "
                                f"score={t.get('opportunity_score')} "
                                f"rr={t.get('structural_rr')} "
                                f"kind={t.get('execution_type', t.get('exec_kind', 'MARKET'))}")))
        else:
            TRACE.append(dict(path=path_label, event="NONE", detail=""))
        return out
    wrapper.__name__ = name
    setattr(mod, name, wrapper)
    return fn

# Wrap every named path factory + shared gates (only if present).
for _name, _label in [
    ("_crt_sniper_trade",           "CRT"),
    ("_apa_continuation_trade",     "APA"),
    ("_try_memory_continuation",    "MEMCONT"),
    ("_trend_flip_trade",           "TRENDFLIP"),
    ("_check_exhaustion_override",  "EXH_OVERRIDE"),
    ("_build_synthetic_opposite",   "SYNTH_OPP"),
]:
    if hasattr(opp, _name):
        _wrap(opp, _name, _label)

# _final_rr_gate gets a custom tracer: log trade-in vs None-out with geometry.
_fn_gate = opp._final_rr_gate
def _gate_trace(trade, df, memory=None):
    out = _fn_gate(trade, df, memory)
    if trade is not None and out is None:
        TRACE.append(dict(
            path="RR_GATE", event="KILL",
            detail=(f"in: dir={trade.get('direction')} ep={trade.get('entry_price')} "
                    f"sl={trade.get('stop_loss')} tp={trade.get('take_profit')} "
                    f"bar_idx={trade.get('bar_idx')} path={trade.get('setup_path')}")))
    elif trade is not None and out is not None:
        TRACE.append(dict(
            path="RR_GATE", event="PASS",
            detail=(f"ep={out.get('entry_price')} sl={out.get('stop_loss')} "
                    f"tp={out.get('take_profit')} note={out.get('honesty_note')}")))
    return out
opp._final_rr_gate = _gate_trace

# av_sweep + swing_path are separate modules — find how opportunity imports them.
for _modname in ("av_sweep", "swing_path", "reentry"):
    _m = sys.modules.get(f"trading_engine.{_modname}")
    if _m is None:
        try:
            import importlib
            _m = importlib.import_module(f"trading_engine.{_modname}")
        except Exception:
            _m = None
    if _m is None:
        continue
    for _name in dir(_m):
        if _name.startswith("_") and ("trade" in _name or "candidate" in _name or "sweep" in _name):
            fn = getattr(_m, _name)
            if callable(fn):
                _wrap(_m, _name, _modname.upper())

_orig_sdt = opp.select_daily_trade

from trading_engine.backtest import prepare_data
from trading_engine.state_memory import MarketMemory
from trading_engine.key_level_registry import KeyLevelRegistry
from trading_engine.config import PERCEPTION as PCFG, DATA_FILE_4H
from trading_engine import enhancement as E

df, htf_slope_series = load_context("2026-09-18", "2026-09-18")
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
print(f"Context pool: {len(df)} bars")

target = pd.Timestamp("2026-09-18", tz="UTC").date()
day_idxs = [i for i in range(len(df)) if df["datetime"].iloc[i].date() == target]
warmup = PCFG["warmup_bars"]
total_warmup = max(warmup, 8)
day_idxs = [i for i in day_idxs if i >= total_warmup]

memory = MarketMemory()
registry = KeyLevelRegistry(max_levels=200, max_age_bars=500)
h4 = None
try:
    df4 = pd.read_csv(C.DATA_FILE_4H, sep=None, engine="python")
    if df4.shape[1] == 1:
        df4 = pd.read_csv(C.DATA_FILE_4H, sep=";")
    df4.columns = [c.lower().strip() for c in df4.columns]
    df4["datetime"] = pd.to_datetime(df4["datetime"], utc=True)
    h4 = df4.set_index("datetime").sort_index()
except Exception as e:
    print(f"4H load failed: {e}")
try:
    E.build_enhancement(df, h4, None,
                        htf_slope_series.tail(len(df)).reset_index(drop=True),
                        registry=registry)
    print(f"Registry built: {len(registry.levels)} levels ({registry.get_level_count_by_type()})")
except Exception as e:
    print(f"Registry build failed: {e}")

# ── Morning window: cycles covering 03:00-11:45 UTC ──────────────────────────
import numpy as np
from collections import Counter

_RECENT_REGIME_BARS = getattr(opp, "_RECENT_REGIME_BARS", 32)
CFG = opp.CFG if hasattr(opp, "CFG") else {}

print("\n=== MORNING WINDOW REPLAY (03:00-11:45 UTC) ===")
for cycle_num, bar_idx in enumerate(day_idxs):
    bt = df["datetime"].iloc[bar_idx]
    hhmm = str(bt)[11:16]
    if not ("02:45" <= hhmm <= "11:45"):
        # advance memory for skipped bars too (live parity)
        try:
            memory.advance(df, bar_idx)
        except Exception:
            pass
        continue

    day_records = []
    for i in range(total_warmup, len(df)):
        dt = df["datetime"].iloc[i]
        day_records.append(dict(
            bar_idx=i, bar_time=dt,
            main_regime=str(df["main_regime"].iloc[i]),
            sub_classifier=str(df["sub_classifier"].iloc[i]),
            regime_score=float(df["regime_score"].iloc[i]),
            session_label=str(df["session_label"].iloc[i])
            if "session_label" in df.columns else "default",
        ))
    recent = max(0, bar_idx - 95)
    htf_val = float(htf_slope_series.iloc[recent:bar_idx + 1].median())

    TRACE.clear()
    trade = _orig_sdt(
        day_records=day_records, df=df, htf_slope_pct=htf_val,
        analysis_bar_idx=bar_idx, memory=memory, registry=registry,
    )
    try:
        memory.advance(df, bar_idx)
    except Exception:
        pass

    verdict = "FLAT"
    if trade is not None:
        verdict = (f"TRADE {trade.get('direction')} @ {trade.get('entry_price'):.2f} "
                   f"path={trade.get('setup_path')} sc={trade.get('opportunity_score'):.3f}")
    # gate in/out trace + defect log for this cycle
    for t in TRACE:
        if t["path"] == "RR_GATE":
            print(f"        GATE {t['event']}: {t['detail']}")
    for d in getattr(memory, "defect_log", []):
        if d.get("bar") == bar_idx:
            print(f"        DEFECT: {d['defect']}")
    # compress trace: keep TRADE/CAND/EXC events + first 4 NONE
    keeps = [t for t in TRACE if t["event"] in ("TRADE", "CAND", "EXC")]
    nones = [t for t in TRACE if t["event"] == "NONE"]
    sig = "; ".join(f"{t['path']}:{t['event']} {t['detail']}".strip() for t in keeps)
    if not sig:
        sig = "ALL-PATHS-NONE (" + ",".join(sorted({t['path'] for t in nones})) + ")"

    print(f"[{hhmm}] bar {bar_idx} htf={htf_val:.3f} -> {verdict}")
    if sig:
        print(f"        {sig}")
