"""Trace FIX C binding at 12:45 (#243) and 14:00 (#248) single cycles.
Monkeypatches _geo_range / _trend_flip_trade / _final_rr_gate to print geometry."""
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
from trading_engine.state_memory import MarketMemory
from trading_engine.key_level_registry import KeyLevelRegistry
from trading_engine.config import PERCEPTION as PCFG
from trading_engine import enhancement as E

_orig_geo = opp._apply_range_geometry
def _geo_trace(*a, **k):
    out = _orig_geo(*a, **k)
    i = a[1] if len(a) > 1 else "?"
    if out:
        print(f"    [GEO] bar={i} -> e={out['entry_level']:.2f} sl={out['sl']:.2f} "
              f"tp={out['tp']:.2f} src={out.get('source')} rr={out.get('structural_rr')}")
    else:
        print(f"    [GEO] bar={i} -> None")
    return out
opp._apply_range_geometry = _geo_trace

_orig_flip = opp._trend_flip_trade
def _flip_trace(*a, **k):
    out = _orig_flip(*a, **k)
    _fb = a[0]["htf4_bull"].iloc[a[1]] if "htf4_bull" in a[0].columns else "MISSING"
    print(f"    [FLIP] bar={a[1]} dir={a[2] if len(a)>2 else '?'} htf4_bull={_fb} -> {out}")
    return out
opp._trend_flip_trade = _flip_trace

_orig_gate = opp._final_rr_gate
def _gate_trace(trade, df, memory=None):
    out = _orig_gate(trade, df, memory)
    if trade is not None:
        print(f"    [GATE] in: {trade.get('direction')} e={trade.get('entry_price'):.2f} "
              f"sl={trade.get('stop_loss'):.2f} tp={trade.get('take_profit'):.2f} "
              f"path={trade.get('setup_path')} exec={trade.get('execution_type','?')}")
        if out is not None:
            print(f"    [GATE] out: e={out.get('entry_price'):.2f} sl={out.get('stop_loss'):.2f} "
                  f"tp={out.get('take_profit'):.2f}")
        else:
            print("    [GATE] out: None (rejected)")
    return out
opp._final_rr_gate = _gate_trace

_orig_sdt = opp.select_daily_trade

df, htf_slope_series = load_context("2026-09-18", "2026-09-18")
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

memory = MarketMemory()
registry = KeyLevelRegistry(max_levels=200, max_age_bars=500)
try:
    df4 = pd.read_csv(C.DATA_FILE_4H, sep=None, engine="python")
    if df4.shape[1] == 1:
        df4 = pd.read_csv(C.DATA_FILE_4H, sep=";")
    df4.columns = [c.lower().strip() for c in df4.columns]
    df4["datetime"] = pd.to_datetime(df4["datetime"], utc=True)
    h4 = df4.set_index("datetime").sort_index()
except Exception as e:
    print(f"4H load failed: {e}"); h4 = None
E.build_enhancement(df, h4, None,
                    htf_slope_series.tail(len(df)).reset_index(drop=True),
                    registry=registry)

day_records_all = []
for i in range(max(PCFG["warmup_bars"], 8), len(df)):
    dt = df["datetime"].iloc[i]
    day_records_all.append(dict(
        bar_idx=i, bar_time=dt,
        main_regime=str(df["main_regime"].iloc[i]),
        sub_classifier=str(df["sub_classifier"].iloc[i]),
        regime_score=float(df["regime_score"].iloc[i]),
        session_label=str(df["session_label"].iloc[i])
        if "session_label" in df.columns else "default"))

TARGETS = sys.argv[1:] or ["12:45", "14:00"]
for bar_idx in range(len(df)):
    if df["datetime"].iloc[bar_idx].date() != pd.Timestamp("2026-09-18").date():
        continue
    bt = df["datetime"].iloc[bar_idx]
    hhmm = str(bt)[11:16]
    if hhmm not in TARGETS:
        try:
            memory.advance(df, bar_idx)
        except Exception:
            pass
        continue
    print(f"== {hhmm} bar={bar_idx} ==")
    recent = max(0, bar_idx - 95)
    htf_val = float(htf_slope_series.iloc[recent:bar_idx + 1].median())
    trade = _orig_sdt(day_records=day_records_all, df=df, htf_slope_pct=htf_val,
                      analysis_bar_idx=bar_idx, memory=memory, registry=registry)
    if trade is not None:
        print(f"  SHIP {trade.get('direction')} e={trade.get('entry_price'):.2f} "
              f"sl={trade.get('stop_loss'):.2f} tp={trade.get('take_profit'):.2f} "
              f"path={trade.get('setup_path')} scenario={trade.get('setup_scenario')} "
              f"mode={trade.get('enh_entry_hint') or ''}")
    else:
        print("  FLAT")
    for d in getattr(memory, "defect_log", []):
        if d.get("bar") == bar_idx:
            print(f"    DEFECT: {d['defect']}")
    try:
        memory.advance(df, bar_idx)
    except Exception:
        pass
print("done")
