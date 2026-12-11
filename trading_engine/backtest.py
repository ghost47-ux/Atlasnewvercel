"""
backtest.py — Full backtesting harness for the Dynamic Opportunity Scoring Engine.

Pipeline:
  1. Load OHLCV data (primary + HTF)
  2. Build perception layer (features)
  3. Build regime layer (context)
  4. Run daily loop: score every session bar → select best trade
  5. Simulate each trade (bar-by-bar TP/SL)
  6. Produce comprehensive audit report

Optimization discipline:
  - Run in-sample first, then holdout separately
  - Keep changes only if BOTH in-sample and holdout improve
  - Document every hypothesis and result
  - Never tune thresholds to a specific date range

Usage:
  python run_backtest.py --iter ITER_NAME [--holdout] [--hypothesis "..."] [--edit "..."]
"""

import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

from .config import BACKTEST as BT_CFG, DECISION as DCFG, OPPORTUNITY as OPTY
from .data_loader import load_data, align_htf_to_primary
from .perception import build_perception
from .regime import build_regime
from .opportunity import select_daily_trade
from .decision import TradeNarrativeBuilder
from .execution import (
    ExecutionPlanner, ExecutionBacktester,
    ExecutionAudit, ExecutionOptimizer, format_execution_report,
)
from . import utils as U

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─── DATA PREPARATION ────────────────────────────────────────────────────────

def _read_ohlc_csv(path: str) -> pd.DataFrame:
    """Delimiter-resolving OHLC read (Sep 26 fidelity fix).

    The wrapper-bound day caches are semicolon-delimited for some days
    (sep8/9/10) and comma-delimited for others (sep17/18) — the LIVE bot
    always receives proper columns from the connector. Reading these raw
    made semicolon days load as a single unnamed column: the whole MTF
    layer died with KeyError 'datetime' ("MTF engine skipped") and the HTF
    open bias died with KeyError 'open' — silently degrading those
    backtests vs live and vs the other days (87 context columns absent).
    Resolution order mirrors data_loader.load_csv: sniffer -> ';' -> ','.
    """
    df = pd.read_csv(path, sep=None, engine="python")
    if df.shape[1] == 1:
        try:
            df = pd.read_csv(path, sep=";")
        except Exception:
            pass
    if df.shape[1] == 1:
        try:
            df = pd.read_csv(path, sep=",")
        except Exception:
            pass
    df.columns = [str(c).lower().strip() for c in df.columns]
    return df


def prepare_data(start: str, end: str) -> tuple:
    """Load and prepare primary + HTF data with optional MTF context."""
    from .config import DATA_FILE_4H, DATA_FILE_5MIN

    df_primary, df_htf = load_data(start=start, end=end, verbose=True)

    print("  Building perception layer ...")
    df_primary = build_perception(df_primary)

    print("  Building regime layer ...")
    df_primary = build_regime(df_primary)

    # ── Multi-Timeframe Engine: attach 4H and 5M context columns ─────────────
    try:
        from .mtf import MultiTimeframeEngine
        print("  Loading 4H and 5M timeframes for MTF engine ...")
        df_4h = _read_ohlc_csv(DATA_FILE_4H)
        df_5m = _read_ohlc_csv(DATA_FILE_5MIN)
        for _df in (df_4h, df_5m):
            if "datetime" in _df.columns:
                _df["datetime"] = pd.to_datetime(_df["datetime"], utc=True)

        # Filter 4H and 5M to the requested date range (avoids memory pressure)
        _start_dt = pd.Timestamp(start, tz="UTC")
        _end_dt   = pd.Timestamp(end,   tz="UTC")
        df_4h = df_4h[(df_4h["datetime"] >= _start_dt) & (df_4h["datetime"] <= _end_dt)]
        df_5m = df_5m[(df_5m["datetime"] >= _start_dt) & (df_5m["datetime"] <= _end_dt)]

        mtf = MultiTimeframeEngine()
        tf_processed = mtf.preprocess({
            "4H":  df_4h,
            "1H":  df_htf.copy() if df_htf is not None else df_4h,  # include 1H for APA
            "15M": df_primary,   # align_to_primary skips the primary TF
            "5M":  df_5m,
        })
        df_primary = mtf.align_to_primary(df_primary, tf_processed)
        n_mtf_cols = sum(1 for c in df_primary.columns if c.startswith("mtf_"))
        print(f"  MTF engine: {n_mtf_cols} context columns attached (4H + 1H + 5M).")
    except Exception as e:
        print(f"  [WARN] MTF engine skipped: {e} — continuing without MTF columns.")

    print("  Computing HTF slope context ...")
    htf_slope = _compute_htf_slope(df_primary, df_htf)
    # GOVERNANCE COLUMNS (Sep 28 foundation upgrade; DUAL-SERIES PARITY, Sep 29):
    # the returned htf_slope series is the LEGACY chain (ffilled 4H closes ->
    # LR-slope -> 200-bar percentile rank) — the exact input the deployed
    # engine internals (CRT staging, tradeability, exhaustion override) were
    # calibrated on. The responsive per-bar bias rides ONLY on the frame as
    # dir_bias/mkt_mode for the new consumers (APA live direction, path
    # router, evidence door). Two quantities, two audiences, zero overlap.
    try:
        from .utils import directional_bias, market_mode
        _g_idx = pd.DatetimeIndex(pd.to_datetime(df_primary["datetime"], utc=True)) \
            if "datetime" in df_primary.columns else df_primary.index
        _gb = directional_bias(
            pd.Series(df_primary["close"].to_numpy(float), index=_g_idx),
            pd.Series(df_primary["high"].to_numpy(float), index=_g_idx),
            pd.Series(df_primary["low"].to_numpy(float), index=_g_idx),
            window=48).reset_index(drop=True)
        df_primary["dir_bias"] = _gb.to_numpy()
        df_primary["mkt_mode"] = market_mode(_gb).to_numpy()
    except Exception as e:
        print(f"  [WARN] market mode columns skipped: {e}")

    # ── Enhancement layer: CRT/APA/SMC/MSNR detection ──────────────────────
    # ADAPTIVE: build_enhancement adds crt_* columns (CRT detection),
    # narrative columns (MSNR), SMC zones (FVG/OB/breaker), and HTF open bias.
    # These are required by select_daily_trade's CRT/APA primary paths.
    try:
        from .enhancement import build_enhancement
        from .key_level_registry import KeyLevelRegistry
        _reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
        # Safely get 5M data (may not exist if MTF engine loaded it)
        _m5 = None
        try:
            _m5 = df_5m if isinstance(df_5m, pd.DataFrame) and not df_5m.empty else None
        except Exception:
            pass
        _h4 = None
        try:
            _h4 = df_4h if isinstance(df_4h, pd.DataFrame) and not df_4h.empty else None
        except Exception:
            pass
        df_primary = build_enhancement(df_primary, _h4, _m5, htf_slope, registry=_reg)
        _crt_cols = sum(1 for c in df_primary.columns if c.startswith('crt_'))
        print(f"  Enhancement layer: {_crt_cols} CRT columns attached.")
    except Exception as e:
        print(f"  [WARN] Enhancement layer skipped: {e}")

    return df_primary, htf_slope


def _compute_htf_slope(df_primary: pd.DataFrame, df_htf: pd.DataFrame) -> pd.Series:
    """
    Per-bar HTF slope percentile rank [0,1] — LEGACY CHAIN, byte-identical
    to the deployed baseline (8793a96). The legacy engine internals (CRT
    staging, tradeability, exhaustion override) were calibrated over 100+
    iterations on THIS quantity; feeding them the responsive bias instead
    silently invalidated that calibration (sep18 +163 -> +36, sep17 +125
    -> +4 runs). The responsive per-bar bias rides separately on the frame
    as dir_bias/mkt_mode (GOVERNANCE COLUMNS in prepare_data).
    """
    # Align HTF close to each primary bar
    htf_close_aligned = align_htf_to_primary(df_primary, df_htf)
    htf_series = pd.Series(htf_close_aligned, index=df_primary.index).ffill()

    # Compute HTF LR slope
    from .utils import rolling_lr_slope_pct, rolling_pct_rank
    htf_slope_raw = rolling_lr_slope_pct(htf_series, window=20)
    htf_slope_pct = rolling_pct_rank(htf_slope_raw, window=200)
    return htf_slope_pct.fillna(0.5)


# ─── EXECUTION LAYER SINGLETONS (one planner + backtester per run) ────────────

_exec_planner    = ExecutionPlanner()
_exec_backtester = ExecutionBacktester()


# ─── MAIN BACKTEST LOOP ───────────────────────────────────────────────────────

def run_backtest(start: str, end: str, label: str) -> dict:
    """
    Run the full backtest for a date range.
    Returns dict with label, start, end, trades, df.
    """
    print(f"\n[BACKTEST] {label}: {start} -> {end}")

    # Preserve the live bot's three-day rolling context while evaluating only
    # the requested target day. Loading only the target date leaves the
    # perception/regime warmup with too few bars and is not a parity test.
    target_start = pd.Timestamp(start, tz="UTC")
    target_end = pd.Timestamp(end, tz="UTC")
    context_start = (target_start - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    df, htf_slope_series = prepare_data(context_start, end)
    print(f"  {len(df)} bars loaded and processed.")

    # ── Daily loop ─────────────────────────────────────────────────────────────
    warmup_bars = OPTY.get("min_bars_before_selection", 8)
    # Extra warmup from perception/regime
    from .config import PERCEPTION as PCFG
    total_warmup = PCFG["warmup_bars"]

    if "datetime" not in df.columns:
        df = df.reset_index()

    df["_date"]  = pd.to_datetime(df["datetime"]).dt.date
    days         = [day for day in sorted(df["_date"].unique())
                    if target_start.date() <= day <= target_end.date()]
    close_utc    = DCFG["session_close_utc"]
    open_utc     = OPTY.get("session_open_utc", 6)

    print(f"  Running opportunity scorer across {len(days)} trading days ...")
    trades = []
    narrative_builder = TradeNarrativeBuilder()

    for day in days:
        mask     = df["_date"] == day
        day_idxs = df.index[mask].tolist()

        # Skip warmup
        day_idxs = [i for i in day_idxs if i >= total_warmup]
        if not day_idxs:
            continue

        # Session filter: only bars within trading session
        session_idxs = [
            i for i in day_idxs
            if open_utc <= pd.to_datetime(df["datetime"].iloc[i]).hour < close_utc
        ]
        if not session_idxs:
            session_idxs = day_idxs

        # HTF slope for this day (median of session)
        day_htf = float(htf_slope_series.iloc[session_idxs].median()) \
                  if len(session_idxs) > 0 else 0.5

        # Build lightweight day records
        day_records = []
        for i in session_idxs:
            dt = df["datetime"].iloc[i]
            day_records.append(dict(
                bar_idx        = i,
                bar_time       = dt,
                main_regime    = str(df["main_regime"].iloc[i]),
                sub_classifier = str(df["sub_classifier"].iloc[i]),
                regime_score   = float(df["regime_score"].iloc[i]),
                session_label  = str(df.get("session_label", pd.Series("default")).iloc[i])
                                 if "session_label" in df.columns else "default",
            ))

        trade = select_daily_trade(
            day_records    = day_records,
            df             = df,
            htf_slope_pct  = day_htf,
        )
        if trade is None:
            continue

        # ── Execution Planner: HOW to enter ───────────────────────────────────
        exec_plan = _exec_planner.plan(trade, df)

        # ── Execution Backtester: simulate the chosen method ──────────────────
        simulated = _exec_backtester.simulate(trade, exec_plan, df)
        simulated["trade_date"] = str(day)

        # Attach narrative (brief version for report)
        simulated["narrative"] = _brief_narrative(simulated)
        trades.append(simulated)

    print(f"  Done. {len(trades)} trades across {len(days)} days.")

    # ── Execution audit ────────────────────────────────────────────────────────
    auditor   = ExecutionAudit()
    optimizer = ExecutionOptimizer()
    exec_audit   = auditor.compute(trades)
    exec_optimize= optimizer.evaluate(exec_audit, trades)

    return dict(label=label, start=start, end=end, trades=trades, df=df,
                exec_audit=exec_audit, exec_optimize=exec_optimize)


def _brief_narrative(trade: dict) -> str:
    """One-line narrative for the trade log CSV."""
    direction = trade.get("direction", "?")
    tier      = trade.get("setup_tier", "?")
    sub       = trade.get("sub_classifier", "?")
    rej_lbl   = trade.get("rejection_label", "")
    sweep     = trade.get("sweep_type", "NONE")
    struct    = trade.get("struct_label", "")
    reclaim   = trade.get("sweep_reclaim", False)

    parts = [f"{direction} | Tier-{tier} | {sub}"]
    if rej_lbl and rej_lbl != "NEUTRAL":
        parts.append(rej_lbl.lower().replace("_", " "))
    if reclaim and sweep != "NONE":
        parts.append(f"sweep+reclaim({sweep})")
    if struct and "UPTREND" in struct or "DOWNTREND" in struct or "MSS" in struct:
        parts.append(struct.lower().replace("_", " "))
    return " | ".join(parts)


# ─── STATISTICS ───────────────────────────────────────────────────────────────

def _stats(trades: list, label: str) -> dict:
    if not trades:
        return dict(label=label, n=0, win_rate="N/A", expectancy="N/A",
                    avg_win="N/A", avg_loss="N/A", total_pnl="N/A",
                    max_drawdown="N/A", profit_factor="N/A", sharpe="N/A")
    pnls   = [t["pnl"] for t in trades]
    wins   = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    equity = np.cumsum([0.0] + pnls) + BT_CFG["initial_equity"]
    peak   = np.maximum.accumulate(equity)
    max_dd = float((equity - peak).min())
    wr     = len(wins) / len(trades)
    avg_w  = float(np.mean(wins))   if wins   else 0.0
    avg_l  = float(np.mean(losses)) if losses else 0.0
    exp    = wr * avg_w + (1 - wr) * avg_l
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = round(gross_profit / gross_loss, 4) if gross_loss else "inf"
    # Sharpe (simplified: mean/std of PnL, annualised approx)
    pnl_std = float(np.std(pnls)) if len(pnls) > 1 else 1.0
    sharpe  = round((float(np.mean(pnls)) / (pnl_std + 1e-10)) * np.sqrt(252), 3)
    return dict(
        label=label, n=len(trades),
        win_rate    = round(wr * 100, 2),
        expectancy  = round(exp, 4),
        avg_win     = round(avg_w, 4),
        avg_loss    = round(avg_l, 4),
        total_pnl   = round(sum(pnls), 4),
        max_drawdown= round(max_dd, 4),
        profit_factor = profit_factor,
        sharpe      = sharpe,
    )


def _regime_breakdown(trades: list) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    rows = [dict(
        main_regime    = t.get("main_regime",    "?"),
        sub_classifier = t.get("sub_classifier", "?"),
        setup_tier     = t.get("setup_tier",     "C"),
        setup_scenario = t.get("setup_scenario", "NONE"),
        forced         = t.get("forced_low_confidence", False),
        pnl = t["pnl"], win = t["win"],
    ) for t in trades]
    df = pd.DataFrame(rows)
    return df.groupby(["main_regime", "sub_classifier", "setup_tier", "forced"]).agg(
        n          = ("pnl",  "count"),
        win_rate   = ("win",  lambda x: round(x.mean() * 100, 1)),
        avg_pnl    = ("pnl",  "mean"),
        total_pnl  = ("pnl",  "sum"),
    ).round(4).reset_index()


def _setup_breakdown(trades: list) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    rows = [dict(
        tier     = t.get("setup_tier",     "C"),
        scenario = t.get("setup_scenario", "NONE"),
        quality  = t.get("setup_quality",  0),
        forced   = t.get("forced_low_confidence", False),
        pnl = t["pnl"], win = t["win"],
    ) for t in trades]
    df = pd.DataFrame(rows)
    return df.groupby(["tier", "scenario", "forced"]).agg(
        n          = ("pnl",  "count"),
        avg_quality= ("quality", "mean"),
        win_rate   = ("win",  lambda x: round(x.mean() * 100, 1)),
        avg_pnl    = ("pnl",  "mean"),
        total_pnl  = ("pnl",  "sum"),
    ).round(4).reset_index()


def _layer_attribution(trades: list) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    keys = ["structure_score", "character_score", "location_score",
            "liquidity_score", "exhaustion_score"]
    rows = [{"win": t["win"], **{k: t.get(k, 0.0) for k in keys}} for t in trades]
    df   = pd.DataFrame(rows)
    out  = df.groupby("win")[keys].mean().round(3)
    out.index = ["Loss", "Win"]
    return out


def _behavior_attribution(trades: list) -> pd.DataFrame:
    """New: break down by behavior engine scores."""
    if not trades:
        return pd.DataFrame()
    keys = [
        "rejection_long", "rejection_short",
        "momentum_label", "exhaustion_label", "compression_label",
        "sweep_type", "sweep_reclaim",
        "struct_label", "narrative_mult",
        "long_penalty", "short_penalty",
    ]
    rows = [{"win": t["win"], "direction": t.get("direction", "?"),
             **{k: t.get(k, None) for k in keys}} for t in trades]
    df = pd.DataFrame(rows)

    # Win/loss by behavior label
    label_perf = df.groupby(["momentum_label", "win"]).size().unstack(fill_value=0)
    return label_perf


# ─── REPORT WRITER ────────────────────────────────────────────────────────────

def write_report(result: dict, iteration_name: str,
                 hypothesis: str = "", edit_made: str = "") -> str:
    all_records  = result["trades"]
    label        = iteration_name
    exec_audit   = result.get("exec_audit",   {})
    exec_optimize= result.get("exec_optimize",{})

    # Only count actually-filled trades in analysis stats (not MISSED/UNFILLED)
    trades  = [t for t in all_records if t.get("exec_status") not in
               ("MISSED_OPPORTUNITY", "UNFILLED")]
    missed  = [t for t in all_records if t.get("exec_status") == "MISSED_OPPORTUNITY"]
    unfilled= [t for t in all_records if t.get("exec_status") == "UNFILLED"]

    std_t   = [t for t in trades if not t.get("forced_low_confidence")]
    forced_t= [t for t in trades if t.get("forced_low_confidence") and not t.get("degenerate_forced")]
    degen_t = [t for t in trades if t.get("degenerate_forced")]
    rr_fb_t = [t for t in trades if not t.get("used_structural_tp", True)]

    tier_a_t = [t for t in trades if t.get("setup_tier") == "A"]
    tier_b_t = [t for t in trades if t.get("setup_tier") == "B"]
    tier_c_t = [t for t in trades if t.get("setup_tier") == "C"]

    all_s  = _stats(trades,   "All")
    std_s  = _stats(std_t,    "Standard")
    fa_s   = _stats(forced_t, "Forced")
    dg_s   = _stats(degen_t,  "Degenerate")
    ta_s   = _stats(tier_a_t, "Tier-A")
    tb_s   = _stats(tier_b_t, "Tier-B")
    tc_s   = _stats(tier_c_t, "Tier-C")

    reg_bkd   = _regime_breakdown(trades)
    setup_bkd = _setup_breakdown(trades)
    layer_at  = _layer_attribution(trades)

    day_pnl = {}
    for t in trades:
        d = t.get("trade_date", "")
        day_pnl[d] = day_pnl.get(d, 0.0) + t["pnl"]

    best_day   = max(day_pnl, key=day_pnl.get)  if day_pnl else "N/A"
    worst_day  = min(day_pnl, key=day_pnl.get)  if day_pnl else "N/A"
    best_trade = max(trades, key=lambda t: t["pnl"])  if trades else None
    worst_trade= min(trades, key=lambda t: t["pnl"])  if trades else None

    # Save CSVs
    trades_path = RESULTS_DIR / f"trades_{label}.csv"
    safe = [{k: v for k, v in t.items()
             if k not in ("df", "detail") and not callable(v)} for t in trades]
    pd.DataFrame(safe).to_csv(trades_path, index=False)

    regime_path = RESULTS_DIR / f"regime_{label}.csv"
    reg_bkd.to_csv(regime_path, index=False)

    setup_path = RESULTS_DIR / f"setup_{label}.csv"
    setup_bkd.to_csv(setup_path, index=False)

    sep = "=" * 72
    L   = [sep]
    L.append("DYNAMIC OPPORTUNITY SCORING ENGINE — ITERATION AUDIT")
    L.append(f"Label  : {label}")
    L.append(f"Period : {result['start']} to {result['end']}")
    L.append(f"Opportunities: {len(all_records)}  "
             f"(filled={len(trades)}, missed={len(missed)}, unfilled={len(unfilled)})")
    L.append(f"  Filled:  standard={len(std_t)}, forced={len(forced_t)}, degenerate={len(degen_t)}")
    L.append(f"TP src : structural={len(trades)-len(rr_fb_t)}, rr_fallback={len(rr_fb_t)}")
    L.append(sep)

    L.append("\n── HYPOTHESIS ─────────────────────────────────────────────────────────")
    L.append(hypothesis or "(none recorded)")
    L.append("\n── EDIT MADE ───────────────────────────────────────────────────────────")
    L.append(edit_made or "(baseline run)")

    L.append("\n── PERFORMANCE SUMMARY ─────────────────────────────────────────────────")
    for s in [all_s, std_s, fa_s, dg_s]:
        L.append(
            f"  [{s['label']:11s}]  n={s['n']:4d}  WR={s['win_rate']}%  "
            f"Exp={s['expectancy']}  AvgW={s['avg_win']}  AvgL={s['avg_loss']}  "
            f"TotalPnL={s['total_pnl']}  MaxDD={s['max_drawdown']}  Sharpe={s['sharpe']}"
        )

    L.append("\n── TIER BREAKDOWN ──────────────────────────────────────────────────────")
    for s in [ta_s, tb_s, tc_s]:
        L.append(
            f"  [{s['label']:8s}]  n={s['n']:4d}  WR={s['win_rate']}%  "
            f"Exp={s['expectancy']}  TotalPnL={s['total_pnl']}"
        )

    L.append("\n── RR-FALLBACK TP BUCKET ───────────────────────────────────────────────")
    rr_s = _stats(rr_fb_t, "RR-Fallback")
    L.append(f"  [{rr_s['label']:11s}]  n={rr_s['n']:4d}  WR={rr_s['win_rate']}%  "
             f"Exp={rr_s['expectancy']}  TotalPnL={rr_s['total_pnl']}")

    L.append("\n── SETUP SCENARIO BREAKDOWN ────────────────────────────────────────────")
    L.append(setup_bkd.to_string(index=False) if not setup_bkd.empty else "  (no data)")

    L.append("\n── BEST / WORST DAYS ───────────────────────────────────────────────────")
    L.append(f"  Best day : {best_day}  PnL={day_pnl.get(best_day, 0):.4f}")
    L.append(f"  Worst day: {worst_day}  PnL={day_pnl.get(worst_day, 0):.4f}")
    if best_trade:
        L.append(f"  Best trade : date={best_trade.get('trade_date','')}  "
                 f"tier={best_trade.get('setup_tier','')}  "
                 f"score={best_trade.get('opportunity_score',0):.3f}  "
                 f"regime={best_trade.get('sub_classifier','')}  "
                 f"pnl={best_trade['pnl']:.4f}")
        L.append(f"    narrative: {best_trade.get('narrative','')}")
    if worst_trade:
        L.append(f"  Worst trade: date={worst_trade.get('trade_date','')}  "
                 f"tier={worst_trade.get('setup_tier','')}  "
                 f"score={worst_trade.get('opportunity_score',0):.3f}  "
                 f"regime={worst_trade.get('sub_classifier','')}  "
                 f"pnl={worst_trade['pnl']:.4f}")
        L.append(f"    narrative: {worst_trade.get('narrative','')}")

    L.append("\n── REGIME BREAKDOWN ────────────────────────────────────────────────────")
    L.append(reg_bkd.to_string(index=False) if not reg_bkd.empty else "  (no data)")

    L.append("\n── LAYER ATTRIBUTION  (mean scores: Win vs Loss) ────────────────────────")
    L.append(layer_at.to_string() if not layer_at.empty else "  (no data)")

    # Behavior engine attribution (new)
    L.append("\n── BEHAVIOR ENGINE ATTRIBUTION ─────────────────────────────────────────")
    if trades:
        sweep_types = Counter(t.get("sweep_type", "NONE") for t in trades)
        L.append("  Sweep types encountered:")
        for st, cnt in sweep_types.most_common(8):
            wins_st = sum(1 for t in trades if t.get("sweep_type") == st and t["win"])
            L.append(f"    {st:30s}  n={cnt:3d}  WR={100*wins_st/(cnt+1e-6):.0f}%")

        reclaim_trades = [t for t in trades if t.get("sweep_reclaim")]
        non_reclaim    = [t for t in trades if not t.get("sweep_reclaim")]
        rc_s  = _stats(reclaim_trades, "Sweep+Reclaim")
        nrc_s = _stats(non_reclaim,    "No-Reclaim")
        L.append(f"\n  Sweep+Reclaim:  n={rc_s['n']}  WR={rc_s['win_rate']}%  Exp={rc_s['expectancy']}")
        L.append(f"  No-Reclaim:     n={nrc_s['n']}  WR={nrc_s['win_rate']}%  Exp={nrc_s['expectancy']}")

        # Penalty analysis
        penalized = [t for t in trades if t.get("long_penalty", 1.0) < 0.95 or
                     t.get("short_penalty", 1.0) < 0.95]
        non_pen   = [t for t in trades if t not in penalized]
        pen_s   = _stats(penalized, "Penalized")
        npen_s  = _stats(non_pen,   "Clean")
        L.append(f"\n  Penalized trades: n={pen_s['n']}  WR={pen_s['win_rate']}%  Exp={pen_s['expectancy']}")
        L.append(f"  Clean trades:     n={npen_s['n']}  WR={npen_s['win_rate']}%  Exp={npen_s['expectancy']}")

        # Narrative alignment analysis
        boosted = [t for t in trades if t.get("narrative_mult", 1.0) > 1.0]
        dampened= [t for t in trades if t.get("narrative_mult", 1.0) < 1.0]
        boost_s = _stats(boosted,  "Narrative-Boosted")
        damp_s  = _stats(dampened, "Narrative-Dampened")
        L.append(f"\n  Narrative boosted: n={boost_s['n']}  WR={boost_s['win_rate']}%  Exp={boost_s['expectancy']}")
        L.append(f"  Narrative dampened:n={damp_s['n']}  WR={damp_s['win_rate']}%  Exp={damp_s['expectancy']}")

    # ── EXECUTION PLANNER SECTION ─────────────────────────────────────────────
    if exec_audit:
        exec_text = format_execution_report(exec_audit, exec_optimize)
        L.append(exec_text)

        # Breakdown by execution type + analysis outcome
        filled_trades = [t for t in trades if t.get("exec_status") not in
                         ("MISSED_OPPORTUNITY", "UNFILLED", None)]
        missed_trades = [t for t in trades if t.get("exec_status") == "MISSED_OPPORTUNITY"]

        if filled_trades:
            L.append("\n── EXECUTION TYPE × ANALYSIS QUALITY ──────────────────────────────────")
            for exec_t in ["MARKET", "LIMIT", "STOP"]:
                subset = [t for t in filled_trades if t.get("exec_type") == exec_t]
                if not subset:
                    continue
                es = _stats(subset, exec_t)
                tier_a_sub = [t for t in subset if t.get("setup_tier") == "A"]
                tier_b_sub = [t for t in subset if t.get("setup_tier") == "B"]
                L.append(f"  {exec_t:7s}: n={es['n']:3d}  WR={es['win_rate']}%  "
                         f"Exp={es['expectancy']}  PnL={es['total_pnl']}")
                for sub_tier, lbl in [(tier_a_sub, "Tier-A"), (tier_b_sub, "Tier-B")]:
                    if sub_tier:
                        ss = _stats(sub_tier, lbl)
                        L.append(f"    └ {lbl}: n={ss['n']}  WR={ss['win_rate']}%  "
                                 f"Exp={ss['expectancy']}")

        # R-probability analysis: were the planner's probability estimates calibrated?
        if len(filled_trades) >= 10:
            L.append("\n── EXECUTION PROBABILITY CALIBRATION ──────────────────────────────────")
            r_probs = [t.get("retracement_prob", 0.5) for t in filled_trades]
            c_probs = [t.get("continuation_prob", 0.5) for t in filled_trades]
            wins_ft = [t for t in filled_trades if t.get("win")]
            losses_ft = [t for t in filled_trades if not t.get("win")]
            w_r = np.mean([t.get("retracement_prob", 0.5) for t in wins_ft])   if wins_ft   else 0
            l_r = np.mean([t.get("retracement_prob", 0.5) for t in losses_ft]) if losses_ft else 0
            w_c = np.mean([t.get("continuation_prob", 0.5) for t in wins_ft])   if wins_ft   else 0
            l_c = np.mean([t.get("continuation_prob", 0.5) for t in losses_ft]) if losses_ft else 0
            L.append(f"  Avg retracement_prob — Wins: {w_r:.3f}  Losses: {l_r:.3f}")
            L.append(f"  Avg continuation_prob — Wins: {w_c:.3f}  Losses: {l_c:.3f}")
            L.append(f"  Avg r_prob overall: {np.mean(r_probs):.3f}")
            L.append(f"  Avg c_prob overall: {np.mean(c_probs):.3f}")

            # Entry efficiency by tier
            for tier in ["A", "B", "C"]:
                sub = [t for t in filled_trades if t.get("setup_tier") == tier
                       and t.get("entry_efficiency") is not None]
                if sub:
                    avg_eff = np.mean([t["entry_efficiency"] for t in sub])
                    L.append(f"  Avg entry efficiency Tier-{tier} (n={len(sub)}): {avg_eff:.4f}")

        # Missed opportunity summary
        if missed_trades:
            missed_val = sum(t.get("missed_pnl", 0.0) for t in missed_trades)
            L.append(f"\n── MISSED OPPORTUNITIES ───────────────────────────────────────────────")
            L.append(f"  n={len(missed_trades)}  Total missed PnL={missed_val:.4f}")
            L.append(f"  (These are EXECUTION failures — the analysis was correct)")
            by_type = Counter(t.get("exec_type","?") for t in missed_trades)
            for k, v in by_type.most_common():
                sub_miss = [t for t in missed_trades if t.get("exec_type") == k]
                sub_val  = sum(t.get("missed_pnl", 0) for t in sub_miss)
                L.append(f"    {k}: n={v}  missed PnL={sub_val:.4f}")

    L.append(f"\n{sep}\n")

    text = "\n".join(L)
    summary_path = RESULTS_DIR / f"summary_{label}.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(text)

    # Also save execution audit separately
    if exec_audit:
        exec_path = RESULTS_DIR / f"execution_{label}.txt"
        with open(exec_path, "w", encoding="utf-8") as f:
            f.write(format_execution_report(exec_audit, exec_optimize))

    # Print a brief summary instead of full report text to avoid UTF-8 encoding issues
    # on Windows consoles. Full report is saved to file with UTF-8 encoding.
    lines = text.split('\n')
    for line in lines[:30]:  # Show only first 30 lines
        try:
            print(line)
        except UnicodeEncodeError:
            safe = line.encode('cp1252', errors='replace').decode('cp1252')
            print(safe)
    print(f"[... full report written to {summary_path} ...]")
    print(f"  Total trades: {len(trades)}")
    print(f"  Win rate: {all_s['win_rate']}%  Total PnL: {all_s['total_pnl']}")
    print(f"[Saved] {summary_path}")
    print(f"[Saved] {trades_path}")
    return str(summary_path)


# ─── ITERATION LOG ────────────────────────────────────────────────────────────

def log_iteration(label: str, hypothesis: str, edit_made: str,
                  insample_stats: dict, holdout_stats: dict = None,
                  kept: bool = True) -> None:
    """Append to the iteration log file."""
    log_path = RESULTS_DIR / "iteration_log.txt"
    sep = "-" * 60
    lines = [
        sep,
        f"ITERATION: {label}",
        f"Hypothesis: {hypothesis}",
        f"Edit:       {edit_made}",
        f"In-sample:  n={insample_stats.get('n','?')}  WR={insample_stats.get('win_rate','?')}%  "
        f"Exp={insample_stats.get('expectancy','?')}  MaxDD={insample_stats.get('max_drawdown','?')}",
    ]
    if holdout_stats:
        lines.append(
            f"Holdout:    n={holdout_stats.get('n','?')}  WR={holdout_stats.get('win_rate','?')}%  "
            f"Exp={holdout_stats.get('expectancy','?')}  MaxDD={holdout_stats.get('max_drawdown','?')}"
        )
    lines.append(f"Decision:   {'KEPT' if kept else 'REVERTED'}")
    lines.append("")
    with open(log_path, "a") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[Log] Iteration recorded: {label}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from .config import BACKTEST as BT

    p = argparse.ArgumentParser(description="Dynamic Opportunity Scoring Engine Backtest")
    p.add_argument("--iter",       required=True,  help="Iteration name (e.g. BASELINE_V1)")
    p.add_argument("--holdout",    action="store_true", help="Run on holdout period")
    p.add_argument("--hypothesis", default="",     help="Hypothesis being tested")
    p.add_argument("--edit",       default="",     help="What was changed")
    args = p.parse_args()

    from .config import INSAMPLE_START, INSAMPLE_END, HOLDOUT_START, HOLDOUT_END
    if args.holdout:
        start, end = HOLDOUT_START, HOLDOUT_END
    else:
        start, end = INSAMPLE_START, INSAMPLE_END

    result = run_backtest(start, end, label=args.iter)
    write_report(result, args.iter, hypothesis=args.hypothesis, edit_made=args.edit)
