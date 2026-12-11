"""
fast_parity.py — honest, live-shaped backtest + full decision journal.

PARITY (the point of this file)
  Every decision bar is evaluated through trading_engine.live_context, the SAME
  builder the deployed loop uses: 15M 384-bar warm-up -> 288 analysis bars,
  1H 96, 4H 24, 5M 864, every frame cut causally at that bar's close. No future
  4H file, no second enhancement pass, no per-bar rolling HTF median that live
  does not use, no memory.advance() the engine already performs.

  A harness that is "wider" than live is not evidence about live. This one is
  not wider: same windows, same order, same inputs.

HONEST EXECUTION
  * one decision per CLOSED 15M bar (24/5, no session filter);
  * MARKET fills at the ACTUAL close of the signal bar (live price);
  * LIMIT/STOP fill only if price trades to the level on a LATER bar;
  * TP reached before the resting order fills -> MISSED (TP_CONSUMED);
  * SL reached before a STOP trigger -> MISSED (SL_FIRST);
  * resting orders die after --ledger-window bars (production ledger);
  * on the fill bar SL counts if pierced, TP is never awarded;
  * SL before TP on every later bar; trades are closed at the day's last bar.

JOURNAL (per day, in results/<label>/)
  <day>.journal.jsonl  one line per decision bar
  <day>.summary.json   metrics overall / per path / scenario / regime / hour
  <day>.md             human-readable report

Usage:
    python fast_parity.py --start 2026-11-16 --end 2026-11-20 \
        --data-dir cache/recent --workers 2 --label nov16_20_liveshape
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ─── data wiring (harness-level patch only) ─────────────────────────────────

def patch_data_files(data_dir: str) -> None:
    from trading_engine import config as C

    d = Path(data_dir)
    C.DATA_FILE_15MIN = str(d / "XAUUSD_15min.csv")
    C.DATA_FILE_1H = str(d / "XAUUSD_1h.csv")
    C.DATA_FILE_4H = str(d / "XAUUSD_4h.csv")
    C.DATA_FILE_5MIN = str(d / "XAUUSD_5min.csv")
    C.DATA_FILE_5MIN_FALLBACK = str(d / "XAUUSD_5min.csv")
    for p in (C.DATA_FILE_15MIN, C.DATA_FILE_1H, C.DATA_FILE_4H, C.DATA_FILE_5MIN):
        if not Path(p).exists():
            raise FileNotFoundError(p)


def _j(o):
    """JSON-safe copy (numpy scalars, NaN, timestamps)."""
    if isinstance(o, dict):
        return {str(k): _j(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_j(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    if o is None or isinstance(o, (str, int, bool)):
        return o
    if isinstance(o, (pd.Series, pd.DataFrame)):
        return None
    return str(o)


_VETO_PREFIX = re.compile(
    r"^([A-Z][A-Z0-9_ /\-]{2,42}?) (?:veto|rejected|refused|blocked|skip)")


def _veto_key(text: str) -> str:
    s = " ".join(str(text).split())
    m = _VETO_PREFIX.match(s)
    if m:
        return m.group(1).strip()
    for pref, name in (("No structural range", "No structural range"),
                       ("Path-flip", "Path-flip"),
                       ("BOOK:", "BOOK: position conflict"),
                       ("Premium/discount", "Premium/discount gate"),
                       ("SESSION-HTF-DRIFT", "SESSION-HTF-DRIFT"),
                       ("PHANTOM-LIMIT", "PHANTOM-LIMIT")):
        if s.startswith(pref):
            return name
    return " ".join(s.split()[:5])


def _num(v, default=None):
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


# ─── honest fill simulation (numpy) ─────────────────────────────────────────

def simulate(i: int, direction: str, entry: float, sl: float, tp: float,
             H: np.ndarray, L: np.ndarray, C: np.ndarray,
             ledger_window: int, kind: str | None = None) -> dict:
    """Simulate one signal with the production order semantics.

    ``kind`` is the FINAL order expression the engine emitted
    (MARKET/LIMIT/STOP).  When supplied it is authoritative: a deliberate
    resting LIMIT a few points from the close is still a resting order, not a
    market fill.  The old distance-only inference silently converted every
    retrace limit inside the $5 "market band" into an immediate fill at the
    close, which is not what production does and changed both fill counts and
    prices.  Distance inference remains only as the fallback for callers that
    have no signal type (older journals).
    """
    n = len(H)
    close = float(C[i])
    band = 5.0
    eps = 0.01

    hinted = str(kind or "").strip().upper()
    if hinted in ("MARKET", "LIMIT", "STOP"):
        kind = hinted
    elif direction == "LONG":
        kind = ("MARKET" if close - band <= entry <= close + eps
                else "LIMIT" if entry < close - band else "STOP")
    else:
        kind = ("MARKET" if close - eps <= entry <= close + band
                else "LIMIT" if entry > close + band else "STOP")

    base = dict(exec_kind=kind, signal_price=round(close, 2),
                quote_vs_price=round(float(entry) - close, 2))

    def missed(reason: str) -> dict:
        return {**base, "outcome": "MISSED", "reason": reason, "pnl": 0.0,
                "r_multiple": 0.0, "fill_price": None, "exit_price": None,
                "exit_bar": None, "bars_held": 0, "mfe": 0.0, "mae": 0.0,
                "fill_delay": 0}

    if kind == "MARKET":
        fill_price, fill_bar = close, i
    else:
        fill_bar = None
        expired = False
        for j in range(i + 1, n):
            if direction == "LONG":
                touched = L[j] <= entry if kind == "LIMIT" else H[j] >= entry
                tp_hit, sl_hit = H[j] >= tp, L[j] <= sl
            else:
                touched = H[j] >= entry if kind == "LIMIT" else L[j] <= entry
                tp_hit, sl_hit = L[j] <= tp, H[j] >= sl
            if touched:
                fill_bar = j
                break
            if tp_hit:
                return missed("TP_CONSUMED")
            if sl_hit:
                return missed("SL_FIRST")
            if ledger_window and (j - i) >= ledger_window:
                expired = True
                break
        if fill_bar is None:
            if expired:
                # The ledger window closed, but the story is not over.  The
                # old label merged three different cases: (a) the target was
                # traded while the quote waited — that is TP_CONSUMED, the
                # entry-location/fill-probability defect, not an expiry;
                # (b) the entry was touched later — the quote was right, the
                # window was short; (c) a genuine expiry.  Classify honestly
                # so the repair work optimises against real reasons.
                for j in range(i + 1, n):
                    if direction == "LONG":
                        if H[j] >= tp:
                            return missed("TP_CONSUMED")
                        if L[j] <= entry:
                            return missed("WINDOW_EXPIRED")
                    else:
                        if L[j] <= tp:
                            return missed("TP_CONSUMED")
                        if H[j] >= entry:
                            return missed("WINDOW_EXPIRED")
                return missed("WINDOW_EXPIRED")
            return missed("NEVER_TOUCHED")
        fill_price = float(entry)

    if kind != "MARKET":
        pierced = (L[fill_bar] <= sl) if direction == "LONG" else (H[fill_bar] >= sl)
        if pierced:
            pnl = (sl - fill_price) if direction == "LONG" else (fill_price - sl)
            return {**base, "outcome": "SL", "pnl": round(pnl, 2),
                    "r_multiple": round(pnl / max(abs(fill_price - sl), 1e-9), 2),
                    "fill_price": round(fill_price, 2), "exit_price": round(sl, 2),
                    "exit_bar": int(fill_bar), "bars_held": 1,
                    "mfe": round(max(0.0, (H[fill_bar] - fill_price) if direction == "LONG"
                                     else (fill_price - L[fill_bar])), 2),
                    "mae": round(max(0.0, (fill_price - L[fill_bar]) if direction == "LONG"
                                     else (H[fill_bar] - fill_price)), 2),
                    "fill_delay": int(fill_bar - i)}

    outcome, exit_price, exit_bar, mfe, mae = "OPEN", None, None, 0.0, 0.0
    for j in range(fill_bar + 1, n):
        if direction == "LONG":
            if L[j] <= sl:
                outcome, exit_price, exit_bar = "SL", sl, j
                break
            if H[j] >= tp:
                outcome, exit_price, exit_bar = "TP", tp, j
                break
            fav, adv = H[j] - fill_price, fill_price - L[j]
        else:
            if H[j] >= sl:
                outcome, exit_price, exit_bar = "SL", sl, j
                break
            if L[j] <= tp:
                outcome, exit_price, exit_bar = "TP", tp, j
                break
            fav, adv = fill_price - L[j], H[j] - fill_price
        mfe, mae = max(mfe, fav), max(mae, adv)

    if outcome == "OPEN":
        outcome, exit_price, exit_bar = "EOD", float(C[-1]), n - 1

    pnl = (exit_price - fill_price) if direction == "LONG" else (fill_price - exit_price)
    return {**base, "outcome": outcome, "pnl": round(pnl, 2),
            "r_multiple": round(pnl / max(abs(fill_price - sl), 1e-9), 2),
            "fill_price": round(fill_price, 2), "exit_price": round(exit_price, 2),
            "exit_bar": int(exit_bar), "bars_held": int(exit_bar - fill_bar),
            "mfe": round(mfe, 2), "mae": round(mae, 2),
            "fill_delay": int(fill_bar - i) if kind != "MARKET" else 0}


# ─── metrics ────────────────────────────────────────────────────────────────

def metrics(rows: list[dict]) -> dict:
    filled = [r for r in rows if r["outcome"] != "MISSED"]
    missed = [r for r in rows if r["outcome"] == "MISSED"]
    wins = [r for r in filled if r["pnl"] > 0]
    losses = [r for r in filled if r["pnl"] <= 0]
    total = sum(r["pnl"] for r in filled)
    eq = np.concatenate([[0.0], np.cumsum([r["pnl"] for r in filled])]) if filled else np.array([0.0])
    dd = float((np.maximum.accumulate(eq) - eq).max())
    return {
        "signals": len(rows), "filled": len(filled), "missed": len(missed),
        "wins": len(wins), "losses": len(losses),
        "wr": round(len(wins) / len(filled) * 100, 1) if filled else 0.0,
        "pnl": round(total, 2),
        "ev": round(total / len(filled), 2) if filled else 0.0,
        "pf": round(sum(r["pnl"] for r in wins) / abs(sum(r["pnl"] for r in losses)), 2)
        if losses and sum(r["pnl"] for r in losses) != 0 else None,
        "dd": round(dd, 2),
        "missed_reasons": dict(Counter(r["reason"] for r in missed)),
    }


def _bucket(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[str(r.get(key) or "?")].append(r)
    return {k: metrics(v) for k, v in sorted(out.items())}


# ─── one trading day ────────────────────────────────────────────────────────

def run_day(day: str, data_dir: str, ledger_window: int,
            max_cycles: int | None, outdir: str, label: str) -> dict:
    patch_data_files(data_dir)

    from trading_engine import config as C
    from trading_engine.backtest import _read_ohlc_csv
    from trading_engine.live_context import prepare_live_context, last_registry
    from trading_engine.opportunity import (select_daily_trade,
                                           _resolve_trade_order_kind)
    from trading_engine.gate_census import set_current_bar, record_ship, turnstile_snapshot
    from trading_engine.state_memory import MarketMemory
    from trading_engine.market_read import read_market
    from trading_engine.config import PERCEPTION as PCFG

    t0 = time.perf_counter()
    day_ts = pd.Timestamp(day, tz="UTC")

    raw = {}
    for key, path in (("15m", C.DATA_FILE_15MIN), ("1h", C.DATA_FILE_1H),
                      ("4h", C.DATA_FILE_4H), ("5m", C.DATA_FILE_5MIN)):
        d = _read_ohlc_csv(path)
        d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
        raw[key] = d.sort_values("datetime").drop_duplicates("datetime", keep="first")

    r15 = raw["15m"].reset_index(drop=True)
    H = r15["high"].to_numpy(dtype=float)
    L = r15["low"].to_numpy(dtype=float)
    C_ = r15["close"].to_numpy(dtype=float)
    O = r15["open"].to_numpy(dtype=float)
    DTs = [pd.Timestamp(x).isoformat() for x in r15["datetime"]]

    day_mask = r15["datetime"].dt.date == day_ts.date()
    day_positions = [int(p) for p in np.flatnonzero(day_mask.to_numpy())]
    if not day_positions:
        return {"day": day, "summary_path": None, "metrics": metrics([]), "timing": {}}
    day_end = day_positions[-1]
    n_day = day_end + 1
    # arrays capped at the day's last bar: a trade cannot exit after the day
    Hd, Ld, Cd = H[:n_day], L[:n_day], C_[:n_day]

    if max_cycles is not None:
        day_positions = day_positions[:max_cycles]

    warmup = max(int(PCFG["warmup_bars"]), 8)
    memory = MarketMemory()
    signals: list[dict] = []
    out = Path(outdir) / label
    out.mkdir(parents=True, exist_ok=True)
    jpath = out / f"{day}.journal.jsonl"
    seen_defects: set[tuple] = set()
    decisions = 0
    t_loop = time.perf_counter()

    with jpath.open("w", encoding="utf-8") as jf:
        for gidx in day_positions:
            as_of = r15["datetime"].iloc[gidx]
            ctx = prepare_live_context(raw["15m"], raw["1h"], raw["4h"], raw["5m"],
                                       as_of=as_of)
            if ctx is None:
                continue
            decisions += 1
            df, htf = ctx
            i = len(df) - 1
            registry = last_registry()
            set_current_bar(df, i)

            post = [j for j in range(len(df)) if j >= warmup]
            if len(post) < 8:
                continue
            day_records = [
                dict(bar_idx=j, bar_time=df["datetime"].iloc[j],
                     main_regime=str(df["main_regime"].iloc[j]),
                     sub_classifier=str(df["sub_classifier"].iloc[j]),
                     regime_score=float(df["regime_score"].iloc[j]),
                     session_label=str(df["session_label"].iloc[j])
                     if "session_label" in df.columns else "default")
                for j in post
            ]
            # live: median of the last 96 post-warm-up slope values
            med = float(htf.iloc[post[-96:]].median()) if post else 0.5

            trade = select_daily_trade(day_records=day_records, df=df,
                                       htf_slope_pct=med, analysis_bar_idx=i,
                                       memory=memory, registry=registry)
            if trade is not None:
                record_ship(df, i, trade)
            # NOTE: no memory.advance() here — select_daily_trade already
            # advances memory to analysis_bar_idx, exactly as live does.

            row = df.iloc[i]
            main_reg = str(row.get("main_regime", ""))
            sub_clf = str(row.get("sub_classifier", ""))
            rl = read_market(df, i, "LONG", main_reg, sub_clf)
            rs = read_market(df, i, "SHORT", main_reg, sub_clf)

            snap = turnstile_snapshot(df)
            gates = snap.get("gates") or []
            new_defects = []
            for e in memory.defect_log:
                key = (e.get("bar"), str(e.get("defect"))[:120])
                if key[0] is not None and key not in seen_defects:
                    seen_defects.add(key)
                    new_defects.append(e)

            fwd16_hi = float(H[gidx + 1: gidx + 17].max()) if gidx + 1 < n_day else float(H[gidx])
            fwd16_lo = float(L[gidx + 1: gidx + 17].min()) if gidx + 1 < n_day else float(L[gidx])
            day_hi = float(H[gidx:n_day].max())
            day_lo = float(L[gidx:n_day].min())
            atr = _num(row.get("atr"), 0.0) or 1.0

            level_cols = [c for c in ("pdh", "pdl", "session_high", "session_low",
                                      "strong_high", "strong_low", "last_swing_high",
                                      "last_swing_low") if c in df.columns]
            crt_cols = [c for c in df.columns if c.startswith("crt_")]

            rec = {
                "t": DTs[gidx], "bar": gidx,
                "o": round(float(O[gidx]), 2), "h": round(float(H[gidx]), 2),
                "l": round(float(L[gidx]), 2), "c": round(float(C_[gidx]), 2),
                "atr": round(atr, 2),
                "regime": main_reg, "sub": sub_clf,
                "regime_score": round(_num(row.get("regime_score"), 0.0), 3),
                "session": str(row.get("session_label", "")),
                "htf_median": round(med, 4),
                "dir_bias": round(_num(row.get("dir_bias"), 0.0), 4),
                "mkt_mode": str(row.get("mkt_mode", "")),
                "levels": {c: round(_num(row.get(c)), 2) if _num(row.get(c)) is not None else None
                           for c in level_cols},
                "crt_flags": {c: _j(row.get(c)) for c in crt_cols
                              if _num(row.get(c), 0.0) not in (0.0, None)},
                "read_long": rl, "read_short": rs,
                "memory": {
                    "narrative": memory.narrative, "narr_dir": memory.narr_dir,
                    "htf_bias": memory.htf_bias,
                    "streak": memory.streak_status(),
                    "open_position": memory.open_position(),
                    "n_crt_candidates": len(memory.candidates),
                    "n_apa_candidates": len(memory.apa_candidates),
                    "n_staged_limits": len(getattr(memory, "_staged_limits", {}) or {}),
                    "n_zone_campaigns": len(getattr(memory, "_zone_campaigns", []) or []),
                    "n_av_campaigns": len(getattr(memory, "_av_zone_campaigns", []) or []),
                },
                "gates": gates,
                "tp_read": snap.get("tp"),
                "defects": new_defects,
                "fwd": {
                    "next4h_hi": round(fwd16_hi, 2), "next4h_lo": round(fwd16_lo, 2),
                    "rest_of_day_hi": round(day_hi, 2), "rest_of_day_lo": round(day_lo, 2),
                    "up_atr": round((day_hi - C_[gidx]) / atr, 2),
                    "down_atr": round((C_[gidx] - day_lo) / atr, 2),
                    "next4h_up_atr": round((fwd16_hi - C_[gidx]) / atr, 2),
                    "next4h_down_atr": round((C_[gidx] - fwd16_lo) / atr, 2),
                },
                "decision": "NO_TRADE",
                "signal": None,
                "outcome": None,
            }

            if trade is not None:
                path = trade.get("setup_path", "?")
                d = trade["direction"]
                ep, sl, tp = (float(trade["entry_price"]), float(trade["stop_loss"]),
                              float(trade["take_profit"]))
                # production guard mirror: one A/V campaign per zone
                if path == "AV_SWEEP":
                    dup = False
                    for pt in signals[:-1]:
                        if (pt["path"] != "AV_SWEEP" or pt["direction"] != d
                                or pt.get("_zres") or gidx - pt["gidx"] >= 8):
                            continue
                        prz = abs(pt["sl"] - pt["entry"])
                        if d == "LONG":
                            pb, ptop = pt["sl"], pt["entry"] + 0.75 * prz
                        else:
                            pb, ptop = pt["entry"] - 0.75 * prz, pt["sl"]
                        if not (pb <= ep <= ptop):
                            continue
                        res = False
                        for j in range(pt["gidx"] + 1, gidx):
                            if d == "LONG":
                                if L[j] <= pt["sl"] or H[j] >= pt["tp"]:
                                    res = True
                                    break
                            elif H[j] >= pt["sl"] or L[j] <= pt["tp"]:
                                res = True
                                break
                        if res:
                            pt["_zres"] = True
                            continue
                        dup = True
                        break
                    if dup:
                        trade = None

            if trade is not None:
                outcome = simulate(gidx, trade["direction"],
                                   float(trade["entry_price"]),
                                   float(trade["stop_loss"]),
                                   float(trade["take_profit"]),
                                   Hd, Ld, Cd, ledger_window,
                                   kind=_resolve_trade_order_kind(trade))
                outcome["exit_time"] = (DTs[outcome["exit_bar"]]
                                        if isinstance(outcome.get("exit_bar"), int) else None)
                sig = {
                    "bar_idx": i, "gidx": gidx, "bar_time": DTs[gidx],
                    "path": trade.get("setup_path", "?"),
                    "scenario": trade.get("setup_scenario", "?"),
                    "direction": trade["direction"],
                    "entry": round(float(trade["entry_price"]), 2),
                    "sl": round(float(trade["stop_loss"]), 2),
                    "tp": round(float(trade["take_profit"]), 2),
                    "score": round(_num(trade.get("opportunity_score"), 0.0), 3),
                    "structural_rr": _num(trade.get("structural_rr")),
                    "tier": trade.get("setup_tier"),
                    "confluence": trade.get("confluence_type"),
                    "analysis_scenario": trade.get("analysis_scenario"),
                    "analysis_quality": _num(trade.get("analysis_quality")),
                    "warnings": trade.get("analysis_warnings"),
                    "preferred_order": trade.get("preferred_order"),
                    "narrative": trade.get("enh_narrative"),
                    "enh_note": trade.get("enh_note"),
                    "entry_hint": trade.get("enh_entry_hint"),
                    "target_src": trade.get("enh_target_src"),
                    "structural_defects": trade.get("structural_defect_log"),
                    "reprice_note": trade.get("reprice_note"),
                    "read": trade.get("trader_read"),
                    "trade": trade,
                    "fill": outcome,
                }
                sig.update({k: outcome.get(k) for k in
                            ("outcome", "pnl", "r_multiple", "reason", "exec_kind")})
                sig["_zres"] = None
                signals.append(sig)
                rec["decision"] = "SIGNAL"
                rec["signal"] = sig
                rec["outcome"] = outcome

            jf.write(json.dumps(_j(rec), separators=(",", ":")) + "\n")

    t_loop = time.perf_counter() - t_loop
    clean_signals = [{k: v for k, v in s.items() if k != "_zres"} for s in signals]
    m = metrics(clean_signals)

    hourly = []
    day_df = r15[day_mask]
    for hh, grp in day_df.groupby(day_df["datetime"].dt.hour):
        hourly.append({
            "hour": int(hh),
            "open": round(float(grp["open"].iloc[0]), 2),
            "high": round(float(grp["high"].max()), 2),
            "low": round(float(grp["low"].min()), 2),
            "close": round(float(grp["close"].iloc[-1]), 2),
            "regime": "", "session": "",
        })

    summary = {
        "day": day, "label": label, "decisions": decisions,
        "data_window": [str(r15["datetime"].iloc[0]), str(r15["datetime"].iloc[-1])],
        "bars_in_context": None,
        "parity": "live_context (15M 384->288, 1H 96, 4H 24, 5M 864, causal)",
        "timing": {"prep_s": 0.0, "loop_s": round(t_loop, 1)},
        "metrics": m,
        "by_path": _bucket(clean_signals, "path"),
        "by_scenario": _bucket(clean_signals, "scenario"),
        "by_regime": _bucket(clean_signals, "analysis_scenario"),
        "by_direction": _bucket(clean_signals, "direction"),
        "by_exec_kind": _bucket(clean_signals, "exec_kind"),
        "signals": clean_signals,
        "hourly": hourly,
        "veto_counts": dict(Counter(
            d.get("defect", "?") for d in _all_defects(jpath))),
    }
    (out / f"{day}.summary.json").write_text(json.dumps(_j(summary), indent=1),
                                  encoding="utf-8")
    (out / f"{day}.md").write_text(_day_markdown(summary),
                                  encoding="utf-8")
    return {"day": day, "summary_path": str(out / f"{day}.summary.json"),
            "metrics": m, "timing": summary["timing"]}


def _all_defects(jpath: Path) -> list[dict]:
    out = []
    try:
        with jpath.open() as f:
            for line in f:
                out.extend(json.loads(line).get("defects") or [])
    except Exception:
        pass
    return out


def _day_markdown(s: dict) -> str:
    m = s["metrics"]
    L = [f"# {s['day']} — decision journal", "",
         f"Context: {s.get('parity', '')}  |  {s['decisions']} decisions  |  "
         f"loop {s['timing']['loop_s']}s", "", "## Performance", "",
         "| signals | filled | missed | WR | PnL | EV | PF | DD |",
         "|---|---|---|---|---|---|---|---|",
         f"| {m['signals']} | {m['filled']} | {m['missed']} | {m['wr']}% | "
         f"{m['pnl']:+.2f} | {m['ev']:+.2f} | {m['pf'] if m['pf'] is not None else '—'} | "
         f"{m['dd']:.2f} |", ""]
    if m["missed_reasons"]:
        L += ["Missed: " + ", ".join(f"{k}={v}" for k, v in m["missed_reasons"].items()), ""]

    if s["by_path"]:
        L += ["## By path", "", "| path | n | filled | WR | PnL | DD |", "|---|---|---|---|---|---|"]
        for p, b in s["by_path"].items():
            L.append(f"| {p} | {b['signals']} | {b['filled']} | {b['wr']}% | "
                     f"{b['pnl']:+.2f} | {b['dd']:.2f} |")
        L.append("")

    L += ["## Market story (hourly, UTC)", "",
          "| hr | O | H | L | C |", "|---|---|---|---|---|"]
    for h in s["hourly"]:
        L.append(f"| {h['hour']:02d} | {h['open']:.2f} | {h['high']:.2f} | "
                 f"{h['low']:.2f} | {h['close']:.2f} |")
    L.append("")

    L += ["## Signals", ""]
    if not s["signals"]:
        L.append("_No signal shipped this day._")
    for sig in s["signals"]:
        o = sig.get("fill") or {}
        L += [f"### {sig['bar_time'][11:16]} {sig['path']} {sig['direction']} "
              f"@ {sig['entry']:.2f}  (SL {sig['sl']:.2f} / TP {sig['tp']:.2f})", "",
              f"- scenario `{sig['scenario']}` · tier `{sig.get('tier')}` · "
              f"score {sig['score']} · structural RR {sig['structural_rr']}",
              f"- trader read: {sig.get('analysis_scenario')} "
              f"(quality {sig.get('analysis_quality')}) warnings={sig.get('warnings')}",
              f"- fill: {o['exec_kind']} @ {o['fill_price']} "
              f"(signal price {o['signal_price']}, quote diff {o['quote_vs_price']:+.2f})",
              f"- outcome: **{o['outcome']}**"
              + (f" ({o['reason']})" if o["outcome"] == "MISSED" else
                 f" · PnL {o['pnl']:+.2f} · R {o['r_multiple']:+.2f} · "
                 f"MFE {o['mfe']} / MAE {o['mae']} · {o['bars_held']} bars"),
              ""]

    bs = s.get("blind_spots") or []
    if bs:
        L += ["## Blind spots (no signal, readable setup, >= 1.5 ATR moved)", "",
              "| time | read | quality | scenario | run (ATR) | vetoes |",
              "|---|---|---|---|---|---|"]
        for b in bs:
            L.append(f"| {b['t'][11:16]} | {b['read_dir']} | {b['quality']} | "
                     f"{b['scenario']} | {b['run_atr']:+.2f} | "
                     f"{'; '.join(x for x in b['vetoes'] if x) or '—'} |")
        L.append("")

    vc = s.get("veto_counts") or {}
    if vc:
        L += ["## Veto digest (defect log)", "", "| veto | count |", "|---|---|"]
        for k, v in sorted(vc.items(), key=lambda kv: -kv[1])[:20]:
            L.append(f"| {k[:140]} | {v} |")
        L.append("")
    return "\n".join(L)


# ─── replay (rebuild reports from an existing journal, no engine run) ──────

def replay_day(day: str, outdir: str, label: str) -> dict:
    out = Path(outdir) / label
    recs = [json.loads(line) for line in (out / f"{day}.journal.jsonl").open()]
    sigs = []
    for r in recs:
        sig = r.get("signal")
        o = r.get("outcome")
        if not sig or not o:
            continue
        sig["fill"] = o
        sig.update({k: o.get(k) for k in
                    ("outcome", "pnl", "r_multiple", "reason", "exec_kind")})
        sigs.append(sig)

    by_hour: dict[int, list] = defaultdict(list)
    for r in recs:
        by_hour[int(r["t"][11:13])].append(r)
    hourly = []
    for hh in sorted(by_hour):
        g = by_hour[hh]
        hourly.append({"hour": hh, "open": g[0]["o"], "high": max(x["h"] for x in g),
                       "low": min(x["l"] for x in g), "close": g[-1]["c"],
                       "regime": Counter(x["regime"] for x in g).most_common(1)[0][0],
                       "session": g[0].get("session", "")})

    blind = []
    for r in recs:
        if r.get("decision") != "NO_TRADE":
            continue
        rl, rs = r.get("read_long") or {}, r.get("read_short") or {}
        ql, qs = rl.get("quality") or 0.0, rs.get("quality") or 0.0
        up = (r.get("fwd") or {}).get("next4h_up_atr") or 0.0
        dn = (r.get("fwd") or {}).get("next4h_down_atr") or 0.0
        best_q, best_dir = (ql, "LONG") if ql >= qs else (qs, "SHORT")
        run = up if best_dir == "LONG" else dn
        if best_q >= 0.60 and run >= 1.5:
            blind.append({"t": r["t"], "read_dir": best_dir, "quality": best_q,
                          "scenario": (rl if best_dir == "LONG" else rs).get("scenario"),
                          "regime": r["regime"], "run_atr": run,
                          "vetoes": [d.get("defect") for d in (r.get("defects") or [])][:4]})
    blind.sort(key=lambda b: -(b["quality"] * b["run_atr"]))

    old = {}
    sp = out / f"{day}.summary.json"
    if sp.exists():
        try:
            old = json.loads(sp.read_text())
        except Exception:
            old = {}
    summary = {
        "day": day, "label": label, "decisions": len(recs),
        "data_window": old.get("data_window"),
        "bars_in_context": old.get("bars_in_context"),
        "parity": old.get("parity"),
        "timing": old.get("timing"), "metrics": metrics(sigs),
        "by_path": _bucket(sigs, "path"), "by_scenario": _bucket(sigs, "scenario"),
        "by_regime": _bucket(sigs, "analysis_scenario"),
        "by_direction": _bucket(sigs, "direction"),
        "by_exec_kind": _bucket(sigs, "exec_kind"),
        "signals": sigs, "hourly": hourly, "blind_spots": blind[:25],
        "blind_spot_count": len(blind),
        "veto_counts": dict(Counter(_veto_key(d.get("defect", "?"))
                                     for r in recs for d in (r.get("defects") or []))),
    }
    sp.write_text(json.dumps(_j(summary), indent=1), encoding="utf-8")
    (out / f"{day}.md").write_text(_day_markdown(summary),
                                  encoding="utf-8")
    return {"day": day, "summary_path": str(sp), "metrics": summary["metrics"],
            "timing": summary.get("timing") or {}}


# ─── driver ─────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--data-dir", default="cache/recent")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--ledger-window", type=int, default=8)
    ap.add_argument("--max-cycles", type=int, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--replay", action="store_true",
                    help="rebuild summaries/reports from existing journals (no engine run)")
    args = ap.parse_args()

    d0, d1 = pd.Timestamp(args.start), pd.Timestamp(args.end)
    days = [(d0 + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
            for k in range((d1 - d0).days + 1)]
    days = [d for d in days if pd.Timestamp(d).weekday() < 5]
    label = args.label or f"recent_{args.start}_{args.end}"

    t0 = time.perf_counter()
    print(f"Live-shaped parity: {days[0]} → {days[-1]} ({len(days)} days) "
          f"workers={args.workers} ledger={args.ledger_window}", flush=True)

    if args.replay:
        results = [replay_day(d, args.out, label) for d in days]
        _week_report(results, label, Path(args.out) / label,
                     time.perf_counter() - t0, args)
        return

    results = []
    if args.workers <= 1:
        for d in days:
            if args.resume and (Path(args.out) / label / f"{d}.summary.json").exists():
                results.append(json.loads((Path(args.out) / label / f"{d}.summary.json").read_text()))
                continue
            results.append(run_day(d, args.data_dir, args.ledger_window,
                                   args.max_cycles, args.out, label))
            print(f"  [{d}] {results[-1]['metrics']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(days))) as pool:
            futs = {pool.submit(run_day, d, args.data_dir, args.ledger_window,
                                args.max_cycles, args.out, label): d for d in days}
            for fut in as_completed(futs):
                r = fut.result()
                print(f"  [{r['day']}] {r['metrics']}", flush=True)
                results.append(r)

    results.sort(key=lambda r: r["day"])
    elapsed = time.perf_counter() - t0
    _week_report(results, label, Path(args.out) / label, elapsed, args)


def _week_report(results: list[dict], label: str, out: Path, elapsed: float, args) -> None:
    rows = []
    for r in results:
        if not r.get("summary_path"):
            continue
        s = json.loads(Path(r["summary_path"]).read_text()) if "summary_path" in r else r
        rows.extend(s.get("signals") or [])
    m = metrics(rows)
    print("\n" + "=" * 80)
    print(f"WEEK — {label}  ({len(results)} days, {elapsed/60:.1f} min)")
    print("=" * 80)
    for r in results:
        mm = r["metrics"]
        print(f"  {r['day']}: {mm['signals']:2d} sig | {mm['filled']:2d} filled | "
              f"WR {mm['wr']:4.1f}% | PnL {mm['pnl']:+8.2f} | DD {mm['dd']:5.2f}")
    print(f"\nTOTAL: {m['signals']} signals · {m['filled']} filled · {m['missed']} missed · "
          f"WR {m['wr']}% · PnL {m['pnl']:+.2f} · EV {m['ev']:+.2f} · "
          f"PF {m['pf']} · DD {m['dd']:.2f}")
    if m["missed_reasons"]:
        print("Missed: " + ", ".join(f"{k}={v}" for k, v in m["missed_reasons"].items()))

    bp = _bucket(rows, "path")
    print("\nBy path:")
    for p, b in bp.items():
        print(f"  {p:<22} n={b['signals']:2d} filled={b['filled']:2d} "
              f"WR={b['wr']:5.1f}% PnL={b['pnl']:+8.2f} DD={b['dd']:.2f}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "week.json").write_text(json.dumps(_j({
        "label": label, "start": args.start, "end": args.end,
        "ledger_window": args.ledger_window, "elapsed_s": round(elapsed, 1),
        "days": results, "metrics": m, "by_path": bp,
        "by_scenario": _bucket(rows, "scenario"),
    }), indent=1), encoding="utf-8")

    lines = [f"# WEEK REPORT — {label}", "",
             f"Window {args.start} → {args.end} · {len(results)} trading days · "
             f"runtime {elapsed/60:.1f} min", "",
             "Live-shaped: 15M 384→288 · 1H 96 · 4H 24 · 5M 864, causal at every bar.", "",
             "## Daily", "", "| day | sig | filled | missed | WR | PnL | DD |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        mm = r["metrics"]
        lines.append(f"| {r['day']} | {mm['signals']} | {mm['filled']} | {mm['missed']} | "
                     f"{mm['wr']}% | {mm['pnl']:+.2f} | {mm['dd']:.2f} |")
    lines += ["", "## Total", "",
              f"- signals {m['signals']}, filled {m['filled']}, missed {m['missed']} "
              f"({m['missed_reasons']})",
              f"- WR {m['wr']}% · PnL {m['pnl']:+.2f} · EV {m['ev']:+.2f} · "
              f"PF {m['pf']} · DD {m['dd']:.2f}", "",
              "## By path", "", "| path | n | filled | WR | PnL | DD |", "|---|---|---|---|---|---|"]
    for p, b in bp.items():
        lines.append(f"| {p} | {b['signals']} | {b['filled']} | {b['wr']}% | "
                     f"{b['pnl']:+.2f} | {b['dd']:.2f} |")
    lines.append("")
    (out / "WEEK_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved: {out}/WEEK_REPORT.md  ·  {out}/week.json")


if __name__ == "__main__":
    main()
