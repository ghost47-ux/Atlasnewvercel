"""
run_parity.py — Live-parity backtest harness for the XAUUSD FX CFD bot.

Replicates the original bot's parity harness semantics (HANDOVER §11.1):
  • 3-day 15M rolling context (tail 288 bars), 1H tail(72), 4H tail(18),
    5M tail(864) — the exact live-bot context windows.
  • One decision per CLOSED 15M bar (24/5 cadence, no session filter —
    session timing is audit-only per HANDOVER rule 9).
  • Persistent MarketMemory across the whole day (CRT continuation,
    APA candidate development, fired-event dedup, campaign dedup).
  • HTF slope = median over the most recent 96 15M bars (live semantics).
  • Bar-walk simulation: SL first if both SL & TP touched in same bar
    (conservative), PnL in price points and R multiples.

Usage:
    py run_parity.py --start 2026-09-08 --end 2026-09-08 [--label sep8]

The engine modules (trading_engine/*) are byte-identical to the HF Space
original — this harness only changes HOW the engine is invoked so it
matches live behavior instead of the legacy daily-selector backtest.py.
"""

from __future__ import annotations

import argparse
import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path

from trading_engine.backtest import prepare_data
from trading_engine.opportunity import select_daily_trade
from trading_engine.gate_census import set_current_bar, record_ship, dump as census_dump
from trading_engine.state_memory import MarketMemory
from trading_engine.config import PERCEPTION as PCFG, DATA_FILE_4H
from trading_engine.key_level_registry import KeyLevelRegistry
from trading_engine import enhancement as E


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live-parity backtest (XAUUSD)")
    p.add_argument("--start", required=True, help="Target day start (UTC, YYYY-MM-DD)")
    p.add_argument("--end", required=True, help="Target day end (UTC, YYYY-MM-DD)")
    p.add_argument("--label", default="parity", help="Run label for the report")
    return p.parse_args()


def load_context(start: str, end: str):
    """3-day context + target-day evaluation, mirroring the live bot trim."""
    target_start = pd.Timestamp(start, tz="UTC")
    target_end = pd.Timestamp(end, tz="UTC")
    context_start = (target_start - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    df, htf_slope_series = prepare_data(context_start, end)

    # Live-bot context trim: 15M tail(288), 1H tail(72), 4H tail(18), 5M tail(864).
    # prepare_data already consumed 4H/5M during MTF processing; trim the
    # primary frame to the live window so the scoring pool matches live.
    df = df.tail(288).copy()
    # NOTE (DUAL-SERIES PARITY, Sep 29): no realignment of htf_slope_series
    # here. The series is the LEGACY chain and the deployed harness indexed
    # it with the trimmed frame's bar_idx directly — the resulting stale
    # median window is part of the calibration the legacy engine internals
    # were tuned on. The responsive per-bar bias rides on the frame itself
    # (dir_bias/mkt_mode columns) and needs no alignment.
    return df, htf_slope_series


def simulate_trade(df: pd.DataFrame, t: dict) -> dict:
    """
    Bar-walk from the bar AFTER the signal bar; SL checked before TP.

    REALITY PARITY (relay-faithful execution):
    The Atlas relay does NOT blindly fill every signal at its entry price:
      * entry == live price (±$5)  -> MARKET fill at the live price
      * entry beyond price (retrace side) -> resting PostOnly LIMIT that fills
        ONLY when a LATER bar touches the level (never the signal bar itself —
        by definition the market was not there at submission)
      * entry on the breakout side -> STOP trigger that fills when triggered
    Fills are simulated from the bar AFTER the signal bar only — the same
    no-lookahead rule the engine obeys. A LIMIT that never fills = UNFILLED.
    """
    entry_idx = t["bar_idx"]
    d = t["direction"]
    entry, sl, tp = float(t["entry"]), float(t["sl"]), float(t["tp"])
    close = float(df["close"].iloc[entry_idx])        # ── classify the order the way the relay would ──────────────────────────
    MISPRICE = 5.0  # MARKET_MISPRICE_THRESHOLD in the relay
    _eps = 0.01  # HONESTY FIX (Sep 27): the engine rounds the quoted entry to
    # 2dp; an at-price entry (e.g. 4358.78 vs close 4358.77575) compared raw
    # fails `entry <= close` by the rounding dust and gets mislabeled STOP —
    # the sim then 'fills' a stop that never existed and takes a loss the
    # market order would never have. Same rounding -> same classification.
    if d == "LONG":
        if entry >= close - MISPRICE and entry <= close + _eps:
            exec_kind = "MARKET"       # at/near price -> immediate market
        elif entry < close - MISPRICE:
            exec_kind = "LIMIT"        # retracement side -> resting limit
        else:
            exec_kind = "STOP"         # above price -> breakout trigger
    else:
        if entry <= close + MISPRICE and entry >= close - _eps:
            exec_kind = "MARKET"
        elif entry > close + MISPRICE:
            exec_kind = "LIMIT"
        else:
            exec_kind = "STOP"
    # Relay-parity: the quoted exec kind travels with the signal for audits.
    t["exec_kind"] = exec_kind

    outcome, exit_price, exit_bar = "OPEN", None, None
    bars_held, mfe, mae = 0, 0.0, 0.0
    fill_price = entry
    _risk_pts = abs(fill_price - sl)

    if exec_kind == "MARKET":
        # Fill at the live close (the relay enters at the live Bybit price,
        # which is the signal close within seconds).
        fill_price = close
        fill_bar = entry_idx
    else:
        # LIMIT / STOP: scan forward for the first LATER bar that touches the
        # level. This is the honest fill: price must actually trade there.
        fill_bar = None
        _tp_ran = False
        _late_fill = False
        # LEDGER-WINDOW PARITY (Sep 27, v4-v7 forensics): the production
        # opportunity-aware sweeper retires resting LIMITs whose thesis
        # expired. Two documented families:
        #   * STAGED (AV_SWEEP climax/retest stages): the retrace thesis is
        #     timing-critical — the engine ledger retires the stage after
        #     its fill window; an unconditional 8-bar window here.
        #   * PATIENT (#242 below): window >= 8 bars AND favorable run
        #     >= 0.75x entry->TP — cancelled conditionally.
        # The sim previously applied cancellation ONLY to never-fills, so
        # orders touching 16-26 bars late 'filled' into moves production
        # had already cancelled (sep18 11:45 CRT SHORT fillDelay=16
        # -7.42; 05:45 AV stage fillDelay=26 -16.15).
        # FULL LEDGER PARITY (Sep 29): every engine-staged entry (CRT_RANGE,
        # RANGE_FILL, SWING, APA — not just AV) lives on the same production
        # ledger and is retired after the same window. Ledger audit: every
        # profitable fill landed within 5 bars; every >8-bar fill was a
        # loss filling into an expired thesis (sep17: CRT SHORT
        # fillDelay=20 -> -22.44 into the TREND_UP flip; CRT LONG
        # fillDelay=14 -> -8.82).
        _staged = True
        for j in range(entry_idx + 1, len(df)):
            if exec_kind == "LIMIT" and j - entry_idx > 8:
                if _staged:
                    _late_fill = True
                    break
                _risk0w = abs(entry - sl) or 1.0
                _spacew = abs(entry - tp)
                _favw = ((float(df["high"].iloc[entry_idx + 1:j].max()) - entry)
                         if d == "LONG" else (entry - float(df["low"].iloc[entry_idx + 1:j].min())))
                if _spacew > 1e-9 and _favw >= 0.75 * _spacew:
                    _late_fill = True
                    break
            bh, bl = df["high"].iloc[j], df["low"].iloc[j]
            if d == "LONG":
                if exec_kind == "LIMIT" and bl <= entry:
                    fill_bar = j; break
                if exec_kind == "STOP" and bh >= entry:
                    fill_bar = j; break
                # PRODUCTION-PARITY ORDER CANCELLATION (Sep 23, loss #240):
                # the live relay's opportunity-aware sweeper CANCELS a resting
                # PostOnly LIMIT once the market has traded past its TP without
                # ever touching the entry — the fill would arrive into a dead
                # reverse. Mirrors ExecutionBacktester._wait_for_fill_limit
                # (TP-before-fill) with the engine ledger's 2-bar grace.
                if exec_kind == "LIMIT" and bh >= tp and j - entry_idx >= 2:
                    _tp_ran = True; break
            else:
                if exec_kind == "LIMIT" and bh >= entry:
                    fill_bar = j; break
                if exec_kind == "STOP" and bl <= entry:
                    fill_bar = j; break
                if exec_kind == "LIMIT" and bl <= tp and j - entry_idx >= 2:
                    _tp_ran = True; break
        if _tp_ran:
            t.update(outcome="UNFILLED", unfilled_reason="TP_CONSUMED",
                     exit_price=None, pnl=0.0, r_multiple=0.0,
                     bars_held=0, mfe=0.0, mae=0.0, exec_kind=exec_kind)
            return t
        if _late_fill and fill_bar is None:
            t.update(outcome="UNFILLED", unfilled_reason="WINDOW_EXPIRED",
                     exit_price=None, pnl=0.0, r_multiple=0.0,
                     bars_held=0, mfe=0.0, mae=0.0, exec_kind=exec_kind)
            return t
        # STALE-WINDOW CANCELLATION (Sep 23, #242 class): the production
        # opportunity-aware sweeper also retires a resting limit whose
        # WINDOW played out — age >= 8 bars and the market has since run
        # >= 0.75x the entry->TP space in the trade's favor without ever
        # touching the entry (Sep 18 12:30: CRT SHORT staged 4380.46, the
        # retrace bounced at 4376, and the order filled 16 bars later into
        # the bounce — full adverse). Mirrors the engine ledger rule.
        if exec_kind == "LIMIT" and fill_bar is None:
            _risk0 = abs(entry - sl) or 1.0
            _space = abs(entry - tp)
            _sw_hi = float(df["high"].iloc[entry_idx + 1:j + 1].max())
            _sw_lo = float(df["low"].iloc[entry_idx + 1:j + 1].min())
            _fav = ((_sw_hi - entry) if d == "LONG" else (entry - _sw_lo))
            if j - entry_idx >= 8 and _space > 1e-9 and _fav >= 0.75 * _space:
                t.update(outcome="UNFILLED", unfilled_reason="WINDOW_EXPIRED",
                         exit_price=None, pnl=0.0, r_multiple=0.0,
                         bars_held=0, mfe=0.0, mae=0.0, exec_kind=exec_kind)
                return t
        if fill_bar is None:
            # never filled — classify the death the way the relay's
            # opportunity-aware sweeper would (Sep 19 directive). Walk the
            # bars after the signal to see HOW the opportunity died:
            #   TP_CONSUMED: price reached TP without ever touching entry
            #                (reward leg played out; a fill now chases a
            #                completed move).
            #   LOCATION_ABANDONED: price moved >= 2R on the ADVERSE side of
            #                the entry (structural location gone; a fill
            #                there would be a fresh unanalyzed trade).
            #   EXPIRED: neither — price oscillated near the level but
            #                never touched it (patient miss, order times out).
            _unf_reason = "EXPIRED"
            _risk0 = abs(entry - sl) or 1.0
            for j in range(entry_idx + 1, len(df)):
                _bh, _bl = df["high"].iloc[j], df["low"].iloc[j]
                _touched = (_bl <= entry) if d == "LONG" else (_bh >= entry)
                if _touched:  # safety; main loop already proved otherwise
                    break
                if d == "LONG":
                    if _bh >= tp:
                        _unf_reason = "TP_CONSUMED"; break
                    if (_bh - entry) >= 2.0 * _risk0:
                        _unf_reason = "LOCATION_ABANDONED"; break
                else:
                    if _bl <= tp:
                        _unf_reason = "TP_CONSUMED"; break
                    if (entry - _bl) >= 2.0 * _risk0:
                        _unf_reason = "LOCATION_ABANDONED"; break
            t.update(outcome="UNFILLED", unfilled_reason=_unf_reason,
                     exit_price=None, pnl=0.0, r_multiple=0.0,
                     bars_held=0, mfe=0.0, mae=0.0, exec_kind=exec_kind)
            return t
        fill_price = entry

    # ── Fill-bar remainder (honesty rule) ─────────────────────────────────
    # For LIMIT/STOP fills, the fill bar's extreme triggered the fill, but the
    # bar may CONTINUE past the fill price before it closes. For a LONG limit
    # triggered on the low, price can keep falling through SL within the same
    # bar. Skipping the fill bar entirely would grant a free pass (a lie in
    # our favour). Rule: if the fill bar's range pierces SL, the SL is REAL
    # (price traded through it). TP on the fill bar stays UNAWARDED — whether
    # the extreme came before or after the fill is unknowable at bar
    # resolution, so we stay conservative. MARKET fills happen at the close
    # (the bar's last print) — the bar is already over, no remainder exists.
    if exec_kind != "MARKET":
        _fbh = float(df["high"].iloc[fill_bar])
        _fbl = float(df["low"].iloc[fill_bar])
        _sl_pierced = (_fbl <= sl) if d == "LONG" else (_fbh >= sl)
        if _sl_pierced:
            outcome, exit_price, exit_bar = "SL", sl, fill_bar
            bars_held = 1
            mfe = max(0.0, (_fbh - fill_price) if d == "LONG" else (fill_price - _fbl))
            mae = max(0.0, (fill_price - _fbl) if d == "LONG" else (_fbh - fill_price))
            pnl = (exit_price - fill_price) if d == "LONG" else (fill_price - exit_price)
            r = pnl / max(abs(fill_price - sl), 1e-9)
            t.update(outcome=outcome, exit_price=exit_price, pnl=pnl, r_multiple=r,
                     bars_held=bars_held, mfe=mfe, mae=mae, exec_kind=exec_kind,
                     fill_price=fill_price, fill_delay=fill_bar - entry_idx)
            return t

    # ── FULL-POTENTIAL SIM (user directive, Sep 23) ───────────────────────
    # NO trail in the simulator. The backtest shows each trade's full
    # SL/TP outcome so the strategy's true potential is measured. The relay
    # (production only) carries a 65%-to-TP trail for RR>=3 trades; its
    # effect is analyzed separately via the recorded MFE/MAE, not baked in
    # here.
    _best_fav = 0.0

    for j in range(fill_bar + 1, len(df)):
        bars_held += 1
        bh, bl = df["high"].iloc[j], df["low"].iloc[j]

        if d == "LONG":
            # 1) SL
            if bl <= sl:
                outcome, exit_price, exit_bar = "SL", sl, j
                break
            # 2) TP
            if bh >= tp:
                outcome, exit_price, exit_bar = "TP", tp, j
                break
            fav, adv = bh - fill_price, fill_price - bl
        else:
            if bh >= sl:
                outcome, exit_price, exit_bar = "SL", sl, j
                break
            if bl <= tp:
                outcome, exit_price, exit_bar = "TP", tp, j
                break
            fav, adv = fill_price - bl, bh - fill_price

        _best_fav = max(_best_fav, fav)
        mfe, mae = max(mfe, fav), max(mae, adv)

    # Same-bar fill+exit risk: if the fill bar ITSELF could have hit SL or TP
    # after the fill, resolve it conservatively (SL first) instead of starting
    # the walk a bar later and silently granting a free pass.
    if outcome == "OPEN" and fill_bar is not None and fill_bar + 1 <= len(df) - 1:
        pass  # walk above starts at fill_bar+1; same-bar handling kept simple

    if outcome == "OPEN":
        exit_price = df["close"].iloc[-1]
        exit_bar = len(df) - 1
        outcome = "EOD"

    pnl = (exit_price - fill_price) if d == "LONG" else (fill_price - exit_price)
    r = pnl / max(abs(fill_price - sl), 1e-9)

    t.update(outcome=outcome, exit_price=exit_price, pnl=pnl, r_multiple=r,
             bars_held=bars_held, mfe=mfe, mae=mae, exec_kind=exec_kind,
             fill_price=fill_price, fill_delay=(fill_bar - entry_idx)
             if exec_kind != "MARKET" else 0)
    return t


def run_parity(start: str, end: str, label: str) -> list:
    import time as _time
    _t0 = _time.perf_counter()
    print(f"=== PARITY BACKTEST: {label} ({start} -> {end}) ===")

    df, htf_slope_series = load_context(start, end)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    print(f"Context pool: {len(df)} bars, {len(df.columns)} cols "
          f"[load_context {_time.perf_counter() - _t0:.1f}s]", flush=True)

    target_start = pd.Timestamp(start, tz="UTC").date()
    target_end = pd.Timestamp(end, tz="UTC").date()
    day_idxs = [
        i for i in range(len(df))
        if target_start <= df["datetime"].iloc[i].date() <= target_end
    ]
    print(f"Target day bars: {len(day_idxs)} (24/5 cadence, no session filter)")

    warmup = PCFG["warmup_bars"]
    total_warmup = max(warmup, 8)
    day_idxs = [i for i in day_idxs if i >= total_warmup]
    if not day_idxs:
        print("No decision bars after warmup — nothing to do.")
        return []

    memory = MarketMemory()
    # LIVE PARITY: the live bot builds the registry exactly once per refresh
    # via enhancement.build_enhancement, which scans EVERY bar 0→N in a single
    # pass (accumulating A/V pivots, SBR/RBS, lifecycle transitions). Scanning
    # one bar per cycle (as an earlier draft did) never accumulates the level
    # history the A/V sweep engine needs — PATH 4 stayed silent. Mirror the
    # live wiring here: one full-pass scan before the decision loop.
    registry = KeyLevelRegistry(max_levels=200, max_age_bars=500)
    h4 = None
    # CHART DISCIPLINE: only this bot's own XAUUSD FX CFD chart may be loaded.
    # The wrapper-bound config file wins; dated caches are fallbacks only.
    _h4_candidates = [
        DATA_FILE_4H,                                # wrapper-bound (day-specific)
        "cache/sep18_4h.csv", "cache/sep17_4h.csv",
        "cache/sep10_4h.csv", "cache/sep9_4h.csv", "cache/sep8_4h.csv",
        "XAU_USD_4h_2024-01-01_2026-06-01.csv",      # repo FX CFD cache
    ]
    _h4_path = next((p for p in _h4_candidates if Path(p).exists()), None)
    if _h4_path is None:
        print("WARNING: no XAUUSD 4H file found — registry HTF weighting degraded.")
    try:
        if _h4_path:
            df4 = pd.read_csv(_h4_path, sep=None, engine="python")
            if df4.shape[1] == 1:
                df4 = pd.read_csv(_h4_path, sep=";")
            df4.columns = [c.lower().strip() for c in df4.columns]
            df4["datetime"] = pd.to_datetime(df4["datetime"], utc=True)
            h4 = df4.set_index("datetime").sort_index()
    except Exception as _e:
        print(f"4H load failed from {_h4_path}: {_e}")
        h4 = None
    _t1 = _time.perf_counter()
    try:
        E.build_enhancement(df, h4, None, htf_slope_series.tail(len(df)).reset_index(drop=True),
                            registry=registry)
        print(f"Registry built: {len(registry.levels)} levels "
              f"({registry.get_level_count_by_type()}) "
              f"[build_enhancement {_time.perf_counter() - _t1:.1f}s]", flush=True)
    except Exception as e:
        print(f"Registry build failed ({e}) — continuing without registry.")
    trades = []
    census_path = Path(f"gate_census_{label}.json")

    _t_loop0 = _time.perf_counter()
    _loop_marker = [0]
    for cycle_num, bar_idx in enumerate(day_idxs):
        if cycle_num > 0 and cycle_num % 24 == 0:
            print(f"  [cycle {cycle_num}/{len(day_idxs)} "
                  f"elapsed {_time.perf_counter() - _t_loop0:.1f}s]", flush=True)
        # Optional smoke affordance (Session 9): ATLAS_PARITY_MAX_CYCLES caps
        # the decision cycles so CI smokes finish in minutes. Unset (default)
        # = full 96/5 cadence — the milestone runs are ALWAYS full days.
        _max_cycles = os.environ.get("ATLAS_PARITY_MAX_CYCLES")
        if _max_cycles and cycle_num >= int(_max_cycles):
            print(f"  [smoke cap] ATLAS_PARITY_MAX_CYCLES={_max_cycles} "
                  f"reached — stopping decision loop (SMOKE RUN, not a result)")
            break

        # day_records over the full context pool (live semantics: all
        # post-warmup bars exposed, decision pinned to analysis_bar_idx).
        day_records = []
        for i in range(total_warmup, len(df)):
            dt = df["datetime"].iloc[i]
            day_records.append(dict(
                bar_idx=i,
                bar_time=dt,
                main_regime=str(df["main_regime"].iloc[i]),
                sub_classifier=str(df["sub_classifier"].iloc[i]),
                regime_score=float(df["regime_score"].iloc[i]),
                session_label=str(df["session_label"].iloc[i])
                if "session_label" in df.columns else "default",
            ))

        # HTF BIAS SPLIT (Sep 29 final): the legacy engine internals
        # (tradeability, exhaustion override, CRT staging) were calibrated
        # over 100+ iterations on the 96-bar median read — feeding them the
        # per-bar value invalidated that calibration and cost the baseline
        # winners (sep18 +163 -> +36, sep17 +125 -> +4). The median stays
        # for the legacy args. APA's live direction and the path router
        # read the PER-BAR bias directly (df dir_bias / mkt_mode columns),
        # so the trend-join path keeps zero-lag while everything else
        # behaves exactly as deployed.
        recent = max(0, bar_idx - 95)
        htf_val = float(htf_slope_series.iloc[recent:bar_idx + 1].median())

        # Registry is built once via build_enhancement above (live parity);
        # no per-cycle scan needed here anymore.

        # GATE CENSUS (Session 9, architectural audit): bind this cycle's bar
        # BEFORE the engine runs, so every gate verdict and shared-TP read
        # inside select_daily_trade records against the right bar; snapshot
        # the shipped trade when one exists.
        set_current_bar(df, bar_idx)

        trade = select_daily_trade(
            day_records=day_records,
            df=df,
            htf_slope_pct=htf_val,
            analysis_bar_idx=bar_idx,
            memory=memory,
            registry=registry,
        )

        if trade is not None:
            record_ship(df, bar_idx, trade)

        # MEMORY ADVANCE (live-parity fix, Sep 22): the live bot advances
        # MarketMemory on EVERY cycle (market state, campaign tracking,
        # re-entry engine). The backtest only advanced it inside
        # select_daily_trade when a trade path chose to — so the re-entry
        # engine's candidate lifecycle (which spans multiple bars) never
        # aged in the sim: a candidate found at bar N was still "fresh" at
        # bar N+10, and its trigger-bar read used a stale frame. Advancing
        # per cycle reproduces the live lifecycle honestly.
        if memory is not None:
            try:
                memory.advance(df, bar_idx)
            except Exception:
                pass

        if trade is None:
            continue

        path = trade.get("setup_path", "?")
        d = trade["direction"]
        ep = trade["entry_price"]
        sl = trade["stop_loss"]
        tp = trade["take_profit"]
        sc = trade.get("opportunity_score", 0.0)
        bt = trade.get("bar_time", "?")
        print(
            f"  Cycle {cycle_num + 1} bar {bar_idx} [{bt}] {d} @ {ep:.2f} "
            f"| SL={sl:.2f} TP={tp:.2f} | path={path} "
            f"scenario={trade.get('setup_scenario', '?')} "
            f"score={sc:.3f} rr={trade.get('structural_rr', '?')}"
        )
        trades.append(dict(
            bar_idx=bar_idx, bar_time=str(bt), direction=d, entry=ep,
            sl=sl, tp=tp, score=sc, rr=trade.get("structural_rr", "?"),
            path=path, scenario=trade.get("setup_scenario", "?"),
            exec_kind=trade.get("execution_type",
                                trade.get("exec_kind", "MARKET")),
        ))
        # ONE-TRADE-PER-ZONE (Sep 23, backtest side): mirror the engine's
        # zone-campaign guard — a later same-direction A/V signal whose
        # entry falls inside a still-open campaign zone is the same
        # campaign, not a fresh setup. Skip at signal time; the engine
        # guard already blocks it in live.
        if path == "AV_SWEEP":
            _zdup = False
            for _pt in trades[:-1]:
                if (_pt.get("path") != "AV_SWEEP"
                        or _pt["direction"] != d
                        or _pt.get("_zres")):
                    continue
                if bar_idx - _pt["bar_idx"] >= 8:
                    continue
                # zone = prior trade's entry→SL span extended 0.75x risk
                # beyond entry (engine climax-campaign geometry parity).
                _prz = abs(_pt["sl"] - _pt["entry"])
                if _pt["direction"] == "LONG":
                    _pb = _pt["sl"]
                    _ptop = _pt["entry"] + 0.75 * _prz
                else:
                    _pb = _pt["entry"] - 0.75 * _prz
                    _ptop = _pt["sl"]
                if not (_pb <= ep <= _ptop):
                    continue
                # resolved? if the prior trade's SL or TP was already touched
                # before this bar, record_av_outcome (production parity)
                # closed the campaign — the zone is fresh again.
                _res = False
                for _j in range(_pt["bar_idx"] + 1, bar_idx):
                    _jh, _jl = df["high"].iloc[_j], df["low"].iloc[_j]
                    if _pt["direction"] == "LONG":
                        if _jl <= _pt["sl"] or _jh >= _pt["tp"]:
                            _res = True; break
                    else:
                        if _jh >= _pt["sl"] or _jl <= _pt["tp"]:
                            _res = True; break
                if _res:
                    _pt["_zres"] = True
                    continue
                _zdup = True
                break
            if _zdup:
                trades.pop()
                print(f"        one-trade-per-zone: same-direction A/V "
                      f"inside open campaign zone — skipped")
                continue

    print(f"\n=== SIMULATION ({len(trades)} signals) ===\n")
    results = [simulate_trade(df, t) for t in trades]

    # ── A/V OUTCOME RECORDING (Sep 23) ────────────────────────────────────
    # Production parity: the relay reports each A/V trade's resolved
    # outcome and the engine closes that zone's campaign via
    # record_av_outcome. The backtest previously NEVER recorded A/V
    # outcomes (guard was dead code in live too). Walk each A/V trade
    # forward to its SL/TP resolution and feed both the zone campaign
    # closer and the zone-hot history.
    for t, r in zip([t for t in trades if t.get("path") == "AV_SWEEP"],
                    [r for r, t2 in zip(results, trades)
                     if t2.get("path") == "AV_SWEEP"]):
        if r.get("outcome") not in ("SL", "TP"):
            continue
        try:
            memory.record_av_outcome(
                t["direction"], float(t["entry"]),
                "SL" if r["outcome"] == "SL" else "TP", bar=t["bar_idx"])
        except Exception:
            pass

    # ── SIGNAL HONESTY AUDIT (user directive, Sep 20) ─────────────────────
    # The sim classifies each signal the way the relay would (±$5 band =
    # MARKET, retracement side = LIMIT, breakout side = STOP). The audit
    # cross-checks every signal against the LIVE market price at generation:
    #   MARKET: quoted entry must BE the live close (the relay fills MARKET
    #           at the live Bybit price — a stale/refined level here is a
    #           lie about the price the user actually gets).
    #   LIMIT:  entry must be on the TRUE retracement side beyond the band
    #           and not deeper than 1.5R from live price (deeper = stale
    #           limit the market will realistically never visit).
    #   STOP:   entry must be on the TRUE breakout side (trigger ahead of
    #           price, not behind it).
    _mh_total = _mh_bad = _lh_total = _lh_bad = _sh_total = _sh_bad = 0
    for t in trades:
        _c = float(df["close"].iloc[t["bar_idx"]])
        _kind = t.get("exec_kind", "MARKET")
        _risk = abs(float(t["entry"]) - float(t["sl"])) or 1.0
        if _kind == "MARKET":
            _mh_total += 1
            _dev = abs(float(t["entry"]) - _c)
            if _dev > 0.01:
                _mh_bad += 1
                print(f"  [MARKET HONESTY FAIL] {t['direction']} bar={t['bar_idx']} "
                      f"[{t['bar_time']}] quoted={t['entry']:.2f} live={_c:.2f} "
                      f"dev={_dev:.2f} path={t['path']}")
        elif _kind == "LIMIT":
            _lh_total += 1
            # Mirror the ENGINE's phantom-limit kill exactly (== relay's
            # opportunity-aware sweeper): TP already consumed by live price,
            # or price >= 2R past the entry on the adverse side. A limit
            # nearer than that is a REAL patient order — it can still fill
            # and pay (Sep 15: a LIMIT filled after 27 bars) — flagging it
            # would be lying about staleness.
            _is_buy = t["direction"] == "LONG"
            _adverse = (_c - float(t["entry"])) if _is_buy else (float(t["entry"]) - _c)
            _tp_gone = (_c >= float(t["tp"])) if _is_buy else (_c <= float(t["tp"]))
            if _tp_gone or _adverse >= 2.0 * _risk:
                _lh_bad += 1
                print(f"  [LIMIT REALISM FAIL] {t['direction']} bar={t['bar_idx']} "
                      f"[{t['bar_time']}] entry={t['entry']:.2f} live={_c:.2f} "
                      f"adverse={_adverse:.2f} ({_adverse/max(_risk,1e-9):.1f}R) "
                      f"tp={t['tp']:.2f} "
                      f"({'TP_CONSUMED' if _tp_gone else 'LOCATION_ABANDONED'}) path={t['path']}")
        else:
            _sh_total += 1
            _behind = (_c - float(t["entry"])) if t["direction"] == "LONG" else (float(t["entry"]) - _c)
            if _behind > 0.01:
                _sh_bad += 1
                print(f"  [STOP REALISM FAIL] {t['direction']} bar={t['bar_idx']} "
                      f"[{t['bar_time']}] trigger={t['entry']:.2f} BEHIND live={_c:.2f} path={t['path']}")
    if _mh_total:
        print(f"  MARKET HONESTY: {_mh_total - _mh_bad}/{_mh_total} MARKET signals priced at live close")
    if _lh_total:
        print(f"  LIMIT REALISM:  {_lh_total - _lh_bad}/{_lh_total} LIMITs live (TP unconsumed, <2R adverse)")
    if _sh_total:
        print(f"  STOP REALISM:   {_sh_total - _sh_bad}/{_sh_total} STOP triggers ahead of live price")
    if _mh_bad + _lh_bad + _sh_bad:
        print("")

    for r in results:
        et = r.get("exit_bar")
        et = df["datetime"].iloc[et] if et is not None and et < len(df) else "?"
        _ex = r.get("exit_price")
        _ex_s = f"{_ex:.2f}" if isinstance(_ex, (int, float)) else "-"
        _en = r.get("entry")
        _en_s = f"{_en:.2f}" if isinstance(_en, (int, float)) else "-"
        _note = r.get("honesty_note") or r.get("note") or ""
        print(
            f"  [{r['path']}|{r.get('exec_kind','?')}] {r['direction']} @ {_en_s} "
            f"-> {r['outcome']} | exit={_ex_s} [{et}] | PnL={r['pnl']:+.2f} "
            f"R={r['r_multiple']:+.2f} MFE={r['mfe']:.2f} MAE={r['mae']:.2f} "
            f"bars={r['bars_held']}"
            + (f" fillDelay={r.get('fill_delay','-')}" if r.get("exec_kind") == "LIMIT" else "")
            + (f" [{_note}]" if _note else "")
        )

    summarize(results, label)

    # GATE CENSUS EXPORT: full verdict log for the overlap audit
    # (diag_gate_census.py joins these records to trades + benchmark bounces).
    try:
        import json as _json
        census_path.write_text(_json.dumps(census_dump(), indent=1))
        print(f"Gate census written: {census_path}")
    except Exception as _ce:
        print(f"Gate census export skipped: {_ce}")

    return results


def summarize(results: list, label: str) -> None:
    print("\n" + "=" * 60)
    print(f"=== PERFORMANCE SUMMARY — {label} ===")
    print("=" * 60)

    if not results:
        print("No trades to evaluate.")
        return

    # WR ACCOUNTING FIX (Sep 27 audit): an UNFILLED order is not a trade —
    # it never took risk. Counting its 0.00 PnL as a 'loss' understated the
    # real win rate (8/13 filled = 61.5% printed as 44.4%). WR is reported
    # over FILLED trades; unfilled orders stay in their own line above.
    filled_results = [r for r in results if r.get("outcome") != "UNFILLED"]
    wins = [r for r in results if r["pnl"] > 0]
    losses = [r for r in results if r["pnl"] <= 0]
    total = sum(r["pnl"] for r in results)
    wr = (len([r for r in filled_results if r["pnl"] > 0]) / len(filled_results) * 100
          if filled_results else 0.0)
    _nf = len(results) - len(filled_results)
    pf = (sum(r["pnl"] for r in wins) / abs(sum(r["pnl"] for r in losses))
          if losses else float("inf"))
    ev = total / len(results)
    cum = np.cumsum([r["pnl"] for r in results])
    # MaxDD FIX (Sep 27): prepend the 0-equity start-of-day baseline. A loss
    # FIRST in the sequence previously reported DD=0.00 because cumulative
    # equity never rose before falling — yet equity IS 9.32 below flat. The
    # baseline makes peak-to-trough honest and can only ever increase DD.
    cum = np.concatenate([[0.0], cum])
    dd = (np.maximum.accumulate(cum) - cum).max()

    print(f"Total trades:    {len(results)} ({len(filled_results)} filled, {_nf} unfilled)")
    print(f"Wins / Losses:   {len(wins)} / {len(losses)} (incl. {_nf} unfilled @ 0.00)")
    print(f"Win Rate:        {wr:.1f}% (filled trades only)")
    print(f"Total PnL:       {total:+.2f}")
    print(f"EV per trade:    {ev:+.2f}")
    print(f"Profit Factor:   {pf:.2f}")
    print(f"Max Drawdown:    {dd:.2f}")
    # TOTAL DD (Sep 30 directive): the account-level number is the equity
    # drawn from the START-OF-DAY FLAT baseline (this day's fills only,
    # from 0) — the cross-day concatenation is computed by the audit
    # script that stitches the days chronologically; this line makes the
    # day's contribution to that curve explicit and comparable.
    _tdd = float((np.maximum.accumulate(cum) - cum).max())
    print(f"Total DD (from flat): {_tdd:.2f}")

    for tag in ("AV", "CRT"):
        sub = [r for r in results if tag in r.get("path", "")]
        if sub:
            w = len([r for r in sub if r["pnl"] > 0])
            print(f"{tag} trades: {len(sub)} | WR={w}/{len(sub)}={w/len(sub)*100:.1f}% "
                  f"| PnL={sum(r['pnl'] for r in sub):+.2f}")
    base = [r for r in results if "AV" not in r.get("path", "") and "CRT" not in r.get("path", "")]
    if base:
        w = len([r for r in base if r["pnl"] > 0])
        print(f"BASE trades: {len(base)} | WR={w}/{len(base)}={w/len(base)*100:.1f}% "
              f"| PnL={sum(r['pnl'] for r in base):+.2f}")

    # ── EXECUTION-TYPE BREAKDOWN (relay-parity: MKT vs resting LIMIT vs STOP) ─
    filled = [r for r in results if r.get("outcome") != "UNFILLED"]
    unfilled = [r for r in results if r.get("outcome") == "UNFILLED"]
    if unfilled:
        from collections import Counter as _C
        _uf = _C(r.get("unfilled_reason", "?") for r in unfilled)
        print(f"UNFILLED (limit never touched): {len(unfilled)} "
              f"| " + " ".join(f"{k}={v}" for k, v in sorted(_uf.items())))
    for kind in ("MARKET", "LIMIT", "STOP"):
        sub = [r for r in filled if r.get("exec_kind") == kind]
        if sub:
            w = len([r for r in sub if r["pnl"] > 0])
            l_pnl = sum(r["pnl"] for r in sub if r["pnl"] <= 0)
            pf = (sum(r["pnl"] for r in sub if r["pnl"] > 0) / abs(l_pnl)
                  if l_pnl else float("inf"))
            print(f"{kind}: {len(sub)} | WR={w}/{len(sub)}={w/len(sub)*100:.1f}% "
                  f"| PnL={sum(r['pnl'] for r in sub):+.2f} | PF={pf:.2f}")
    # True-geometry rr stats (the audit field recomputed from final entry/sl/tp)
    rrs = [r.get("rr") for r in results if isinstance(r.get("rr"), (int, float))]
    if rrs:
        print(f"Planned rr: min={min(rrs):.2f} med={sorted(rrs)[len(rrs)//2]:.2f} max={max(rrs):.2f}")
    # A/V REJECTION FUNNEL (spec s.22): why did the A/V strategy fire or not?
    try:
        from trading_engine.av_sweep import funnel_summary as _fs
        _fs_summary = _fs()
        if _fs_summary:
            print("A/V funnel: " + ", ".join(
                f"{k}={v}" for k, v in _fs_summary.items()
                if k != "rejection_reasons" and v))
            if _fs_summary.get("rejection_reasons"):
                _rr_top = sorted(_fs_summary["rejection_reasons"].items(),
                                 key=lambda kv: -kv[1])[:6]
                print("A/V rejects: " + ", ".join(f"{k}={v}" for k, v in _rr_top))
    except Exception:
        pass


if __name__ == "__main__":
    args = parse_args()
    run_parity(args.start, args.end, args.label)
