"""Bounded, backtest-grade probe replay for the two requested weeks.

Uses the production live-context builder, the production selector and the
canonical execution/fill simulator from fast_parity.  No toy evaluator.
"""
from __future__ import annotations
import argparse, io, json, math, sys, time, warnings
from contextlib import redirect_stdout
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

WINDOWS = {
    'nov_last_week': ('2026-11-16', '2026-11-20'),
    'sep_last_week': ('2026-09-21', '2026-09-25'),
    # Three-month audit window.  The data file starts in August (warm-up), but
    # only the September-November sessions are replayed.
    'q4_2026': ('2026-09-01', '2026-11-25'),
}


def _load_raw(root: str) -> dict:
    raw = {}
    for tf in ('15min', '1h', '4h', '5min'):
        d = pd.read_csv(Path(root) / f'XAUUSD_{tf}.csv')
        d['datetime'] = pd.to_datetime(d['datetime'], utc=True)
        d = d.sort_values('datetime').drop_duplicates('datetime', keep='first')
        dt = d['datetime']; dow = dt.dt.dayofweek
        keep = ~((dow == 5) | ((dow == 6) & (dt.dt.hour < 22)) |
                 ((dow == 4) & (dt.dt.hour >= 22)))
        raw[tf] = d[keep].reset_index(drop=True)
    return raw


def _sim_inputs(raw: dict):
    r15 = raw['15min'].reset_index(drop=True)
    return (r15['high'].to_numpy(float), r15['low'].to_numpy(float),
            r15['close'].to_numpy(float), r15['open'].to_numpy(float),
            pd.to_datetime(r15['datetime'], utc=True))


def _j(o):
    from fast_parity import _j as f
    return f(o)


def run_day(job):
    day, root, stride, outdir, label = job
    from fast_parity import simulate, metrics
    from trading_engine.live_context import prepare_live_context, last_registry
    from trading_engine.opportunity import (select_daily_trade,
                                           _resolve_trade_order_kind)
    from trading_engine.state_memory import MarketMemory
    from trading_engine.config import PERCEPTION as PCFG

    raw = _load_raw(root)
    H, L, C, O, DTS = _sim_inputs(raw)
    r15 = raw['15min'].reset_index(drop=True)
    day_pos = np.flatnonzero(r15['datetime'].dt.strftime('%Y-%m-%d').to_numpy() == day).tolist()
    if not day_pos:
        return dict(day=day, decisions=0, signals=[], metrics=metrics([]), error=None)
    day_end = day_pos[-1]
    positions = day_pos[::max(1, int(stride))]
    warm = max(int(PCFG['warmup_bars']), 8)
    memory = MarketMemory()
    decisions, signals = 0, []
    seen = set()
    t0 = time.time()
    rows = []

    for gidx in positions:
        as_of = r15['datetime'].iloc[gidx]
        try:
            with redirect_stdout(io.StringIO()):
                ctx = prepare_live_context(raw['15min'], raw['1h'], raw['4h'],
                                           raw['5min'], as_of=as_of)
        except Exception as e:
            rows.append(dict(t=str(as_of), error=f'ctx:{type(e).__name__}:{e}')); continue
        if ctx is None:
            continue
        df, htf = ctx
        i = len(df) - 1
        post = [j for j in range(len(df)) if j >= warm]
        if len(post) < 8:
            continue
        decisions += 1
        recs = [dict(bar_idx=j, bar_time=df['datetime'].iloc[j],
                     main_regime=str(df['main_regime'].iloc[j]),
                     sub_classifier=str(df['sub_classifier'].iloc[j]),
                     regime_score=float(df['regime_score'].iloc[j]),
                     session_label=str(df['session_label'].iloc[j])
                                  if 'session_label' in df.columns else 'default')
                for j in post]
        med = float(htf.iloc[post[-96:]].median()) if post else 0.5
        prev_defects = len(getattr(memory, 'defect_log', []) or [])
        try:
            with redirect_stdout(io.StringIO()):
                trade = select_daily_trade(day_records=recs, df=df,
                                           htf_slope_pct=med, analysis_bar_idx=i,
                                           memory=memory, registry=last_registry())
        except Exception as e:
            rows.append(dict(t=str(as_of), error=f'sel:{type(e).__name__}:{e}')); continue
        new_def = list(getattr(memory, 'defect_log', []) or [])[prev_defects:]
        base = dict(t=str(as_of), bar=gidx, close=round(float(C[gidx]), 2),
                    atr=round(float(df['atr'].iloc[i]), 3),
                    regime=str(df['main_regime'].iloc[i]),
                    mkt=str(df.get('mkt_mode', pd.Series(['?'])).iloc[i]),
                    decision='NO_TRADE', defects=[str(d.get('defect',''))[:220]
                                                 for d in new_def[-5:]])
        if trade is None:
            rows.append(base); continue
        sig = _j(dict(trade))
        key = (str(sig.get('direction')), str(sig.get('setup_path')),
               round(float(sig.get('entry_price') or 0), 1),
               round(float(sig.get('stop_loss') or 0), 1))
        base['decision'] = 'SIGNAL'
        base['signal'] = {k: sig.get(k) for k in (
            'direction','setup_path','execution_type','entry_price','stop_loss',
            'take_profit','structural_rr','opportunity_score','setup_tier',
            'bar_time','price_action_reason','entry_kind','scenario','trader_read')}
        rows.append(base)
        if key in seen:
            continue
        seen.add(key)
        sig['decision_bar'] = gidx
        sim = simulate(gidx, str(sig['direction']), float(sig['entry_price']),
                       float(sig['stop_loss']), float(sig['take_profit']),
                       H[:day_end + 1], L[:day_end + 1], C[:day_end + 1],
                       ledger_window=8,
                       kind=_resolve_trade_order_kind(sig))
        sig.update({k: sim[k] for k in sim})
        signals.append(sig)

    out = Path(outdir) / label
    out.mkdir(parents=True, exist_ok=True)
    with (out / f'{day}.jsonl').open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + '\n')
    summary = dict(day=day, decisions=decisions, signals=signals,
                   metrics=metrics(signals), seconds=round(time.time() - t0, 1),
                   sampled_positions=len(positions), stride=stride)
    (out / f'{day}.json').write_text(json.dumps(summary, indent=1, default=str))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--window', required=True, choices=sorted(WINDOWS))
    ap.add_argument('--data-root', default=None)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--out', default='probe_out')
    ap.add_argument('--label', default='baseline')
    ap.add_argument('--days', default=None,
                    help="comma list override, or 'all' for every weekday in the window")
    a = ap.parse_args()
    root = a.data_root or f'probe_data/{a.window}'
    if a.days == 'all':
        _d = pd.read_csv(Path(root) / 'XAUUSD_15min.csv', usecols=['datetime'])
        _d['datetime'] = pd.to_datetime(_d['datetime'], utc=True)
        _start = pd.Timestamp(WINDOWS[a.window][0], tz='UTC')
        _end = pd.Timestamp(WINDOWS[a.window][1], tz='UTC') + pd.Timedelta(days=1)
        _days = sorted(set(_d.loc[(_d.datetime >= _start) & (_d.datetime < _end),
                                 'datetime'].dt.strftime('%Y-%m-%d')))
        days = [d for d in _days if pd.Timestamp(d).dayofweek < 5]
    elif a.days:
        days = a.days.split(',')
    else:
        days = [(pd.Timestamp(WINDOWS[a.window][0]) + pd.Timedelta(days=k)).strftime('%Y-%m-%d')
                for k in range(5)]
    jobs = [(d, root, a.stride, a.out, a.label) for d in days]
    t0 = time.time(); res = []
    with ProcessPoolExecutor(max_workers=min(a.workers, len(days))) as ex:
        futs = {ex.submit(run_day, j): j[0] for j in jobs}
        for f in as_completed(futs):
            r = f.result(); res.append(r)
            print(f"  [{r['day']}] decisions={r['decisions']} signals={len(r['signals'])} "
                  f"metrics={r['metrics']} ({r.get('seconds')}s)", flush=True)
    res.sort(key=lambda r: r['day'])
    allsig = [s for r in res for s in r['signals']]
    from fast_parity import metrics
    m = metrics(allsig)
    by_path = {}
    for s in allsig:
        by_path.setdefault(str(s.get('setup_path') or '?'), []).append(s)
    summary = dict(window=a.window, label=a.label, days=days, stride=a.stride,
                   decisions=sum(r['decisions'] for r in res), metrics=m,
                   by_path={k: metrics(v) for k, v in sorted(by_path.items())},
                   elapsed_s=round(time.time() - t0, 1))
    out = Path(a.out) / a.label
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    print('TOTAL', json.dumps(m, default=str))
    print('BY_PATH', json.dumps(summary['by_path'], indent=1, default=str))


if __name__ == '__main__':
    main()