"""Fast diagnostic — skip 5M MTF for speed, test core signal pipeline."""
import warnings
warnings.filterwarnings('ignore')
import sys, time
sys.path.insert(0, '.')
import pandas as pd, numpy as np

t0 = time.time()
print('=== FAST DIAGNOSTIC: May 13, 2026 ===')

# Load 15M data only (fast)
from trading_engine.config import DATA_FILE_15MIN
df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
start, end = '2026-05-10', '2026-05-14'
mask = (df['datetime'] >= start) & (df['datetime'] < end)
df = df[mask].copy().reset_index(drop=True)
print(f'15M loaded: {len(df)} bars ({time.time()-t0:.1f}s)')

# Build perception + regime (fast, no 5M)
from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
print('  perception...')
df = build_perception(df)
print(f'  regime...')
df = build_regime(df)
print(f'  Done perception+regime ({time.time()-t0:.1f}s), cols={len(df.columns)}')

# Load 4H and 1H for MTF (small)
from trading_engine.config import DATA_FILE_4H
df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
df_4h = df_4h[(df_4h['datetime'] >= start) & (df_4h['datetime'] < end)].reset_index(drop=True)
print(f'  4H: {len(df_4h)} bars')

# Load 1H
df_1h = None
for f in ['attached_assets/cache/XAU_USD_1h_2024-01-01_2026-5-31.csv', 'XAU_USD_1h_2024-01-01_2026-5-31.csv']:
    try:
        tmp = pd.read_csv(f, parse_dates=['datetime'])
        tmp = tmp[(tmp['datetime'] >= start) & (tmp['datetime'] < end)].reset_index(drop=True)
        if len(tmp) > 0:
            df_1h = tmp
            print(f'  1H: {len(df_1h)} bars')
            break
    except:
        pass

# MTF engine (skip 5M for speed)
try:
    from trading_engine.mtf import MultiTimeframeEngine
    print('  MTF engine...')
    mtf = MultiTimeframeEngine()
    tf_processed = mtf.preprocess({
        "4H": df_4h,
        "1H": df_1h.copy() if df_1h is not None else df_4h,
        "15M": df,
        "5M": pd.DataFrame(),  # empty - skip 5M
    })
    df = mtf.align_to_primary(df, tf_processed)
    n_mtf = sum(1 for c in df.columns if c.startswith('mtf_'))
    print(f'  MTF: {n_mtf} columns ({time.time()-t0:.1f}s)')
except Exception as e:
    print(f'  MTF skip: {e}')

# HTF slope
from trading_engine.backtest import _compute_htf_slope
htf_slope = _compute_htf_slope(df, df_1h if df_1h is not None else df_4h)
print(f'  HTF slope computed ({time.time()-t0:.1f}s)')

# Enhancement layer (CRT + APA)
try:
    from trading_engine.enhancement import build_enhancement
    from trading_engine.key_level_registry import KeyLevelRegistry
    reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
    print('  Enhancement (CRT/APA)...')
    df = build_enhancement(df, df_4h, None, htf_slope, registry=reg)
    n_crt = sum(1 for c in df.columns if c.startswith('crt_'))
    n_apa = sum(1 for c in df.columns if c.startswith('apa_'))
    print(f'  CRT columns: {n_crt}, APA columns: {n_apa}')
    print(f'  Registry levels: {len(reg.levels)}')
    print(f'  CRT active: {df.crt_active.sum()}')
    print(f'  CRT CSD confirmed: {df.crt_csd_confirmed.sum()}')
    if 'crt_state' in df.columns:
        print(f'  CRT states: {df.crt_state.value_counts().to_dict()}')
except Exception as e:
    print(f'  Enhancement error: {e}')
    import traceback; traceback.print_exc()
    reg = None

print(f'\nData ready: {len(df)} bars, {len(df.columns)} cols ({time.time()-t0:.1f}s)')

# Run cycle-by-cycle on target day
target_date = pd.Timestamp('2026-05-13', tz='UTC').date()
day_mask = df['datetime'].dt.date == target_date
day_idxs = df.index[day_mask].tolist()
session_idxs = [i for i in day_idxs if 6 <= df['datetime'].iloc[i].hour < 20]
print(f'Target day: {target_date}, session bars: {len(session_idxs)}')

from trading_engine.opportunity import select_daily_trade
from trading_engine.state_memory import MarketMemory
from trading_engine.zone_engine import ZoneEngine

mem = MarketMemory()
ze = ZoneEngine(reg) if reg else None
print(f'Zone engine: has_registry={ze.has_registry if ze else False}, levels={len(ze._active_levels()) if ze else 0}')

trades = []
print(f'\n=== CYCLE-BY-CYCLE ({time.time()-t0:.1f}s) ===\n')

for cycle_num, bar_idx in enumerate(session_idxs):
    day_records = []
    for i in session_idxs:
        day_records.append(dict(
            bar_idx=i, bar_time=df['datetime'].iloc[i],
            main_regime=str(df['main_regime'].iloc[i]),
            sub_classifier=str(df['sub_classifier'].iloc[i]),
            regime_score=float(df['regime_score'].iloc[i]),
            session_label=str(df.get('session_label', pd.Series(['default']*len(df))).iloc[i]),
        ))

    htf_val = float(htf_slope.iloc[bar_idx])
    t1 = time.time()
    trade = select_daily_trade(
        day_records=day_records, df=df, htf_slope_pct=htf_val,
        analysis_bar_idx=bar_idx,
        memory=mem, registry=reg,
    )
    elapsed = time.time() - t1

    if trade:
        path = trade.get('setup_path', '?')
        d = trade['direction']
        ep = trade['entry_price']
        sl = trade['stop_loss']
        tp = trade['take_profit']
        sc = trade.get('opportunity_score', 0)
        rr = trade.get('structural_rr', '?')
        print(f'  Cycle {cycle_num+1:2d} bar {bar_idx:3d} {d} @ {ep:.2f} | SL={sl:.2f} TP={tp:.2f} | path={path} score={sc:.3f} rr={rr} [{elapsed:.1f}s]')
        trades.append(dict(bar_idx=bar_idx, direction=d, entry=ep, sl=sl, tp=tp, score=sc, rr=rr, path=path))
    else:
        print(f'  Cycle {cycle_num+1:2d} bar {bar_idx:3d} - flat [{elapsed:.1f}s]')

# Simulate
print(f'\n=== SIMULATION ===\n')
results = []
for t in trades:
    entry_idx = t['bar_idx']
    d, entry, sl, tp = t['direction'], t['entry'], t['sl'], t['tp']
    outcome, exit_price, bars_held = 'OPEN', None, 0
    for j in range(entry_idx + 1, len(df)):
        bars_held += 1
        bh, bl = df['high'].iloc[j], df['low'].iloc[j]
        if d == 'LONG':
            if bl <= sl: outcome, exit_price = 'SL', sl; break
            if bh >= tp: outcome, exit_price = 'TP', tp; break
        else:
            if bh >= sl: outcome, exit_price = 'SL', sl; break
            if bl <= tp: outcome, exit_price = 'TP', tp; break
    if outcome == 'OPEN':
        exit_price = df['close'].iloc[-1]
        outcome = 'EOD'
    pnl = (exit_price - entry) if d == 'LONG' else (entry - exit_price)
    r_mult = pnl / max(abs(entry - sl), 1e-9)
    t['outcome'] = outcome
    t['pnl'] = pnl
    t['r_multiple'] = r_mult
    t['bars_held'] = bars_held
    results.append(t)
    tag = '[CRT]' if 'CRT' in t.get('path', '') else '[APA]' if 'APA' in t.get('path', '') else '[BASE]' if 'RANGE' in t.get('path', '') else '[RE]'
    print(f'  {tag} {d} @ {entry:.2f} -> {outcome} | PnL={pnl:+.2f} R={r_mult:+.2f} bars={bars_held}')

# Summary
print(f'\n{"="*60}\n=== PERFORMANCE SUMMARY ===\n{"="*60}')
if not results:
    print('No trades.'); 
else:
    wins = [r for r in results if r['pnl'] > 0]
    losses = [r for r in results if r['pnl'] <= 0]
    total_pnl = sum(r['pnl'] for r in results)
    pf = sum(r['pnl'] for r in wins) / abs(sum(r['pnl'] for r in losses)) if losses else float('inf')
    print(f'Trades: {len(results)} | WR: {len(wins)}/{len(results)}={len(wins)/len(results)*100:.0f}%')
    print(f'PnL: {total_pnl:+.2f} | EV: {np.mean([r["pnl"] for r in results]):+.2f} | PF: {pf:.2f}')
    print(f'Avg R: {np.mean([r["r_multiple"] for r in results]):+.2f}')
    crt = [r for r in results if 'CRT' in r.get('path', '')]
    apa = [r for r in results if 'APA' in r.get('path', '')]
    base = [r for r in results if 'CRT' not in r.get('path', '') and 'APA' not in r.get('path', '')]
    if crt: print(f'  CRT: {len(crt)} trades, PnL={sum(r["pnl"] for r in crt):+.2f}')
    if apa: print(f'  APA: {len(apa)} trades, PnL={sum(r["pnl"] for r in apa):+.2f}')
    if base: print(f'  Base: {len(base)} trades, PnL={sum(r["pnl"] for r in base):+.2f}')

print(f'\nTotal time: {time.time()-t0:.1f}s')
