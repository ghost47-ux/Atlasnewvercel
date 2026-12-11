"""Micro-backtest: single day with max 3-day context."""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd, numpy as np

from trading_engine.backtest import prepare_data
from trading_engine.opportunity import select_daily_trade
from trading_engine.state_memory import MarketMemory

TARGET = '2026-05-22'
CTX_START = '2026-05-19'

print(f'=== MICRO-BACKTEST: {TARGET} (context: {CTX_START} -> {TARGET}) ===\n')

df, htf_slope = prepare_data(CTX_START, '2026-05-22')
df['datetime'] = pd.to_datetime(df['datetime'], utc=True)
print(f'Data: {len(df)} bars, {len(df.columns)} cols')
print(f'CRT active: {df["crt_active"].sum() if "crt_active" in df.columns else 0}')
if 'crt_state' in df.columns:
    print(f'CRT states: {df["crt_state"].value_counts().to_dict()}')

target_date = pd.Timestamp(TARGET, tz='UTC').date()
day_mask = df['datetime'].dt.date == target_date
day_idxs = df.index[day_mask].tolist()
print(f'Target day {TARGET}: {len(day_idxs)} bars')

session_idxs = [i for i in day_idxs if 6 <= df['datetime'].iloc[i].hour < 20]
print(f'Session bars (06-20 UTC): {len(session_idxs)}')

if not session_idxs:
    print('No session bars found!')
    exit()

day_high = df.loc[day_idxs, 'high'].max()
day_low = df.loc[day_idxs, 'low'].min()
day_open = df.loc[day_idxs[0], 'open']
day_close = df.loc[day_idxs[-1], 'close']
print(f'Price: O={day_open:.2f} H={day_high:.2f} L={day_low:.2f} C={day_close:.2f} Range={day_high-day_low:.2f}')

print('\n=== RUNNING 15M CYCLE-BY-CYCLE ===\n')

# Persistent memory across cycles — same as live bot
_persistent_memory = MarketMemory()

trades = []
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
    trade = select_daily_trade(
        day_records=day_records, df=df, htf_slope_pct=htf_val,
        analysis_bar_idx=bar_idx,
        memory=_persistent_memory,
    )

    if trade:
        path = trade.get('setup_path', '?')
        scenario = trade.get('setup_scenario', '?')
        d = trade['direction']
        ep = trade['entry_price']
        sl = trade['stop_loss']
        tp = trade['take_profit']
        sc = trade.get('opportunity_score', 0)
        rr = trade.get('structural_rr', '?')
        bt = trade.get('bar_time', '?')
        print(f'  Cycle {cycle_num+1} bar {bar_idx} [{bt}] {d} @ {ep:.2f} | SL={sl:.2f} TP={tp:.2f} | path={path} scenario={scenario} score={sc:.3f} rr={rr}')
        trades.append(dict(bar_idx=bar_idx, bar_time=bt, direction=d, entry=ep,
                          sl=sl, tp=tp, score=sc, rr=rr, path=path, scenario=scenario))
    else:
        print(f'  Cycle {cycle_num+1} bar {bar_idx} - no signal')

print('\n=== TRADE SIMULATION (bar-walk) ===\n')

results = []
for t in trades:
    entry_idx = t['bar_idx']
    d = t['direction']
    entry = t['entry']
    sl = t['sl']
    tp = t['tp']

    outcome = 'OPEN'
    exit_price = None
    exit_bar = None
    bars_held = 0
    max_favorable = 0.0
    max_adverse = 0.0

    for j in range(entry_idx + 1, len(df)):
        bars_held += 1
        bh = df['high'].iloc[j]
        bl = df['low'].iloc[j]

        if d == 'LONG':
            fav = bh - entry
            adv = entry - bl
            if bl <= sl:
                outcome, exit_price, exit_bar = 'SL', sl, j; break
            if bh >= tp:
                outcome, exit_price, exit_bar = 'TP', tp, j; break
        else:
            fav = entry - bl
            adv = bh - entry
            if bh >= sl:
                outcome, exit_price, exit_bar = 'SL', sl, j; break
            if bl <= tp:
                outcome, exit_price, exit_bar = 'TP', tp, j; break

        max_favorable = max(max_favorable, fav)
        max_adverse = max(max_adverse, adv)

    if outcome == 'OPEN':
        exit_price = df['close'].iloc[-1]
        exit_bar = len(df) - 1
        outcome = 'EOD'

    pnl = (exit_price - entry) if d == 'LONG' else (entry - exit_price)
    r_mult = pnl / max(abs(entry - sl), 1e-9)

    t['outcome'] = outcome
    t['exit_price'] = exit_price
    t['pnl'] = pnl
    t['r_multiple'] = r_mult
    t['bars_held'] = bars_held
    t['mfe'] = max_favorable
    t['mae'] = max_adverse
    results.append(t)

    et = df['datetime'].iloc[exit_bar] if exit_bar and exit_bar < len(df) else '?'
    tag = '[CRT]' if 'CRT' in t.get('path', '') else '[BASE]'
    print(f'  {tag} {d} @ {entry:.2f} -> {outcome} | exit={exit_price:.2f} [{et}] | PnL={pnl:+.2f} R={r_mult:+.2f} MFE={max_favorable:.2f} MAE={max_adverse:.2f} bars={bars_held}')

print('\n' + '=' * 60)
print('=== PERFORMANCE SUMMARY ===')
print('=' * 60)

if not results:
    print('No trades to evaluate.'); exit()

wins = [r for r in results if r['pnl'] > 0]
losses = [r for r in results if r['pnl'] <= 0]
total_pnl = sum(r['pnl'] for r in results)
win_rate = len(wins) / len(results) * 100
avg_win = np.mean([r['pnl'] for r in wins]) if wins else 0
avg_loss = np.mean([r['pnl'] for r in losses]) if losses else 0
avg_rr = np.mean([r['r_multiple'] for r in results])
avg_r_wins = np.mean([r['r_multiple'] for r in wins]) if wins else 0
avg_r_losses = np.mean([r['r_multiple'] for r in losses]) if losses else 0
pf = sum(r['pnl'] for r in wins) / abs(sum(r['pnl'] for r in losses)) if losses else float('inf')
ev = np.mean([r['pnl'] for r in results])

cum_pnl = np.cumsum([r['pnl'] for r in results])
peak = np.maximum.accumulate(cum_pnl)
max_dd = (peak - cum_pnl).max()

crt_trades = [r for r in results if 'CRT' in r.get('path', '')]
base_trades = [r for r in results if 'CRT' not in r.get('path', '')]

print(f'Total trades:    {len(results)}')
print(f'Wins / Losses:   {len(wins)} / {len(losses)}')
print(f'Win Rate:        {win_rate:.1f}%')
print(f'Total PnL:       {total_pnl:+.2f}')
print(f'EV per trade:    {ev:+.2f}')
print(f'Avg Win:         {avg_win:+.2f}')
print(f'Avg Loss:        {avg_loss:+.2f}')
print(f'Avg R:           {avg_rr:+.2f}  (wins: {avg_r_wins:+.2f}, losses: {avg_r_losses:+.2f})')
print(f'Profit Factor:   {pf:.2f}')
print(f'Max Drawdown:    {max_dd:.2f}')
print(f'Avg Bars Held:   {np.mean([r["bars_held"] for r in results]):.1f}')

if crt_trades:
    cw = len([r for r in crt_trades if r['pnl'] > 0])
    print(f'\nCRT trades:      {len(crt_trades)} | WR={cw}/{len(crt_trades)}={cw/len(crt_trades)*100:.1f}% | PnL={sum(r["pnl"] for r in crt_trades):+.2f}')
if base_trades:
    bw = len([r for r in base_trades if r['pnl'] > 0])
    print(f'Baseline trades: {len(base_trades)} | WR={bw}/{len(base_trades)}={bw/len(base_trades)*100:.1f}% | PnL={sum(r["pnl"] for r in base_trades):+.2f}')

print('\nPer-trade breakdown:')
for i, r in enumerate(results):
    tag = '[CRT]' if 'CRT' in r.get('path', '') else '[BASE]'
    print(f'  {i+1}. {tag} {r["direction"]} @ {r["entry"]:.2f} -> {r["outcome"]} | PnL={r["pnl"]:+.2f} R={r["r_multiple"]:+.2f} MFE={r["mfe"]:.2f} MAE={r["mae"]:.2f} score={r["score"]:.3f}')
