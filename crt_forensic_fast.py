"""Fast CRT forensic — pre-build data, then analyze."""
import warnings
warnings.filterwarnings('ignore')
import sys, os, time
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, '.')
import pandas as pd, numpy as np

t0 = time.time()
print('=== CRT FORENSIC: May 13, 2026 ===')

from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
start, end = '2026-05-10', '2026-05-14'

df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
df = df[(df['datetime'] >= start) & (df['datetime'] < end)].copy().reset_index(drop=True)

df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
df_4h = df_4h[(df_4h['datetime'] >= start) & (df_4h['datetime'] < end)].copy().reset_index(drop=True)

df_1h = None
for f in ['attached_assets/cache/XAU_USD_1h_2024-01-01_2026-5-31.csv', 'XAU_USD_1h_2024-01-01_2026-5-31.csv']:
    try:
        tmp = pd.read_csv(f, parse_dates=['datetime'])
        tmp = tmp[(tmp['datetime'] >= start) & (tmp['datetime'] < end)].copy().reset_index(drop=True)
        if len(tmp) > 0:
            df_1h = tmp
            break
    except:
        pass

from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
df = build_perception(df)
df = build_regime(df)

from trading_engine.mtf import MultiTimeframeEngine
mtf = MultiTimeframeEngine()
tf_p = mtf.preprocess({
    "4H": df_4h,
    "1H": df_1h.copy() if df_1h is not None else df_4h,
    "15M": df,
    "5M": pd.DataFrame(),
})
df = mtf.align_to_primary(df, tf_p)

from trading_engine.backtest import _compute_htf_slope
htf_slope = _compute_htf_slope(df, df_1h if df_1h is not None else df_4h)

from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry, LifecycleState
reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df = build_enhancement(df, df_4h, None, htf_slope, registry=reg)

# Zone engine stats
from trading_engine.zone_engine import ZoneEngine
ze = ZoneEngine(reg)
active = ze._active_levels()
print(f'\nRegistry: {len(reg.levels)} total levels')
from collections import Counter
states = Counter(str(lv.lifecycle) for lv in reg.levels.values())
print(f'  States: {dict(states)}')
print(f'  ZoneEngine active: {len(active)}')
if active:
    for lv in active[:5]:
        print(f'    {lv.level_id}: price={lv.price:.2f} type={lv.level_type} lifecycle={lv.lifecycle} quality={lv.quality:.2f}')

print(f'\nData ready: {len(df)} bars ({time.time()-t0:.1f}s)')

# Run cycle-by-cycle — ONLY on target day session
target_date = pd.Timestamp('2026-05-13', tz='UTC').date()
day_mask = df['datetime'].dt.date == target_date
day_idxs = df.index[day_mask].tolist()
session_idxs = [i for i in day_idxs if 6 <= df['datetime'].iloc[i].hour < 20]
print(f'Target: {target_date}, session bars: {len(session_idxs)}')

from trading_engine.opportunity import select_daily_trade
from trading_engine.state_memory import MarketMemory

mem = MarketMemory()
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
        analysis_bar_idx=bar_idx, memory=mem, registry=reg,
    )

    if trade:
        d = trade['direction']
        ep = trade['entry_price']
        sl = trade['stop_loss']
        tp = trade['take_profit']
        path = trade.get('setup_path', '?')
        score = trade.get('opportunity_score', 0)
        risk = abs(ep - sl)
        rr = abs(tp - ep) / risk if risk > 0 else 0

        # HTF context
        bar_time = df['datetime'].iloc[bar_idx]
        try:
            htf_dt = df_4h['datetime']
            if bar_time.tzinfo is not None and htf_dt.dt.tz is None:
                htf_at = df_4h[htf_dt <= bar_time.replace(tzinfo=None)].tail(1)
            elif bar_time.tzinfo is None and htf_dt.dt.tz is not None:
                htf_at = df_4h[htf_dt.dt.tz_localize(None) <= bar_time].tail(1)
            else:
                htf_at = df_4h[htf_dt <= bar_time].tail(1)
        except:
            htf_at = pd.DataFrame()
        htf_dir = "BULL" if len(htf_at) > 0 and htf_at.iloc[-1]['close'] > htf_at.iloc[-1]['open'] else "BEAR"

        # Simulate outcome
        outcome, bars_held, mfe, mae = 'OPEN', 0, 0.0, 0.0
        for j in range(bar_idx + 1, len(df)):
            bars_held += 1
            bh, bl = df['high'].iloc[j], df['low'].iloc[j]
            if d == 'LONG':
                mfe = max(mfe, (bh - ep) / risk if risk > 0 else 0)
                mae = max(mae, (ep - bl) / risk if risk > 0 else 0)
                if bl <= sl: outcome = 'SL'; break
                if bh >= tp: outcome = 'TP'; break
            else:
                mfe = max(mfe, (ep - bl) / risk if risk > 0 else 0)
                mae = max(mae, (bh - ep) / risk if risk > 0 else 0)
                if bh >= sl: outcome = 'SL'; break
                if bl <= tp: outcome = 'TP'; break
        if outcome == 'OPEN':
            outcome = 'EOD'

        pnl_r = 0.0
        if outcome == 'TP':
            pnl_r = rr
        elif outcome == 'SL':
            pnl_r = -1.0

        trades.append({
            'bar_idx': bar_idx, 'direction': d, 'entry': ep, 'sl': sl, 'tp': tp,
            'risk': risk, 'rr': rr, 'path': path, 'score': score,
            'htf_dir': htf_dir, 'outcome': outcome, 'pnl_r': pnl_r,
            'bars_held': bars_held, 'mfe_r': mfe, 'mae_r': mae,
        })

print(f'\nGenerated {len(trades)} signals ({time.time()-t0:.1f}s)\n')

# ═══════════════ TRADE LOG ═══════════════
print(f'{"="*120}')
print(f'ALL TRADES')
print(f'{"="*120}')
for i, t in enumerate(trades):
    win = "WIN" if t['outcome'] == 'TP' else ("LOSS" if t['outcome'] == 'SL' else "OPEN")
    tag = '[CRT]' if 'CRT' in t['path'] else '[APA]' if 'APA' in t['path'] else '[BASE]'
    aligned = "✓" if ((t['direction'] == 'LONG' and t['htf_dir'] == 'BULL') or
                       (t['direction'] == 'SHORT' and t['htf_dir'] == 'BEAR')) else "✗"
    print(f'  {win} #{i+1:2d} Bar {t["bar_idx"]:3d} {tag:>5s} {t["direction"]:>5s} '
          f'@ {t["entry"]:.2f} SL={t["sl"]:.2f} TP={t["tp"]:.2f} '
          f'RR={t["rr"]:.2f} Risk={t["risk"]:.1f} | HTF={t["htf_dir"]} aligned={aligned} '
          f'| {t["outcome"]} PnL={t["pnl_r"]:+.2f}R MFE={t["mfe_r"]:.1f}R MAE={t["mae_r"]:.1f}R '
          f'Held={t["bars_held"]}')

# ═══════════════ BY STRATEGY ═══════════════
print(f'\n{"="*120}')
print('BY STRATEGY')
print(f'{"="*120}')
strats = {}
for t in trades:
    s = 'CRT' if 'CRT' in t['path'] else ('APA' if 'APA' in t['path'] else 'BASE')
    if s not in strats:
        strats[s] = []
    strats[s].append(t)

for s, ts in strats.items():
    n = len(ts)
    wins = sum(1 for t in ts if t['outcome'] == 'TP')
    losses = sum(1 for t in ts if t['outcome'] == 'SL')
    pnl = sum(t['pnl_r'] for t in ts)
    avg_risk = np.mean([t['risk'] for t in ts]) if ts else 0
    aligned = sum(1 for t in ts if (t['direction']=='LONG' and t['htf_dir']=='BULL') or
                  (t['direction']=='SHORT' and t['htf_dir']=='BEAR'))
    print(f'\n  {s}: {n} trades | W={wins} L={losses} | PnL={pnl:+.2f}R | AvgRisk={avg_risk:.1f}pts | HTF_aligned={aligned}/{n}')
    for t in ts:
        w = "WIN" if t['outcome'] == 'TP' else ("LOSS" if t['outcome'] == 'SL' else "OPEN")
        print(f'    {w} {t["direction"]} @ {t["entry"]:.2f} RR={t["rr"]:.2f} Risk={t["risk"]:.1f} HTF={t["htf_dir"]} MFE={t["mfe_r"]:.1f} MAE={t["mae_r"]:.1f}')

# ═══════════════ CRT LOSS ROOT CAUSES ═══════════════
print(f'\n{"="*120}')
print('CRT LOSS ROOT CAUSES')
print(f'{"="*120}')
crt_trades = [t for t in trades if 'CRT' in t['path']]
crt_losses = [t for t in crt_trades if t['outcome'] == 'SL']

for t in crt_losses:
    aligned = (t['direction']=='LONG' and t['htf_dir']=='BULL') or (t['direction']=='SHORT' and t['htf_dir']=='BEAR')
    print(f'\n  ❌ Bar {t["bar_idx"]} {t["direction"]} @ {t["entry"]:.2f}')
    print(f'     HTF: {t["htf_dir"]} | Aligned: {aligned}')
    print(f'     Risk: {t["risk"]:.1f}pts | MFE: {t["mfe_r"]:.1f}R | MAE: {t["mae_r"]:.1f}R')
    causes = []
    if not aligned:
        causes.append('AGAINST HTF — CRT contradicts 4H trend')
    if t['risk'] > 10:
        causes.append(f'WIDE STOP — {t["risk"]:.1f}pts')
    if t['mfe_r'] < 0.5:
        causes.append(f'WEAK ENTRY — barely moved in favor')
    if t['mfe_r'] > 1.5 and t['outcome'] == 'SL':
        causes.append(f'GAVE BACK — MFE {t["mfe_r"]:.1f}R then SL')
    for c in causes:
        print(f'     → {c}')
    if not causes:
        print(f'     → Market randomness / noise')

print(f'\nTotal time: {time.time()-t0:.1f}s')
