"""Investigate CRT losses vs baseline wins on May 13 — deep forensic."""
import warnings
warnings.filterwarnings('ignore')
import sys, time
sys.path.insert(0, '.')
import pandas as pd, numpy as np

t0 = time.time()
print('=== CRT LOSS FORENSICS: May 13, 2026 ===')

# ── Load data ────────────────────────────────────────────────────────
from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
start, end = '2026-05-10', '2026-05-14'

df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
df = df[(df['datetime'] >= start) & (df['datetime'] < end)].copy().reset_index(drop=True)
print(f'15M: {len(df)} bars')

df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
df_4h = df_4h[(df_4h['datetime'] >= start) & (df_4h['datetime'] < end)].copy().reset_index(drop=True)
print(f'4H: {len(df_4h)} bars')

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
print(f'1H: {len(df_1h) if df_1h is not None else 0} bars')

# ── Build layers ─────────────────────────────────────────────────────
from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
df = build_perception(df)
df = build_regime(df)

from trading_engine.mtf import MultiTimeframeEngine
mtf = MultiTimeframeEngine()
tf_processed = mtf.preprocess({
    "4H": df_4h,
    "1H": df_1h.copy() if df_1h is not None else df_4h,
    "15M": df,
    "5M": pd.DataFrame(),
})
df = mtf.align_to_primary(df, tf_processed)

from trading_engine.backtest import _compute_htf_slope
htf_slope = _compute_htf_slope(df, df_1h if df_1h is not None else df_4h)

from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry
from trading_engine.zone_engine import ZoneEngine

reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df = build_enhancement(df, df_4h, None, htf_slope, registry=reg)
ze = ZoneEngine(reg)

print(f'Data ready: {len(df)} bars, {len(df.columns)} cols ({time.time()-t0:.1f}s)')
print(f'Registry: {len(reg.levels)} levels | Zone engine: {len(ze._active_levels())} active')

# ── Run cycle-by-cycle ───────────────────────────────────────────────
target_date = pd.Timestamp('2026-05-13', tz='UTC').date()
day_mask = df['datetime'].dt.date == target_date
day_idxs = df.index[day_mask].tolist()
session_idxs = [i for i in day_idxs if 6 <= df['datetime'].iloc[i].hour < 20]
print(f'Target day: {target_date}, session bars: {len(session_idxs)}')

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

        # Compute risk and RR
        risk = abs(ep - sl)
        reward = abs(tp - ep)
        rr = reward / risk if risk > 0 else 0

        # Get HTF context at this bar - strip tz for comparison
        bar_time = df['datetime'].iloc[bar_idx]
        bar_tz = bar_time.tzinfo is not None
        htf_dt = df_4h['datetime']
        if bar_tz and htf_dt.dt.tz is None:
            htf_at_bar = df_4h[htf_dt <= bar_time.replace(tzinfo=None)].tail(3)
        elif not bar_tz and htf_dt.dt.tz is not None:
            htf_at_bar = df_4h[htf_dt.dt.tz_localize(None) <= bar_time].tail(3)
        else:
            htf_at_bar = df_4h[htf_dt <= bar_time].tail(3)
        htf_dir = "BULL" if len(htf_at_bar) > 0 and htf_at_bar.iloc[-1]['close'] > htf_at_bar.iloc[-1]['open'] else "BEAR"
        htf_slope_val = htf_val
        htf_close = htf_at_bar.iloc[-1]['close'] if len(htf_at_bar) > 0 else 0
        htf_open = htf_at_bar.iloc[-1]['open'] if len(htf_at_bar) > 0 else 0

        # Get nearby zones
        atr_val = float(df['atr'].iloc[bar_idx]) if 'atr' in df.columns else 10.0
        near_zones = reg.nearest_levels(ep, direction=d, atr=atr_val, max_dist_atr=3.0)
        zone_weight_sum = sum(getattr(l, 'quality', 0.5) for l in near_zones) if near_zones else 0
        zone_count = len(near_zones) if near_zones else 0

        # Get CRT columns for this bar
        crt_active = df['crt_active'].iloc[bar_idx] if 'crt_active' in df.columns else False
        crt_direction = df.get('crt_direction', pd.Series(['?']*len(df))).iloc[bar_idx]
        crt_state = df.get('crt_state', pd.Series(['?']*len(df))).iloc[bar_idx]
        crt_sweep_type = df.get('crt_sweep_type', pd.Series(['?']*len(df))).iloc[bar_idx]
        crt_range_lo = df.get('crt_range_lo', pd.Series([0]*len(df))).iloc[bar_idx]
        crt_range_hi = df.get('crt_range_hi', pd.Series([0]*len(df))).iloc[bar_idx]

        # Simulate outcome
        outcome, exit_price, bars_held, max_favorable, max_adverse = 'OPEN', None, 0, 0, 0
        for j in range(bar_idx + 1, len(df)):
            bars_held += 1
            bh, bl = df['high'].iloc[j], df['low'].iloc[j]
            if d == 'LONG':
                mf = (bh - ep) / risk if risk > 0 else 0
                ma = (ep - bl) / risk if risk > 0 else 0
            else:
                mf = (ep - bl) / risk if risk > 0 else 0
                ma = (bh - ep) / risk if risk > 0 else 0
            max_favorable = max(max_favorable, mf)
            max_adverse = max(max_adverse, ma)
            if d == 'LONG':
                if bl <= sl:
                    outcome, exit_price = 'SL', sl; break
                if bh >= tp:
                    outcome, exit_price = 'TP', tp; break
            else:
                if bh >= sl:
                    outcome, exit_price = 'SL', sl; break
                if bl <= tp:
                    outcome, exit_price = 'TP', tp; break
        if outcome == 'OPEN':
            exit_price = df['close'].iloc[-1]
            outcome = 'EOD'

        pnl_r = (exit_price - ep) / risk if d == 'LONG' else (ep - exit_price) / risk if risk > 0 else 0
        pnl_pts = (exit_price - ep) if d == 'LONG' else (ep - exit_price)

        trades.append({
            'bar_idx': bar_idx,
            'time': str(df['datetime'].iloc[bar_idx]),
            'direction': d, 'entry': ep, 'sl': sl, 'tp': tp,
            'risk': risk, 'rr': rr, 'path': path, 'score': score,
            'htf_dir': htf_dir, 'htf_slope': htf_slope_val,
            'htf_4h_close': htf_close, 'htf_4h_open': htf_open,
            'zone_count': zone_count, 'zone_weight_sum': zone_weight_sum,
            'crt_active': crt_active, 'crt_dir': crt_direction,
            'crt_state': crt_state, 'crt_sweep': crt_sweep_type,
            'crt_range_lo': crt_range_lo, 'crt_range_hi': crt_range_hi,
            'outcome': outcome, 'pnl_pts': pnl_pts, 'pnl_r': pnl_r,
            'bars_held': bars_held, 'mfe_r': max_favorable, 'mae_r': max_adverse,
        })

print(f'\nGenerated {len(trades)} signals ({time.time()-t0:.1f}s)\n')

# ═══════════════════════════════════════════════════════════════════════
#  DETAILED TRADE LOG
# ═══════════════════════════════════════════════════════════════════════
print(f'{"="*120}')
print(f'ALL TRADES — DETAILED')
print(f'{"="*120}')
for i, t in enumerate(trades):
    win = "✅" if t['outcome'] == 'TP' else ("❌" if t['outcome'] == 'SL' else "⏳")
    tag = '[CRT]' if 'CRT' in t['path'] else '[APA]' if 'APA' in t['path'] else '[BASE]'
    aligned = "✓" if (t['direction'] == 'LONG' and t['htf_dir'] == 'BULL') or \
                     (t['direction'] == 'SHORT' and t['htf_dir'] == 'BEAR') else "✗"
    
    print(f'\n{win} #{i+1:2d} Bar {t["bar_idx"]:3d} {t["time"][11:16]} {tag:>5s} {t["direction"]:>5s} '
          f'| Entry={t["entry"]:.2f} SL={t["sl"]:.2f} TP={t["tp"]:.2f}')
    print(f'      Risk={t["risk"]:.1f}pts RR={t["rr"]:.2f} Score={t["score"]:.3f} '
          f'| HTF={t["htf_dir"]}({t["htf_slope"]:.3f}) Aligned={aligned}')
    print(f'      CRT: active={t["crt_active"]} dir={t["crt_dir"]} state={t["crt_state"]} sweep={t["crt_sweep"]} '
          f'range=[{t["crt_range_lo"]:.1f}-{t["crt_range_hi"]:.1f}]')
    print(f'      Zones nearby: {t["zone_count"]} (weight_sum={t["zone_weight_sum"]:.3f})')
    print(f'      Result: {t["outcome"]} | PnL={t["pnl_r"]:+.2f}R ({t["pnl_pts"]:+.1f}pts) '
          f'| MFE={t["mfe_r"]:.1f}R MAE={t["mae_r"]:.1f}R | Held={t["bars_held"]} bars')

# ═══════════════════════════════════════════════════════════════════════
#  PERFORMANCE SUMMARY BY STRATEGY
# ═══════════════════════════════════════════════════════════════════════
print(f'\n{"="*120}')
print('PERFORMANCE BY STRATEGY')
print(f'{"="*120}')

strategies = {}
for t in trades:
    # Classify
    if 'CRT' in t['path']:
        s = 'CRT'
    elif 'APA' in t['path']:
        s = 'APA'
    else:
        s = 'BASELINE'
    
    if s not in strategies:
        strategies[s] = {'trades': [], 'wins': 0, 'losses': 0, 'pnl_r': 0, 'pnl_pts': 0,
                         'risks': [], 'rrs': [], 'mfes': [], 'maes': []}
    strategies[s]['trades'].append(t)
    if t['outcome'] == 'TP':
        strategies[s]['wins'] += 1
    elif t['outcome'] == 'SL':
        strategies[s]['losses'] += 1
    strategies[s]['pnl_r'] += t['pnl_r']
    strategies[s]['pnl_pts'] += t['pnl_pts']
    strategies[s]['risks'].append(t['risk'])
    strategies[s]['rrs'].append(t['rr'])
    strategies[s]['mfes'].append(t['mfe_r'])
    strategies[s]['maes'].append(t['mae_r'])

for s, d in strategies.items():
    n = len(d['trades'])
    wr = d['wins'] / n * 100 if n else 0
    avg_risk = np.mean(d['risks']) if d['risks'] else 0
    avg_rr = np.mean(d['rrs']) if d['rrs'] else 0
    avg_mfe = np.mean(d['mfes']) if d['mfes'] else 0
    avg_mae = np.mean(d['maes']) if d['maes'] else 0
    print(f'\n{s:>10s}: {n} trades | W={d["wins"]} L={d["losses"]} EOD={n-d["wins"]-d["losses"]} '
          f'| WR={wr:.0f}% | PnL={d["pnl_r"]:+.2f}R ({d["pnl_pts"]:+.1f}pts)')
    print(f'           Avg Risk={avg_risk:.1f}pts AvgRR={avg_rr:.2f} AvgMFE={avg_mfe:.2f}R AvgMAE={avg_mae:.2f}R')
    
    # HTF alignment
    aligned = sum(1 for t in d['trades'] if 
                  (t['direction']=='LONG' and t['htf_dir']=='BULL') or 
                  (t['direction']=='SHORT' and t['htf_dir']=='BEAR'))
    print(f'           HTF aligned: {aligned}/{n} ({aligned/n*100:.0f}%)' if n else '')

# ═══════════════════════════════════════════════════════════════════════
#  CRT LOSS ROOT CAUSES
# ═══════════════════════════════════════════════════════════════════════
print(f'\n{"="*120}')
print('CRT LOSS ROOT CAUSES')
print(f'{"="*120}')

crt_trades = [t for t in trades if 'CRT' in t['path']]
crt_losses = [t for t in crt_trades if t['outcome'] == 'SL']
crt_wins = [t for t in crt_trades if t['outcome'] == 'TP']

if crt_losses:
    print(f'\n{len(crt_losses)} CRT losses:')
    for t in crt_losses:
        aligned = (t['direction']=='LONG' and t['htf_dir']=='BULL') or \
                  (t['direction']=='SHORT' and t['htf_dir']=='BEAR')
        print(f'\n  ❌ Bar {t["bar_idx"]} {t["time"][11:16]} {t["direction"]} @ {t["entry"]:.2f}')
        print(f'     CRT Range: [{t["crt_range_lo"]:.1f} - {t["crt_range_hi"]:.1f}] ({t["crt_range_hi"]-t["crt_range_lo"]:.1f}pts)')
        print(f'     Sweep type: {t["crt_sweep"]} | Direction from CRT: {t["crt_dir"]}')
        print(f'     HTF: {t["htf_dir"]} slope={t["htf_slope"]:.3f} | Aligned with HTF: {aligned}')
        print(f'     Risk: {t["risk"]:.1f}pts | SL hit after {t["bars_held"]} bars')
        print(f'     MFE: {t["mfe_r"]:.2f}R (price did go {t["mfe_r"]:.1f}R in direction)')
        print(f'     MAE: {t["mae_r"]:.2f}R (price went {t["mae_r"]:.1f}R against)')
        
        # Root cause classification
        causes = []
        if not aligned:
            causes.append('AGAINST HTF — CRT direction contradicts 4H trend')
        if t['risk'] > 8:
            causes.append(f'WIDE STOP — {t["risk"]:.1f}pts risk (SL too far)')
        if t['mfe_r'] < 0.5:
            causes.append(f'WEAK ENTRY — MFE only {t["mfe_r"]:.1f}R (barely moved in favor)')
        if t['mfe_r'] > 1.5 and t['outcome'] == 'SL':
            causes.append(f'GAVE BACK — MFE {t["mfe_r"]:.1f}R but hit SL (no trailing/management)')
        if t['zone_count'] == 0:
            causes.append('NO ZONE CONFLUENCE — entry in open space')
        if t['crt_range_hi'] - t['crt_range_lo'] < 3:
            causes.append(f'TINY CRT RANGE — {t["crt_range_hi"]-t["crt_range_lo"]:.1f}pts (noise)')
        
        if causes:
            print(f'     ROOT CAUSES:')
            for c in causes:
                print(f'       • {c}')
        else:
            print(f'     ROOT CAUSES: unclear — market randomness')
else:
    print('\nNo CRT losses.')

if crt_wins:
    print(f'\n{len(crt_wins)} CRT wins:')
    for t in crt_wins:
        aligned = (t['direction']=='LONG' and t['htf_dir']=='BULL') or \
                  (t['direction']=='SHORT' and t['htf_dir']=='BEAR')
        print(f'  ✅ Bar {t["bar_idx"]} {t["time"][11:16]} {t["direction"]} @ {t["entry"]:.2f} '
              f'RR={t["rr"]:.2f} HTF_aligned={aligned} sweep={t["crt_sweep"]} '
              f'zones={t["zone_count"]} MFE={t["mfe_r"]:.1f}R')

# ═══════════════════════════════════════════════════════════════════════
#  BASELINE WIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════
print(f'\n{"="*120}')
print('BASELINE WIN ANALYSIS — WHY DID THEY WORK?')
print(f'{"="*120}')

base_trades = [t for t in trades if 'CRT' not in t['path'] and 'APA' not in t['path']]
base_wins = [t for t in base_trades if t['outcome'] == 'TP']

for t in base_wins:
    aligned = (t['direction']=='LONG' and t['htf_dir']=='BULL') or \
              (t['direction']=='SHORT' and t['htf_dir']=='BEAR')
    print(f'  ✅ Bar {t["bar_idx"]:3d} {t["time"][11:16]} {t["direction"]:>5s} @ {t["entry"]:.2f} '
          f'RR={t["rr"]:.2f} Risk={t["risk"]:.1f}pts HTF={t["htf_dir"]} aligned={aligned} '
          f'zones={t["zone_count"]}({t["zone_weight_sum"]:.2f}) '
          f'path={t["path"]} MFE={t["mfe_r"]:.1f}R')

base_losses = [t for t in base_trades if t['outcome'] == 'SL']
if base_losses:
    print(f'\n{len(base_losses)} baseline losses:')
    for t in base_losses:
        print(f'  ❌ Bar {t["bar_idx"]:3d} {t["direction"]} @ {t["entry"]:.2f} RR={t["rr"]:.2f} '
              f'path={t["path"]} HTF={t["htf_dir"]}')

# ═══════════════════════════════════════════════════════════════════════
#  KEY DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════
print(f'\n{"="*120}')
print('KEY DIAGNOSTICS')
print(f'{"="*120}')

# 1. HTF alignment rate
all_aligned = sum(1 for t in trades if (t['direction']=='LONG' and t['htf_dir']=='BULL') or
                  (t['direction']=='SHORT' and t['htf_dir']=='BEAR')
                 ) if trades else 0
print(f'\n1. HTF ALIGNMENT: {all_aligned}/{len(trades)} trades aligned ({all_aligned/len(trades)*100:.0f}%)')

crt_aligned = sum(1 for t in crt_trades if (t['direction']=='LONG' and t['htf_dir']=='BULL') or
                  (t['direction']=='SHORT' and t['htf_dir']=='BEAR'))
if crt_trades:
    print(f'   CRT aligned: {crt_aligned}/{len(crt_trades)} ({crt_aligned/len(crt_trades)*100:.0f}%)')

# 2. Risk sizing
crt_risks = [t['risk'] for t in crt_trades]
base_risks = [t['risk'] for t in base_trades]
if crt_risks:
    print(f'\n2. RISK SIZING: CRT avg={np.mean(crt_risks):.1f}pts range=[{min(crt_risks):.1f}-{max(crt_risks):.1f}]')
if base_risks:
    print(f'   Baseline avg={np.mean(base_risks):.1f}pts range=[{min(base_risks):.1f}-{max(base_risks):.1f}]')

# 3. Zone confluence
crt_zone = [t['zone_count'] for t in crt_trades]
base_zone = [t['zone_count'] for t in base_trades]
if crt_zone:
    print(f'\n3. ZONE CONFLUENCE: CRT avg={np.mean(crt_zone):.1f} zones nearby')
if base_zone:
    print(f'   Baseline avg={np.mean(base_zone):.1f} zones nearby')

# 4. RR quality
crt_rrs = [t['rr'] for t in crt_trades]
base_rrs = [t['rr'] for t in base_trades]
if crt_rrs:
    print(f'\n4. RR QUALITY: CRT avg={np.mean(crt_rrs):.2f} min={min(crt_rrs):.2f}')
if base_rrs:
    print(f'   Baseline avg={np.mean(base_rrs):.2f} min={min(base_rrs):.2f}')

# 5. Giveback pattern
givebacks = [t for t in crt_trades if t['mfe_r'] > 1.0 and t['outcome'] == 'SL']
if givebacks:
    print(f'\n5. GIVEBACK PATTERN: {len(givebacks)} CRT trades had MFE>1R but hit SL')
    for t in givebacks:
        print(f'   Bar {t["bar_idx"]}: MFE={t["mfe_r"]:.1f}R → SL ({t["bars_held"]} bars held)')

# 6. CRT range size correlation
print(f'\n6. CRT RANGE SIZE vs OUTCOME:')
for t in crt_trades:
    rng = t['crt_range_hi'] - t['crt_range_lo']
    print(f'   Bar {t["bar_idx"]:3d} range={rng:.1f}pts entry={t["entry"]:.2f} → {t["outcome"]} '
          f'(risk={t["risk"]:.1f}pts RR={t["rr"]:.2f})')

print(f'\nTotal time: {time.time()-t0:.1f}s')
