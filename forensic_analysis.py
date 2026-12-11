"""Deep forensic analysis of CRT losses + APA zero-fire investigation."""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd, numpy as np

from trading_engine.backtest import prepare_data
from trading_engine.opportunity import select_daily_trade, _crt_sniper_trade
from trading_engine.state_memory import MarketMemory
from trading_engine.apa import update_apa as _update_apa

TARGET = '2026-05-22'
CTX_START = '2026-05-19'

print(f'=== FORENSIC ANALYSIS: {TARGET} ===\n')

df, htf_slope = prepare_data(CTX_START, '2026-05-22')
df['datetime'] = pd.to_datetime(df['datetime'], utc=True)

# ── PART 1: APA ZERO-FIRE INVESTIGATION ────────────────────────────────
print('=' * 70)
print('PART 1: WHY DID APA FIRE ZERO TIMES?')
print('=' * 70)

if 'apa_state' in df.columns:
    apa_states = df['apa_state'].value_counts().to_dict()
    print(f'APA column exists. States: {apa_states}')
else:
    print('APA state column NOT found in DataFrame.')

# Check if APA module is enabled and what _update_apa produces
from trading_engine import apa as apa_mod
print(f'APA module enabled: {getattr(apa_mod, "APA_ENABLED", "unknown")}')

# Manually run _update_apa on each bar of the target day
target_date = pd.Timestamp(TARGET, tz='UTC').date()
day_mask = df['datetime'].dt.date == target_date
day_idxs = df.index[day_mask].tolist()
session_idxs = [i for i in day_idxs if 6 <= df['datetime'].iloc[i].hour < 20]

apa_candidates_total = 0
apa_states_found = set()
for i in session_idxs:
    try:
        mem = MarketMemory()
        mem.advance(df, i)
        htf_val = float(htf_slope.iloc[i])
        candidates = _update_apa(df, i, htf_val, mem)
        if candidates:
            for c in candidates:
                apa_states_found.add(str(c.get('state', '?')))
                apa_candidates_total += 1
    except Exception as e:
        pass

print(f'APA candidates generated across session: {apa_candidates_total}')
print(f'APA states observed: {apa_states_found}')

# Check what _update_apa needs
print(f'\nChecking APA prerequisites:')
for col in ['apa_state', 'apa_bos_count', 'apa_direction', 'apa_htf_context']:
    if col in df.columns:
        vals = df[col].iloc[session_idxs]
        non_null = vals.notna().sum()
        print(f'  {col}: {non_null}/{len(session_idxs)} non-null')
    else:
        print(f'  {col}: MISSING from DataFrame')

# Check what update_apa returns for the last session bar
print('\nManual _update_apa call on last session bar:')
mem = MarketMemory()
last_i = session_idxs[-1]
mem.advance(df, last_i)
htf_val = float(htf_slope.iloc[last_i])
try:
    candidates = _update_apa(df, last_i, htf_val, mem)
    print(f'  Candidates returned: {len(candidates) if candidates else 0}')
    if candidates:
        for i_c, c in enumerate(candidates[:3]):
            print(f'  Candidate {i_c}: state={c.get("state")} direction={c.get("direction")} invalidated={c.get("invalidated")} expired={c.get("expired")}')
    else:
        print('  No candidates. Checking why...')
        # Check if APA even generates candidates
        print(f'  df columns with apa: {[c for c in df.columns if "apa" in c.lower()]}')
except Exception as e:
    print(f'  _update_apa FAILED: {e}')

# ── PART 2: CRT LOSS FORENSICS ─────────────────────────────────────────
print('\n' + '=' * 70)
print('PART 2: CRT LOSS FORENSICS')
print('=' * 70)

# Re-run the backtest and capture all CRT trades with full diagnostics
all_idxs = [i for i in range(len(df)) if i >= 60]
day_records = []
for i in all_idxs:
    dt_val = df['datetime'].iloc[i]
    day_records.append(dict(
        bar_idx=i, bar_time=dt_val,
        main_regime=str(df['main_regime'].iloc[i]),
        sub_classifier=str(df['sub_classifier'].iloc[i]),
        regime_score=float(df['regime_score'].iloc[i]),
        session_label=str(df.get('session_label', pd.Series(['default']*len(df))).iloc[i]),
    ))

# Simulate every cycle and capture CRT trades
mem = MarketMemory()
crt_losses = []
crt_wins = []

for cycle_idx, bar_idx in enumerate(session_idxs):
    htf_val = float(htf_slope.iloc[bar_idx])
    
    # Get the CRT trade directly
    trade = _crt_sniper_trade(df, bar_idx, htf_val, 
                               str(df['main_regime'].iloc[bar_idx]),
                               str(df['sub_classifier'].iloc[bar_idx]),
                               mem)
    if trade is None:
        continue
    
    d = trade['direction']
    entry = trade['entry_price']
    sl = trade['stop_loss']
    tp = trade['take_profit']
    rr = trade.get('structural_rr', 0)
    
    # Simulate outcome
    outcome = 'OPEN'
    exit_price = None
    bars_held = 0
    mfe = 0.0
    mae = 0.0
    
    for j in range(bar_idx + 1, len(df)):
        bars_held += 1
        bh = df['high'].iloc[j]
        bl = df['low'].iloc[j]
        
        if d == 'LONG':
            fav = bh - entry
            adv = entry - bl
            if bl <= sl:
                outcome, exit_price = 'SL', sl; break
            if bh >= tp:
                outcome, exit_price = 'TP', tp; break
        else:
            fav = entry - bl
            adv = bh - entry
            if bh >= sl:
                outcome, exit_price = 'SL', sl; break
            if bl <= tp:
                outcome, exit_price = 'TP', tp; break
        
        mfe = max(mfe, fav)
        mae = max(mae, adv)
    
    if outcome == 'OPEN':
        exit_price = df['close'].iloc[-1]
        outcome = 'EOD'
    
    pnl = (exit_price - entry) if d == 'LONG' else (entry - exit_price)
    
    # Get CRT diagnostic columns
    crt_range_lo = float(df['crt_range_lo'].iloc[bar_idx]) if 'crt_range_lo' in df.columns else None
    crt_range_hi = float(df['crt_range_hi'].iloc[bar_idx]) if 'crt_range_hi' in df.columns else None
    crt_sweep_extreme = float(df['crt_sweep_extreme'].iloc[bar_idx]) if 'crt_sweep_extreme' in df.columns else None
    crt_opp_boundary = float(df['crt_opp_boundary'].iloc[bar_idx]) if 'crt_opp_boundary' in df.columns else None
    crt_entry_level = float(df['crt_entry_level'].iloc[bar_idx]) if 'crt_entry_level' in df.columns else None
    crt_external_pool = float(df['crt_external_pool'].iloc[bar_idx]) if 'crt_external_pool' in df.columns else None
    crt_key_level_type = str(df['crt_key_level_type'].iloc[bar_idx]) if 'crt_key_level_type' in df.columns else ''
    crt_confluence = str(df['crt_confluence'].iloc[bar_idx]) if 'crt_confluence' in df.columns else ''
    crt_score = float(df['crt_score'].iloc[bar_idx]) if 'crt_score' in df.columns else 0
    
    # ATR at the bar
    atr = float(df['atr'].iloc[bar_idx]) if 'atr' in df.columns else 1.0
    close = float(df['close'].iloc[bar_idx])
    
    # Range geometry
    range_size = (crt_range_hi - crt_range_lo) if crt_range_hi and crt_range_lo else None
    sl_dist = abs(entry - sl)
    tp_dist = abs(tp - entry)
    
    record = dict(
        bar_idx=bar_idx,
        bar_time=df['datetime'].iloc[bar_idx],
        direction=d, entry=entry, sl=sl, tp=tp, 
        outcome=outcome, pnl=pnl, rr=rr,
        mfe=mfe, mae=mae, bars_held=bars_held,
        crt_range_lo=crt_range_lo, crt_range_hi=crt_range_hi,
        crt_sweep_extreme=crt_sweep_extreme, crt_opp_boundary=crt_opp_boundary,
        crt_entry_level=crt_entry_level, crt_external_pool=crt_external_pool,
        crt_key_level_type=crt_key_level_type, crt_confluence=crt_confluence,
        crt_score=crt_score, atr=atr, close=close,
        range_size=range_size, sl_dist=sl_dist, tp_dist=tp_dist,
    )
    
    if outcome == 'SL':
        crt_losses.append(record)
    else:
        crt_wins.append(record)

print(f'\nTotal CRT trades: {len(crt_wins) + len(crt_losses)}')
print(f'Wins: {len(crt_wins)}  Losses: {len(crt_losses)}')
if crt_losses:
    print(f'Loss Rate: {len(crt_losses)/(len(crt_wins)+len(crt_losses))*100:.1f}%')
    print(f'Total CRT PnL: {sum(r["pnl"] for r in crt_wins) + sum(r["pnl"] for r in crt_losses):+.2f}')

print('\n--- CRT WINS ---')
for i, r in enumerate(crt_wins):
    print(f'  W{i+1}. {r["direction"]} @ {r["entry"]:.2f} -> {r["outcome"]} PnL={r["pnl"]:+.2f} R={r["rr"]:+.2f} '
          f'SL_dist={r["sl_dist"]:.2f} TP_dist={r["tp_dist"]:.2f} ATR={r["atr"]:.2f} '
          f'range=[{r["crt_range_lo"]:.2f}-{r["crt_range_hi"]:.2f}] key={r["crt_key_level_type"]} conf={r["crt_confluence"]} '
          f'score={r["crt_score"]:.3f}')

print('\n--- CRT LOSSES (DEEP FORENSICS) ---')
for i, r in enumerate(crt_losses):
    print(f'\n  L{i+1}. {r["direction"]} @ {r["entry"]:.2f} -> SL | PnL={r["pnl"]:+.2f}')
    print(f'       Time: {r["bar_time"]}')
    print(f'       SL={r["sl"]:.2f} TP={r["tp"]:.2f} | SL_dist={r["sl_dist"]:.2f} TP_dist={r["tp_dist"]:.2f} | ATR={r["atr"]:.2f}')
    print(f'       R:R = {r["rr"]:.2f} | MFE={r["mfe"]:.2f} MAE={r["mae"]:.2f}')
    print(f'       CRT range: [{r["crt_range_lo"]:.2f} - {r["crt_range_hi"]:.2f}] size={r["range_size"]:.2f}')
    print(f'       Sweep extreme: {r["crt_sweep_extreme"]:.2f}')
    print(f'       Entry level (wick): {r["crt_entry_level"]:.2f}')
    print(f'       Opp boundary: {r["crt_opp_boundary"]:.2f}')
    print(f'       External pool: {r["crt_external_pool"]:.2f}')
    print(f'       Key level: {r["crt_key_level_type"]}')
    print(f'       Confluence: {r["crt_confluence"]}')
    
    # Forensic classification
    reasons = []
    
    # 1. Was direction wrong?
    post_bar = r['bar_idx'] + r['bars_held']
    if post_bar < len(df):
        future_close = df['close'].iloc[min(post_bar, len(df)-1)]
        if r['direction'] == 'SHORT' and future_close > r['entry']:
            reasons.append('DIRECTION WRONG: price went up after entry')
        elif r['direction'] == 'LONG' and future_close < r['entry']:
            reasons.append('DIRECTION WRONG: price went down after entry')
    
    # 2. Was SL too tight?
    if r['sl_dist'] < 0.5 * r['atr']:
        reasons.append(f'SL TOO TIGHT: {r["sl_dist"]:.2f} < 0.5 ATR ({r["atr"]:.2f})')
    
    # 3. Was TP too ambitious?
    if r['tp_dist'] > 3.0 * r['atr']:
        reasons.append(f'TP TOO FAR: {r["tp_dist"]:.2f} > 3.0 ATR')
    
    # 4. Was MFE sufficient to have been profitable at a closer TP?
    if r['mfe'] > r['sl_dist']:
        reasons.append(f'MFE EXCEEDED SL DIST: MFE={r["mfe"]:.2f} > SL_dist={r["sl_dist"]:.2f} — trade was profitable before reversal')
    
    # 5. Was the range too small?
    if r['range_size'] and r['range_size'] < 0.8 * r['atr']:
        reasons.append(f'RANGE TOO SMALL: {r["range_size"]:.2f} < 0.8 ATR')
    
    # 6. Entry at wrong side of range?
    if r['crt_range_lo'] and r['crt_range_hi']:
        mid = (r['crt_range_lo'] + r['crt_range_hi']) / 2
        if r['direction'] == 'SHORT' and r['entry'] < mid:
            reasons.append(f'ENTRY BELOW RANGE MID: SHORT at {r["entry"]:.2f}, mid={mid:.2f}')
        elif r['direction'] == 'LONG' and r['entry'] > mid:
            reasons.append(f'ENTRY ABOVE RANGE MID: LONG at {r["entry"]:.2f}, mid={mid:.2f}')
    
    # 7. Key level quality
    if not r['crt_key_level_type'] or r['crt_key_level_type'] == 'None':
        reasons.append('NO KEY LEVEL — CRT in open space (playbook says skip)')
    
    # 8. Low CRT score
    if r['crt_score'] < 0.3:
        reasons.append(f'LOW CRT SCORE: {r["crt_score"]:.3f}')
    
    if not reasons:
        reasons.append('GENUINE LOSS — stop was in correct structural location, market just went the other way')
    
    print(f'       FORENSIC REASONS:')
    for reason in reasons:
        print(f'         • {reason}')

# ── PART 3: SUMMARY ────────────────────────────────────────────────────
print('\n' + '=' * 70)
print('PART 3: FORENSIC SUMMARY')
print('=' * 70)

# Aggregate loss patterns
sl_tight_count = sum(1 for r in crt_losses if r['sl_dist'] < 0.5 * r['atr'])
tp_far_count = sum(1 for r in crt_losses if r['tp_dist'] > 3.0 * r['atr'])
mfe_exceeded = sum(1 for r in crt_losses if r['mfe'] > r['sl_dist'])
no_key_level = sum(1 for r in crt_losses if not r['crt_key_level_type'] or r['crt_key_level_type'] == 'None')
low_score = sum(1 for r in crt_losses if r['crt_score'] < 0.3)

print(f'Loss count: {len(crt_losses)}')
print(f'  SL too tight (<0.5 ATR): {sl_tight_count}')
print(f'  TP too far (>3.0 ATR): {tp_far_count}')
print(f'  MFE exceeded SL (profitable before reversal): {mfe_exceeded}')
print(f'  No key level: {no_key_level}')
print(f'  Low CRT score (<0.3): {low_score}')

if crt_losses:
    avg_sl_dist = np.mean([r['sl_dist'] for r in crt_losses])
    avg_tp_dist = np.mean([r['tp_dist'] for r in crt_losses])
    avg_rr = np.mean([r['rr'] for r in crt_losses])
    print(f'\n  Avg SL distance: {avg_sl_dist:.2f} ({avg_sl_dist/np.mean([r["atr"] for r in crt_losses]):.2f} ATR)')
    print(f'  Avg TP distance: {avg_tp_dist:.2f} ({avg_tp_dist/np.mean([r["atr"] for r in crt_losses]):.2f} ATR)')
    print(f'  Avg R:R: {avg_rr:.2f}')
    print(f'  Avg MFE: {np.mean([r["mfe"] for r in crt_losses]):.2f}')
    print(f'  Avg MAE: {np.mean([r["mae"] for r in crt_losses]):.2f}')
