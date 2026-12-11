"""A/V Sweep Rejection Funnel Audit — trace every step."""
import warnings; warnings.filterwarnings('ignore')
import sys, time; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, '.')
import pandas as pd, numpy as np

t0 = time.time()
TARGET_DAY = '2025-12-11'

from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
start_dt = pd.Timestamp(TARGET_DAY) - pd.Timedelta(days=3)
end_dt   = pd.Timestamp(TARGET_DAY) + pd.Timedelta(days=1)

df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
if df['datetime'].dt.tz is not None: df['datetime'] = df['datetime'].dt.tz_localize(None)
df = df[(df['datetime'] >= start_dt) & (df['datetime'] < end_dt)].copy().reset_index(drop=True)

df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
if df_4h['datetime'].dt.tz is not None: df_4h['datetime'] = df_4h['datetime'].dt.tz_localize(None)
df_4h = df_4h[(df_4h['datetime'] >= start_dt - pd.Timedelta(days=10)) & (df_4h['datetime'] < end_dt)].copy().reset_index(drop=True)

from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
from trading_engine.mtf import MultiTimeframeEngine
from trading_engine.backtest import _compute_htf_slope
from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry

df = build_perception(df)
df = build_regime(df)
mtf = MultiTimeframeEngine()
tf_p = mtf.preprocess({"4H": df_4h, "1H": df_4h, "15M": df, "5M": pd.DataFrame()})
df = mtf.align_to_primary(df, tf_p)
hs = _compute_htf_slope(df, df_4h)
reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df = build_enhancement(df, df_4h, None, hs, registry=reg)

print(f'Pipeline ready: {time.time()-t0:.1f}s')

# Import the detection functions
from trading_engine.av_sweep import (
    _find_av_levels, _detect_sweep, _find_new_opposite_av,
    _check_retest, _compute_entry_sl_tp
)

target_date = pd.Timestamp(TARGET_DAY).date()
day_mask = df['datetime'].dt.date == target_date
day_idxs = df.index[day_mask].tolist()
session_idxs = [i for i in day_idxs if 6 <= df['datetime'].iloc[i].hour < 20]

print(f'Session bars: {len(session_idxs)}')
print(f'A/V levels in registry: {sum(1 for l in reg.levels.values() if l.level_type.value in ("A","V") and not l.invalidated)}')

# ═══════════════════════════════════════════════════════════════════════════
# TRACE THE FULL FUNNEL
# ═══════════════════════════════════════════════════════════════════════════

funnel = {
    "total_bars": len(session_idxs),
    "av_levels_found": 0,
    "sweeps_detected": 0,
    "sweep_details": [],
    "new_av_formed": 0,
    "new_av_details": [],
    "retests": 0,
    "retest_details": [],
    "valid_entries": 0,
    "entry_details": [],
    "blocked_by_rr": 0,
    "blocked_by_zone_hot": 0,
}

for bar_idx in session_idxs:
    atr = float(df['atr'].iloc[bar_idx]) if 'atr' in df.columns else 5.0
    
    # Step 1: Find A/V levels
    av_levels = _find_av_levels(reg, bar_idx)
    funnel["av_levels_found"] += len(av_levels)
    
    for lid, level_price, zone_top, level_type in av_levels:
        direction = "LONG" if level_type == "A" else "SHORT"
        
        # Step 2: Detect sweep
        sweep = _detect_sweep(df, bar_idx, level_price, direction, atr)
        if sweep is None:
            continue
        
        funnel["sweeps_detected"] += 1
        funnel["sweep_details"].append({
            "bar": bar_idx, "direction": direction,
            "level_type": level_type, "level_price": level_price,
            "sweep_price": sweep["sweep_price"],
            "sweep_depth_atr": sweep["sweep_depth_atr"],
            "rejection_quality": sweep["rejection_quality"],
        })
        
        # Step 3: Find new opposite A/V
        new_av = _find_new_opposite_av(df, bar_idx, direction, atr)
        if new_av is None:
            print(f'  NO NEW AV after sweep @ bar {bar_idx} {direction} @{level_price:.2f}')
            continue
        
        funnel["new_av_formed"] += 1
        funnel["new_av_details"].append({
            "bar": bar_idx, "direction": direction,
            "new_level": new_av["new_level"],
            "new_level_type": new_av["new_level_type"],
            "new_level_bar": new_av["new_level_bar"],
            "age": bar_idx - new_av["new_level_bar"],
        })
        
        # Step 4: Check retest
        if bar_idx <= new_av["new_level_bar"]:
            # New level just formed, not yet retested
            continue
        
        retested = _check_retest(df, bar_idx, new_av["new_level"],
                                 new_av["zone_top"], new_av["zone_bot"],
                                 direction, atr)
        
        if not retested:
            # Check how close price got to the zone
            lo = float(df["low"].iloc[bar_idx])
            hi = float(df["high"].iloc[bar_idx])
            cl = float(df["close"].iloc[bar_idx])
            if direction == "LONG":
                dist = lo - new_av["zone_top"]
                if dist < atr:
                    print(f'  NEAR RETEST @ bar {bar_idx}: price low={lo:.2f} zone_top={new_av["zone_top"]:.2f} dist={dist:.2f}')
            else:
                dist = new_av["zone_bot"] - hi
                if dist < atr:
                    print(f'  NEAR RETEST @ bar {bar_idx}: price high={hi:.2f} zone_bot={new_av["zone_bot"]:.2f} dist={dist:.2f}')
            continue
        
        funnel["retests"] += 1
        funnel["retest_details"].append({
            "bar": bar_idx, "direction": direction,
            "new_level": new_av["new_level"],
        })
        
        # Step 5: Compute entry
        entry_info = _compute_entry_sl_tp(
            df, bar_idx, direction, new_av["new_level"],
            new_av["zone_top"], new_av["zone_bot"],
            atr, reg
        )
        
        if entry_info is None:
            funnel["blocked_by_rr"] += 1
            print(f'  BLOCKED BY RR @ bar {bar_idx}: {direction} new_level={new_av["new_level"]:.2f}')
            continue
        
        funnel["valid_entries"] += 1
        funnel["entry_details"].append({
            "bar": bar_idx, "direction": direction,
            "entry": entry_info["entry_price"],
            "sl": entry_info["sl"],
            "tp": entry_info["tp"],
            "rr": entry_info["rr"],
        })
        
        print(f'  ENTRY @ bar {bar_idx}: {direction} @ {entry_info["entry_price"]:.2f} SL={entry_info["sl"]:.2f} TP={entry_info["tp"]:.2f} RR={entry_info["rr"]:.2f}')

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print(f'\n{"="*80}')
print(f'A/V SWEEP REJECTION FUNNEL — {TARGET_DAY}')
print(f'{"="*80}')
print(f'  Total session bars:          {funnel["total_bars"]}')
print(f'  A/V levels found:            {funnel["av_levels_found"]}')
print(f'  Sweeps detected:             {funnel["sweeps_detected"]}')
print(f'  New opposite A/V formed:     {funnel["new_av_formed"]}')
print(f'  Retests:                     {funnel["retests"]}')
print(f'  Valid entries (RR >= 0.8):   {funnel["valid_entries"]}')
print(f'  Blocked by RR:               {funnel["blocked_by_rr"]}')

# Drop-off analysis
if funnel["av_levels_found"] > 0:
    print(f'\n  DROP-OFF ANALYSIS:')
    print(f'    Levels → Sweeps:     {funnel["sweeps_detected"]}/{funnel["av_levels_found"]} ({funnel["sweeps_detected"]/funnel["av_levels_found"]*100:.0f}%)')
if funnel["sweeps_detected"] > 0:
    print(f'    Sweeps → New AV:     {funnel["new_av_formed"]}/{funnel["sweeps_detected"]} ({funnel["new_av_formed"]/funnel["sweeps_detected"]*100:.0f}%)')
if funnel["new_av_formed"] > 0:
    print(f'    New AV → Retests:    {funnel["retests"]}/{funnel["new_av_formed"]} ({funnel["retests"]/funnel["new_av_formed"]*100:.0f}%)')
if funnel["retests"] > 0:
    print(f'    Retests → Entries:   {funnel["valid_entries"]}/{funnel["retests"]} ({funnel["valid_entries"]/funnel["retests"]*100:.0f}%)')

# Sweep details
if funnel["sweep_details"]:
    print(f'\n  SWEEP DETAILS:')
    depths = [s["sweep_depth_atr"] for s in funnel["sweep_details"]]
    rejections = [s["rejection_quality"] for s in funnel["sweep_details"]]
    print(f'    Avg sweep depth: {np.mean(depths):.2f} ATR (min={min(depths):.2f}, max={max(depths):.2f})')
    print(f'    Avg rejection quality: {np.mean(rejections):.2f} (min={min(rejections):.2f}, max={max(rejections):.2f})')

# New AV details
if funnel["new_av_details"]:
    print(f'\n  NEW AV DETAILS:')
    ages = [a["age"] for a in funnel["new_av_details"]]
    print(f'    Avg age at formation: {np.mean(ages):.1f} bars (min={min(ages)}, max={max(ages)})')
    for a in funnel["new_av_details"][:5]:
        print(f'    Bar {a["bar"]}: {a["direction"]} new={a["new_level_type"]}@{a["new_level"]:.2f} (age={a["age"]})')

# Entry details
if funnel["entry_details"]:
    print(f'\n  ENTRY DETAILS:')
    for e in funnel["entry_details"]:
        print(f'    Bar {e["bar"]}: {e["direction"]} @ {e["entry"]:.2f} SL={e["sl"]:.2f} TP={e["tp"]:.2f} RR={e["rr"]:.2f}')

print(f'\nTotal time: {time.time()-t0:.1f}s')
