"""Deep audit of CRT losses — trace every piece of evidence against spec logic."""
import sys; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, '.')
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np

from trading_engine.config import DATA_FILE_15MIN, DATA_FILE_4H
from trading_engine.perception import build_perception
from trading_engine.regime import build_regime
from trading_engine.backtest import _compute_htf_slope
from trading_engine.enhancement import build_enhancement
from trading_engine.key_level_registry import KeyLevelRegistry
from trading_engine.mtf import MultiTimeframeEngine
from trading_engine.apa import update_apa

df = pd.read_csv(DATA_FILE_15MIN, parse_dates=['datetime'])
df = df[(df['datetime'] >= '2026-05-10') & (df['datetime'] < '2026-05-14')].copy().reset_index(drop=True)
df_4h = pd.read_csv(DATA_FILE_4H, parse_dates=['datetime'])
df_4h = df_4h[(df_4h['datetime'] >= '2026-05-10') & (df_4h['datetime'] < '2026-05-14')].copy().reset_index(drop=True)
df = build_perception(df)
df = build_regime(df)
mtf = MultiTimeframeEngine()
tf_p = mtf.preprocess({'4H': df_4h, '1H': df_4h, '15M': df, '5M': pd.DataFrame()})
df = mtf.align_to_primary(df, tf_p)
htf_slope = _compute_htf_slope(df, df_4h)
reg = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df = build_enhancement(df, df_4h, None, htf_slope, registry=reg)

# ═══════════════════════════════════════════════════════════════════════
# CRT LOSS 1: Bar 357 LONG @ 4700.06 — SL hit
# ═══════════════════════════════════════════════════════════════════════
print("=" * 120)
print("CRT LOSS 1: Bar 357 LONG @ 4700.06 — SL=4695.98 TP=4713.42")
print("=" * 120)

# Trace the CRT event from creation to entry
# Find when the CRT event was created (crt_active first became True)
crt_active_bars = df.index[df['crt_active'] == True].tolist()
print(f"\nCRT active bars: {crt_active_bars}")

# Find the CRT event that leads to bar 357
# CRT events have crt_dir=1 (LONG) — find when it started
long_crt_bars = [b for b in crt_active_bars if df['crt_dir'].iloc[b] > 0]
print(f"CRT LONG active bars: {long_crt_bars}")

# Trace the CRT event from first appearance
if long_crt_bars:
    first_bar = long_crt_bars[0]
    print(f"\nCRT LONG event first appears at bar {first_bar}:")
    r = df.iloc[first_bar]
    print(f"  Time: {r['datetime']}")
    print(f"  Close: {r['close']:.2f}")
    print(f"  CRT state: {r.get('crt_state', '?')}")
    print(f"  CRT sweep_type: {r.get('crt_sweep_type', '?')}")
    print(f"  CRT range: [{r.get('crt_range_lo', 0):.2f} - {r.get('crt_range_hi', 0):.2f}]")
    print(f"  CRT sweep_extreme: {r.get('crt_sweep_extreme', 0):.2f}")
    print(f"  CRT entry_level: {r.get('crt_entry_level', 0):.2f}")
    print(f"  CRT opp_boundary: {r.get('crt_opp_boundary', 0):.2f}")
    print(f"  CRT key_level_type: {r.get('crt_key_level_type', '?')}")
    print(f"  CRT key_level_fresh: {r.get('crt_key_level_fresh', '?')}")
    print(f"  CRT sniper: {r.get('crt_sniper', False)}")
    print(f"  CRT csd_confirmed: {r.get('crt_csd_confirmed', False)}")
    print(f"  HTF slope: {float(htf_slope.iloc[first_bar]):.4f}")
    print(f"  HTF 4H bull: {bool(df['htf4_bull'].iloc[first_bar])}")
    
    # 15M structure at event creation
    print(f"\n  15M structure at event creation:")
    print(f"    struct_long: {r.get('structure_long', 0):.3f}")
    print(f"    struct_short: {r.get('structure_short', 0):.3f}")
    print(f"    struct_label: {r.get('struct_label', '?')}")
    print(f"    regime: {r.get('main_regime', '?')}")
    print(f"    sub_classifier: {r.get('sub_classifier', '?')}")

# Now trace the CRT event evolution
print(f"\nCRT event evolution:")
for bar in long_crt_bars:
    r = df.iloc[bar]
    htf_s = float(htf_slope.iloc[bar])
    candle = "BULL" if r['close'] > r['open'] else "BEAR"
    print(f"  Bar {bar}: {candle} C={r['close']:.2f} state={r.get('crt_state', '?')} "
          f"htf={htf_s:.3f} struct_L/S={r.get('structure_long', 0):.2f}/{r.get('structure_short', 0):.2f}")

# What the spec says CRT should do
print(f"\n{'=' * 120}")
print("SPEC COMPLIANCE CHECK (Bar 357 LONG):")
print(f"{'=' * 120}")
print("""
CRT Playbook Setup A: CRT AMD Reversal at a Key Level
  Context: HTF CRT range overlaps an A-Level, V-Level, SBR or RBS
  Trigger: Manipulation candle wicks through the level (Turtle Soup) -> CSD confirms
  Entry: On the retrace into the order block/FVG left by the CSD move
  Stop loss: Beyond the manipulation wick, plus buffer
  Target: 50% of CRT range at minimum; full opposite end for full AMD play

Key questions for bar 357 LONG:
""")

r357 = df.iloc[357]
# Check key level overlap
print(f"1. KEY LEVEL OVERLAP?")
print(f"   crt_key_level_type: {r357.get('crt_key_level_type', 'NONE')}")
print(f"   crt_key_level_fresh: {r357.get('crt_key_level_fresh', False)}")

# Check if there's a key level near the entry
entry = 4700.06
near_levels = reg.nearest_levels(entry, direction="LONG", atr=float(df['atr'].iloc[357]))
print(f"   Nearby key levels: {len(near_levels)}")
for lv in near_levels[:3]:
    print(f"     {lv.level_id}: price={lv.price:.2f} type={lv.level_type} quality={lv.quality:.2f}")

# Check manipulation (sweep)
print(f"\n2. MANIPULATION / SWEEP?")
print(f"   crt_sweep_type: {r357.get('crt_sweep_type', 'NONE')}")
print(f"   crt_sweep_extreme: {r357.get('crt_sweep_extreme', 0):.2f}")
print(f"   Did price sweep a level? Check if sweep_extreme is near a key level")

# Check CSD confirmation
print(f"\n3. CSD CONFIRMATION?")
print(f"   crt_csd_confirmed: {r357.get('crt_csd_confirmed', False)}")

# Check range geometry
range_lo = r357.get('crt_range_lo', 0)
range_hi = r357.get('crt_range_hi', 0)
range_mid = (range_lo + range_hi) / 2
print(f"\n4. RANGE GEOMETRY?")
print(f"   CRT range: [{range_lo:.2f} - {range_hi:.2f}] = {range_hi - range_lo:.2f} pts")
print(f"   Entry: {entry:.2f}")
print(f"   Entry vs range: {'INSIDE' if range_lo <= entry <= range_hi else 'OUTSIDE'}")
print(f"   50% target: {range_mid:.2f}")

# Check 15M structure at entry
print(f"\n5. 15M STRUCTURE AT ENTRY?")
print(f"   struct_long: {r357.get('structure_long', 0):.3f}")
print(f"   struct_short: {r357.get('structure_short', 0):.3f}")
print(f"   struct_label: {r357.get('struct_label', '?')}")

# Check behavior scores
from trading_engine.behavior import BehaviorBundle
bb = BehaviorBundle()
beh = bb.score(df, 357)
print(f"\n6. BEHAVIOR SCORES AT ENTRY?")
print(f"   rejection_long: {beh['rejection_long']:.3f} rejection_short: {beh['rejection_short']:.3f}")
print(f"   momentum_long: {beh['momentum_long']:.3f} momentum_short: {beh['momentum_short']:.3f}")
print(f"   expansion_long: {beh['expansion_long']:.3f} expansion_short: {beh['expansion_short']:.3f}")
print(f"   acceptance_long: {beh['acceptance_long']:.3f} acceptance_short: {beh['acceptance_short']:.3f}")
print(f"   candlestick_label: {beh.get('candlestick_label', '?')}")

# Check zone engine
from trading_engine.zone_engine import ZoneEngine
ze = ZoneEngine(reg)
prox = ze.zone_proximity_score(entry, "LONG", float(df['atr'].iloc[357]))
tp_zone = ze.best_target(entry, "LONG", float(df['atr'].iloc[357]))
sl_zone = ze.structural_stop(entry, "LONG", float(df['atr'].iloc[357]))
print(f"\n7. ZONE ENGINE?")
print(f"   Proximity score: {prox:.3f}")
print(f"   Best target from zone: {tp_zone:.2f}" if tp_zone else "   Best target: None")
print(f"   Structural stop from zone: {sl_zone:.2f}" if sl_zone else "   Structural stop: None")

# Check HTF context
print(f"\n8. HTF CONTEXT?")
print(f"   htf_slope: {float(htf_slope.iloc[357]):.4f}")
print(f"   htf4_bull: {bool(df['htf4_bull'].iloc[357])}")
print(f"   4H open: {df['htf4_open'].iloc[357]:.2f}")
print(f"   4H close: {df['htf4_close'].iloc[357]:.2f}")

# ═══════════════════════════════════════════════════════════════════════
# CRT LOSS 2: Bar 358 LONG @ 4700.18 — SL hit
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'=' * 120}")
print("CRT LOSS 2: Bar 358 LONG @ 4700.18 — SL=4695.97 TP=4713.42")
print("=" * 120)

r358 = df.iloc[358]
print(f"\nBar 358 context:")
print(f"  Candle: {'BULL' if r358['close'] > r358['open'] else 'BEAR'} O={r358['open']:.2f} C={r358['close']:.2f}")
print(f"  CRT state: {r358.get('crt_state', '?')}")
print(f"  CRT sweep_type: {r358.get('crt_sweep_type', '?')}")
print(f"  struct_long: {r358.get('structure_long', 0):.3f}")
print(f"  struct_short: {r358.get('structure_short', 0):.3f}")
print(f"  htf_slope: {float(htf_slope.iloc[358]):.4f}")

# Why is bar 358 firing as a DUPLICATE of bar 357?
# Both have entry ~4700, same SL ~4696, same TP ~4713
print(f"\n  DUPLICATE ANALYSIS:")
print(f"  Bar 357 entry: 4700.06, Bar 358 entry: 4700.18")
print(f"  Both fire LONG from the same CRT event")
print(f"  This is a dedup failure — same event fires on consecutive bars")
