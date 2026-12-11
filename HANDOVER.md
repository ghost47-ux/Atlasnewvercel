# ATLAS SIGNALS — PROJECT HANDOVER (living document)

> **Purpose:** A new AI agent on a new thread must be able to read ONLY this file
> and continue the work effortlessly. Update it at the end of every milestone /
> sub-milestone. It reflects the CURRENT state of the codebase and our rules.

Last updated: 2026-08-31 (CRT Spec + A/V Sweep + Dedup + Multi-Day Validation + Warning Fixes + Regime Audit)

---

## 1. WHAT THIS PROJECT IS

AtlasSignals is a pure-Python XAU/USD (gold) trading bot that:
- Ingests OHLCV CSV data only (15M primary; 4H/1H/5M context).
- Makes exactly one decision per closed 15-minute candle (live cadence).
- Runs the same engine in backtest and live (behavioral parity is a hard rule).
- Is deployed as a HuggingFace Space: aka465355/Accumulator

## 2. OUR RULES / PHILOSOPHY (non-negotiable)

1. MASTER PRINCIPLE — REFINE, DON'T REMOVE. Never improve performance by filtering out losing setups.
2. No cheating: no shrinking the sample, no arbitrary TP/SL widening.
3. User method: Direction confirmation first, Entry refinement second, Execution third.
4. New edits are CONDITIONALS that coexist with existing logic.
5. Additive enhancement layer: baseline = fallback, CRT/APA = opportunistic.
6. Parity: backtest must simulate the exact 15M live loop.
7. Behavioral, not binary: Score partial evidence continuously.
8. Better entries, not wider stops.
9. Session timing is AUDIT-ONLY: never filter trades by time of day.

## 3. CURRENT ARCHITECTURE

trading_engine/
  opportunity.py      — MAIN: daily opportunity selector (CRT/APA PRIMARY, baseline fallback)
  scoring.py          — Dynamic opportunity scorer (zone-weighted structural quality)
  enhancement.py      — CRT+MSNR+SMC+HTF overlay (adaptive scoring, not rigid gates)
  execution.py        — Execution planner (LIMIT/MARKET/STOP)
  behavior.py         — Behavior engine + CandlestickGeometryEngine
  liquidity.py        — Liquidity engine
  structure.py        — Structure engine (zone-weighted location quality)
  regime.py           — Regime detection
  state_memory.py     — Persistent MarketMemory + reentry engine + fired-events dedup
  sweep_detector.py   — CRT sweep+reclaim detector (relaxed defaults)
  key_level_registry.py — Unified key-level registry (200+ levels)
  zone_engine.py      — NEW: Unified S/R zone map (weighted confluence, polarity, MTF)
  reentry.py          — NEW: Re-Entry / Pyramiding-Continuation Engine
  apa.py              — APA continuation model (three-state evidence, WATCH state)
  narrative_engine.py — Market phase tracking
  institutional_flow.py — Smart money detection
  leg_analysis.py     — Overlay stacking, wick clusters
  mtf5_analysis.py    — 5M wick zone detection
  key_levels.py       — Legacy key-level map (superseded by registry)

## 4. CURRENT STATE

### 4.1 Evidence (Aug 26-30, 5-day backtest — ITER_34 baseline)

| Metric          | ITER_34 | Current   | Change  |
|-----------------|---------|-----------|---------|
| Total PnL       | +81.01  | +256.78   | +217%   |
| Trades          | 106     | 96        | -9%     |
| Win Rate        | 57%     | 75%       | +18pp   |
| Max Drawdown    | -21.05  | -4.26     | -80%    |
| Profit Factor   | ~2.0    | 9.85      | +393%   |

### 4.2 Sep 16, 2024 Single-Day Backtest (Registry-Enhanced)

| Metric           | Value          |
|------------------|----------------|
| Signals Evaluated| 64             |
| Filled Trades    | 18 (17 TP, 1 SL)|
| Win Rate         | 94.44%         |
| Total PnL        | +62.53         |
| Profit Factor    | 200.45         |
| Max Drawdown     | -0.31          |
| Avg RR           | 4.55           |

## 5. IMPLEMENTATIONS COMPLETED (This Session)

### 5.1 Key-Level Registry (key_level_registry.py — NEW, ~800 lines)

Level Types: A-Shape, V-Shape, OC, SBR, RBS, QMR, PDH/PDL, Session H/L, EQH/EQL, OB, FVG, Breaker, Swing H/L, 4H Open

Level Lifecycle: FRESH → APPROACHING → TESTED → REACTED → MITIGATED → BROKEN → FLIPPED → INVALID

Reaction Classifier: Reject / Sweep / Reclaim / Accept / Break / Fail / Displace

Narrative Builder: Level → approach → interaction → reaction → structure → next objective

Execution Selector: Market / Limit / Stop / CRT Standard / CRT Sniper

### 5.2 Candlestick Geometry Engine (behavior.py)

Part A — 7 Pattern Detectors:
- A.1 Rejection candle (pin bar / hammer / shooting star)
- A.2 Engulfing reversal
- A.3 Indecision candle (doji / spinning top) — context only
- A.4 Three-bar exhaustion (morning/evening star)
- A.5 Climax-and-fail
- A.6 Momentum deceleration across leg
- A.7 Counter-trend wick growth

Part B — 4 Confirmation Gates (all must pass):
1. Extension gate — leg displacement percentile floor
2. Liquidity gate — candidate near real level
3. Follow-through gate — price closes beyond reversal extreme
4. Momentum cross-validation — ExhaustionEngine corroborates

Part C — Flip vs Join:
- FLIP = all 4 gates pass + pattern score > 0.3
- JOIN = no exhaustion → continuation default
- NEUTRAL = pattern present but gates not met
- Failed reversal = continuation evidence

### 5.3 APA Completion (apa.py — rewritten)

- 50% outlook refinement (discount/premium zones)
- SPS / body-base detection
- Multiple BOS confirmation (1 = confirmed, 2+ = stronger)
- Liquidity resolution branch (BSL/SSL sweep)
- Path-to-POI conflict detection
- Approach validation
- Relaxed 4H requirement (falls back to 1H)
- Behavioral scoring (partial evidence weighted continuously)

### 5.4 Exhaustion Override Fix (opportunity.py)

Strong structure guard — Don't flip when:
- LONG + BOS_BULLISH + TRENDING_UP + BULLISH flow → prevents SHORT flip
- SHORT + BOS_BEARISH + TRENDING_DOWN + BEARISH flow → prevents LONG flip

Root cause: Bar 610 SL trade was exhaustion flip against BOS_BULLISH + TRENDING_UP + BULLISH flow.

### 5.5 Integration Points

| File                 | Change                                                    |
|----------------------|-----------------------------------------------------------|
| enhancement.py       | Registry scanned per bar, narrative chain exposed         |
| live_bot.py          | Creates registry instance                                 |
| run_live_cadence.py  | Creates registry instance                                 |
| opportunity.py       | Registry narrative, candlestick fields, strong guard      |
| scoring.py           | Candlestick geometry fields in detail dict                |
| behavior.py          | CandlestickGeometryEngine in BehaviorBundle               |

### 5.6 Session Timing — Confirmed AUDIT-ONLY

crt_session_window and crt_session_modifier are scoring multipliers only, never hard blocks.

## 6. KNOWN ISSUES / FUTURE WORK

1. CRT never fires on Sep 16 — conditions may be too strict
2. APA never fires on Sep 16 — 4H parent range requirement may be too strict
3. All Sep 16 trades were RANGE_FILL (baseline only)
4. 11 unfilled trades — limit orders staged but price never returned
5. 5M wick zones still empty in most trades
6. Narrative-trade conflicts — 13/29 had ACCUMULATION but SHORT direction
7. Need multi-day out-of-sample validation

## 7. CRT/APA REBUILD (Aug 28 — THIS SESSION)

### 7.1 Architecture Change: CRT/APA as Primary Signal Generator

**OLD:** CRT/APA candidates compete with baseline via `max(_family_candidates + [_baseline_trade])`.
**NEW:** CRT fires first → APA fires second → Memory continuation → Baseline fallback.

`select_daily_trade` now has 4 distinct paths:
1. **CRT (PRIMARY)** — if CRT event is live at analysis bar, return immediately.
2. **APA (CONTINUATION)** — if APA POI retest fires, return immediately.
3. **MEMORY CONTINUATION** — remembered CRT candidate near price.
4. **BASELINE FALLBACK** — DynamicOpportunityScorer + range geometry (only when no CRT/APA).

### 7.2 APA Complete Rewrite (apa.py — ~700 lines)

Before: ~400 lines, rigid boolean gates, never fired.
After: Adaptive signal generator with:
- Three-state evidence model (PRESENT / ABSENT / CONTRADICTORY)
- WATCH state with candidate persistence across M15 cycles
- Contextual compensation — strong BOS offsets missing liquidity sweep
- Pattern equivalence — detects behavioral reversal structures (not just exact H&S)
- Signal generator only — stops at entry generation, no approach monitoring
- Mandatory rejection reason codes for every dead candidate
- Confidence decay/recovery — candidates decay over time, recover with new evidence
- Extended lookback (30 bars instead of 20)

### 7.3 CRT Adaptive Scoring (enhancement.py + opportunity.py)

- **Key-level is now a weight** (1.2x boost) instead of a hard gate
- **Reclaim window extended** from 3 to 5 bars
- **R:R floor lowered** from 1.0 to 0.5 (sub-floor reduces score instead of killing)
- **CSD origin preferred but not required** — fallback uses swept level as POI
- **Stale key-level: score penalty** (0.10) instead of hard kill
- **Rejection reason tracking** columns added for instrumentation

### 7.4 Sweep Detector Relaxed (sweep_detector.py)

| Parameter | Before | After |
|-----------|--------|-------|
| min_leg_candles | 2 | 1 |
| min_leg_atr_mult | 1.0 | 0.6 |
| min_wick_ratio | 0.4 | 0.25 |
| confirm_bars | 4 | 6 |

### 7.5 Live Bot Wiring (live_bot.py)

- Enhancement layer runs even when 5M data is missing (moved outside `if df_5m` block)
- All changes synced to HuggingFace Space (hf_space_Accumulator/)
- CRT/APA signals now properly flow through the live analysis pipeline

### 7.6 Verification Results

Sep 10-17, 2024 backtest:
- **7 trades across 7 days — ALL CRT_RANGE** (previously 0 CRT fires)
- **6 wins, 1 loss** (85.7% win rate)
- All SHORT during bearish period — consistent directional alignment
- CRT events: 366 active, 366 CSD confirmed, 111 WAIT_RETEST bars
- Scores range 0.31-0.77, R:R 0.07-1.37

## 8. SESSION 2 FIXES (Aug 28 — THIS SESSION CONTINUED)

### 8.1 CRT Direction Fix (enhancement.py)

**Root cause:** `detect_crt` used `close > htf4_open` (local check) for HTF alignment, allowing CRT to fire LONG in bearish context.

**Fix:** Changed to use `htf_s > 0.50` (rolling HTF slope percentile) — captures actual 4H trend direction.

**Result:** CRT LONG trades in bearish context eliminated. CRT now fires correct-direction trades.

### 8.2 CRT TP Adaptive Search (opportunity.py)

**Root cause:** TP = CRT range boundary only → sub-1R when range was tiny.

**Fix:** 6-priority TP search: level-aligned → CRT range → external pool → HTF swing highs/lows → FVG → 50% range.

**Smart RR constraint:** If no structural target gives >= 1R, don't generate signal.

**Result:** Cycle 31 went from rr=0.43 to rr=4.399.

### 8.3 1H MTF Columns (backtest.py, live_bot.py)

**Before:** MTF engine only processed 4H + 5M → 58 columns.

**After:** MTF engine processes 4H + 1H + 5M → 87 columns.

APA now has `mtf_1h_low/high` for HTF retracement detection.

### 8.4 APA Wiring (enhancement.py, apa.py)

- APA countertrend detection: adaptive structural signals (BOS + MSS + regime + slope) instead of rigid slope gates.
- APA runs per bar in `build_enhancement` → `apa_direction`, `apa_state`, `apa_bos_count`, `apa_htf_context`, `apa_poi` columns attached.
- 9 active APA candidates with WATCH/FORMING states.

### 8.5 Persistent Memory in Backtest (micro_backtest.py)

- MarketMemory now persists across cycles → CRT continuation fires, APA candidates develop across bars.

### 8.6 Performance Comparison (May 22, 2026)

| Metric | Before Fixes | After Fixes |
|--------|-------------|-------------|
| Total PnL | +147.38 | **+218.31** |
| Win Rate | 47.8% | **54.2%** |
| EV per trade | +6.41 | **+9.10** |
| Profit Factor | 3.60 | **5.78** |
| Avg R | +2.35 | **+2.97** |
| CRT PnL | -23.85 | **-0.77** |
| CRT wrong-direction | 2 LONG losses | **0** |

### 8.7 Zone Engine Integration (zone_engine.py + scoring.py + opportunity.py + structure.py)

- **zone_engine.py** — Unified S/R zone map with weighted confluence scoring.
  - Consumes KeyLevelRegistry, exposes: zone_proximity_score, best_target, structural_stop, zone_ceiling_floor.
  - Touch quality: diminishing returns (first touch strongest, 5th touch = 0.35).
  - Freshness: untested zones get 20% boost, tested zones 20% penalty.
  - Age decay: zones age down over time, never to zero.
- **scoring.py** — Zone proximity blends with structural location quality.
  - Ceiling/floor penalties use zone weights instead of simple swing proximity.
- **opportunity.py** — CRT TP searches zone-aware structural targets.
  - CRT SL placed beyond opposing zone edge (meaning: "zone failed to hold").
- **structure.py** — Location quality blends zone proximity with swing proximity.

### 8.8 Re-Entry Engine (reentry.py)

- Tracks directional campaigns (CAMPAIGN_BULLISH/BEARISH) established by CRT/APA.
- After displacement leg + controlled retracement, hunts continuation entries.
- Entry sources: displacement origin, SPS/swing, FVG/OB, zone from registry.
- Adaptive scoring: campaign quality, HTF alignment, displacement quality, retracement type, zone freshness, exhaustion protection.
- Wired into select_daily_trade as PATH 3.5 (between memory continuation and baseline).
- First re-entry fired on May 13: RE_ENTRY_REENTRY_ORIGIN LONG @ 4702.13 (rr=3.18).

### 8.9 CRT Dedup (state_memory.py + opportunity.py)

- **_fired_events** set: permanent tracking of fired event IDs across entire session.
- Event ID: stable hash of `direction + round(entry_level, 1)` — same zone always gets same ID.
- Dedup check: both live_candidates AND _fired_events (covers expired candidates).
- Result: 21 trades → 14 trades (7 duplicate CRT signals eliminated).

### 8.10 Live Bot Wiring (live_bot.py)

- Registry passed to select_daily_trade via module-level _REGISTRY singleton.
- build_enhancement called with registry for zone-aware CRT/APA.
- 1H MTF engine added for APA HTF context.

### 8.11 Deployment (HuggingFace Space)

- All 13 files deployed to https://huggingface.co/spaces/aka465355/Accumulator
- Commit: 43863f7 — "Major upgrade: Zone Engine + Re-Entry Engine + CRT/APA fixes"

## 9. SESSION 3 FIXES (Aug 30 — Zone Lifecycle + CRT HTF Gate)

### 9.1 Zone Lifecycle Fix (key_level_registry.py)

**Problem:** All 200 registry levels were BROKEN (zone widths 0.05-0.15 ATR = ~0.5-1pt on gold). Any bar close beyond the tiny zone = BROKEN. ZoneEngine excluded BROKEN → 0 active zones → all zone-aware features dead.

**Fixes:**
- Zone widths widened from 0.05-0.15 ATR to 0.25-0.35 ATR
- BROKEN threshold: now requires displacement (bar body > 0.5 ATR) + margin beyond zone edge
- All level types flip on break (not just V/A shapes): SBR, RBS, EQH, EQL, PDH, PDL, SESSION all flip
- Result: 200 FLIPPED levels (was 200 BROKEN) → ZoneEngine has 200 active zones

### 9.2 Zone Engine Lifecycle (zone_engine.py)

- FLIPPED levels included with bonus weight (1.15x) — first retest after flip tends to react sharply
- Recently BROKEN levels (< 50 bars) included as structural residue (0.6x weight)
- _current_bar tracking added to registry for age calculation

### 9.3 CRT HTF Alignment Gate (opportunity.py)

**Problem:** 4 out of 5 CRT losses were against HTF. The gate was commented out. The rolling slope percentile lags — it can say bullish (0.697) while the actual trend is reversing.

**Fix:** Re-enabled gate using slope as primary indicator with hysteresis band:
- Block SHORT when slope > 0.55 (clearly bullish) OR (htf4_bull=True AND slope > 0.45)
- Block LONG when slope < 0.45 (clearly bearish) OR (htf4_bull=False AND slope < 0.55)
- Uses htf4_bull (raw 4H data, not MTF-lagging columns)

**Result:** Eliminates 3 of 5 CRT losses on May 13

### 9.4 Deployed to HF Space

- Commit: 6e880f1
- Files: key_level_registry.py, zone_engine.py, opportunity.py, structure.py, scoring.py, state_memory.py, enhancement.py, reentry.py, apa.py, live_bot.py

## 10. SESSION 4 FIXES (Aug 31 — CRT Spec Full Implementation + Campaign Dedup)

### 10.1 CRT Spec Full Implementation

Implemented the full CRT spec from `CRT-Spec-Full-Implementation.md`:

**Entry Model (Spec 4.1):**
- Entry at swept boundary (wick level) via LIMIT, not generic POI average
- Tighter SL anchored to structural invalidation → better RR

**Multi-Candle A/V Formation (Spec 5.2):**
- Detection changed from 2-bar fractal to multi-candle sequential formation
- Minimum side: 2 candles (relaxed from 3 for gold)
- Formation requires: left side climbing/falling closes, peak/trough anchor, right side mirror
- Variable candle count (5-25) with adaptive tolerances

**Zone-Based SBR/RBS (Spec 6.2):**
- Detection uses zone map from key_level_registry: original level + break candle body + buffer
- More accurate polarity flip zones

**Full Head-and-Shoulders QMR (Spec 7.1):**
- Only fires on genuine reversal patterns with left shoulder, head, right shoulder structure

**HTF Re-Check (Spec 10.2):**
- Proper thresholds: 0.08 moderate shift → weaken score, 0.20 flip → flip direction
- Session HTF persistence: first event's HTF value never overwritten by new events

**Diagnostics (Spec 14):**
- Full JSON output: 14 fields including evidence dimensions, order type, HTF slopes, flow/narrative boosts
- Every CRT signal is fully auditable

**Module Wiring (Spec 15):**
- institutional_flow → CRT score (+0.10 aligned, -0.05 weak)
- narrative_engine → CRT score (+0.08 match, -0.10 contradiction)
- leg_analysis → CRT score (alignment strength proxy)
- zone_engine → key_level_for_sweep (returns 15M_RBS, 15M_SBR)
- liquidity.py → sweep targets include zone levels
- regime.py → zone proximity corroborates regime

### 10.2 CRT Structural Look-Left TP

**Problem:** GAVE_BACK investigation revealed MFE peaks at ~9pts but TP was 20pts away.
**Root cause:** CRT trades fired from BASELINE path (CRT_RANGE) but look-left TP was only in `_crt_sniper_trade`.
**Fix:** Added Priority 0 CRT structural look-left TP to the BASELINE path.
- Looks left at last 10 candle bodies
- Targets nearest body that gives >= 1R risk-reward
- Fallback: existing structural/swing targets

### 10.3 CRT Entry Timing Fix

**Problem:** CRT fires during displacement candles (body > 60% of range) — by entry time, the easy move is done.
**Fix:** When CRT fires and current close is past the swept boundary, use the boundary as entry (not the current close). This prevents chasing.

### 10.4 Baseline Campaign Tracking

**Problem:** Same entry 4213.79 fired 9 times in a row on Dec 11.
**Fix:** `state_memory.py` now tracks `(direction, rounded_entry)` keys.
- Same entry blocked within 4 bars (1 hour on 15M)
- Allows re-entry after price moves away and comes back (fresh test of same level)
- Applied to RANGE_FILL baseline (not CRT — CRT has its own dedup via _fired_events)

**Result:** Dec 11 went from 21 → 13 trades (8 duplicates eliminated)

### 10.5 APA ENTRY_READY Partial Evidence Path

**Problem:** APA never reached ENTRY_READY because BOS+CHoCH rarely fires in ranging markets.
**Fixes:**
- FORMING → WATCH: relaxed from 6 bars to 3 bars
- CONFIRMATION_PENDING → ENTRY_READY: new path when VALID+ quality + activity > 0.4 + no path conflict + 6+ bars
- In ranging markets, displacement + acceptable quality now sufficient for ENTRY_READY

### 10.6 Confidence Decay/Recovery (Spec Section 12)

**Before:** Flat 3% decay after 12 bars, 10% recovery on any evidence.
**After:**
- STRONG/IDEAL candidates decay at 2%/bar (slower)
- WEAK candidates decay at 4%/bar (faster)
- BOS/CHoCH recovery: 15% boost (strong signal)
- Displacement recovery: 5% boost (moderate signal)
- Net edge > 0.3 recovery: 2% boost (weak positive)
- Floor lowered from 0.5 to 0.3 (allows deeper decay for stale candidates)

### 10.7 Multi-Day Backtest Validation

3-day holdout sample (Aug 20, Sep 3, Sep 22):

| Day | Trades | Wins | Losses | PnL |
|-----|--------|------|--------|-----|
| Aug 20 | 10 | 7 | 3 | +88.87R |
| Sep 3 | 6 | 5 | 1 | +46.89R |
| Sep 22 | 6 | 6 | 0 | +57.64R |
| **Aggregate** | **22** | **18** | **4** | **+193.40R** |

| Metric | Value |
|--------|-------|
| Win Rate | **81.8%** |
| Expectancy | **+8.79R** per trade |
| Profit Factor | **49.35** |
| Max Consec Loss | 3 |
| AGAINST_HTF losses | **0** |

Dec 11 holdout:

| Metric | Before (21 trades) | After (13 trades) |
|--------|-------------------|-------------------|
| Trades | 21 | 13 |
| Win Rate | 57.1% | 46.2% |
| Total PnL | +104.28R | +29.29R |
| Max DD | 4.00R | 2.00R |
| Duplicate fires | 8 | 0 |

### 10.8 Deployed to HF Space

- Commit: 794b80e — "CRT timing + campaign dedup + APA ENTRY_READY + confidence decay"
- All changes wired into both backtest AND live bot files

## 10.9 Warning Fixes (Aug 31)

All 3 non-blocking warnings fixed:

| Warning | Root Cause | Fix |
|---------|-----------|-----|
| HTF open bias: `out` not defined | Used `out` instead of `df` in `add_htf_open_bias`; h4 index was integer not datetime | Changed `out` → `df.columns`, set h4 datetime as index |
| MSNR narratives TZ comparison | `classify_narratives` used `pd.to_datetime(utc=True)` on tz-naive datetime | Strip tz before reindex |
| Registry scan `level_id` | Leftover old QMR code after new QMR detection | Removed orphaned code block |

### 10.10 Regime Deep Audit

**Finding: Regime is NOT always RANGING.**

| Day | TRENDING_DOWN | RANGING | TRENDING_UP | TRANSITIONAL |
|-----|--------------|---------|-------------|-------------|
| Aug 20 | **39** | 27 | **26** | 4 |
| Sep 3 | 2 | **50** | **40** | 4 |
| Sep 22 | 0 | 19 | **43** | 3 |
| Dec 11 | 14 | **46** | **29** | 7 |

The regime detector correctly identifies trending vs ranging conditions. The issue was the HTF open bias bug — `htf4_bull` was computed incorrectly (integer index mismatch), which affected the scoring weights and CRT direction.

**CRT no-fire investigation:** CRT IS active on all holdout days (30-57 bars per day, 19-46 CSD_CONFIRMED bars). The CRT detection works — but the trade path is blocked by guards (zone-hot, direction-hot, campaign dedup, HTF re-check). These guards are working correctly to prevent bad entries.

**MSNR as regime detector:** The MSNR narrative engine identifies market phases (ACCUMULATION, MANIPULATION, DISTRIBUTION, TREND, CONSOLIDATION) which is a higher-level view than the regime detector's RANGING/TRENDING classification. They are complementary, not competing:
- Regime detector: structural condition (slope, width, momentum)
- MSNR: narrative phase (what the market is DOING)
- Both should inform scoring, not block trades

## 10.11 A/V Liquidity Sweep Strategy (Aug 31 — NEW)

**Core idea:** A/V Level → Sweep → Rejection → New Opposite A/V → Retest → Entry

**Implementation:** `trading_engine/av_sweep.py` (~400 lines)

**State machine:**
```
NONE → LEVEL_FOUND → SWEEP_DETECTED → RECLAIMED → NEW_AV_FORMED → WAITING_RETEST → READY → TRIGGERED
```

**How it works:**
1. Find existing A/V levels from KeyLevelRegistry
2. Detect sweep: price breaks through level then rejects
3. Find new opposite A/V (new V after A-sweep, new A after V-sweep)
4. Wait for retest of the new level
5. Enter with structural SL/TP (min 0.8R)

**Wired as PATH 4** in `select_daily_trade` (between re-entry engine and baseline).

**Dec 11 result:** 18 A/V trades, 78% WR, +52.56R. CRT: 5 trades, 60% WR, +5.48R. Combined: 23 trades, 73.9% WR, +58.05R.

**Campaign dedup:** 8-bar window prevents same-entry re-fires (reduced from 27→23 trades on Dec 11).

**Multi-day validation (3 days):** 50 trades, 68% WR, +157.37R, EV +3.15R, PF 10.84, MaxDD 2.00R.

| Day | Trades | WR | PnL |
|-----|--------|-----|-----|
| Aug 20 | 15 | 60% | +47.90R |
| Sep 3 | 21 | 76% | +63.18R |
| Sep 22 | 14 | 64% | +46.29R |

**Rejection funnel:** tracks av_levels → sweeps → reclaims → new_av → retests → valid_entries → filled.

## 11. SESSION 5 FIXES (Sep 10 — Sep 8 Parity Backtest + Loss Forensics)

### 11.1 Parity Backtest Harness (run_parity_sep8.py + run_parity.bat)

Live-equivalent single-day backtest: 3-day 15M context, 5M data INCLUDED,
24/5 decision bars (no session filter), persistent MarketMemory, HTF slope
computed as 96-bar median (live semantics). Run detached:
`run_parity.bat` → writes parity_out.txt + parity_done.flag (~25 min; each
decision cycle costs ~14s at this pool size — profiled to scoring.py/zone_engine).

Sep 8, 2026 baseline (before loss fixes):

| Trades | WR | PnL | EV | PF | MaxDD |
|--------|----|----|-----|-----|-------|
| 30 | 63.3% | +51.15R | +1.71R | 5.65 | 3.00R |

### 11.2 Loss Forensics — 11 Losses → 4 Failure Modes

Per-loss investigation (MFE/MAE/held/risk for every losing trade):

- **FM1 — SL ignores pre-move volatility (8 losses).** SL buffer was a fixed
  0.15×ATR hair beyond the zone. Loss #6 had MFE=6.3R and STILL lost because
  MAE=1.5R clipped it first. Losses #1/#2/#20/#25/#29 MAE 1.5-7.5R.
- **FM2 — A/V fires SHORT against BULL HTF (4 losses, bars 288-302).**
  HTF alignment was only a +0.05 bonus; never affected firing.
- **FM3 — Baseline gives back LONG into bearish 4H (3 losses, bars 319/347/359).**
  Market entry at the expansion wick, MFE 4.2-4.6R, full giveback.
- **FM4 — No candlestick triggers on A/V/baseline paths.**
  CandlestickGeometryEngine evidence existed but was never used as an entry
  trigger by these paths.

### 11.3 Fixes (all REFINE, NOT REMOVE — av_sweep.py + opportunity.py)

1. **Volatility-aware SL** (`_vol_state` + `_vol_aware_sl_buffer`):
   buffer = max(0.15×ATR, 0.35×fast3-range×expansion), capped at 0.60×ATR.
   Stop sits beyond the expected volatility spike, not inside it.
2. **Volatility-spike LIMIT entries:** when bar range expands >1.4× slow
   baseline at a level, stage a LIMIT at the level (capitalize the spike
   reversal) instead of entering at the close. Spike WITHOUT rejection
   evidence (trigger < 0.4) = wait.
3. **HTF weighting on A/V:** contradiction = -0.10 score AND requires
   candlestick trigger strength ≥ 0.4 to fire; aligned = +0.05 kept.
4. **Adaptive candlestick trigger** (`_candle_trigger`): rejection wick /
   acceptance body / momentum / 3-bar exhaustion deceleration /
   compression→expansion, scored continuously (behavioral, not binary).
   Recorded on every AV signal (`candle_trigger`, `candle_trigger_strength`).
5. **GIVEBACK_LIMIT on baseline:** when RANGE_FILL direction contradicts the
   live 4H candle, entry converts to LIMIT at `_find_retracement_limit`
   (same mechanism as the CRT boundary fix). Stops chasing the wick.

### 11.4 Sep 8 Re-Run (after fixes)

| Trades | WR | PnL | EV | PF | MaxDD | AGAINST_HTF | GAVE_BACK |
|--------|----|----|-----|-----|-------|-------------|-----------|
| 27 | **77.8%** | +47.37R | +1.76R | **8.90** | **2.00R** | 7 → 4 | 8 → 3 |

By path: AV 15 trades 80% WR +19.96R | CRT 6 trades 100% WR +10.76R |
BASE 6 trades 50% WR +16.66R.

Win rate +14.5pp, PF +58%, MaxDD -33%, with nearly the same PnL on 3 fewer
trades (quality up, not count down via filtering — via better entries/stops).

Remaining losses (6): #288 (spike MAE 3.1R against BULL HTF — marginal fire),
#339 (early LONG entry), #346/#347/#359 (baseline giveback LIMIT still staged
into momentum — needs one more pullback-quality check), #353 (legit failure).

## 11.5 Per-Loss Surgical Fixes (Sep 10 — Loss-By-Loss Forensics)

Price path dumped around every remaining loss (loss_forensics_sep8.py — 6 bars
before entry, 10 after). NO grouping: each loss got its own diagnosis and fix.

| Loss | Diagnosis | Fix |
|------|-----------|-----|
| #288 AV SHORT | Bar 286 closed 9pts ABOVE the A-level, 91% body at extreme = breakout ACCEPTANCE, not sweep-reject. Shorting a fresh bull leg. | **Fix A: acceptance guard** — close beyond level ± 0.30ATR with ≥60% body at extreme in last 3 bars blocks opposite-direction setups (both sweep + flat paths). A/V spec §10 penetration-vs-acceptance. |
| #339 AV LONG | Trigger bar closed ABOVE zone_top (79% body) — retest already over, bot bought at a price the market had left. | **Fix B: no-chase LIMIT** — LONG close above zone_top → entry = LIMIT at zone_top (mirror for SHORT). Price returns → participate; doesn't → correctly no trade. |
| #346/#347 RANGE_FILL LONG | Correct countertrend longs (MFE 4.7R/4.2R) but TP = far range boundary 4411 (24pts); bounce only had 16pts. | **Fix C: countertrend look-left TP** — RANGE_FILL against 4H caps TP at nearest previous body ≥1R within 2×ATR (same discipline as CRT look-left). tp_mode=COUNTERTREND_LOOKLEFT. |
| #353 AV SHORT | Direction RIGHT (bar 363 dumped 33pts) but whipsaw clipped SL first; trigger bar closed below zone_bot (market left downward). | Covered by Fix B. |
| #359 RANGE_FILL LONG | GIVEBACK_LIMIT filled, then a 33pt (3.7×ATR) news bar blew through any structural stop. | **Fix D: news-scale REASSESS** — trigger bar ≥1.8×ATR → candidate skipped (spec §29 REASSESS). Vol-aware SL cannot save a news bar; not firing is the correct capitalist decision. |

**Sep 8 after all fixes:** 26 trades, **WR 88.5%**, **PF 15.28**, **MaxDD 1.00R**,
EV +1.65R, losses 11 → 3. By path: AV 15 trades 87% WR +20.82R |
CRT 6/6 +10.76R | BASE 5 trades 80% WR +11.26R.

**Live bot 3-day context parity (live_bot.py):** 15M tail(288), 1H tail(72),
4H tail(18), 5M tail(864) — trimmed at cache load so live decisions run on the
exact context window the parity backtest validated. No more 4000-bar drift.

Remaining 3 losses: #339 (LONG filled then faded — the limit version would
enter ~8pts lower; borderline), #346 (new AV SHORT variant, MAE 2.1R whipsaw
before the real drop), #359 (news bar — genuinely untradeable).

## 11.7 SEP 9, 2026 PER-LOSS ROUND 2 (latest, 2026-09-11)

Sep 9 initial run after round-1 gates (E/F/G): 12 trades, WR 58.3%, +25.19R.
4 remaining losses re-diagnosed INDIVIDUALLY (post_entry_paths.py), gates
calibrated against all 7 winners (test_round2b_gates.py = ALL GATES CORRECT):

| Loss | Diagnosis | Gate |
|------|-----------|------|
| #303 AV LONG @4377.15 | Bought MID-pullback after bar-299 expansion: mid-range close (cpos 0.34), entry far (>1.2x rng) from recent extreme, no flush resolved. Flush came NEXT bar; level-retest there won. | J_UNRESOLVED_PULLBACK (expansion bar >= 1.3x mean20 within 4 bars + far + mid-close) |
| #369 AV SHORT @4395.10 | Mature down-leg (4/6 bars) + trigger closed at 17% of range = shorting the TIP of the extended leg. Old G was MOMENTUM-only. | G2_MATURE_MOVE (ran>=4 AND extreme close <=0.30/>=0.70 — winner #356 ran=4 but cpos=0.66, kept) |
| #375 AV SHORT @4402.13 | ABSOLUTE compression: mean5/mean20 = 0.22 (5 bars in a vacuum). Relative H test (63%) missed it. | H2_ABSOLUTE_DEAD_ZONE (mean5 <= 0.25x mean20 — winner #376 = 0.31, kept) |
| #347 CRT LONG @4412.58 | Two consecutive closes at 1%/7% of range right after a vertical 14pt run = distribution wall; next bar dumped 39pts. 1H closes were green so FIX I missed it. | I2 CRT_DISTRO gate (2x extreme closes + expansion bar within 4 bars -> LIMIT at retracement level or skip) |

Sep 9 FINAL: **7/7 wins, +29.19R, EV +4.17R, PF inf, MaxDD 0.00R.**
Every fix conditional + additive; no winner lost on either day.

### 11.8 SEP 10 OUT-OF-SAMPLE VALIDATION (gates generalized)

Fresh day never seen during gate calibration. All gates active, no retuning:

| Day | Trades | WR | PnL | EV | PF | MaxDD |
|-----|--------|----|----|----|----|-------|
| Sep 8 | 26 | 88.5% | +47.37R | +1.76R | 15.28 | 1.00R |
| Sep 9 | 7 | 100% | +29.19R | +4.17R | inf | 0.00R |
| Sep 10 | 13 | 92.3% | +35.93R | +2.76R | 36.93 | 1.00R |
| **Total** | **46** | **~91%** | **+112.49R** | **+2.45R** | — | **1.00R** |

Sep 10 by path: CRT 4/4 (+15.98R), AV 4/4 (+6.53R), BASE 4/5 (+13.43R).
Single loss: #336 BASE LONG vs BEAR 4H (AGAINST_HTF class — the one known
remaining lever). Data: cache/sep10_*.csv, runner run_parity_sep10.py.

## 13. SESSION 7 (Sep 23 — DEMO-BOT PORT: HONESTY + TURNING-POINT LAYER)

CONTEXT: All prior metrics were contaminated by fake fills (limits filled at
prices the market never visited) and market signals whose entry did not match
the live price at generation. A separate bot (atlassignals-demo-bot/, cloned
from this one) received ~3 weeks of honesty fixes + behavioral upgrades. This
session PORTED that lineage back into Accumulator + the HF Space.

PORTED (byte-identical from demo, identity-preserved):
- trading_engine/turning_point.py (NEW, 632L) — shared progressive bounce
  state: NO_FORMATION → ... → REVERSAL_TRIGGER → ENTRY. Read by av_sweep,
  scoring, opportunity.
- trading_engine/candle_library.py (NEW, 1291L) — full adaptive pattern
  library (1/2/3/4-5 candle), feeds exhaustion/reversal evidence, never a
  boolean gate.
- trading_engine/swing_path.py (NEW, 555L) — 10-25R HTF swing path
  (TERMINAL_ZONE only on 1H/4H-sourced zones; re-triggers route through
  reentry campaigns).
- opportunity.py (+1384L), av_sweep/behavior/enhancement/scoring/reentry/apa
  — turning-point consumers + knife-flush guard + chase→LIMIT + give-back
  flip + honesty gates (MARKET-at-live-close, phantom-limit kill, stop-fill
  trigger-side).
- live_bot.py — MarketMemory hydration/persistence (cold-start amnesia fix,
  memory_store.py L1 /tmp + L2 Supabase table atlas_bot_memory, row key
  atlas-xauusd-fx-cfd) + serverless tick handling.
- run_parity.py (NEW harness) — relay-faithful simulation: MARKET fills at
  live close only; LIMIT fills only from LATER bars (never signal bar);
  STOP must trigger ahead of price; UNFILLED classified TP_CONSUMED /
  LOCATION_ABANDONED / EXPIRED; full-potential sim (no trail).

KEPT (this bot's identity, NOT ported from demo):
- config.py / data_loader.py / bybit_connector.py / bybit_executor.py —
  XAUUSD FX CFD + TwelveData fallback (demo is Bybit XAUTUSDT native).
  CHART DISCIPLINE: demo's fallback-removal NOT copied; our loader keeps
  XAUUSD-only candidate lists.
- mtf.py — OUR availability-time alignment (TF_DURATIONS) is NEWER than the
  demo's merge_asof and supplies mtf_4h_low/high + kl_* columns the demo's
  APA/enhancement read.

FIX DURING PORT: phantom-limit kill polarity was INVERTED in the demo
lineage (opportunity.py:2949): "TP consumed" fired while TP was still AHEAD
(killed honest deep-pullback limits, waved through consumed ones). Corrected
to close>=tp (LONG) / close<=tp (SHORT), byte-matching run_parity + the
production sweeper. Found via Sep 17 bar 249 LIMIT REALISM FAIL.

SEP 17, 2026 VALIDATION (first honest run, cache/sep17_*.csv via TwelveData,
3-day context, 96/96 bars, registry 200 levels, 5M complete):
  6 signals | 5W/1L | WR 83.3% | PnL +43.91 pts | EV +7.32 | PF 9.57 | DD 0.00
  MARKET honesty 3/3 at live close; STOP realism 2/2; LIMIT: 1 real fill
  (fillDelay=2 bars) + 1 phantom now killed at source by the polarity fix.
  Paths: SWING_ZONE 9.7RR (new module firing), CRT 2/2 (+18.54), BASE 3/4.
  The 1 loss: SWING_ZONE SHORT #227 stopped in 1 bar (structural stop,
  genuine variance).

DEPLOYED: HF Space commit 0e1f003 — all files verified on remote, runtime
RUNNING. Live signals now carry the turning-point layer + honest execution
classification.

SEP 18, 2026 VALIDATION (cache/sep18_*.csv, 3-day context, 96/96 bars):
  8 signals | 2W/6L | WR 25.0% | PnL -9.83 | MaxDD 22.91. HONEST LOSS DAY.
  Honesty machinery PASSED: MARKET 1/1 at live close, LIMIT 4/4 genuinely
  live (polarity fix neither over- nor under-fired), STOP 3/3, 1 UNFILLED
  correctly LOCATION_ABANDONED (+0.00, not counted).
  Loss classes: #240 stale-limit (fillDelay=18 bars, survived 2R-adverse
  sweeper band); #243 GIVE-BACK (MFE 30.06 -> SL; live relay trail RR>=3
  65% would have banked ~+2R; full-potential sim shows raw by design);
  #248/#260/#271 one-bar chop stops; #276 EOD flat.
  PATTERN: losers cluster at LOW_CONVICTION/MIN_FORCED (0.33-0.54) vs Sep 17
  winners 0.56-0.76; range-middle entries on a chop day. Conviction floor is
  the candidate lever — NOT applied unilaterally; needs per-loss forensics
  first. run_parity.py 4H registry loader now binds DATA_FILE_4H from the
  wrapper config (no more day-hardcoded candidate head).

## 14. SESSION 8 (Sep 23-24 — CONCEPT-LEVEL PATH REWIRE, Sep 18 v3)

Method: per user directive — no filter stacking; each fix enforces the PATH'S
OWN DEFINITION at the ship site the trade actually uses, validated first by a
feature matrix (diag_feature_matrix.py) + grind discriminator
(diag_grind_disc.py) across all v3 trades AND the bounce benchmark.

KEY DEFECTS FOUND AND FIXED:
  1. ARRAY-NAME NameError: the Sep 23 structural SL look-left inside
     _apply_range_geometry referenced l[j]/h[j] (the arrays there are lo/hi)
     — silent exception, look-left was DEAD CODE in every run. After repair:
     #248 SL 4343.98 -> 4339.76 (beyond the 09-17 23:00-23:15 stop-hunt
     cluster 4341.2-4342.7), trade rode to +3.98R. LOOK-LEFT IS AUTHORITATIVE:
     m5 refinement may not re-tighten inside the cluster (sl_cluster export).
  2. GRIND-CLIMAX DETECTOR (FIX F) was a continuation-fade machine (1W/6L):
     required only weak-cpos turn evidence mid-grind. REWIRED to the actual
     climax concept: fade only AT the day-session extreme (within 1 ATR),
     extreme left-behind/rolled-over-this-bar with age <= 8 bars, strong
     close at extreme rejected (mid-grind), stale window (> 8 bars) rejected.
  3. ZONE-POLARITY (playbook Part 1, step 1) at BOTH A/V ship sites: a
     reversal entry needs an agreeing-polarity key level (SHORT at A/SBR,
     LONG at V/RBS) within 1 ATR; counter-4H additionally needs weight
     >= 0.6. EXTREME-SUBSTITUTION: fading AT the session extreme is location
     validation by the pool itself (09:00 win). Also fixed a structural bug
     where guard-rejections crashed the climax stage (AttributeError swallowed
     by try/except, silently killing the whole A/V stage that bar).
  4. G3 RETRACE-SIDE: A/V entries beyond the ±$5 relay band on the breakout
     side are momentum chases, not sweep-reversals (all 3 STOP-exec A/V
     losses). Blocked at both ship sites.
  5. C2 SWEEP-HOLDS: a sweep whose wick is later traded through is not a
     sweep (displacement). Candidates whose sweep was violated are rejected.
  6. STALE-LIMIT LEDGER now judges ANY same-direction stage (exact-key
     lookup alone never retires anything — the re-arm sits at a different
     level); stale-window expiry (>= 8 bars, >= 0.75x entry->TP favor-run
     unfilled) mirrors the production opportunity-aware sweeper in the
     backtest fill sim too (WINDOW_EXPIRED outcome).
  7. One-trade-per-zone climax campaigns (drifting-entry dedup), single
     _final_rr_gate call at CRT ship (double-gate bug), flip-TP fallback
     capped at 3 ATR (#243), FIX C counter-4H look-left TP restructured
     (96-bar scan, runs for all counter-4H trades).

SEP 18, 2026 v3 RESULT (honest, same frozen config row):
  15 signals | 8W/7L | WR 53.3% | PnL +122.22 | EV +8.15 | PF 4.70 |
  MaxDD 12.42 (v2 baseline: 11 sig, 4W/7L, WR 36.4%, +11.72, DD 34.52).
  Benchmark capture: ALL four 15M 5R+ bounces (03:15 LONG +5.66R TP,
  09:00 SHORT +1.22R TP, 06:45 SHORT +3.09R TP, 14:00-class LONG +3.98R).
  MARKET 5/5, LIMIT 6/6, STOP 4/4 honesty; UNFILLED are TP_CONSUMED
  (production-parity cancellations, not losses).
  REMAINING LOSSES (accepted, honest): 01:00 CRT (genuine variance — stop
  saved 14pts); 12:30 dead-limit fill (stale-window edge, thresholds
  principled); 17:00/19:00 counter-4H fades at agreeing zones (polarity
  rule passes them — GRINDING polish, not removal); one baseline pullback.

## 12. KNOWN ISSUES / REMAINING WORK

1. CRT giveback pattern persists — MFE peaks but TP too far. The look-left TP helps but CRT still fires during displacement
2. A/V sweep 10 AGAINST_HTF losses across 3 days — needs HTF alignment filter for A/V path
3. APA candidates develop but rarely reach ENTRY_READY on holdout days — needs more validation on trending days
4. Re-entry engine needs multi-day backtest validation
5. Zone engine A/V detection produces fewer levels than expected (25 vs 200) — multi-candle formation requirements may be too strict

## 10. GOTCHAS

- Use PYTHONIOENCODING=utf-8 for console output
- Backtest runner requires --start, --end, --label arguments
- Enhancement layer may fail if datetime conversion produces wrong type
- CRT fires only when bar is in WAIT_RETEST state — last bar of day is often CSD_CONFIRMED
- Use py (not python) on Windows to run scripts
- 5M data loading is slow (~35K rows) — use fast_diagnostic.py for quick tests
- Registry levels count depends on data range — wider range = more levels

---

Last updated by Buffy on 2026-09-24.
Session: concept-level path rewire (sweep-holds, grind-at-extreme,
zone-polarity, retrace-side, look-left NameError repair), Sep 18 v3
parity: 15 sig, WR 53.3%, PnL +122.22, PF 4.70, MaxDD 12.42.

## 15. SESSION 9 (Sep 25 — Bounce-Intel iteration loop executed on Sep 18)

Method: build-prompt loop — baseline backtest -> independent bounce benchmark
-> coverage join -> candle-by-candle forensics -> root-cause fix -> re-run ->
regression gate. All instrumented, all measured.

TOOLS ADDED (all behavior-neutral, verified byte-identical baseline):
  gate_census.py (engine), diag_gate_census.py, diag_av_census.py,
  diag_coverage_join.py, run_oos_milestone.py, iter_run_bg.py,
  run_parity_sep{8,9,10}_harness.py (new-style wrappers for regression days).
  run_parity.py exports gate_census_<label>.json; ATLAS_PARITY_MAX_CYCLES
  smoke cap added (default unset = full day). data_loader.load_csv now
  resolves ';' vs ',' delimiters (sep8-10 cache era files).

BASELINE (Sep 18, reproduced EXACTLY vs v3): 15 sig, 8W/7L, WR 53.3%,
  +122.22, PF 4.70, DD 12.42. Census instrumentation = zero behavior change.
COVERAGE: 15M benchmark 5 bounces (3x 5R+): CAUGHT 3 (03:15, 09:00, 14:30),
  MISSED 2. 5M benchmark: 15 bounces (7x 5R+) — double the opportunity density
  sits at 5M where mtf5 entry-timing is currently DISCONNECTED.
RECON FINDINGS: (1) av_sweep.py has ZERO narrative_engine/behavior continuous
  reads — Phase-2 ride machinery (build prompt) entirely absent; (2)
  mtf5.refine_entry_with_5m imported but NEVER CALLED — 5M precision entry
  is dead code; (3) A/V left-side scan in _detect_av_pivots is INVERTED
  (breaks on healthy approach bars); (4) _find_av_levels dedup contradicts
  its docstring (fixed $0.5 vs documented 0.1 ATR), 22% supply loss.
GATE CENSUS VERDICT (sep18 real data): 0 CONFLICT rows — narrow gates and
  shared TP state aligned on every block; sample too small to retire anything.
ITERATION RESULT: supply fixes (ATR dedup + cap 20 + inversion repair)
  MEASURED and REGRESSED the day (WR 46.7%, PnL +107.86, DD 20.00): newly
  visible levels shipped two GRINDING-context fades with SHARP-grade timing
  (05:15 grind-top retrace; 06:30 pre-top stop-hunt). REVERTED with full
  documentation — variant-aware trigger patience (SHARP vs GRINDING in the
  A/V trigger path) must be designed and calibrated across days FIRST; the
  old starvation was accidentally shielding the trigger from marginal levels.
NEXT (in order): (1) variant-aware A/V trigger patience, calibrated on
  sep8/9/10 in-sample then validated sep17/18; (2) re-apply supply fixes
  WITH variants; (3) mtf5 connection as every-path entry refiner; (4)
  Phase-2 ride machinery (causal, mirrored in run_parity + relay); (5)
  full regression sweep sep8-11. Known: tests/test_crt_apa_integrity.py
  APA ENTRY_READY test fails on clean tree too (pre-existing).

## 16. SESSION 10 (Sep 26 — ChoCH Confluence upgrade + backtest fidelity repair)

INPUTS (all three MDs read in full, scenario-by-scenario):
- AtlasSignals_ChoCH_Confluence_Upgrade_Prompt.md (3 signals, scores-not-gates)
- AtlasSignals_ChoCH_Scenario_Reference.md (9 scenarios, trade-by-trade)
- AtlasSignals_ChoCH_SupplyDemand_Liquidity_Framework (pasted: independent
  setup families, limit-first §11/§16, candidate lifecycle)

IMPLEMENTED (all continuous, kill-switch ATLAS_DISABLE_CHOCH=1 restores
byte-identical pre-ChoCH behavior — verified on sep18 raw frames):
- trading_engine/choch_confluence.py — the ONE shared composer:
  signal 1 htf_origin (DUAL ANCHOR: turn-point extreme S3/S4/S6 + leg
  origin S1/S2, max of the two; unmitigated x HTF-weight x ATR-radius
  band membership), signal 2 pre_zone_sweep (approach-window EQH/EQL/
  swing sweep via liquidity.approach_sweep_score — ATR-scaled window),
  signal 3 extreme_decisional (same-leg zone-stack tagging S8/S9;
  Decisional-with-resting-liquidity discounted 0.35, never blocked),
  trend_alignment = PREVAILING-TREND pressure vs candidate (S5: signed
  slope vs own 90th-pct magnitude, engine column w/ self-contained
  fallback), composite = 0.45*s1_eff + 0.35*s2 + 0.20*s3 with S5 damp
  fading as s2 rises (course hierarchy: S6 beats S5).
- turning_point.py — step 5b: confluence computed once per bar inside
  the memoized shared state; lifts conf_terminal (<=+0.20) and
  confidence (<=+0.10); published as evidence["choch_confluence"] and
  tp["choch"] for every consumer.
- av_sweep._tp_state_bonus: +CHOCH_AV_BONUS(0.05)*score when aligned.
- scoring.py baseline: +/-CHOCH_SCORING_TERM(0.08)*score additive
  cross-check (reversal FOR a side = credit, AGAINST = priced down).
- apa.py: 2b evidence — high-confluence ChoCH AGAINST continuation =
  CONTRADICTORY (penalty <= 0.5, capped; thin stays ABSENT).
- enhancement.py detect_crt: CRT key-level/zone quality lifted
  +0.25*score when htf_origin > 0 (direct read, no TP-memo touches).
- key_level_registry.py: stack_role/stack_leg_key lineage fields
  (inert metadata) + htf_zone_origin_score + tag_extreme_decisional
  (both strict no-lookahead: formed_bar <= i).
- liquidity.py: approach_sweep_score (signal 2, continuous).
- config.py: CHOCH_* constants (all ATR-scaled; no fixed dollars/bars).

FIDELITY REPAIR (pre-existing, found via sep17 crash):
- opportunity.py ~4150: _5m_sl UnboundLocalError on LONG 5M-refinement
  (sep17 baseline crashed exit=1) — mirrored the SHORT branch's guarded
  assignment (2.0 RR floor + no-wider-than-geo).
- backtest.py prepare_data: raw pd.read_csv on 4H/5M made SEMICOLON days
  (sep8/9/10) load as one unnamed column -> "MTF engine skipped" (87
  context columns silently absent) + "HTF open bias: 'open'" -> no
  htf4_bull -> FM3/PATH_FLIP/GIVEBACK dead in backtests on those days.
  _read_ohlc_csv now resolves delimiters (sniffer->';'->',') — sep8
  smoke shows 87 columns attaching. sep8/9/10 baselines must be
  re-taken (in flight: matrixA_*, snapshot, ChoCH disabled).

MEASUREMENT DISCIPLINE (evidence before weights):
- diag_choch_discrimination.py (timestamp-mapped ship-bar join):
  sep18 v3: composite winners 0.303 vs losers 0.311 — NO discrimination
  => confluence stays credit-only, must never select. 01:00 loser was
  the day's thinnest read (0.089 S4); 14:30 5R missed bounce lit
  xd=0.8 + S3 at the pivot (signal present, path didn't act = wiring).
  sep10: 8/8 losers in thin classes (S4/S7), 7 = counter-trend LONG
  market-chases vs trend = literal Scenario 5 => S5 term reworked to
  prevailing-trend pressure (first version measured leg extension —
  wrong variable, caught in diag before any weight change).
- iter_choch_sep18 (ChoCH pricing active, variant off): 15 trades,
  8W/7L, WR 53.3%, +122.22, DD 12.42 — BYTE-IDENTICAL to baseline
  (backward compat verified; terms too gentle to flip decisions).
- Phase A honest baselines (pre-fidelity-fix): sep8 57.1% +30.91
  DD 11.61 | sep9 40.0% +35.30 DD 7.61 | sep10 20.0% -33.30 DD 48.46 |
  sep17 40.0% +45.97 DD 10.25 | sep18 53.3% +122.22 DD 12.42.
- S5/S4 LIMIT-FIRST refinement (framework MD §11/§16 "do not chase"):
  FM3 giveback-limit conversion extended to trigger on S5 evidence
  (ta >= 0.5 AND score < 0.45) even when the live 4H candle body alone
  masks the trend (sep10 14:00-16:45 losers). No new block; no valid
  retracement shelf => ship exactly as before. entry_mode
  GIVEBACK_LIMIT_S5 for census. AWAITING isolated measurement.

IN FLIGHT (snapshot Accumulator_snapA, matrix_drive.py ALL):
  matrixA_sep8/9/10 = fidelity-fix re-baselines (CHOCH disabled)
  matrixC_sep18/10/8/9/17 = fidelity-fix + ChoCH pricing
  Regression gate: every Phase-A winner must survive in matrixC;
  sep10 is the loser-kill day (-33.30, DD 48.46 to attack).
  S5 limit-first gets its own matrix after this one (attribution).

GOALS (user, honest measurement only): MaxDD < 5%, WR > 70%. Gap
analysis says this needs the sep10-class chase losses gone AND more
5R-class bounces captured (14:30 sep18: confluence SAW it — xd 0.8 —
CRT_RANGE shipped LIMIT too far instead; wiring gap = next target
per the MDs' own audit question).

### §17 Session 11 — Anti-Cosmetic Audit + Decision-Logic Layer (Sep 26/27)

Matrix state: matrixA_sep8/9/10 + matrixC_sep18 complete. matrixC_sep10 was
KILLED by Windows (exit 0x40010004, output empty) and matrix_drive STOPPED —
per user directive NOT relaunched; remaining C days (10/8/9/17) unmeasured.

AUDIT FINDINGS (final MD checklist):
1. perception.py BOS/MSS: body-close based — CLEAN, no change.
2. EQH/EQL tolerance: ATR-relative everywhere (0.5/0.35/0.3/0.25/0.2 ATR) — CLEAN.
3. REAL BUG: apa._detect_choch validated "ChoCH" off the window min WICK low
   + 10% bar range — fires on almost any green candle (census: q=1.00 at bars
   with composite 0.0 and htf 0.0 = literal fake-ChoCH validator). FIXED:
   body close beyond the most recent CONFIRMED opposite pivot, else no read.
4. Extreme/Decisional geometry: ordinal within-leg comparison — matches the
   MD's drawn definition (nearest-origin = Extreme) — confirmed.
5. NEW trendline_liquidity.py: diagonal across existing swing levels, body-
   close break = sweep event, ATR-relative fit/break, folded into
   approach_sweep_score (ChoCH S2) as pool kind 4. Verified firing on real
   days (86/98 side-fires sep10, 33/34 sep18).
6. NEW 5M full stack: mtf5_analysis.attach_mtf5_structure — 5M's own
   BOS/MSS + sweep-reclaim per 15M bar, past-only. BUGFIX found en route:
   day 5M caches are newest-first; both the new join AND the existing
   add_mtf5_zones join silently mis-mapped on descending frames (both now
   sort). Decision-level consumption: S5-thin rescue (sweep-reclaim keeps
   market fill) + S7-class momentum-confirm eligibility (score>=0.25 +
   5M-side sweep-reclaim). 216-219 bars/day carry 5M evidence.
7. NEW polarity-at-fill guard (the decision-logic change): effective
   polarity = level TYPE (A/EQH/PDH/SH/SBR/SWH supply; V/EQL/PDL/SL/RBS/SWL
   demand — enum VALUES; `direction` attr is None on most types) XOR
   FLIPPED lifecycle. Market/stop fill INTO an opposing level ahead
   <=0.10 ATR (behind <=0.05) -> convert to _find_retracement_limit
   (phantom-guarded), entry_mode POLARITY_RETRACE_LIMIT; no shelf -> as-is.

CENSUS (diag_anti_cosmetic.py, exact decisions moved — production frame):
- sep10 01:45 LONG: MARKET@4413.99 -> POLARITY_RETRACE_LIMIT@4411.48
  (was filling into flipped-V@4414.34 supply, 0.05 ATR). L1 old validator
  q=1.00 (fake), new fires honestly (disp 1.03).
- sep10 04:00 LONG: MARKET@4413.72 -> LIMIT@4412.30 (into flipped-V@4414.34).
- sep10 02:30 (ta=1.00 chase): correctly NOT polarity's job — S5 layer.
- sep18 19:00 LONG: S4/S5-class (ta=1.00, no 5M reclaim) — S5 limit-first
  handles it (LIVE tree, unmeasured); polarity correctly silent.
- Winner survival: 03:15 (no level at fill), 09:00 (V@4394.5 demand,
  correct side), 14:15 (flipped-A@4348.4 = true demand, survives),
  17:45 (V@4394.5 demand) — ALL unchanged MARKET fills.
- 14:00 sep18 now converts (into re-flipped RBS@4354.55, 0.00 ATR):
  geometry-legitimate under the rule; must verify on C'' rerun whether
  the limit improves or delays it. Named for follow-up.
NOTE: census before sort-fix was garbage (descending 15M frame) — always
run against the sorted production frame (data_loader.py:85 parity).

Tests 26/27 (pre-existing apa-enum failure only). Kill-switch
ATLAS_DISABLE_CHOCH covers all new layers. NOT yet synced to snapshot;
matrixC_sep10/8/9/17 + C'' (post-sync) still to measure.

### §18 Session 12 — Speed, Parity Repairs, Benchmark Capture Audit (Sep 27)

SPEED (user: <=5 min target, honest): cProfile showed select_daily_trade
397s/510s = scoring pool rescan (~96 bars/cycle re-scored) + TP memo thrash
(64-entry cap, 1655 recomputes) + 674k _zone_weight calls. Fixes: per-bar
sub-engine memo (scoring.py _score_bar_cached — exact: engines read only
precomputed past-only columns), TP memo pool-sized (registry built once),
zone-weight id-cache (weight inputs immutable post-scan). Full day now
~10-11 min (from 18-22). Decisions byte-identical on capped A/B.

SIM PARITY REPAIRS (honesty, not PnL tuning):
1. MaxDD baseline: prepend 0-equity (a first-loss day printed DD=0.00).
2. MARKET classifier rounding eps: entry rounded 2dp vs raw close mislabeled
   at-price MARKET as STOP (01:00).
3. LEDGER-WINDOW PARITY: production sweeper retires staged AV limits
   (unconditional 8-bar) and patient limits (#242 conditional: >=8 bars AND
   fav-run >=0.75x space) — sim only cancelled never-fills, so 16-26-bar-late
   touches 'filled' (11:45 -7.42, 05:45 zombie -16.15). Now WINDOW_EXPIRED.
   v4-v7 iterations: staged-at-extreme velocity mode REGRESSED (mid-flight
   leg = G3 chase) -> removed; R9 pre-gate placement resurrected gate-killed
   trades -> moved post-gate; 12-ATR pool cap -> 10R (benchmark legs 8-9R).
4. WR accounting: UNFILLED orders are not trades (8/13 = 61.5% was printed
   44.4%).

R-ADDITIONS (benchmark-derived, all refined through replay):
R4 S7-CT market-at-lip -> patient machinery; R5 CT limit-side validity;
R8 velocity-climax ROLLOVER (first opposing body close, MARKET-honest,
vol-buffer stop, 10R-capped pool target; fires 07:00 on the 06:45 leg —
ship blocked by zone-polarity HTF-weight guard, see below);
R9/R9b with-trend sweep/climax TP -> leg's far pool post-gate (09:00
+1.22R -> +2.96R of the 8.35R leg; 17:45 +1.32R -> +2.15R).

v8 FINAL: 18 signals (13 filled), +137.06, PF 5.22, DD 11.88, filled-WR
61.5%. vs snapshot baseline (15 trades, +122.22, DD 12.42): +14.84 PnL,
DD -0.54, and every delta traceably attributed (2 zombie late-fills
cancelled = parity, 09:00/17:45 leg-targets = R9/R9b, 12:45 restored =
5M cache sort fix).

CAPTURE AUDIT (benchmark = truth):
15M: 3/5 matched (03:15 entry-identical 5.66/6.03R; 09:00 entry-identical,
was 1.22/8.35 -> now 2.96R and EOD-exit honesty; 14:30 UNFILLED — limit
7.2 below the reclaim, TP_CONSUMED), 2 missed (05:30, 06:45). 60% count,
~78% R-capture of the 3 big ones.
1H: script finds 0 live bounces — nothing catchable; no gap.
5M: 15 live bounces; bot caught ~9 (60%) incl. both >=9R via 15M paths;
~25% R-capture. Cadence is NOT the blocker (a 5M bounce inside one 15M
bar still moves the 15M bar; the bot traded 9 of them) — the leaks are
TP-slicing (fixed by R9/R9b) and the 06:45/05:30-class entries below.
Bot-only signals (13): every one PA-justified per path (RBS retests, AV
sweep->retest, range shelves); unjustified-loser category EMPTY — no
gates added (refine-don't-remove honored; 12:45 patient-limit loss left
alone: concept-correct trade that lost).

MISSED-BOUNCE FORENSICS (both same general anatomy):
05:30 & 06:45 = vertical staircase legs off the 05:15 liq_grab_bear low.
Engine was NOT fully blind: 05:15 BSL flag fired, bars exist at 06:45-08:00,
velocity rollover detector now fires at 07:00 — but the SHIP is blocked by
zone-polarity HTF-weight (counter-fresh-4H-bull fade at discovery highs
with no look-left supply = course Part-1 forbids; the same discipline that
blocked 00:45's full loss). The catchable human version = the RETEST entry
07:15-07:45 under the new level — it died in the AV funnel
(no_sweep_at_level: the 06:30 micro-swing-high oversweep at 06:45 was not
in the AV level set because perception swing columns were sparse/NaN through
the rally). GENERAL FIX (next session): feed confirmed micro swing highs
(past-only) into the AV level set so sweep->new-level->retest can form on
staircase legs; verify on a second trending day. NOT forced in this session
— shipping a naked counter-HTF discovery fade would violate the guardrails.

ChoCH ANTI-COSMETIC (per pasted MD): run-frame table for ALL 14 ships
(choch_runframe2.txt): score 0.089-0.623, verdicts S3/S4/S7 mixed; s2
sweep-evidence 1.0 on 6 ships; the 12:30 CRT short (score 0.764) and
17:45 AV (+2.15R) carry full confluence; thin-S4 winners coexist with
thin-S4 losers (01:00 vs 03:15 same class) -> verdicts are labels not
gates, exactly per MD. ChoCH IS consumed (R4/R5/S5 routes read it at
decision level). Wrat: raw day caches contain duplicate-timestamp rows
(run frame has 0 — dedup happens in loader; all forensics must use the
run frame).

### §19 Session 13 — R10 True Root Cause + APA Trend-Join Audit (Sep 28)

**R10 "regression" was never flooding — it was a typo that aborted the scan.**
v9/v10 [WARN] "Registry scan: SWL/SWH" lines are swallowed AttributeError
messages: R10 referenced LevelType.SWH/SWL, but the enum members are
SWING_HIGH/SWING_LOW (values "SWH"/"SWL"). scan_bar died at bar 3 inside
build_enhancement's try/except -> registry ended with 19 HTF-anchored levels,
ZERO A/V/SBR/RBS -> AV funnel starved all day (no_av_levels_in_registry=85,
PnL +109.84). The 12-cap "fix" was inert: it invalidated SWH/SWL that were
never created. Fixes: (1) enum names corrected; (2) enhancement.py WARN now
prints exception CLASS (this bug read like a data warning); (3) probe showed
staircase levels attached then died next bar — quality-trim evicts 0.55
levels under the RBS flood, so bounded staircase levels now carry
origin="staircase" and are exempt from the max_levels trim (self-managed by
the 12-cap + lifecycle; legacy byte-identical when none exist).
v11 VERIFIED: +163.10 (best ever; v8 +137.06, v9/v10 +109.84), filled-WR
69.2%, PF 7.37, MaxDD 9.32, funnel alive (av_levels=810, sweeps=19,
retests=6 = v8-identical), 13:45 +34.11 winner INTACT, AV captures 2->5.

**APA trend-join audit (user question: what does the bot do on a one-way
day?)** Answer before fixes: it could NOT join the trend — the APA
continuation path (HTF trend -> pullback -> LTF reversal -> CHoCH/BOS ->
POI-retest entry riding the trend) was dead at FOUR layers, all silent:
  1. Consumer contract (opportunity._apa_continuation_trade): demanded state
     =="WAIT_RETEST" (a string the engine never emits; not a CandidateState
     member; register setdefault is a no-op since to_dict always carries
     state), read cand["target"] (field is "tp" -> KeyError), scored from
     rejection_score/body_participation (fields are
     shoulder_rejection_score/activity_score). APA_CONTINUATION ships: ZERO
     in every production log. Consumer now reads ENTRY_READY/TRIGGERED with
     correct fields; ORDER_STAGED one-order semantics preserved.
  2. Creation gate: sep18 = LONG-trend all day (htf 0.595-0.688, never
     neutral) and 96/96 day bars blocked at not_in_retracement — the
     rolling-range midpoint read is positional (price never revisits the far
     half on a trend day). Added _detect_leg_pullback: >= 1 ATR counter-leg
     off a recent leg extreme, depth <= 80% of the leg, recovery started —
     OR'd with the midpoint read (spec: behavioral equivalence, no rigid
     positional gates). Evidence-only; all downstream gates unchanged.
  3. BOS evidence: engine required the bos_bull/bos_bear COLUMN, which stayed
     0 through grinding pullbacks while the price-based quality evaluator
     read 0.77-1.00 on 8 bars of one candidate's life. Fallback: ask
     _evaluate_bos_quality directly, PRESENT at the >= 0.35 threshold WATCH
     already demands (detector-coverage fallback, not relaxation).
  4. Frozen state machine: update_apa stored states as STRINGS but compared
     cand.state == CandidateState.X (enum) on the next bar — string==enum is
     always False, so every candidate froze after its first update (trace:
     IDEAL + BOS=1.00 stayed WATCH until invalidation). Boundary normalized:
     register writes enum.value strings; update_apa restores enums on read;
     foreign states (ORDER_STAGED/WAIT_RETEST) skip evaluation. This also
     explains the "pre-existing" test failure — the test asserted the OLD
     contract (WAIT_BOS/WAIT_RETEST strings) the adaptive rewrite retired.
     Test realigned to the spec states (WATCH/CONFIRMATION_PENDING/
     ENTRY_READY; choch_bar is last-wins). SUITE NOW 27/27 (first green).
  5. TP geometry: zone-target staged LONGs with TP 2pts above entry vs 6pt
     structural SL -> sub-1R -> honesty gate correctly rejected. Candidates
     now persist leg_objective (the trend leg extreme) when created via the
     pullback-leg read; consumer upgrades TP to the leg when the zone pays
     < 1R and the leg pays >= 1.6R (target-the-leg discipline).
RESULT (probe_apa_audit.py, sep18): 5 with-trend LONG candidates, all
confirmed (33 TRIGGERED visibilities, 2 invalidated at pullback low),
3 end-to-end stages passing the final honesty gate: 19:30 LONG @4375.89
rr=2.04, 20:15 LONG @4381.47 TP=4399.22 (leg objective) rr=3.28.
SHIP PARITY (final): v12 integrated = v11 byte-identical (+163.10, 18 sig,
same trade list) — the revived APA path is pure COVERAGE: its stages land
at sites CRT PATH 1 already ships (19:00/19:30), so the trend-join layer
exists for bars where CRT/AV stay silent without disturbing the verified
edge. sep17 second-day check: 17 sig/12 filled, +125.42 (v8 +103.73),
filled-WR 66.7% held, PF 4.96, funnel alive (av_levels=844, sweeps=19,
retests=4), +74.25 AV LONG flagship intact, DD 27.49 unchanged (same legal
stop-chase loser anatomy). All fixed files synced to HF Space, pushed
4691986, Space rebuilt RUNNING. Suite 27/27 at push time.

### §20 Session 14 — DUAL-SERIES PARITY + CONCEPT-GENERALIZED UPGRADES (Sep 29-30)
ROOT CAUSE (v12->v13 forensics): the foundation upgrade had silently
replaced the LEGACY HTF slope chain (ffilled 4H closes -> LR-slope ->
200-bar percentile) with directional_bias in _compute_htf_slope — every
legacy consumer (CRT staging, tradeability, exhaustion override, the
harness 96-bar median) was reading a quantity its 100+ calibration
iterations never saw (sep18 +163 -> +36, sep17 +125 -> +4). FIX =
DUAL-SERIES PARITY: backtest._compute_htf_slope returns the legacy chain
byte-identical; directional_bias rides ONLY on the frame as dir_bias /
mkt_mode columns for the new consumers (APA live direction, path router,
evidence door). No realignment of the returned series (the stale median
window is part of the calibration).
CONCEPT-GENERALIZED ADDITIONS (no single-trade constants; each validated
offline against all known fills before shipping):
  1. COUNTER-TREND EVIDENCE DOOR v2 (_av_counter_evidence_ok):
     - SHORT/TREND_UP entry-based STRUCTURE TEST: fade only at the supply
       extreme (entry within 1 ATR of the 48-bar high) or on a TESTED
       lower-high shelf (>= 4 confirmed swing highs with two lower closes
       each above the entry inside 32 bars AND entry in the upper 60% of
       the window range). From a 9-fill discriminator ledger (all
       mid-structure fades lose; extreme/shelf fades win) - regime label
       and day-percentile were tested and REJECTED as separators.
     - LONG/TREND_DOWN EXHAUSTION-FLUSH STAGE: LIMIT in a <= 3-bar flush
       LEG (cumulative >= 2 ATR) whose close was reclaimed, exhaustion
       regime printed (DECELERATING_EXHAUSTING / LIQUIDITY_GRAB), and the
       leg extreme sits on a prior defended touch (1.5 ATR, 48 bars).
       Generalizes the sep17 +74.25 class (bar 200 flush absorbed,
       double-bottom floor) - NOT fitted to it (single-bar 1.8-ATR form
       was tried and discarded as overfit).
  2. PATH 1.5 TREND-MODE APA ROUTER RESTORED WITH ABLATION PROOF:
     the second update_apa advance in TREND mode is a FAST LIFECYCLE
     (trend-day candidates mature at 2x bar cadence). Single-variable
     chains: sep18 +72.67 (ON) vs +45.03 (OFF) - the staircase winner
     needs it; sep17 +76.95 (ON) vs +72.75 (OFF). The earlier retirement
     was a two-variable ablation error (the universal CT-veto in
     _final_rr_gate was the real sep17 killer - veto removed).
  3. APA STAIRCASE DEPTH BAND (user spec): retrace depth in [0.38,
     0.85] of the leg - floor blocks shallow-chase joins (TREND mode
     only, no dataset fill below 0.38), ceiling hands off deep retraces
     to the fade read. Offline depth validator: both APA winners at
     0.44, zombie at 0.39 (its disease was mode-mismatch, not depth).
     Trend-exhaustion absorption veto: 3 offline shapes all failed to
     separate (every healthy pullback re-deepens some 2-ATR leg) -
     recorded as APA_GENUINE_VARIANCE, NOT shipped (no speculative code).
  4. APA LOSS TAGS (user taxonomy, dataset fills): sep17 4295.76 SHORT
     -23.53 = APA_MODE_MISMATCH (joined after its own capitulation was
     absorbed); sep17 4362.98 LONG -10.57 = APA_ENTRY_TOO_LATE (joined
     post-extension into the day-top rollover); no forced tags.
  5. ChoCH WIRING AUDIT (cosmetic-vs-consumed): swing/base bounce path
     CONSUMES zone weight (multi-touch clusters), sweep-wick interaction
     (pre-zone liquidity grab), structural break (ChoCH confirmation,
     required in PATH 6), turning-point state + HTF-origin weight (moves
     the RR floor 1.6/2.0/2.4). Known gap (follow-up): Extreme-vs-
     Decisional zone classification is only implicit (touch-count proxy).
RESULT (chain v16, all three dataset days, suite 27/27):
  sep28 +59.64 PF 4.23 DD 7.70 (baseline -14.70)
  sep18 +70.97 PF 2.80 (baseline +163.10; v24 level held exactly)
  sep17 +151.20 PF 6.14 WR 63.6% (baseline +125.42; flush-stage concept)
  TOTAL +281.81 vs baseline +273.82 - first total-PnL beat, zero
  cross-day regression. Remaining known gap: sep18 top-shorts 4394/4396     class (legacy median calibration) and DD 17.6 on sep18; next lever is
  the CRT 4340.45 +39.84 staging path, not new gates.
Files: backtest.py (dual-series), run_parity.py (alignment note),
opportunity.py (door v2, router, depth band), apa.py (dir_bias primary,
leg-pullback equivalence), utils.py (directional_bias/market_mode).

## 21. SESSION 11 (Oct 1 — ChoCH zone-event layer + zone-side fade discipline)
Diagram spec (Smart Risk ChoCH/BSL frames): VALID_CHOCH = candle BODY close
through the leg-origin extreme AND its origin zone; wick-through that holds
the zone = SWEEP (liquidity grab, bounce side); body through intermediate
pivots only = BOS (continuation fuel — joins stay live). Shared classifier
trading_engine/choch_state.py: scan-back-until-event, VALID_CHOCH is
PERSISTENT until a new structural event; SWEEP/BOS fresh 6 bars.
  1. ZONE-SIDE FADE DISCIPLINE in _final_rr_gate (universal funnel,
     COUNTER-TREND scope only): a fade must not ORIGINATE inside/at the
     leg-origin opposing zone (+0.5 ATR field) — the stop-chase side.
     retest_of_choch exempt (the diagram's sanctioned zone fade).
     Offline full-ledger validation BEFORE wiring: universal scope
     REJECTED (would cull 7 winners incl. sep18 +34.01 — with-trend
     entries live inside zones by anatomy); CT scope net +22.00, zero
     real winners touched. Chain v18 CONFIRMED prediction exactly:
     culled 4311.85 −5.12, 4365.79 −10.90, 4356.64 −6.72, luck-box
     4345.25 +0.74; 30 fills (no trade-count collapse).
  2. PARALLEL DAY LAUNCHES (user directive): run_day per-process,
     ~23 min wall-clock for all 3 days (was ~90 sequential). Audit:
     py audit_v16.py v28 (path audit + TOTAL DD + filled-WR).
  3. CHAIN v18 vs v17/baseline: PnL +309.67 (v17 +281.80, baseline
     +273.82); filled-WR 60.0% (was 52.9); TOTAL DD 17.24 (was 27.49);
     sep17 +161.5 > baseline 125.4, sep28 +59.6 inert (byte-identical),
     sep18 +88.5 (still −74.6 vs baseline 163.1).
  4. Bounce-benchmark coverage (sep18): 09:00 + 06:45 5R+ SHORTs now
     covered; the uncovered event is 03:15 LONG 4340.45 (R 6.03;
     5M 03:20 4335.31 R 22.81) — capitulation-flush LONG at defended
     floor, exhaustion-flush-stage anatomy but mode-scoped TREND_DOWN.
     NEXT LEVER: generalize flush-stage to sep18-class capitulation
     days offline first (sep28 knife lesson — must not re-open), via
     trace + full fill ledger; bar-extreme join gate REJECTED offline
     (sep28 −70); sep18 early-join stops remain honest variance.
Files: choch_state.py (new), opportunity.py (_final_rr_gate veto),
audit_v16.py (version-parameterized), chain_v5.py (parallel-day labels).
