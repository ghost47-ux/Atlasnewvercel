# AtlasSignals — two-week probe audit

**Scope:** XAU/USD, 15M decisions, two bounded windows requested by the user:
**2026-09-21 → 2026-09-25** and **2026-11-16 → 2026-11-20**. Every second
closed 15M bar was replayed through the production `prepare_live_context` and
`select_daily_trade`, then filled with the engine's own order type. This is
not a full backtest.

## 1. What the tape did

| | Stored baseline | Corrected fill model |
|---|---:|---:|
| Signals | 27 | 27 |
| Filled | 20 | 18 |
| Missed | 7 | 9 |
| Wins / losses | 14 / 6 | 13 / 5 |
| Win rate, filled | 70.0% | 72.2% |
| Net, price points | +233.95 | **+238.96** |
| Profit factor | 5.99 | **6.62** |
| Max drawdown | 17.87 | 17.87 |

Corrected by window:

| Window | Signals | Filled | W / L | WR | Net | PF | DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16–20 Nov | 14 | 10 | 7 / 3 | 70.0% | +133.37 | 6.41 | 13.32 |
| 21–25 Sep | 13 | 8 | 6 / 2 | 75.0% | +105.59 | 6.91 | 17.87 |

`metrics()` counts a positive EOD as a win and a negative EOD as a loss.
Price-point PnL is one unit, no spread or commission.

## 2. What changed in the engine

### 2.1 Execution parity (the biggest measurement error)

`fast_parity.simulate()` inferred MARKET when a quote was within $5 of the
close. Production does not: `_resting_order()` keeps a deliberate LIMIT/STOP
resting even when it is close. The simulator now accepts the final
`execution_type`; `fast_parity.run_day()` and `probe_replay.py` pass
`_resolve_trade_order_kind(trade)`.

Effect: **4 November and 4 September signals changed.** September fills fell
from 10 to 8, and two old “wins” became honest misses. The old model had been
filling resting retrace limits at the close, one to several points better than
the order. This is the difference between a measurement artifact and an edge.

### 2.2 TP floor was rewriting real targets

`entry_style.tp_floor()` used to replace **any** target closer than 1.5 ATR
with a 32-bar measured move. On 2026-09-22 15:30 it took a 1.57R first pool at
4321.23 and replaced it with 4278.95 — a 6.56R wish — while leaving
`tp_fill_wait` at 4321.23. Live execution uses `tp_fill_wait or take_profit`
for pre-fill “ran to target” checks, so the plan contradicted itself.

The floor now fires only when the target is **both** below 1.5 ATR **and** below
1.2R. A rewritten TP also rewrites `tp_fill_wait`. On the repaired 09-22 replay
the 15:30 plan is E 4334.52 / SL 4342.99 / TP 4321.23 and the monitor reference
is 4321.23. The trade still lost on the stop; the geometry is now honest.

### 2.3 Exhaustion reversal kept the old side’s target

`path_plays._exhaustion_reversal()` copies the old trade and flips it. It
repriced entry/SL/TP but not `tp_fill_wait`, `order_type` or `entry_kind`. On
2026-11-20 19:00 a **LONG** at 3519.21 carried a **SHORT** `tp_fill_wait` of
3435.74 below its entry, and `trader_read` still said SHORT.

It now reprices the fill reference, order fields and the market read for the
new side. The repaired order is LONG 3519.21 / SL 3499.33 / TP 3558.98 /
`tp_fill_wait` 3558.98; it ended +14.07 at EOD.

### 2.4 The shipped read described the builder’s geometry

Every post-selection layer can change side, entry, stop or target, but the
`trader_read` was computed once in the builder. Examples:

- 2026-11-16 08:30: stored `room_r` 0.118, final geometry 1.601.
- 2026-11-20 19:00: stored `room_r` 0.209, final geometry 3.316.
- 2026-09-22 06:30: stored `room_r` 0.450, final geometry 0.250.

`select_daily_trade()` now re-reads the tape after `_final_geometry` against
the order that actually ships. This is annotation, not a gate; it makes
`room_r`, `first_obstacle`, `analysis_warnings` and `htf_bias_at_signal`
describe the executed trade.

### 2.5 “Target through a level” was under-reported

`market_read` treated “target beyond the first level” as a conflict only when
there was less than 1R of room. A 1.5R target through a level was reported
clean. The broad conflict is now `target_through_level` and always raises the
`target_through_obstacle` warning; `no_room` remains the tighter <1R case.
No veto was added.

## 3. The five losses

All five were shorts.

| Time | Path | Entry / SL / TP | Final room | Result |
|---|---|---|---:|---:|
| 09-22 07:30 | FLAG_REJECT | 4317.87 / 4327.27 / 4265.81 | 0.207 | -9.40 |
| 09-22 15:30 | BOUNCE_JOIN | 4334.52 / 4342.99 / 4321.23 | 1.569 | -8.47 |
| 11-16 08:00 | CONTINUATION_ANCHOR | 3852.65 / 3864.36 / 3833.62 | 0.405 | -11.71 |
| 11-16 22:30 | RANGE_FLOOR_RETEST | 3855.64 / 3859.54 / 3849.26 | 1.635 | -3.90 |
| 11-18 09:00 | CONTINUATION_ANCHOR | 3776.31 / 3785.34 / 3757.39 | 0.203 | -9.03 |

Three had the first opposing level 0.2–0.4R away. The 15:30 trade had a 1.57R
level and the original target sat beyond it (the TP-floor repair pulled it back
to the level); the 22:30 range-floor trade had a 3.90 stop inside the rollover
noise. These are chart-visible conflicts, not hidden
data problems.

## 4. The nine misses

All nine were resting orders (LIMIT or STOP).

- **5 TP_CONSUMED** — price reached the target before the retrace limit was
  touched: 09-22 14:00, 09-23 04:30, 09-24 07:00, 11-18 07:00, 11-18 12:30.
- **3 WINDOW_EXPIRED** — 09-23 19:30, 11-16 08:30, 11-18 10:00.
- **1 NEVER_TOUCHED** — 09-25 20:00.

Five of nine had a final `room_r` below 0.5R. That is a **quote-quality**
problem, not a direction problem. Fixing it means re-pricing the entry or
accepting the chase; it is a separate, measurable decision.

## 5. Room to the first level is not a veto

Using the final reads:

- **6 winners made +165.69** with less than 0.5R to the first opposing level.
- **3 losses gave back 30.14** in the same bucket.

A blanket `room_r < 0.5` gate would have removed the edge. The useful trader
statement is narrower: a **continuation short whose target sits through nearby
support** is a break-or-fail bet. The engine warns
(`target_through_obstacle`); it does not price the break. A path-aware brake
needs more than these ten sessions before it is wired.

## 6. Feature / dimension inventory

`probe_inventory.py` builds a real live-context frame (288 bars, 333 columns)
and counts source references for every column. Results:

- **252 columns** have at least one direct string reference in the engine.
- **81 columns** have no direct string consumer. Many are mirrored MTF
  diagnostics (`mtf_1h_*`, `mtf_4h_*`, `mtf_5m_*`) or candle-shape aggregates
  (`body_slope_10`, `avg_fade_*`). Some may be consumed generically or by the
  UI; the inventory records the raw evidence, not a semantic proof.
- Families: Other 128, CRT 52, MTF (29+29+29), Candle 16, SMC 12, OHLC 11,
  HTF 6, Structure 6, Volatility 5, Session 4, Regime 3, Prior day 2, Trend 1.

Artifacts: `ATLAS_FEATURE_INVENTORY.csv` and
`ATLAS_FEATURE_INVENTORY.json`. The CSV is force-included despite the repo’s
blanket `*.csv` ignore rule.

This is deliberately **not** “wire all 81.” A column that exists is not a
signal; each needs a hypothesis and an ablation.

## 7. Bounded production verification

Two days were rerun end-to-end after the repairs, not just re-simulated:

| Day | Signals | Filled | Result |
|---|---:|---:|---:|
| 2026-11-20 | 2 | 2 | +56.18 |
| 2026-09-22 | 4 | 3 | +5.35 |

Both match the corrected baseline day, so the repairs did not change those
decisions. The 09-22 replay confirms the new TP/`tp_fill_wait` pair; the 11-20
replay confirms the reversal no longer carries the old side’s target.

## 8. What was deliberately not shipped

- **No room veto.** It would remove +165.69 of winners to save 30.14 of losses.
- **No volume / order-book / news / spread model.** The feed is OHLC only.
- **No partials, break-even or trailing.** Those need a separate management
  simulation; changing them here breaks before/after comparability.
- **No candidate-thesis comparison refactor.** The selector is still sequential
  first-wins. Converting it is a large behavioral change, not a probe fix.
- **No full backtest.** The two windows are a bounded probe; the other eight
  days were not rerun after the code changes.

## 9. Known but unresolved

- `read_market.no_room` is still annotation-only; it never gates.
- `CONVERT_MIN_DIST` sits before `path_variant`, so the generator’s late output
  can miss the converter (e.g. 11-18 07:00 looked like 0.62 ATR but the
  converter never saw it).
- Post-selection layers still swallow exceptions with bare `except: pass`. The
  new final read is inside the same pattern; failures are silent by design,
  which is good for uptime and bad for auditability.

## 10. Reproduce

```powershell
python probe_replay.py --window nov_last_week --stride 2 --workers 5 --label baseline_nov
python probe_replay.py --window sep_last_week --stride 2 --workers 5 --label baseline_sep
python probe_sim_audit.py
python probe_report.py
python probe_final_read.py
python build_probe_html.py
python probe_inventory.py
python -m pytest -q
```

Tests: **106 passed**. See `ATLAS_PROBE_REPORT.html` for the visual version.
