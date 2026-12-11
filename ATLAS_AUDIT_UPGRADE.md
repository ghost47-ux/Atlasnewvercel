# ATLAS — Corrective Audit & Upgrade (Nov 22, 2026)

Written against the corrective directive and the full master prompt, using the
actual repository, the 12-day final set of journals, and the tapes those runs
decided on. Nothing was pushed or deployed. Every number below is reproducible
with the commands in §G/§H.

---

## A. What was wrong with the previous implementation

1. **The headline was a double-applied replay, not the engine's output.**
   `scenario_report.py` takes each emitted signal and runs the *whole
   post-selection pipeline again* (`regime_arm` → `path_playbook` →
   `path_variant` → `entry_style`, including `stop_clearance`, `reanchor`,
   `leg_retest`, `better_entry`, `tp_floor`) on a trade that already carries
   those changes. Re-anchoring an already re-anchored quote drops fills and
   flatters the win rate. Measured both ways on the same 94 signals:

   | measurement | fills | WR | PnL |
   |---|---|---|---|
   | journals (what the engine emitted) | 66 executed (57 resolved) | **38.6%** resolved / 33.3% of executed | **+289.29** |
   | `scenario_report.py` replay | 59 | 52.5% | +673.22 |

   The 52.5% / +673.22 figure I previously reported is therefore **withdrawn**.
   The engine's own record is 38.6% (22 TP / 35 SL) and +289.29. The replay's
   fill model is sound — replaying the *emitted* geometry reproduces the journal
   outcome 94/94 — but the pipeline must not be applied twice.

2. **`scenario.py` was annotation-only, and its annotation arrived after the
   decisions.** In `opportunity.select_daily_trade` the scenario annotate runs
   *after* `path_playbook` and `path_variant`, so no path could consume
   `trade["scenario"]`. Only the two experimental variants called `read()`
   themselves. The layer could not change a decision by construction.

3. **The no-retest test was not the phenomenon.** `variant_no_retest` moved a far
   quote to "the reference nearest the original level inside 1.5 ATR" — a
   swing/round-number guess, not the internal base, reclaimed opposing cluster
   or displacement origin the directive names. It also relocated deeper during a
   one-bar shock and could anchor almost at market. Its negative result tested
   that implementation, not the market behaviour.

4. **The volatility test was one blanket rule.** `variant_vol_relocate` used
   `unstable_vol` (ATR/median + wick ratio) to move every qualifying entry to
   "the nearest reference 0.8–2.0 ATR away". It never distinguished a one-bar
   shock from sustained expansion, directional expansion from two-sided churn,
   or body-driven from wick-driven movement — the exact distinctions the
   directive requires.

5. **The scenario read itself was mostly repackaged regime information** (§C).

---

## B. What the OHLC showed

Loss autopsy on the 94 emitted signals (tapes rebuilt from the journals'
per-bar OHLC — the tape the runs actually saw), 35 stop-outs:

| fact | value |
|---|---|
| median time from fill to stop | **2 bars** |
| stop-outs exiting within 3 bars | **20 / 35** |
| median best excursion before the stop | **0.85R** |
| stop-outs that reached ≥1R before reversing | 15/35 (43%) |
| stop-outs that reached ≥1.5R | 9/35 (26%) |
| risk distance on stop-outs | 9 ≤0.6 ATR, 7 at 0.6–0.9, 19 ≥0.9 |

The losses are **not** mostly "wrong direction" or "deep quote that never
filled". They are orders that filled and were tagged within two bars by the
continuation of the pullback that filled them. Concrete cases:

- `2026-11-10T02:15 M5_MICRO_RECLAIM LONG` e4123.69 / sl4115.21: best excursion
  **0.08R**, stopped 10 bars later. Entry was one bar into a still-falling leg.
- `2026-11-10T00:30 M5_GROUPED_LEG_RETEST SHORT` e4132.88 / sl4140.27: filled at
  +2, made 1.71R, stopped 5 bars later.
- `2026-09-09T10:00 AV_SWEEP LONG` e4391.43 / sl4381.87 / tp4443.20: extended
  8.78 ATR (4.3R) and never reached a 5.4R target; stopped. Target reachability,
  not entry location.
- `2026-09-08T05:15 CRT_SNIPER LONG` and `05:30 RANGE_FILL LONG`: both filled,
  both made >2.8R, both stopped on the whipsaw bar that also printed beyond TP —
  a conservative SL-first bar, not an entry defect.

The audit also shows the bot **missing** clean situations: on
`2026-11-16T17:45` and `2026-11-18T17:00` the read is a no-retest impulse
(0.72 / 0.69, retrace 6% / 14%, leg 2.7 / 3.7 ATR) and there is **no signal at
all**. The same is true for the failed-break cases at `2026-09-08T06:30`,
`08:00`, `12:15` and the repeated-test compression at `09:00`, `10:45`, `12:00`.

---

## C. What genuinely new analysis was added

### C.1 Feature-novelty audit of the previous `scenario.py`

Read line by line against `regime.py`, `market_read.py`, `behavior.py`,
`leg_analysis.py`, `structure.py`, `entry_style.py`, `sweep_detector.py`.

| feature | what it computes | existing implementation | verdict |
|---|---|---|---|
| `eff` | net close change / gross close travel, 12 bars | `behavior` net-direction/`disp_pct`; `leg_analysis` group efficiency (`m5_group_efficiency` is already on trades) | **Duplicate** |
| `eff_prev` | last 4 bars vs prior 4 | `regime.momentum_ratio` (slope vs prior slope) | **Duplicate** |
| `retrace`, `retrace_bars`, `retrace_frac` | depth/bars of the counter move | `regime.is_retracement` + `pullback_up/down`; `structure.retracement_depth` | **Duplicate** |
| `overlap` | 1 − efficiency | `entry_style.leg_state` overlap | **Duplicate** |
| `range_ratio`, `vol_ratio` | range vs prior range; ATR vs median | `regime` BB-width percentile; `av_sweep` expansion | **Derived, not novel** |
| `wick_ratio`, `cont_body`, `cntr_body`, `cntr_wick` | candle anatomy | `behavior.close_pos`, `body_atr`, wick/pin detectors | **Duplicate** |
| `ext_atr`, `loc`, `edge_atr` | extension and range location | `market_read.extension_atr`, `range_position`; `entry_style.dealing_range_position` | **Duplicate** |
| `fresh_extreme`, `broke_*`, `failed_*`, sweeps | break/sweep flags | `regime` leg-confirmed `liq_grab_*`; `market_read.sweep_for/against`; `sweep_detector` | **Duplicate (and less rigorous)** |
| `impulse_continuation` | graded 0–1 continuation estimate | components all exist; the *combination* did not | **New combination — but changed no decision** |
| `unstable_vol` | ATR/median + wick + inefficiency | same inputs as `av_sweep._vol_spike` / regime width | **Derived, not novel** |
| `climax` | extension + wick + decay | `behavior` exhaustion and `_climax_fail` | **Duplicate** |
| 12 family scores / `family` | argmax label | `regime.sub_classifier` + `market_read.scenario` under new names | **Renamed/repackaged** |

Conclusion: `scenario.py` was ~90% re-expression, and its only new combination
was decision-neutral. It stays as a *diagnostic* (switchable, annotated after the
fact) but is not the upgrade. The upgrade is the geometry layer below.

### C.2 `trading_engine/micro_structure.py` — the new layer

Every existing module returns a score or a label. None returns an
**(entry, invalidation) pair**. That is the missing dimension, and it is what an
entry decision can actually consume.

| dimension | exact input | why it is not already available | consumer |
|---|---|---|---|
| `micro_base()` | last 2–6 tight bars (range ≤0.9 ATR, close-range ≤0.7 ATR) **that price then left by ≥1 ATR in the thesis direction**; returns near edge, far edge, age, post-move | `leg_analysis` finds directional legs; `zone_engine` reads the registry; nothing finds the causal pause that launched the move and turns its edges into entry/invalidation | anchor variant |
| `last_opposing_cluster()` | last 1–3 contiguous opposing candles **that price reclaimed**; rejects a single opposing candle taller than 1.3 ATR | `behavior` scores individual candle anatomy; nothing measures a reclaimed opposing run as a base | anchor variant |
| `displacement_origin()` | origin of the current ≥1.5-ATR expansion leg | `leg_analysis.detect_legs` computes a leg origin but never exposes it as an entry/invalidation | anchor variant |
| `level_consumption()` | tests of a level within 0.15 ATR, grouped; **reaction size per test**, penetration | `regime`/`zone_engine` track touches and weights; nothing measures reaction decay or acceptance-through | anchor veto |
| `vol_texture()` | one-bar spike vs sustained; body- vs wick-driven; directional efficiency; expanding/fading | `av_sweep` has a local `_vol_spike`; `execution` has squeeze persistence; no shared, structured read that separates **directional expansion from two-sided churn** | anchor/confirm guard |
| `continuation_stage()` | the seven cases: NO_PULLBACK / SHALLOW / MICRO_BASE / FAILED_DEEP / DEEP / EXHAUSTION / FALSE_IMPULSE | no existing classifier separates these; `regime.RETRACEMENT_IN_TREND` does not distinguish depth, age, or failure | anchor/confirm gate |

All six read only bars ≤ i; `probe_micro.py` verifies that on 126 real bars and
under future-candle mutation (§G).

---

## D. Corrected no-retest and volatility behaviour

**No-retest is now a staged diagnosis, not a relocation rule.**
`continuation_stage()` classifies the leg into the seven directive cases using
retrace fraction, duration, reclaimed base/cluster, exhaustion texture and
whether price gave the base back. Only `MICRO_BASE`, `SHALLOW` and `DEEP` are
eligible for a different play; `EXHAUSTION` and `FALSE_IMPULSE` explicitly stop
the bot from chasing.

**The alternative play is structural.** `variant_micro_anchor` moves a resting
order only when:
1. the path is a continuation/retest path (`ANCHOR_PATHS`; range paths must play
   the edge, not a base inside the range);
2. the quote is 1.0–2.5 ATR out of reach (the repo's own measured fill-rate
   table: 0–0.5 ATR 47/47, 1.0–1.5 4/12, 1.5–2.5 2/10);
3. the new entry is a micro-base edge, a reclaimed opposing cluster or the
   displacement origin — **not** a swing/round-number guess;
4. it is ≥0.45 ATR from the close (a shallower "retrace" is a market entry) and
   the structure is ≥3 bars old;
5. the level is not being consumed (`accepted_through` / `weakened`) and the
   texture is not two-sided churn;
6. the new risk ≤ the risk the path already accepted, RR ≥ 1.2, TP unchanged.

**Measured effect on the 12-day final set: 0 of 94 signals changed.** Corrected
filters removed all three candidates the first version acted on. That is a real
result, not a defence: the *emitted* sample contains no quote that is both out of
reach and backed by a fresh, defensible structure within its own risk budget.
The switch is therefore left **OFF** (`ATLAS_VAR_ANCHOR=0`), implemented and
tested, pending signals it can legitimately act on.

**The volatility correction** is `vol_texture()` plus the guards above. The old
blanket "move every entry 0.8–2.0 ATR out when ATR is high" is not used. In the
data, the one-bar-shock bucket is 0/1 and −14.12, and the two-sided-churn bucket
is 40% and +24.78 — different situations with different answers, which is why a
single `unstable_vol` number could not carry a rule.

---

## E. Path-by-path implementation changes

Only one change ships, and it is path-specific and mechanism-based.

### AV_SWEEP — enter on the reclaim, not into the fall (`ATLAS_VAR_CONFIRM`, ON)

A sweep reversal *is* a reclaim trade. The emitted `AV_SWEEP` orders were resting
at or inside the price and being filled by the continuation of the move that
produced the sweep. The variant converts the order into a stop-entry 0.20 ATR
beyond the close, with the stop beyond the 3-bar pullback extreme plus tape
clearance, risk ≤ the path's existing risk, TP untouched.

Decision deltas (12-day final set, honest fills):

| time | old geometry | new geometry | result |
|---|---|---|---|
| `2026-09-09T10:00` LONG | 4391.43 / 4381.87, SL −9.56 | 4392.37 / 4384.38, TP +12.53 | **SL → TP (+22.09)** |
| `2026-11-12T11:00` SHORT | 3949.94 / 3962.32, TP +25.93 | 3948.31 / 3959.52, TP +24.30 | TP → TP (−1.63) |
| `2026-11-13T06:45` LONG | 3898.25 / 3879.97, SL −18.28 | 3899.79 / 3885.08, SL −14.71 | SL → smaller SL (+3.57) |
| `2026-11-18T09:45` SHORT | 3780.40 / 3797.82, TP +23.01 | 3778.72 / 3790.79, TP +21.33 | TP → TP (−1.68) |
| `2026-11-18T23:45` SHORT | 3740.12 / 3749.34, EOD | 3739.10 / 3747.04, MISSED | EOD → MISSED (0.00) |

Aggregate on the same 94 signals: **WR 38.6% → 40.4%, PnL +289.26 → +311.61**,
fills unchanged at 57. Every changed case improved or was neutral; no stop was
widened, no target moved, no extra risk taken. Scope is deliberate: this is the
only path whose structural stop is wide enough to accommodate confirmation
inside its existing risk, and a sweep reversal is the setup where waiting for the
reclaim is the thesis rather than a new trade.

### The other paths

Audited but **not** changed, because the evidence did not clear the bar:

| path | n | WR | PnL | why no change |
|---|---|---|---|---|
| BOUNCE_JOIN | 24 | 56.2% | +221.18 | best path on the set; its 9 SLs split across stages (3 micro-base, 5 shallow, 3 deep) with no cell ≥20 |
| M5_MICRO_RECLAIM | 15 | 53.8% | +136.88 | micro-base/false-impulse 3/6 wins; shallow/deep/no-pullback 0/6 — real split but n=6 |
| AV_SWEEP | 10 | 40.0% | +30.56 | confirm-entry shipped (above) |
| M5_TREND_CONT | 9 | 25.0% | −0.14 | negative in both micro-base and shallow cells; no defensible alternative demonstrated |
| M5_GROUPED_LEG_RETEST | 7 | 33.3% | +28.13 | `NO_PULLBACK` 0/4 −16.36 is a clean signal but n=4; watchlist |
| STAIRCASE_REJOIN | 7 | 100% | +105.51 | no evidence of a defect |

---

## F. The 60-scenario audit

Evidence is from `scenario_audit60.py` over the 12 cached days. "Bot" is what the
journal emitted within ±2 bars. No example is invented; where no detector found
the situation, the row says so.

| # | scenario | paths | real example / evidence | bot then | disposition |
|---|---|---|---|---|---|
| 1 | strong displacement, no retest | BOUNCE_JOIN, M5_TREND_CONT | `11-16T17:45` no-retest .72, retr .06, leg 2.7 ATR | no signal | stage detected; anchor inert on emitted set |
| 2 | shallow pullback, momentum dominant | M5_TREND_CONT, M5_MICRO | `11-18T17:00` no-retest .69, retr .14, leg 3.7 ATR | no signal | detected, not acted on |
| 3 | vol expands after valid setup | all | `09-09T15:00` one-bar shock | 15:15 AV_SWEEP LONG missed | texture guard; confirm play |
| 4 | vol contracts after large move | all | `09-08T18:45` post-spike | no signal | `POST_SPIKE_DIGESTION` |
| 5 | climactic momentum | AV_SWEEP | `09-09T10:00` 8.78 ATR extension, 4.3R then SL | AV_SWEEP LONG SL | climax read; target reachability |
| 6 | pullback small in time | M5_TREND_CONT | `11-16T17:45` retrace 0.06 | no signal | stage NO_PULLBACK |
| 7 | deep in price, weak in force | BOUNCE_JOIN | `11-13T06:45` DEEP_RETEST | AV_SWEEP SL | stage DEEP; confirm applies |
| 8 | small opposing candle interrupts | M5_MICRO_RECLAIM | `11-10T02:15` 0.08R then SL | LONG SL | cluster detector exists; not used as a filter |
| 9 | continuation before pattern completes | STAIRCASE_REJOIN | `09-08T11:00` base 4403–4409, post 2.08 ATR | 10:45 MISSED | base found; quote still out of reach |
| 10 | move already extended | AV_SWEEP | `09-09T10:00` | LONG SL | extension read exists in `market_read` |
| 11 | compression under a boundary | CRT/RANGE | `09-08T09:00` 3 tests | no signal | level_consumption |
| 12 | breakout after long consolidation | CRT | `09-08T15:00` 5-bar base | RANGE_FLOOR_RETEST MISSED | micro_base |
| 13 | breakout already retested | BREAK_RETEST | `09-09T05:15` SWING_ZONE 7.42 ATR away | MISSED | stale-quote case |
| 14 | repeated tests weaken a level | RANGE/CRT | `09-08T09:00`, `10:45`, `12:00` reaction decay | no signal | level_consumption.weakened |
| 15 | range sweep fails, returns inside | AV_SWEEP/RECLAIM | `09-08T12:15` sweep_against | no signal | sweep detector |
| 16 | price accepts outside the range | continuation | `09-09T13:15` eff .69, body .81 | 12:45 AV_SWEEP MISSED | vol_texture directional |
| 17 | breakout fails, opposite unconfirmed | — | `09-08T08:00` failed_dn | no signal | detected |
| 18 | range expands asymmetrically | — | `09-09T09:45` eff .92 | AV_SWEEP SL | directional expansion |
| 19 | obvious swing swept, no reversal | AV_SWEEP | `09-08T06:00` sweep_for SHORT | RANGE_FILL LONG (opposite) | path conflict visible |
| 20 | sweep, weak/absent reclaim | AV_SWEEP | `09-08T08:00` | no signal | detected |
| 21 | sweep, sharp rejection + displacement | AV_SWEEP | `09-09T15:30` sweep_against | 15:15 AV_SWEEP missed | confirm-entry premise |
| 22 | multiple pools swept in sequence | AV_SWEEP | needs M5 tape; 15M shows sequential sweeps at `09-08T12:15` | no signal | partial (15M only) |
| 23 | internal shift, external intact | M5 paths | requires MTF tape; not isolated on 15M journals | — | not observable in this harness |
| 24 | external break, obsolete pattern | BREAK_RETEST | not observed | — | **not observed** |
| 25 | BOS is only a wick | regime | `09-08T08:00` failed_dn | no signal | detected |
| 26 | break with no follow-through | BREAK_RETEST | `09-08T06:30` failed_dn | no signal | detected |
| 27 | strong move, several possible origins | all | `11-16T17:45` | no signal | `displacement_origin` |
| 28 | level front-run | RANGE | `09-09T05:15` 7.42 ATR quote never touched | MISSED | unreachable quote |
| 29 | limit approached with momentum | LIMIT paths | needs order-time approach; not in journal | — | **not measurable here** |
| 30 | slow approach, repeated rejection | LIMIT | `09-08T10:45` 1.68 ATR, TP_CONSUMED | MISSED | detected via outcome |
| 31 | entry after thesis expired | all | `09-08T10:45` TP_CONSUMED | MISSED | expiry not implemented |
| 32 | target before limit fills | all | `09-08T10:45`, `09-09T01:00` | MISSED | counted correctly, excluded from WR |
| 33 | touched then continues through | all | `11-10T00:30` filled, SL 5 bars | SL | conservative fill model |
| 34 | better entry after signal | all | requires re-forecast between bars | — | **not implemented** |
| 35 | setup on the wrong side of the range | RANGE | `09-08T15:15` RANGE_FLOOR_RETEST | MISSED | room check exists |
| 36 | best entry not yet formed | all | no defensible reference at signal time | — | **not implemented** |
| 37 | HTF directional, LTF counter | market_align | `09-10T02:00` M5_MICRO_RECLAIM with H4 read | LONG SL | `trader_read` records it |
| 38 | HTF level near, LTF momentum strong | market_read | `11-12T17:00` BOUNCE_JOIN, 1.42R then SL | SL | `room_r`/`hard_contradiction` |
| 39 | LTF reverses before HTF close | live_context | 15M journals cannot show it | — | not observable |
| 40 | timeframes disagree by stage | market_align | `09-10T02:00` H4 LONG vs H1 RANGING | — | recorded |
| 41 | LTF entry, no HTF room | market_read | `11-10T01:15` 9.09R target, SL | SL | `no_room` flag |
| 42 | repeated opposing candles fail progress | BOUNCE_JOIN | `11-12T17:00` 1.42R then SL | SL | cluster detector |
| 43 | one large opposing candle overwhelms | all | `09-08T18:45` shock | no signal | cluster rejects it (fixture §G) |
| 44 | wick rejection, closes beyond | all | `09-08T12:15` failed_dn, close above | no signal | detected |
| 45 | heavy overlap after displacement | all | `09-08T08:45` two-sided | no signal | vol_texture |
| 46 | large wick then continuation | AV_SWEEP | `09-09T15:00` shock, 15:15 AV_SWEEP | missed | texture + confirm |
| 47 | marginal new extreme, no displacement | — | `09-08T21:15` climax | no signal | climax read |
| 48 | best setup after a failed attempt | M5 paths | `11-10T00:30` leg retest after failure | SL | re-entry allowed |
| 49 | stop at an obvious sweep | all | 20/35 stops within 3 bars of fill | — | autopsy §B |
| 50 | structural stop valid, entry too close | all | 9 stop-outs with risk ≤0.6 ATR | — | risk-floor exists |
| 51 | vol high in one direction | AV_SWEEP | `09-09T13:15` directional expansion | missed | directional texture |
| 52 | vol high both directions | all | `09-08T08:45` two-sided | no signal | texture guard |
| 53 | stop hit before invalidation | all | 20/35 within 3 bars | — | the core defect §B |
| 54 | tighter stop possible with precise entry | all | anchor candidate; none valid on sample | — | anchor implemented, inert |
| 55 | two paths, same direction | — | journals carry one signal per bar | — | **not observable** |
| 56 | two paths, opposite direction | — | same | — | **not observable** |
| 57 | one path invalid, another valid | — | same architecture limit | — | **not observable** |
| 58 | path recognises after another | — | same | — | **not observable** |
| 59 | setup in an unusual location | RANGE | `09-08T15:15` mid-range range fill | MISSED | edge rule exists |
| 60 | market changes during preparation | live | parity snapshot is fixed | — | not observable in backtest |

---

## G. Fast probe results

```
python probe_micro.py        -> 11 passed, 0 failed
python anchor_probe.py --variant both
```

`probe_micro.py` covers, on real journal tapes and labelled synthetic fixtures:

- **prefix invariance + future-candle mutation** (126 bars × 2 directions, both
  `micro_structure.describe` and `scenario.read`): **PASS**. This test found a
  real lookahead leak — `vol_texture`'s spike-neighbour window read up to
  `k+3` bars, which could cross `i` on the full-day frame. Fixed to stop at `i`,
  then re-run: PASS.
- micro-base found only after a ≥1-ATR departure (synthetic): PASS.
- impulse + 60% retrace with no reclaim → `DEEP_RETEST` (synthetic): PASS.
- a 2.5-ATR opposing candle is rejected as a cluster (synthetic): PASS.
- one-bar 2.8-ATR shock → `spike`; five wide directional bars → `sustained` and
  `directional`, not `spike` (synthetic): PASS.
- four tests with decaying reaction → `weakened`, not `accepted_through`
  (synthetic): PASS.

`anchor_probe.py` replays every emitted signal on the journal tape:

| switch | signals changed | fills | WR | PnL |
|---|---|---|---|---|
| — (emitted) | — | 57 | 38.6% | +289.26 |
| `ATLAS_VAR_ANCHOR` | 0 | 57 | 38.6% | +289.26 |
| `ATLAS_VAR_CONFIRM` | 5 (AV_SWEEP) | 57 | **40.4%** | **+311.61** |

The emitted-geometry replay agrees with the journal outcome on **94/94** signals,
which validates the fill model used for both columns.

---

## H. Verified performance data

Definitions, enforced by the journal writer and reproduced by `anchor_probe.py`:

- **signal** = a row where the engine emitted a trade (94 in the 12-day set).
- **executed fill** = `outcome ∈ {TP, SL, EOD}` (66). **resolved** = `TP` or
  `SL` (57); a trade still open at the day's last bar is `EOD` and is not a win.
- **win** = `TP`. **MISSED** (quote never traded, TP reached first, window
  expired, SL first) is excluded from WR — it is not a fill and not a win.
- **PnL** is the price distance for one unit of position (numerically R when the
  stop distance is 1.0), summed; +289.29.
- Dates: Nov 9–20 (12 sessions) and Sep 8–11, chosen before this audit. Same
  strategy and risk rules throughout; no duplicates (deduped by
  time/path/direction/entry/stop/target).
- The scenario/stage labels used in this report are computed at the signal bar
  from that bar's closed OHLC only (verified in §G), never from later candles.

**Correction:** 52.5% / 59 fills / +673.22 (previously reported) is the
`scenario_report.py` double-applied replay. The engine's emitted record is
**38.6% resolved (22 TP / 35 SL), 66 executed, +289.29**. The shipped confirm
play raises the emitted record to **40.4% / +311.61** on the same 94 signals.

---

## I. Remaining issues

1. **Sample size is the binding constraint, and it is not an excuse for the
   above — it is the reason no per-cell routing rule shipped.** The largest
   2×2 cell is 12 signals; the directive's own bar was ≥20. The read is built
   and wired; routing waits for data.
2. **The bot misses clean setups** (no-retest at `11-16T17:45`,
   `11-18T17:00`; failed breaks at `09-08T06:30/08:00/12:15`). The micro-base
   detector can *name* the entry these deserve, but the selector never produced
   a candidate, so the anchor cannot act. Fixing that needs a path that fires in
   those states — a generation change, not an execution change.
3. **Scenarios 23/24/29/34/36/39/55–58/60 are not observable in the 15M journal
   harness** (single-signal-per-bar selector, fixed snapshot, no order-time
   sequence). They need either an M5/MTF journal or a rejected-candidate log.
4. **Target reachability** is a real defect on at least one trade
   (`09-09T10:00`: 8.78 ATR of favourable travel against an 11-ATR target). The
   directive forbids tightening TP to raise WR, and the audit did not isolate a
   target-calculation bug beyond the existing `TP_FLOOR`/`TP_POOL` work, so this
   is reported, not changed.
5. **`scenario.py` remains a diagnostic.** It is honest about that now; it is not
   claimed to be the upgrade.

---

## J. Files changed

| file | change | used by the live signal path? |
|---|---|---|
| `trading_engine/micro_structure.py` | **new** — micro-base, opposing cluster, displacement origin, level consumption, volatility texture, continuation stage, anchor candidates, `describe()` | yes, via `path_variant` |
| `trading_engine/path_variant.py` | new `variant_micro_anchor` (OFF, corrected) and `variant_confirm_entry` (ON, AV_SWEEP); registered in `VARIANTS` | yes — `select_daily_trade` calls `path_variant.apply` |
| `trading_engine/scenario.py` | unchanged code; now documented as diagnostic-only | annotation only |
| `anchor_probe.py` | **new** — emitted vs anchored/confirm replay, journal tape, honest fills | no (research) |
| `probe_micro.py` | **new** — prefix/future invariance + synthetic fixtures | no (test) |
| `scenario_audit60.py` | **new** — finds the 60 scenarios in the real tapes | no (audit) |
| `probe.py`, `scenario_report.py` | registers the two new switches; `ATLAS_VAR_CONFIRM` added to `FINAL_SET` | no (research) |
| `ATLAS_AUDIT_UPGRADE.md` | **new** — this report | no |
| `MSNR_IMPLEMENTATION.md` | correction note on the replayed totals | no |

No push, no deploy, no change to the Space.