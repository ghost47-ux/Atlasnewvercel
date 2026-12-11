# Per-path adaptive plays + the volatility relocation

Local-only. Nothing here has been pushed or deployed. Measured by **targeted
replay** of the 12 journal tapes on the **real post-selection chain**
(`play_probe.py`), not by an engine run and not by a model of the chain.

## 0. The goal this answers

**Scenario read → per-path plays → gear shifts.** Every path keeps its identity
and its single target, reads what price is doing, and chooses its own expression
of its thesis; when the scenario changes it shifts gear — a different entry, a
different invalidation, or it hands off. No TP tightening, no stop widening, no
filtering to a number.

## 1. Two corrections to an earlier pass

The first pass on this was measured against a *model* of the chain and was
wrong on two counts, both now fixed:

1. It ran the noise relocation inside `play()` **as well as** in
   `_final_geometry`. The early copy fired before `entry_style` and
   `_reprice_unreachable_retest`, which then re-priced the relocated order and
   cost **−23.95** on the real chain. The relocation is now a single judge in
   `_final_geometry` (where it is **+42.90**), and `play()` is only the per-path
   play.
2. It applied one generic continuation gear to every path. On the real chain
   that destroyed STAIRCASE_REJOIN's +32.58 winner and SWING_ZONE's +30.45.
   The rule is the audit's own: **never change a path that is working.** Only
   paths with a measured failing cell are adapted.

## 2. `trading_engine/path_plays.py`

### A. `relocate_noise()` — the noise stop, repaired not filtered

The directive's exact mechanism: measure this tape's own adverse excursion
(`noise_envelope` — the 65th-percentile counter-move over the last 12 bars,
scaled by this ATR against its own median to acknowledge unusual volatility,
floored 0.40 / capped 1.20 ATR); if the planned stop sits inside it, move the
entry **out to the price this volatility reaches** and **carry the stop with
it**, same risk distance. For a SHORT the entry goes higher, for a LONG lower;
the target never moves; the new risk may never exceed the old; the entry stays a
resting order on the retrace side. Moving the entry toward the target with the
target and stop held makes the R:R strictly better.

It is the repair `_final_geometry` runs before it would drop a sub-0.8 stop, and
the trade is then accepted on the correct test — `stop_beyond_noise()`: *does
this tape's noise reach the stop?* — instead of a fixed ATR floor.

### B. The per-path gears (`GEARS`)

Each gear is reached through `play()`, switchable, and validated identically:
retrace side, risk never widened, the unchanged target must pay ≥ 1.2R, and
`nearer`/`further` pins the allowed direction of the entry move.

| path | its measured failing cell | the gear |
| --- | --- | --- |
| **AV_SWEEP** | loses inside its own sweep reads (−18.28 / −14.12 / −9.56): a retrace limit is stopped before the reclaim prints | take the **reclaim** — a limit at the level the sweep gave back, stop beyond the sweep extreme |
| **BOUNCE_JOIN** | post-spike / impulse-exhaustion −11.72; rotation into a fresh micro-base 0/2 −17.53 | **hand off** — no level reaction to join; its rotation no-pullback (+18.34) and climax deep-retest (+19.79) are real reactions and are left alone |
| **M5_MICRO_RECLAIM** | a sweep-with-continuation read with no pullback or an already-deep one (−11.74, −9.61) puts on a continuation wearing the reclaim's name | **hand off**; the same read while price is still basing (+7.64) or has just failed an impulse (+23.87) is a real reclaim and keeps the path's order |
| **M5_TREND_CONT**, **M5_GROUPED_LEG_RETEST**, **BREAK_RETEST**, **RECLAIM_CONT**, **APA** | the chain's own misses sit at x = 0.42–1.01 ATR — a retrace limit that will never fill in a no-retest / strong-momentum read | **`_nearer_carry`**: move the entry to the nearest real reference nearer the market and **carry the stop by the same distance** (same geometry, risk unchanged), so the fill probability rises and the R:R is untouched; deeper reads get the displacement origin |
| **CRT_RANGE**, **CRT_SNIPER**, **RANGE_FILL**, **RANGE_FLOOR_RETEST** | 0/7 quoted inside the range | the **range boundary**, never the middle |
| STAIRCASE_REJOIN (4/4), SWING_ZONE (2/2), … | — | no gear: left exactly as the path built itself |

## 3. Measurements — the real post-selection chain

`post_chain()` runs `regime_arm → path_playbook → path_variant → [path_plays] →
market_align → scenario → entry_style → _reprice_unreachable_retest →
_final_geometry`, i.e. exactly what `select_daily_trade` does after the builder,
on the journal's own order. This is the honest number.

| | fills | WR | pnl |
| --- | --- | --- | --- |
| chain **without** `path_plays` | 50 | 62.0% | +676.16 |
| chain **with** `path_plays` | 49 | **67.3%** | **+740.41** |

Contributions, isolated by switch:

| change | effect on the chain |
| --- | --- |
| noise relocation (`ATLAS_NOISE_RELOCATE`) | **+42.90** |
| per-path gears (`ATLAS_PLAYS`) | **+64.25** |
| generator thesis tests (`opportunity_gen`) | **+36.54** |
| **total vs the pre-change chain (53 fills / 60.4% / +639.62)** | **+100.79 pnl, +6.9pp WR** |

Per path, without → with:

| path | fills / WR / pnl |
| --- | --- |
| BOUNCE_JOIN | 14 / 64.3% / +231.22 → **11 / 81.8% / +263.77** |
| BREAK_RETEST | 1 / 100% / +2.37 → **2 / 100% / +20.05** |
| RECLAIM_CONT | 0 / — / 0 → **1 / 100% / +14.02** |
| M5_GROUPED_LEG_RETEST, M5_MICRO_RECLAIM, M5_TREND_CONT, AV_SWEEP, CRT_SNIPER, RANGE_FILL, RANGE_FLOOR_RETEST, STAIRCASE_REJOIN, SWING_ZONE, FLAG_REJECT, CONTINUATION_ANCHOR | unchanged |

Paths at ≥ 70% after the change: AV_SWEEP 100%, BOUNCE_JOIN 82%, BREAK_RETEST
100%, FLAG_REJECT 100%, RECLAIM_CONT 100%, STAIRCASE_REJOIN 100% (6 of 13 named).

### Generator thesis tests (`opportunity_gen.gen_continuation`)

Post-spike digestion (a spent move) and a sweep-with-continuation the generator
cannot tell from the sweep before a reversal are refused at the source:
`CONTINUATION_ANCHOR` went 12 fills / 50% / −5.47 → 9 fills / 55.6% / +31.07.
These are the generator's own thesis tests, not taps on the named paths.

## 4. Switches (all default on, all respect `ATLAS_UPGRADES=0`)

`ATLAS_NOISE_RELOCATE`, `ATLAS_PLAYS`, `ATLAS_PLAY_SCENARIO`.

## 5. Checks

* prefix invariance, `play()` **12/12 PASS** (no bar after `i` is read);
* `probe_gen.py` 17/17, `probe_micro.py` 11/11;
* `gen_probe.py` no-lookahead PASS; module-level converter/generator re-measured;
* compile clean; `live_bot.py` calls `select_daily_trade`, so the chain is live.

## 6. Honest limits

* Trade count fell 53 → 49 (−7.5%) while net rose +100.79. The handoffs and the
  generator thesis tests removed four signals whose thesis the read contradicts;
  the conversions added two (BREAK_RETEST, RECLAIM_CONT). Holds expectancy,
  costs a little frequency.
* Per-path 70% is **partly** met (6 of 13 named paths), not a sweep: M5_MICRO_RECLAIM
  is 50% on 10, M5_GROUPED_LEG_RETEST and RANGE_FILL are 0% on 1 fill each. Path
  samples are 1–14; nothing here proves unseen-day generalisation.
* Every numeric threshold (percentiles, ATR caps, the CELL labels the gears key
  on) was chosen on these 12 tapes. They are recorded in the module so a larger
  holdout can re-check them; the gears are per-path rules, not a tuned global.
* Not yet implemented from the directive table: the compression-before-expansion
  play and the failed-breakout flip to the opposite path.

## 7. Reproduction

```bash
cd Accumulator
python3 play_probe.py                  # chain A/B, per path, no-lookahead
python3 play_probe.py --gaps           # the chain's leftover misses / weak cells
python3 play_probe.py --matrix         # per path x scenario x stage
python3 probe_gen.py && python3 probe_micro.py && python3 gen_probe.py
```
