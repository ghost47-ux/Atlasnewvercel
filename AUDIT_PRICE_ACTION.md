# Adaptive trading-intelligence implementation — evidence record

Scope: `Accumulator/` at `ef6d238` (local only; nothing pushed or deployed).
Tapes: `results/nov16_20` (5 days), `results/unseen_oct` (4), `results/sept_base` (3)
— 12 days, 918 decision bars. Honest fill model: `fast_parity.simulate`
(MARKET at the close, LIMIT/STOP only when a later bar trades the level, TP never
on the fill bar, SL beats TP inside a bar, 8-bar ledger).

Everything below is measured. Where a change failed its measurement it is
reported as failed and is not shipped on.

---

## A. What already existed, and what this turn added

| Component | State at start | Action this turn |
|---|---|---|
| `scenario.py` — family, efficiency, retrace fraction, vol ratio, sweeps | Implemented, live via `scenario.annotate` | Used as evidence; unchanged |
| `structure_read.py` — swing sequence → side, failed-retest geometry, rotation/live-extreme/trigger-retrace judges | Implemented, live in `path_plays._settle` | Unchanged |
| `path_plays.py` — per-path gears, near-carry, pause-break, exhaustion reversal, re-entry conversion | Implemented, live | **Extended**: pullback-timing judge + tape-read annotation |
| `entry_style.py`, `entry_intel.py` — entry location, reachability, fill balance | Implemented, live | Unchanged |
| `regime_arm.py`, `path_variant.py`, `path_playbook.py` | Implemented, live | Unchanged |
| Pullback **character** (force decay, pause, rejection, reclaim, completion state) | **Absent** — only depth existed (`scenario.retrace_frac`) | **Added**: `price_action.pullback()` |
| Directional progress **per attempt** (diminishing pushes) | **Absent** — `eff` measures net/gross only | **Added**: `price_action.pushes()` |
| Exhaustion vs **pause** discrimination | Partial (`scenario.climax`, `progress_decay`) | **Added**: `price_action.exhaustion()` with 5 evidence items |
| **Dynamic level state** (fresh/defended/weakening/swept-accepted/invalidated) | **Absent** — `key_level_registry` stores prices, not state | **Added**: `price_action.levels()` |
| **Volatility texture** (shock vs expansion vs two-sided vs compression) | Partial (`vol_ratio`, `range_ratio`) | **Added**: `price_action.vol_texture()` |
| **Candidate census** | Absent | **Added**: `candidate_census.py` + hook in `_final_rr_gate` (observation only) |
| Missed-displacement scan | Absent (previous work counted unfilled orders) | **Added**: `pa_audit.py` independent causal scan |
| Pullback-completion **generator** for bars with no named setup | Absent | **Added**, measured **negative**, default **OFF** |

---

## B. Canonical counts (one definition each)

| Metric | Value |
|---|---|
| Emitted signals | 92 |
| Filled trades | 64 |
| TP-resolved | 20 |
| SL-resolved | 35 |
| EOD / other | 9 |
| Missed orders (never filled) | 28 |
| **TP/SL-resolved win rate** | **36.4%** (20/55) |
| **Win share of all fills** | **31.2%** (20/64) |
| PnL, engine orders | +119.32 |
| PnL, play layer | +385.71 |
| PnL, full post-selection chain | +405.46 (39 fills, 64.1%) |

Previous reports mixed the two win-rate denominators (33% vs 37.5%). Both were
"correct" for their own denominator; the 36.4% figure above is TP/SL-resolved
and the 31.2% is share-of-fills. They are never interchangeable.

## C. Dead-on-arrival, recomputed independently from OHLC

Measured from the bar after the fill to the exit, MFE in R against the planned
risk (not from the journal's own `outcome` dict):

| Measure | Value |
|---|---|
| Losers | 35 |
| Never reached one third of planned reward | **29 (83%)** |
| Median MFE / planned reward (losers) | 0.06 |
| Median MFE in R (losers) | 0.14 |
| Reached +0.5R before stopping | 12 (34%) |
| Median bars to exit (losers) | 3 |
| Median MFE in R (winners) | 2.07 |
| Median bars to exit (winners) | 6.5 |

The earlier figure of "median 20% of reward" included the fill bar's own
excursion; excluding the fill bar (the honest window) makes the dead-on-arrival
effect **stronger**, not weaker. Direction was not the failure: 34% of losers
did reach half a risk in favour before dying.

## D. Root causes, verified against the tape

**D1 — the fill, not the side (verified).** 29 of 35 losers never traded a third
of their reward. The stop is structurally placed (beyond the level that
invalidates the idea) and correct; the entry was reached before the reaction
the path was waiting for.

**D2 — a completed pullback is the good cell; a bare rejection wick is not
(verified, and the reason no geometry repair exists).**

| Pullback state at the signal bar | n | WR | PnL |
|---|---|---|---|
| COMPLETE_UNCONFIRMED (reclaim of the counter-leg extreme) | 17 | 52.9% | +112.31 |
| NO_LEG (no pullback to read) | 26 | 38.5% | +74.69 |
| INVALIDATING (>62% given back) | 6 | 33.3% | −9.17 |
| **REJECTING (wick only, no reclaim)** | **10** | **20.0%** | **−54.74** |
| ADVANCING (still travelling) | 4 | 0.0% | −15.02 |

**D3 — the REJECTING cell admits no admissible repair (verified three ways).**

1. *Rest the quote inside the wick, stop beyond the wick*: REJECTING stays
   −20.51 / −23.45 / −29.97 at 35/50/65% wick fractions. The fills that arrive
   are the failures — a wick entry selects for continuation of the counter-move.
2. *Confirmation entry (stop-order through the rejection bar's extreme)*:
   **refused by the house no-widening rule in 100% of cases** — a confirmation
   above the bar's high is always more risk than the plan's own risk.
3. *Require the reclaim* is what `COMPLETE_UNCONFIRMED` already is (D2): the
   same bar with a reclaim is a +52.9% cell, without one it is 20%. The
   distinction is real, and it is already in the tape — the losing trades are
   the ones that entered before the reclaim existed. Turning that into a
   "wait for the reclaim" order is a different trade with more risk, which the
   risk rules forbid. This is reported as **open**, not papered over.

**D4 — entries at a consumed level are not the problem (verified).**

| Level state at the entry price | n | WR | PnL |
|---|---|---|---|
| SWEPT_RECLAIMED | 12 | 41.7% | +47.55 |
| DEFENDED | 9 | 33.3% | +35.98 |
| FRESH | 5 | 60.0% | +30.26 |
| No level within 0.30 ATR | 38 | 34.2% | +5.53 |

`swept-and-reclaimed` is the strongest cell in the sample, which validates the
existing sweep/reclaim design rather than contradicting it. No change made.

**D5 — level classification defect found and fixed.** The first version of
`levels()` counted acceptance only on bars whose extreme touched the level, so
`ACCEPTED` was unreachable (a bar can close through a level without printing
inside the tolerance). Fixed to count closes after the level formed.

**D6 — exhaustion classification defect found and fixed.** A monotone grind
printing a new extreme every bar was labelled `PAUSE`, because compression alone
was treated as a pause. A pause is now compression *without progress*
(2-bar net move ≤ 0.50 ATR), and an extending leg is never exhaustion or pause.

## E. Missed displacement (independent of emitted signals)

Causal scan at every bar, both directions, using only data at/before the bar:
intact leg ≥1.5 ATR, pullback `PAUSING/REJECTING/COMPLETE_UNCONFIRMED`,
completion ≥0.55, entry at the completion shelf, invalidation beyond the
counter-leg's extreme, single target = leg extreme or its 0.5-span projection,
risk 0.35–2.2 ATR, RR ≥1.2. Deduplicated by 4 bars per direction.

| Unique opportunities | 15 |
|---|---|
| Outcomes | 6 TP / 7 SL / 2 EOD |
| TP share of resolved | 46.2% |
| PnL | +59.65 |
| Median favourable displacement | 2.40 ATR |
| Median RR | 1.64 |
| By state | COMPLETE_UNCONFIRMED 10, REJECTING 5 |
| By direction | LONG 12, SHORT 3 |

Funnel (bar-directions rejected): still advancing 442, retracement not complete
356, invalidating 154, risk outside budget 122, no leg 52, losing force 9.

Representative rows:

| Time | Dir | State | Causal entry | Invalidation | Target | Outcome |
|---|---|---|---|---|---|---|
| 2026-09-08 03:15 | SHORT | REJECTING | 4431.89 | counter-extreme +0.30 ATR | leg extreme | TP +20.40 |
| 2026-11-16 07:30 | LONG | COMPLETE_UNCONFIRMED | 3855.00 | 3850.7 | 3868.5 | TP +29.93 |
| 2026-11-18 21:45 | LONG | COMPLETE_UNCONFIRMED | 3725.23 | 3719.8 | 3738.0 | TP +14.28 |
| 2026-11-18 10:45 | LONG | COMPLETE_UNCONFIRMED | 3772.41 | 3764.1 | 3785.0 | SL −17.53 |

**Implementation of these opportunities — and the honest result.** A
`PULLBACK_COMPLETION` generator was wired at the live no-signal hook
(`path_plays.play(None, …)`), with the invalidation cleared 0.30 ATR beyond the
counter-leg extreme. Run as a blanket generator over all 918 bars:

| Variant | Fills | WR | PnL |
|---|---|---|---|
| No dedup | 166 | 29.5% | +28.20 |
| One trade / 5 bars / direction | 72 | 29.2% | **−39.27** |

Per day it is not a small-sample curiosity but a regime: +114.27 (Nov 19) next
to −135.65 (Nov 20) and −47.90 (Nov 17). The 15-case sample was **not
representative**, and a generator that fills every quiet bar is not an
improvement. It is therefore shipped **OFF** (`ATLAS_PULLBACK_CONT=0`), wired so
the measurement is reproducible. Reported as negative evidence, not as progress.

## F. Candidate census — do real alternatives coexist?

`candidate_census.record()` is hooked into `_final_rr_gate` (every path's
candidate passes through it) and is inert unless `ATLAS_CANDIDATE_CENSUS=1`.
The probe (`pa_census.py`) additionally rebuilds the independent expressions
available at each signal bar.

| Bars with ≥2 viable independent candidates | 14 / 92 (15%) |
|---|---|
| Chosen candidate was the best available | 51 / 92 |
| Oracle headroom (best − chosen, fills only) | **+64.44 over 3 bars** |

Per conversion, if it had been taken instead: `CHOSEN` 54 fills +385.71;
`PULLBACK_COMPLETION` 20 fills +62.85; `STRUCTURE_SIDE` 2 fills +21.17.
Head-to-head on the 20 bars where both existed: pullback-completion better on 3
(+64.44), worse on 7 (−183.89), and it turned 7 would-be misses into fills.

**Conclusion: coexistence is rare (15%) and the alternatives are not better.**
Per the directive, no elaborate ranking system was built. `candidate_census.rank()`
exists as the comparison primitive (thesis/leg agreement, pullback state, level
state, risk, remaining room — never historical path PnL) and is unit-tested, but
the selector is **not** reordered by it, because the measurements do not support
reordering.

## G. Per-path report

| Path | n | Base PnL | Play PnL | Defect found | Change | Probe |
|---|---|---|---|---|---|---|
| BOUNCE_JOIN | 21 | +71.46 | +220.25 | none — pullback states spread evenly | none | +148.79 preserved |
| M5_MICRO_RECLAIM | 8 | −0.44 | +19.22 | none new | none | unchanged |
| AV_SWEEP | 6 | −54.60 | −36.83 | n too small to act on (directive §5) | none | unchanged |
| M5_TREND_CONT | 5 | −2.50 | +2.50 | none new | none | unchanged |
| M5_GROUPED_LEG_RETEST | 4 | −24.45 | +26.82 | none new | none | unchanged |
| RANGE_FLOOR_RETEST | 4 | +39.87 | +39.87 | none | none | unchanged |
| CRT_SNIPER | 3 | +8.64 | +8.64 | none | none | unchanged |
| BREAK_RETEST | 3 | +21.64 | +21.64 | none | none | unchanged |
| STAIRCASE_REJOIN | 3 | +34.88 | +34.88 | none | none | unchanged |
| RECLAIM_CONT | 2 | +17.58 | +14.02 | none | none | unchanged |
| CONTINUATION_ANCHOR | 2 | −25.22 | −25.22 | n=2 | none | unchanged |
| SWING_ZONE / RANGE_* / CRT_RANGE | 1–2 each | — | — | none | none | unchanged |

Every emitted path now also carries `tape_read`, `pullback_state`,
`pullback_completion`, `leg_state` and `vol_texture` on the trade (annotation
only), so the state each order was built in is recorded on the live signal.

## H. Entry / stop / single target

- **Entry**: the new `entry_timing()` judge rests a quote where an ADVANCING
  pullback completes (the leg's 50% retracement, or the counter-leg's pause edge
  when nearer), with the **same stop** and the **same target**. It never widens
  risk (`_valid_rewrite` enforces `risk_new ≤ risk_old`), never moves the target,
  and declines if the reduced risk still cannot pay 1.2R.
  Measured effect on the 12 tapes: **none after narrowing to a genuinely
  travelling pullback (≥2 counter closes)**; with the looser gate it fired once
  and cost −7.84 by turning a +7.84 CRT_RANGE fill into a miss. Shipped **ON**
  because the narrow shape it acts on is the four ADVANCING fills that all lost
  (−15.02) and it is inert where it is not evidenced.
- **Stop**: no change to any stop construction. No stop is widened anywhere.
- **Target**: single target preserved everywhere. No TP tightening.

## I. Before / after

| Metric | Before this turn | After |
|---|---|---|
| Unit tests | 41/41 | **57/57** |
| Play layer PnL (12 tapes) | +385.71 | **+385.71** |
| Full chain PnL | +405.46 (39 fills, 64.1%) | **+405.46 (39 fills, 64.1%)** |
| Chain without plays | +281.92 (49 fills, 49.0%) | unchanged |
| Live signals carrying a tape read | 0 | **all** |

The headline numbers are unchanged **by design**: every candidate change that
measured negative was left off, and the two that shipped are a judge that is
inert on these 12 tapes and an annotation. That is the honest outcome of
measuring rather than assuming.

## J. Unseen / evaluation periods

`results/unseen_oct` (4 Oct days) and `results/sept_base` (3 Sep days) are
included in every table above and are never used to fit a threshold: the
dimensions (`DEPTH_DONE`, `DECEL_SPENT`, `PAUSE_ATR`, `REJECT_WICK`, `EXT_ATR`)
are stated as proportions of the leg/bar they measure, not tuned per tape. The
generator's failure is worst on Nov 20 and best on Nov 19 — the same rule, two
opposite days, which is why it is not shipped.

## K. Code changes

| File | Change |
|---|---|
| `trading_engine/price_action.py` | **New.** Leg, pullback character (6 states), push progress, exhaustion-vs-pause, level state machine, volatility texture, `entry_timing()` |
| `trading_engine/candidate_census.py` | **New.** Behaviour-neutral recorder, coexistence counter, evidence ranker |
| `trading_engine/path_plays.py` | `_pullback_timing()` (live judge in `_settle`), `_pullback_completion_play()` (off by default), tape-read annotation, no-signal generator hook |
| `trading_engine/opportunity.py` | One census-record call at the top of `_final_rr_gate` (observation only) |
| `pa_audit.py` | **New.** Canonical counts, DoA recompute, causal missed-displacement scan |
| `pa_census.py` | **New.** Coexistence probe |
| `tests/test_price_action.py` | **New.** 16 tests: both directions, prefix invariance, exhaustion/level defects, census |

Live call chains confirmed: `live_bot.py` → `select_daily_trade` →
`path_plays.play` → `_settle` → `_pullback_timing` / `entry_timing`; the census
hook is inside `_final_rr_gate`, which every path passes through.

## L. Remaining issues (specific, not "small sample")

1. **REJECTING entries (10 fills, 20% WR, −54.74) have no admissible conversion**
   under the no-widening rule. The evidence says the correct action is a
   different trade (wait for the reclaim) whose risk is larger; the rules forbid
   it. Either the risk budget for confirmation entries is revisited, or this
   cell is accepted knowingly.
2. **The pullback-completion generator is negative as shipped** (−39.27 on 72
   fills). Its opportunity set is real (15 causal cases, +59.65) but the
   expression over-fires. A selector that admits only the *highest-completion*
   case on bars with no adjacent signal remains untested.
3. **Census coverage is partial.** The hook records what reaches
   `_final_rr_gate`; paths that return `None` before the gate (vetoed builders)
   are not counted. A full census needs the generators instrumented individually.
4. **Journal keys.** `path_play` was recorded on 0 of 92 signals in the older
   tapes, so the census could not reuse the journals; it rebuilds the plays
   instead. The new `tape_read`/`pullback_state` fields will only exist on
   signals emitted after this commit.
5. **No full-day engine run was performed** (explicitly excluded). All results
   are play-layer and post-selection-chain replays on the existing journals.

---

# Second pass — the read has to become a decision

The first pass measured the pullback's character but converted almost nothing:
`entry_timing()` was inert on all 92 signals and the generator was negative, so
the only things that reached live were a judge that never fired and an
annotation. This pass keeps only conversions that change a real trade and that
hold up on tapes they were not designed on.

## M. What was tried, and what the tape said

Every candidate was first expressed as a rule in `pa_variants.py` and scored on
the same honest fill model. "Dev" = `nov16_20 + unseen_oct + sept_base`
(92 signals, 918 bars). "Holdout" = `oos_base + nov12_13_base + holdout_sept +
p0_week` (93 signals) — separate tape groups, never used to choose anything.

| Candidate decision | Dev pnl | Holdout pnl | Verdict |
|---|---|---|---|
| baseline (no change) | +119.32, 64 fills, 20 TP | +198.86, 67 fills, 21 TP | — |
| **invalidation priced from the pullback's own extreme** | **+144.13**, 64 fills, **20 TP** | **+220.46**, 67 fills, **21 TP** | **shipped ON** |
| finished pullback taken at the market (wish quotes only) | +133.61 (with the stop: +169.09) | +223.82 (with the stop: +245.42) | wired, **OFF** — see M3 |
| shelf re-expression of an unreachable quote | +119.32 (refused everywhere) | — | rejected: breaks MIN RR |
| stand down on INVALIDATING (>62% given back) | +128.49, 58 fills, 19 TP | — | rejected: buys +9.17 by giving up 6 fills |
| stand down on REJECTING / ADVANCING | +119.32 | — | rejected: the gate as specified fires on ~0 bars |
| generator: three-state admission | +0.51 on 39 trades, 24.2% | — | stays OFF |
| generator: COMPLETE_UNCONFIRMED >= 0.55 / >= 0.60 | +10.40 / +18.29 (3 wins) | — | stays OFF |
| generator: fresh reclaim only / +healthy leg | -33.79 / +9.22 (n=9 / n=4) | — | stays OFF |

`pa_gen_probe.py` sweeps six admission sets over all 918 bars; every one is
flat-to-negative and the best (+18.29) is three winners. The 15-case missed
sample was genuinely unrepresentative, and no admission set makes it generalise.

## M1. The decision that shipped: price the stop from the pullback

The measured defect: the fill was not the only problem. On the stop-outs the
plan's risk was 1.5-2.4 ATR because the stop sat beyond the leg-wide counter
extreme or a distant key level, while the structure that would prove *this read*
wrong -- the low the counter-move actually made and then failed to hold -- was
0.6-1.2 ATR away. The stop was structural in name and merely far in practice.

`price_action.invalidation()` now prices it from that structure: the pullback's
own extreme, plus the tape's clearance or 0.35 ATR (whichever is wider). It
refuses whenever the extreme is not on the stop side, whenever the new risk is
not strictly smaller, and whenever the unchanged single target no longer pays
1.2R. It never moves the entry, never moves the target, never widens.

Live effect on the 12 dev tapes (play layer, i.e. the layer `_settle` lives in):

| | before | after |
|---|---|---|
| plugged play-layer pnl | +385.71 | **+389.60** |
| full post-selection chain | +405.46 (39 fills, 25 TP, 64.1%) | **+408.88 (39 fills, 25 TP, 64.1%)** |
| prefix invariance | — | 16/16 identical (PASS) |

Five trades changed, every one a loser paying less: -9.56 -> -6.34,
-12.52 -> -8.27, -13.27 -> -8.72, -11.72 -> -2.91, -12.42 -> -8.44. No winner
was cut and no TP was lost, on either tape set -- which is the point: risk was
being overpaid, not under-defended.

## M2. Why this is not "just tightening stops"

The tighter stop is accepted only where the tape gives a structural level to
price it from, is floored at 0.35 ATR beyond that level and 0.35 ATR of risk,
and must survive the same 1.2R test against the same target. Where the same
rule is applied without those gates it would be curve-fitting; the holdout set
(+21.60 on 67 fills, identical TP count) is the check that it is not.

## M3. The decision that did not ship: taking a finished pullback at the market

A quote resting 0.5-0.8 ATR out after the pullback has already reclaimed is a bet
on a *deeper* pullback, i.e. on the read being wrong. On raw plan geometry the
conversion is clearly positive (+14.29 dev, two theses that never filled became
+24.96 and +13.24 winners; +3.36 holdout). But the live path runs `_settle`
inside `play()`, after the per-path gears have already re-quoted those trades,
and there the conversion measures **-6.20** (+385.71 -> +379.51): the gear's
resting limit fills at a better price than the market fill that replaces it.
The chain is exactly neutral (+408.88 either way). It ships **OFF**
(`ATLAS_PA_FINISHED_ENTRY=0`), wired and measured, with those four numbers.

## M4. A classification defect in the first pass's own report

The first pass reported `REJECTING` as "wick only, no reclaim". That was wrong:
`pullback()` tests `reject` before `reclaim`, so every `REJECTING` bar in the
sample *also* reclaimed. Re-read against the tape, the two cells differ by the
wick, not the reclaim:

| Cell | n | fills | WR | pnl |
|---|---|---|---|---|
| COMPLETE_UNCONFIRMED (reclaim, no rejection wick) | 23 | 17 | 50.0% | +112.31 |
| REJECTING (reclaim **and** a rejection wick) | 17 | 10 | 20.0% | -54.74 |

So a bar that reclaims *by wick* is materially worse than one that reclaims
with its body, and the distinction is inside `pullback()` already. It is
reported rather than acted on because no admissible conversion was found: the
market entry is refused by the risk budget, the deeper shelf breaks RR, and
standing the cell down is the one change that would "improve" it.

## M5. Integrity

- 75/75 unit tests pass (`tests/test_pullback_decisions.py` adds 16: both
  directions, every refusal, the clearance floor, target invariance, prefix
  invariance, and that the entry conversion is off by default).
- Prefix invariance on the live `play()` path: 16/16 identical.
- No stop is widened anywhere; no target is moved; single target preserved.
- Engine-level run: Nov 9 (no journal exists for it) produces one signal,
  `BOUNCE_JOIN LONG 4105.80 -> 4130.01`, TP +24.21, identical with and without
  the change. The 13-day engine sweep is launched from `fast_parity.py` and its
  results are in `results/pa_eng_*`; it exceeds the 5-minute command budget per
  invocation, so it is run in chunks, not claimed from a partial file.

## N. Still open

1. `REJECTING` (10 fills, 20%, -54.74): no admissible conversion exists under
   the no-widening rule; the honest answer is a different trade at more risk.
2. The 28 never-filled theses are structural: moving the entry nearer always
   either exceeds the plan's risk or drops the unchanged target below 1.2R
   (measured on every case; e.g. a 0.22 ATR shelf entry on 2026-11-16 paid
   0.54R). Capturing them needs a target built for a nearer entry, which is
   target selection, not entry repair.
3. The generator has no admission set that generalises on these tapes.

## O. The never-filled theses: the entry-and-target pairing (measured, OFF)

The 28 signals that never fill do not share a bad price, they share a shape: the
plan's quote rests 0.5-7.4 ATR on the retrace side and the pullback has already
finished, so the order only trades on a DEEPER retrace than the read allows --
i.e. it fills exactly when the read is wrong. Moving the entry nearer on its own
cannot repair them, and the arithmetic says why: against the plan's wide stop a
nearer entry carries MORE risk and the unchanged target then pays under 1.2R.
Measured on the 12 development tapes, every "nearer entry, same stop"
expression was refused on all 28 cases by the risk gate, not by the RR gate.

So the three prices were solved together, the way the trade that is actually
available is priced (`pa_pair_probe.py`, and `price_action.paired_entry` for the
expression):

    target  the plan's SINGLE target, carried unchanged
    stop    the pullback's OWN extreme (the low/high the counter-move made and
            then failed to hold) + the tape's clearance or 0.35 ATR, floored at
            0.35 ATR of risk
    entry   the price NEAREST to the market at which that target still pays
            MIN_RR against that stop, capped at the market itself

The entry is derived, not chosen. It is never a chase past the market, never
further out than the plan's own quote, and the target is never brought nearer.

### O1. What the tapes said, level by level

"Dev" = `nov16_20 + unseen_oct + sept_base` (92 signals). "Holdout" =
`oos_base + nov12_13_base + holdout_sept + p0_week` (93 signals). Three levels,
because a conversion has to survive all three: the raw plan geometry, the
`play()` layer where `_settle` lives, and the full post-selection chain that
decides what the relay actually sees.

| level | dev before | dev after | holdout before | holdout after | verdict |
|---|---|---|---|---|---|
| raw geometry, risks capped at the plan's own | +119.32 | +136.66 | +198.86 | +215.09 | + |
| raw geometry, risks capped at the house budget (every wish, any state) | +119.32 | +293.20 | +198.86 | +297.94 | + |
| raw geometry, budget cap + pullback finished | +119.32 | +220.36 | +198.86 | +303.11 | + |
| `play()` layer (budget cap) | +389.60 | +450.48 | +382.92 | +404.99 | + |
| **full post-selection chain** | **+408.88** | **+410.41** | **+523.22** | **+444.44** | **−** |

Per-signal deltas on raw geometry (each converted trade replaces its own base
trade, so this is the portfolio number): budget cap on finished pullbacks only
-- the body that carries the shipped function -- is +101.04 dev / +104.25
holdout, 12 of the 28 never-filled theses converted on each set, 15/18 geometry
changes, 76.9%/75.0% WR on the converted trades. Opening it to every wish
regardless of state is +173.88 / +99.08 (22/22 changes); the strict variant
(risk never wider than the unfilled plan's) is +17.34 / +16.23 but converts
only 2 and 8.

### O2. Why it does not ship

The conversion is positive at two levels and negative at the one that decides
live. The cause is mechanical, not statistical: the paired order is a tighter
stop with a market or nearer limit, so `_band_judge` relocates or drops it, and
the winner it displaced is lost. On the holdout tapes that is one +50.44 TP
dropped outright and a +4.00 stop-out turned into -13.76; the 11-19 16:45 and
17:30 RANGE_FLOOR_RETEST theses (MISSED, +12.47 and +13.24 at the ninth hour)
convert, and three new losers appear on the days the band judge re-prices.

Two principled repairs were measured and both are worse:

| variant | dev chain | holdout chain |
|---|---|---|
| budget cap (default body) | +1.53 | -69.90 |
| risk never wider than the plan's (`ATLAS_PA_PAIRING_PLAN_CAP=1`) | 0.00 | -6.81 |
| stop forced beyond the noise envelope | -14.12 | -27.96 |

The noise-clearance variant is the instructive one: it asks for a wider stop to
buy a trade the tape never offered, and turns a benign no-fill (-0.00) into
-14.12. That is the exact mistake the no-widening rule exists to prevent, and it
is why the conversion stays **OFF** (`ATLAS_PA_PAIRING=0`), wired, with the
arithmetic and every refusal under test.

### O3. What the tapes did teach, and it is now in the code

1. `paired_entry()` exists and is the measured statement of what these theses
   would need: a target paired with the entry, and an invalidation priced from
   the pullback rather than the leg.
2. The 28 are NOT unreachable because of a threshold. They are unreachable
   because the entry, the invalidation and the target are one decision: the
   only price that pays 1.2R to the plan's target with the structural stop is
   also a price the band judge will not accept. That is a cost of the band, not
   of the pairing, and it is where the next repair belongs.
3. On the play layer the same pairing is +60.88 dev / +22.07 holdout with 28
   theses converted to 27 fills -- so the opportunity is real and the interface
   is the problem, not the read.

### O4. Integrity

- 85/85 unit tests pass (10 new: the derived entry at exactly MIN_RR, the market
  cap, the target carried untouched, every refusal, both directions, prefix
  invariance, off by default, and the strict risk cap).
- No stop is widened by anything that ships; no target moves; single target.
- The function ships OFF, so the engine's live behaviour is unchanged by O.

---

## §P — Levels, trend strength and the path that is chosen (2026-11-25)

Read from the continuous tape (`pa_tape_study.py`: 3,635 15M bars + 908 H1 bars)
and measured on the chain. Full write-up: `LEVELS_TRENDS_AND_PATHS.md`.

* A price the tape has tested twice is SWEPT within eight bars in 88.7% of first
  touches (breaks 0.25 ATR through it); only 37.3% close back on the approach
  side. Resting a limit ON such a level fills into the sweep.
* Pullback depth after a ≥1.5 ATR displacement: p25/p50/p75 = 1.08 / 1.98 /
  3.65 ATR.
* In an efficient trend, market entry expectancy is −0.19R, a 0.3 ATR retrace
  −0.03R, 0.5 +0.07R, 0.8 +0.12R (1.0 ATR stop, 1.2R target). Entering closer
  is worse; waiting is better. 1.2R also beats 2R and 3R at every entry
  distance, so extending the target does not solve unfilled quotes: pairing
  with an extended target measured +398.00 dev / +431.34 holdout against
  +408.88 / +523.22 without it.
* New `trading_engine/left_look.py`: causal level reader (15M swings, H1
  pivots, PDH/PDL, prior close, session open, twice-tested TL) and a signed
  OHLC trend grade with the entry distance it justifies.
* New `path_plays._level_anchor` (ON): a resting quote more than 0.30 ATR out is
  moved 0.30 ATR PAST the nearest reactable level, stop behind the sweep at
  max(clearance, noise envelope, 0.80 ATR), never more risk than the plan, target
  untouched. Chain: +408.88 → +414.91 dev, +523.22 → +536.51 holdout, identical
  fills and targets; per tape the change is one trade each on `unseen_oct`
  (+6.03) and `oos_base` (+13.29) and flat on the other five. Thin, and stated
  as thin — it cannot lose a winner because it only moves an entry past a level
  with a tighter stop.
* `ATLAS_PATH_REGIME` (the "wrong path for the wrong regime" veto) is correct
  about the tape and negative on it: +393.88 dev / +488.07 holdout, one dev and
  two holdout targets lost. Wired, measured, default OFF.
* `price_action.paired_entry` gained `ATLAS_PA_PAIRING_TARGET` (carry / legx /
  0.5× / 1.0× leg extension). All extended-target variants are negative at the
  chain on both sets; default stays `plan`, and the pairing itself stays OFF.
* Tests: `tests/test_left_look.py` (10 new, 95 total, all pass).
