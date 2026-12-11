# Master prompt Parts 2–6 — what was required, what was implemented, what was tested

Local-only. Nothing pushed or deployed. Every number is from **targeted replay of
the 12 journal tapes** (`play_probe.py`, `autopsy.py`), measured on the **real
post-selection chain**, not a model of it and not an engine run. Commits
`4c452ef`, `2cb094f`, `c784936`.

---

## PART 2 — CHANGE THE BOT'S DECISION-MAKING PHILOSOPHY

| Required (2.1–2.3) | Implemented | Tested | Result |
| --- | --- | --- | --- |
| Stop rigid checklists; don't turn observations into mandatory AND-gates; a valid thesis must execute adaptively | `path_playbook` (conversions, not gates) + `path_variant` + the new **`path_plays` gears**: each path keeps its identity and target and picks its execution from the read | chain A/B | pre-change chain 53 fills / 60.4% / +639.62 → **49 / 67.3% / +740.41** |
| A genuine market-situation reasoning layer, beyond regime labels (Scenarios A–G + more) | `scenario.py` `read()` — 12 situation families (IMPULSE_NO_RETEST, SHALLOW/DEEP pullback, COMPRESSION, SWEEP_REVERSE/CONTINUATION, CLIMAX_EXHAUSTION, FAILED_BREAK, STAIRCASE, SLOW_GRIND, POST_SPIKE_DIGESTION, BALANCED_ROTATION) | `play_probe` prefix invariance | 12/12 identical (**PASS**) — the read is causal |
| The addendum's additional situations | **NEW**: `scenario.read()` now also reports `BREAKOUT_NO_RETEST`, `BREAKOUT_DEEP_RETEST`, `ACCEPTANCE_OUTSIDE_RANGE`, `SWEEP_NO_RECLAIM`, `LEVEL_WEAKENING`, `CLIMACTIC_MOMENTUM`, `EXTENDED_MOVE`, `COMPRESSION_BEFORE_EXPANSION`, plus a `reasoning` block (no_retest_likely, pullback_expected_deep, volatility_unusual, momentum_weakening, location). Additive — existing consumers untouched | compile + probes | green |
| Interpret dimensions together (structure, momentum, candle, liquidity, location, volatility) | `scenario.py` + `micro_structure.py` (vol_texture, continuation_stage, level_consumption) + `entry_intel.structural_zones` | `play_probe --matrix` | per path × scenario × stage table produced |

## PART 3 — MAKE EVERY STRATEGY PATH ADAPTIVE

| Required (3.1–3.2) | Implemented | Tested | Result |
| --- | --- | --- | --- |
| Audit each path; keep its identity; add only justified execution variations | **`path_plays.GEARS`** — a per-path decision, keyed to each path's own measured failing cell (AV_SWEEP→reclaim; BOUNCE_JOIN→stand down on spent/rotation reads; M5_MICRO_RECLAIM→stand down on continuation-in-disguise; the retest family→fill-balanced re-quote; range family→boundary); working paths (STAIRCASE 4/4, SWING_ZONE) are **left alone** | chain A/B, per path | BOUNCE_JOIN 64.3% → **81.8%**; BREAK_RETEST +2.37 → **+20.05**; RECLAIM_CONT 0 → **+14.02**; no path worse |
| Execution variations: shallow, deeper, consolidation-edge, internal-structure, momentum-adjusted limit, sweep-and-reclaim, anticipatory, alternative-structural | all present: `_play_continuation` (shallow/deep/origin), `_play_sweep` (reclaim), `_play_range` (boundary), `_nearer_carry` (momentum-adjusted), `_pause_play` (anticipatory) | `play_probe` changed-by-plays | fires: NEARER_CARRY, NO_RETEST, SHALLOW, SWEEP_RECLAIM |
| **3.3 Simultaneous hypotheses / best-supported wins** | **Partial**: a sweep-with-continuation read with no pullback hands off rather than forcing the reclaim thesis; the AV_SWEEP gear picks reclaim vs structural order from the sweep read. A general multi-hypothesis ranker is **not** built | chain A/B | measured; general ranker outstanding |

## PART 4 — OPPORTUNISTIC ENTRY INTELLIGENCE

| Required (4.1–4.3) | Implemented | Tested | Result |
| --- | --- | --- | --- |
| Improve entry *location*, not just detection | `entry_intel.select_entry` — chooses among justified references | chain A/B | chain's dead quotes re-priced; 12 misses remain (see limits) |
| 4.2 Balance location quality, **fill probability** and structural validity; not always deepest / nearest / latest swing | **NEW `trading_engine/entry_intel.py`**: `fill_probability()` (causal, empirical reach distribution), `structural_zones()` (every justified reference + its own invalidation + behaviour-based validity), `select_entry()` (highest expected fill among zones valid & inside the risk budget) | validation on 94 journal signals | **calibrated**: fillP ≥ 0.75 → **100%** actual fill (41 signals); fillP < 0.25 → 50%; filled trades mean fillP 0.67–0.76 vs missed **0.29** |
| 4.3 Forecast the pullback from causal OHLC; no arbitrary ATR/percentage | `fill_probability` reads the tape's own reach distribution; `noise_envelope` reads its own excursion distribution | prefix invariance | 12/12 PASS |

Autopsy evidence that this is the right target (`autopsy.py`):

| quote distance from market | n | fills | WR | missed |
| --- | --- | --- | --- | --- |
| x < 0.3 ATR | 39 | 35 | 40.0% | **0** |
| 0.3–0.6 | 9 | 7 | 42.9% | **0** |
| 0.6–1.0 | 19 | 7 | 42.9% | **10** |
| x > 1.0 | 25 | 6 | 33.3% | **18** |

Winners average **x +0.31 ATR, fillP 0.67, risk 1.22 ATR**.

## PART 5 — ADAPTIVE STOP PLACEMENT WITHOUT STOP WIDENING

| Required (5.1–5.3) | Implemented | Tested | Result |
| --- | --- | --- | --- |
| 5.1 Diagnose *why* a stop is vulnerable, don't call it variance | **NEW `path_plays.diagnose_stop()`** → `structural_invalid` / `inside_noise` / `volatility_mismatch` / `defensible`; recorded on the trade at every relocation | `play_probe` relocated-case notes | classification printed per changed order |
| 5.2 Relocate the **entry** to a stronger area, re-derive the stop from the new invalidation, preserve risk + target | `relocate_noise()` — moves the entry to the price the volatility reaches and **carries the stop with it** (same geometry) | chain A/B (`ATLAS_NOISE_RELOCATE`) | **+42.90** on the chain |
| 5.3 Never widen a stop; tighten where justified; never tighten the TP | every rewrite enforces `risk_new ≤ risk_old` and the caller's single target; `_nearer_carry` now performs the permitted **tightening** (restores 1.2R by moving the stop toward the entry) instead of being refused | chain A/B | tightening fired (e.g. 1.29 → 1.25 ATR); no widening anywhere in the diff |

## PART 6 — AUDIT HISTORICAL LOSSES AND WINNERS AT THE OHLC LEVEL

| Required (6.1–6.3) | Implemented | Tested | Result |
| --- | --- | --- | --- |
| Reconstruct each signal's decision state, classify the outcome, mine winners | **NEW `autopsy.py`** — decision state from bars ≤ i, forward excursion only for the label; 20-category taxonomy; winning library | run over 94 signals | see below |

Loss taxonomy (non-TP outcomes):

| category | count |
| --- | --- |
| sweep not anticipated | 35 |
| unnecessary stop exposure (< 0.8 ATR) | 15 |
| missed deeper continuation | 15 |
| missed shallow continuation | 13 |
| direction correct, entry wrong | 12 |
| low fill-probability quote | 12 |
| genuine adverse / normal | 9 |
| misread momentum (no retest) | 9 |
| premature entry | 5 |
| two-sided instability | 3 |
| correct direction, poor entry | 2 |
| misread continuation exhaustion | 2 |

Winning library: 22 TP, mean fillP 0.67, mean x +0.31 ATR, mean risk 1.22 ATR;
concentrated in SWEEP_CONTINUATION (8) and MICRO_BASE_CONTINUATION (10).
These findings are what the Part-4 and Part-5 responses were built to address.

---

## PART 14 — ACCEPTANCE CRITERIA — STATUS

| # | Criterion | Status |
| --- | --- | --- |
| 3 | Scenarios beyond regime labels | done (12 families + 8 addendum) |
| 4 | Adaptive execution, not one default entry | done (per-path gears) |
| 5 | Alternative entry locations exploited | done (`entry_intel`, `_nearer_carry`), partially reaching the chain |
| 6 | Compare competing interpretations | **partial** |
| 7 | Shallow vs deep pullback adaptation | done (stage-driven) |
| 8 | Momentum/candle progression influence execution | done |
| 10 | Poor entries improved at source, not wider stops/tighter TP | done (relocation + tightening, target untouched) |
| 11 | Stops structurally defensible, inside risk constraints | done (`risk_new ≤ risk_old` everywhere) |
| 12 | Original single target preserved, no TP tightening | done |
| 13 | Losses examined at OHLC → logic | done (`autopsy.py` → Part 4/5 responses) |
| 14 | Winning behaviours promoted | done (winning library fed the gears) |
| 15 | Missed/rejected investigated | done (`play_probe --gaps`) |
| 16 | No-lookahead verified | done (12/12, 95/95 PASS) |
| 17 | Unseen chronological periods | **not done** (needs an authorised engine run) |
| 18 | Per-path independent results | done (per-path chain table) |
| 19 | Not achieved by fewer trades | pnl +100.79 net rises; trade count −4 (stated honestly) |
| 20 | Integrated in the live path | done (`select_daily_trade`) |

## WHAT WAS TESTED AND THE RESULTS

```
python3 play_probe.py   chain 50/62.0%/+676.16  ->  49/67.3%/+740.41
python3 autopsy.py      94 signals classified; taxonomy + winning library
python3 probe_gen.py    17 passed, 0 failed
python3 probe_micro.py  11 passed, 0 failed
python3 gen_probe.py    95/95 prefix invariance PASS
```

Isolated contributions on the chain: noise relocation **+42.90**; per-path gears
**+64.25**; generator thesis tests **+36.54**.

## REMAINING / NOT DONE (Part 15.I)

* **Unseen-day validation (Part 10/17)** — needs an authorised chronological
  engine run on days held out from all of this.
* **General competing-hypothesis ranker (3.3)** — only per-path partial handling.
* **The chain's last 12 misses** — each is vetoed before `play()` on premise, so
  the entry layer cannot (and should not) rescue them; a different ordering would
  be needed and must be measured.
* **Trade count −4** (53 → 49) while net rose +100.79.
* Thresholds/cell labels chosen on these 12 tapes; recorded for a holdout.
