# ATLAS SIGNALS — ORIGINAL-GOAL REFOCUS: IMPLEMENTATION REPORT

Continuation of the Master Audit & Upgrade assignment, answering
`ATLAS_ORIGINAL_GOAL_REFOCUS_AND_MISSED_OPPORTUNITY_IMPLEMENTATION.md`.
Local only: no push, no deploy. HEAD before this pass: `fe01afa`.

---

## A. Original-goal status

The previous pass **did drift**. It produced a scenario classifier that only
annotated emitted signals, a micro-structure helper that was consumed by one
conversion scoped to `AV_SWEEP`, and a large report. Measured on the 12-day
final set, its two live changes moved 5 signals. That is not "finding and
executing more justified opportunities".

This pass returns to the objective with four changes, all in the live path:

1. **A candidate generator** (`opportunity_gen.generate`) that runs when every
   existing path is empty. Nothing before it could create a trade from nothing:
   `regime_arm` → `path_playbook` → `path_variant` → `entry_style` are all
   conversions that receive the one trade the selector already built, and they
   receive `None` when the selector produced nothing. That gap is now closed.
2. **A structural repair for unreachable quotes** (`convert_unfilled`), aimed at
   the single largest measured miss: **28 of 94 signals (30%) were retrace-side
   limits that never filled; 20 of those saw the target reached without them.**
3. **A noise-floor geometry band** on the final `(entry, stop)`: a stop closer
   than the tape's own bar range is not an invalidation.
4. **An OHLC re-check of the two named missed cases**, which corrects one of the
   previous report's claims (see §D).

Preserved: single target, no TP tightening, no stop widening to rescue an
entry, signal contract, timeframe responsibilities, one decision per closed 15M
bar, and `ATLAS_UPGRADES=0` as the master ablation.

---

## B. Verified baseline

**Source of truth:** the engine's own per-bar decision journal
(`results/*/YYYY-MM-DD.journal.jsonl`), replayed with `fast_parity.simulate`
(the same fill assumptions the harness uses). Price-distance PnL units, **not**
account currency.

```
cd Accumulator
python3 gen_probe.py            # baseline, generator, converter, combined, no-lookahead
python3 probe_gen.py            # deterministic behaviour fixtures
python3 probe_micro.py          # existing micro-structure / no-lookahead probes
```

Tapes: `results/p0_week`, `results/oos_base`, `results/sept_base`,
`results/nov12_13_base` — 12 days, **94 signals**.

| bucket | count | notes |
|---|---|---|
| generated signals | 94 | one per decision bar at most |
| filled & resolved | 57 | 22 TP / 35 SL = **38.6%** |
| end-of-day closed | 9 | counted in PnL, excluded from WR |
| never filled | 28 | **all LIMIT**; 20 `TP_CONSUMED`, 7 `WINDOW_EXPIRED`, 1 `NEVER_TOUCHED` |
| PnL | **+289.26** | price points |

Accounting rules used everywhere below: a signal is counted once; MARKET fills
at the signal close, LIMIT/STOP only when a **later** bar trades the level; TP
before fill = MISSED and excluded from WR; SL beats TP inside a bar; TP is never
awarded on the fill bar; 8-bar ledger window. `scenario_report.py` remains the
double-applying replay it was corrected to be in §13.1 of
`MSNR_IMPLEMENTATION.md` and is not used for any number here.

---

## C. MSNR PDF audit — what was and was not possible

**Honest limitation.** The directive asks for a page-by-page **visual** review of
the PDF in the repository. That PDF is **not in the workspace**: a filesystem
search finds only `MSNR_IMPLEMENTATION.md` and `msnr_storyline.py`. The
conversation supplied the document as **extracted text**
(`994417437-Alchemist-Concepts-in-Forex-Trading-Msnr-Overview.pdf`, 12,251
characters of `text/plain`), not as page images. No PDF renderer is installed
(`pdftoppm`, `mutool`, PyMuPDF, pdf2image all absent), and there is no file to
render in any case.

**Therefore I did not visually inspect any page, and I do not claim to.** Page
count, diagram annotations and chart screenshots are unknown; any statement
about them would be invented. What follows is a **text-and-code** traceability
matrix: each labelled concept in the extraction, verified against the actual
call path. Statuses follow the directive's vocabulary.

| Concept (extraction label) | Trading meaning | Code location | Status |
|---|---|---|---|
| **OCL** (open-close level) | rolling level institutions defend | `regime_arm.ocl_level` (24-bar mean of (O+C)/2), used by `ATLAS_ARM_SWEEP` | **Partially implemented** — computed and consumed by one arming rule; not a target or a path reference |
| **Classic V / A (QML)** | swing extreme with LTF OB | `key_level_registry`, `zone_engine`, `choch_state.classify` | **Implemented (as levels/zones)** — no QM pattern path |
| **SBR / RBS (breaker)** | broken level flips role and is retested | `enhancement._find_breaker_blocks`, registry types | **Implemented (as zones)**; no dedicated breaker path |
| **Engulfing OB** | reversal OB, stronger with a sweep | `candle_library` patterns; `enhancement._find_strict_ob_zones` | **Implemented** as scores/zones |
| **Trendline Key** (3rd test) | trendline tested twice, third test is the entry | `msnr_storyline.py` docstring only; no live trendline path | **Missing** — not implemented in any live path |
| **SMC structure + IDM** | BOS is valid only with a prior inducement/valid pullback | `regime_arm.idm_present`, `sequence_stage` | **Implemented** — consumed by `ATLAS_IDM` / `ATLAS_SEQ_RETEST` arming |
| **ICT Asia range** | session range liquidity | `regime_arm.session_quarter`, session labels; no Asian-range path | **Partially** — session context only |
| **QT / AMDX 90-min quarters** | accumulation/manipulation/distribution/continuation | `regime_arm.session_quarter` + `ATLAS_QT_PHASE` (Q1 blocks continuation entries) | **Implemented** as a phase input, not a path |
| **SMT divergence** | correlated-asset divergence | none | **Missing** — out of scope (single-symbol signal generator) |
| **Fibo Circle** | consolidation pattern → extension target | none | **Missing** — image-defined; cannot be reconstructed from the text extraction without the diagrams |
| **Fibo Story Line** ("cut the stem and the leaves") | BOS leg from key K to C, deep retest of K, trigger, fib extension target | `msnr_storyline.py` (standalone prototype) | **Missing from the live path** — prototype measured **0/7, −132.41** on 13 days and is not wired |

**New MSNR logic implemented in this pass:** the generator's continuation and
reclaim rules are the *executable* form of "valid pullback / IDM" and
"sweep-and-reclaim" without inventing new paths — it uses the micro-base,
reclaimed opposing cluster and displacement origin as the POI, and refuses a
setup when the retrace is deep (≥45% of a 3+ ATR leg) even if the last bar turns.
The Fibo Story Line remains a negative prototype; it is not shipped.

---

## D. Missed-opportunity audit

### D.1 The dominant category is not "no generator" — it is the quote

Of 94 signals, **28 never filled, and every one was a retrace-side LIMIT**.
Twenty of them reached their own target before the retrace arrived. Example
(2026-11-18, a 130-point down day), every short the engine emitted:

| time | path | entry | ATR away | result |
|---|---|---|---|---|
| 02:45 | BOUNCE_JOIN | 3815.00 | 1.23 | MISSED (target reached) |
| 05:30 | RANGE_FLOOR_RETEST | 3797.08 | 0.75 | MISSED |
| 07:00 | BOUNCE_JOIN | 3788.86 | 2.00 | MISSED |
| 09:45 | RANGE_FLOOR_RETEST | 3786.59 | — | MISSED |
| 12:15 | RANGE_FILL | 3772.87 | — | MISSED |
| 14:45 | BOUNCE_JOIN | 3774.05 | — | MISSED |
| 18:45 | BOUNCE_JOIN | 3749.54 | 0.70 | MISSED |

That is category **6 (bad quote / unfilled limit)** and **9 (missed alternative
play)**, and it is the largest bucket by far. A bot that finds more setups but
still quotes them where the tape will not go has not improved.

### D.2 The two named cases, re-checked from OHLC

**2026-11-16T17:45** — *the previous claim does not survive inspection.* At
17:45 the day's low (3851.78, 09:45) had **not** been broken; the low was
3855.35. The preceding bounce had been faded at 17:30 by a `BOUNCE_JOIN` SHORT
at 3861.80 which was still the live expression of that leg. At 18:00 price
broke to 3841.13, but the structural stop for that entry (above the 3-bar pause
high 3868.47) is 3.7 ATR — it cannot be traded inside the risk budget, and price
then rallied to 3866. **Classification: 8 (duplicate of an existing leg) at
17:45; 10 (correctly not traded) at 18:00.** No code was changed for it, and the
previous report's "6% retracement / 2.7 ATR leg" framing is withdrawn.

**2026-11-18T17:00** — a real directional miss, but not tradeable at 17:00. The
tape is `SHALLOW_PULLBACK` (retrace ~38% of the 3755→3734 leg), `TRENDING_DOWN`,
and the generator does build a structural short (break of the 3-bar pause at
3734.02, stop 3750.82). The **defended-extreme gate correctly vetoes it**: at
17:00 price is sitting on the day's low, and shorting a defended floor is the
fade the engine already refuses. At 17:45/18:45 the generator fires again; the
18:45 candidate (3740.83, stop 3753.20) passes and is an **honest TP +11.87**.
**Classification: 5 (late generation) at 17:00; 6/9 at 18:45** — and 18:45 is
exactly the bar where the engine's own 18:45 `BOUNCE_JOIN` quoted 3749.54 and
never filled.

### D.3 Wider classification (all 12 days)

| directive category | count | evidence |
|---|---|---|
| 1 never generated | 21 bars now produce a generator candidate (13 survive all gates) | `gen_probe.py` GENERATOR / COMBINED |
| 2 detected then rejected | 12 unfilled limits fail the replacement risk budget | `no_geom`/`risk_budget` census |
| 6 bad quote / unfilled limit | **28 signals**, all LIMIT | §B |
| 7 wrong entry timing | all 35 SLs, 20 within 3 bars | loss autopsy (`ATLAS_AUDIT_UPGRADE.md`) |
| 8 duplicate / conflict | 11-16 17:45; 09-08 AV↔leg conflicts | §D.2 |
| 9 missed alternative play | 20 `TP_CONSUMED` limits | §D.1 |
| 10 correctly not traded | 11-16 18:00; vetoed exhausted/deep stages | §D.2, `probe_gen` B/C/E |

---

## E. Path-by-path improvements (what actually changed the decisions)

### E.1 Noise-floor geometry band (`ATLAS_RISKBAND`, on)

Measured on resolved fills, by **planned risk**:

| risk | fills | WR | PnL |
|---|---|---|---|
| ≤ 0.8 ATR | 17 | **11.8%** | **−61.22** |
| 0.8–1.2 | 18 | 50.0% | +135.84 |
| 1.2–1.8 | 16 | **62.5%** | **+228.83** |
| 1.8–3.0 | 6 | 16.7% | −36.74 |

The median 15M bar range on these tapes is **0.891 ATR** (p25 0.62, p75 1.27).
A stop closer than 0.8 ATR is *inside one ordinary bar* — it is not an
invalidation, it is noise. The ceiling is the repo's existing
`MAX_RISK_ATR = 2.0` ("a 15M entry wider than this is not an entry",
`path_variant.py`). The rule never widens a stop and never moves a target; it
judges the **final** geometry, after every conversion, in `_final_geometry`.

Effect on the emitted set: 55 signals kept, 35 fills, **54.3% WR, +350.71**.
The 22 dropped resolved trades were **3 winners / 19 losers, −88.99**.

### E.2 Unfilled-quote repair (`ATLAS_VAR_UNFILLED`, on)

When a resting retrace LIMIT is ≥0.5 ATR away in a one-sided tape, and the
structure offers a valid replacement whose risk does **not exceed** the
original (floored at the noise band), the order is re-placed at the micro-base
near edge / reclaimed cluster / displacement origin, or on the break of the
pause extreme, with its own invalidation. The single TP is untouched.

Changed in the sample: 2 signals.
`2026-11-20T15:00 M5_MICRO_RECLAIM SHORT` — quote 0.76 ATR → 0.31 ATR, risk
1.82 → 1.20 ATR, **MISSED → TP (+41.34)**. The other (11-18 07:00) stays
MISSED. Totals: 57 → 58 fills, 38.6% → 39.7%, +289.26 → **+330.60**.

Three configurations were measured, and the one that held is the one that
**may not increase risk**:

| rule | net vs baseline | damage |
|---|---|---|
| allow risk up to 2.0 ATR | +14.50 | 11-19 14:45 TP 51.77→44.93; 11-20 14:30 SL −9.63→−16.54 |
| only quotes ≥0.8 ATR away | 0.00 | loses the 11-20 15:00 repair |
| **no increase over original (floored at 0.75 ATR)** | **+41.34** | none |

### E.3 Candidate generation (`ATLAS_GEN_CONT`, on; `ATLAS_GEN_FAILBREAK`, off)

`gen_continuation` fires on a bar where every path is empty when all of these
hold, causally: the tape has a direction; texture is not two-sided; the stage is
no-pullback / shallow / micro-base; the retrace is **< 45%** of a real (≥1.5 ATR)
impulse; a confirmed same-side swing is broken **or** the leg has printed a new
extreme beyond the prior 32 bars; the last closed bar turns in the thesis
direction; a real `(entry, invalidation)` pair exists in the 0.8–2.0 ATR band;
RR ≥ 1.2 to the single structural target (nearest structural level beyond 1.2R,
capped 3 ATR, else the engine's own 1.2R fallback).

`gen_failed_break` implements §3.4 (swept swing extreme reclaimed by a close
with the tape's bias, invalidation beyond the sweep, target the next pool). It is
**implemented and measured, and OFF**: 9 fills at 33.3% / −20.07 while the
continuation generator was 12 fills at 50.0% / +23.26. The switch exists for
more data; shipping a measured-negative detector by default is not an upgrade.

Generator alone (bars with no signal): **11 signals, 9 fills, 55.6% WR,
+10.01**. On dropped/empty bars together: **13 signals, 10 fills, 60% WR,
+21.88**.

### E.4 Per-path effect of the band (kept set)

| path | fills kept | WR | PnL |
|---|---|---|---|
| BOUNCE_JOIN | 16 | 50.0% | +133.83 |
| STAIRCASE_REJOIN | 3 | 100% | +105.50 |
| FLAG_REJECT | 1 | 100% | +45.06 |
| SWING_ZONE | 1 | 100% | +42.14 |
| AV_SWEEP | 1 | 100% | +25.93 |
| RECLAIM_CONT | 1 | 100% | +17.58 |
| CRT_SNIPER | 2 | 50.0% | +6.77 |
| M5_MICRO_RECLAIM | 6 | 33.3% | −2.95 |
| M5_TREND_CONT | 1 | 0% | −9.16 |
| M5_GROUPED_LEG_RETEST | 2 | 0% | −16.36 |

The band removes losers across paths without removing their large winners;
`BOUNCE_JOIN`, `STAIRCASE_REJOIN`, `SWING_ZONE` and `AV_SWEEP` keep their
profitable fills.

---

## F. Entry and stop improvements (old vs new)

| case | old entry/stop | new entry/stop | TP | risk | why |
|---|---|---|---|---|---|
| 11-20 15:00 M5_MICRO_RECLAIM SHORT | 3568.99 / 3570.6x (0.76 ATR away, never filled) | **3568.24 / 3570.03** at the 11-bar base near edge | unchanged | 1.82 → **1.20 ATR** | the retest the path assumed was not coming; the base edge is a price the tape revisits |
| 11-18 17:00 generated SHORT | none | 3734.02 / 3750.82 (break of the 3-bar pause) | 3713.86 | 1.69 ATR | refused by the defended-extreme gate — correctly, price is on the day's low |
| 11-18 18:45 generated SHORT | engine quoted 3749.54 (MISSED) | 3740.83 / 3753.20 | 3725.98 | 1.46 ATR | honest TP **+11.87** |

No target was tightened. No stop was widened to rescue a poor entry: the band
only removes geometries outside the noise band, and the converter may only
reduce or hold risk.

---

## G. Actual code changes

| file | change | status |
|---|---|---|
| `trading_engine/opportunity_gen.py` | **new.** `structure_entry`, `gen_continuation`, `gen_failed_break`, `generate`, `convert_unfilled`; causal pivots (`j+k ≤ i`), pause-extreme trigger, structural target | live |
| `trading_engine/opportunity.py` | `_final_geometry()` at the end of `select_daily_trade`: noise-floor band on the final triple, then generator; 1.2R boundary epsilon in `_final_rr_gate` | live |
| `trading_engine/path_variant.py` | `variant_unfilled` → `convert_unfilled`, registered `ATLAS_VAR_UNFILLED` | live |
| `gen_probe.py` | **new.** baseline, generator, converter, full-chain combined, prefix-invariance | probe |
| `probe_gen.py` | **new.** 17 deterministic behaviour fixtures (positive + hard negatives) | probe |

Switches: `ATLAS_RISKBAND=1`, `ATLAS_GEN_CONT=1`, `ATLAS_GEN_FAILBREAK=0`,
`ATLAS_VAR_UNFILLED=1`. All respect `ATLAS_UPGRADES=0`, and each can be ablated
alone.

Ordering note: the band sits at the **end** of `select_daily_trade`, not inside
`_final_rr_gate`, because every conversion runs after the builder's gate — judging
the pre-conversion number would refuse trades the variants had already repaired.
The generator runs after that, so it can only add a candidate; it can never
displace a shipped signal.

---

## H. Fast probes and regression results

| command | result |
|---|---|
| `python3 probe_gen.py` | **17 passed, 0 failed** |
| `python3 probe_micro.py` | **11 passed, 0 failed** |
| `python3 gen_probe.py` (prefix invariance) | **95/95 identical** |
| `python3 gen_probe.py` (combined) | baseline 57 fills/38.6%/+289.26 → **46 fills/56.5%/+413.93** |

`probe_gen.py` fixtures: (A) impulse + shallow pullback + turn → continuation
fires, risk 1.22 ATR, RR 1.2, prefix-invariant; (B) parabolic run giving back
~50% with a turning bar → **refused** (depth rule, not the turn); (C) two-sided
churn → refused; (D) swept swing high reclaimed with tape down → failed-break
SHORT whose stop is beyond the sweep high, and **off by default**; (E) deep
retrace → refused; (F) flat range → nothing.

Full-chain combined (converter → band → generator): **46 fills, 56.5% WR,
+413.93** vs 57 / 38.6% / +289.26. Trade count falls **19%** (57 → 46): 22
resolved trades had structurally invalid stops, and the generator replaced only
part of them (10 fills). Per day the change is not carried by one day: +37.74
(09-08), +25.19 (11-12), +27.74 (11-19), +7.46 (11-17), +42.99 (11-20), with
11-18 and 11-16 down. That reduction is stated plainly; it is the cost of no
longer trading stops inside the noise.

---

## I. Remaining gaps (with the exact question each needs)

1. **Unseen-day validation is not done.** All numbers are in-sample on the same
   12 days that motivated the rules. The frequency/WR trade-off needs a
   chronological holdout; that requires an engine run the user has reserved.
2. **12 unfilled limits are structurally unrepairable** under the "may not
   increase risk" rule (old risk 0.4–1.07 ATR, needed 1.28–1.94). Open question:
   should a quote whose stop was never armed be allowed a structural stop up to
   the 2-ATR ceiling? Measured net of that rule was +14.50 but it damaged two
   fills; n is too small to settle it.
3. **`gen_failed_break` is negative on 9 fills.** It needs either a tighter
   reclaim definition (displacement body, first test only) or more data before
   it can be enabled.
4. **The Fibo Story Line prototype is 0/7, −132.41** and is not wired. Its
   trigger (a real structure shift on M5) is the missing piece; the H1 sequence
   alone is not enough.
5. **No visual MSNR review is possible** without the PDF binary (§C).
6. **70% WR per path is not reached.** Best kept path WR in the sample is 100%
   on 1–3 fills; `M5_MICRO_RECLAIM` 33% on 6 and `M5_TREND_CONT` 0% on 1 are the
   honest weak spots. Per-path n remains too small to claim a 70% target.

---

## J. Backtest authorization boundary

No full-day, multi-day or background **engine** run was started. Every number
above comes from the existing decision journals replayed with the honest fill
model, or from synthetic fixtures — the targeted replays the directive permits.
Full-day chronological evaluation of the combined change remains for explicit
user authorization.