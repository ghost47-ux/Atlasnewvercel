# Levels, trend strength and path choice

Read from the tape, measured on the chain, shipped only where both tape sets
agree. Reproduce every number below with the commands in §7.

Tapes:

| set | dirs | signals |
|---|---|---|
| development | `results/nov16_20`, `results/unseen_oct`, `results/sept_base` | 92 |
| holdout | `results/oos_base`, `results/nov12_13_base`, `results/holdout_sept`, `results/p0_week` | 93 |
| continuous OHLC study | `cache/sept` 09-07→09-12, `cache/unseen_oct` 10-12→10-30, `cache/recent` 11-09→11-21 | 3,635 × 15M bars + 908 × H1 |

## 1. What the tape actually does (pa_tape_study.py)

**Levels are swept more often than defended.** First touch of a price the tape
already tested (15M pivots, H1 pivots, PDH/PDL, prior close, session open,
clustered within 0.18 ATR):

| level | n | closes back on the approach side (8 bars) | breaks ≥0.25 ATR through it | up p50 | up p75 |
|---|---|---|---|---|---|
| 1 touch | 120 | 62.5% | 73.3% | 0.98 ATR | 2.51 ATR |
| ≥2 touches | 426 | 37.3% | **88.7%** | 0.02 ATR | 1.27 ATR |
| H1+PDH+SWING | 72 | 15.3% | 95.8% | — | — |
| H1+SWING | 302 | 37.7% | 90.1% | — | — |
| SWING only | 116 | 70.7% | 66.4% | — | — |

The more a price has been tested, the more reliably it is swept. That is the
opposite of "rest the limit on the level": the level is the price the sweep
reaches, so an order parked on it fills into the sweep and a stop just behind
it is taken by the same move.

**Pullback depth after a ≥1.5 ATR displacement** (next 16 bars): p25 / p50 /
p75 / p90 = **1.08 / 1.98 / 3.65 / 6.17 ATR** (LONG 1.20/2.42/4.36/6.95,
SHORT 1.02/1.77/3.13/5.77). A retrace of half an ATR is shallow; the tape's
normal correction is twice that.

**Entry distance in an efficient trend** (|net/travel| ≥ 0.35 over 24 bars,
stop 1.0 ATR behind the entry, 24-bar hold, both directions):

| entry | fills / 620 bars | TP at 1.2R | EV | TP at 2R | EV | TP at 3R | EV |
|---|---|---|---|---|---|---|---|
| market | 620 | 37% | **−0.19R** | 26% | −0.23R | 17% | −0.33R |
| 0.3 ATR retrace | 494 | 44% | −0.03R | 32% | −0.05R | 23% | −0.09R |
| 0.5 ATR retrace | 426 | 49% | +0.07R | 33% | −0.01R | 23% | −0.08R |
| 0.8 ATR retrace | 341 | 51% | **+0.12R** | 34% | +0.02R | 27% | +0.08R |

Two conclusions, both against intuition:

* **Entering closer in a trend is worse.** The market entry is the losing one;
  the 0.8 ATR retrace is the only positive expectancy. "Enter closer" only
  helps a trader who is otherwise going to chase — the engine's fix is to wait,
  which `_pullback_timing` already does.
* **Extending the target does not pay.** 1.2R is the best of 1.2/2/3 at every
  entry distance. A wider target buys a bigger winner less often than it loses
  the hit rate.

## 2. Does the bot use KL / TL / OCL levels? (audit)

Before this change:

| layer | levels used | how |
|---|---|---|
| `key_level_registry.py` | builds 200+ levels | consumed by `regime.py`, `liquidity.py`, `enhancement.py`, `zone_engine.py`, `choch_confluence.py` |
| `level_reaction.build_level_sbr_trade` | **yes** — `kl_support`, `kl_support_tests`, `mtf_1h_high` | one generator (CRT_SBR failed-ceiling / support-acceptance), called at `opportunity.py:7548` |
| `trendline_key.py` (TL) | yes | `shelf_geometry` used by the play layer's tape-shelf; `trendline_key_trade` as a generator |
| pullback / continuation limit pricing | **no** | entry prices came from the plan geometry, fib shelves, rr-solves and swing references — never from the registry's levels |
| `path_plays.py` | **no** | no import of the registry at all |

So the answer was: the levels are used by the regime read and by one SBR
generator, but the layer that prices the *limit order* never looked at them.
That is now fixed by `left_look.py` (see §3).

## 3. What was built

### 3.1 `trading_engine/left_look.py` — look left, causally

`levels_at(df, i)` builds every level the tape already printed to the left of
the decision bar and clusters prices within 0.18 ATR:

* `SWING_H` / `SWING_L` — confirmed 15M pivots (k=2, 24h look); a pivot needs
  two closed bars on each side, so nothing repaints.
* `H1_H` / `H1_L` — hourly pivots aggregated from the same 15M tape.
* `PDH` / `PDL` / `PREV_CLOSE` — prior UTC day.
* `SESSION_OPEN` — the day's opening price (the O/C levels).
* `TL` — a twice-tested trendline's test price, from `trendline_key`.

`nearest(...)` returns only **reactable** levels (≥2 tests, or a structural
O/C/PD level, or two kinds stacked on it) on the retrace side, inside reach.

`trend_grade(df, i, direction)` reads the drift's efficiency (net / total
travel over 24 bars), its magnitude in ATR and the ATR expansion, signs it by
agreement with the trade, and returns `STRONG` (≥0.55), `BUILDING` (≥0.30),
`WEAK`, or `AGAINST` (≤−0.30, the tape trending the other way). It also returns
the entry distance the grade justifies: 0.35 ATR for STRONG up to 1.10 for
AGAINST.

### 3.2 `path_plays._level_anchor` — quote PAST the level, stop behind the sweep

Runs in `_settle` after the invalidation is priced, on the geometry that is
actually going to rest:

* only for a resting quote more than 0.30 ATR from the market;
* take the nearest reactable level on the retrace side within the trend's reach;
* put the entry **`SWEEP_ATR` = 0.30 ATR beyond that level** (deeper, i.e. where
  the sweep ends);
* put the stop behind the sweep at `max(clearance, noise envelope, 0.80 ATR)`,
  never carrying more risk than the plan's own and never less than the final
  band's floor;
* the target never moves; `_valid_rewrite` still enforces retrace side, risk
  budget and MIN_RR.

Refused when there is no level, when the move is under 0.15 ATR, when the plan's
own risk is under 0.80 ATR, or when the level-stop would need more risk than the
plan carried. The trade keeps its own order in every refusal.

### 3.3 Trend-aware carry threshold

`_play_continuation` now takes its "this quote is a wish" threshold from
`trend_grade`: a STRONG trend starts carrying quotes out to a third of an ATR,
a rotational tape keeps the full 0.60. It changes nothing on these tapes at the
chain (same fills and TPs), but it is what makes the mechanism read the trend
instead of a fixed number.

### 3.4 Regime veto — measured, and OFF

`play()` can stand a path down when the regime contradicts it (a range fade in a
STRONG trend, a continuation AGAINST the trend). It is correct about the tape
and it costs money: **dev +408.88 → +393.88, holdout +523.22 → +488.07**, losing
one dev and two holdout targets. The flagged paths produced the winners, so the
veto ships wired and OFF (`ATLAS_PATH_REGIME=0`, the default). The trend read is
used where it changes the *entry*, not as a veto on the thesis.

## 4. Chain measurements (dev / holdout, resolved fills)

| configuration | dev | holdout |
|---|---|---|
| HEAD before this turn (baseline) | +408.88 | +523.22 |
| `LEVEL_ANCHOR=1`, regime off | **+414.91** | **+536.51** |
| regime on, anchor off (rejected) | +393.88 | +488.07 |
| both (rejected) | +393.88 | +488.07 |
| pairing on, target carried (rejected) | +408.88 | +453.32 |
| pairing on, target extended ×0.5 leg (rejected) | +398.00 | +431.34 |
| pairing on, target extended ×1.0 leg (rejected) | +398.00 | +431.34 |

Per tape, anchor off → on (resolved pnl, `CHAIN with path_plays`):

| tape | off | on |
|---|---|---|
| nov16_20 | +266.52 | +266.52 |
| unseen_oct | +4.74 | +10.77 |
| sept_base | +122.62 | +122.62 |
| oos_base | +180.02 | +193.31 |
| nov12_13_base | +117.26 | +117.26 |
| holdout_sept | −78.44 | −78.44 |
| p0_week | +269.23 | +269.23 |

Same fills and same targets everywhere; the whole gain is better prices on two
trades (one per tape set). That is thin — it is shipped ON because it cannot
hurt a winner (it only ever moves an entry past a level with a tighter stop and
an unchanged target), not because two trades are statistically convincing.

## 5. How good are the continuation paths? (journal census)

Development (78 signals with outcomes):

| family | n | fills | TP | SL | WR | pnl | EV/trade | avg R |
|---|---|---|---|---|---|---|---|---|
| continuation | 53 | 42 | 14 | 21 | 40.0% | +115.38 | +2.75 | +0.33 |
| range | 19 | 9 | 3 | 6 | 33.3% | +38.83 | +4.31 | +0.56 |
| sweep | 6 | 5 | 0 | 4 | 0.0% | −45.04 | −9.01 | −1.00 |

Holdout (81 signals):

| family | n | fills | TP | SL | WR | pnl | EV/trade | avg R |
|---|---|---|---|---|---|---|---|---|
| continuation | 63 | 44 | 16 | 23 | 41.0% | +238.39 | +5.42 | +0.50 |
| range | 10 | 5 | 0 | 4 | 0.0% | −33.86 | −6.77 | −1.00 |
| sweep | 6 | 6 | 2 | 3 | 40.0% | +6.82 | +1.14 | +0.08 |

Per path (pnl dev / holdout):

| path | dev | holdout | read |
|---|---|---|---|
| BOUNCE_JOIN | +57.48 (24) | +126.20 (24) | the book's engine, both sets |
| STAIRCASE_REJOIN | +26.10 (3) | +83.90 (4) | small n, both positive |
| SWING_ZONE | +42.14 (1) | +39.21 (2) | small n, both positive |
| RECLAIM_CONT | +25.80 (2) | +17.58 (1) | small n, both positive |
| RANGE_FLOOR_RETEST | +39.87 (11) | 0.00 (1) | dev only |
| M5_MICRO_RECLAIM | +1.98 (8) | +2.92 (16) | flat |
| M5_TREND_CONT | −2.50 (5) | −1.77 (8) | **with-trend path, 25%/20% WR** |
| M5_GROUPED_LEG_RETEST | −16.38 (4) | −16.36 (6) | negative both, 0 TP holdout |
| CONTINUATION_ANCHOR | −25.22 (2) | — | negative |
| CRT_RANGE | 0.00 (2) | −14.31 (5) | 0 fills dev, negative holdout |
| RANGE_FILL | −3.09 (2) | −11.18 (3) | negative both |
| AV_SWEEP | −45.04 (6) | +6.82 (6) | negative dev |

The continuation family carries the book (+115 dev, +238 holdout), and the two
paths with "trend" in the name are the weakest of it. That is the honest state:
joining a trend pays in this book through BOUNCE_JOIN / STAIRCASE_REJOIN, not
through M5_TREND_CONT, whose problem is entry shape rather than thesis, and no
threshold or veto moved it in this turn.

## 6. What this means for the two questions

* **"Move the entry and extend the target — does it solve the misses?"** No,
  measured twice. At the chain the pairing with an extended target is +398.00
  dev / +431.34 holdout against +408.88 / +523.22 without it, and the tape study
  says why: 1.2R has the best expectancy of 1.2/2/3R at every entry distance, so
  a wider target loses more often than it pays more.
* **"Should the bot see levels and the trend?"** Yes — and now it does, in the
  direction the tape supports: the level is a sweep magnet, so the quote goes
  past it, never on it.

## 7. Reproduce

```bash
python3 pa_tape_study.py                         # tape, levels, depth, entries, targets
ATLAS_LEVEL_ANCHOR=0 python3 play_probe.py --faithful --dirs <tapes>   # chain off
ATLAS_LEVEL_ANCHOR=1 python3 play_probe.py --faithful --dirs <tapes>   # chain on
ATLAS_PATH_REGIME=1  python3 play_probe.py --faithful --dirs <tapes>   # veto (rejected)
ATLAS_PA_PAIRING=1 ATLAS_PA_PAIRING_TARGET=ext0.5 python3 play_probe.py --faithful --dirs <tapes>
python3 pa_pair_probe.py                         # raw pairing families, dev vs holdout
python3 -m unittest discover -s tests -p "test_*.py"
```

Default switches after this change: `ATLAS_LEVEL_ANCHOR=1`, `ATLAS_PATH_REGIME=0`,
`ATLAS_PA_PAIRING=0`, `ATLAS_PA_PAIRING_TARGET=plan`.

## 8. Limits of the evidence

* The level judge changes two trades; its per-tape table is flat everywhere else.
  Treat it as a correct-but-small repair, not a performance step.
* The tape study's level table mixes touches from both sides; it is a directional
  read (sweeps dominate at ≥2 tests), not a per-side probability.
* The regime veto and the extended-target pairing are measured and rejected on
  these tapes only; they stay wired and switchable, and a future tape set can
  re-measure them.
* No claim is made that M5_TREND_CONT is fixed. It is the next real problem.
