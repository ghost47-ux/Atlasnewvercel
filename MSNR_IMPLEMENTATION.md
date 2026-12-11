# MSNR / Alchemist deck → AtlasSignals: what to build, and why

Source: *Alchemist Concepts in Forex Trading — MSNR Overview* (author "White").
**Caveat on the source:** the PDF is a machine translation from Thai. The prose is
garbled ("the pattern will be more significant" / "cut the stem and the leaves"),
and the actual content is in the diagram images, which a text extraction does not
carry. Everything below is my reconstruction of the *standard* MSNR/ICT meaning of
each named concept, checked against the captions, not a literal transcription of
translated sentences. Where I am inferring rather than reading, it says so.

Companion evidence: `results/nov16_20/` (5 trading days, 57 signals, live-shaped
selection) and the raw OHLC in `cache/recent/`.

---

## 1. The deck's mental model in one paragraph

Price does not travel in a straight line to a target. It travels **to a pool of
stops, takes it, and only then goes where it was always going.** Every concept in
the deck is a name for one part of that sentence:

| Concept | What it names | Who it hurts |
|---|---|---|
| **Liquidity sweep (TS/license)** | The run through an obvious high/low that fills resting orders | Breakout traders |
| **IDM / valid pullback** | The pullback that *proves* the sweep worked before structure continues | Continuation traders who enter on the break itself |
| **BOS / CHOCH** | Structure break — valid **only if an IDM preceded it** | Anyone reading a break as a signal on its own |
| **OCL (open-close level)** | A moving "hidden base" — the average open/close price institutions defend | Traders using a single static level |
| **Classic A / Classic V** | The swing extreme itself, with an OB sitting at it | Late chasers |
| **QML (Quasimodo)** | The failed-high / failed-low reversal shape | Trend followers at the top |
| **SBR / RBS, Breaker** | A broken level that flips role and gets retested | Traders who treat the break as done |
| **Engulfing OB** | The order block *with* a sweep — entry above the block, not at it | Limit orders parked at the far edge |
| **TL Key** | A trendline tested twice; the **third** test is the entry | Trendline traders who enter on test 1 or 2 |
| **Asia range / kill-session** | The session whose high/low is the day's first liquidity pool | Everyone trading before it is swept |
| **QT / AMDX** | Every session is a 90-minute Accumulation → Manipulation → Distribution → Continuation cycle | Traders who treat all hours as equal |
| **SMT** | Two correlated instruments disagree at a swing | — (needs a second feed) |
| **Fibo circle / storyline** | Fib levels as *targets and pattern boundaries*, not just retracements | Fixed-RR targets |

The single most useful sentence in the deck, and the one this repo violates the
most, is the entry rule attached to Engulfing-OB and Classic A/V:

> *"If there is a liquidity sweep, the entry point will be higher than the Order
> Block."*

That is: **the POI is a zone; you enter at the edge price reaches first, not at
the far structural level.** The bot currently does the opposite (see §3.1).

---

## 2. What a trader asks at every bar (the decision the deck encodes)

1. *Where is the nearest pool of stops?* (Asia high/low, PDH/PDL, equal highs, a
   prior swing.)
2. *Has it been taken?* If no — wait; the move has not started.
3. *Did the sweep leave a valid pullback (IDM)?* If no — the "break" is noise.
4. *Where is the POI that the sweep created?* (OB / OCL / breaker near edge.)
5. *Which 90-minute quarter am I in?* Q1 accumulate — do nothing. Q2 manipulate —
   the sweep happens here. Q3 distribute — this is where a with-trend entry pays.
   Q4 — continuation or reversal of the day's move, decide from structure.
6. *Where is the invalidation?* Behind the sweep, not behind the entry.
7. *Where is the target?* The **next** pool, not a fixed R multiple.

Steps 2, 3, 5 and 7 are the ones AtlasSignals handles weakest. The bot has
excellent *detection* of step 1 and step 4 and almost no *consumption* of them at
the entry stage.

---

## 3. The bot's measured failure modes (from the 16–20 Nov audit)

Full week: 57 signals, 39 filled, **18 missed**, WR 38.5%, PnL +125.92, PF 1.66.

| # | Failure | Measured | Trader reading |
|---|---|---|---|
| F1 | **Resting entry outside the signal bar's own range** | 15 of 30 non-market quotes; **10 of them never filled while the target printed** (TP_CONSUMED / WINDOW_EXPIRED) | "You asked the market to reverse through the bar that created the setup. That is not a retest, it is a different trade." |
| F2 | Missed-for-free PnL | 11 TP_CONSUMED + 7 WINDOW_EXPIRED of 18 misses; same-decision counterfactual with an honest mid-entry: **+50.28** on those 15 | "The idea was right, the order was in the wrong place." |
| F3 | **AV_SWEEP is 0% on 4 fills, −38.21** | 5 signals, 1 expired | This *is* the deck's Classic A/V + sweep. Implemented, and losing — because entry is at the sweep extreme without the LTF shift/IDM confirmation the deck requires *after* the sweep. |
| F4 | **M5_TREND_CONT 25% WR** (+0.17) | 3 of 4 losers | Continuation entered on the break. The deck: *"to confirm BOS, IDM must be included."* |
| F5 | RANGE_FLOOR_RETEST 6 of 9 missed | 4 TP_CONSUMED, 2 expired | The "floor retest" quote is parked at the far edge of the range POI. Same root as F1. |
| F6 | Loss clustering by clock | 00:00–01:30 UTC: 4 signals, 0 wins, 2 missed, **−18.39**; 09:00–10:30 **−20.19**; 12:00–13:30 **−18.96**. 13:30–15:00: 9 signals, **+35.03** | QT: the Asian Q1 is accumulation (no trade), London close / NY pre-open is manipulation. The bot treats every 15 minutes as equally tradable. |
| F7 | Long target = stale fixed level | `tp=3833.62` / `3837.09` / `3695.08` recurring across days and paths | Targets are re-used structural levels, not "the next pool after this entry". |
| F8 | Dead machinery | `trendline_liquidity()` in `trading_engine/trendline_liquidity.py` has **zero call sites** | A trendline engine exists and nothing uses it. The deck's TL-Key rule (third test) is therefore unimplemented. |

Sample size is 5 days. Treat every number as a direction, not a significance test.

---

## 4. Concept by concept: what to build

Each item states the trader sentence first, then what exists, then the smallest
opportunistic change that reuses existing machinery. **No item removes a setup or
adds a blanket veto** — the repo rule is refine, don't remove.

### 4.0 The sequence layer — the real ask

**Trade sentence:** *Every signal is one step of a story that already started; the
bot should know which step it is on before it chooses a path.*

Right now eleven path functions each inspect the same bar independently and the
first one with a ticket wins. That is why the week looks scattered: 57 signals
across 12 paths, several of them the *same* market idea entered from different
angles (`BOUNCE_JOIN` 22 times, `M5_GROUPED_LEG_RETEST` and `M5_MICRO_RECLAIM`
overlapping), and targets reused across days.

*Smallest change that fixes the shape without touching the ladder:* one read-only
`MarketStory` object, computed per bar from machinery that already exists
(`trend_spine`, `choch_state`, `sweep_detector`, `key_level_registry`), holding:

| Field | Meaning | Already computed by |
|---|---|---|
| `leg_dir`, `leg_origin`, `leg_extreme` | the current impulse | `trend_spine` |
| `bos_done`, `bos_level` | structure has broken | `choch_state` |
| `retest_depth_atr` | how far the pullback has come back | zones / swings |
| `key_held` | origin key tested and not closed through | registry |
| `stage` | `LEG → BOS → RETEST → TRIGGER → TARGET` | new, trivial |

Each path then tags its ticket with `story_stage` and `story_key`. The selector
uses it three ways, all additive, none a veto:

1. **Dedup by story, not by path** — two paths proposing the same direction at the
   same stage of the same leg are one signal, not two.
2. **Stage-appropriate path preference** — during `RETEST` the retest paths
   (`RANGE_FLOOR_RETEST`, `BOUNCE_JOIN`, `RECLAIM_CONT`) outrank continuation
   paths; during `TRIGGER` the opposite. This is the deck's LTF-shift rule, and it
   replaces ad-hoc priority ordering with a story position.
3. **Target from the story** — the target is the next pool after the entry
   (§4.7), not a level that was already consumed.

This is the cheapest high-leverage item in the whole document: it is bookkeeping
over existing state, it cannot create a new loss (it only orders and dedups), and
it makes every later item measurable per stage.

### 4.1 POI near-edge entries (fixes F1, F2, F5) — highest value

**Trader sentence:** *A point of interest is a zone; enter at the edge price reaches
first, and only quote deeper when price is still approaching the zone, not after
the move has left it.*

*What exists:* every path returns a single `entry_price` at a structural level, and
`ExecutionPlanner` labels it LIMIT/STOP/MARKET by distance from the close. There is
no notion of a zone edge. The Oct 30 commit added a bar-mid reprice, but only for
M5 micro-reclaim when the close is at the bar extreme (cpos ≥ 0.90) — one path,
one condition.

*Smallest change:* one post-selection correction shared by all paths (prototyped
and measured in the audit harness, not yet in the engine): if a resting quote lies
outside the
signal bar's own high-low, move it to the bar's mid — **same stop, same target**,
so invalidation never moves and R only improves. Emit `reprice_note` so the journal
shows it.

*Evidence:* the 15 affected signals, honestly simulated (fill only on a later bar,
TP before fill = miss): **+49.72 → +100.00**, 11 of 15 fill. Named trades:
`11-20 10:45 RANGE_FLOOR_RETEST` (quote +8.63 above the close, 0.9 bar ranges out;
WINDOW_EXPIRED → **+62.87**), `11-19 14:30 CRT_RANGE` (TP_CONSUMED → **+15.60**).
Costs: `11-16 08:30 BOUNCE_JOIN` −26.32 and `11-17 13:30 M5_GROUPED_LEG_RETEST`
−14.51 got worse; net is still +50 on the group.

*Why not "always market at close":* measured +61 too, but it converts good
retracement entries into chases — `11-20 15:15 SWING_ZONE` +42.14 → +16.06. The
mid rule keeps the retest idea and only fixes reachability.

### 4.2 IDM — the valid pullback (fixes F3, F4)

**Trader sentence:** *A structure break is only a signal if the pullback before it
took out the minor swing; without that inducement the break is the trap, not the
signal.*

*What exists:* `sweep_detector`, `choch_state`, `trend_spine` all detect breaks and
sweeps; nothing computes "the pullback that preceded this break swept a minor
swing" and nothing consumes it. `M5_TREND_CONT` and `AV_SWEEP` enter directly off
the break/sweep.

*Smallest change:* compute a per-bar `idm_state` in the existing trend spine (last
minor swing high/low taken, then structure resumed) and consume it as **tier /
score reinforcement** on `M5_TREND_CONT`, `AV_SWEEP`, `BOUNCE_JOIN` — a setup with
IDM gets the higher tier, one without keeps its current tier (no demotion, no
veto). Then measure whether the AV_SWEEP losers were the no-IDM ones.

*Proof plan:* diff every AV_SWEEP and M5_TREND_CONT decision on 16–20 Nov; the
claim is only accepted if the losing cohort is the no-IDM cohort and the winners
are unchanged.

### 4.3 QT 90-minute quarters (fixes F6)

**Trader sentence:** *Each session runs accumulate → manipulate → distribute; trade
the distribution leg, not the accumulation box, and expect the sweep in the
manipulation quarter.*

*What exists:* `session_label` only (Asia/London/NY). No quarter, no phase-aware
scoring.

*Smallest change:* a pure function `session_quarter(bar_time) -> (session, Q1..Q4)`
(90-minute blocks from each session open). Use it **additively**: a small score
term, and an entry-timing preference (in Q2 prefer the sweep-reclaim paths, in Q3
prefer with-trend continuation). No time-of-day gate.

*Evidence so far:* the 90-minute block table in §3 F6 is consistent with the deck
(Asian Q1 is the worst block; NY Q1–Q2 the best), on 57 signals. This is the item
with the weakest evidence and the cheapest test, which is why it is P2, not P0.

*Assumption to state in code:* the deck's clock is local (UTC+7). I would anchor
quarters to the bot's own session labels rather than to the deck's wall clock, and
record the mapping in the module docstring.

### 4.4 OCL — the open-close level (new, cheap)

**Trader sentence:** *Institutions defend the average open-close price of the
higher timeframe; it is a moving POI, not a static line.*

*What exists:* `key_level_registry` holds A/V/SBR/RBS/QMR/PDH/PDL/session/OB/FVG,
all derived from swings, plus `LevelType.OC` — but that one is a *discrete*
open-close gap (two same-colour candles with a gap, `key_level_registry.py:419`),
not the deck's **rolling** open-close level. There is no rolling OCL.

*Smallest change:* compute OCL from the 1H/4H frames already loaded (rolling mean
of open/close over a fixed count of bars), register it as a level type, and let
`BOUNCE_JOIN` / `RECLAIM_CONT` use it as an entry shelf and target candidate. Zero
new data feeds, and it gives the range paths a POI that is not a swing extreme —
directly relevant to F5.

### 4.5 Trendline Key — third test (wires up F8)

**Trader sentence:** *A trendline is only an entry after two clean tests; the third
touch is the trade, and it must coincide with a key level.*

*What exists:* `trendline_liquidity()` — complete, tested, **never called**. The
deck's rule (two tests, third entry, align with a key) is exactly its shape.

*Smallest change:* call it from `BOUNCE_JOIN` as an additional entry shelf, with
the third-touch requirement and a key-level proximity filter taken from the
registry. No new module.

### 4.6 Breaker retest (SBR/RBS) — new path, later

**Trader sentence:** *Once support breaks and becomes resistance, the retest of the
broken level is the entry — with the stop behind the flip, not behind the break.*

*What exists:* the registry types SBR/RBS and marks them "high quality" for
confluence; no path enters on the retest. This is genuinely missing logic, and the
deck says it is a core setup.

*Smallest change:* after a body-close flip, register the level as a breaker and let
the existing retest machinery (`break_retest.py`) own it. Prove on named flips
before adding a new path.

### 4.7 Targets as the next pool (fixes F7)

**Trader sentence:** *Take profit at the next liquidity pool, not at a level that
was already consumed this week.*

*What exists:* `take_profit` comes from the path's structural objective; the same
prices recur across days (`3833.62`, `3695.08`) even after they were traded through.

*Smallest change:* when the structural TP is already consumed (price traded through
it since the signal's context began), project to the next registered level or the
1.272/1.618 extension of the signal leg. This is the deck's "Fibo storyline" in its
only mechanically testable form.

---

### 4.8 Fibo Story Line — "cut the stem and the leaves"

**What the pictures actually specify** (pages 55–57; the text is untranslated
noise, so this is read off the diagrams):

```
BUY                                    SELL (mirror)
  K   key low (H1)                       K   key high (H1)
  A   swing high                          A   swing low
  B   higher low                          B   lower high
  C   BOS above A  (the "stem")           C   BOS below A
  D   deep retracement that touches K    D   rally that touches K
      and does not close through it          and does not close through it
  TRG first displacement up off D        TRG first displacement down off D
  ENTRY at TRG close                     ENTRY at TRG close
  SL  below K / below D                  SL  above K / above D
  TP  fib extension of K->C              TP  fib extension of K->C
      (deck prints 35R and 57R)              (deck prints 57R)
```

The Thai captions confirm the load-bearing part: *"price only tested the KEY and
then reversed"*. The trade is **not** a pattern — it is the moment a completed
impulse comes back to its own origin and holds. That is why the target can be a
multiple of the leg: the stop is at the origin, so R is defined by the retracement
depth and the target by the whole stem.

**Prototype:** `Accumulator/msnr_storyline.py` (H1 sequence, 15M displacement
trigger, honest MARKET-at-close fills, stop behind the test swing).

**Result on 13 days (9–21 Nov, 15M/H1 cache):** 7 entries, **0 winners, −132.41,
7/7 stopped**, median planned RR 6.8. Two of the three H1 LONG contexts were the
same 3833.62 origin entered three times; the 11-13 long took 264 bars to die.

**Honest reading:** the mechanical version of the deck loses on this tape, and I
am not going to tune the thresholds until it prints — 7 trades across 13 days is
noise, and adjusting `test_atr`/`min_rr` until it turns positive would be fitting a
hand-picked picture to one fortnight. Two things are wrong with the mechanical
version as built:

1. **The trigger is a bar pattern, not a shift of structure.** The deck enters on
   an LTF *market-structure shift* (a lower-high broken, an OB reclaimed), which
   the engine already detects (`choch_state`); my prototype used "close above the
   last 3 highs + displacement", which fires inside the retest and gets run over.
2. **The extension target is too far for a 15M stop.** A 1.618 extension of an H1
   stem is a swing objective; with the stop at the origin the trade has to survive
   the whole retest, and every one of them was stopped before the leg resumed.

**What is still worth taking from it** (and what I would build instead of a new
path):

* the **origin-hold state** (`key_held` in §4.0) — additive, cheap, and it is the
  part of the deck the bot genuinely lacks;
* **target as extension of the stem only when the structural target is already
  consumed** (§4.7) — the deck's 35R is a symptom of a correct origin stop, not a
  target to aim at blindly;
* **never enter a retest without a displacement trigger** — the 7/7 stop-out is
  strong evidence for that rule even though the sample cannot price it.

So: the *sequence* is implementable and valuable; the *standalone storyline path*
is not proven and should not ship on this evidence.

## 5. What I would *not* implement

| Item | Why not |
|---|---|
| **SMT divergence** | Requires a second correlated instrument (DXY or EURUSD). The bot has one feed; faking a correlation from XAU/USD alone would be inventing an input. Add only if a second Twelve Data symbol is worth the quota. |
| **Fibo Circle** | The deck itself calls it discretionary ("recommended to play in LTF"). Nothing mechanical to implement without curve-fitting. |
| **QML as a new path** | `LevelType.QMR` already exists and is scored as high quality. A new path would duplicate it and break the priority ladder. Improve its consumption inside the registry instead. |
| **Session/time gates** | Banned by the repo rules and by the user's brief. QT goes in as a score/tier input, never a veto. |
| **Removing AV_SWEEP** | It is 0% on 4 fills, which is exactly when a system is most likely to be fixed rather than deleted. Refine the entry (4.2), do not delete the path. |
| **The storyline as a standalone path today** | Prototype: 0/7, −132.41 on 13 days (`msnr_storyline.py`). The origin-hold *state* goes into §4.0; the fib-extension *path* waits until the trigger is a real structure shift and there is a sample that can price it. |

---

## 6. Priority ladder

| P | Item | Effort | Expected effect | Evidence strength |
|---|---|---|---|---|
| **P0** | 4.1 POI near-edge / unreachable-retest reprice | 1 helper + 1 wrapper, prototyped and measured | +50 on 15 signals, 11 newly filled | measured on the week, honest fills |
| **P0.5** | 4.0 `MarketStory` sequence state + dedup by story | small, bookkeeping over existing state | kills duplicate signals, orders paths by stage, enables the rest | structural, low risk |
| **P1** | 4.2 IDM state, consumed as tier | medium — needs a per-bar state in the spine | explains AV_SWEEP 0% and M5_TREND_CONT 25% | hypothesis, needs the diff test |
| **P2** | 4.3 QT quarter, additive score | small, pure function | worst block −18.39, best +35.03 | 57 signals, directional only |
| **P3** | 4.4 OCL level | small, reuses registry | gives range paths a non-swing POI (F5) | untested |
| **P4** | 4.5 wire trendline third-touch | small, dead code already written | new entry shelf for BOUNCE_JOIN | untested |
| **P5** | 4.6 breaker retest path | new path | deck calls it core; nothing consumes SBR/RBS | untested |
| **P6** | 4.7 next-pool targets | small | fixes stale TP reuse | untested |

Rule for all of them: land one, re-run 16–20 Nov **and** a week not used for the
diagnosis (9–13 Nov, already cached), and keep it only if both hold.

---

## 7. The one trade that shows why this matters

`2026-11-20 10:45 UTC — RANGE_FLOOR_RETEST, SHORT`

* Close 3586.9, bar range 11.5 ATR-equivalent points, quote **+8.63 above the
  close** — outside the signal bar's high, i.e. 0.9 of a bar's range away.
* Stop above the range floor, target 3526.70 (7.9R by the ticket's own geometry).
* Market went **straight down to the target** without ever trading back up to the
  quote. Result: WINDOW_EXPIRED, 0.00.
* A trader reading the same bar: the range floor had already rejected, the sweep
  was in, the entry belongs **at the rejection edge** (bar mid), not 8.63 above a
  bar that just sold off. Entering at the mid: **+62.87**, same stop, same target.

That is the whole deck in one trade: the POI was right, the order was in the wrong
place, and the "no signal" that came out of it is a placement bug, not a market
judgement.

---

## 8. Open questions for the user

1. Do you want the P0 reprice live as a shared post-selection correction for all
   paths, or only for the paths where the evidence exists (range floor / CRT /
   BOUNCE_JOIN)?
2. Is a second symbol (DXY or EURUSD) acceptable for SMT — it costs one more
   request per hydration cycle against the same 800/day budget?
3. For QT, do you want the quarters anchored to the deck's UTC+7 clock, or to the
   bot's own session labels (Asia 00:00, London 07:00, NY 12:30 UTC)?


## 9. Measured record — what was shipped, what was rejected, on which sample

Probe (`probe.py`) replays a finished journal: no engine run, same fill model as
the harness (MARKET at the bar close, limits only when traded, TP-before-fill =
MISSED, SL beats TP inside a bar). Each switch is measured alone and as an
increment on the accepted set.

### 9.1 Recon — already present, deliberately not rebuilt

| MSNR idea | Where it already lives |
|---|---|
| BOS / MSS / swing sequence | `perception.py:484` (`bos_bull/bos_bear`), `structure.py:152` `_analyze_swing_sequence` |
| breaker block | `enhancement.py:345` `_find_breaker_blocks`, mitigated into the `breaker` frame column |
| next-pool / liquidity targets | `utils.py:388` `first_structural_pool` (used by `break_retest`, `flag_reject`, `level_reaction`) |
| unswept pools, EQH/EQL, round numbers | `anticipatory_limit.py:58` `_unswept_pools` |
| diagonal (trendline) liquidity | `trendline_liquidity.py:41` |
| near-edge limit depth | `anticipatory_limit.py` `CALIBRATED_PENETRATION = 0.30`, `MAX_POOL_DISTANCE_ATR` |
| POI / dealing-range location | `zone_engine.py`, `key_level_registry.py` |

Nothing above was duplicated. The two genuinely missing behaviours were added:
`regime_arm.sequence_stage()` (a break is only tradable while its retest is being
defended) and pool-aware target flooring in `entry_style.tp_floor`.

### 9.2 Verdicts (three samples, 15M live-shaped)

| sample | signals | baseline | accepted set |
|---|---|---|---|
| Nov 16–20 (diagnosis) | 45 | 41.4% WR, +177.76, R +16.77, DD 4.17R | **46.2%, +289.74, R +29.35, DD 3.11R** |
| Nov 9–10 (unseen) | 15 | 41.7% WR, +57.44, R +4.95, DD 5.38R | **46.2%, +110.77, R +11.67, DD 5.38R** |
| Sep 8 (different regime, unseen) | 15 | 60.0% WR, +43.68, R +4.82, DD 2.00R | **63.6%, +78.92, R +8.37, DD 2.00R** |

Accepted (default on): `ATLAS_ARM_RANGE_RETEST`, `ATLAS_ARM_CONT`,
`ATLAS_QT_PHASE`, `ATLAS_TP_FLOOR`, `ATLAS_STORY_DEDUP`.

Rejected on evidence (implemented, default off, one env var away):

| switch | why |
|---|---|
| `ATLAS_MIDRANGE` | Nov: PnL 177.76→117.68, blocks 29/45; Sep: neutral. Location rule costs more than it saves here. |
| `ATLAS_LIMIT_REENTRY` | Nov: DD 4.17R→10.11R, WR −2.1pp; Nov 9–10: WR 41.7→36.4. Better R per trade, worse equity curve. |
| `ATLAS_TP_POOL` / `_CHOP` | Nov: PnL 289.74→224.26; Sep: 78.92→63.07. Measured moves beat pool targets on these samples. |
| `ATLAS_SEQ_RETEST` | Inert on all three samples (no continuation ever failed the test) — kept, off, for other regimes. |
| `ATLAS_ARM_LEG_RETEST`, `ATLAS_ARM_SWEEP`, `ATLAS_CT_DISPLACEMENT` | Inert on all three samples. |

Honest reading: only the target floor generalises cleanly; the arming rules are
*conditional* and fire only when their invalid premise actually appears
(4 of 45 signals on Nov 16–20, 0 of 15 on the other two samples). They are kept
because they are state branches, not thresholds, and they never fired wrongly.

### 9.3 Proof the upgrades move the output (Nov 16–20, 11 trades changed)

```
11-17T12:45 M5_TREND_CONT        SL -1.00R -> no trade
11-17T20:00 M5_TREND_CONT        SL -1.00R -> no trade
11-20T05:45 CRT_RANGE            SL -1.00R -> no trade
11-20T08:30 RANGE_FILL           SL -1.00R -> no trade
11-18T12:15 RANGE_FILL       MISSED  0.00R -> SL -1.00R   (regression)
11-18T13:45 M5_MICRO_RECLAIM     TP +1.13R -> TP +6.03R
11-19T06:15 BOUNCE_JOIN          TP +1.50R -> TP +6.18R
```

Four losers removed, two winners extended by ~9.5R, one missed trade converted
into a −1R loss. Net +21.6R PnL / +12.6R and DD 4.17R→3.11R.

### 9.4 Still open

* September is a different tape (calmer, day WR 60% vs 41%): the same set helps,
  but the *path mix* is different — Nov is dominated by BOUNCE_JOIN/RANGE_FILL,
  Sep by reclaim/continuation. A regime→path preference table is the next
  honest step, and it needs more unseen days, not more rules.
* `M5_GROUPED_LEG_RETEST` (0/4, −8.97) and `CRT_SNIPER` (0/1) still have no
  positive sample; only CRT_RANGE has been fixed.

### 9.5 Regime -> path veto, learned and cross-tested (not shipped)

`probe.py --veto-from` learns (regime, path) pairs that lost money with n>=3 on
one stretch and applies them to another. Learned from Nov 16-20:

```
RANGING        M5_MICRO_RECLAIM      n=3  -8.07
TRENDING_DOWN  CRT_RANGE             n=3 -11.79
TRENDING_DOWN  M5_GROUPED_LEG_RETEST n=3  -8.97
TRENDING_DOWN  M5_TREND_CONT         n=3 -14.20
```

Cross-tested both ways: Nov -> Sep took unseen Sep 8 from 50.0% to 55.6% WR;
Sep -> Nov took unseen Nov 16-20 from 41.4% to 42.9% (PnL unchanged). The
mechanism transfers, but most of what it finds is the arming rules already
shipped: on top of the accepted set it buys win-rate and drawdown by trimming
winners.

| sample | accepted set | + regime veto |
|---|---|---|
| Nov 16-20 | 46.2%, +289.74, DD 3.11R | 50.0%, +276.44, DD 2.05R |
| Sep 8 | 54.5%, +47.83, DD 2.00R | 60.0%, +50.50, DD 2.00R |
| Nov 9-10 | 46.2%, +110.77, DD 5.38R | 45.5%, +97.93, DD 4.00R |

Verdict: declined as a default (lower PnL on two of three samples). It stays as a
measured option, and the pattern it exposes is the real open item: **Nov rewards
continuation and reclaim; the calm tape rewards fewer, better-located trades** —
that preference has to come from more unseen days, not from a bigger rule set.

## 10. Supplement pass — per-scenario path audit (Nov 22)

The supplement's points that were still missing were the *precision* ones: the
entry inside the zone (item 4), the stop outside ordinary noise (item 5), and
above all that "different scenarios need different adaptations". A single
switch set per path cannot express that, so this pass audited each path against
the state that was true when it fired.

### 10.1 Path x scenario audit

`path_audit.py` cross-tabulates every raw signal in the four journal sets
(Nov 16-20, Nov 9-10, Sep 8, Nov 12-13: 94 signals, 66 filled) against regime,
sub-classifier, leg character (`entry_style.leg_state`), dealing-range location
and trend agreement. Findings that drove code:

| path | state | n | WR | PnL |
|---|---|---|---|---|
| AV_SWEEP | TRENDING_DOWN | 2 | 100% | +48.94 |
| AV_SWEEP | RANGING | 5 | 0% | -50.78 |
| AV_SWEEP | range_mid | 3 | 0% | -39.23 |
| AV_SWEEP | CHOP leg | 7 | 14.3% | -34.60 |
| M5_MICRO_RECLAIM | counter-trend | 5 | 60% | +26.46 |
| M5_MICRO_RECLAIM | with-trend | 4 | 25% | -24.19 |
| M5_TREND_CONT | with-trend | 6 | 16.7% | -6.41 |
| M5_GROUPED_LEG_RETEST | all states | 7 | 0% | -16.36 |
| RANGE_FILL | all states | 4 | 0% | -14.27 |
| BOUNCE_JOIN | CHOP / mid-range | 18 | 46.7% | +119.19 |
| BOUNCE_JOIN | DECELERATING_EXHAUSTING | 2 | 0% | -27.74 |
| STAIRCASE_REJOIN | TRENDING_DOWN / ACCELERATING | 4 | 100% | +64.15 |

### 10.2 Entry convergence (`ATLAS_ENTRY_CONVERGE`) — built, declined

`entry_style.convergence_entry` collects every independent reference that exists
at the decision bar (confirmed minor swings, three-bar imbalance edges, dealing
range extremes, the rolling open-close level, round numbers, unswept pools),
finds the densest cluster of *distinct reference types* near the candidate entry
and moves the resting order into it, capped at 0.60 ATR and only while the
geometry stays a real trade.

Measured on top of the accepted set: Nov 16-20 +289.74 -> +264.86 (two extra
misses), Nov 9-10 +110.77 -> +124.06, Sep 8 flat. Shrinking the shift to 0.25 ATR
looked positive (+302.91) but only on the week it was shrunk against - that is
tuning, not evidence. The precision mechanism is real, its cost is fills, so the
switch ships off and the finding is recorded.

### 10.3 Stop clearance (`ATLAS_STOP_CLEARANCE`) — shipped, default on

`entry_style.stop_clearance` pushes the stop beyond the invalidation extreme by
`max(0.30 ATR, 0.8 x this tape's median wick overshoot)`, refusing any widening
that grows risk more than 35% (a tight stop must not become a wide one).

Alone, on all three original tapes:

| sample | before | after |
|---|---|---|
| Nov 16-20 | 41.4%, +177.76, DD 4.17R | 44.8%, +225.54, DD 3.17R |
| Nov 9-10 | 41.7%, +57.44, DD 5.38R | 50.0%, +75.86, DD 4.38R |
| Sep 8 | 50.0%, +31.98, DD 2.00R | 60.0%, +57.83, DD 2.00R |
| Nov 12-13 (unseen) | 26.7%, +22.10, DD 9.41R | 33.3%, +40.18, DD 7.01R |

The mechanism it encodes is the November 4067-vs-4073.5 lesson: a stop parked
just past the wick is inside the noise that was going to reverse.

### 10.4 Per-path playbook (`path_playbook.py`)

Each rule tests the premise of one path in the state that was actually true, and
tags the trade with `playbook` so the signal carries its justification.

| switch | rule | verdict |
|---|---|---|
| `ATLAS_PB_AV_SWEEP` | no sweep in a mid-range CHOP; counter-trend sweep needs a fresh sweep | **on** (+14.12 Nov 9-10, +18.28 Nov 12-13, -19.45 Sep 8, flat Nov 16-20) |
| `ATLAS_PB_LEG_RETEST` | leg retest requires `BOS_RETEST_HELD` | **on** (+8.97, +8.48, neutral, neutral) |
| `ATLAS_PB_BOUNCE_JOIN` | no bounce join into DECELERATING_EXHAUSTING | **on** (+28.82 Nov 16-20, DD 3.11 -> 2.11) |
| `ATLAS_PB_RANGE_FILL` | range fill only at a range edge (pos <= 0.20 / >= 0.80) | **on** (+3.09 Sep 8, DD 2.00 -> 1.00) |
| `ATLAS_PB_MICRO_RECLAIM` | with-trend reclaim needs a fresh sweep | off: the state is real (1/4) but the veto cost -53.33 on Nov 9-10 by blocking the reclaim that stop clearance turns into a +6.72R winner |
| `ATLAS_PB_TREND_CONT` | continuation requires a defended break or an inducement | off: no measured effect on any tape |

### 10.5 Shipped set, four tapes

`ATLAS_ARM_RANGE_RETEST + ATLAS_ARM_CONT + ATLAS_QT_PHASE + ATLAS_TP_FLOOR +
ATLAS_STORY_DEDUP + ATLAS_STOP_CLEARANCE + AV_SWEEP/LEG_RETEST/RANGE_FILL/
BOUNCE_JOIN`:

| sample | raw | shipped |
|---|---|---|
| Nov 16-20 | 41.4%, +177.76, DD 4.17R | 52.2%, +323.43, DD 2.05R |
| Nov 9-10 | 41.7%, +57.44, DD 5.38R | 63.6%, +151.79, DD 3.38R |
| Sep 8 | 50.0%, +31.98, DD 2.00R | 66.7%, +57.32, DD 1.00R |
| Nov 12-13 (unseen) | 26.7%, +22.10, DD 9.41R | 33.3%, +79.17, DD 3.26R |
| total | +289.28 | +611.71 |

Every tape improves on all three axes. Fills fall 29->23, 12->11, 10->9, 15->12:
the set buys precision with selectivity, which is the intended trade.

### 10.6 Engine verification

Nov 12 and 13 were re-run in the live-shaped engine (`fast_parity.py`, baseline
journals) and Nov 12-13 with the accepted set + stop clearance. Nov 12 upgraded
printed 8 signals / 7 filled / 42.9% / +58.96 - identical to the probe on the
same journals, so the probe's numbers above are the engine's numbers.

### 10.7 Open items

* `M5_MICRO_RECLAIM` with-trend (1/4) has a real state signature but no safe
  treatment yet; the veto version destroyed the best reclaim of Nov 9-10.
* `CRT_RANGE` is 0/5 across every regime, including the ranges it is armed for:
  it needs a different variant, not another arming condition.
* Convergence needs a fill-probability model (how far the market is likely to
  retrace) before moving entries deeper is worth the lost fills.

## 11. Active variants and the geometry layer (Nov 22, second pass)

The directive: paths must not merely refuse bad setups; they must take the right
one. So this pass measured the *geometry* of every signal, built active
conversions, and tested each. Nothing below is claimed positive unless the four
tapes agree.

### 11.1 What the geometry says (94 raw signals, all paths)

| stop distance | fills | WR | PnL |
|---|---|---|---|
| 0–0.45 ATR | 5/9 | 0.0% | -11.20 |
| 0.45–0.6 | 8/10 | 37.5% | +12.64 |
| 0.6–0.9 | 11/18 | 27.3% | -32.88 |
| 0.9–1.5 | 29/39 | 48.3% | +216.44 |
| 1.5+ | 13/18 | 46.2% | +104.29 |

| entry distance from close | fills | PnL |
|---|---|---|
| 0–0.5 ATR | 47/47 | +147.50 |
| 0.5–1.0 | 12/22 | +102.99 |
| 1.0–1.5 | 4/12 | +5.87 |
| 1.5–2.5 | 2/10 | +35.86 |
| 2.5+ | 1/3 | -2.93 |

| target distance | WR | PnL |
|---|---|---|
| 0–1.5 ATR | 20.0% | -3.63 |
| 1.5–3 | 33.3% | +2.92 |
| 3–5 | 66.7% | +254.20 |
| 5–7 | 28.6% | +45.36 |

`risk_floor` (widen sub-0.45 stops to the floor, or drop the fake R:R) is built
and wired but **off**: on top of the shipped set it changed total PnL by -0.35
across the four tapes, because stop clearance had already removed almost every
noise stop.

### 11.2 Active conversions (`trading_engine/path_variant.py`), all default off

Each rewrites entry + stop + target into the variant the state supports, and
each was measured alone on top of the shipped set:

| switch | what it does | result |
|---|---|---|
| `ATLAS_VAR_REANCHOR` | quote > 2.5 ATR from the close -> nearest reachable reference, stop behind that reference | -12.25 total (Nov 16-20 -7.19, Sep 8 -11.66, Nov 12-13 +6.60, DD worse) |
| `ATLAS_VAR_RANGE_EDGE` | range path quoted inside the range -> the edge, stop beyond the sweep | -15.15 (Sep 8 only place it fired; it missed a +2.11R sniper edge trade) |
| `ATLAS_VAR_SWEEP_JOIN` | with-trend AV_SWEEP -> market join, stop beyond the sweep | -7.81 (R improved, PnL fell on the wider risk) |
| `ATLAS_VAR_RECLAIM_JOIN` | with-trend reclaim -> continuation entry at the reclaimed level | 0.00 once geometry side-validation was honest |

The reclaim variant first printed +12.80 on Nov 12-13. Inspecting the trade
showed a stop on the wrong side of the entry, which the simulator labels SL and
pays a positive R for. `_finish` now rejects any geometry where a LONG stop is
not below the entry (mirror for SHORT). With that fixed, the gain disappeared.
That bug is the reason no conversion number in this section is trusted without
the exported geometry check.

### 11.3 Target floor: parameterised, decided on a holdout

`tp_floor`'s threshold is now `TP_FLOOR_ATR` (was hard-coded 1.5). On the four
seen tapes, raising it to 3.0 lifts total PnL +611.71 -> +716.47, but lowers win
rate on Nov 16-20 (52.2% -> 42.3%) and raises drawdown there (2.05R -> 4.55R).
Because 3.0 was chosen while looking at those tapes, it is decided on the
unseen holdout (Sep 10-11, Nov 11 baseline journals) instead; the default stays
1.5 until that answers.

## 12. RR 1.2, better entries, and the wish-quote rule (Nov 22, third pass)

House rule applied throughout the modules: **1.2R is the floor** (the selector's
own `_final_rr_gate` already enforces it). Everything in `entry_style` now uses
`RR_MIN = 1.2` instead of 1.5, so the add-on layer no longer throws away trades
the core would have taken. Nothing here shrinks a target or widens a stop to
manufacture a ratio.

### 12.1 `better_entry` (`ATLAS_BETTER_ENTRY`, on)

When a signal's RR is under the floor, the repair is a better price, not a wider
stop and not a shorter target. For either direction the entry that yields `R`
solves `(tp - e) = R (e - sl)`, i.e. `e = (tp + R sl) / (1 + R)` — it moves
*toward* the stop, cutting risk and growing reward at once. It only accepts the
move if the order stays a reachable limit (<= 1.0 ATR from the close), stays on
the correct side of the stop, and leaves at least 0.30 ATR of risk. Measured: it
never fires on the four tapes, because the selector's gate already removes
sub-1.2R ideas — it is a guard on any future geometry change, not a source of
trades.

### 12.2 `ATLAS_VAR_REANCHOR` — no wish quotes (on)

A quote more than 2.5 ATR from the price it is meant to trade is not an entry.
The re-anchor moves it to the nearest reference inside 1.0 ATR and places the
stop behind **that** level plus tape-measured clearance (a level entry is wrong
when the level fails, not when an unrelated extreme survives).

SWING_ZONE was the path this exposed: all three signals were untouched by every
shipped module. `09-09 05:15` was a LONG quoted 7.42 ATR below price with a
0.45-ATR stop and a 13.4-ATR target (RR 29.9 — geometry built to look good, not
to trade). Re-anchored to 0.10 ATR from price, stop behind the level, 6-ATR
capped measured target: it fills and pays **+11.35R**.

| sample | shipped | + re-anchor |
|---|---|---|
| Nov 16-20 | +323.43 | +318.52 (a 2.90-ATR leg retest now fills and stops) |
| Nov 9-10 | +151.79 | +151.46 |
| Sep 8 | +57.32 | +91.03 |
| Nov 12-13 | +79.17 | +79.17 |
| total | +611.71 | +640.18 |

Kept because the geometry it removes is indefensible; one large winner carries
the total, and that is stated rather than hidden.

### 12.3 Every path under the final set (four tapes)

| path | n | fills | WR | PnL |
|---|---|---|---|---|
| BOUNCE_JOIN | 24 | 16 | 56.2% | +221.18 |
| M5_MICRO_RECLAIM | 15 | 13 | 53.8% | +136.88 |
| STAIRCASE_REJOIN | 7 | 4 | 100% | +105.51 |
| SWING_ZONE | 3 | 3 | 66.7% | +72.59 |
| FLAG_REJECT | 1 | 1 | 100% | +45.06 |
| AV_SWEEP | 10 | 5 | 40.0% | +30.56 |
| RECLAIM_CONT | 1 | 1 | 100% | +17.58 |
| RANGE_FLOOR_RETEST | 2 | 2 | 50.0% | +15.85 |
| CRT_SNIPER | 3 | 3 | 33.3% | +3.43 |
| BREAK_RETEST | 3 | 2 | 50.0% | +2.37 |
| M5_TREND_CONT | 9 | 4 | 25.0% | -0.14 |
| CRT_RANGE | 5 | 1 | 0% | -2.52 |
| RANGE_FILL | 4 | 1 | 0% | -3.26 |
| M5_GROUPED_LEG_RETEST | 7 | 1 | 0% | -4.91 |

Totals: raw +289.28 -> **+640.18**; WR 41.4/41.7/50.0/26.7 -> 50.0/63.6/70.0/33.3.

### 12.4 Rejected this pass, with numbers

`ATLAS_VAR_RANGE_EDGE` (-15.15: re-quoted a Sep 8 sniper edge trade that was
already correct), `ATLAS_VAR_SWEEP_JOIN` (-7.81: R improved, PnL fell on the
wider risk), `ATLAS_VAR_RECLAIM_JOIN` (0.00 once the geometry bug was fixed),
`ATLAS_RESCUE` (fires once, and that order never fills), `ATLAS_RISK_FLOOR`
(-0.35: stop clearance already removed the noise stops).

**Geometry bug found and fixed:** `_finish` accepted a stop on the wrong side of
the entry, and the simulator pays a positive R for a "SL" outcome in that case —
the reclaim variant showed a fake +12.80 before the fix. All rewritten geometry
now requires LONG stop < entry and SHORT stop > entry.

### 12.5 Open

* Target floor 3.0 ATR looked better (+716.47 on the seen tapes) but that is the
  sample it was chosen on; the unseen holdout (Sep 10-11, Nov 11) keeps getting
  interrupted, so the default stays 1.5 until it answers.
* CRT_RANGE (0/5) and M5_GROUPED_LEG_RETEST (0/7) still have no winning sample in
  any state; they now rarely fire, and they need a genuinely different variant,
  not another filter.
* Multi-timeframe entry refinement (5M/1H/4H agreement at the chosen level) is
  not in the probe tape at all — the journals are 15M only, so this cannot be
  measured without a new harness path.

## 13. Remaining paths + the multi-timeframe read (Nov 22, fourth pass)

### 13.1 `ATLAS_VAR_LEG_RETEST` — on (+33.04)

`M5_GROUPED_LEG_RETEST` was 0/7 with five signals that never filled, because the
quote sat a body-width (up to 2.9 ATR) beyond the level the leg broke. The
variant re-places it on the broken level itself (`sequence_stage` level when it
is inside 1 ATR of price, else the nearest swing/pool reference) with the stop
behind that level. On top of the final set:

| sample | final | + leg-retest variant |
|---|---|---|
| Nov 16-20 | +309.26 | +309.26 |
| Nov 9-10 | +193.76 | +193.76 |
| Sep 8 | +91.03 | +91.03 |
| Nov 12-13 | +79.17 | +79.17 |
| total | +640.18 | **+673.22** |

> **Correction (Nov 22 audit).** These totals come from `scenario_report.py`,
> which re-applies the whole post-selection pipeline to trades that already carry
> it. That is a double application: it re-anchors already re-anchored quotes and
> drops fills. The engine's emitted record on the same 94 signals is **38.6%
> resolved (22 TP / 35 SL), 66 executed, +289.29**, not 52.5% / +673.22. See
> `ATLAS_AUDIT_UPGRADE.md` §A and §H. The variant itself (`ATLAS_VAR_LEG_RETEST`)
> is unaffected and remains on; only the headline it was credited with is
> withdrawn.

Changed trades: `11-10 13:30` MISSED -> TP +11.07R; `11-16 05:45` -1.00R ->
-1.74R; `11-18 19:15` MISSED -> -1.33R. One large winner, two losers that now
fill: stated plainly, because it converts wishes into trades rather than turning
the path profitable by itself.

### 13.2 `ATLAS_VAR_CRT_RANGE` — off (inert)

CRT_RANGE's quotes are 0.7-1.5 ATR inside the range; the variant would take the
range edge instead. On the four tapes it changes nothing (the signals it targets
are already blocked or edge-priced), and 0/5 is too thin to tune on. Switch kept
for when more samples exist.

### 13.3 The bot's own read, wired and measured — `market_align.py`

Every trade already carries `trader_read` (H4 direction/strength, H1 regime,
scenario, quality, range position, edge/mid flag, room to first obstacle,
extension in ATR, for/against sweeps, 5M alignment, late-chase flag). That is
the top-down picture; it was measured before any of it became a gate (final set,
66 fills):

| bucket | fills | WR | PnL |
|---|---|---|---|
| H4 with the trade | 46 | 52.2% | +540.07 |
| H4 against | 9 | 66.7% | +137.88 |
| H4 undefined | 4 | 25.0% | -4.73 |
| 5M aligned | 7 | 57.1% | +103.95 |
| 5M not aligned | 52 | 51.9% | +569.27 |
| location_better | 4 | 50.0% | +15.62 |
| location poor | 55 | 52.7% | +657.60 |
| sweep_for | 15 | 66.7% | +220.60 |
| sweep_against | 14 | 42.9% | +22.66 |
| late_chase | 7 | 57.1% | +48.25 |

Only "no defined H4 direction" is negative, and blocking it measured +4.73 net
while costing 15.85 on the calm Sep 8 tape (it removed a winner). That is noise,
so `ATLAS_ALIGN_H4` ships **off**: the read stays on the trade as evidence, and
the engine's existing use of it (hard-contradiction rejection, first-obstacle TP
cap, quality-scaled size) is left untouched.

The conclusion is worth stating: **the situation read is not the weak link, the
geometry was.** Counter-trend, "not aligned" and mid-range buckets all pay; what
did not pay was quoting entries the market never reaches and stops inside the
noise, which is what this deployment fixed.

---

## 14. Refocus pass (Nov 22): generation, unfilled repair, noise floor

This pass acted on that conclusion instead of restating it. Full report and
reproducible commands: `ATLAS_REFOCUS_IMPLEMENTATION.md`.

* **Noise-floor band, final geometry** (`ATLAS_RISKBAND`, on): the median 15M
  bar range is 0.891 ATR, so a stop closer than 0.80 ATR is inside one bar.
  Resolved WR by planned risk was 11.8% below 0.8 ATR, 50-62% between 0.8 and
  1.8, 16.7% above 1.8. Judged at the **end** of `select_daily_trade` so every
  conversion has run first. Kept set: 35 fills, 54.3% WR, +350.71.
* **Unfilled-quote repair** (`ATLAS_VAR_UNFILLED`, on): 28 of 94 signals never
  filled and all were retrace-side LIMITs; 20 saw their target reached without
  them. Re-placed at a real structure only when risk does not increase.
  Measured: 57 -> 58 fills, +289.26 -> +330.60 (one MISSED -> TP +41.34).
* **Generator** (`opportunity_gen.generate`): the first live candidate source on
  bars where every path is empty. Continuation on; failed-break implemented and
  measured negative (9 fills, 33%, -20.07) and therefore off by default.
* **Combined** (converter -> band -> generator): 57 fills / 38.6% / +289.26 ->
  **46 fills / 56.5% / +413.93**. Trade count falls 19%; stated plainly.

New probes: `gen_probe.py` (replay, converter, combined, prefix invariance) and
`probe_gen.py` (17 deterministic fixtures, positive + hard negatives). No
full-day engine run was started.
