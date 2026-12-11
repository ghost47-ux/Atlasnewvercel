# Move map: start, continuation, reversal, and how to trade them without lookahead

Research only. 118 pivot legs >= USD 10 and >= 2 bars, plus 30 production signals, 10 days. No code change.

## 1. The three move types

### Clean (65 legs, 55%)

A clean move is **displacement with acceptance**. Its start is usually a session/HTF extreme, a fresh OCL, or an FVG, and the first impulse leaves an imbalance. The first pullback holds the near edge of a fresh zone; the move then extends to an opposing session/HTF/round/FVG level.

Observed start features (clean, n=65):

- OCL 29 (45%), FVG 35 (54%), swing 28 (43%), session 21 (32%), HTF 20 (31%), round 21 (32%).
- **Sweep only 7 (11%)**, no-structure 5 (8%), average confluence 2.17.
- Continuation at the first >=0.3-ATR pullback: 30 confluence, 6 imbalance, 4 swing, 4 round, 5 HTF, 1 no-structure.
- Reversal/end: 27 confluence, 10 no-structure, 8 FVG, 7 round, 7 HTF, 2 session, 2 swing.

Examples: 2026-09-02 10:00 UP +94.18/17 (start OCL+FVG, continuation confluence, end HTF); 2026-09-01 05:45 DOWN -82.06/17 (start OCL+sweep+FVG+HTF, end round); 2026-09-04 12:30 DOWN -145.58/2 (start no-structure, end HTF; a news-like expansion).

### Choppy (41 legs, 35%)

A choppy move is **failed acceptance and overlap**. It often begins with a sweep of a prior high/low or a session extreme, closes back inside, then rotates. The level count is high because the move is exhausted around clustered levels.

Observed start features (choppy, n=41):

- **Sweep 15 (37%)** vs 11% clean; session 21 (51%) vs 32%; OCL 19 (46%); FVG 24 (59%); swing 21 (51%); HTF 12 (29%).
- Average confluence **2.73**, higher than clean 2.17. More confluence is not an edge.
- Continuation: 29 confluence, 3 imbalance, 3 HTF extreme, 2 round, 1 OCL, 1 sweep.
- Reversal/end: 23 confluence, 9 imbalance, 3 no-structure, 3 round, 2 HTF.

Examples: 2026-11-17 15:30 DOWN -50.09/18 (start sweep only); 2026-11-18 05:30 DOWN -39.69/11 (start OCL only, then imbalance); 2026-09-02 14:15 DOWN -32.08/10 (start session/round/HTF, then swing end).

### Mixed (12 legs, 10%)

Mixed moves have ambiguous starts: 3 no-structure, 5 confluence, 1 OCL, 1 imbalance, 2 round; average confluence 1.33, the lowest. They are transitions, not a separate strategy. Do not force them; wait for the next acceptance or range boundary.

## 2. Start logic

A usable start needs **two things at once**:

1. **A level with a state**: fresh OCL, a prior swing/session extreme, a prior-day level, a round number, or an FVG. The level must be readable from the left, not painted by the current candle.
2. **A reaction with acceptance**: a close back from the sweep (rejection), or a displacement close through the level with an FVG (acceptance). A touch alone is not a start.

Do not buy/sell the first touch. The trace repeatedly shows the same sequence:

- price sweeps the level;
- the bot's stop is in front of the level;
- the sweep tags the stop;
- price reverses at the far edge or at the next swing;
- the original TP is reached without the bot.

## 3. Continuation logic

A continuation entry is the **first pullback into the fresh zone that the impulse left**:

- Mark the impulse origin (OCL) and the FVG created by the displacement.
- Wait for a pullback of roughly 0.3-0.6 ATR into the **near edge** of that zone.
- Require a hold: a 15M close back in the trend direction, or a rejection wick and a break of the reaction candle.
- Entry at the near edge; stop beyond the far edge or the pullback extreme; TP at the next opposing fresh level.

If the pullback goes deeper than the far edge, the continuation has failed; do not average. If the fresh zone is consumed before the pullback, cancel; do not use the next stale level without a new reaction.

## 4. Reversal logic

A reversal is a **sweep plus failed acceptance**:

- Price takes out a prior high/low, session extreme, or round number.
- It closes back inside the prior range (not beyond).
- The reaction candle breaks in the reversal direction.
- Entry at the near edge of the sweep zone; stop beyond the sweep extreme; TP at the opposite fresh level.

A reversal without a sweep is usually a continuation pause, not a reversal. Do not short a clean uptrend just because it reached a round number; require the sweep and the close back.

## 5. Trader's decision tree (no lookahead)

At each closed 15M bar:

1. **Context**: 1H/4H trend, session, prior-day H/L, nearest fresh levels. If the next opposing level is less than 1R away, stand aside.
2. **Is there displacement?** If yes, mark the fresh OCL/FVG at the origin. Plan a continuation limit at the near edge on the first pullback. Stop beyond the far edge/sweep extreme.
3. **Is there a sweep?** If yes, mark the swept extreme and wait for a close back + trigger. Plan a reversal at the near edge; stop beyond the sweep extreme.
4. **Is the market overlapping?** If two consecutive closes are back inside the prior 2-bar range, treat it as chop. Trade only the range boundaries; no midpoint entries; TP at the opposite boundary; stop beyond the boundary.
5. **No fresh level or no acceptance?** Stand aside. Do not convert to market, do not widen, do not add a buffer.

## 6. Path -> move type

| Path | Primary move type | Entry level | Invalidation |
|---|---|---|---|
| CONTINUATION_ANCHOR | clean continuation | fresh OCL/FVG at impulse origin | far edge / sweep extreme |
| STAIRCASE_REJOIN | clean continuation after pause | pause edge / step OCL | pause extreme |
| CRT_SNIPER | reversal after sweep | CRT extreme retest | beyond CRT extreme |
| CRT_SNIPER_EARLY | reversal (early) | only after first close back inside | beyond sweep extreme |
| BOUNCE_JOIN | reversal continuation | rejection zone retest | sweep extreme / far edge |
| RECLAIM_CONT | failed-breakdown reclaim | reclaimed zone retest | retest low / far edge |
| AV_SWEEP | sweep-reclaim-retest | swept origin near edge | sweep extreme |
| SWING_ZONE | fresh swing reversal | fresh swing near edge | swing extreme |
| RANGE_FLOOR_RETEST | range boundary | live boundary near edge | boundary extreme |
| CRT_RANGE | range reversal | CRT near edge | CRT extreme |

## 7. The one cross-sample proof

2026-09-01 prior high **4374.84**:

- `CRT_SNIPER` winner: heat 4373.93, stop 4377.17 (3.24 beyond), survived 69.7% heat, TP 4326.76.
- `STAIRCASE_REJOIN` loser: stop 4370.73 **inside** OCL 4368.24-4370.13, price swept 4374.84, stopped, then TP 4338.11.

Same level, same day, opposite result. The difference was not the level; it was whether the stop was beyond the level or in front of it. This is the general rule the bot is missing.

## 8. Rejected "fixes"

- Widen the stop: 10/11 losses were stopped **before** the level; widening without moving the entry just increases risk and still leaves the stop on the wrong side.
- Convert limits to market: 6/9 unfilled cases went almost straight to TP after the closest approach; the market entry would chase the move and destroy R.
- Add a buffer: a buffer at the same wrong-side geometry just moves the stop a little; it does not create acceptance.
- Add more confluence filters: choppy starts had **more** confluence than clean starts (2.73 vs 2.17). Filter on freshness and acceptance, not count.
- Trade every session: the clean moves cluster around session/HTF extremes and displacement; the chop clusters around sweeps. Session alone is not the filter.

## 9. What would prove the logic (later tests, not now)

- For each path, compare **near-edge entry + far-edge stop** vs the current geometry, with the same risk cap.
- Measure fill rate, stop-then-TP rate, heat as % of risk, and MFE capture on the same 10 days, then on the full quarter.
- Require the rule to hold across clean and choppy samples; do not tune to 2026-09-01 4374.84 alone.

No bot code was changed. These are the logic files for later implementation.
