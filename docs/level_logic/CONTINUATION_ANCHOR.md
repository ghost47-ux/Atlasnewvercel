# CONTINUATION_ANCHOR - level-reactive continuation

Assigned path: `CONTINUATION_ANCHOR` (also the continuation variant reached through `path_plays.play/_anchor_play`).
Research sample: 2026-09-01 05:45, 17:30; 2026-11-17 18:45; 2026-11-18 07:15, 09:30, 12:45. No code change.

## What happened

| Case | Entry / SL / TP | Anchor the market actually made | Left-side level | Result |
|---|---|---|---|---|
| 09-01 05:45 SHORT | 4433.80 / 4440.80 / 4416.76 | 4446.06 at 05:45 | OCL supply **4445.11-4446.23**, 20 touches, used; 4H low 4444.64; FVG 4445.63-4449.36 | stopped, then TP after 7 bars |
| 09-01 17:30 SHORT | winner +19.27 | heat 4351.42 | 15M FVG 4343.05-4357.96; no OCL | survived, 42.4% heat |
| 11-17 18:45 SHORT | winner +12.88 | heat 3859.33 | prior high 3858.47; OCL supply 3860.97-3861.86, 5 touches; round 3860 | survived, 15.4% heat |
| 11-18 07:15 SHORT | limit 3780.43 / 3789.63 / 3769.39 | closest 3775.12; limit never filled | London session high 3778.0; round 3775; no OCL | TP after 2 bars, missed by USD 5.31 |
| 11-18 09:30 SHORT | 3776.31 / 3785.34 / 3757.39 | 3786.59 | fresh OCL supply **3784.84-3785.23**; FVG 3785.88-3787.18 | stopped inside/above OCL; TP after 12 bars |
| 11-18 12:45 SHORT | limit 3761.52 / 3770.57 / 3750.66 | closest 3754.25 | 1H low 3757.39; round 3755 | TP after 1 bar, missed by USD 7.27 |

## The logic

A continuation anchor is **the origin of the last displacement**, not an arbitrary deep retrace. In this sample the displacement left a fresh OCL and/or FVG; price then returned to that zone, swept one edge, and continued. The correct level is the **fresh zone nearest the last impulse**, with the stop beyond its far edge or beyond the sweep extreme.

The current path is anchoring too deep and stopping too early:

- 11-18 09:30: limit was behind the market, but the stop 3785.34 sat **0.11 above the far edge** of the fresh OCL 3784.84-3785.23. Price swept to 3786.59 and only then ran to 3757.39. The stop was the sweep's fuel, not an invalidation.
- 09-01 05:45: stop 4440.80 was **4.31 below** the OCL near edge 4445.11 and 5.26 below the actual extreme 4446.06. The OCL had already been touched 20 times; it was not a rejection line, it was a liquidity shelf. Price ran through it, took the stop, and reversed.
- The two unfilled examples show the same geometry from the entry side: limit 3780.43 waited for a retrace that ended at 3775.12; limit 3761.52 waited for a retrace that ended at 3754.25. In both, the actual reversal was a session/round/1H level, not the deeper quote.

## Entry trigger (no lookahead)

1. **Locate the impulse origin**: the last 15M displacement leg that closed through a level and left an FVG. Mark the fresh OCL at its origin and the FVG it left. Read HTF bias (1H/4H) only as context.
2. **Wait for the first return** to the near edge of that fresh OCL/FVG. Do not enter on the first touch. Require one of:
   - **Rejection**: wick into the zone, 15M close back out, then a trigger candle whose high/low is broken in the trade direction.
   - **Acceptance-continuation**: 15M close through the zone with expansion, then the first shallow pullback holds the near edge and closes back in the direction.
3. **Entry**: limit at the near edge, quoted a few pips **closer to the current price** (short: lower edge of supply; long: upper edge of demand). If the reaction candle has already closed, enter on the break of its trigger, not at the old far edge.
4. **Stop**: beyond the far edge of the zone plus **0.15-0.25 ATR**, or beyond the sweep extreme if that is farther. The stop must not sit inside the zone or between the near edge and the extreme.
5. **TP**: the next opposing fresh OCL / session extreme / HTF pivot / round number. Cap at the first obstacle; if the next level is closer than 1R, skip.

## Invalidation

- Two consecutive 15M closes through the far edge in the opposite direction.
- A sweep that closes back through the near edge after entry (failed continuation).
- The fresh OCL becomes used/swept before the fill; cancel the limit. Do not chase a consumed level.

## Coupled geometry rule

If the near-edge entry is USD X closer to price than the current quote, move the stop USD X in the same direction. Risk is unchanged. If the structural stop beyond the far edge is wider than the allowed risk, **reduce size or skip**; never widen the stop and never convert to market.

## What not to do

- Do not place the stop at the near edge or inside the OCL/FVG.
- Do not wait for a deeper retrace after a fresh level has already rejected; the 09-01 and 11-18 unfilled cases show the retrace ends at the level, not behind it.
- Do not use a used OCL as a continuation anchor. A 20-touch zone is a sweep shelf, not a wall.
- Do not use confluence count alone. In this sample choppy starts averaged more levels than clean starts.

## Code relationship (for later, not now)

The central policy is `path_plays._level_anchor` / `_anchor_play`, then `_final_geometry` and `_reprice_unreachable_retest`. The bug is geometric: stop is derived from entry distance before the far edge is known, and the quote is repriced deeper instead of to the near edge. The future fix belongs in the anchor/geometry layer, not in a per-path buffer.
