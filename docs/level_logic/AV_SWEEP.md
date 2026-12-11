# AV_SWEEP - sweep, reclaim, retest; the closest path to correct geometry

Assigned path: `AV_SWEEP`.
Research sample: 2026-09-01 12:15, 2026-09-03 14:00, 2026-09-04 20:00, 2026-11-18 10:15. No code change.

## What happened

| Case | Entry / SL / TP | Anchor | Left-side level | Result |
|---|---|---|---|---|
| 09-01 12:15 SHORT | limit 4379.34 / 4389.05 / 4364.00 | closest 4376.81 | NY session high 4374.64; no OCL | TP after 2 bars, **missed by USD 2.53** |
| 09-03 14:00 LONG | 4468.30 / 4456.14 / 4496.45 | heat 4461.70 | 4H high 4462.06; HTF level only | winner +28.15, 13.4% heat |
| 09-04 20:00 SHORT | 4430.70 / 4442.08 / 4412.67 | heat 4435.57 | OCL supply **4436.19-4436.89** (3 touches, fresh); round 4435 | winner +3.01 EOD, 4.3% heat |
| 11-18 10:15 SHORT | limit 3779.96 / 3789.19 / 3746.29 | closest 3774.30 | OCL supply **3773.35-3773.72** (6 touches, used); round 3775 | TP after 11 bars, missed by USD 5.66 |

## The logic

AV_SWEEP is the one path in the sample whose *idea* matches the tape: sweep a level, reclaim it, retest the swept origin. The winners had the stop beyond the heat extreme and took little heat (13.4%, 4.3%). The two unfilled cases show the remaining execution error: the limit was quoted **at/behind the level**, not at its near edge.

- 09-01: price reversed at 4376.81, 2.53 below the 4379.34 limit. The level was the session high/FVG, not a deeper quote.
- 11-18: price reversed at 3774.30, 5.66 below the 3779.96 limit, at the used OCL 3773.35-3773.72. The limit waited above the actual sweep point.
- 09-04: heat 4435.57 sat on the fresh OCL 4436.19-4436.89; stop 4442.08 was 6.51 beyond, and the trade survived with 4.3% heat. This is the correct side of the level.

## Entry trigger

1. Identify the sweep: price takes out a prior high/low (session, swing, OCL edge) and closes back inside.
2. Mark the **swept origin** (the OCL/FVG/session extreme left behind) and the reclaim close.
3. Entry on the retest of the swept origin, at its **near edge**, a few pips closer to current price.
4. Stop beyond the **sweep extreme + 0.15-0.25 ATR**; for a short, above the high that swept; for a long, below the low.
5. TP at the next opposing fresh level. Do not target the far side of the range if a nearer OCL/round/session level is in the way.

## Invalidation

- A second sweep makes a new extreme beyond the stop.
- The retest closes back through the swept origin (failed reclaim).
- The origin OCL is already used/swept before entry; use the next fresh level, not the consumed one.

## Coupled geometry / no widening

The path already avoids widening in the winners. Keep that: if the near-edge entry is closer to price, move the stop by the same delta. If the sweep extreme requires more than the allowed risk, reduce size/skip.

## What not to do

- Do not put the limit 5-6 dollars above the sweep point and wait.
- Do not use a used OCL as the retest level when price has already left it.
- Do not turn the entry into a market chase after the reclaim candle; wait for the retest or skip.
