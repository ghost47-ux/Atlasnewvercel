# STAIRCASE_REJOIN - join the step, not the middle of the staircase

Assigned path: `STAIRCASE_REJOIN`.
Research sample: 2026-09-01 14:15, 2026-09-02 00:45, 2026-11-18 03:15, 2026-11-19 08:15, 2026-11-20 01:00. No code change.

## What happened

| Case | Entry / SL / TP | Anchor | Left-side level | Result |
|---|---|---|---|---|
| 09-01 14:15 SHORT | 4360.35 / 4370.73 / 4338.11 | 4374.84 | OCL supply 4368.24-4370.13 (5 touches); session high 4376.81; round 4375; FVG 4374.64-4379.41 | stop **inside OCL**, then TP after 15 bars |
| 09-02 00:45 SHORT | 4326.38 / 4331.05 / 4315.64 | 4330.88 | FVG 4330.69-4334.07; OCL supply 4326.97-4328.18 (12 touches) | stop 0.17 beyond extreme, tagged; TP after 1 bar |
| 11-18 03:15 SHORT | limit 3815.00 / 3827.72 / 3790.28 | closest 3800.97 | OCL supply 3802.29-3803.04 (t2, repeatedly tested); round 3800 | limit 14.03 behind; TP after 1 bar |
| 11-19 08:15 SHORT | winner +16.40 | heat 3741.53 | prior high 3741.26 (0.27); OCL supply 3736.40-3738.34 used; London high | survived, **79.6% heat** |
| 11-20 01:00 SHORT | winner +42.11 | heat 3609.19 | round 3610; FVG; no OCL | survived, 61.1% heat |

## The logic

A staircase is **impulse -> pause -> impulse**. The join is not the middle of the previous impulse; it is the **pause extreme / retest of the last step edge**. The step edge is usually a fresh OCL, a small FVG, or a round/session level. The invalidation is the **other side of the pause**, not the middle of the step.

Two failures repeat:

- **Entry too high above the step.** 11-18 03:15: the step supply was 3802.29-3803.04; price reversed at 3800.97 without reaching the 3815 limit. The bot waited 14 dollars above the level. A near-edge quote at 3802.3 would have filled; a stop beyond 3803.5 would have been ~1.2 risk, not 12.72.
- **Stop inside the step.** 09-01 14:15: stop 4370.73 was inside the OCL 4368.24-4370.13 and below the session high 4376.81. Price swept to 4374.84, tagged the stop, and then ran to 4338.11. The structural invalidation was above 4376.81, not at 4370.73.

The winners confirm the same geometry: 11-19 heat stopped at 3741.53, only 0.27 above the prior high 3741.26; the stop 3743.06 was just 1.52 beyond. It survived, but with 79.6% heat because the entry was early relative to the level. A near-edge entry at 3741.3 with a stop 3743.1 would have had far less heat.

## Entry trigger

1. Identify the last impulse (the "riser") and the pause. Mark the pause high/low and the **fresh** OCL/FVG at the pause.
2. Wait for a retest of the pause edge. The first touch is information, not an entry.
3. Trigger:
   - **Rejection of the pause edge**: wick through the edge, close back inside the step, then break the reaction candle in the trend direction.
   - **Reclaim of the pause**: close back through the edge after a sweep, then hold it on the next bar.
4. Entry at the **near edge of the pause zone**, a few pips closer to current price. Stop beyond the **far edge of the pause / pause extreme + 0.15-0.25 ATR**.
5. TP at the next opposing fresh level, typically the prior step's origin or a session/HTF level. Do not target the middle of the next step.

## Invalidation

- Close beyond the pause extreme and acceptance (second close) against the position.
- The pause zone is consumed/swept before fill: cancel; do not re-quote at the next step without a new reaction.
- A staircase that starts overlapping (two consecutive closes back inside the prior step) is now a range; switch to the range logic, not the staircase logic.

## Coupled geometry / no widening

Move entry to the near edge and move SL by the same delta. If the pause extreme is beyond the allowed risk, reduce size or skip. Do not put the stop inside the FVG/OCL, and do not widen it to survive the sweep.

## What not to do

- Do not quote 14 dollars above a 1-dollar step and call it a retest.
- Do not place the stop inside the same OCL that the entry is watching.
- Do not treat a 79% heat winner as evidence that the stop is fine; it is evidence that the entry was late.
