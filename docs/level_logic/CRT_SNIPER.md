# CRT_SNIPER (and CRT_SNIPER_EARLY) - snipe the CRT extreme, not the middle

Assigned paths: `CRT_SNIPER`, `CRT_SNIPER_EARLY`.
Research sample: 2026-09-01 15:45, 2026-09-07 14:30, 2026-11-18 13:45, 2026-11-20 15:15. No code change.

## What happened

| Case | Entry / SL / TP | Anchor | Left-side level | Result |
|---|---|---|---|---|
| 09-01 15:45 SHORT | 4366.47 / 4377.17 / 4326.76 | 4373.93 heat | prior high **4374.84** (0.90); OCL 4368.24-4370.13 used; session high 4374.64; round 4375; FVG 4378.67 | winner +39.71, **69.7% heat**; stop 3.24 beyond |
| 09-07 14:30 SHORT (early) | 4402.53 / 4409.33 / 4385.96 | 4411.63 | OCL supply **4412.56-4413.17** (8 touches, used); swing high 4412.67; FVG 4403.73-4412.28 | loss -6.80, MFE 5.6%, no TP; stop **2.30 below** anchor, inside OCL |
| 11-18 13:45 SHORT | 3767.00 / 3774.67 / 3757.39 | 3789.10 | prior swing low **3790.28** (1.18); 1H high 3786.59; round 3790; FVG 3788.90-3789.40 | loss -7.67, MFE 12.8%, TP after 6 bars; stop **14.43 below** anchor |
| 11-20 15:15 SHORT | limit 3570.00 / 3582.52 / 3554.17 | closest 3568.85 | OCL supply **3569.00-3570.40** (2 touches, used); prior swing low 3566.72 | TP after 1 bar, **missed by USD 1.15** |

## The logic

The CRT extreme is a **liquidity sweep point**, usually a prior swing high/low, a session extreme, or a round number. The snipe is the **retest of that extreme**, not a fixed distance below/above it.

The 11-18 loss is the clearest structural error:

- Entry 3767.00 was **23.28 below** the prior swing low 3790.28.
- Stop 3774.67 was still **15.61 below** the level. Price had to rally through the stop, reach 3789.10, and only then reverse to the original TP 3757.39.
- This is not a stop that is "too tight"; it is a stop on the wrong side of the level. Widening it to 3791 would have been 24 risk, more than 3x. The correct fix is to **move the entry to the level** (near 3789.3), move the stop with it to just beyond 3790.3, and keep risk fixed/small. The price traded through 3789.10, so that limit would have filled.

The winner at 09-01 used the same kind of level correctly enough: prior high 4374.84, heat 4373.93, stop 4377.17 (3.24 beyond). It survived 69.7% heat. A near-edge entry at 4374.5 with a stop 4377.2 would have cut the heat and kept the same invalidation.

The 11-20 miss shows the near-edge rule: supply 3569.00-3570.40, limit 3570.00 at the **far/top edge**, price low 3568.85. A limit at the near edge 3569.0 (or a few pips inside) fills before the one-bar TP.

## Entry trigger

1. Mark the CRT sweep extreme and the prior swing/session/round level it swept. Mark the fresh OCL/FVG left by the sweep.
2. Wait for a retest of the extreme. Do not short the first break; the sweep must be rejected.
3. Trigger:
   - wick through the extreme, 15M close back inside the prior range, then break the reaction candle low (short) / high (long);
   - or a failed retest that closes back below the extreme after a second touch.
4. Entry at the **near edge of the supply/demand at the extreme**, a few pips closer to current price.
5. Stop beyond the **CRT extreme + 0.15-0.25 ATR**, never between entry and extreme.
6. TP at the next opposing fresh level (prior swing, session low/high, round, OCL). The 09-01 winner's TP was the next HTF/session objective, not a fixed 2R.

## CRT_SNIPER_EARLY

The early variant entered at 4402.53 before the CRT high was confirmed. The high then ran to 4411.63, through the 4409.33 stop, and the trade never reached TP. The OCL 4412.56-4413.17 was already used 8 times; the "early" entry was not early relative to the level, it was early relative to the rejection. Rule: early entry is allowed only **after the sweep extreme is in place and the first close back inside the range**; not on the first approach.

## Invalidation

- Two closes beyond the CRT extreme, or a close beyond the far edge of the OCL/FVG with acceptance.
- If the extreme is swept again and the second sweep makes a higher high (short), the setup is invalid; do not average or widen.

## Coupled geometry / no widening

Entry and SL move together. The structural stop beyond 3790.28 is the invalidation; if the resulting risk is too large at the desired size, reduce size or skip. Do not "make it fit" by putting the stop below the level.

## What not to do

- Do not place the stop 14 dollars below the level and call it a sniper.
- Do not enter 23 dollars below the level and hope the retrace reaches you.
- Do not put the limit at the far edge of the supply; the near edge is the fill.
