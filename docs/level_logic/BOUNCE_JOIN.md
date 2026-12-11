# BOUNCE_JOIN - join a completed bounce, not a moving train

Assigned path: `BOUNCE_JOIN`.
Research sample: 2026-09-02 11:00, 2026-09-03 21:45 / 22:15, 2026-09-04 17:45, 2026-11-16 14:45. No code change.

## What happened

| Case | Entry / SL / TP | Anchor | Left-side level | Result |
|---|---|---|---|---|
| 09-02 11:00 SHORT | 4309.20 / 4315.14 / 4302.00 | 4319.34 | OCL supply **4318.46-4319.10** (8 touches, used); FVG 4314.82-4319.47 | loss -5.94, MFE 48.5%, no TP; stop **inside** OCL |
| 09-03 21:45 SHORT | 4474.60 / 4480.11 / 4463.58 | 4486.72 | OCL supply **4486.25-4486.50** (6 touches); Asia high 4485.22 | loss -5.27, MFE 21.1%, TP after 27 bars; stop 6.61 below |
| 09-03 22:15 SHORT | 4477.26 / 4480.11 / 4471.55 | 4486.72 | same OCL | loss -2.62, MFE 34.7%, TP after 6 bars; stop 6.61 below |
| 09-04 17:45 LONG | 4426.77 / 4419.25 / 4483.83 | 4415.79 | fresh demand OCL **4406.73-4410.62**; swing low 4418.72; round 4415 | loss -7.52, MFE 7.4%, no TP; stop 3.46 above the extreme |
| 11-16 14:45 SHORT | limit 3875.32 / 3883.80 / 3849.89 | MFE 3851.78 | prior swing low **3851.53** (0.25); TP 3849.89 | expired, MFE 23.54, **missed TP by USD 1.89** |

## The logic

A bounce join is valid only **after the level has produced a rejection and a higher low (long) / lower high (short)**. The join is the first retest of the rejection, not the middle of the bounce.

The losing BOUNCE cases are all the same shape: the entry is far from the level and the stop is in front of it. 09-03: entry 4474.60, level 4486.72, stop 4480.11. Price had to rise 6.6 through the stop to reach the OCL, then reversed to 4463.58. The trade was stopped before the event it was trading.

09-02: stop 4315.14 was **inside** the supply 4318.46-4319.10. Price swept to 4319.34, tagged the stop, then ran to near TP. 09-04 long: entry 4426.77 was above the swing low 4418.72; stop 4419.25 sat just above that low; price made 4415.79, through the stop, then bounced without reaching TP.

The 11-16 expiry is the useful success case: price stalled at the **prior swing low 3851.53**, 0.25 from the MFE 3851.78, and missed TP by 1.89. That is a level a trader could see before entry; it was not random.

## Entry trigger

1. Identify the level being bounced: prior swing, session extreme, fresh OCL, round.
2. Require a **sweep + close back** at the level (rejection), then a **higher low** (long) or **lower high** (short) on the retest.
3. Entry at the near edge of the rejection zone on the retest; do not enter while the bounce is still extending.
4. Stop beyond the **sweep extreme / far edge of the zone + 0.15-0.25 ATR**.
5. TP at the next opposing fresh level, not a fixed distance.

## Invalidation

- The retest makes a lower low (long) / higher high (short) than the sweep extreme.
- Two closes back through the rejection zone.
- The level is already used and price has left it; cancel, do not chase the next candle.

## Coupled geometry / no widening

The 09-03 stop was 6.61 in front of the level; moving the entry to the near edge (around 4486.3) and the stop to 4486.8 keeps risk small and puts the stop beyond the OCL. If the structural stop is wider than allowed, reduce size; do not widen the stop to 4490 and call it safe.

## What not to do

- Do not enter 12 dollars below a supply and put the stop 6 dollars below it.
- Do not put the stop inside the OCL/FVG.
- Do not chase a bounce that has already left the level; wait for the retest or skip.
