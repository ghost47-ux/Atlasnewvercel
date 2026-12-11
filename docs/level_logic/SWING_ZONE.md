# SWING_ZONE - fresh swing, not a repeatedly tested shelf

Assigned path: `SWING_ZONE` (including the swing-zone builder / `swing_path.py` family).
Research sample: 2026-09-07 14:45. No completed TP in the tested sample. No code change.

## What happened

| Field | Value |
|---|---|
| Entry / SL / TP | 4413.14 / 4416.46 / 4385.96 SHORT |
| Entry touched? | yes; expired flat |
| Max favourable | 15.51 -> low **4397.63** |
| Max adverse | 1.68 |
| Level at the stall | OCL supply **4397.32-4397.73**, 13 touches, already used/closed through |
| Stop distance | 3.32 above entry; stop was 14.7 above the eventual stall |

## The logic

A swing-zone short needs a **fresh** swing high/supply that has not already been consumed, plus a rejection at its near edge. This sample had the opposite: the OCL at 4397.32-4397.73 had been touched 13 times and already closed through; it was a shelf, not a wall. Price ran from 4413 to 4397.63, stalled exactly on that used OCL, and then expired without reaching TP 4385.96.

The path's execution was not stopped out in the data, but the geometry was weak: stop only 3.32 from entry, while the level that mattered was 14.7 lower. If the trade had been held through a normal retest of 4397, the 3.32 stop would not have survived. The current sample does not prove a loss here; it proves the **target/stall level was visible to the left and the entry/stop were not built around it**.

## Entry trigger

1. Require a swing high/low that is **fresh**: 0-1 prior touches, not already swept/closed through, and preferably at a 1H/4H pivot or session extreme.
2. Wait for price to enter the swing zone and reject: wick through the far edge, close back inside, then break the reaction candle.
3. Entry at the near edge of the swing zone, a few pips closer to current price.
4. Stop beyond the **swing extreme + 0.15-0.25 ATR**; not at the zone midline.
5. TP at the next opposing fresh level. If the next level is the used OCL that price is likely to stall on, take partial/full TP there; do not assume it breaks.

## Invalidation

- The swing high/low is taken out and accepted beyond (two closes).
- The zone has already been used/swept; cancel the setup, wait for a new swing.
- Price stalls at a used OCL before TP: the trade is late; do not add.

## Coupled geometry / no widening

If entry moves to the swing near edge, stop moves with it. If the swing extreme requires more than the allowed risk, reduce size/skip. Do not widen to survive a retest of a 13-touch shelf.

## What not to do

- Do not short a swing zone whose OCL has 13 touches and has already closed through.
- Do not put a 3-dollar stop in front of a 15-dollar level.
- Do not call a stall on a used OCL "random"; it was the level the path ignored.
