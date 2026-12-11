# RECLAIM_CONT - reclaim must be accepted, then retested

Assigned path: `RECLAIM_CONT`.
Research sample: 2026-11-17 16:00 (loss -9.54, MFE 0%, no post-SL TP). No code change.

## What happened

| Field | Value |
|---|---|
| Entry / SL / TP | 3888.99 / 3879.45 / 3901.18 LONG |
| Worst adverse extreme | 3869.90, **19.09 below entry**, 9.55 below SL |
| Left-side level at the failure | OCL demand **3867.01-3868.53**, 9 touches, already used/swept; swing low 3870.56; FVG 3869.71-3870.78; round 3870 |
| Outcome | stopped immediately, price never traded above entry (MFE 0%) |

## The logic

A reclaim continuation is a **failed breakdown**: price loses a level, then reclaims it, and the old level becomes support. The trade is valid only if the reclaim is **accepted** and then **retested**.

This sample is the opposite: the "reclaim" never held. Entry 3888.99 was 20.46 above the demand OCL top 3868.53 and 18.43 above the swing low 3870.56. The stop 3879.45 was still 8.89 above the swing low. Price went straight down through the stop to 3869.90 and sat on the demand/FVG/round cluster. There was no acceptance, no retest, no continuation. MFE was 0%.

The level was visible to the left: OCL demand 3867.01-3868.53, the swing low 3870.56, and the FVG 3869.71-3870.78. The market went exactly there. The bot was long 19 dollars above it.

## Entry trigger

1. Mark the level that was lost (supply/demand, swing, session, round).
2. Require a **reclaim close** back through the level, then a **retest that holds** the level (higher low for long, lower high for short).
3. Entry at the near edge of the reclaimed zone, not at the original entry far above it.
4. Stop below the **retest low / far edge of the zone + 0.15-0.25 ATR**. If the retest fails, do not enter.
5. TP at the next opposing fresh level (the prior supply/session high/round).

## Invalidation

- A close back below the reclaimed level after entry.
- The retest makes a lower low than the reclaim low.
- MFE stays at 0 for the first 2-3 bars and price is still below entry: the reclaim is not accepted; cut/avoid, do not average.

## Coupled geometry / no widening

Entry at 3870-3871 with a stop below 3867 would be a ~3-4 risk trade, not a 9.5 risk trade. The current geometry was not "too tight"; it was on the wrong side of the level. Move both together; if the structural stop is wider than the allowed risk, reduce size or skip.

## What not to do

- Do not buy a reclaim 18 dollars above the reclaimed level.
- Do not treat a single close back above a level as acceptance; require the retest.
- Do not hold a 0-MFE reclaim and wait for TP.
