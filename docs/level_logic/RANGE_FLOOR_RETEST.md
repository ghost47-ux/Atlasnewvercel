# RANGE_FLOOR_RETEST - retest the live range boundary, not a consumed OCL

Assigned path: `RANGE_FLOOR_RETEST`.
Research sample: 2026-11-16 02:45. One signal, TP after 4 bars, limit missed by USD 6.11. No code change.

## What happened

| Field | Value |
|---|---|
| Entry / SL / TP | 3888.42 / 3894.27 / 3865.03 SHORT |
| Closest approach | 3882.31, **6.11 above the limit** (limit never filled) |
| Level at the reversal | prior swing high **3881.63** (0.67 from the extreme); 1H high |
| OCL at the limit | supply **3888.74-3889.21**, 2 touches, already used/swept |
| Result | TP after 4 bars |

## The logic

The range floor retest waited at a **used OCL above the actual range extreme**. Price never reached 3888.42; it reversed at the prior swing high 3881.63 and ran to 3865.03. The OCL was a swept/left-behind zone; the live boundary was the swing high.

This is the same mistake as a limit at a stale level: the level is visible, but it is no longer the level that holds. The entry should have been at the near edge of the **current range boundary / prior swing high**, not at the consumed OCL 6-7 dollars above it.

## Entry trigger

1. Identify the live range boundary: the most recent swing high/low that has not been closed through, plus session/prior-day extremes.
2. Require a rejection at that boundary (wick through, close back inside).
3. Entry at the near edge of the boundary zone, a few pips closer to current price.
4. Stop beyond the boundary extreme + 0.15-0.25 ATR.
5. TP at the opposite live boundary or next fresh level; cap at the first obstacle.

## Invalidation

- The boundary is closed through and accepted; the range has broken, switch to continuation.
- The OCL at the boundary is already used/swept; use the swing/session level instead.
- Price leaves the boundary without a retest; cancel, do not chase.

## Coupled geometry / no widening

Entry at 3881.8 with a stop above 3882.2 is a ~0.5-1.0 risk trade. The current 5.85 risk is not the issue; the issue is that the limit was never at the level. Move both together; if the structural stop is wider than allowed, reduce size/skip.

## What not to do

- Do not wait at a used OCL above the live range extreme.
- Do not call the 6.11 miss "bad luck"; the prior high was on the chart.
- Do not convert the limit to market to force the fill.
