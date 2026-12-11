# CRT_RANGE - range CRT needs room beyond the sweep

Assigned path: `CRT_RANGE`.
Research sample: 2026-09-07 14:45. One signal, entry touched, expired without TP. No code change.

## What happened

| Field | Value |
|---|---|
| Entry / SL / TP | 4406.90 / 4408.50 / 4388.69 SHORT |
| Entry touched? | yes; expired flat |
| Max favourable | 9.27 -> low **4397.63** |
| Max adverse | 7.92 |
| Level at the stall | OCL supply **4397.32-4397.73**, 13 touches, used/closed through |
| Stop | only **1.60 above entry**, far inside a normal sweep |

## The logic

The CRT range short entered at 4406.90 with a 1.60 stop. The market's adverse excursion was 7.92, so the geometry had no room for the sweep that a range CRT normally makes. Price then stalled at the used OCL 4397.32-4397.73, 9.27 below entry and 11.67 above TP, and the trade expired.

The data labels this WINDOW_EXPIRED, not a stop-out; the exact fill/exit sequence is ambiguous because the adverse excursion exceeds the stop distance. Do not overclaim. The robust lesson is independent of the label: a **1.60 stop inside a range CRT is noise**, and the stall level 4397.63 was visible to the left. The path needs either a wider structural stop (with smaller size) or no trade; it must not tighten the stop to force R.

## Entry trigger

1. Mark the CRT sweep extreme and the range boundary.
2. Require a rejection close back inside the range; do not enter on the first touch.
3. Entry at the near edge of the CRT zone, a few pips closer to current price.
4. Stop beyond the **CRT extreme + 0.15-0.25 ATR**, not 1.6 above entry.
5. TP at the opposite range boundary, but take the used OCL 4397.3 as a checkpoint; if price stalls there, book rather than wait for the full range.

## Invalidation

- Acceptance beyond the CRT extreme (two closes).
- The opposite range boundary is reached before the entry retest; the trade is late, skip.
- The OCL at the target is already used; expect a stall, not a clean break.

## Coupled geometry / no widening

A structural stop beyond the CRT extreme may be wider than 1.6. The answer is **smaller size or skip**, not a 1.6 stop inside the noise and not a market entry.

## What not to do

- Do not use a 1.6 stop in a range where the normal sweep is 7-8.
- Do not ignore the used OCL on the way to TP.
- Do not label an expired trade a "near win" without checking the adverse excursion against the stop.
