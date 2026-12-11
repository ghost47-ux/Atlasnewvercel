# AtlasSignals XAU/USD — live-engine performance, November week + October + September

Generated from the live engine's own journals (`fast_parity.py`, the live-shaped parity harness: the same `live_context` builder, one decision per closed 15M bar, MARKET at the signal bar's close, LIMIT/STOP only when a later bar trades the level, TP-before-fill = MISSED, SL beats TP inside a bar, TP never on the fill bar, 8-bar ledger).

- code under test: `42858d7` (local, not pushed)
- before = the engine with the pullback invalidation judge off (plan geometry); after = the shipped engine at HEAD (invalidation on, entry-target pairing off — AUDIT_PRICE_ACTION.md §O)
- days: 2026-09-08, 2026-10-12, 2026-10-13, 2026-10-14, 2026-11-16, 2026-11-17

## Aggregate

| tape | days | signals | fills | TP | SL | missed | WR | PnL | EV/trade | PF | max DD | avg R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| November week — before (plan geometry) | 2 | 10 | 9 | 4 | 5 | 1 | 44.4% | +5.06 | +0.56 | 1.12 | 16.62 | +0.50 |
| November week — after (shipped) | 2 | 10 | 9 | 4 | 5 | 1 | 44.4% | +5.94 | +0.66 | 1.14 | 16.62 | +0.50 |
| October period — before (plan geometry) | 3 | 11 | 10 | 4 | 6 | 1 | 40.0% | -13.90 | -1.39 | 0.75 | 31.59 | -0.11 |
| October period — after (shipped) | 3 | 11 | 10 | 4 | 6 | 1 | 40.0% | -13.90 | -1.39 | 0.75 | 31.59 | -0.11 |
| September period — before (plan geometry) | 1 | 8 | 6 | 5 | 1 | 2 | 83.3% | +58.16 | +9.69 | 12.21 | 0.00 | +0.96 |
| September period — after (shipped) | 1 | 8 | 6 | 5 | 1 | 2 | 83.3% | +58.16 | +9.69 | 12.21 | 0.00 | +0.96 |
| **all days** — before (plan geometry) | 6 | 29 | 25 | 13 | 12 | 4 | 52.0% | +49.32 | +1.97 | 1.47 | 31.59 | +0.37 |
| **all days** — after (shipped) | 6 | 29 | 25 | 13 | 12 | 4 | 52.0% | +50.20 | +2.01 | 1.48 | 31.59 | +0.37 |

`WR` counts resolved fills only (TP + SL); `missed` = theses the tape never filled. `avg R` is the mean realised R multiple of resolved fills. `EV/trade` is PnL per fill.

Net change over the same days: **+0.88** (+49.32 → +50.20), fills 25 → 25, TP 13 → 13, missed 4 → 4.

## Every day

| day | signals | fills | TP | SL | EOD | missed | WR | PnL | avg R |
|---|---|---|---|---|---|---|---|---|---|
| 2026-09-08 (before) | 8 | 6 | 5 | 1 | 2 | 2 | 83.3% | +58.16 | +0.96 |
| 2026-09-08 (after) | 8 | 6 | 5 | 1 | 2 | 2 | 83.3% | +58.16 | +0.96 |
| 2026-10-12 (before) | 2 | 2 | 0 | 2 | 0 | 0 | 0.0% | -12.67 | -1.00 |
| 2026-10-12 (after) | 2 | 2 | 0 | 2 | 0 | 0 | 0.0% | -12.67 | -1.00 |
| 2026-10-13 (before) | 5 | 5 | 2 | 3 | 0 | 0 | 40.0% | -18.92 | -0.11 |
| 2026-10-13 (after) | 5 | 5 | 2 | 3 | 0 | 0 | 40.0% | -18.92 | -0.11 |
| 2026-10-14 (before) | 4 | 3 | 2 | 1 | 0 | 1 | 66.7% | +17.69 | +0.49 |
| 2026-10-14 (after) | 4 | 3 | 2 | 1 | 0 | 1 | 66.7% | +17.69 | +0.49 |
| 2026-11-16 (before) | 3 | 2 | 0 | 2 | 0 | 1 | 0.0% | -16.62 | -1.00 |
| 2026-11-16 (after) | 3 | 2 | 0 | 2 | 0 | 1 | 0.0% | -16.62 | -1.00 |
| 2026-11-17 (before) | 7 | 7 | 4 | 3 | 1 | 0 | 57.1% | +21.68 | +0.93 |
| 2026-11-17 (after) | 7 | 7 | 4 | 3 | 1 | 0 | 57.1% | +22.56 | +0.93 |

## Day-by-day change

| day | before PnL | after PnL | delta | before fills/TP | after fills/TP |
|---|---|---|---|---|---|
| 2026-09-08 | +58.16 | +58.16 | +0.00 | 6/5 | 6/5 |
| 2026-10-12 | -12.67 | -12.67 | +0.00 | 2/0 | 2/0 |
| 2026-10-13 | -18.92 | -18.92 | +0.00 | 5/2 | 5/2 |
| 2026-10-14 | +17.69 | +17.69 | +0.00 | 3/2 | 3/2 |
| 2026-11-16 | -16.62 | -16.62 | +0.00 | 2/0 | 2/0 |
| 2026-11-17 | +21.68 | +22.56 | +0.88 | 7/4 | 7/4 |
| **total** |  |  | **+0.88** |  |  |

## Per path (all days, after)

| path | signals | fills | TP | SL | WR | PnL |
|---|---|---|---|---|---|---|
| M5_MICRO_RECLAIM | 3 | 3 | 3 | 0 | 100.0% | +40.33 |
| STAIRCASE_REJOIN | 2 | 2 | 2 | 0 | 100.0% | +26.10 |
| RECLAIM_CONT | 2 | 2 | 2 | 0 | 100.0% | +22.24 |
| CONTINUATION_ANCHOR | 8 | 7 | 4 | 3 | 57.1% | +7.36 |
| RANGE_FLOOR_RETEST | 2 | 1 | 1 | 0 | 100.0% | +6.04 |
| CRT_SNIPER | 3 | 3 | 1 | 2 | 33.3% | +1.27 |
| CRT_RANGE | 1 | 0 | 0 | 0 | 0.0% | +0.00 |
| M5_GROUPED_LEG_RETEST | 1 | 1 | 0 | 1 | 0.0% | -4.91 |
| AV_SWEEP | 1 | 1 | 0 | 1 | 0.0% | -5.81 |
| BOUNCE_JOIN | 2 | 1 | 0 | 1 | 0.0% | -6.86 |
| REENTRY_RECLAIM | 1 | 1 | 0 | 1 | 0.0% | -9.43 |
| BREAK_RETEST | 1 | 1 | 0 | 1 | 0.0% | -13.01 |
| M5_TREND_CONT | 2 | 2 | 0 | 2 | 0.0% | -13.12 |

## Direction (all days, after)

| bucket | signals | fills | TP | SL | WR | PnL |
|---|---|---|---|---|---|---|
| LONG | 5 | 5 | 3 | 2 | 60.0% | +9.04 |
| SHORT | 24 | 20 | 10 | 10 | 50.0% | +41.16 |

## Execution kind (all days, after)

| bucket | signals | fills | TP | SL | WR | PnL |
|---|---|---|---|---|---|---|
| LIMIT | 9 | 5 | 3 | 2 | 60.0% | +40.70 |
| MARKET | 16 | 16 | 8 | 8 | 50.0% | +23.01 |
| STOP | 4 | 4 | 2 | 2 | 50.0% | -13.51 |

## Missed theses (all days, after)

| reason | count |
|---|---|
| TP_CONSUMED | 2 |
| WINDOW_EXPIRED | 2 |

## What the change did, trade by trade

1 signals have different order geometry between the two runs.

| bar | path | dir | entry | stop | target | before | after | PnL before → after |
|---|---|---|---|---|---|---|---|---|
| 2026-11-17T01:45 | REENTRY_RECLAIM | SHORT | 3865.40 → 3865.40 | 3875.71 → 3874.83 | 3843.64 → 3843.64 | SL | SL | -10.31 → -9.43 |

## How to reproduce

```bash
# the two conditions, same days, same tapes
ATLAS_PA_INVALIDATION=0 python3 fast_parity.py --start 2026-11-16 --end 2026-11-20 --data-dir cache/recent --workers 2 --label pa_bt_base
python3 fast_parity.py --start 2026-11-16 --end 2026-11-20 --data-dir cache/recent --workers 2 --label pa_bt_new
# october / september tapes
python3 fast_parity.py --start 2026-10-12 --end 2026-10-14 --data-dir cache/unseen_oct --label pa_bt_new
python3 fast_parity.py --start 2026-09-08 --end 2026-09-10 --data-dir cache/sept --label pa_bt_new
# this report
python3 pa_report.py --base results/pa_bt_base --new results/pa_bt_new --out PERFORMANCE_REPORT.md
```
## Recorded engine runs — the days not re-run at HEAD

These day summaries come from the same harness's own earlier run that produced the development tape (`nov16_20`, Nov 18–20) and the holdout tape (`holdout_sept`, Sep 10), i.e. the engine as recorded at that commit. A full November day is 96 engine decisions and costs ~20 minutes of CPU per condition, so the three periods cannot all be re-run inside one session; every day that WAS re-run at HEAD is in the tables above.

| tape | days | signals | fills | TP | SL | missed | WR | PnL | EV/trade | PF | max DD | avg R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| November week, Wed 18 – Fri 20 (recorded, `nov16_20`) | 3 | 32 | 17 | 8 | 9 | 15 | 47.1% | +191.21 | +11.25 | 3.96 | 0.00 | +1.30 |
| September 10 (recorded, `holdout_sept`) | 1 | 4 | 2 | 0 | 2 | 2 | 0.0% | -23.94 | -11.97 | 0.00 | 23.94 | -1.00 |

### Those days, one by one

| day | run | signals | fills | TP | SL | missed | WR | PnL | avg R |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-18 | nov16_20 | 10 | 2 | 1 | 1 | 8 | 50.0% | +8.87 | +0.42 |
| 2026-11-19 | nov16_20 | 12 | 7 | 5 | 2 | 5 | 71.4% | +147.51 | +2.22 |
| 2026-11-20 | nov16_20 | 10 | 8 | 2 | 6 | 2 | 25.0% | +34.83 | +0.72 |
| 2026-09-10 | holdout_sept | 4 | 2 | 0 | 2 | 2 | 0.0% | -23.94 | -1.00 |
## What the fixes measured, layer by layer

The engine A/B above is one measurement. A change has to hold at three layers, because they ask different questions: the raw plan geometry (does the decision improve the thesis?), the `play()` layer where `_settle` lives (does it survive the gears?), and the full post-selection chain after `entry_style` + `final_geometry` (does the relay see a better trade?). Dev = `nov16_20 + unseen_oct + sept_base` (92 signals); holdout = `oos_base + nov12_13_base + holdout_sept + p0_week` (93 signals, never used to choose anything).

### Shipped: the invalidation priced from the pullback (ON)

| layer | dev before | dev after | holdout before | holdout after |
|---|---|---|---|---|
| raw plan geometry | +119.32 | +144.13 | +198.86 | +220.46 |
| `play()` layer | +385.71 | +389.60 | — | — |
| full chain | +405.46 (39 fills, 25 TP) | +408.88 (39 fills, 25 TP) | — | — |

Five trades changed, every one a loser paying less (-9.56→-6.34, -12.52→-8.27, -13.27→-8.72, -11.72→-2.91, -12.42→-8.44). No winner cut, no TP lost, on either set: the engine was overpaying risk, not under-defending it.

### Measured and OFF: the entry-and-target pairing for the never-filled theses

| layer | dev before | dev after | holdout before | holdout after |
|---|---|---|---|---|
| raw plan geometry | +119.32 | +220.36 | +198.86 | +303.11 |
| `play()` layer | +389.60 | +450.48 | +382.92 | +404.99 |
| **full chain** | **+408.88** | **+410.41** | **+523.22** | **+444.44** |

Positive at two layers, negative at the one that decides live, so it does not ship (`ATLAS_PA_PAIRING=0`, wired and under test). The cause is mechanical: the paired order is a tighter stop with a nearer/market entry, so `_band_judge` relocates or drops it and the winner it displaced is lost. Full arithmetic, every refusal and the two repair attempts: `AUDIT_PRICE_ACTION.md` §O.
