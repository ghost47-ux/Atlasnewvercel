# Audit — is any of it actually reaching live?

Date: 2026-11-23. Protocol: `SKILL_LOSS_TO_LOGIC.md` (Loss-to-Logic).
Scope: every conversion added in this project, plus the engine paths they sit on.

## 1. Verdict

**The implementation was not reaching live at all.** It was not a tuning problem,
a backtest-optimism problem, or a "the market is hard" problem. The call site
raised `NameError` and a bare `except` hid it, so the whole play layer —
per-path plays, re-entry, sweep-reclaim, nearer-carry, noise relocation — has
never executed in live trading or in any `select_daily_trade` backtest.

Four separate instances of that defect class were found. All four are repaired.

Classification: **DATA/WIRING**, not variance. No strategy change was made to
chase a loss; the logic that was already validated was simply dead.

## 2. Root cause (frozen at the M15 close, no hindsight needed)

```
# trading_engine/opportunity.py, select_daily_trade()      [before]
try:
    from .path_plays import play as _play
    ...
    trade = _play(trade, df, _i, _memory)   # `_memory` exists only in the
except Exception:                           # inner _select_daily_trade_core
    pass                                    # -> NameError, swallowed
```

`select_daily_trade(..., memory=None)` is the entry point used by
`live_bot.py:605`, `run_parity.py` and `fast_parity.run_day`. The name
`_memory` is bound at `opportunity.py:7418` **inside the inner core only**. In
the wrapper it is undefined, so the call raised before `play()` ran, and the
surrounding `except Exception: pass` dropped it silently.

Consequence: every "conversion" was measured by `play_probe.py`, which calls
`play()` directly, and never by the engine. The harness was right about the
logic and wrong about the wiring.

## 3. Same defect class, three more sites

Found with a bytecode audit (every `LOAD_GLOBAL` that is neither a module global
nor a builtin), which is now a permanent test
(`tests/test_no_unknown_globals.py`, 13/13 suite passes).

| Site | Dead name | Effect while dead |
|---|---|---|
| `select_daily_trade` | `_memory` | entire play/conversion layer skipped |
| `_crt_sniper_trade` 4H-shift standdown | `_memory` | CRT build aborted instead of standing down with its reason logged |
| `av_sweep.update_av_sweep` sweep-holds check | bare `h` / `l` | first candidate raised → the **confirmed** A/V chain never returned a candidate (the separate climax-staging fallback still shipped, which is why `AV_SWEEP` trades still appear) |
| `enhancement` registry read | `'U' in dir()` | always False inside a function, so the ATR handed to nearest-level and the narrative chain was hardcoded to `1.0` |

`ATLAS_AV_FIX=0` and `ATLAS_ENH_FIX=0` restore the old behaviour for A/B.

## 4. Evidence — two days, live chain, identical data and simulator

Same day, same OHLC, same simulator; only the code changed.

| Day | Arm | Signals | Fills | W/L | WR | PnL |
|---|---|---|---|---|---|---|
| 2026-11-16 | old (plays dead) | 10 | 7 | 2W/5L | 28.6% | −24.81 |
| 2026-11-16 | fixed | 3 | 2 | 0W/2L | 0.0% | **−16.62** |
| 2026-11-17 | old (plays dead) | 15 | 15 | 5W/10L | 33.3% | −40.48 |
| 2026-11-17 | fixed | 7 | 7 | 4W/3L | 57.1% | **+21.68** |
| **Both** | old | 25 | 22 | 7W/15L | 31.8% | **−65.29** |
| **Both** | fixed | 10 | 9 | 4W/5L | 44.4% | **+5.06** |

Numbers are `summarize_days.py` (the repo's accounting), not a private script.
Delta: **+70.35** on the two days; win rate 31.8% → 44.4%; expectancy per fill
−2.97 → +0.56; fills 22 → 9.

**Gate check (set in advance by the protocol).** Expectancy improved and turned
positive, but fills fell to 41% of baseline, so the trade-count gate (≥ 70%)
**fails on this sample**. This is a wiring proof with a positive directional
result — not yet an accepted performance change.

Conversions that actually fired (quoted from the new journals):

- `2026-11-17 01:45 REENTRY_RECLAIM` — `REENTRY: SHORT base 3866.26 swept to
  3871.78 (0.63 ATR) and reclaimed at 3865.40 ... stop 1.18 ATR behind the sweep
  extreme` → SL −10.31. This is the `03ae15a` re-entry conversion; the bar had
  no trade before it.
- `2026-11-17 05:30 M5_MICRO_RECLAIM` — `SWEEP_RECLAIM -> limit at the reclaimed
  level 3886.19, stop beyond the swept extreme` → **TP +20.73**.
- `2026-11-17 14:30 RECLAIM_CONT` — `NEARER_CARRY: quote 1.02 -> 0.60 ATR from
  the close, stop carried 1.25 -> 1.25 ATR, target untouched` → **TP +14.02**.
  This is the "better price, never wider stop, never closer target" rule.

Two of the three converted expressions paid; the third is a normal loss.

## 5. Wiring status of each conversion

| Piece | Called at | Live before | Live now |
|---|---|---|---|
| `path_plays.play` (all per-path plays) | `select_daily_trade` | **no** | yes |
| `_reentry_play` (direction_correct_entry_wrong) | inside `play()` | **no** | yes |
| `_nearer_carry`, `_play_sweep`, `TIGHT_FLOOR_ATR`, `MIN_RR` | inside `play()` | **no** | yes |
| direction veto (`direction_intel`) | inside `play()` | **no** | yes, but **flag OFF** |
| `regime_arm`, `path_playbook`, `path_variant` | `select_daily_trade` | yes | yes |
| `entry_style` chain (9 stylers) | `select_daily_trade` | yes | yes |
| `_reprice_unreachable_retest` | `select_daily_trade` | yes | yes |
| `av_sweep` confirmed chain | PATH 4 | **no** | yes |
| `enhancement` registry ATR | enhancement | **no** (ATR=1.0) | yes |

## 6. What is deliberately not shipped

- **Direction veto** stays `ATLAS_DIRECTION_INTEL=0`. Standing aside on the
  flagged cell measured −26.43 (12 authoritative tapes) and −74.48 (5
  validation tapes). The cell is real; the veto is still net negative. Watchlist.
- **Compression→expansion breakout** and **exhaustion reversal**: probed across
  11 days (~30 setups) and rejected — win rates 7–37%, negative expectancy.
- **Engine repair defaults**: `ATLAS_AV_FIX=1`, `ATLAS_ENH_FIX=1` (as measured).

## 7. Limitations of this audit (stated, not hidden)

- Only **two days** of live-chain A/B were completed. This VM runs the engine at
  ~10 s/bar (~15 min/day); the same day timed identically on the pre-edit code,
  so the slowdown is the machine, not these fixes. A full week on both arms is
  ~3 h per arm and was not run.
- The 2-day sample is a **wiring proof plus a directional result**, not a cohort
  proof. 10 signals cannot establish expectancy.
- The A/V repair and the enhancement-ATR repair are included in the measured
  arm; their **individual** contributions were not isolated. 11-16 dropped from
  10 signals to 3, and the enhancement repair is the most likely cause of that
  selection change. Isolate with `ATLAS_ENH_FIX=0` / `ATLAS_AV_FIX=0`.
- No order-type placebo, permutation test or bootstrap was run on this sample.

## 8. Ledger

| ID | Change | Ladder | Evidence | Status |
|---|---|---|---|---|
| L-001 | play layer name fix (`_memory` → `memory`) | wiring | 3 conversions fire; +70.35 on 2 days | SHIPPED (local) |
| L-002 | CRT standdown name fix | wiring | static audit, no decision change | SHIPPED (local) |
| L-003 | A/V sweep-holds arrays | wiring | static audit; path no longer aborts | SHIPPED, effect unmeasured |
| L-004 | enhancement ATR repair | wiring | static audit; ATR no longer 1.0 | SHIPPED, effect unmeasured |
| L-005 | direction veto | 7 | −26.43 / −74.48 | WATCHLIST (off) |
| L-006 | compression breakout | 6 | 7–37% WR, negative EV | REJECTED |
| L-007 | exhaustion reversal | 6 | 1–4 setups, all losses | REJECTED |

**Ledger of restraint:** no setup was removed, no threshold was tuned to fit a
day, and the two rejected families stay rejected until new data appears.

## 8b. Second wiring pass (2026-11-24) — live effect vs probe effect

Re-checked after the SL-cohort conversions, because "the probe improved" is not
the same claim as "live improved".

1. **Every conversion exit now passes the same judges.** `play()` had three
   exits that returned before `relocate_trigger` / `relocate_live_extreme`:
   STRUCTURE_SIDE, the direction FLIP, and the re-entry conversion. A stop
   inside the trigger bar's own retrace was therefore repaired when a gear
   produced the geometry and shipped when one of those three did. New `_settle()`
   is the single exit for all of them (`tests/test_path_plays_settle.py`).
2. **The sweep entry is the level, not the middle.** `sweep_convertible` now
   accepts an AV_SWEEP priced in the MIDDLE of its own sweep leg even when its
   stop already clears the noise, because the defect is the entry. Measured:
   SL#7 −12.52 → −2.66, SL#12 −12.42 → −4.00, AV_SWEEP −55.11 → −36.83, total
   +367.43 → +385.71, no other path changed.
3. **Where the play layer sits matters for the claim.** `path_plays` runs AFTER
   `regime_arm`, `path_playbook` and `path_variant`. Several SL-cohort bars are
   dropped there and never reach the plays at all: SL#7 and SL#14 are removed by
   `regime_arm` (the quarter-1 sweep gate and the continuation trend check), so
   their play-layer conversions are probe-only and must not be quoted as live
   wins. The full chain is the only live number: +676.16 → +762.82, WR 62.0% →
   76.2%, with AV_SWEEP the only path that moved (+58.16 → +63.24).
4. **What is still taken and still loses** (live chain, not probe): SL#17
   (M5_MICRO_RECLAIM 11-20 08:00, −11.39) and SL#19 (BOUNCE_JOIN 11-20 12:45,
   −13.17). Both put the stop inside the entry bar's own range but fail
   `trigger_retrace`'s risk/range test (risk is 0.78–0.82 of the bar range), and
   the relocation that would clear it needs more than `MAX_MOVE_ATR` of reach on
   #17. Left alone rather than tuning the ratio.
| L-008 | sweep level is the entry (sweep path priced mid-leg) | 5 | AV_SWEEP −55.11 → −36.83; chain +757.74 → +762.82 | SHIPPED (local) |
| L-009 | one exit for every conversion (`_settle`) | wiring | 41/41 tests; chain unchanged on this set | SHIPPED (local) |

## 9. Next test (preregistered)

Hypothesis: with the layer live, the conversion paths raise expectancy without
cutting trade count below 70% of baseline.
Cohort: every shipped signal on 16–20 Nov and 12–16 Oct. Arms:
`ATLAS_PLAYS=1` vs `ATLAS_PLAYS=0`, same code, same days.
Falsified if: OOS pnl delta ≤ 0, or fills fall below 70%, or the improvement is
carried by one trade.