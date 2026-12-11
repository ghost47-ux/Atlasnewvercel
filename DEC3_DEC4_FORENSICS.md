# Dec 3 / Dec 4 2026 — OHLC forensics on commit `3912379`

Every case below was read from the raw 15m candles (`cache/research/XAUUSD_15min.csv`), not from
labels, and every stand-down reason was taken from the production defect log written by
`fast_replay.py` (per-decision `<day>.jsonl`). Times are UTC.

Reproduce:

```
.venv/bin/python research/ohlc_forensics.py 2026-12-03 05:00 08:30
.venv/bin/python research/probe_mature.py "2026-12-03 11:00" "2026-12-04 16:00"
.venv/bin/python research/probe_select.py "2026-12-03 10:45"
```

---

## 1. Dec 3 — six signals, five losses

### 1.1 00:45 SHORT `DISPLACEMENT_CONT` 3639.46 → SL 3647.51 — **−8.05**

| time | open | high | low | close | body | rng |
|---|---|---|---|---|---|---|
| 00:00 | 3643.14 | 3647.51 | 3638.88 | 3638.95 | −4.19 | 8.63 |
| 00:15 | 3639.46 | 3647.37 | 3639.46 | 3646.80 | +7.34 | 7.91 |
| 00:30 | 3646.48 | 3650.84 | 3642.58 | 3642.82 | −3.66 | 8.26 |
| 00:45 | 3643.28 | 3646.71 | 3639.67 | 3639.79 | −3.49 | 7.03 |
| **01:00** | 3639.94 | 3654.90 | **3636.67** | 3644.60 | +4.66 | 18.23 |
| 01:30 | 3645.54 | 3652.57 | 3641.19 | 3652.23 | +6.69 | 11.38 |
| 01:45 | 3651.63 | 3666.36 | 3640.22 | 3665.49 | +13.86 | 26.14 |
| 02:00 | 3664.81 | 3670.26 | 3660.38 | 3669.64 | +4.83 | 9.89 |

The resume sell-stop at **3639.46 sat 0.58 pts above the 00:00 low 3638.88** — a two-touch
liquidity pool. The 01:00 bar swept 3636.67 (filling the order) and closed +4.66 on an 18.23 range;
01:45 then expanded +13.86 and 02:00 printed 3670. MAE 15.44, exit after one bar.

**Cause:** a continuation order placed *inside* an already-tapped extreme cluster. The sweep was the
fill, and the reversal was the stop. Nothing about the leg (−22.6, 4.2 ATR) justified selling into a
double low that had not been broken.

### 1.2 / 1.3 05:30 SHORT `AV_SWEEP` 3649.97 and 05:45 SHORT `CRT_RANGE` 3651.76 — **−10.46 / −7.15**

| time | open | high | low | close | body | rng |
|---|---|---|---|---|---|---|
| 05:30 | 3648.75 | 3656.04 | 3647.11 | 3651.73 | +2.97 | 8.93 |
| 05:45 | 3651.88 | 3657.64 | 3650.00 | 3651.76 | −0.12 | 7.65 |
| 06:00 | 3652.19 | 3655.10 | 3646.57 | 3654.54 | +2.35 | 8.53 |
| **06:15** | 3654.49 | 3667.30 | 3652.03 | 3667.24 | **+12.75** | 15.27 |
| **06:30** | 3667.10 | 3687.59 | 3662.33 | 3686.59 | **+19.49** | 25.26 |

Both were fades at range position 0.68 with `htf_bias_at_signal: LONG`, `against_h4`, `extended`,
`target_through_obstacle`, `late_chase` — every warning in the engine's own trader read was already
true — and both stopped in the same 30-minute thrust to 3690.

**Cause:** the `INTACT-LEG` veto ("session has made a higher high AND higher low ... this is a fade
of an intact leg") rejected the neighbouring shorts at ep 3668.95 and 3686.59 on these exact bars,
but not the lower 3649.97 / 3651.76 quotes. The discriminator between an accepted and a refused
fade was the entry price, not the tape: at the lower quote the veto's session-extreme test no longer
registered, even though the setup was the identical fade of the identical leg.

### 1.4 21:45 LONG `LEVEL_REACTION` 3733.67 → SL 3728.39 — **−5.28**

| time | open | high | low | close | body | rng | atr |
|---|---|---|---|---|---|---|---|
| 21:30 | 3739.38 | 3739.46 | 3730.93 | 3731.13 | −8.25 | 8.53 | 7.41 |
| 21:45 | 3731.41 | 3733.99 | 3730.51 | 3733.67 | +2.25 | 3.48 | 7.05 |
| 22:00 | 3733.50 | 3733.89 | 3733.01 | 3733.34 | −0.16 | 0.87 | 6.43 |
| 22:15 | 3733.39 | 3733.79 | 3733.15 | 3733.26 | −0.13 | 0.63 | 6.08 |
| 23:00 | 3734.75 | 3735.56 | **3726.11** | 3728.73 | −6.03 | 9.45 | 5.20 |

Risk was 5.28 = **0.75 ATR**, entirely inside the previous bar's 8.53 range, on a tape whose ATR had
collapsed from 11.7 (13:00) to 7.0. The 23:00 bar took it by 1.3 pts.

**Cause:** the geometry pass accepted a sub-1-ATR stop on a compressing tape ("no mapped level; stop
beyond tape noise, risk 4.93 vs plan 4.93"). A 0.75-ATR stop is inside the noise it is supposed to
sit outside of.

### 1.5 The late box: 22:30 SHORT +4.48, 23:15 LONG −3.86

Three entries at **3733.67 / 3733.01 / 3732.39** — a 1.3-pt band — two of them opposite directions
45 minutes apart, in a 3-ATR box. Net of the three: **−4.66**. That is churn: the campaign dedup is
direction-scoped, so a LONG at 3733.67 does not block a SHORT at 3733.01.

### 1.6 Stand-down over the day's only displacement: 09:45–13:15, +123 pts / 8.3 ATR

| time | close | body | rng | decision |
|---|---|---|---|---|
| 09:45 | 3697.68 | +26.70 | 28.26 | NO_TRADE |
| 10:00 | 3716.41 | +22.60 | 31.47 | NO_TRADE |
| 10:45 | 3738.25 | +14.11 | 15.73 | NO_TRADE |
| 12:15 | 3746.17 | +20.20 | 29.61 | NO_TRADE |
| 13:00 | 3773.21 | +20.80 | 27.36 | NO_TRADE |

3652.83 → 3776.15 in 14 bars, five expansion bars, zero signals. Three independent mechanisms each
individually forbade a long:

1. **`No structural range for LONG @ bar 287 (CRT/session/swing all unavailable) - staying flat`** —
   3–6 times per bar from 09:15 to 13:30. The baseline range builder is blind exactly when the tape
   is trending (there is no session/CRT/swing range to build against).
2. **`Premium/discount gate: LONG on the LONG side`** — 40+ occurrences in this window. `bias_allows`
   (`state_memory.py:349`) permits LONG **only while price is below the 4H open**. On a one-way up
   day price never returns below it, so the gate inverts into a blanket ban.
3. **`STORYLINE-FENCE ... buying 83–100% of the 96-bar range with no confirmed close above it`**
   (`opportunity.py:3382`) — a hard 0.80 location ceiling applied to *every* path. By construction,
   every long on a trending day sits above 80 % of the 96-bar range.

The displacement builders had candidates but rejected them on measurement, not on premise
(probed directly):

| bar | birth-leg builder | mature-leg builder |
|---|---|---|
| 10:45 | **FIRE LONG** 3739.02 / SL 3721.54 / TP 3766.91 | **FIRE LONG** (11.3 ATR leg) |
| 11:00 | bail `leg 7.1 ATR(birth) outside [3,6.5]` | bail `eff 0.33 < 0.40` |
| 12:15 | bail `leg 8.8 ATR(birth) outside [3,6.5]` | bail `eff 0.35 < 0.40` |

`eff` here is close-path efficiency (net ÷ Σ|bar-to-bar closes|). On an **accelerating** leg the 15m
closes overlap, so the strongest leg of the week reads as "inefficient" (0.29–0.35) and the fixed
`[3, 6.5]`-ATR birth band reads a mature trend leg as "too big".

---

## 2. Dec 4 — three misses, two losses, one win

### 2.1 The three misses are one defect: unreachable pullback quotes

| signal | limit | live at decision | distance | target |
|---|---|---|---|---|
| 00:00 SWING_ZONE LONG | 3727.20 | 3738.41 | 11.21 pts = **2.12 ATR** | 3731.00 |
| 02:15 CONTINUATION_ANCHOR SHORT | 3732.30 | 3721.16 | 11.14 pts (wrong side) | 3715.39 |
| 14:15 RECLAIM_CONT LONG | 3710.00 | 3717.05 | 7.05 pts = 0.46 ATR | 3729.43 |

All three were emitted with a note already admitting the problem — *"retest quote 3727.20 rests 2.12
ATR from the tape with no tested interface closer; order kept, fill not guaranteed"* — and all three
were retired `TP_CONSUMED` because the target traded before the quote did. In the third case the
limit *did* trade later (14:15 low 3704.53) after the target had already printed at 14:00.

**Cause:** a pullback limit anchored to a structural level 0.5–2.1 ATR away instead of the nearest
tested shelf, emitted anyway. This is a fill-probability defect, not a direction defect.

### 2.2 01:30 LONG `BOUNCE_JOIN` 3728.33 → SL 3723.74 — **−4.59**

| time | open | high | low | close | body | rng |
|---|---|---|---|---|---|---|
| 01:15 | 3741.84 | 3747.28 | 3732.60 | 3745.96 | +4.12 | 14.69 |
| 01:30 | 3745.58 | 3745.58 | 3733.57 | 3734.26 | −11.32 | 12.01 |
| 01:45 | 3734.62 | 3734.96 | 3728.00 | 3733.84 | −0.78 | 6.95 |
| 02:00 | 3733.54 | 3736.15 | 3722.16 | 3722.68 | −10.85 | 13.99 |

The limit filled at 01:45 into a two-bar −24 slide off the Asian high, and stopped at 02:00. The
signal's own facts said `fresh_pivot: false`, `fresh_pivot_why: no_5m_frame` — it joined a pivot the
01:30 bar had already destroyed. `contact_tier_17` fired without a freshness check because the M5
frame was unavailable (5m data only starts 2026-11-19 and the fast harness does not supply it here).

### 2.3 08:45 SHORT `STAIRCASE_REJOIN` 3640.65 → SL 3652.92 — **−12.27** (MFE 5.74)

| time | open | high | low | close | body | rng |
|---|---|---|---|---|---|---|
| 08:00 | 3632.71 | 3643.34 | 3631.08 | 3639.88 | +7.17 | 12.26 |
| 08:15 | 3640.21 | 3646.18 | 3638.84 | 3643.41 | +3.20 | 7.33 |
| 08:30 | 3644.25 | 3650.46 | 3642.06 | 3648.16 | +3.91 | 8.40 |
| 08:45 | 3648.46 | 3648.46 | 3635.44 | 3640.65 | −7.80 | 13.02 |
| 09:00–11:30 | grind up | 3658.07 | — | 3657.48 | — | — |

The "staircase DOWN" was **one** bearish bar inside a three-bar up-leg 3631 → 3650. Target 3621.34
sat **0.33R** behind the 3636.67 obstacle — the signal's own read flagged `tight_room,
target_through_obstacle` — and the tape then ground 17 pts against it before the stop.

**Cause:** a single counter-bar was accepted as a staircase, and the trade was emitted with room to
the first obstacle of 0.33R. That combination is the loss, independent of the entry.

### 2.4 Stand-down over the day's displacement: 13:30–21:45, +110 pts

The 13:30 bar printed **+71.85 on a 75.44 range (6.4 ATR)** — a one-bar vertical expansion — then
14:00 +18.39, 14:30 +11.37, 16:00 3753.40, 19:00 3782.11, 20:30 3787.23. The only signal in that
window was a LONG at 14:15 (limit 3710, missed).

Defects in the window:

- **13:15–13:45: `INTACT-LEG veto AV_SWEEP LONG ep=3638.19 ... fade of an intact leg`** — repeated
  while the live close was 3709.51. The candidate quote was **71 pts stale**; the veto was judging a
  price that no longer existed. No path re-anchored it to the tape.
- **14:45–16:30:** `DEFENDED-EXTREME veto`, `FINAL-RR GATE rejected AV_SWEEP SHORT rr=0.891`,
  `P4 with-thrust chase stand-down`, `TRADER READ thin room: target 3776.15 sits only 0.20R before
  3739.58` — i.e. the only longs offered were refused for having no room to their own next obstacle.
- **16:45–21:45:** `STORYLINE-FENCE ... buying 89–100% of the 96-bar range` — the same 0.80 ceiling
  as Dec 3.

---

## 3. Root causes, ranked by damage

| # | cause | Dec 3 | Dec 4 | location |
|---|---|---|---|---|
| 1 | Narrow-range steering gates invert into a with-trend ban: 0.80 range ceiling, "LONG only below the 4H open" | blocks the whole 09:45–13:15 leg | blocks 16:45–21:45 | `opportunity.py:3382`, `state_memory.py:349` |
| 2 | Leg quality measured by close-path efficiency + a fixed `[3,6.5]`-ATR band | rejects the +8.3 ATR leg at 11:00/12:15 | rejects the +8.4 ATR leg | `displacement_cont.py` |
| 3 | Resume orders placed inside tapped liquidity pools | −8.05 at 00:45 | — | `displacement_cont.py` |
| 4 | Pullback limits 0.5–2.1 ATR from the tape, emitted as "fill not guaranteed" | — | all 3 misses | `opportunity.py` |
| 5 | Counter-trend fades with every warning already true (`against_h4`, `late_chase`) | −17.61 at 05:30/05:45 | −12.27 at 08:45 (0.33R room) | `opportunity.py` |
| 6 | Sub-1-ATR stops accepted in compression; direction-scoped dedup permits opposite re-entry at the same price | −5.28 + churn | — | `opportunity.py`, `state_memory.py` |

---

## 4. What was changed

### `trading_engine/displacement_cont.py` (verified)

1. **`_persistence(c, k=4)`** — directional persistence measured on the parent (H1) grid as an
   *alternative* qualifier (`eff OR eff_h1`). Measured on the actual bars: Dec 3 11:00 0.29 → **0.79**,
   Dec 3 12:15 0.35 → **0.49**, Dec 4 15:15 0.34 → **0.62**, while the choppy 06:45 top stays 0.23 and
   the counterexample at 06:45 still bails.
2. **Leg band widened to `[3, 12]` ATR at birth**, with the existing "oversized leg must show a real
   pause (≥0.8 ATR)" requirement, so a mature trend leg is joinable but an exhausted one is not.
3. **`_liquidity_pool()` guard** — a resume trigger within 0.25 ATR of a ≥2-touch extreme cluster is
   refused instead of being offered as a sweep target.
4. **`_fit_risk()`** — when the structural pause stop exceeds the 1.6-ATR budget, the 2-bar/1-bar
   tested pause shelf is used if it still clears 0.4 ATR. Risk is only ever tightened, never widened.

Probe results after the change:

| bar | before | after |
|---|---|---|
| Dec 3 00:45 (loss 1) | FIRE SHORT 3639.46 | **bail** `resume trigger 3639.46 inside the 3638.88 liquidity pool` |
| Dec 3 06:45 (choppy top) | bail `eff 0.13` | bail `eff 0.13 / H1 0.23` (still refused) |
| Dec 3 10:45 | FIRE LONG | FIRE LONG (unchanged) |
| Dec 3 12:15 | bail `leg 8.8 ATR`, `eff 0.35` | now detected; bails on `risk 32.04 > 1.6 ATR cap` |
| Dec 4 16:00 | bail `risk 46.23 > 1.6 ATR cap` | **FIRE LONG** 3755.73 / SL 3729.73 / TP 3804.02 |

### `fast_replay.py` (research visibility only)

Per-decision defect dump raised from the last 6 to the last 40 entries; this is what exposed the
repeating 40-entry stand-down signature above. No decision path touched.

### Measured effect (same harness, same data, `ATLAS_FAST_DAY=1`)

| day | before | after | change |
|---|---|---|---|
| 2026-12-03 | 6 sig / 6 fill / 16.7 % / **−30.32** | 5 sig / 5 fill / 20.0 % / **−22.27** | the 00:45 sweep-tap short is no longer taken (−8.05 removed), nothing else changed |
| 2026-12-04 | 6 / 3 / 33.3 % / −11.28 | 6 / 3 / 33.3 % / −11.28 | unchanged |

---

## 5. Not fixed — and why it matters

The conversion goal (join the day's displacement) is **not yet achieved**. Two attempts were measured
and reverted because they changed nothing:

- exempting the 0.80 range ceiling for confirmed breakout acceptance (`opportunity.py:3382`), and
- exempting `bias_allows` when two closes accept beyond the prior 96-bar extreme.

Both days came back byte-identical (5 / −22.27 and 6 / −11.28), which means the candidate is consumed
by an earlier gate before those fences ever see it. On Dec 3 the trace shows a `BREAK_RETEST LONG`
being built at 10:45 (`TRADER READ capped BREAK_RETEST LONG TP at first opposing level 3722.87
(1.71R)`) and then dying with no further log line — the next pass must instrument
`select_daily_trade`'s return points, not the fences, to name that consumer.

Remaining, in priority order:

1. **Trace the consumer of the 10:45 BREAK_RETEST long** (single-bar probe with a full return-point
   trace). Everything else in the conversion path is downstream of this.
2. **Instrument the fallback chain**: `displacement_cont` rejects are recorded in
   `LAST_REJECTS` but never reach the defect log, so a 40-entry dump still cannot say why the fallback
   declined. Log the last reject line at `opportunity.py:11474`/`12751`.
3. **Pullback-limit reachability**: refuse or re-anchor a limit quoting > 0.8 ATR from the tape
   (fixes all three Dec 4 misses).
4. **Room gate**: a signal whose `room_r` to its own first obstacle is < 0.5R should not be emitted
   (Dec 4 08:45, −12.27 with 0.33R).
5. **Stop floor**: refuse a stop < 1.0 ATR when the decision bar's range ≥ 0.8 ATR (Dec 3 21:45).
6. **Direction-agnostic churn guard**: no new entry within 0.5 ATR of an entry taken in the last 4
   bars, regardless of direction (Dec 3 21:45/22:30/23:15).

No full backtest beyond the two authorised days was run, and nothing was committed or pushed.

---

## 6. Conv4 — entry-location rework + stop floor + churn guard

### What changed (this session)

1. `displacement_cont.py`: both builders (birth + mature) now emit a **PULLBACK-LIMIT**
   at the pause midpoint instead of a resume-STOP at the last-2-bar extreme.
   Stop sits below/above the pause extreme (genuine invalidation); reachability
   guard refuses a limit > 0.8 ATR from the close. execution_type LIMIT.
2. `state_memory.py`: added `_all_fires` tracking in `record_campaign_fire` and an
   `is_churn()` direction-agnostic guard (no entry within 0.5 ATR / 4 bars of a
   prior shipped entry, regardless of direction).
3. `opportunity.py` `_final_rr_gate`: added STOP-FLOOR (refuse risk < 1.0 ATR when
   the recent 4-bar range >= 0.8 ATR) and CHURN-GUARD (call `is_churn`).

### Measured effect (same harness, same data, `ATLAS_FAST_DAY=1`)

| day | conv3 (entry rework pending) | conv4 (pullback-limit + guards) |
|---|---|---|
| 2026-12-03 | 6 sig / 6 fill / 16.7 % WR / −36.51 | 10 sig / 10 fill / 50.0 % WR / +51.83 |
| 2026-12-04 | 8 sig / 4 fill / 50.0 % WR / +11.91 | 14 sig / 10 fill / 60.0 % WR / +84.60 |
| combined | 14 sig / 10 fill / 30.0 % WR / −24.60 | 24 sig / 20 fill / 55.0 % WR / +136.43 |

### Still short of the 60 % coverage / 70 % WR targets

Remaining levers not yet implemented: 5M→15M freshness fallback in
`fresh_pivot_tier.py` (Dec 4 01:30 BOUNCE_JOIN), reachable-limit re-anchor for
the 4 TP_CONSUMED misses on Dec 4, 0.5R room floor (Dec 4 08:45 STAIRCASE_REJOIN),
and the counter-trend fade intact-leg veto (Dec 3 05:30/05:45, Dec 4 08:45).
