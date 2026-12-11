# Level-map logic: what the bot measured, what it missed

Research only. No trading code changed. Source: 15M XAU/USD, 2026-09-01..04, 09-07, 11-16..20. Data: `probe_out/research_audit/level_map.json`; generator: `research_level_map.py`.

## 1. What was traced

For every one of the 30 production signals in the tested days:

| Category | n | Anchor used |
|---|---:|---|
| Stop, then original TP | 7 | deepest adverse extreme after the stop, before the TP |
| Winner that took heat | 7 | worst adverse extreme before the TP/exit |
| Limit never filled, TP hit | 9 | closest approach to the limit before the TP |
| Loss, no post-SL TP | 4 | worst adverse extreme before the loss exit |
| Expired after fill | 3 | exact MFE bar (entry +/- max favourable excursion) |
| Clean/mixed/choppy legs | 118 | start pivot, first pullback, end pivot |

At each anchor the trace reads, **only from bars to the left**: OCL zones and their state (fresh, touched, used, swept), prior swing highs/lows, equal highs/lows, Asia/London/NY extremes, prior-day H/L, 3-bar FVG, 1H/4H pivots, round numbers, and whether the anchor swept or closed through the level.

## 2. The hard numbers

### Losses

- **10 of 11 losses had the stop on the near side of the level** (`sl_beyond_anchor = False`): price had to trade **through the stop** to reach the level where it reversed. Average stop-to-reversal distance: **USD 5.27**.
- Only one loss (2026-09-02 `STAIRCASE_REJOIN`) had the stop just beyond the reversal extreme, by **USD 0.17**. It was still tagged.
- **4 of 11 losses had the stop inside or within 0.10 ATR of an OCL zone** (one sat 0.11 above the far edge).
- 7 of 11 later reached the original TP after being stopped. The reversal was not random: 9/11 were multi-level confluences; OCL appeared in 7, FVG in 9, swing in 3, HTF in 5.

### Unfilled

- **9 of 9 unfilled-with-TP limits were quoted behind the price, with the stop far beyond the anchor** (average stop distance USD 15.02; range USD 9.5-26.8).
- The closest approach stopped at a known level in every case: OCL 5, FVG 6, round 6, swing 3.
- The nearest miss was **USD 1.15** (2026-11-20 `CRT_SNIPER`): limit 3570.00, price low 3568.85, supply OCL 3569.00-3570.40. The limit was at the **far/top edge**, one tick from the near edge.
- Other near misses: 2026-09-01 `CONTINUATION_ANCHOR` USD 2.45 (fresh OCL 4342.25-4342.62); 2026-09-01 `AV_SWEEP` USD 2.53; 2026-09-02 `BOUNCE_JOIN` USD 3.39.
- 5 of 9 went to TP almost directly after the closest approach (retrace <= 25% of the anchor-to-TP distance). Waiting for a deeper quote was not necessary.

### Winners that took heat

- All 7 winners had the stop beyond the heat extreme, which is why they survived. But 3 took **61-80%** of risk, 1 took **42.4%**, and 3 took **<16%** (15.4%, 13.4%, 4.3%).
- The heat extremes were the same kinds of levels as the losing reversals: prior swing high/low, used OCL, FVG, session extreme. Example: 2026-09-01 prior high 4374.84 was a **winner heat extreme** for `CRT_SNIPER` (4373.93) and the **stop-then-TP reversal** for `STAIRCASE_REJOIN` (4374.84). The level did not change; the stop placement did.

### Clean vs choppy movement

118 swings >= USD 10 / >= 2 bars: 65 clean, 12 mixed, 41 choppy.

| Start feature | Clean (65) | Choppy (41) |
|---|---:|---:|
| OCL at start | 29 (45%) | 19 (46%) |
| FVG at start | 35 (54%) | 24 (59%) |
| Swing at start | 28 (43%) | 21 (51%) |
| Session extreme | 21 (32%) | 21 (51%) |
| HTF level | 20 (31%) | 12 (29%) |
| **Sweep at start** | **7 (11%)** | **15 (37%)** |
| No structure | 5 (8%) | 1 (2%) |
| Average confluence count | 2.17 | **2.73** |

**More levels did not mean a cleaner move.** Choppy starts had *more* confluence on average because exhausted moves cluster levels. The distinguishing feature was **acceptance**: clean moves left displacement and an FVG after the level; choppy moves swept the level and closed back inside it.

Clean continuation (first 0.3-ATR pullback): 30/65 had a fresh OCL/FVG confluence, 6 an imbalance, 4 a swing, 4 a round number. A clean move is normally **start -> displacement -> first pullback into a fresh zone -> continuation -> opposing HTF/session/round/FVG reversal**. A choppy move is normally **sweep -> failed acceptance -> overlap -> another sweep**; it is not a smaller version of the clean move.

## 3. Five laws the trace supports

1. **A level is a zone with two edges.** The near edge is where price first arrives; the far edge plus 0.15-0.25 ATR is the invalidation. The near edge is the entry, the far edge is the stop, never the reverse.
2. **The stop belongs beyond the far edge or beyond the sweep extreme, whichever is farther.** In this sample the bot repeatedly put the stop *before* the level it expected to hold, so the sweep tagged the stop and then reversed.
3. **A limit belongs at the near edge of the level that actually holds**, not at the far edge, not at a deeper arbitrary retrace, and not at a used OCL that price has already left behind. Quote a few pips **closer to the current price**, never farther.
4. **Freshness and acceptance outrank confluence count.** A fresh OCL with a rejection wick and a close back is stronger than five stale levels. A sweep that closes back inside is a trap; a displacement that closes through and leaves an FVG is acceptance.
5. **Entry and stop are one geometry.** If entry moves USD X toward the level, the stop moves USD X with it; risk is unchanged. If the structural stop needs more than the allowed risk, reduce size or skip. Do **not** widen the stop, do **not** convert the limit to market, do **not** add a buffer to "make it fit".

## 4. What this means for the bot

The failure is not "stops too tight" and not "limits need to be market orders". The failure is that the bot knows the level, then places its orders **on the wrong side of it**:

- entry is quoted behind the level, so the level is reached without a fill;
- stop is quoted in front of the level, so the sweep takes the stop before the reversal;
- when the stop is just beyond the level, it is often only 0.17-0.30 beyond, inside the noise of the same zone.

The fix is a **level-reactive geometry**, path by path: entry at near edge, stop beyond far edge/sweep extreme, fixed risk, TP at the next opposing fresh level. This is compatible with the user's constraints: no widening, no market conversion, no buffer mentality.

## 5. Path files

- [CONTINUATION_ANCHOR](CONTINUATION_ANCHOR.md)
- [STAIRCASE_REJOIN](STAIRCASE_REJOIN.md)
- [CRT_SNIPER](CRT_SNIPER.md)
- [BOUNCE_JOIN](BOUNCE_JOIN.md)
- [RECLAIM_CONT](RECLAIM_CONT.md)
- [AV_SWEEP](AV_SWEEP.md)
- [SWING_ZONE](SWING_ZONE.md)
- [RANGE_FLOOR_RETEST](RANGE_FLOOR_RETEST.md)
- [CRT_RANGE](CRT_RANGE.md)
- [MOVE_START_CONTINUATION_REVERSAL](MOVE_START_CONTINUATION_REVERSAL.md)

## 5b. Report and visual

- [level_map_report.md](../../probe_out/research_audit/level_map_report.md) - exact tables, event-by-event anchors, flaw list.
- [level_map_visual.html](../../probe_out/research_audit/level_map_visual.html) - six annotated 15M panels (stops, heat, unfilled, same-level proof).
- [level_map_visual.png](../../probe_out/research_audit/level_map_visual.png) - static screenshot of the same visual.

## 6. Measurement caveats

- The sample is 10 days, 30 signals, 18 fills. It is not the full Sep-Nov quarter. Counts are signal-level, not a sequential account; overlapping signals distort path PnL and drawdown.
- The 118 legs use pivot confirmation (3 bars each side) and are labelled clean/mixed/choppy by efficiency, counter-bar ratio and overlap. The label is descriptive, not causal.
- Confluence is counted with strict distance bands (OCL 0.35 ATR, swing 0.28, FVG 0.25, HTF 0.40, session 0.40, prior day 0.50, round 0.12). It is not a probability.
- 2026-09-07 `WINDOW_EXPIRED` events cross the replay day boundary; the trace caps them at the signal day's last 15M bar and anchors the exact MFE, not a later bar.
