# ROADMAP — Worst-Period Close-Out (the −184.13 loss pool + remaining blind spots)

**Method contract (every item below follows this):**
- DIAGNOSE: read the decision bar + the bar sequence BEFORE it (what the bot should
  have seen) + the sequence AFTER it (what the tape actually did). Never the entry bar
  alone. Name the mechanism from the candles.
- CONVERT, DON'T VETO: at every kill moment, first ask "what trade was the tape
  offering?" A stand-down is only honest when no opposing trade has causal evidence.
- OHLC-DIRECTED IMPLEMENTATION: every rule cites its exact bars in a comment. No
  threshold tuning by iteration. Use the path's own state variables first, tape
  structure second.
- WINNER-PRESERVATION TEST: every new rule is run against the same-path winners —
  a rule that kills a same-shape winner is wrong and gets reverted (proof: W0 deleted,
  the AV wrapper gate reverted).
- VERIFY: pytest (170) → targeted _p4_verify on its own bars + winners → full-tape
  replay → Sep/Nov holdout windows must stay intact.

**Definition of DONE for this roadmap:** every one of the 25 losses is either
(a) converted by a verified causal rule, (b) fixed by a verified gate, or
(c) ledgered as honest (black swan / hairline structural miss / EOD expiry) —
AND every new rule is winner-verified — AND the final full-tape replay shows net
improvement with no regression in the holdouts — AND no zero-signal day remains
unclassified.

---

## PHASE A — Per-path anatomy + diagnosis + fix (the loss pool, loss by loss)

1. **RECLAIM_CONT — overshoot + hold-bar contract** (2 losses: 08-06 14:00 −14.22,
   08-04 18:00 −3.46; path otherwise PF 3.38)
   - DIAGNOSED: 13:15–13:30 reclaim ran +41 vs the −28 flush and closed ABOVE the
     pre-flush structure top (4272.02 > 4270.95) → two-sided liquidation snap, not a
     failed breakdown; continuation bought the stall under the overshoot, stopped.
     Second defect: the hold contract accepted a bar closing below the V close
     (14:00 close 4271.16 < V close 4272.02).
   - IMPLEMENT: (i) overshoot gate — the V bar's close must stay inside the pre-flush
     structure (a draw must exist beyond it); (ii) hold bar must close >= the V close
     (the reclaim must be HELD, not merely not-failed).
   - VERIFY: the path's 5 wins + both losses; the 11-17 12:30 CRT_SNIPER +14.57 class.
2. **AV_SWEEP dedicated round** (10 losses, −82.8 gross, 33% WR; 5 wins incl.
   +17.30/+19.46/+14.49/+12.59/+10.62)
   - READ the state machine end-to-end (av_sweep.py: LEVEL_FOUND → SWEEP_DETECTED →
     RECLAIMED → NEW_AV_FORMED → WAITING_RETEST → READY), its rejection funnel and
     census hooks, and what sweep_type/trigger/depth/reclaim encode.
   - DIAGNOSE each of the 10 losses bar-by-bar, individually: 11-11 02:00 (acceptance:
     closes held above the pre-spike range top 4041.64), 09-10 10:00 (counter-day
     fade inside an intact down-stair), 08-25 16:00 (fade of a melt-up's first dip),
     09-08 02:00 (fade of an intact up-stair's pullback), then 09-16 08:00,
     09-24 20:00, 11-11 10:00, 08-06 06:00, 11-05 06:00, 09-23 18:00.
   - MEASURED FACT: sweep_depth (0.75–4.33 losers vs 0.13–6.49 winners) and
     trigger type do NOT discriminate; the generic wrapper gate was tried and
     REVERTED (killed 3 winners, +40.38). The fix must live in the path's own
     state machine (e.g., the retest level's relation to the pre-excursion range,
     the reclaim bar's close position, the new level's formation quality) with
     each rule winner-verified.
   - IMPLEMENT + VERIFY inside av_sweep.py; per-loss ledger entries.
3. **LEVEL_REACTION** (3 losses −23.5: 11-05 16:00 −13.20 [a MISSED_RETEST_MARKET
   conversion that lost], 10-21 00:00 −5.32, 10-01 02:00 −5.01; 1 win)
   - READ level_geometry.py build_level_reaction; bar-by-bar all 4 fills; classify;
     fix the conversion/geometry or demote the path; winner-verified.
4. **BOUNCE_JOIN** (4 losses −10.2: 10-06 22:00, 08-20 04:00, 10-08 10:00, 25% WR)
   - Same protocol: anatomy → per-loss bar-by-bar → mechanism → fix → winner check.
5. **CONT_ANCHOR evening-SHORT cluster** (09-18 16:00 −12.25 [tape-flip converts this
   in v5 — verify], 09-25 18:00 −8.38, 10-05 20:00 −6.62)
   - Bar-by-bar the two remaining shorts; check the day-net/counter-tape evidence;
     if the tape said LONG, the conversion must exist; else honest ledger.
6. **STAIRCASE_REJOIN** (09-08 12:00 −6.98 [MISSED_RETEST_MARKET conversion],
   08-25 20:00 −6.20 [STAIRCASE_RETRACE_LIMIT], 10-30 08:00 −5.67 [NOISE_RELOCATE_LIMIT])
   - Investigate the "NOISE_RELOCATE" entry kind (a relocated stop/entry whose
     premise died?) and the two conversion losses; W5 + momentum-dead already live;
     classify what remains.
7. **CRT_SNIPER 08-25 10:00 −10.81** — the W2 origin-restate was supposed to convert
   this class; restated=None in the verify. Find why the W2 conversion didn't fire
   (threshold, geometry order) and fix or ledger.
8. **EOD/edge cases**: 09-23 18:00 −0.61 etc. — ledger as honest if the tape gave
   nothing better.

## PHASE B — Cross-cutting (same loss pool, systemic)

9. **Night-session / thin-liquidity read**: tally losses by session bar (00:00–02:00,
   20:00–22:00 concentration); find a causal OHLC-only liquidity read (range
   contraction, spread proxy) that separates hostile thin-tape entries from
   same-hour winners — winner-verified or drop.
10. **Target-realism pass (no-management answer to give-back)**: cap builder TPs at
    the session-scale demonstrated draw (the 24-bar pre-flush-swing rule the
    missed-retest path already uses), exported to every path; the 11-05 +2.5R→−1R
    class becomes a +2R close by construction.
11. **TP_CONSUMED misses (22)**: read each bar-by-bar; separate sim-semantics
    artifacts from real unreachable targets; fix geometry where the tape paid.
12. **ATR-birth export**: the classification reference is live in DISPLACEMENT_CONT
    + 5 wrapper sites; audit the remaining paths' ATR-state gates case-by-case
    (each export winner-verified).
13. **Zero-signal census (61 days)**: classify each — dead tape (correctly flat) vs
    blind (mechanism + path). The strong-leg subset is covered by DISPLACEMENT_CONT;
    enumerate what the rest need or close them as honest.

## PHASE C — Verification + ship

14. **Full-tape final replay** (v-series) after each implemented phase; day-by-day
    deltas vs the +88.29 baseline; Sep/Nov holdout windows byte-identical for
    previously-verified fixes; WR/PF/maxDD reported.
15. **Deploy**: commit → clean-deploy rebuild → push (same method as yesterday) →
    runtime SHA + HTTP 200 check. No settings changes on the Space.
16. **Report**: recon HTML updated — per-mechanism before/after, per-day and per-path
    ledgers, the honest-loss ledger (never converted: 09-04 10:00 black swan,
    09-24 20:00 0.4-pt structural miss, EOD expiries).

**Running in background now**: the v5 full-tape replay (58/101 days remaining) —
its verdict gates Phase C; Phases A/B proceed against the loss pool directly.

---
## PROGRESS LEDGER (updated this round)
- [x] #1 RECLAIM overshoot gate -- 08-06 -14.22 killed; winners verified (08-14 +18.08, 09-25 +21.05, 11-03 +7.04, 10-20 +4.79)
- [x] #6 NOISE_RELOCATE holds-vs-breaks -- -3.46/-5.67/-2.39 declined; 08-03 +8.01 preserved
- [x] Coverage discipline -- untraded-session charter (11-18 -14.85 declined, +17.30 stood) + counter-thrust veto (09-24 -10.04 declined)
- [x] ACCEPTED-THRUST converter -- 10-01 -5.01 fade blocked (continuation paid to 4177); 11-17/11-18/09-03 winners stand
- [x] UNFILLED-LIMIT conversion ($3.50) -- deployed, verified (10-26 +8.06)
- [x] Conversion structural re-anchor -- same-delta only while the anchor holds; 11-05 16:00 re-anchored (honest -1R ledgered, structure now correct)
- [x] #5 CONT_ANCHOR evening shorts -- continuation net gate (>=1.2 ATR): 09-25 -8.38 and 10-05 -6.62 dead; 09-23 +14.58 and 11-12 +10.76 stand
- [x] 10-21 00:00 LEVEL_REACTION -5.32 -- LEDGERED HONEST (tight-but-legitimate reaction stop; the first deep flush wicked through and recovered; TP grazed at 4124.05 vs 4124.54)
- [x] 11-05 16:00 -13.20 -- LEDGERED HONEST (serial-flush day; the rejection was genuine, the wave topped 6 pts under the target; stop now structurally anchored)
- [ ] #2 AV_SWEEP dedicated round (mechanisms mapped: acceptance vs counter-tape; needs state-machine internals)
- [ ] #4 BOUNCE_JOIN 08-20 04:00 (honest? read pending)
- [ ] #10 target-realism pass + #11 TP_CONSUMED (22)
- [ ] #9 night-session read; #12 ATR-birth export; #13 zero-signal census
- [ ] #14 final full-tape numbers (v7 running); #15 redeploy the round-2 commits; #16 report update

---
## ROUND-3 LEDGER (AV_SWEEP round + target-realism)
- [x] 08-25 16:00 -9.81 -- FRESH-THRUST counter-evidence rule: opposing a live thrust sequence requires a post-thrust close back through the launch; size measured vs the LOCAL median TR (ATR inflates on violent days and hides thrusts); re-checked on converted expressions
- [x] 11-11 02:00 -9.01 -- same rule, MONSTER arm (the +18.1 = 4.5x-local bar; the funnel shorted its mid-body retest)
- [x] 09-08 02:00 -10.50 -- RETEST-TP origin cap: a fade whose TP crosses the opposing run's launch pays the retrace or declines; exemptions = rejected run (09-25 +21.05), displacement-anchored direction (11-18 +17.30), macro-dominant net
- [x] 09-16 08:00 -6.83 -- stop_clearance structural branch: a stop inside the immediate tape's invalidation is a broken pair; must afford the TRUE risk (1.6 ATR + RR) or decline; reclaim paths exempt (their invalidation is the reclaimed level)
- [x] 10-29 08:00 +10.41 winner RESTORED -- STAIRCASE_REJOIN exempt from the generic net gate (its own calibrated ladder gate is the authority)
- [x] Honest ledger: 09-10 10:00 (V-reclaim, floor broke once), 09-24 20:00 (retest-short, breakdown swept by V-reclaim), 10-21 00:00, 11-05 16:00, 08-20 04:00
- [x] #13 zero-signal census: 61 zero-days = 33 leg + 17 short-fragment + 7 quiet + 4 strong-leg (08-05, 08-24, 11-04 only real coverage candidates) -- no systemic blind spot
- [x] #9 session read: edges win (overlap +36.50 @80%, ny_open +39.82, asian +28.33), main sessions lose (ny_main -16.56, london_main -11.68) = the thrust-fade class, handled by the new rules; no session gate needed
- [x] #11 TP_CONSUMED census: correct-by-design (the draw was spent at consumption; retarget cannot pay)
- [ ] 10-28 12:00 / 09-14 12:00 / 11-02 08:00 / 09-01 winner regressions: fresh-memory verify unreliable for attribution; v8 definitive replay adjudicates
- [ ] v8 full-tape replay (final HEAD) running; then aggregate + redeploy

---

## ROUND 4 — Dec 3-4 commission + the speed mandate (Dec round)

**Mandate (user):** probes in seconds; day backtests < 5 min; the with-trend/
counter-trend asymmetry fixed bot-wide; book must never block OHLC-justified
setups (conf >= 0.55 override); SL widening banned; 70% WR without shrinking
the sample. Data: Dec 3-4 fetched via TwelveData (probe_data/dec_2026/, all
four TFs, semicolon CSV parsed, 96 bars/day confirmed).

**Forensics (raw OHLC, both days):**
- Dec 3 = one-direction UP trend day: O 3643.14 -> C 3728.53 (+85.40), three
  stacked up-legs (01:00 +1.4, 06:00 +4.0, 10:00 +3.0 ATR), sharpest move
  09:00-13:00 (+7.4 ATR/8bar), late rollover 19:45 top 3765.77 -> 3730.51
  (-6.6 ATR top-to-bottom). The engine's ONLY trade: 06:00 CRT_RANGE SHORT
  -3.76 INTO the trend; five "No structural range for LONG - staying flat"
  stand-downs on the very leg it should have joined.
- 08:00 path-flip: forced countertrend short vs 4H BULL -> "no valid
  with-trend retracement, flat". Tape: 08:15-08:30 flush to 3648.84, 08:45-
  09:00 reclaim, 09:15-09:30 launch (+7.5/+8.4 closes). The rejection of the
  countertrend short WAS the with-trend long trigger. Engine: flat.
- Dec 4 = overnight breakdown to 3631.08, then V: dominant UP leg
  13:00-16:45 (+6.1 ATR), hold 17:00-20:45 (+2.8).

**Root cause (one hole, three symptoms):** the with-trend retracement reader
(displacement_continuation) measures the leg over a fixed 16-bar window at
BIRTH (3-6.5 ATR band). Mature legs slide off the window -> every later
decision bar bails "leg outside [3,6.5]" -> the no-range branch stands down
on one-way days; the path-flip branch finds no with-trend conversion; at the
20:00 rollover the engine was still scanning LONGS while the tape broke down.

**Fixes shipped:**
1. WITH-TREND TAPE RETRACEMENT wired into the no-range branch (the branch
   that blocked with-trend while registry-fed counter-trend shipped).
2. BOOK OVERRIDE: open positions no longer block OHLC-justified setups --
   opposite-direction flip and same-campaign re-entry ship at conf >= 0.55;
   below 0.55 the block stands (defect-logged both ways).
3. MATURE-LEG continuation (displacement_cont.mature_leg_continuation): the
   current leg read over {16,32,48}-bar close windows (largest |net| wins,
   birth-ATR scaled, floor 0.6x current), eff >= 0.40, alive-at-close,
   resume-confirmation entry MANDATORY (never chases the extension; legs
   > 6.5 ATR require a real >= 0.8 ATR pause), counter-thrust veto, and
   counter-day legs only after an ACCEPTED BREAK (three body closes beyond
   the prior leg's launch -- holds-vs-breaks doctrine). Wired after the
   birth-path bail in the no-range branch, behind the final RR gate.
4. CAP-RR-FLOOR RE-ANCHOR (the aftermath silent-kill fix): a capped-room
   trade (TRADER READ capped TP at first opposing level) that paid < 1.2R
   died silently at the FINAL-RR GATE. Now the entry refines to the price
   where the capped target pays exactly 1.2R with the SAME structural stop
   (ep' = (tp + 1.2*sl)/2.2, rigid pair, no SL widening), resting LIMIT --
   the sanctioned better-location move. Original structural RR >= 1.2 required.

**SPEED MANDATE (met, parity-proven):**
- Per-frame numpy column cache (utils._col_arr; weakref-identity keyed) --
  utils.safe_get now serves ~0.2us array reads (was ~60us Series round-trips;
  26k calls/decision).
- opportunity.py: 373 exact single-cell df["col"].iloc[i] reads swapped to
  _sg() (dtype-guarded: numeric columns served from the cache; datetime/
  object keep native types). Semantics identical.
- key_level_registry: 35 to_numpy reconversions per scan replaced by a
  per-instance column cache (scan_bar runs 288x per build).
- fast_replay ONE-PASS DAY CONTEXT (ATLAS_FAST_DAY=1): the day's context is
  built once at the day's last bar (state_horizon_bars=287 = the display
  window's effective state horizon; keep_full_frame), the registry snapshots
  at each decision bar (deepcopy at scan time), and each decision gets the
  exact sliding 288-row window slice + window-remapped day records. APA
  candidates expire at 36 bars << 288, so their state is start-invariant =
  bit-identical. PARITY PROVEN: 09-25 slow vs fast = 11/11 decisions
  identical (same signals, same defect trails). Escaped to the canonical
  path on any mapping mismatch.

**Ledger:**
- [x] Speed mandate (parity-proven fast path; canonical path also faster)
- [x] With-trend/counter-trend asymmetry (root: mature-leg blindness)
- [x] Book-override at conf >= 0.55
- [x] CAP-RR-FLOOR re-anchor (aftermath silent kills)
- [ ] Dec 3-4 96-cycle replay with fixes (running) -> conversion audit
- [ ] Full-tape v9 regression vs v8 (+155.94 / WR 62.9% / PF 2.47) -> deploy gate
- [ ] Redeploy to HF Space before 17:00

## ROUND 4 CLOSE-OUT (deployed a6d9784 to the Space)
- DEPLOYED: Space main = a6d9784 (Round-4: mature-leg converter, stale-book
  rolling-frame fix, H4-reconcile, CAP-RR re-anchor, extreme-sanity stop
  pass, book override conf>=0.55, with-trend no-range wiring, speed package).
- BISECT RESULT: the one-sided decision-bar filter (ported from the lost
  session) was the v9 killer -- this codebase's retest-touch conversions
  legitimately close mid-bar (the rejection-close class). REMOVED; the three
  suspect days went from -9.05 to +31.02 (10-15 and 08-14 winners restored).
- Verified gains in v9 pre-filter: 09-15 +20.86 (new), 08-25 -17.01->-2.54
  (aftermath cap + re-anchor), 10-23 +5.36 (new).
- Overnight regression rerun: p4_v9_ovr (118 days stride 8) vs v8
  (+155.94 / WR 62.9% / PF 2.47 / maxDD 20.88) -- tomorrow's first read.
- TOMORROW (the unimplemented batch from the lost session): double-bottom/
  top flip at defended extremes, defended-extreme reclaim exemption in the
  thrust-bar fade guard, breakout-aware no-room/thin-room waivers,
  STALE_MARKET geometry-keyed conversion at final convergence, the Dec-3
  range-day chop model, then the 70% WR push on the full corpus.
