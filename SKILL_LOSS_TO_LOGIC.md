# Loss-to-Logic — installed operating protocol

Source: `SKILL2.md` (Loss-to-Logic, trader-grade loss autopsy and signal-logic
refinement). This file is the operative extract used for audits in this repo.
It governs *how* a loss is diagnosed and *whether* a change is allowed to ship.

## System context (fixed)

- Market: XAU/USD spot gold. Timeframes: H4, H1, M15, M5 only. OHLC only.
- Decision clock: every 15 minutes, at the **M15 close**. Closed bars only — no
  in-progress M15 or M5 bar, no bar that closes after the decision timestamp.
- Output per signal: direction, order type (market / limit / stop), entry or
  zone, invalidation, target(s), `valid_until`, `cancel_if`, confidence.
- Order type is part of the decision, not formatting. Stop-entry ≠ protective
  stop: every signal carries both.

## Prime directive

- **Refine, do not remove.** A losing setup is not a bad setup; a bad decision
  inside a valid setup is the target.
- **Fix the class, not the case.** One loss is an anecdote; a cohort is evidence.
- **Diagnose the decision, not the outcome.** A good decision can lose; a bad
  decision can win.
- **No hindsight.** Only what was knowable at the M15 close.
- **Smallest sufficient change.** Recalibrate → order expression → confirmation
  → location → geometry → confidence → variants → conditional no-signal →
  retire. In that order.
- **Prove it out of sample, or leave it on the watchlist.**
- The same opportunity must carry a **smarter read** next time, not disappear.
- The bot should become more precise, not more timid.

## Laws

1. Reconstruct the information set at signal time. No repainting, no future bars.
2. One loss is a hypothesis, not a rule.
3. A rule must be explainable in market language before it is code.
4. No rule may reference the outcome path or any future data.
5. Prefer modulation over prohibition; prefer trigger refinement over setup removal.
6. Fix the class, not the case.
7. Change one thing at a time.
8. Every change needs a baseline and a held-out test.
9. Never evaluate on the data used to discover the rule.
10. Complexity must pay rent.
11. Do not trade expectancy for win rate, or trade count for vanity metrics.
12. A loss inside the expected distribution is not a bug.
13. Weak evidence → watchlist hypothesis, not shipped code.
14. Preserve known-good behaviour; regression-test winners.
15. Record every decision and every logic change. Undocumented = forbidden.
16. OHLC is the only input. Every feature must be computable from the bars.
17. The order type is part of the decision.
18. Respect the 15-minute clock.
19. If you cannot state what would falsify the change, you are not done.
20. The market is not obliged to reward a correct narrative.

## Two tracks

- **Track A — case autopsy (n = 1):** causal chain, candidate separators,
  counterfactuals, a testable hypothesis. Track A never authorises code.
- **Track B — cohort study (n ≥ threshold):** cohort defined ex ante, evidence
  for and against the separator, out-of-sample result, ship / watchlist /
  reject. Only Track B authorises a change.

## Workflow

0. **Review set and baseline.** Include all losses in the period/setup/regime,
   plus the winners (the control group). Baseline by setup, H4 regime, session,
   direction, location and order type. State the question precisely.
1. **Freeze the clock.** Cut at the M15 close. List every input the bot had.
   Quote the exact entry condition and order type from the code. Write the
   bot's thesis in trader language. Define the expectation yardstick *before*
   judging the path.
2. **Read the market across timeframes.** H4 regime/bias/location → H1
   structure/levels/liquidity → M15 confirmation/trigger/location/order type →
   M5 displacement vs extension. Then session, liquidity, path and payoff.
3. **Causal chain.** 5 Whys until a *decision-logic* flaw, not a market
   outcome. Find the **informative candle**. Classify: variance / geometry /
   context / trigger / conflict / order type / data. Find the earliest
   **ex-ante separator**, or say "none".
3.5. **Cluster into failure families** by archetype + market condition (never by
   date or trade id). One change per family per iteration.
4. **Counterfactuals.** Picture the correct trade first. Produce ≥ 3 including
   one that keeps the trade. Vary order type, trigger, location, geometry,
   context, confidence, opposite side, no-trade.
5. **Refinement ladder.** Choose the lowest level that fixes the class.
6. **Generalise and test.** Cohort ex ante; count the sample; losses vs winners;
   stability by time/regime/session/volatility; walk forward; hold out; parameter
   sensitivity; order-type comparison; winner tax; loss migration; stress;
   falsify.
7. **Implement.** Smallest change in the decision path. Context as features and
   scores, not hardcoded exceptions. Old logic behind a flag for A/B. Tests for
   the new condition, emitted order type, validity/cancel and boundaries, plus
   regression tests for known-good setups.
8. **Document and monitor.** Learning ledger, kill criteria, revisit window,
   rollback.

## Anti-overfitting red flags

Rule mentions a date/time/price/trade id · only works after tuning the
threshold until the loss disappears · blocks a large share of trades ·
improvement is in-sample only · requires many stacked conditions · references
future data · win rate rises but expectancy falls · collapses when a parameter
moves slightly · no mechanism · same data used to discover and validate · one
trade drives the improvement · the opposite rule also looks good · cannot be
explained in one sentence.

## Counters

Pre-register the hypothesis · hold out data · purged/embargoed CV · effect size ·
block bootstrap · correct for multiple testing · permutation test · placebo rule ·
**order-type placebo** · reverse test · remove the best trade · parameter
plateaus · regime/session/volatility splits · ±20% perturbation · complexity
budget · degrees-of-freedom budget (≤ 1 tunable continuous parameter per change) ·
demand a mechanism · **test the winner tax** · count the twins · check loss
migration · ask what would falsify it · suspicion test · clean attribution.

## Acceptance gates (set before testing)

- OOS expectancy improves, with an interval excluding zero.
- Winner degradation ≤ 20–25% of gross edge.
- Winning twins preserved.
- Trade count ≥ 70% of baseline unless retirement is justified.
- Max drawdown not worse by > 10% relative.
- Improvement appears in ≥ 2 of 3 time folds and ≥ 2 of 3 regime buckets.
- No single trade > 25% of the improvement.
- Parameter plateau keeps ≥ 70% of the effect within ±20%.
- Survives ±20% structural perturbation and an alternate session split.
- OHLC-only, no in-progress bars, order type justified, tests pass, clean
  attribution against a baseline with no simultaneous logic changes, rollback
  plan exists.

## Required change statement (Decision Delta)

> **When** [ex-ante condition], **instead of** [old decision], **do** [new
> decision], **because** [market mechanism], **and expect** [measurable effect],
> **tested on** [cohort and out-of-sample period].

## Learning ledger

| ID | Date | Setup | Order type | Cohort / family | Hypothesis | Change | Ladder | Evidence | OOS | Status | Revisit |
|---|---|---|---|---|---|---|---|---|---|---|---|

Also keep a **ledger of restraint**: what was deliberately *not* changed, and
why (variance, weak cohort, failed OOS, valid process kept).

## Definition of done

Decision reconstructed without hindsight · only closed bars · exact condition
and order type quoted from code · expectation defined before judging · loss
classified · causal chain reaches a logic flaw · informative candle identified
or "none" · separator identified or "none" · cohort defined ex ante with size ·
winning twins identified and the twins test run · ≥ 3 counterfactuals · order
type evaluated with validity and cancellation · lowest sufficient ladder level ·
mechanism in market language · OHLC only · code change with logging and tests ·
old vs new on identical data · OOS reported · winner tax measured · loss
migration checked · parameter/session/perturbation stability · DoF budget ·
suspicion test clean · ledger and restraint updated · rollback plan · residual
risk documented.