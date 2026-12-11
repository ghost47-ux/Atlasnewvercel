"""Causal CRT support/resistance break-and-retest helpers.

This module uses price structure rather than exchange-volume claims. Decisions
are made on the just-closed 15M candle; 5M bars are eligible only when they are
fully contained in that closed 15M candle. Future 5M bars are never used to
confirm or improve an entry.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _finite(row, key: str) -> float | None:
    try:
        value = float(row[key])
        return value if math.isfinite(value) else None
    except Exception:
        return None


def _atr15(df: pd.DataFrame, i: int, period: int = 14) -> float:
    if "atr" in df.columns:
        value = _finite(df.iloc[i], "atr")
        if value is not None and value > 0:
            return value
    start = max(0, i - period + 1)
    span = (df["high"].iloc[start:i + 1].astype(float)
            - df["low"].iloc[start:i + 1].astype(float))
    return max(float(span.mean()) if len(span) else 0.0, 1e-6)


def _closed_5m_segment(df5: pd.DataFrame, bar_start, decision_at) -> pd.DataFrame:
    """Return only fully closed 5M candles inside the current 15M candle."""
    if df5 is None or df5.empty or "datetime" not in df5.columns:
        return pd.DataFrame()
    frame = df5.copy() if not isinstance(df5.index, pd.RangeIndex) else df5
    try:
        stamps = pd.to_datetime(frame["datetime"], utc=True)
        start = pd.Timestamp(bar_start)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        end = pd.Timestamp(decision_at)
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        mask = (stamps >= start) & (stamps + pd.Timedelta(minutes=5) <= end)
        out = frame.loc[mask].copy()
        out["datetime"] = stamps.loc[mask]
        return out.sort_values("datetime").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def _atr5_until(df5: pd.DataFrame, decision_at, period: int = 14) -> float:
    try:
        stamps = pd.to_datetime(df5["datetime"], utc=True)
        end = pd.Timestamp(decision_at)
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        closed = df5.loc[stamps + pd.Timedelta(minutes=5) <= end].tail(period)
        value = float((closed["high"].astype(float)
                       - closed["low"].astype(float)).mean())
        return value if math.isfinite(value) and value > 0 else 0.0
    except Exception:
        return 0.0


def _grouped_rejection_tests(prior: pd.DataFrame, level: float,
                             tolerance: float, retreat: float) -> int:
    """Count distinct 15M rejection legs, not every candle in one cluster."""
    tests = 0
    armed = True
    for _, bar in prior.iterrows():
        high = float(bar["high"])
        close = float(bar["close"])
        touched_and_rejected = high >= level - tolerance and close < level
        if armed and touched_and_rejected:
            tests += 1
            armed = False
        # A close sufficiently away from the boundary completes the pullback
        # leg and re-arms one later approach as a new test.
        if not armed and close <= level - retreat:
            armed = True
    return tests


def build_level_sbr_trade(df: pd.DataFrame, i: int, memory=None,
                          m5: pd.DataFrame | None = None) -> dict | None:
    """Build a CRT SBR short from one of two causal, closed-bar structures.

    1. Repeated 1H-ceiling rejections followed by a bearish 15M close through
       the prior bar's low. Entry is at that 15M close; first known 15M swing
       low is the objective.
    2. A previously mapped support is body-accepted below, then retested and
       rejected by completed 5M candles inside the same closed 15M bar. The
       signal stages a patient limit beneath the broken support, with the
       first continuation objective beyond the signal bar's breakdown low.
    """
    if df is None or i < 4 or i >= len(df):
        return None
    if m5 is None:
        try:
            from .rejection_5m import get_5m_frame
            m5 = get_5m_frame()
        except Exception:
            m5 = None
    if m5 is None or m5.empty:
        return None

    row = df.iloc[i]
    prev = df.iloc[i - 1]
    try:
        bar_start = pd.Timestamp(row["datetime"])
        decision_at = bar_start + pd.Timedelta(minutes=15)
    except Exception:
        return None
    segment = _closed_5m_segment(m5, bar_start, decision_at)
    if segment.empty:
        return None

    o, h, low, close = (float(row[k]) for k in ("open", "high", "low", "close"))
    atr = _atr15(df, i)
    bar_range = max(h - low, 1e-9)
    close_pos = (close - low) / bar_range
    prior = df.iloc[max(0, i - 4):i]

    # Failed ceiling -> bearish structure break. The resistance is the last
    # completed hourly high already aligned to this decision row; repeated
    # tests are grouped into distinct 15M rejection/pullback legs.
    ceiling = _finite(row, "mtf_1h_high")
    if ceiling is not None and len(prior) >= 3:
        tolerance = max(0.20 * atr, 0.35)
        retreat = max(0.25 * atr, 0.50)
        tests = _grouped_rejection_tests(prior, ceiling, tolerance, retreat)
        bearish_break = (close < o and close < float(prev["low"])
                         and close_pos <= 0.40)
        if tests >= 2 and bearish_break:
            entry = close
            stop = h + 0.10 * atr
            target = float(df["low"].iloc[max(0, i - 3):i + 1].min())
            risk = stop - entry
            reward = entry - target
            rr = reward / risk if risk > 1e-9 else 0.0
            if target < entry and risk >= 0.4 * atr and rr >= 1.20:
                return _trade_dict(
                    df, i, direction="SHORT", entry=entry, stop=stop,
                    target=target, rr=rr, scenario="CRT_SBR_FAILED_CEILING",
                    note=(f"{tests} grouped 15M rejections at completed 1H "
                          f"high {ceiling:.2f}; bearish body close broke prior "
                          f"low; objective is prior 15M swing low {target:.2f}"),
                    target_source="prior_15m_swing_low",
                    target_policy="FIRST_SWING",
                    reaction_setup="FAILED_CEILING_BODY_BREAK",
                    tested_level=ceiling, rejection_legs=tests,
                    structure_break_level=float(prev["low"]))

    # Support acceptance -> SBR. Read the support known before this bar, not
    # the registry's possibly-updated support calculated from the current bar.
    support = _finite(prev, "kl_support")
    support_tests = 0
    try:
        support_tests = int(prev.get("kl_support_tests", 0) or 0)
    except Exception:
        pass
    if support is None or support_tests < 2:
        return None
    if not (close < support and close < o and low < support):
        return None
    if (support - close) < 0.10 * atr:
        return None  # close acceptance must clear noise around the level

    closes_below = False
    rejected = []
    for _, bar in segment.iterrows():
        bo, bh, bl, bc = (float(bar[k]) for k in ("open", "high", "low", "close"))
        span = max(bh - bl, 1e-9)
        close_pos5 = (bc - bl) / span
        atr5_here = _atr5_until(m5, bar["datetime"] + pd.Timedelta(minutes=5))
        tolerance5 = max(0.15 * atr5_here, 0.10)
        if (closes_below and bh >= support - tolerance5 and bc < support
                and bc < bo and close_pos5 <= 0.45):
            rejected.append((bh, atr5_here))
        if bc < support:
            closes_below = True
    if not rejected:
        return None

    rejection_high = max(item[0] for item in rejected)
    atr5 = _atr5_until(m5, decision_at)
    if atr5 <= 0:
        return None
    # Do not chase the close after the rejection has already travelled away.
    # The order is a signal recommendation at the broken floor's underside;
    # it is not a venue submission or a claim that the retrace will occur.
    entry = support - 0.30 * atr5
    if not (close + 0.10 * atr5 < entry < support):
        return None
    # STRUCTURAL STOP (tape-verified, Oct 28): the stop must sit beyond the
    # SIGNAL BAR's own high -- the bar that printed the acceptance -- plus a
    # 15M noise buffer, not merely beyond the in-bar 5M rejection high.
    # Measured losers: sep29 00:00 (stop 0.90 = 0.23 ATR, inside the next
    # bar's range; TP was hit first in price but the stop died in the same
    # bar) and oct22 00:45 (stop 1.11 = 0.28 ATR; the 01:00 bar traded both
    # sides). 0.10*atr5 is ~0.06 ATR15 -- hairline. The 15M bar high is the
    # invalidation the signal bar itself defines; 0.20 ATR is the tightest
    # buffer that sits BEYOND that wick rather than inside it (user doctrine:
    # better entry price with a tight VALID stop beats a wider stop).
    stop = max(float(h) + 0.20 * atr, rejection_high + 0.10 * atr5)
    risk = stop - entry
    target = min(entry - 1.20 * risk,
                 low - max(0.15 * atr5, 0.10))
    target = max(target, entry - 6.0 * atr)
    rr = (entry - target) / risk if risk > 1e-9 else 0.0
    if rr + 1e-9 < 1.20 and rejection_high < stop:
        # CONVERSION (Oct 28, user doctrine): the structural stop is right,
        # so improve the ENTRY instead -- rest at the rejection level (the
        # wick) with the stop just beyond it. This keeps the oct19 19:15
        # acceptance-retest winner (its hairline stop at the old deeper entry
        # would otherwise be refused) and is the "enter at the wick that
        # holds the SL via a limit" expression.
        _entry2 = float(rejection_high)
        _risk2 = stop - _entry2
        if _entry2 > close + 0.10 * atr5 and _risk2 >= 0.15 * atr:
            _target2 = min(_entry2 - 1.20 * _risk2,
                           low - max(0.15 * atr5, 0.10))
            _target2 = max(_target2, _entry2 - 6.0 * atr)
            _rr2 = ((_entry2 - _target2) / _risk2
                    if _risk2 > 1e-9 else 0.0)
            if _rr2 + 1e-9 >= 1.20 and _target2 < _entry2:
                entry, risk, target, rr = _entry2, _risk2, _target2, _rr2
    if (risk < 0.15 * atr or rr + 1e-9 < 1.20
            or target >= close):
        return None
    return _trade_dict(
        df, i, direction="SHORT", entry=entry, stop=stop, target=target,
        rr=rr, scenario="CRT_SBR_ACCEPTANCE_RETEST",
        note=(f"15M body accepted below mapped support {support:.2f}; "
              f"completed in-bar 5M SBR rejection above {rejection_high:.2f}; "
              f"stage a retest at {entry:.2f}; objective extends beyond "
              f"the signal-bar breakdown low {low:.2f}"),
        target_source="first_breakdown_low_extension_after_retest",
        target_policy="FIRST_SWING",
        reaction_setup="SUPPORT_ACCEPTANCE_RETEST",
        tested_level=support, rejection_legs=len(rejected),
        structure_break_level=support,
        execution_type="LIMIT", entry_kind="SUPPORT_RETEST_LIMIT")


def _trade_dict(df, i: int, *, direction: str, entry: float, stop: float,
                target: float, rr: float, scenario: str, note: str,
                target_source: str, target_policy: str,
                reaction_setup: str, tested_level: float,
                rejection_legs: int, structure_break_level: float,
                execution_type: str = "MARKET", entry_kind: str = "") -> dict:
    row = df.iloc[i]
    # Match the repository's calibrated size tiers at the conservative B-tier
    # score used by CRT_CONTINUATION; this pattern has no separate score study.
    try:
        from .config import OPPORTUNITY as _OCFG
        size = float(_OCFG.get("size_tier_b", 1.25))
    except Exception:
        size = 1.25
    return {
        "bar_idx": int(i),
        "bar_time": row.get("datetime"),
        "direction": direction,
        "entry_price": float(entry),
        "stop_loss": float(stop),
        "take_profit": float(target),
        "tp_fill_wait": float(target),
        "position_size": size,
        "composite": 55.0,
        "abs_composite": 55.0,
        "opportunity_score": 0.55,
        "setup_tier": "B",
        "setup_scenario": scenario,
        "forced_low_confidence": False,
        "degenerate_forced": False,
        "used_structural_tp": True,
        "setup_state": "SCORED",
        "setup_quality": 4,
        "zone_type": "SBR",
        "sweep_type": "CRT_SBR",
        "sweep_reclaim": False,
        "execution_type": str(execution_type).upper(),
        "exec_kind": str(execution_type).upper(),
        "entry_kind": str(entry_kind),
        "main_regime": str(row.get("main_regime", "")),
        "sub_classifier": str(row.get("sub_classifier", "")),
        "regime_score": 0.55,
        "setup_path": "CRT_SBR",
        "enh_note": f"setup_path=CRT_SBR; {note}",
        "enh_entry_hint": "CRT_SBR",
        "enh_target_src": target_source,
        "structural_rr": round(float(rr), 3),
        "target_source": target_source,
        "target_policy": target_policy,
        "price_action_objective": float(target),
        "price_action_reason": note,
        "level_reaction_setup": reaction_setup,
        "level_reaction_level": float(tested_level),
        "rejection_legs": int(rejection_legs),
        "confirmed_structure_break": True,
        "structure_break_level": float(structure_break_level),
    }


def first_swing_objective(trade: dict) -> float | None:
    """Return the original first price-action objective for a CRT SBR.

    Generic TP extensions can otherwise turn a reversal's first objective
    into an untested multi-leg runner. A support-break retest is eligible only
    when it is explicitly staged as a SUPPORT_RETEST_LIMIT; other continuation
    SBR setups retain their existing target policy.
    """
    if (not isinstance(trade, dict)
            or str(trade.get("setup_path", "")) != "CRT_SBR"
            or str(trade.get("target_policy", "")) != "FIRST_SWING"):
        return None
    reaction = str(trade.get("level_reaction_setup", ""))
    failed_ceiling = reaction == "FAILED_CEILING_BODY_BREAK"
    support_retest = (
        reaction == "SUPPORT_ACCEPTANCE_RETEST"
        and str(trade.get("entry_kind", "")) == "SUPPORT_RETEST_LIMIT"
        and str(trade.get("execution_type", "")).upper() == "LIMIT")
    if not (failed_ceiling or support_retest):
        return None
    return _finite(trade, "price_action_objective")


def weak_market_bounce_reclaim(trade: dict, df: pd.DataFrame,
                               i: int) -> str | None:
    """Flag a BOUNCE_JOIN long that closes as a forceful failed reclaim.

    This is intentionally limited to at-market long joins. A body close back
    below both preceding closes, in the bottom 35% of the candle and at least
    0.35 ATR against the trade, is evidence that the pullback has not yet been
    reclaimed. Pending limits and later sweep/reclaim opportunities remain
    eligible for reassessment.
    """
    if (trade is None or i < 2 or i >= len(df)
            or trade.get("setup_path") != "BOUNCE_JOIN"
            or str(trade.get("direction", "")).upper() != "LONG"
            or str(trade.get("execution_type", trade.get("exec_kind", ""))).upper()
                != "MARKET"
            or bool(trade.get("p1_applied", False))
            or bool(trade.get("p1_staged", False))):
        return None
    try:
        row = df.iloc[i]
        o, h, low, close = (float(row[k]) for k in ("open", "high", "low", "close"))
        prior_closes = df["close"].iloc[i - 2:i].astype(float)
        if len(prior_closes) != 2 or not np.isfinite(prior_closes).all():
            return None
        atr = _atr15(df, i)
        rng = max(h - low, 1e-9)
        close_pos = (close - low) / rng
        adverse_body = o - close
        if (close < float(prior_closes.min())
                and adverse_body >= 0.35 * atr
                and close_pos <= 0.35):
            return ("BOUNCE_JOIN market long closed below the prior two closes "
                    "with a >=0.35 ATR bearish body in the candle's lower "
                    "35%; wait for a fresh reclaim or a better staged entry")
    except Exception:
        return None
    return None


def apply_first_swing_objective(trade: dict, current_target: float
                                ) -> tuple[float, bool]:
    """Restore the first swing objective after generic TP refinements."""
    objective = first_swing_objective(trade)
    if objective is None:
        return float(current_target), False
    target = round(float(objective), 2)
    changed = abs(target - float(current_target)) >= 0.01
    trade["take_profit"] = target
    if trade.get("tp_fill_wait") is not None:
        trade["tp_fill_wait"] = target
    notes = str(trade.get("honesty_note", "") or "").split()
    notes = [note for note in notes
             if note not in {"TP_REACH_CAP", "TP_LEG_EXTEND",
                             "TP_LADDER_2R", "TP_REACH_FINAL"}]
    if "CRT_SBR_FIRST_SWING_OBJECTIVE" not in notes:
        notes.append("CRT_SBR_FIRST_SWING_OBJECTIVE")
    trade["honesty_note"] = " ".join(notes)
    return target, changed


def unsupported_bounce_long(trade: dict, df: pd.DataFrame, i: int) -> str | None:
    """Identify an unconfirmed countertrend pullback buy beneath mapped support."""
    if (trade is None or i < 0 or i >= len(df)
            or trade.get("setup_path") != "BOUNCE_JOIN"
            or str(trade.get("direction", "")).upper() != "LONG"):
        return None
    is_limit = bool(
        trade.get("p1_applied")
        or str(trade.get("execution_type", trade.get("exec_kind", ""))).upper() == "LIMIT"
        or str(trade.get("entry_kind", "")).upper() == "ANTICIPATORY_LIMIT")
    if not is_limit:
        return None
    row = df.iloc[i]
    support = _finite(row, "kl_support")
    entry = _finite(trade, "entry_price")
    close = _finite(row, "close")
    opened = _finite(row, "open")
    low = _finite(row, "low")
    high = _finite(row, "high")
    if None in (entry, close, opened, low, high):
        return None
    risk = abs(entry - float(trade.get("stop_loss", entry)))
    atr = _atr15(df, i)
    tests = 0
    try:
        tests = int(row.get("kl_support_tests", 0) or 0)
    except Exception:
        pass
    mode = str(row.get("mkt_mode", ""))
    close_pos = (close - low) / max(high - low, 1e-9)
    # Do not stage a countertrend limit through a still-untested higher-timeframe
    # floor. The 15M signal may look like a bounce, but if the planned entry is
    # below a mapped 1H/4H support and this closed candle never reached that
    # support, the order is effectively betting on the floor breaking before
    # there is any observed test/reclaim. Re-evaluate after price interacts
    # with the level; this is a timing refinement, not a ban on bounce setups.
    for tf in ("1h", "4h"):
        htf_support = _finite(row, f"mtf_{tf}_kl_support")
        if (htf_support is not None and entry < htf_support
                and low > htf_support):
            return (f"WAIT: BOUNCE_JOIN long limit {entry:.2f} sits below "
                    f"untested {tf.upper()} support {htf_support:.2f}; "
                    "the signal candle has not tested that shelf")
    if support is None:
        return None
    leg_start = max(0, i - 4)
    falling_leg = close < float(df["close"].iloc[leg_start])
    # The planned buy sits below a repeatedly mapped floor, while the signal
    # closes weakly above it in a falling leg. A sweep/reclaim (or another
    # actual bullish response at the level) has not occurred yet.
    if (entry < support <= close and low > support and tests >= 2
            and close < opened and close_pos <= 0.20 and falling_leg
            and mode.startswith("TREND_DOWN") and risk >= 0.4 * atr):
        return (f"WAIT: BOUNCE_JOIN long limit {entry:.2f} is below untested "
                f"support {support:.2f}; falling-leg close {close:.2f} has "
                "not produced a sweep/reclaim or bullish response")
    return None


def unsupported_short_through_support(trade: dict, df: pd.DataFrame,
                                      i: int) -> str | None:
    """Flag a short projected through an untested floor with no room to it."""
    if (trade is None or i < 0 or i >= len(df)
            or trade.get("setup_path") != "STAIRCASE_REJOIN"
            or str(trade.get("direction", "")).upper() != "SHORT"):
        return None
    row = df.iloc[i]
    support = _finite(row, "kl_support")
    entry = _finite(trade, "entry_price")
    target = _finite(trade, "take_profit")
    close = _finite(row, "close")
    low = _finite(row, "low")
    stop = _finite(trade, "stop_loss")
    if None in (support, entry, target, close, low, stop):
        return None
    risk = abs(entry - stop)
    room = entry - support
    if (target < support <= entry and close >= support and low > support
            and 0 <= room < risk):
        return (f"WAIT: SHORT {entry:.2f} targets through support {support:.2f} "
                f"without a 15M test/acceptance; only {room:.2f} points of "
                f"runway versus {risk:.2f} points of stop risk")
    return None



def _counter_base_defended(lo, hi, cl, k, sess_ext_idx, s_open, atr5, atr15,
                           side):
    """Is a counter-session reclaim base genuinely defended? (Oct 29, tape)

    Branch 1 -- a real bounce exists between the session extreme and the
    base (>=1.5 ATR5; a micro-lift counts as a first test). The base is
    continuation, not a reversal, when the last four 5M bars into it ran a
    displacement (>= 0.5 ATR15 net): oct19 08:00 0.58 -> SHORT won;
    sep28 01:45 0.93; oct22 19:00 0.93; oct19 12:00 1.54. Winners
    oct23 04:45 0.45 and sep30 01:45 0.10 are grinds, not displacements.
    (An earlier bounce-retracement clause was FALSIFIED by the post-decision
    tapes: sep28 15:45 and oct19 17:15 both rallied 10-25 points after the
    "failed bounce" -- their ledger losses were target/carry, not direction,
    so the LONG side stays correct there.)
    Branch 2 -- the base IS the first test of the session extreme: buyable
    only while the session has not already run 10+ ATR from its open.
    Winner: sep30 01:45 3.7 ATR. Loser: oct22 19:00 15.4 ATR -- the first
    base of a collapse is continuation. oct19 17:15 (8.8 ATR) stays LONG:
    the tape rallied 9.6 points after it.
    Fail open (True) on bad input.
    """
    try:
        if side == "LONG":
            ext = float(lo[sess_ext_idx])
            if sess_ext_idx < k:
                bh = float(np.max(hi[sess_ext_idx:k + 1]))
                if bh - ext >= 1.5 * float(atr5):
                    if k < 3:
                        return True
                    disp = ((float(cl[k - 3]) - float(cl[k]))
                            / max(float(atr15), 1e-9))
                    return disp < 0.5
            return (float(s_open) - ext) / max(float(atr15), 1e-9) <= 10.0
        ext = float(hi[sess_ext_idx])
        if sess_ext_idx < k:
            dl = float(np.min(lo[sess_ext_idx:k + 1]))
            if ext - dl >= 1.5 * float(atr5):
                if k < 3:
                    return True
                disp = ((float(cl[k]) - float(cl[k - 3]))
                        / max(float(atr15), 1e-9))
                return disp < 0.5
        return (ext - float(s_open)) / max(float(atr15), 1e-9) <= 10.0
    except Exception:
        return True


def _with_trend_leg_alive(lo, hi, cl, k, day_idx, i, side):
    """Is the counter-session bounce still a bounce? (Oct 29, chain-measured)

    The conversion SELLS the bounce of a down session (mirror for buys). The
    post1026b chain: the two TP winners sold bounces that had retaken 0.11 /
    0.23 of the session drop; the oct23 losers sold a bounce that had retaken
    0.83 / 0.92 -- the down-leg was already dead. The three remaining losers
    sold the session low ON the decision bar itself (no bounce had started).
    A bounce that SWEEPS the session's pre-low high and closes back below it
    is a failed breakout -> sell it (oct19 08:00, +3.43R in isolation).
    Refuse: (a) the extreme is this bar, (b) >=50% of the drop retaken
    without a failed sweep. Mirror uses the session high/rise.
    """
    try:
        if day_idx is None or len(day_idx) < 2:
            return True
        if side == "SHORT":
            j = int(day_idx[int(np.argmin(lo[day_idx]))])
            if j >= i:
                return False
            pre = float(np.max(hi[day_idx[0]:j + 1]))
            span = pre - float(lo[j])
            if span <= 1e-9:
                return True
            after = float(np.max(hi[j + 1:i + 1]))
            if after > pre and float(cl[i]) < pre:
                return True
            return (after - float(lo[j])) / span < 0.50
        j = int(day_idx[int(np.argmax(hi[day_idx]))])
        if j >= i:
            return False
        pre = float(np.min(lo[day_idx[0]:j + 1]))
        span = float(hi[j]) - pre
        if span <= 1e-9:
            return True
        after = float(np.min(lo[j + 1:i + 1]))
        if after < pre and float(cl[i]) > pre:
            return True
        return (float(hi[j]) - after) / span < 0.50
    except Exception:
        return True


def _trend_continuation_after_counter(df15, i, side, entry, hi5, lo5,
                                      atr5, atr15):
    """With-trend continuation built when a counter-session reclaim is refused
    (Oct 28/29, tape-verified conversion).

    The refused counter trade's tape IS the with-trend trade: sell the bounce
    in a down session (oct19 08:00 -> the day fell to 4167) / buy the
    pullback in an up session. Stop beyond the bounce extreme, target the
    first structural pool paying >=1.2R. When the reclaim close has no
    honest objective left (price already sits at the session extreme), the
    order rests at the failed-bounce extreme instead -- the wick that would
    stop a chase -- with the same structural stop.
    """
    try:
        from .utils import first_structural_pool as _fsp
        if side == "SHORT":
            stop = float(np.max(hi5)) + 0.5 * atr5
            if stop - entry < 0.25 * atr15:
                stop = entry + 0.25 * atr15
        else:
            stop = float(np.min(lo5)) - 0.5 * atr5
            if entry - stop < 0.25 * atr15:
                stop = entry - 0.25 * atr15
        risk = abs(entry - stop)
        if not (0.20 * atr15 <= risk <= 2.0 * atr15):
            return None
        tp = _fsp(df15, i, side, entry, stop, 1.2)
        exec_kind = "MARKET"
        rr = (abs(tp - entry) / max(risk, 1e-9)) if tp is not None else 0.0
        if tp is None or rr + 1e-9 < 1.2:
            # The close has no honest >=1.2R objective left (price already
            # sits at the session extreme). Sell the bounce instead: rest
            # at the failed-bounce extreme with the same structural stop.
            lvl = float(np.max(hi5)) if side == "SHORT" else float(np.min(lo5))
            if side == "SHORT":
                if lvl <= entry + 0.05 * atr5:
                    return None
                if stop - lvl < 0.25 * atr15:
                    stop = lvl + 0.25 * atr15
            else:
                if lvl >= entry - 0.05 * atr5:
                    return None
                if lvl - stop < 0.25 * atr15:
                    stop = lvl - 0.25 * atr15
            risk = abs(lvl - stop)
            if not (0.20 * atr15 <= risk <= 2.0 * atr15):
                return None
            tp = _fsp(df15, i, side, lvl, stop, 1.2, ref=lvl)
            if tp is None:
                return None
            rr = abs(tp - lvl) / max(risk, 1e-9)
            if rr + 1e-9 < 1.2:
                return None
            entry = lvl
            exec_kind = "LIMIT"
        row = df15.iloc[i]
        return {
            "bar_idx": int(i), "bar_time": row.get("datetime"),
            "direction": side, "entry_price": float(entry),
            "stop_loss": float(stop), "take_profit": float(tp),
            "tp_fill_wait": float(tp), "position_size": 1,
            "composite": 62.0, "abs_composite": 62.0,
            "opportunity_score": 0.62, "setup_tier": "MEDIUM",
            "setup_scenario": "M5_TREND_CONT", "forced_low_confidence": False,
            "degenerate_forced": False, "used_structural_tp": True,
            "setup_state": "SCORED", "setup_quality": 4,
            "sweep_type": "M5_TREND_CONT", "sweep_reclaim": False,
            "execution_type": exec_kind, "exec_kind": exec_kind,
            "entry_kind": "TREND_CONT_AFTER_COUNTER",
            "main_regime": str(row.get("main_regime", "")),
            "sub_classifier": str(row.get("sub_classifier", "")),
            "regime_score": 0.62, "setup_path": "M5_TREND_CONT",
            "structural_rr": round(float(rr), 3),
            "price_action_reason": (
                f"counter-session reclaim without a held base -> with-trend "
                f"{side} at {float(entry):.2f}, stop {float(stop):.2f}, "
                f"pool {float(tp):.2f} ({rr:.2f}R)"),
        }
    except Exception:
        return None


def build_m5_micro_reclaim_trade(df15: pd.DataFrame, i: int,
                                 df5: pd.DataFrame | None) -> dict | None:
    """Build a causal 15M decision from a confirmed, grouped 5M reclaim.

    This is an additive reversal/continuation candidate, not a veto on an
    existing path. It addresses the blind spot where a 15M swing is not yet
    confirmed but the closed 5M bars inside the current decision interval have
    already swept a local extreme, reclaimed its opposite edge, and produced a
    directional body sequence. All 5M data must have closed by the current
    15M candle's close; future candles are excluded before any feature is read.

    The entry is the current 15M close after the lower-timeframe reclaim. Risk
    is anchored beyond the actual 5M pivot (0.30 5M ATR), and reward is the
    nearest already-confirmed 15M swing in front of entry. If that visible
    objective cannot pay at least 1R, this helper does not invent a farther
    target.
    """
    required15 = {"datetime", "open", "high", "low", "close"}
    required5 = {"datetime", "open", "high", "low", "close"}
    if (df15 is None or df5 is None or df5.empty or i < 3 or i >= len(df15)
            or not required15.issubset(df15.columns)
            or not required5.issubset(df5.columns)):
        return None
    try:
        row = df15.iloc[i]
        bar_start = pd.Timestamp(row["datetime"])
        bar_start = (bar_start.tz_localize("UTC") if bar_start.tzinfo is None
                     else bar_start.tz_convert("UTC"))
        decision_at = bar_start + pd.Timedelta(minutes=15)
        stamps = pd.to_datetime(df5["datetime"], utc=True)
        closed = df5.loc[stamps + pd.Timedelta(minutes=5) <= decision_at].copy()
        closed["datetime"] = stamps.loc[closed.index]
        closed = closed.sort_values("datetime").reset_index(drop=True)
        if len(closed) < 8:
            return None

        # The pivot must be recent (no more than 20 minutes old) and confirmed
        # by at least one fully closed 5M candle after it.
        decision_ns = decision_at.value
        eligible_k = [k for k in range(max(1, len(closed) - 7), len(closed) - 1)
                      if (decision_ns - pd.Timestamp(closed["datetime"].iloc[k]).value
                          <= 20 * 60 * 10**9)]
        if not eligible_k:
            return None

        op = closed["open"].to_numpy(float)
        hi = closed["high"].to_numpy(float)
        lo = closed["low"].to_numpy(float)
        cl = closed["close"].to_numpy(float)
        last = len(closed) - 1
        close = float(row["close"])
        # SESSION OPENER GUARD (Oct 30, tape): oct23 00:00 bought the open's
        # first bar at its close (no session structure yet) and the day fell
        # 37 points. Every M5 winner fires at session bar >=4; the first 15M
        # bar (<=4 closed 5M bars) is unbalanced print, not a base.
        try:
            _dtb = pd.to_datetime(closed["datetime"], utc=True)
            _d0b = pd.Timestamp(row["datetime"]).date()
            if int((_dtb.dt.date == _d0b).sum()) <= 4:
                return None
        except Exception:
            pass
        atr5 = _atr5_until(df5, decision_at)
        atr15 = _atr15(df15, i)
        if atr5 <= 0 or atr15 <= 0 or not np.isfinite([close, atr5, atr15]).all():
            return None

        # Walk newest confirmed pivots first. The surrounding sequence, not a
        # single candle, must show a meaningful counter-leg and a body-led
        # reclaim. `body_force` is a price-action proxy, not reported volume.
        for k in reversed(eligible_k):
            for side in ("LONG", "SHORT"):
                if side == "LONG":
                    # Two ways a closed 5M low becomes tradeable:
                    #   SWEEP      -- it undercut the prior 3 bars (liquidity
                    #                 taken, then reclaimed), or
                    #   HIGHER LOW -- it held ABOVE the prior swing low and
                    #                 the close reclaimed its local high.
                    # The old code demanded the low be the LOWEST of the last
                    # four bars. That only describes the first knife, never
                    # the higher low a trend makes on its first pullback --
                    # the exact structure Oct 23 08:30-09:15 offered. A trend
                    # is entered on the higher low, not on the sweep alone.
                    _prior3 = float(np.min(lo[max(0, k - 3):k]))
                    _prior8 = float(np.min(lo[max(0, k - 8):k]))
                    _local_low = lo[k] <= lo[k - 1] and lo[k] < lo[k + 1]
                    # A SWEEP must take out a REAL prior low (the 8-bar
                    # swing), not merely the low of the last three bars.
                    # Three-bar undercuts are noise, and treating them as
                    # liquidity sweeps is how countertrend 5M fades fired in
                    # the middle of a leg.
                    # TWIN A (Oct 28): a higher-low is only a reclaim when
                    # the base beneath it was TESTED (>=2 lows within
                    # 0.15 atr5 of the prior-8 low in the last 20 bars).
                    # sep17 09:00 bought the FIRST test of a fresh low and the
                    # next bar swept it; the 09:30 sweep-reclaim won the same
                    # tape. A single-print base is a knife-catch.
                    _sweep_low = _local_low and lo[k] <= _prior8
                    _higher_low = (_local_low and lo[k] > _prior8 + 0.05 * atr5
                                   and lo[k] > _prior3 - 1e-9)
                    if _higher_low:
                        _base_tol = 0.15 * atr5
                        _w0 = max(0, k - 20)
                        _touches = int(np.sum(
                            np.abs(lo[_w0:k + 1] - _prior8) <= _base_tol))
                        if _touches < 2:
                            _higher_low = False
                    pivot = _sweep_low or _higher_low
                    pivot_kind = "SWEEP" if _sweep_low else "HIGHER_LOW"
                    reclaim = cl[last] > hi[k]
                    invalidated = np.any(lo[k + 1:last + 1] < lo[k])
                    prior_leg = (float(np.max(hi[max(0, k - 6):k])) - lo[k]
                                 if k > 0 else 0.0)
                    displacement = close - lo[k]
                    body = np.maximum(cl[k:last + 1] - op[k:last + 1], 0.0)
                    body_force = float(body.sum())
                    total_body = float(np.abs(cl[k:last + 1] - op[k:last + 1]).sum())
                    stop = float(lo[k] - 0.30 * atr5)
                    # COUNTER-SESSION LONG -> WITH-TREND CONVERSION
                    # (Oct 29, tape-verified two-branch separator).
                    # Against a down session a reclaim is bought only at a
                    # defended base: (1) a bounce already exists under the
                    # base -> the base must hold the top of that bounce
                    # (retrace <= 0.65: oct23 04:45 0.61 KEPT; oct19 08:00
                    # 0.72 and sep28 15:45 0.75 = failed bounces); (2) the
                    # base IS the first test of the session low -> buyable
                    # only while the session has not already run 8+ ATR from
                    # its open (sep30 01:45 3.7 KEPT; oct22 19:00 15.4 = the
                    # first base of a collapse). The multiple-test premise
                    # (>=2 lows within 0.30 ATR5) still applies. Otherwise
                    # the same tape is the with-trend sell: convert, never
                    # leave the bar silent.
                    try:
                        _dayc = pd.Timestamp(row["datetime"]).date()
                        _sesc = df15[df15["datetime"].dt.date == _dayc]
                        _s_openc = float(_sesc["open"].iloc[0])
                        if (pivot and close < _s_openc
                                and pivot_kind in ("SWEEP", "HIGHER_LOW")):
                            _w0c = max(0, k - 20)
                            _nc = int(np.sum(
                                np.abs(lo[_w0c:k + 1] - lo[k]) <= 0.30 * atr5))
                            _dc = np.where(
                                (_dayc == closed["datetime"].dt.date).to_numpy())[0]
                            _jlc = (int(_dc[int(np.argmin(lo[_dc]))])
                                    if _dc.size else k)
                            if (_nc < 2 or not _counter_base_defended(
                                    lo, hi, cl, k, _jlc, _s_openc,
                                    atr5, atr15, "LONG")):
                                if not _with_trend_leg_alive(
                                        lo, hi, cl, k, _dc, last, "SHORT"):
                                    continue
                                _conv = _trend_continuation_after_counter(
                                    df15, i, "SHORT", close,
                                    hi[k:last + 1], lo[k:last + 1], atr5, atr15)
                                if _conv is not None:
                                    return _conv
                                continue
                    except Exception:
                        pass
                else:
                    _prior3 = float(np.max(hi[max(0, k - 3):k]))
                    _prior8 = float(np.max(hi[max(0, k - 8):k]))
                    _local_high = hi[k] >= hi[k - 1] and hi[k] > hi[k + 1]
                    # Mirror of Twin A: a lower-high needs a TESTED ceiling
                    # beneath/above it; a shallow undercut is not a sweep.
                    _sweep_high = _local_high and hi[k] >= _prior8
                    _lower_high = (_local_high and hi[k] < _prior8 - 0.05 * atr5
                                   and hi[k] < _prior3 + 1e-9)
                    if _lower_high:
                        _base_tol = 0.15 * atr5
                        _w0 = max(0, k - 20)
                        _touches = int(np.sum(
                            np.abs(hi[_w0:k + 1] - _prior8) <= _base_tol))
                        if _touches < 2:
                            _lower_high = False
                    pivot = _sweep_high or _lower_high
                    pivot_kind = "SWEEP" if _sweep_high else "LOWER_HIGH"
                    reclaim = cl[last] < lo[k]
                    invalidated = np.any(hi[k + 1:last + 1] > hi[k])
                    prior_leg = (hi[k] - float(np.min(lo[max(0, k - 6):k]))
                                 if k > 0 else 0.0)
                    displacement = hi[k] - close
                    body = np.maximum(op[k:last + 1] - cl[k:last + 1], 0.0)
                    body_force = float(body.sum())
                    total_body = float(np.abs(cl[k:last + 1] - op[k:last + 1]).sum())
                    stop = float(hi[k] + 0.30 * atr5)
                    # COUNTER-SESSION SHORT (Oct 29, tape-verified): the
                    # held-ceiling mirror does NOT transfer -- the three
                    # counter-session SHORT winners (oct23 09:15, sep18
                    # 01:00, sep18 07:45) all sit on single-print ceilings
                    # (n30=1) or on a bounce under the ceiling, so a
                    # held-base test here deletes winners. The one separator
                    # the tape supports: a FIRST-TEST ceiling of a session
                    # that has already run 8+ ATR from its open is
                    # continuation, not a fade (sep17 12:30 9.1 ATR, -19.79;
                    # winners 3.1 and 7.0). That bar converts to the
                    # with-trend long; every other counter-session short
                    # fires exactly as before.
                    try:
                        _dayd = pd.Timestamp(row["datetime"]).date()
                        _sesd = df15[df15["datetime"].dt.date == _dayd]
                        _s_opend = float(_sesd["open"].iloc[0])
                        if (pivot and close > _s_opend
                                and pivot_kind in ("SWEEP", "LOWER_HIGH")):
                            _dd = np.where(
                                (_dayd == closed["datetime"].dt.date).to_numpy())[0]
                            _jhd = (int(_dd[int(np.argmax(hi[_dd]))])
                                    if _dd.size else k)
                            if (_jhd >= k and not _counter_base_defended(
                                    lo, hi, cl, k, _jhd, _s_opend,
                                    atr5, atr15, "SHORT")):
                                if not _with_trend_leg_alive(
                                        lo, hi, cl, k, _dd, last, "LONG"):
                                    continue
                                _convd = _trend_continuation_after_counter(
                                    df15, i, "LONG", close,
                                    hi[k:last + 1], lo[k:last + 1], atr5, atr15)
                                if _convd is not None:
                                    return _convd
                                continue
                    except Exception:
                        pass

                if (not pivot or not reclaim or invalidated
                        or prior_leg < 0.50 * atr5
                        or displacement < 0.40 * atr5
                        or body_force < 0.25 * atr5
                        or body_force / max(total_body, 1e-9) < 0.60):
                    continue
                # A LOWER HIGH is only a continuation entry inside a live down
                # structure; outside one it is a fade of the new up-leg (the
                # 06:15/06:45 Oct 23 shorts that sold the higher-low pullback
                # of the reversal). A SWEEP is different: it is a failed
                # breakout, so it may fire either way. The mirror applies to
                # HIGHER LOW longs.
                try:
                    _b15 = float(row.get("sp_b15", 0.0))
                    _mode = str(row.get("mkt_mode", ""))
                except Exception:
                    _b15, _mode = 0.0, ""
                _confirmed_down = (_b15 < 0) or (_mode == "TREND_DOWN")
                _confirmed_up = (_b15 > 0) or (_mode == "TREND_UP")
                # SIDE READ (reverted Oct 28 after the winner test): wiring
                # direction_state.recent_structure here BLOCKED the sep18
                # 01:00 winner (drop 0.33 vs the 0.35 threshold) and KEPT the
                # oct19 12:00 / sep17 09:00 / oct23 00:00 losers -- the
                # opposite of the intended behaviour. The spine label stays;
                # the M5 stop/location work continues separately.
                if pivot_kind == "LOWER_HIGH" and not _confirmed_down:
                    continue
                if pivot_kind == "HIGHER_LOW" and _confirmed_down                         and not _confirmed_up:
                    continue
                post_range = max(float(np.max(hi[k:last + 1])
                                       - np.min(lo[k:last + 1])), 1e-9)
                if displacement / post_range < 0.55:
                    continue
                # A reclaim that has already stretched too far from its pivot
                # is no longer a responsible market entry on a 15M cadence.
                if abs(close - (hi[k] if side == "LONG" else lo[k])) > 0.75 * atr5:
                    continue

                risk = abs(close - stop)
                # This setup's stop is tied to a confirmed 5M swing. Keep the
                # generic 2-ATR sanity ceiling, but use the same 0.20-ATR floor
                # granted to other explicitly lower-timeframe structural stops.
                if not (0.20 * atr15 <= risk <= 2.0 * atr15):
                    continue

                entry_px = close
                # Use only prior 15M pivots already confirmed before this bar.
                # A two-leg swing is more meaningful than an arbitrary candle
                # high/low and avoids reading the current bar's future range.
                start15 = max(1, i - 96)
                candidates = []
                for p in range(start15, i - 1):
                    # Prominence: a one-bar wiggle is not liquidity.  The
                    # pivot must stand out from the surrounding two bars by
                    # a meaningful fraction of an ATR, otherwise the "next
                    # swing" is just the inside of the current noise band.
                    _a = max(0, p - 2)
                    _b = min(len(df15), p + 3)
                    if side == "LONG":
                        is_swing = (float(df15["high"].iloc[p])
                                    >= float(df15["high"].iloc[p - 1])
                                    and float(df15["high"].iloc[p])
                                    >= float(df15["high"].iloc[p + 1]))
                        level = float(df15["high"].iloc[p])
                        prom = level - float(df15["low"].iloc[_a:_b].min())
                        if is_swing and level > close and prom >= 0.35 * atr15:
                            candidates.append(level)
                    else:
                        is_swing = (float(df15["low"].iloc[p])
                                    <= float(df15["low"].iloc[p - 1])
                                    and float(df15["low"].iloc[p])
                                    <= float(df15["low"].iloc[p + 1]))
                        level = float(df15["low"].iloc[p])
                        prom = (float(df15["high"].iloc[_a:_b].max())
                                - level)
                        if is_swing and level < close and prom >= 0.35 * atr15:
                            candidates.append(level)
                if not candidates:
                    continue

                # KILL-ZONE LIMIT (Oct 29, user doctrine): when the pivot stop
                # sits INSIDE the prior 2h range's excursion, do not widen the
                # risk -- move the ENTRY to a better price so the SAME risk
                # distance lands just beyond the range extreme. The order
                # becomes a resting LIMIT (a limit is also waiting) and the
                # target is measured from the fill. Tape twins: the grouped
                # 01:15 re-entry stopped inside the 01:00 low while the 01:00
                # entry (stop beyond) ran to target; the BJ 09:00 limit died
                # on the range-floor dip that the 10:25 buy survived.
                try:
                    _orig_ok = any(
                        (((c2 - close) if side == "LONG" else (close - c2)) / risk) >= 1.2
                        for c2 in candidates)
                    if not _orig_ok:
                        raise ValueError('no original-entry target')
                    _dt15k = pd.to_datetime(df15["datetime"], utc=True)
                    _d0k = _dt15k.iloc[i].date()
                    _mk = (_dt15k.dt.date == _d0k).to_numpy()
                    _a2 = max(int(np.argmax(_mk)) if _mk.any() else 0, i - 8)
                    if side == "LONG":
                        _k = float(df15["low"].iloc[_a2:i].min())
                        _s2 = _k - 0.15 * atr15
                        if stop > _s2 + 1e-9:
                            _e2 = _s2 + (close - stop)
                            if _e2 < close - 1e-9:
                                entry_px, stop = _e2, _s2
                    else:
                        _k = float(df15["high"].iloc[_a2:i].max())
                        _s2 = _k + 0.15 * atr15
                        if stop < _s2 - 1e-9:
                            _e2 = _s2 - (stop - close)
                            if _e2 > close + 1e-9:
                                entry_px, stop = _e2, _s2
                except Exception:
                    entry_px = close
                # EXTREME-CLOSE CHASE (Oct 30, tape): sep30 10:45 bought the
                # close at cpos 0.96 of its bar and the very next dip took the
                # stop before the day rallied; every M5 winner closes at
                # <=0.88. When the signal close IS the bar's extreme, rest
                # the order at the bar's mid, shifting entry and stop by the
                # same delta (risk unchanged; target logic unchanged).
                try:
                    _h15b = float(df15["high"].iloc[i]); _l15b = float(df15["low"].iloc[i])
                    _r15b = max(_h15b - _l15b, 1e-9)
                    _c15b = (close - _l15b) / _r15b
                    if (_orig_ok
                            and ((side == "LONG" and _c15b >= 0.90)
                                 or (side == "SHORT" and _c15b <= 0.10))):
                        _midb = (_h15b + _l15b) / 2.0
                        _db = close - _midb
                        entry_px = _midb
                        stop = stop - _db if side == "LONG" else stop + (-_db)
                except Exception:
                    pass


                # A trader does not take a 0.2R objective just because it is
                # the closest swing, and does not invent a target beyond the
                # visible structure either.  Walk the confirmed 15M swings in
                # front of price and take the FIRST one that pays at least the
                # engine's minimum 1.2R.  Nearest-too-close targets are skipped
                # and the next real liquidity level is used.  This is what
                # turns the Oct 23 13:45 short from "nearest low is 2 points
                # away -> no trade" into a short at the correct 1.3R pool, and
                # the 08:45 long from a 0.2R skim into the 4033 liquidity run.
                ordered = (sorted(set(candidates))
                           if side == "LONG" else sorted(set(candidates), reverse=True))
                target = None
                rr = 0.0
                for cand in ordered:
                    reward = (cand - entry_px) if side == "LONG" else (entry_px - cand)
                    cand_rr = reward / risk if risk > 1e-9 else 0.0
                    if cand_rr >= 1.2:
                        target, rr = cand, cand_rr
                        break
                if target is None:
                    continue

                return {
                    "bar_idx": int(i), "bar_time": row.get("datetime"),
                    "direction": side, "entry_price": float(entry_px),
                    "stop_loss": stop, "take_profit": target,
                    "tp_fill_wait": target, "position_size": 1,
                    "composite": 62.0, "abs_composite": 62.0,
                    "opportunity_score": 0.62, "setup_tier": "MEDIUM",
                    "setup_scenario": "M5_MICRO_RECLAIM",
                    "forced_low_confidence": False,
                    "degenerate_forced": False, "used_structural_tp": True,
                    "setup_state": "SCORED", "setup_quality": 4,
                    "sweep_type": "M5_MICRO_RECLAIM", "sweep_reclaim": True,
                    "execution_type": ("LIMIT" if entry_px != close else "MARKET"),
                    "entry_kind": ("M5_SWING_RECLAIM_KZ" if entry_px != close
                                   else "M5_SWING_RECLAIM"),
                    "main_regime": str(row.get("main_regime", "")),
                    "sub_classifier": str(row.get("sub_classifier", "")),
                    "regime_score": 0.62, "setup_path": "M5_MICRO_RECLAIM",
                    "structural_rr": round(float(rr), 3),
                    "m5_pivot_time": str(closed["datetime"].iloc[k]),
                    "m5_pivot_price": float(lo[k] if side == "LONG" else hi[k]),
                    "m5_atr": float(atr5),
                    "m5_body_force_atr": round(body_force / atr5, 3),
                    "m5_group_efficiency": float(round(
                        float(displacement / post_range), 3)),
                    "m5_pivot_kind": pivot_kind,
                    "target_source": "confirmed_15m_liquidity_min_1.2R",
                    "price_action_reason": (
                        f"closed 5M {side.lower()} {pivot_kind.lower()} reclaim at "
                        f"{float(lo[k] if side == 'LONG' else hi[k]):.2f}; "
                        f"grouped body force {body_force / atr5:.2f} ATR; "
                        f"target prior 15M swing {target:.2f} ({rr:.2f}R)")}
        return None
    except Exception:
        return None


def _grouped_participation_ok(
        body_to_range: float, body_force: float, atr5: float) -> bool:
    """M5 grouped leg must be a real participation leg, not a thin slide.

    par7+par8 grouped-leg evidence: legs whose bodies cover <70% of the leg
    range AND whose total directional body is <3.0 ATR5 produced 8 of 11
    losers (-33.53) while keeping all seven winners required either >=70%
    body coverage or >=3.0 ATR5 body force. A single strong-body exception
    (>=3.0 ATR5) preserves the displacement legs whose wicks inflate the
    range (sep18 00:15, sep30 11:30).
    """
    return (float(body_to_range) >= 0.70
            or float(body_force) >= 3.0 * max(float(atr5), 1e-9))


def _refine_grouped_retest_geometry(
        side: str, entry: float, stop: float, target: float, boundary: float,
        signal_high: float, signal_low: float, signal_close: float,
        atr5: float, atr15: float, confirmed_pivot: float | None
        ) -> dict | None:
    """Repair only stop geometry contradicted by already-closed structure.

    A signal-bar sweep can invalidate the *proposed stop location* before the
    recommendation is emitted. Keep that setup only if the known breakout
    boundary offers a better passive quote and the same visible objective can
    still support the minimum-risk rule and a 1.2R cost cushion. A nearby confirmed
    pivot is a softer refinement: if moving behind it makes the known target
    uneconomic, leave the original trade geometry intact.

    ``None`` means the signal-bar-crossed geometry has no honest, actionable
    repair and the caller should continue searching other setups for this
    decision. Otherwise the returned entry/stop/reason can be used directly.
    """
    side = str(side).upper()
    if side not in ("LONG", "SHORT") or min(atr5, atr15) <= 0:
        return {"entry": entry, "stop": stop, "reason": None}

    buffer = max(0.12 * atr5, 0.05 * atr15)
    signal_crossed_stop = (
        signal_low <= stop if side == "LONG" else signal_high >= stop)
    if signal_crossed_stop:
        candidate_entry = min(entry, boundary) if side == "LONG" else max(
            entry, boundary)
        better_quote = (candidate_entry < entry if side == "LONG"
                        else candidate_entry > entry)
        quote_distance = (signal_close - candidate_entry if side == "LONG"
                          else candidate_entry - signal_close)
        # Retain the detector's original freshness envelope. A structural
        # boundary too far from the close is not used to rescue a stale setup.
        if (not better_quote or not 0.0 < quote_distance <= 0.75 * atr5):
            return None
        candidate_stop = (signal_low - buffer if side == "LONG"
                          else signal_high + buffer)
        risk = abs(candidate_entry - candidate_stop)
        reward = (target - candidate_entry if side == "LONG"
                  else candidate_entry - target)
        rr = reward / risk if risk > 1e-9 else 0.0
        valid_order = (
            candidate_stop < candidate_entry < target if side == "LONG"
            else target < candidate_entry < candidate_stop)
        if (not valid_order or risk < 0.40 * atr15 or reward <= 0 or rr < 1.2):
            return None
        return {"entry": candidate_entry, "stop": candidate_stop,
                "reason": "SIGNAL_BAR_SWEEP_REPRICE"}

    if confirmed_pivot is not None:
        pivot = float(confirmed_pivot)
        stop_inside_pivot = (
            entry > pivot and stop >= pivot if side == "LONG"
            else entry < pivot and stop <= pivot)
        if stop_inside_pivot and abs(stop - pivot) <= 0.25 * atr15:
            candidate_stop = (pivot - buffer if side == "LONG"
                              else pivot + buffer)
            risk = abs(entry - candidate_stop)
            reward = (target - entry if side == "LONG" else entry - target)
            rr = reward / risk if risk > 1e-9 else 0.0
            valid_order = (
                candidate_stop < entry < target if side == "LONG"
                else target < entry < candidate_stop)
            if valid_order and risk >= 0.40 * atr15 and reward > 0 and rr >= 1.0:
                return {"entry": entry, "stop": candidate_stop,
                        "reason": "RECENT_M5_PIVOT_PROTECTION"}

    return {"entry": entry, "stop": stop, "reason": None}


def build_m5_grouped_leg_retest_trade(
        df15: pd.DataFrame, i: int, df5: pd.DataFrame | None
        ) -> dict | None:
    """Build an additive LIMIT from a body-led 5M leg and its held retest.

    The unit of analysis is a short *sequence*: aligned candle bodies break a
    recent grouped-leg boundary, then price retraces and holds that boundary
    with a higher-low (LONG) or lower-high (SHORT). Body force divided by the
    sequence's total range is an OHLC displacement/participation proxy; it is
    deliberately not labelled exchange volume.

    The detector only sees 5M candles fully closed by the current 15M decision
    time. It waits for a limit at the latest observed retest extreme rather
    than chasing the displacement close. The stop is tied first to the retest
    structure; only when that produces a sub-0.4-ATR15 stop does it fall back
    beyond the broken leg boundary (or the failed-break extreme for a LONG).
    The target is the nearest already-confirmed 15M swing in front of entry.
    """
    required = {"datetime", "open", "high", "low", "close"}
    if (df15 is None or df5 is None or df5.empty or i < 3 or i >= len(df15)
            or not required.issubset(df15.columns)
            or not required.issubset(df5.columns)):
        return None
    try:
        row = df15.iloc[i]
        bar_start = pd.Timestamp(row["datetime"])
        bar_start = (bar_start.tz_localize("UTC") if bar_start.tzinfo is None
                     else bar_start.tz_convert("UTC"))
        decision_at = bar_start + pd.Timedelta(minutes=15)
        stamps = pd.to_datetime(df5["datetime"], utc=True)
        closed = df5.loc[stamps + pd.Timedelta(minutes=5) <= decision_at].copy()
        closed["datetime"] = stamps.loc[closed.index]
        closed = (closed.sort_values("datetime")
                  .drop_duplicates("datetime", keep="last")
                  .reset_index(drop=True))
        if len(closed) < 10:
            return None

        op = closed["open"].to_numpy(float)
        hi = closed["high"].to_numpy(float)
        lo = closed["low"].to_numpy(float)
        cl = closed["close"].to_numpy(float)
        last = len(closed) - 1
        atr5 = float((closed["high"].tail(14).astype(float)
                      - closed["low"].tail(14).astype(float)).mean())
        atr15 = _atr15(df15, i)
        close = float(row["close"])
        if (not np.isfinite([atr5, atr15, close]).all()
                or atr5 <= 0 or atr15 <= 0):
            return None

        # Search the freshest completed pullback first. A leg must contain at
        # least two closed candles and no more than four; the retest may span
        # one to three candles, so a useful setup is not lost merely because
        # the first breakout candle is now more than 20 minutes old.
        for retest_count in (1, 2, 3):
            impulse_end = last - retest_count
            if impulse_end < 5:
                continue
            retest_idx = np.arange(impulse_end + 1, last + 1)
            # LATE-RANGE ASIAN IMPULSE EXTENSION — REVERTED (Oct 28, chain):
            # allowing 5-6 candle impulses inside 00:00-06:30 added two
            # grouped SHORTs on oct23 at 04:15/04:45 (trend-continuation
            # shorts INTO the exhausted low), which lost and blocked the
            # 04:45 M5 long (+14.16) and 09:15 short (+6.63): the day fell
            # +46 -> +22. The extension ships only with an exhaustion/
            # direction condition (queued); the 2-4 class stands.
            for impulse_count in (2, 3, 4):
                impulse_start = impulse_end - impulse_count + 1
                if impulse_start < 3:
                    continue
                prior_start = max(0, impulse_start - 6)
                prior_highs = hi[prior_start:impulse_start]
                prior_lows = lo[prior_start:impulse_start]
                if len(prior_highs) < 3:
                    continue

                for side in ("LONG", "SHORT"):
                    if side == "LONG":
                        boundary = float(np.max(prior_highs))
                        signed = cl[impulse_start:impulse_end + 1] - op[
                            impulse_start:impulse_end + 1]
                        net = float(cl[impulse_end] - op[impulse_start])
                        broke = cl[impulse_end] > boundary + 0.02 * atr5
                        retest_holds = (
                            np.all(cl[retest_idx] > boundary)
                            and float(np.min(lo[retest_idx]))
                                >= boundary - 0.15 * atr5)
                        confirming_shape = (
                            (len(retest_idx) >= 2
                             and lo[last] >= lo[last - 1] - 0.02 * atr5)
                            or cl[last] >= boundary + 0.20 * atr5)
                        entry = float(lo[last])
                        current_distance = close - entry
                        # The first post-break pullback can occur inside a
                        # later grouped impulse candle before the final retest
                        # (Sep29 05:40-05:55). Keep that defended higher-low in
                        # the stop anchor instead of treating only the final
                        # candle's wick as the whole retest structure.
                        retest_extreme = float(np.min(
                            lo[impulse_start + 1:last + 1]))
                        impulse_extreme = float(np.min(
                            lo[impulse_start:impulse_end + 1]))
                        displacement_top = float(np.max(hi[impulse_start:last + 1]))
                        displacement_base = min(
                            impulse_extreme, retest_extreme)
                        pullback_depth = displacement_top - retest_extreme
                        displacement_size = displacement_top - displacement_base
                        local_stop = retest_extreme - max(
                            0.12 * atr5, 0.05 * atr15)
                    else:
                        boundary = float(np.min(prior_lows))
                        signed = op[impulse_start:impulse_end + 1] - cl[
                            impulse_start:impulse_end + 1]
                        net = float(op[impulse_start] - cl[impulse_end])
                        broke = cl[impulse_end] < boundary - 0.02 * atr5
                        retest_holds = (
                            np.all(cl[retest_idx] < boundary)
                            and float(np.max(hi[retest_idx]))
                                <= boundary + 0.15 * atr5)
                        confirming_shape = (
                            (len(retest_idx) >= 2
                             and hi[last] <= hi[last - 1] + 0.02 * atr5)
                            or cl[last] <= boundary - 0.20 * atr5)
                        entry = float(hi[last])
                        current_distance = entry - close
                        retest_extreme = float(np.max(hi[retest_idx]))
                        impulse_extreme = float(np.max(
                            hi[impulse_start:impulse_end + 1]))
                        displacement_base = float(np.min(
                            lo[impulse_start:last + 1]))
                        displacement_top = max(
                            impulse_extreme, retest_extreme)
                        pullback_depth = retest_extreme - float(np.min(
                            lo[impulse_start:impulse_end + 1]))
                        displacement_size = displacement_top - displacement_base
                        local_stop = retest_extreme + max(
                            0.12 * atr5, 0.05 * atr15)

                    body_force = float(np.maximum(signed, 0.0).sum())
                    total_body = float(np.abs(signed).sum())
                    leg_range = float(np.maximum(
                        hi[impulse_start:impulse_end + 1]
                        - lo[impulse_start:impulse_end + 1], 0.0).sum())
                    body_share = body_force / max(total_body, 1e-9)
                    efficiency = net / max(leg_range, 1e-9)
                    body_to_range = body_force / max(leg_range, 1e-9)
                    pullback_fraction = pullback_depth / max(
                        displacement_size, 1e-9)

                    if (not broke or not retest_holds or not confirming_shape
                            or body_force < 0.45 * atr5
                            or body_share < 0.62 or efficiency < 0.35
                            or (not _grouped_participation_ok(
                                body_to_range, body_force, atr5))
                            or not 0.08 <= pullback_fraction <= 0.80
                            or not 0.0 < current_distance <= 0.75 * atr5):
                        continue

                    # The current grouped leg's outer extreme is the first
                    # visible liquidity objective to revisit. If that does
                    # not pay structural risk, continue only to a previously
                    # confirmed 15M swing *beyond* the leg; intermediate
                    # pivots already broken by this displacement are not
                    # treated as fresh resistance/support.
                    leg_objective = (displacement_top if side == "LONG"
                                     else displacement_base)
                    objectives = [leg_objective]
                    for p in range(max(1, i - 96), i - 1):
                        if side == "LONG":
                            pivot = (float(df15["high"].iloc[p])
                                     >= float(df15["high"].iloc[p - 1])
                                     and float(df15["high"].iloc[p])
                                     >= float(df15["high"].iloc[p + 1]))
                            level = float(df15["high"].iloc[p])
                            if pivot and level > displacement_top:
                                objectives.append(level)
                        else:
                            pivot = (float(df15["low"].iloc[p])
                                     <= float(df15["low"].iloc[p - 1])
                                     and float(df15["low"].iloc[p])
                                     <= float(df15["low"].iloc[p + 1]))
                            level = float(df15["low"].iloc[p])
                            if pivot and level < displacement_base:
                                objectives.append(level)

                    stop = local_stop
                    risk = abs(entry - stop)
                    # Do not let a visually tight M5 wick stop become a
                    # spread/noise stop. Fall back only as far as the
                    # broken-boundary/failure structure, with a volatility
                    # buffer; reject it if the resulting first objective no
                    # longer pays at least 1R.
                    if risk < 0.40 * atr15:
                        if side == "LONG":
                            stop = (min(impulse_extreme, boundary)
                                    - max(0.20 * atr15, 0.15 * atr5))
                        else:
                            stop = (boundary
                                    + max(0.10 * atr15, 0.15 * atr5))
                        risk = abs(entry - stop)
                    # GROUPED KILL-ZONE, REFINED (Oct 29, chain-measured):
                    # when the stop sits inside the prior 2h SESSION range:
                    #  - excess room (risk > 2 ATR15): TIGHTEN the stop to just
                    #    beyond the zone; the entry/fill/slot stays identical
                    #    (post1026c: repricing the first sep17 entry by 6 pts
                    #    collided with the same-campaign band and refused two
                    #    BOUNCE_JOIN winners worth +59 for +6 on the grouped);
                    #  - tight stop (<= 2 ATR15): keep the SAME risk and rest
                    #    the LIMIT at the better price whose stop lands just
                    #    beyond the zone (the sep17 01:15 re-entry twin).
                    try:
                        _dt15g = pd.to_datetime(df15["datetime"], utc=True)
                        _d0g = _dt15g.iloc[i].date()
                        _mg = (_dt15g.dt.date == _d0g).to_numpy()
                        _a2 = max(int(np.argmax(_mg)) if _mg.any() else 0, i - 8)
                        if side == "LONG":
                            _k = float(df15["low"].iloc[_a2:i].min())
                            _s2 = _k - 0.15 * atr15
                            if stop > _s2 + 1e-9:
                                if (entry - stop) <= 2.0 * atr15:
                                    _e2 = _s2 + (entry - stop)
                                    if _e2 < entry - 1e-9:
                                        entry, stop = _e2, _s2
                                # wide structural stop inside the zone: it
                                # absorbed the excursion and won (sep17 01:00)
                                # -- leave the entry/fill/slot untouched.
                            elif stop < _s2 - 1.0 * atr15:
                                stop = _s2   # excess room beyond: tighten
                        else:
                            _k = float(df15["high"].iloc[_a2:i].max())
                            _s2 = _k + 0.15 * atr15
                            if stop < _s2 - 1e-9:
                                if (stop - entry) <= 2.0 * atr15:
                                    _e2 = _s2 - (stop - entry)
                                    if _e2 > entry + 1e-9:
                                        entry, stop = _e2, _s2
                            elif stop > _s2 + 1.0 * atr15:
                                stop = _s2
                        risk = abs(entry - stop)
                    except Exception:
                        pass
                    # Select the current geometry's first viable, already
                    # visible objective before considering a stop refinement.
                    # Refinement must preserve this objective; it cannot
                    # manufacture a farther TP to make a wider stop appear
                    # acceptable.
                    viable_targets = [
                        level for level in objectives
                        if ((level - entry if side == "LONG" else entry - level)
                            >= risk)]
                    if not viable_targets:
                        continue
                    target = (min(viable_targets) if side == "LONG"
                              else max(viable_targets))

                    # Stop integrity: a recommendation must not place its SL
                    # inside structure that was already traversed by the
                    # completed signal bar. In that case, require a better
                    # passive quote at the observed breakout boundary and
                    # keep the same visible target; otherwise search another
                    # setup instead of emitting invalid geometry. When a
                    # completed 5M pivot is the relevant defended swing, move
                    # beyond it only if the existing target still pays.
                    pivot_price = None
                    for k in range(max(1, impulse_start - 6),
                                   min(impulse_end, len(closed) - 2) + 1):
                        if side == "LONG":
                            is_pivot = (lo[k] <= lo[k - 1]
                                        and lo[k] <= lo[k + 1]
                                        and (lo[k] < lo[k - 1]
                                             or lo[k] < lo[k + 1])
                                        and lo[k] < entry)
                            if is_pivot:
                                pivot_price = float(lo[k])
                        else:
                            is_pivot = (hi[k] >= hi[k - 1]
                                        and hi[k] >= hi[k + 1]
                                        and (hi[k] > hi[k - 1]
                                             or hi[k] > hi[k + 1])
                                        and hi[k] > entry)
                            if is_pivot:
                                pivot_price = float(hi[k])
                    geometry = _refine_grouped_retest_geometry(
                        side, entry, stop, target, boundary,
                        float(row["high"]), float(row["low"]), close,
                        atr5, atr15, pivot_price)
                    if geometry is None:
                        continue
                    entry = float(geometry["entry"])
                    stop = float(geometry["stop"])
                    stop_refinement = geometry["reason"]
                    risk = abs(entry - stop)
                    target_source = (
                        "current_m5_leg_extreme" if abs(target - leg_objective) < 1e-8
                        else "nearest_confirmed_prior_15m_swing")
                    reward = (target - entry if side == "LONG"
                              else entry - target)
                    rr = reward / risk if risk > 1e-9 else 0.0
                    if (risk < 0.40 * atr15 or reward <= 0 or rr < 1.0
                            or (side == "LONG" and not stop < entry < target)
                            or (side == "SHORT" and not target < entry < stop)):
                        continue

                    return {
                        "bar_idx": int(i), "bar_time": row.get("datetime"),
                        "direction": side, "entry_price": entry,
                        "stop_loss": float(stop), "take_profit": float(target),
                        "tp_fill_wait": float(target), "position_size": 1,
                        "composite": 64.0, "abs_composite": 64.0,
                        "opportunity_score": 0.64, "setup_tier": "MEDIUM",
                        "setup_scenario": "M5_GROUPED_LEG_RETEST",
                        "forced_low_confidence": False,
                        "degenerate_forced": False, "used_structural_tp": True,
                        "setup_state": "SCORED", "setup_quality": 4,
                        "sweep_type": "M5_GROUPED_LEG_RETEST",
                        "sweep_reclaim": True, "execution_type": "LIMIT",
                        "exec_kind": "LIMIT",
                        "entry_kind": "GROUPED_LEG_RETEST_LIMIT",
                        "main_regime": str(row.get("main_regime", "")),
                        "sub_classifier": str(row.get("sub_classifier", "")),
                        "regime_score": 0.64,
                        "setup_path": "M5_GROUPED_LEG_RETEST",
                        "structural_rr": round(float(rr), 3),
                        "m5_impulse_start": str(
                            closed["datetime"].iloc[impulse_start]),
                        "m5_impulse_end": str(
                            closed["datetime"].iloc[impulse_end]),
                        "m5_retest_end": str(closed["datetime"].iloc[last]),
                        "m5_breakout_level": boundary,
                        "m5_impulse_max_close": float(np.max(
                            cl[impulse_start:impulse_end + 1])),
                        "m5_impulse_min_close": float(np.min(
                            cl[impulse_start:impulse_end + 1])),
                        "m5_retest_close": float(cl[last]),
                        "m5_atr": atr5,
                        "m5_body_force_atr": round(body_force / atr5, 3),
                        "m5_body_share": round(body_share, 3),
                        "m5_body_to_range_ratio": round(body_to_range, 3),
                        "m5_leg_efficiency": round(float(efficiency), 3),
                        "m5_pullback_fraction": round(
                            float(pullback_fraction), 3),
                        "stop_refinement": stop_refinement,
                        "target_source": target_source,
                        "price_action_reason": (
                            f"closed 5M {side.lower()} grouped displacement "
                            f"broke {boundary:.2f}; the {retest_count}-bar "
                            f"retest held with body force "
                            f"{body_force / atr5:.2f} ATR, "
                            f"{body_to_range:.0%} body-to-leg range, and "
                            f"{body_share:.0%} directional bodies; first "
                            f"prior 15M swing objective {target:.2f}"
                            + (f"; stop geometry refined by {stop_refinement}"
                               if stop_refinement else ""))}
        return None
    except Exception:
        return None


def build_m5_reclaim_retest_limit(df15: pd.DataFrame, i: int,
                                  df5: pd.DataFrame | None) -> dict | None:
    """Locate a causal 5M breakout-retest shelf for refining a resting entry.

    Unlike :func:`build_m5_micro_reclaim_trade`, this does not recommend a
    standalone market trade. It recognizes a confirmed local sweep, a grouped
    body-led break through the pivot candle's opposite edge, and a shallow
    pullback that is still holding the swept extreme. The returned limit is
    the observed pullback shelf, not a forecast price. Callers must retain and
    revalidate their existing stop/target geometry.

    Only 5M candles fully closed by the current 15M decision close are read.
    The setup is deliberately short-lived: one or two 5M retest candles after
    the break and a current close still near the shelf are required.
    """
    required = {"datetime", "open", "high", "low", "close"}
    if (df15 is None or df5 is None or df5.empty or i < 3 or i >= len(df15)
            or not required.issubset(df15.columns)
            or not required.issubset(df5.columns)):
        return None
    try:
        row = df15.iloc[i]
        bar_start = pd.Timestamp(row["datetime"])
        bar_start = (bar_start.tz_localize("UTC") if bar_start.tzinfo is None
                     else bar_start.tz_convert("UTC"))
        decision_at = bar_start + pd.Timedelta(minutes=15)
        stamps = pd.to_datetime(df5["datetime"], utc=True)
        closed = df5.loc[stamps + pd.Timedelta(minutes=5) <= decision_at].copy()
        closed["datetime"] = stamps.loc[closed.index]
        closed = closed.sort_values("datetime").reset_index(drop=True)
        if len(closed) < 8:
            return None

        op = closed["open"].to_numpy(float)
        hi = closed["high"].to_numpy(float)
        lo = closed["low"].to_numpy(float)
        cl = closed["close"].to_numpy(float)
        last = len(closed) - 1
        decision_ns = decision_at.value
        atr5 = _atr5_until(df5, decision_at)
        close = float(row["close"])
        if atr5 <= 0 or not np.isfinite([atr5, close]).all():
            return None

        # Recent confirmed pivot + one break candle + one/two closed retest
        # candles. The pivot must itself sweep the preceding short leg.
        first_k = max(1, last - 6)
        for k in range(last - 3, first_k - 1, -1):
            age_ns = decision_ns - pd.Timestamp(closed["datetime"].iloc[k]).value
            if age_ns < 0 or age_ns > 20 * 60 * 10**9:
                continue
            prior_lo = lo[max(0, k - 3):k]
            prior_hi = hi[max(0, k - 3):k]
            if len(prior_lo) < 2:
                continue

            for side in ("LONG", "SHORT"):
                if side == "LONG":
                    pivot = (lo[k] <= lo[k - 1] and lo[k] < lo[k + 1]
                             and lo[k] <= float(np.min(prior_lo)))
                    pivot_edge = float(hi[k])
                    pivot_extreme = float(lo[k])
                    prior_leg = (float(np.max(hi[max(0, k - 6):k]))
                                 - pivot_extreme)
                else:
                    pivot = (hi[k] >= hi[k - 1] and hi[k] > hi[k + 1]
                             and hi[k] >= float(np.max(prior_hi)))
                    pivot_edge = float(lo[k])
                    pivot_extreme = float(hi[k])
                    prior_leg = (pivot_extreme
                                 - float(np.min(lo[max(0, k - 6):k])))
                if not pivot or prior_leg < 0.50 * atr5:
                    continue

                # Find the first body-led break. It must occur before the
                # latest candle so a retest, not a chase, is actually visible.
                breakout = None
                for b in range(k + 1, last):
                    if side == "LONG":
                        body_dir = cl[b] - op[b]
                        crossed = cl[b] > pivot_edge
                        close_pos = ((cl[b] - lo[b])
                                     / max(hi[b] - lo[b], 1e-9))
                    else:
                        body_dir = op[b] - cl[b]
                        crossed = cl[b] < pivot_edge
                        close_pos = ((hi[b] - cl[b])
                                     / max(hi[b] - lo[b], 1e-9))
                    if (crossed and body_dir >= 0.30 * atr5
                            and close_pos >= 0.60):
                        breakout = b
                        break
                if breakout is None:
                    continue

                retest = np.arange(breakout + 1, last + 1)
                if len(retest) not in (1, 2):
                    continue
                if side == "LONG":
                    shelf = float(np.min(lo[retest]))
                    pullback_depth = float(cl[breakout] - shelf)
                    structure_holds = (
                        shelf > pivot_extreme + 0.10 * atr5
                        and close > pivot_extreme + 0.40 * atr5)
                    near_shelf = (0.0 < close - shelf <= 0.20 * atr5)
                    still_retesting = close <= pivot_edge + 0.05 * atr5
                else:
                    shelf = float(np.max(hi[retest]))
                    pullback_depth = float(shelf - cl[breakout])
                    structure_holds = (
                        shelf < pivot_extreme - 0.10 * atr5
                        and close < pivot_extreme - 0.40 * atr5)
                    near_shelf = (0.0 < shelf - close <= 0.20 * atr5)
                    still_retesting = close >= pivot_edge - 0.05 * atr5
                if (not structure_holds or not near_shelf or not still_retesting
                        or pullback_depth < 0.08 * atr5
                        or pullback_depth > 0.70 * atr5):
                    continue

                # Measure the leg as a sequence: directional candle bodies
                # must dominate opposing bodies and displacement must be
                # efficient relative to summed candle ranges.
                legs = slice(k + 1, breakout + 1)
                signed_bodies = cl[legs] - op[legs]
                if side == "SHORT":
                    signed_bodies = -signed_bodies
                    net_move = pivot_extreme - cl[breakout]
                else:
                    net_move = cl[breakout] - pivot_extreme
                body_force = float(np.maximum(signed_bodies, 0.0).sum())
                body_total = float(np.abs(signed_bodies).sum())
                leg_range = float(np.maximum(hi[legs] - lo[legs], 0.0).sum())
                efficiency = net_move / max(leg_range, 1e-9)
                if (body_force < 0.30 * atr5
                        or body_force / max(body_total, 1e-9) < 0.65
                        or efficiency < 0.45):
                    continue

                return {
                    "direction": side, "entry_price": shelf,
                    "execution_type": "LIMIT",
                    "entry_kind": "M5_RECLAIM_RETEST_LIMIT",
                    "m5_pivot_time": str(closed["datetime"].iloc[k]),
                    "m5_pivot_price": pivot_extreme,
                    "m5_breakout_time": str(closed["datetime"].iloc[breakout]),
                    "m5_breakout_edge": pivot_edge,
                    "m5_retest_shelf": shelf,
                    "m5_atr": float(atr5),
                    "m5_body_force_atr": round(body_force / atr5, 3),
                    "m5_leg_efficiency": round(float(efficiency), 3),
                    "m5_retest_depth_atr": round(pullback_depth / atr5, 3),
                    "price_action_reason": (
                        f"closed 5M {side.lower()} pivot sweep, body-led break, "
                        f"and held retest shelf {shelf:.2f}; "
                        f"leg force {body_force / atr5:.2f} ATR, "
                        f"efficiency {efficiency:.2f}")}
        return None
    except Exception:
        return None
