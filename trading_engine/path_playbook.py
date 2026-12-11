"""
path_playbook.py — per-path, per-scenario rules.

The audit (path_audit.py, 94 raw signals across four tapes) does not say "these
paths are bad". It says each path is good in one state and bad in another:

  AV_SWEEP              TRENDING_DOWN 2/2 +48.94 | RANGING 0/5 -50.78
                        range_mid 0/3 -39.23     | CHOP leg 1/7 -34.60
  M5_MICRO_RECLAIM      counter-trend 3/5 +26.46 | with-trend 1/4 -24.19
  M5_TREND_CONT         RANGING 2/4 +12.43       | with-trend 1/6  -6.41
  M5_GROUPED_LEG_RETEST 0/7 in every state, -16.36
  RANGE_FILL            0/4, never good          | range_mid 0/2 -14.27
  BOUNCE_JOIN           CHOP/mid 46.7% +119.19   | DECELERATING_EXHAUSTING 0/2

So each path gets its own premise test, expressed in the state that was
actually true at the decision bar. A rule either lets the path play in the
state its premise describes, or holds it back where the premise is absent --
it never changes a path that is working.

Every rule is its own switch (one env var each), so it can be ablated alone,
and every rule that fires records `playbook` on the trade so the signal carries
its own justification.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from .entry_style import dealing_range_position, leg_state
from .regime_arm import idm_present, sequence_stage


def _rescue(trade: dict, df: pd.DataFrame, i: int) -> Optional[dict]:
    """Re-express a blocked range/sweep idea at the edge instead of refusing it.

    Only when ATLAS_RESCUE is on; if no valid edge geometry comes back, the
    block stands.
    """
    if not _sw("ATLAS_RESCUE"):
        return None
    try:
        from .path_variant import rescue_at_edge
        out = rescue_at_edge(trade, df, i)
        if out is not None:
            out["playbook"] = (str(out.get("variant", "RESCUE")) +
                               " | blocked at the original price")
        return out
    except Exception:
        return None


def _sw(name: str, default: str = "0") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def _atr(df: pd.DataFrame, i: int) -> float:
    try:
        a = float(df["atr"].iloc[i])
    except Exception:
        a = float("nan")
    if not np.isfinite(a) or a <= 0:
        seg = df.iloc[max(0, i - 13):i + 1]
        a = float((seg["high"] - seg["low"]).mean())
    return max(float(a), 1e-9)


def _trend(df: pd.DataFrame, i: int) -> str:
    mode = str(df["mkt_mode"].iloc[i]) if "mkt_mode" in df.columns else ""
    if "UP" in mode:
        return "LONG"
    if "DOWN" in mode:
        return "SHORT"
    return "RANGE"


def _sub(df: pd.DataFrame, i: int) -> str:
    return str(df["sub_classifier"].iloc[i]) if "sub_classifier" in df.columns else ""


def _sweep_recent(df: pd.DataFrame, i: int, direction: str, look: int = 6) -> bool:
    """Did price take out a prior extreme in the trade's favour just before the
    signal? That is the liquidity event a sweep/reclaim path rests on."""
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    if i < look + 3:
        return False
    if direction == "LONG":
        prior = float(L[i - look - 2:i - 1].min())
        return bool(np.any(L[max(1, i - look):i + 1] <= prior))
    prior = float(H[i - look - 2:i - 1].max())
    return bool(np.any(H[max(1, i - look):i + 1] >= prior))


def _tag(trade: dict, rule: str, note: str) -> dict:
    out = dict(trade)
    out["playbook"] = f"{rule}: {note}"
    return out


# ── 1. AV_SWEEP ───────────────────────────────────────────────────────────
# A sweep is a reversal off liquidity sitting at an extreme. Mid-range there is
# no extreme to sweep, and in a CHOP leg the "sweep" is just noise. When a trend
# exists the sweep only pays as a WITH-trend continuation sweep -- the audit's
# two winners were both TRENDING_DOWN.
def pb_av_sweep(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "AV_SWEEP":
        return trade
    # ON by default: net +12.95 across the four tapes on top of the accepted
    # set (Nov 9-10 +14.12, Nov 12-13 +18.28, Sep 8 -19.45, Nov 16-20 flat).
    if not _sw("ATLAS_PB_AV_SWEEP", "1"):
        return trade
    d = str(trade.get("direction", "")).upper()
    pos = dealing_range_position(df, i)
    leg = leg_state(df, i)["kind"]
    trend = _trend(df, i)
    if leg == "CHOP" and 0.35 <= pos <= 0.65:
        # 0/3 in exactly this state -- but the idea is a sweep of an EDGE, so
        # take it there if the edge is within reach rather than refusing.
        # TAPE CHECK before refusing (Nov 17 00:00): the dealing range is
        # redrawn AFTER a spike -- 23:45 ran a +10.85 body above the
        # overnight range top and 00:00 closed back inside.  The position
        # print reads 0.5 but the actual edge WAS just swept and rejected,
        # which is the liquidity event this path trades.  Refuse only the
        # true mid-range chop where no sweep event fired; a fresh
        # `_sweep_recent` event keeps the trade.
        if _sweep_recent(df, i, d):
            return _tag(trade, "AV_SWEEP",
                        f"leg={leg} pos={pos:.2f} trend={trend} "
                        "fresh_sweep_mid_range")
        return _rescue(trade, df, i)
    if trend not in ("RANGE", "LONG", "SHORT"):
        trend = "RANGE"
    if trend != "RANGE" and d != trend and not _sweep_recent(df, i, d):
        return None
    return _tag(trade, "AV_SWEEP", f"leg={leg} pos={pos:.2f} trend={trend}")


# ── 2. M5_MICRO_RECLAIM ───────────────────────────────────────────────────
# A reclaim is the trade of a FAILED break: price took liquidity, failed, and
# reclaimed the level. With the trend it is not a reclaim, it is a continuation
# in disguise and needs its own sweep to be a real entry. Counter-trend it is
# the path's actual premise and is left alone (3/5, +26.46).
def pb_micro_reclaim(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "M5_MICRO_RECLAIM":
        return trade
    # OFF: the state it describes is real (with-trend reclaim is 1/4, -24.19)
    # but vetoing it threw away the Nov 9-10 reclaim that stop clearance turns
    # into a +6.72R winner: on top of the accepted set it cost -53.33 there and
    # -4.62 on Sep 8. Premise recorded, mechanism not shipped.
    if not _sw("ATLAS_PB_MICRO_RECLAIM"):
        return trade
    d = str(trade.get("direction", "")).upper()
    trend = _trend(df, i)
    if trend == "RANGE" or trend != d:
        return trade
    if not _sweep_recent(df, i, d):
        return None                       # 1/4 with-trend, no fresh sweep
    return _tag(trade, "M5_MICRO_RECLAIM", "with-trend reclaim on a fresh sweep")


# ── 3. M5_TREND_CONT ──────────────────────────────────────────────────────
# Continuation needs the break to still be defended (BOS -> retest held) or an
# inducement already taken. With-trend it was 1/6: those were entries after the
# leg had run, with nothing left to defend.
def pb_trend_cont(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "M5_TREND_CONT":
        return trade
    # OFF: correct premise, no measured effect on any of the four tapes
    # (0.00 change everywhere), so there is nothing to justify shipping it.
    if not _sw("ATLAS_PB_TREND_CONT"):
        return trade
    d = str(trade.get("direction", "")).upper()
    seq = sequence_stage(df, i, d)
    if seq["stage"] == "BOS_RETEST_HELD" or idm_present(df, i, d):
        return _tag(trade, "M5_TREND_CONT", f"seq={seq['stage']}")
    return None


# ── 4. M5_GROUPED_LEG_RETEST ──────────────────────────────────────────────
# 0/7 in every state, -16.36: a leg retest quoted while the leg is still
# extending has no retest to take. Require the break to already be defended.
def pb_leg_retest(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "M5_GROUPED_LEG_RETEST":
        return trade
    # ON by default: +8.97 (Nov 16-20) and +8.48 (Nov 9-10), neutral on the
    # calm tapes, and it removes a path that had no winning sample anywhere.
    if not _sw("ATLAS_PB_LEG_RETEST", "1"):
        return trade
    d = str(trade.get("direction", "")).upper()
    seq = sequence_stage(df, i, d)
    if seq["stage"] != "BOS_RETEST_HELD":
        return None
    return _tag(trade, "M5_GROUPED_LEG_RETEST", f"seq={seq['stage']} lvl={seq['level']}")


# ── 5. RANGE_FILL ─────────────────────────────────────────────────────────
# 0/4, -14.27, and its mid-range samples are 0/2. A range fill is an entry at
# the edge of a range; anywhere else it is a fade into the middle.
def pb_range_fill(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "RANGE_FILL":
        return trade
    # ON by default: +3.09 on Sep 8 (DD 2.00 -> 1.00), neutral elsewhere.
    if not _sw("ATLAS_PB_RANGE_FILL", "1"):
        return trade
    pos = dealing_range_position(df, i)
    if 0.20 <= pos <= 0.80:
        rescued = _rescue(trade, df, i)
        return rescued
    return _tag(trade, "RANGE_FILL", f"pos={pos:.2f} at the range edge")


# ── 6. BOUNCE_JOIN ────────────────────────────────────────────────────────
# Joining a bounce needs something to bounce FROM. DECELERATING_EXHAUSTING is
# the state where the move has already spent itself (0/2, -27.74).
def pb_bounce_join(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    if trade is None or str(trade.get("setup_path", "")) != "BOUNCE_JOIN":
        return trade
    # ON by default: +28.82 on Nov 16-20 with DD 3.11 -> 2.11, neutral on the
    # other three tapes.
    if not _sw("ATLAS_PB_BOUNCE_JOIN", "1"):
        return trade
    sub = _sub(df, i)
    if "DECELERATING" in sub and "EXHAUST" in sub:
        return None
    return _tag(trade, "BOUNCE_JOIN", f"sub={sub}")


RULES = (
    ("ATLAS_PB_AV_SWEEP", pb_av_sweep),
    ("ATLAS_PB_MICRO_RECLAIM", pb_micro_reclaim),
    ("ATLAS_PB_TREND_CONT", pb_trend_cont),
    ("ATLAS_PB_LEG_RETEST", pb_leg_retest),
    ("ATLAS_PB_RANGE_FILL", pb_range_fill),
    ("ATLAS_PB_BOUNCE_JOIN", pb_bounce_join),
)


def apply(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Run every enabled path rule; the first rule that rejects wins."""
    if trade is None:
        return trade
    for _name, fn in RULES:
        trade = fn(trade, df, i)
        if trade is None:
            return None
    return trade
