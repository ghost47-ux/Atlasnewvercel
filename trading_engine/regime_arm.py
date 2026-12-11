"""
regime_arm.py — price-action / regime arming for the named underperformers.

Diagnosis (16-20 Nov, live-shaped, P0 on):

  CRT_RANGE            4 signals, 0 winners. Fired in TRENDING_DOWN /
                       ACCELERATING every time. CRT is a range pattern; an
                       accelerating trend is expanding the range it depends on.
  M5_GROUPED_LEG_RETEST 4 signals, 1 fill. A "leg retest" quoted while the leg
                       is still extending — the retest never comes.
  M5_TREND_CONT        4 signals, 1 win. Continuation taken after the leg has
                       already extended, at the point where the pullback is due.
  AV_SWEEP             1 TP / 1 flat. Counter-trend A/V in a trending regime,
                       taken without a fresh sweep behind it.

The common cause is not a threshold: each setup is being armed in a market state
that invalidates the premise it rests on. So the repair is a state branch, not a
tighter number:

  * range-retest setups need a range that is being respected;
  * continuation setups need a trend AND a pullback that already happened (IDM);
  * sweeps need to be fresh, and counter-trend sweeps need range or a defended
    level (the rolling open-close level, OCL) behind them.

Every rule below is expressed in ATR / percentile / regime terms, never in
dollars or bar counts tied to a date. Each has its own switch so it can be
ablation-tested alone.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import pandas as pd

# path families — only these are touched; everything else is left alone
RANGE_RETEST_PATHS = {"CRT_RANGE", "RANGE_FILL", "RANGE_FLOOR_RETEST",
                      "RANGE_SWEEP_REJECT"}
CONTINUATION_PATHS = {"M5_TREND_CONT"}
LEG_RETEST_PATHS = {"M5_GROUPED_LEG_RETEST"}
SWEEP_PATHS = {"AV_SWEEP"}

STORY_WINDOW = 8

_RANGE_SUBS = {"COMPRESSION", "CHOPPY_WHIPSAW", "BALANCED_ROTATION", "RANGING"}


def _trace_arm(stage: str, **kw) -> None:
    try:
        path = os.environ.get("ATLAS_TRACE")
        if not path:
            return
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"stage": stage, **kw}) + "\n")
    except Exception:
        pass


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def _atr(df: pd.DataFrame, i: int) -> float:
    a = df["atr"].iloc[i] if "atr" in df.columns else np.nan
    try:
        a = float(a)
    except Exception:
        a = float("nan")
    if not np.isfinite(a) or a <= 0:
        hi = df["high"].iloc[max(0, i - 13):i + 1]
        lo = df["low"].iloc[max(0, i - 13):i + 1]
        a = float((hi - lo).mean())
    return max(float(a), 1e-9)


def _trend_dir(df: pd.DataFrame, i: int) -> str:
    mode = str(df["mkt_mode"].iloc[i]) if "mkt_mode" in df.columns else ""
    if "UP" in mode:
        return "LONG"
    if "DOWN" in mode:
        return "SHORT"
    return "RANGE"


def _regime(df: pd.DataFrame, i: int) -> tuple[str, str]:
    return (str(df["main_regime"].iloc[i]) if "main_regime" in df.columns else "",
            str(df["sub_classifier"].iloc[i]) if "sub_classifier" in df.columns
            else "")


# ── OCL: the rolling open-close level (deck: "hidden base / OCL") ──────────
def ocl_level(df: pd.DataFrame, i: int, n: int = 24) -> Optional[float]:
    """Near edge of the latest usable open/close level (OCL).

    The old implementation averaged 24 candle midpoints. That is not an OCL:
    an OCL is the gap/overlap interface between two consecutive same-colour
    candles. This wrapper keeps the call site stable while delegating to the
    causal zone reader; a used space returns None, so callers stop treating a
    spent level as a live one.
    """
    try:
        from .ocl import latest
        return latest(df, i)
    except Exception:
        return None


# ── IDM: the valid pullback before a continuation is real ─────────────────
def idm_present(df: pd.DataFrame, i: int, direction: str,
                look: int = 24, k: int = 3) -> bool:
    """
    The deck's IDM: a pullback that TAKES a minor swing and then structure
    resumes. Mechanical form: inside the last `look` bars there is a minor
    swing (k-bar pivot) that price traded through against `direction`, and the
    latest close is back on the `direction` side of it.
    """
    lo = max(k, i - look)
    H, L, C = df["high"].to_numpy(float), df["low"].to_numpy(float), \
        df["close"].to_numpy(float)
    if direction == "SHORT":
        # a minor high was taken out (inducement) then price resumed down
        for j in range(lo, i - k + 1):
            if H[j] >= H[j - k:j + k + 1].max():
                if C[i] < L[j]:
                    return True
        return False
    for j in range(lo, i - k + 1):
        if L[j] <= L[j - k:j + k + 1].min():
            if C[i] > H[j]:
                return True
    return False


def sequence_stage(df: pd.DataFrame, i: int, direction: str,
                   look: int = 48, k: int = 2,
                   tol_atr: float = 0.35) -> dict:
    """
    The deck's entry sequence, in mechanical form: swing -> BOS -> deep retest
    that HOLDS the broken level -> continuation.

    The engine already knows BOS as a per-bar column, but a column cannot say
    whether the retest is still being defended. This reads the tape and answers
    exactly that, self-contained (no swing columns needed):

        stage = BOS_RETEST_HELD   broken level traded back into and closed beyond
                BOS_NO_RETEST     broken, trading away, no pullback yet
                NO_BOS            no break in the lookback
    """
    out = dict(stage="NO_BOS", level=None, retest_atr=None)
    if i < 2 * k + 2:
        return out
    a = _atr(df, i)
    H = df["high"].to_numpy(float); L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    lo = max(k, i - look)
    lvl = None
    if direction == "LONG":
        for j in range(i - 1, lo - 1, -1):
            if H[j] >= H[j - k:j + k + 1].max():
                lvl = float(H[j]); brk = j; break
    else:
        for j in range(i - 1, lo - 1, -1):
            if L[j] <= L[j - k:j + k + 1].min():
                lvl = float(L[j]); brk = j; break
    if lvl is None:
        return out
    out["level"] = round(lvl, 2)
    after = C[brk + 1:i + 1]
    broke = bool(np.any(after > lvl) if direction == "LONG" else np.any(after < lvl))
    if not broke:
        return out
    # did price come back to the level and close back on the break side?
    seg_lo = L[brk + 1:i + 1]; seg_hi = H[brk + 1:i + 1]
    if direction == "LONG":
        touched = bool(np.any(seg_lo <= lvl + tol_atr * a))
        held = touched and C[i] > lvl
    else:
        touched = bool(np.any(seg_hi >= lvl - tol_atr * a))
        held = touched and C[i] < lvl
    out["stage"] = "BOS_RETEST_HELD" if held else "BOS_NO_RETEST"
    if touched:
        d = abs(float(L[brk + 1:i + 1].min() - lvl)) if direction == "LONG" \
            else abs(float(H[brk + 1:i + 1].max() - lvl))
        out["retest_atr"] = round(d / a, 2)
    return out


def extension_atr(df: pd.DataFrame, i: int, direction: str,
                  look: int = 16) -> float:
    """How far the current close already is from the extreme it is chasing."""
    a = _atr(df, i)
    lo = max(0, i - look)
    if direction == "SHORT":
        return float((df["low"].iloc[lo:i + 1].min() - df["close"].iloc[i]) * -1 / a)
    return float((df["close"].iloc[i] - df["high"].iloc[lo:i + 1].max()) / a)


# ── QT: 90-minute quarters inside each session ────────────────────────────
# Anchored to the bot's own session labels (documented assumption): Asia opens
# 00:00 UTC, London 07:00, NY AM 12:30, NY PM 17:00. Q1 accumulation,
# Q2 manipulation, Q3 distribution, Q4 continuation/reversal.
SESSION_ANCHORS = (("ASIA", 0), ("LONDON", 7), ("NY_AM", 12.5), ("NY_PM", 17))


def session_quarter(ts: pd.Timestamp) -> tuple[str, int]:
    h = ts.hour + ts.minute / 60.0
    name, anchor, q = "ASIA", 0.0, 1
    for nm, a in SESSION_ANCHORS:
        if h >= a:
            name, anchor = nm, a
    q = int((h - anchor) // 1.5) + 1
    return name, max(1, min(4, q))


# ── STORY: duplicate suppression by leg + stage ───────────────────────────
def story_key(trade: dict, df: pd.DataFrame, i: int) -> tuple:
    """A signal belongs to a leg; two signals on the same leg, same direction,
    are one trade. Leg identity = the recent swing extreme rounded to ATR."""
    a = _atr(df, i)
    d = str(trade.get("direction"))
    seg = df["low"].iloc[max(0, i - 32):i + 1] if d == "SHORT" \
        else df["high"].iloc[max(0, i - 32):i + 1]
    ext = float(seg.max()) if d == "SHORT" else float(seg.min())
    return (d, round(ext / (a * 0.25)) if a else 0)


# ── the arming decision ───────────────────────────────────────────────────
def arm(trade: Optional[dict], df: pd.DataFrame, i: int, memory=None) -> Optional[dict]:
    """Return the trade if the current state supports its premise, else None."""
    if trade is None or df is None:
        return trade
    path = str(trade.get("setup_path", ""))
    direction = str(trade.get("direction", "")).upper()
    main, sub = _regime(df, i)
    trend = _trend_dir(df, i)
    a = _atr(df, i)

    # 1. RANGE-RETEST FAMILY — needs a range that is being respected.
    if path in RANGE_RETEST_PATHS and _sw("ATLAS_ARM_RANGE_RETEST"):
        range_ok = (main == "RANGING") or (sub in _RANGE_SUBS) \
            or (main.startswith("TRENDING") and sub == "DECELERATING")
        if not range_ok:
            # A range retest taken WITH an accelerating trend is not a range
            # trade: it is a continuation retest of the same level.  Dropping
            # it removed the only actionable plan on 2026-11-16 (RANGE_FILL
            # short 3867, stop 3881, target 3836) simply because the regime
            # label was TRENDING.  Re-label the premise, keep the geometry,
            # and let the level/heat judge it.  Counter-trend stays dropped.
            ext = extension_atr(df, i, direction)
            # A resting LIMIT above the market (short) is a retest of a better
            # price, not a chase: extension must not veto it.  The extension
            # gate belongs to MARKET/STOP entries, which pay the current price.
            _kind = str(trade.get("execution_type", trade.get("exec_kind", ""))).upper()
            _retest = "LIMIT" in _kind or not _kind
            trend_ok = (main.startswith("TRENDING") and direction == trend
                        and (_retest or ext <= 1.20))
            if not trend_ok:
                _trace_arm("arm_reject", path=path, main=main, sub=sub,
                           trend=trend, direction=direction,
                           ext=round(float(ext), 2), reason="RANGE_NOT_TREND_ALIGNED")
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"ARM: {path} not armed — range-retest in {main}/{sub}",
                            {"bar": int(i)})
                    except Exception:
                        pass
                return None
            trade = dict(trade)
            trade["setup_path"] = "RECLAIM_CONT"
            trade["path_play"] = "CONTINUATION_RETEST"
            trade["arm_note"] = (
                f"range-retest relabelled continuation: {main}/{sub}, "
                f"direction agrees, extension {ext:.2f} ATR")

    # 2. LEG RETEST — a leg that is still extending has no retest to take.
    if path in LEG_RETEST_PATHS and _sw("ATLAS_ARM_LEG_RETEST", "0"):
        if sub == "ACCELERATING" and main.startswith("TRENDING"):
            return None

    # 3. CONTINUATION — needs a trend AND an inducement already taken, and it
    #    must not be entered after the leg has already run.
    if path in CONTINUATION_PATHS and _sw("ATLAS_ARM_CONT"):
        if trend == "RANGE":
            return None
        if trend != direction:
            return None
        seq = sequence_stage(df, i, direction)
        if _sw("ATLAS_SEQ_RETEST", "0"):
            # the premise of a continuation is that the broken level is being
            # defended. An inducement taken through it is the same evidence.
            if seq["stage"] != "BOS_RETEST_HELD" and not idm_present(df, i, direction):
                if memory is not None:
                    try:
                        memory.log_defect(
                            f"ARM: {path} not armed — no held retest of the break "
                            f"({seq['stage']})", {"bar": int(i)})
                    except Exception:
                        pass
                return None
        elif _sw("ATLAS_IDM") and not idm_present(df, i, direction):
            return None
        if extension_atr(df, i, direction) > 1.0:
            return None

    # 4. SWEEP — must be fresh; counter-trend needs range or a defended OCL.
    if path in SWEEP_PATHS and _sw("ATLAS_ARM_SWEEP", "0"):
        counter = (trend != "RANGE" and direction != trend)
        if counter and main != "RANGING":
            ocl = ocl_level(df, i)
            close = float(df["close"].iloc[i])
            near_ocl = ocl is not None and abs(close - ocl) <= 0.6 * a
            if not near_ocl:
                return None

    # 5. QT — accumulation quarters do not pay for CONTINUATION entries:
    # the doctrine objects to chasing a trend leg right out of
    # accumulation, not to taking a sweep-REACTION.  AV_SWEEP measured the
    # defect: 2026-11-17 00:00 (ASIA q1) a post-spike-rejection SHORT at
    # 3860 ran to 3843 by 01:15 (~1.7R) and the quarter label alone killed
    # it.  Sweep paths keep their tape evidence; only continuation chases
    # stay quarter-gated.
    if _sw("ATLAS_QT_PHASE") and path in CONTINUATION_PATHS:
        try:
            ts = pd.Timestamp(df["datetime"].iloc[i])
            _sess, q = session_quarter(ts)
            if q == 1:
                return None
        except Exception:
            pass

    # 6. STORY — one trade per leg per direction.
    if _sw("ATLAS_STORY_DEDUP") and memory is not None:
        try:
            key = story_key(trade, df, i)
            last = getattr(memory, "_story_last", None)
            if last is not None and last[0] == key and 0 <= i - last[1] < STORY_WINDOW:
                return None
            memory._story_last = (key, i)
        except Exception:
            pass

    trade = dict(trade)
    trade["arm_regime"] = f"{main}/{sub}/{trend}"
    return trade
