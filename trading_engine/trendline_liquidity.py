"""trendline_liquidity.py — Diagonal liquidity detection (Sep 26)
=================================================================

The Liquidity Sweep slide's second pool kind: a diagonal line connecting a
sequence of same-direction swing points (rising lows / falling highs) that
itself acts as a liquidity magnet, separate from horizontal EQH/EQL. A body
close through the diagonal is a sweep event, graded exactly like the
horizontal pool breaks the liquidity engine already scores.

Guardrails:
  * Reuses the swing levels ALREADY on the frame (swing_low_level /
    swing_high_level from perception._add_swings) — no new geometry engine.
  * ATR-relative everywhere: both the fit residual tolerance and the
    recency/price band scale with ATR, never fixed dollars or bars.
  * Body-close break only (the same anti-wick rule as the ChoCH audit) —
    a wick through the diagonal is noise, not a sweep.
  * Continuous 0-1 evidence, never a gate. Consumers weight it (ChoCH S2
    folds it into the approach-sweep read), nothing blocks on it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

try:
    from .config import TRENDLINE_LIQ as _CFG
except Exception:  # pragma: no cover
    _CFG = {}


def _cfg(key: str, default: float) -> float:
    try:
        v = _CFG.get(key, default)
        return float(v)
    except Exception:
        return float(default)


def trendline_liquidity(df: pd.DataFrame, i: int, atr: float,
                        side: str = "LONG") -> dict:
    """Fit a diagonal across the last same-direction swing points and test
    whether bar i's BODY CLOSE broke it.

    side="LONG" : a DOWN-leg into demand — the relevant pool is the rising
                  trendline of PRIOR SWING LOWS (sell-side liquidity resting
                  beneath the diagonal); a body close BELOW it = swept.
    side="SHORT": an UP-leg into supply — falling line of swing HIGHS
                  (buy-side above it); a body close ABOVE it = swept.

    Returns dict(
        score      0-1  sweep evidence (0 = no line / no break)
        line_price the diagonal's price AT BAR i (audit trail; NaN if none)
        breaks     number of body closes through the line in the window
        events     human-readable audit trail
    )
    """
    out = dict(score=0.0, line_price=float("nan"), breaks=0, events=[])
    if df is None or i < 8 or atr <= 0:
        return out
    try:
        min_pts = int(_cfg("min_points", 3))
        max_bars = int(_cfg("max_window_bars", 40))
        max_res = _cfg("max_resid_atr", 0.35)
        tol_break = _cfg("break_atr", 0.02)

        start = max(0, i - max_bars + 1)
        cl = df["close"].to_numpy(float)
        op = df["open"].to_numpy(float)

        if side == "LONG":
            if "swing_low_level" not in df.columns:
                return out
            sl = df["swing_low_level"].iloc[start:i + 1]
            xs = np.array([j for j in range(len(sl)) if pd.notna(sl.iloc[j])],
                          dtype=float)
            if len(xs) < min_pts:
                return out
            ys = sl.iloc[xs.astype(int)].to_numpy(float)
        else:
            if "swing_high_level" not in df.columns:
                return out
            sh = df["swing_high_level"].iloc[start:i + 1]
            xs = np.array([j for j in range(len(sh)) if pd.notna(sh.iloc[j])],
                          dtype=float)
            if len(xs) < min_pts:
                return out
            ys = sh.iloc[xs.astype(int)].to_numpy(float)

        # Least-squares fit across the existing swing points (their ATR-
        # relative residuals decide membership — outliers beyond max_res are
        # dropped once and the fit retried once, so a single spike swing
        # cannot bend the line).
        for _attempt in range(2):
            slope, intercept = np.polyfit(xs, ys, 1)
            resid = np.abs(ys - (slope * xs + intercept))
            bad = resid > max_res * atr
            if not bad.any() or len(xs) - int(bad.sum()) < min_pts:
                break
            keep = ~bad
            xs, ys = xs[keep], ys[keep]

        line_at = lambda k: slope * (k - start) + intercept  # noqa: E731

        # Line sanity: it must slope the way a liquidity line should
        # (rising lows for LONG, falling highs for SHORT). A flat-to-
        # opposite-sloped fit is not the diagonal pool the course draws.
        if side == "LONG" and slope <= 0:
            return out
        if side == "SHORT" and slope >= 0:
            return out

        out["line_price"] = float(line_at(i))

        # Body-close break count inside the window (break tolerance ATR-
        # relative). The break that matters is the most recent one — recency
        # grades the score the same way approach_sweep_score grades pools.
        tol = tol_break * atr
        breaks = []
        for k in range(start, i + 1):
            body_close = float(cl[k])
            lp = line_at(k)
            if side == "LONG":
                if body_close < lp - tol:
                    breaks.append(k)
            else:
                if body_close > lp + tol:
                    breaks.append(k)
        out["breaks"] = len(breaks)
        if not breaks:
            return out

        k_last = breaks[-1]
        recency = (k_last - start + 1) / max(1, i - start + 1)
        # Penetration depth beyond the line, ATR-relative (a hairline close
        # through is thin evidence; a decisive body-through is a real sweep).
        depth = abs(float(cl[k_last]) - line_at(k_last)) / max(atr, 1e-9)
        q = float(np.clip(0.45 + 0.25 * min(depth, 1.5) / 1.5
                          + 0.15 * (len(breaks) - 1), 0.0, 1.0))
        score = q * (0.6 + 0.4 * recency)
        out["score"] = float(np.clip(score, 0.0, 1.0))
        out["events"] = [
            "TRENDLINE_%s_BREAK@%.2f n=%d depth=%.2fATR rec=%.2f"
            % ("SSL" if side == "LONG" else "BSL", out["line_price"],
               len(breaks), depth, recency)]
        return out
    except Exception:
        return out
