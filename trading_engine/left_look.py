"""
left_look.py — what the chart already printed to the LEFT of the decision bar.

Gold does not move through empty air: it reacts at the prices the tape has
already built — the swings it turned from, the hourly highs and lows, the
previous day's high/low and close, the session's opening price, and a tested
trendline.  A bot that only reads the current bar is blind to all of it, and
its limit orders end up resting in air between two levels.

This module is that left-hand read, and it is strictly causal: every level is
built from bars `<= i`, every pivot is confirmed by bars that already closed,
and nothing is repainted.

It exposes two things the decision layer uses:

  * `levels_at(df, i)` / `nearest(...)` — the reactable prices to the left of
    the bar, clustered, with how many times the tape has already tested them.
    Kinds: SWING_H/SWING_L (15M pivots), H1_H/H1_L (hourly pivots),
    PDH/PDL (prior day high/low), PREV_CLOSE / SESSION_OPEN (the O/C levels),
    TL (a twice-tested trendline's test price).

  * `trend_grade(df, i, direction)` — how big and how fast the move behind the
    trade is, read from OHLC alone: the efficiency of the drift (net travel
    over total travel), its magnitude in ATR, and whether ATR is expanding.
    The grade sets how close to the market an entry has to be: joining a strong
    trend means entering near it (the retrace is shallow and brief), while a
    weak/rotational tape pays only from a deeper reference.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .entry_style import _atr

# ── the level reader ───────────────────────────────────────────────────────
SWING_K = 2                # bars each side of a confirmed 15M pivot
SWING_LOOK = 96            # 24 hours of 15M bars
H1_LOOK = 36               # hours of hourly pivots
CLUSTER_ATR = 0.18         # prices this close are one level, not two
FLOOR_ATR = 0.10           # a level this close to the close is the tape itself
STRUCTURAL_KINDS = ("PDH", "PDL", "PREV_CLOSE", "SESSION_OPEN", "TL")

# ── the trend grade ────────────────────────────────────────────────────────
TREND_LOOK = 24            # bars the drift is measured over (6 hours)
ENTRY_STRONG = 0.35        # strong trend: enter within a third of an ATR
ENTRY_BUILDING = 0.60
ENTRY_WEAK = 0.95
ENTRY_AGAINST = 1.10


def _sgn(direction: str) -> int:
    return 1 if str(direction).upper() == "LONG" else -1


def _arrays(df: pd.DataFrame):
    return (df["open"].to_numpy(float), df["high"].to_numpy(float),
            df["low"].to_numpy(float), df["close"].to_numpy(float))


def _pivots(H, L, i: int, k: int, look: int):
    """Confirmed swing highs/lows.  A pivot at j needs bars j+1..j+k, so only
    j <= i-k is knowable at the decision bar — no repainting."""
    hi, lo = [], []
    start = max(k, i - look)
    for j in range(start, i - k + 1):
        if H[j] >= H[j - k:j + k + 1].max():
            hi.append(j)
        if L[j] <= L[j - k:j + k + 1].min():
            lo.append(j)
    return hi, lo


def _cluster(pts, atr: float):
    """Prices the tape has tested more than once are one level, not several."""
    if not pts:
        return []
    pts = sorted(pts, key=lambda p: p[0])
    tol = CLUSTER_ATR * atr
    groups = [[pts[0]]]
    for p in pts[1:]:
        if p[0] - groups[-1][-1][0] <= tol:
            groups[-1].append(p)
        else:
            groups.append([p])
    out = []
    for g in groups:
        meta = {}
        for p in g:
            if len(p) > 3 and isinstance(p[3], dict):
                meta.update(p[3])
        item = dict(
            price=float(np.mean([p[0] for p in g])),
            touches=len(g),
            kinds=sorted({p[1] for p in g}),
            bar=max(int(p[2]) for p in g),
        )
        item.update(meta)
        out.append(item)
    return out


def levels_at(df: pd.DataFrame, i: int, atr: Optional[float] = None,
              with_tl: bool = True) -> list:
    """Every level the tape drew to the left of bar `i`, causal and clustered."""
    try:
        a = float(atr if atr is not None else _atr(df, i)) or 1.0
        if i < 2:
            return []
        O, H, L, C = _arrays(df)
        pts = []
        hi, lo = _pivots(H, L, i, SWING_K, SWING_LOOK)
        for j in hi:
            pts.append((float(H[j]), "SWING_H", j))
        for j in lo:
            pts.append((float(L[j]), "SWING_L", j))

        # ── the hourly structure, aggregated from the same 15M tape ─────────
        if "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"])
            hour = dt.iloc[:i + 1].dt.floor("h")
            hh, ll, hb = [], [], []
            for key in hour.drop_duplicates().tolist()[-H1_LOOK:]:
                idx = np.flatnonzero((hour == key).to_numpy())
                if idx.size == 0:
                    continue
                hb.append((int(idx[0]), float(H[idx].max()), float(L[idx].min())))
            for k in range(1, len(hb) - 1):
                if hb[k][1] >= hb[k - 1][1] and hb[k][1] >= hb[k + 1][1]:
                    hh.append((hb[k][1], "H1_H", hb[k][0]))
                if hb[k][2] <= hb[k - 1][2] and hb[k][2] <= hb[k + 1][2]:
                    ll.append((hb[k][2], "H1_L", hb[k][0]))
            pts.extend(hh)
            pts.extend(ll)

            # ── the O/C levels: prior day's high/low/close, session open ──
            day = dt.iloc[i].date()
            prior = [k for k in range(i + 1) if dt.iloc[k].date() < day]
            if prior:
                last_day = dt.iloc[prior[-1]].date()
                pd_idx = [k for k in prior if dt.iloc[k].date() == last_day]
                if pd_idx:
                    pts.append((float(H[pd_idx].max()), "PDH", pd_idx[-1]))
                    pts.append((float(L[pd_idx].min()), "PDL", pd_idx[-1]))
                    pts.append((float(C[pd_idx[-1]]), "PREV_CLOSE", pd_idx[-1]))
            today = [k for k in range(i + 1) if dt.iloc[k].date() == day]
            if today:
                pts.append((float(O[today[0]]), "SESSION_OPEN", today[0]))

        # ── a twice-tested trendline's own test price ──────────────────────
        if with_tl:
            try:
                from .trendline_key import trendline_key
                for d in ("LONG", "SHORT"):
                    sh = trendline_key(df, i, a, d)
                    if sh is not None:
                        pts.append((float(sh["entry"]), "TL", i))
            except Exception:
                pass

        # ── the open/close interfaces, while they are still unused ────────
        # A trader quotes the near edge of the gap/overlap between two
        # consecutive same-colour candles.  Used spaces are deliberately not
        # added: a limit at a spent level is a wish, not a setup.
        try:
            from .ocl import zones as _ocl_zones
            for z in _ocl_zones(df, i, a):
                if z["used"]:
                    continue
                kind = "OCL_D" if z["side"] == "DEMAND" else "OCL_S"
                pts.append((float(z["near"]), kind, int(z["formed"]), {
                    "zone_top": float(z["zone_top"]),
                    "zone_bot": float(z["zone_bot"]),
                    "ocl_touches": int(z["touches"]),
                    "ocl_fresh": int(z["touches"]) == 0,
                    "ocl_side": z["side"],
                    "ocl_reason": z["reason"],
                }))
        except Exception:
            pass
        return _cluster(pts, a)
    except Exception:
        return []


def _reactable(lv: dict) -> bool:
    """A price is reactable when the tape has tested it before, when it is a
    structural O/C/PD level, or when two kinds stack on it."""
    kinds = set(lv["kinds"])
    # A fresh OCL is a structural interface even with one touch: the edge is
    # where the market opened after the prior close, not a random price.
    if any(str(k).startswith("OCL") for k in kinds):
        return True
    if lv["touches"] >= 2:
        return True
    if kinds & set(STRUCTURAL_KINDS):
        return True
    return len(kinds) >= 2


def nearest(df: pd.DataFrame, i: int, direction: str, atr: float,
            max_atr: float, levels: Optional[list] = None) -> Optional[dict]:
    """The nearest REACTABLE level on the retrace side, within `max_atr`."""
    try:
        s = _sgn(direction)
        close = float(df["close"].iloc[i])
        a = float(atr) or 1.0
        best = None
        for lv in (levels if levels is not None else levels_at(df, i, a)):
            d = (close - lv["price"]) * s          # >0 = retrace side
            if d < FLOOR_ATR * a or d > max_atr * a:
                continue
            if not _reactable(lv):
                continue
            if best is None or d < best[0]:
                best = (d, lv)
        if best is None:
            return None
        out = dict(best[1])
        out["distance_atr"] = round(best[0] / a, 3)
        return out
    except Exception:
        return None


def trend_grade(df: pd.DataFrame, i: int, direction: str,
                look: int = TREND_LOOK) -> dict:
    """How big and how fast the move behind this trade is, from OHLC only.

    `score` is signed by agreement with the trade's direction:
      >= 0.55  STRONG    joining this trend pays; the retrace is shallow and
                         brief, so the entry has to be near the market
      >= 0.30  BUILDING  enter from the near reference, not a deep wish
      > -0.30  WEAK      rotational: only a deeper reference pays
      <= -0.30 AGAINST   the tape is trending the other way; a continuation
                         path on this side is the wrong path for the regime
    """
    try:
        a = float(_atr(df, i)) or 1.0
        C = df["close"].to_numpy(float)
        j = max(0, i - look)
        seg = C[j:i + 1]
        if len(seg) < 8:
            return dict(grade="WEAK", score=0.0, eff=0.0, leg_atr=0.0,
                        expansion=0.0, enter_atr=ENTRY_WEAK)
        drift = float(seg[-1] - seg[0])
        travel = float(np.abs(np.diff(seg)).sum())
        eff = abs(drift) / max(travel, 1e-9)
        leg = abs(drift) / a
        s = _sgn(direction)
        agree = 1.0 if drift * s > 0 else -1.0
        mag = float(np.clip((leg - 0.8) / 3.0, 0.0, 1.0))
        med = float(np.median([_atr(df, k) for k in range(max(0, i - 47), i + 1)])) or a
        expansion = float(np.clip((a / max(med, 1e-9) - 1.0) / 0.5, -1.0, 1.0))
        score = agree * (0.55 * eff + 0.30 * mag + 0.15 * max(0.0, expansion))
        if score >= 0.55:
            grade, enter = "STRONG", ENTRY_STRONG
        elif score >= 0.30:
            grade, enter = "BUILDING", ENTRY_BUILDING
        elif score <= -0.30:
            grade, enter = "AGAINST", ENTRY_AGAINST
        else:
            grade, enter = "WEAK", ENTRY_WEAK
        return dict(grade=grade, score=round(float(score), 3),
                    eff=round(float(eff), 3), leg_atr=round(float(leg), 3),
                    expansion=round(float(expansion), 3), enter_atr=enter)
    except Exception:
        return dict(grade="WEAK", score=0.0, eff=0.0, leg_atr=0.0,
                    expansion=0.0, enter_atr=ENTRY_WEAK)
