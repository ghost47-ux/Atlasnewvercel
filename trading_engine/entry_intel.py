"""
entry_intel.py — opportunistic entry intelligence (master prompt Part 4).

The measured defect this exists for: on the 12 journal tapes the chain's own
unfilled signals are retrace LIMITs resting 0.4-1.0 ATR from the market, while
the setups were valid and price reached the original target.  Part 4 says the
answer is not "always the nearest entry" and not "always the deepest" -- it is
to *"select the entry that best balances location quality, expected fill
probability and structural validity"* (4.2), and to forecast where price is
likely to pull back from the causal OHLC rather than an arbitrary ATR offset
(4.3).

So this module builds the three things the paths were missing:

  `fill_probability(df, i, direction, price)`
      An EMPIRICAL, causal estimate: over this tape's own recent history, how
      often did price move from a bar's close to at least the requested adverse
      distance within `horizon` bars?  Not a fixed ATR multiplier -- the tape's
      own distribution of pullback reach.

  `structural_zones(df, i, direction)`
      Every structurally-justified reference visible now -- micro-base edges,
      reclaimed opposing clusters, the displacement origin, confirmed swings,
      three-bar imbalance edges, the consolidation boundary -- each with its own
      invalidation and a validity reading (freshness, reaction, whether the
      level is being consumed).

  `select_entry(df, i, direction, tp, risk_budget)`
      Balances the two, honestly: among the zones that are structurally VALID
      and executable inside the risk budget against the unchanged target, take
      the one with the highest expected fill.  Location quality breaks ties, and
      a zone whose approach shows price is being driven through it is rejected
      (Part 5.1: stop would be hit before the idea is invalidated).

Hard constraints, all from Part 5.3, are enforced here and nowhere relaxed:
retrace side only, risk distance never exceeds the budget, the target is the
caller's unchanged single target, and RR must clear the house floor.

No lookahead: every function reads bars at or before `i` only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .entry_style import _atr
from .micro_structure import (_arrays, anchors, continuation_stage,
                              level_consumption, vol_texture)

MIN_RR = 1.2
MIN_FILL = 0.25          # below this the order is a wish, not an entry
MIN_RISK_ATR = 0.45      # the execution floor: below this the stop is noise
MIN_VALIDITY = 0.40      # a tested/weakening level is not a structurally valid location
FILL_HORIZON = 8         # bars the resting order lives for (matches the ledger)
FILL_LOOK = 96           # history the reach distribution is read from


def _sgn(direction: str) -> int:
    return 1 if str(direction).upper() == "LONG" else -1


def noise_envelope(df: pd.DataFrame, i: int, direction: str) -> float:
    """How deep this tape's counter-moves actually go, in price.

    Thin passthrough to `path_plays.noise_envelope`, imported lazily so the two
    modules never import each other at load time.  Part 4's entry choice and
    Part 5's stop judgement must share ONE definition of the tape's noise, or
    the entry the intelligence picks will be refused by the stop it must also
    satisfy.
    """
    try:
        from .path_plays import noise_envelope as _env
        return float(_env(df, i, direction))
    except Exception:
        return 0.0


def _clearance(df: pd.DataFrame, i: int, a: float) -> float:
    """This tape's typical wick overshoot beyond the body, in price."""
    w = df.iloc[max(0, i - 24):i + 1]
    if len(w) < 3:
        return 0.30 * a
    up = (w["high"] - w[["open", "close"]].max(axis=1)).clip(lower=0)
    dn = (w[["open", "close"]].min(axis=1) - w["low"]).clip(lower=0)
    return float(max(0.30 * a, 0.8 * max(float(up.median()), float(dn.median()))))


def fill_probability(df: pd.DataFrame, i: int, direction: str, price: float,
                     horizon: int = FILL_HORIZON, look: int = FILL_LOOK) -> float:
    """Causal empirical fill probability for a resting order at `price`.

    For each recent bar j, measure how far price ran AGAINST the thesis within
    the next `horizon` bars, in that bar's own ATR.  The probability the order
    fills is the share of those historical reaches at or beyond the distance
    this order needs.  An order at or through the market fills immediately.
    """
    try:
        s = _sgn(direction)
        O, H, L, C = _arrays(df)
        if i < horizon + 3 or price is None or not np.isfinite(price):
            return 0.0
        a = _atr(df, i)
        close = float(C[i])
        need_px = (close - float(price)) * s
        if need_px <= 0:
            return 1.0                                  # at/through the market
        need_atr = need_px / a
        reaches = []
        hi = i - horizon
        for j in range(max(1, i - look), hi + 1):
            a_j = _atr(df, j)
            if s > 0:
                low = float(np.min(L[j + 1:j + horizon + 1]))
                reach = (float(C[j]) - low)
            else:
                high = float(np.max(H[j + 1:j + horizon + 1]))
                reach = (high - float(C[j]))
            reaches.append(reach / max(a_j, 1e-9))
        if not reaches:
            return 0.0
        r = np.asarray(reaches, float)
        return float(np.mean(r >= need_atr - 1e-9))
    except Exception:
        return 0.0


def _validity(df: pd.DataFrame, i: int, direction: str, price: float,
              kind: str) -> float:
    """Structural validity of a reference, 0..1, from actual behaviour.

    A fresh reference that has not been consumed and produced a real reaction
    scores high; a level price has repeatedly tested and is now accepting
    through scores at/near zero (Part 3.1: judge the zone by its behaviour, not
    by a touch count).
    """
    try:
        cons = level_consumption(df, i, price, direction)
        score = 1.0
        if cons["accepted_through"]:
            return 0.0
        if cons["weakened"]:
            score *= 0.45
        tests = int(cons["tests"])
        if tests >= 3:
            score *= max(0.35, 1.0 - 0.18 * (tests - 2))
        if kind in ("micro_base", "opposing_cluster", "displacement_origin"):
            score = min(1.0, score + 0.10)
        return float(max(0.0, min(1.0, score)))
    except Exception:
        return 0.5


def _ref_swings(df: pd.DataFrame, i: int, look: int = 40, k: int = 2) -> list:
    out = []
    lo = max(k, i - look)
    H, L = df["high"].to_numpy(float), df["low"].to_numpy(float)
    for j in range(lo, i - k + 1):
        if H[j] >= H[j - k:j + k + 1].max():
            out.append((float(H[j]), "swing_high"))
        if L[j] <= L[j - k:j + k + 1].min():
            out.append((float(L[j]), "swing_low"))
    return out


def _fvg_edges(df: pd.DataFrame, i: int, look: int = 24) -> list:
    out = []
    lo = max(2, i - look)
    H, L = df["high"].to_numpy(float), df["low"].to_numpy(float)
    for j in range(lo, i + 1):
        if L[j] > H[j - 2]:
            out.append((float(L[j]), "fvg_high"))
        elif H[j] < L[j - 2]:
            out.append((float(H[j]), "fvg_low"))
    return out


def structural_zones(df: pd.DataFrame, i: int, direction: str) -> list:
    """Every justified entry reference visible now, with its own invalidation."""
    try:
        s = _sgn(direction)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        out = []
        for c in anchors(df, i, direction):
            if c["kind"] == "micro_base_far":
                continue
            if not c.get("on_retrace_side"):
                continue
            entry = float(c["entry"])
            inv = float(c["invalidation"])
            stop = (min(inv, entry) - _clearance(df, i, a)) if s > 0 \
                else (max(inv, entry) + _clearance(df, i, a))
            out.append(dict(kind=str(c["kind"]), entry=entry, stop=stop,
                            bars_since=int(c["bars_since"])))
        refs = _ref_swings(df, i) + _fvg_edges(df, i)
        for price, kind in refs:
            if (price - close) * s >= 0:
                continue                                   # not on the retrace side
            stop = (price - _clearance(df, i, a)) if s > 0 \
                else (price + _clearance(df, i, a))
            out.append(dict(kind=kind, entry=float(price), stop=stop, bars_since=0))
        # de-duplicate near-identical prices, keeping the tightest stop
        kept = []
        for c in sorted(out, key=lambda z: abs(z["entry"] - close)):
            if any(abs(c["entry"] - k["entry"]) < 0.05 * a for k in kept):
                continue
            kept.append(c)
        return kept
    except Exception:
        return []


def select_entry(df: pd.DataFrame, i: int, direction: str, tp: float,
                 risk_budget: float, prefer_fill: bool = True) -> Optional[dict]:
    """The entry that best balances fill probability and structural validity.

    Candidates must be EXECUTABLE, and that is the whole point of the fix the
    directive asked for: an entry whose stop sits inside the tape's own adverse
    excursion is not a candidate, it is the noise-stop the band keeps rejecting.
    Part 4 chooses the location; Part 5 says the stop that carries it must clear
    the tape's noise.  So every zone's invalidation is pushed out to at least
    the local noise (never the target, never the entry's side) before the
    candidate is scored, and the resulting risk must fit the caller's UNCHANGED
    budget.  A location with no such geometry is refused rather than shipped
    with a stop the market will simply run.

    Among the executable zones the highest expected fill wins; structural
    validity breaks ties.  Deliberately NOT "take the deepest" or "take the
    nearest": a nearer zone with a consumed level scores at/near zero and is
    dropped even though it fills more often.
    """
    try:
        d = str(direction).upper()
        if d not in ("LONG", "SHORT"):
            return None
        s = _sgn(d)
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        env = noise_envelope(df, i, d)
        # the stop that clears the tape's noise, measured from the entry: the
        # excursion the entry's own chop reaches, floored so quiet tapes do not
        # produce a noise-tight stop.
        keep = max(MIN_RISK_ATR * a, 0.75 * env)
        best = None
        for c in structural_zones(df, i, d):
            entry, stop = float(c["entry"]), float(c["stop"])
            if (close - entry) * s <= 0:
                continue
            # carry the invalidation out past the local noise, never inward
            noise_stop = entry - s * keep
            stop = min(stop, noise_stop) if s > 0 else max(stop, noise_stop)
            if (s > 0 and stop >= entry) or (s < 0 and stop <= entry):
                continue
            risk = abs(entry - stop)
            if risk < MIN_RISK_ATR * a - 1e-9 or risk > risk_budget + 1e-9:
                continue
            if (tp - entry) * s <= 0 or abs(tp - entry) / risk < MIN_RR - 1e-9:
                continue
            val = _validity(df, i, d, entry, c["kind"])
            if val < MIN_VALIDITY:
                # Part 4.2: a location price is being driven through, or has
                # already consumed, is not a structurally valid entry -- a
                # high fill there is a high fill INTO the invalidation.
                continue
            fp = fill_probability(df, i, d, entry)
            if fp < MIN_FILL:
                continue
            # expected fill first, then structural quality, then a mild
            # preference for a location that is not absurdly shallow.
            depth = min(1.0, risk / max(a, 1e-9) / 1.2)
            score = (fp * (0.6 + 0.4 * val)) if prefer_fill else \
                (val * (0.6 + 0.4 * fp))
            score *= (0.85 + 0.15 * depth)
            cand = dict(entry=entry, stop=stop, kind=c["kind"],
                        fill=round(fp, 3), validity=round(val, 3),
                        risk_atr=round(risk / a, 2), score=round(score, 4),
                        bars_since=int(c.get("bars_since", 0)))
            if best is None or cand["score"] > best["score"]:
                best = cand
        return best
    except Exception:
        return None
