"""
micro_structure.py — the entry geometry the engine never had.

The selector already knows direction, score, regime and a structural *level*.
What it does not know is **where inside the developing structure a resting order
should actually sit**, and **which structure would invalidate it**.  Every
existing module (regime, market_read, structure, behavior, leg_analysis) emits a
score or a label; none of them emits a (entry, invalidation) pair that can be
expressed as a limit and a stop.  That is the missing dimension this module
supplies.

Five causal measurements, all read from closed bars at or before `i`:

  micro_base()             the most recent tight N-bar pause that price then
                           left in the thesis direction — its near edge is the
                           first support/resistance a pullback should find, its
                           far edge is the invalidation.
  last_opposing_cluster()  the last run of 1-3 opposing candles that price then
                           reclaimed — the classic "last opposing candle" base.
                           A single OVERSIZED opposing candle is rejected: that
                           is displacement against the thesis, not a pause.
  displacement_origin()    the origin of the current expansion leg — the deeper
                           structural pullback the path would normally quote.
  level_consumption()      how many times a level has been tested and whether
                           the reaction is decaying (a level being eaten) or
                           price is accepting through it.  Touch count alone is
                           not used; the reaction size is.
  vol_texture()            the SHAPE of volatility, not its magnitude: one-bar
                           spike vs sustained expansion, body-driven directional
                           expansion vs two-sided wick churn, expanding vs
                           fading.  ATR and vol_ratio cannot express this.

Plus continuation_stage(), which separates the seven cases the corrective
directive §4.2 requires: no pullback / shallow pullback / micro-base / failed
deep-retest / deep retest / exhaustion / false impulse.

No lookahead: every function reads only bars <= i.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# primitives
# ─────────────────────────────────────────────────────────────────────────────

def _atr(df: pd.DataFrame, i: int, n: int = 14) -> float:
    try:
        a = float(df["atr"].iloc[i])
        if np.isfinite(a) and a > 0:
            return a
    except Exception:
        pass
    lo = max(0, i - n + 1)
    seg = df.iloc[lo:i + 1]
    h = seg["high"].to_numpy(float)
    l = seg["low"].to_numpy(float)
    c = seg["close"].to_numpy(float)
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    v = float(np.nanmean(tr)) if len(tr) else 0.0
    return max(v, 1e-9)


def _arrays(df: pd.DataFrame):
    O = df["open"].to_numpy(float) if "open" in df.columns else df["close"].to_numpy(float)
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    return O, H, L, C


def _sgn(direction: str) -> int:
    return 1 if str(direction).upper() == "LONG" else -1


def _tape_overshoot(df: pd.DataFrame, i: int, a: float) -> float:
    """This tape's typical wick overshoot beyond the body, in price."""
    w = df.iloc[max(0, i - 24):i + 1]
    if len(w) < 3:
        return 0.30 * a
    up = (w["high"] - w[["open", "close"]].max(axis=1)).clip(lower=0)
    dn = (w[["open", "close"]].min(axis=1) - w["low"]).clip(lower=0)
    return float(max(0.30 * a, 0.8 * max(float(up.median()), float(dn.median()))))


# ─────────────────────────────────────────────────────────────────────────────
# 1. volatility texture — the shape of the range, not its size
# ─────────────────────────────────────────────────────────────────────────────

def vol_texture(df: pd.DataFrame, i: int, look: int = 6,
                med_look: int = 48) -> dict:
    """Classify how the recent range was produced.

    Returns a dict with independent booleans rather than one label, because the
    distinctions are not exclusive (a spike can happen inside a directional
    expansion).  `kind` is only the dominant reading.
    """
    empty = dict(kind="NORMAL", spike=False, spike_bar=None, sustained=False,
                 dir_eff=0.0, wick_frac=0.5, body_frac=0.5, directional=False,
                 two_sided=False, fading=False, expanding=False, direction=0,
                 range_x=1.0)
    try:
        if i < 8:
            return empty
        O, H, L, C = _arrays(df)
        a = _atr(df, i)
        r = np.maximum(H - L, 1e-9)
        ml = max(8, med_look)
        med = float(np.median(r[max(0, i - ml + 1):i + 1])) or a
        lk = min(max(2, look), i)

        seg_r = r[i - lk + 1:i + 1]
        range_x = float(np.mean(seg_r)) / max(med, 1e-9)

        # one-bar shock: an outsized bar with ordinary neighbours
        spike = False
        spike_bar = None
        for k in range(i, max(0, i - 3), -1):
            if r[k] >= 2.5 * med:
                # NOTE: the neighbour window must stop at the decision bar `i`.
                # `min(len(r), k + 4)` let the full-day frame read bars AFTER i
                # while the prefix frame could not -- a real lookahead leak that
                # probe_micro.py caught at 2026-11-16 14:45.
                neigh = [r[j] for j in range(max(0, k - 3), min(i + 1, k + 4))
                         if j != k]
                if neigh and float(np.mean(neigh)) <= 1.4 * med:
                    spike, spike_bar = True, k
                    break

        # sustained: expansion is carried by several bars, not one
        sustained = int(np.sum(r[i - lk + 1:i + 1] >= 1.3 * med)) >= max(3, lk // 2)

        net = float(C[i] - C[i - lk + 1])
        gross = float(np.nansum(np.abs(np.diff(C[i - lk + 1:i + 1]))))
        dir_eff = abs(net) / gross if gross > 1e-9 else 0.0
        direction = 1 if net > 0 else (-1 if net < 0 else 0)

        wick = 0.0
        for k in range(i - lk + 1, i + 1):
            wick += (min(O[k], C[k]) - L[k]) + (H[k] - max(O[k], C[k]))
        wick_frac = float(wick / max(float(np.sum(r[i - lk + 1:i + 1])), 1e-9))
        body_frac = 1.0 - wick_frac

        directional = dir_eff >= 0.50 and body_frac >= 0.50
        two_sided = wick_frac >= 0.55 and dir_eff <= 0.35

        if lk >= 5:
            fading = float(np.mean(r[i - 1:i + 1])) < 0.75 * float(np.mean(r[i - 4:i - 1]))
        else:
            fading = False
        expanding = float(np.mean(r[i - 1:i + 1])) > 1.40 * float(np.mean(r[max(0, i - 4):i - 1]))

        if two_sided:
            kind = "TWO_SIDED"
        elif spike:
            kind = "SPIKE"
        elif directional and (sustained or expanding):
            kind = "DIRECTIONAL_EXPANSION"
        elif directional:
            kind = "DIRECTIONAL_GRIND"
        elif fading:
            kind = "FADING"
        elif sustained:
            kind = "SUSTAINED_RANGE"
        else:
            kind = "NORMAL"

        return dict(kind=kind, spike=bool(spike),
                    spike_bar=(int(spike_bar) if spike_bar is not None else None),
                    sustained=bool(sustained), dir_eff=round(dir_eff, 3),
                    wick_frac=round(wick_frac, 3), body_frac=round(body_frac, 3),
                    directional=bool(directional), two_sided=bool(two_sided),
                    fading=bool(fading), expanding=bool(expanding),
                    direction=direction, range_x=round(range_x, 3))
    except Exception:
        return empty


# ─────────────────────────────────────────────────────────────────────────────
# 2. micro-base — the nearest pause price actually left behind
# ─────────────────────────────────────────────────────────────────────────────

def micro_base(df: pd.DataFrame, i: int, direction: str,
               max_base_atr: float = 0.90, min_bars: int = 2,
               max_bars: int = 6, reach: int = 30,
               min_post_atr: float = 1.0) -> Optional[dict]:
    """The most recent tight N-bar consolidation that launched the thesis move.

    A base only counts if price THEN left it by `min_post_atr` in the thesis
    direction — otherwise it is just the current chop, not a base behind the
    move.  Returns the near edge (first support on a pullback) and the far edge
    (invalidation).
    """
    try:
        if i < max_bars + 3:
            return None
        O, H, L, C = _arrays(df)
        a = _atr(df, i)
        s = _sgn(direction)
        for j in range(i - 1, max(min_bars, i - reach) - 1, -1):
            best = None
            for Lb in range(min_bars, max_bars + 1):
                st = j - Lb + 1
                if st < 1:
                    continue
                hi = float(np.max(H[st:j + 1]))
                lo = float(np.min(L[st:j + 1]))
                if hi - lo > max_base_atr * a:
                    continue
                if float(np.max(C[st:j + 1]) - np.min(C[st:j + 1])) > 0.70 * a:
                    continue
                # price must have left the base in the thesis direction
                ext = float(np.max(H[j + 1:i + 1])) if s > 0 else float(np.min(L[j + 1:i + 1]))
                moved = (ext - hi) if s > 0 else (lo - ext)
                if moved < min_post_atr * a:
                    continue
                best = dict(base_hi=round(hi, 2), base_lo=round(lo, 2),
                            mid=round((hi + lo) / 2.0, 2), end_idx=int(j),
                            bars=int(Lb), bars_since=int(i - j),
                            height_atr=round((hi - lo) / a, 2),
                            post_move_atr=round(moved / a, 2),
                            near=(hi if s > 0 else lo),
                            far=(lo if s > 0 else hi))
            if best is not None:
                return best
        return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 3. last opposing cluster — the last pause against the thesis price reclaimed
# ─────────────────────────────────────────────────────────────────────────────

def last_opposing_cluster(df: pd.DataFrame, i: int, direction: str,
                          look: int = 12, max_n: int = 3,
                          min_reclaim_atr: float = 0.25,
                          max_height_atr: float = 1.30) -> Optional[dict]:
    """The most recent 1-3 candle opposing run that price then reclaimed.

    An oversized single opposing candle is rejected (height > max_height_atr):
    that is displacement against the thesis, not a pause.  This is the exact
    distinction the directive draws between a weak opposing sequence and "one
    large opposing candle overwhelms a long sequence".
    """
    try:
        if i < look + 3:
            return None
        O, H, L, C = _arrays(df)
        a = _atr(df, i)
        s = _sgn(direction)

        def opposes(k: int) -> bool:
            return (C[k] < O[k]) if s > 0 else (C[k] > O[k])

        for j in range(i - 1, max(2, i - look) - 1, -1):
            if not opposes(j):
                continue
            st = j
            n = 1
            while n < max_n and st - 1 >= 1 and opposes(st - 1):
                st -= 1
                n += 1
            hi = float(np.max(H[st:j + 1]))
            lo = float(np.min(L[st:j + 1]))
            if hi - lo > max_height_atr * a:
                continue
            # price must have reclaimed the cluster in the thesis direction
            ext = float(np.max(H[j + 1:i + 1])) if s > 0 else float(np.min(L[j + 1:i + 1]))
            reclaimed = (ext - hi) if s > 0 else (lo - ext)
            if reclaimed < min_reclaim_atr * a:
                continue
            return dict(cluster_hi=round(hi, 2), cluster_lo=round(lo, 2),
                        n_candles=int(n), start_idx=int(st), end_idx=int(j),
                        bars_since=int(i - j),
                        height_atr=round((hi - lo) / a, 2),
                        reclaimed_atr=round(reclaimed / a, 2),
                        near=(hi if s > 0 else lo),
                        far=(lo if s > 0 else hi))
        return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. displacement origin — the deeper structural pullback
# ─────────────────────────────────────────────────────────────────────────────

def displacement_origin(df: pd.DataFrame, i: int, direction: str,
                        look: int = 24, min_leg_atr: float = 1.5) -> Optional[dict]:
    """Origin of the expansion leg that produced the current price."""
    try:
        if i < look + 2:
            return None
        O, H, L, C = _arrays(df)
        a = _atr(df, i)
        s = _sgn(direction)
        lo_i = max(0, i - look)
        if s > 0:
            k = int(lo_i + np.argmin(L[lo_i:i + 1]))
            leg_hi = float(np.max(H[k:i + 1]))
            size = (leg_hi - float(L[k])) / a
            if size < min_leg_atr or k >= i:
                return None
            origin = float(L[k])
            if C[i] - origin < 0.8 * a:      # price has not left the origin
                return None
        else:
            k = int(lo_i + np.argmax(H[lo_i:i + 1]))
            leg_lo = float(np.min(L[k:i + 1]))
            size = (float(H[k]) - leg_lo) / a
            if size < min_leg_atr or k >= i:
                return None
            origin = float(H[k])
            if origin - C[i] < 0.8 * a:
                return None
        return dict(origin=round(origin, 2), origin_idx=int(k),
                    bars_since=int(i - k), leg_atr=round(size, 2))
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 5. level consumption — is the level being eaten or defended?
# ─────────────────────────────────────────────────────────────────────────────

def level_consumption(df: pd.DataFrame, i: int, level: float, direction: str,
                      tol_atr: float = 0.15, look: int = 48) -> dict:
    """Count tests of `level` and measure whether the reaction is decaying."""
    empty = dict(tests=0, reaction_first=0.0, reaction_last=0.0, weakened=False,
                 accepted_through=False, penetration_atr=0.0)
    try:
        if i < 8 or level is None or not np.isfinite(level):
            return empty
        O, H, L, C = _arrays(df)
        a = _atr(df, i)
        tol = tol_atr * a
        s = _sgn(direction)
        lo_i = max(2, i - look)
        tests = []
        k = lo_i
        while k <= i:
            if L[k] <= level + tol and H[k] >= level - tol:
                st = k
                while k + 1 <= i and L[k + 1] <= level + tol and H[k + 1] >= level - tol:
                    k += 1
                tests.append((st, k))
            k += 1
        if not tests:
            return empty
        reactions = []
        pen = 0.0
        for st, en in tests:
            nxt = min(i, en + 3)
            if nxt <= en:
                reactions.append(0.0)
                continue
            if s > 0:
                reactions.append(max(0.0, float(np.max(H[en + 1:nxt + 1])) - level) / a)
                pen = max(pen, float(np.max(L[st:en + 1])) - level)
            else:
                reactions.append(max(0.0, level - float(np.min(L[en + 1:nxt + 1]))) / a)
                pen = max(pen, level - float(np.min(H[st:en + 1])))
        pen = max(0.0, pen) / a
        first = float(np.mean(reactions[:max(1, len(reactions) // 2)]))
        last = float(np.mean(reactions[-max(1, len(reactions) // 2):]))
        weakened = bool(len(tests) >= 3 and last < 0.6 * max(first, 1e-9) and pen < 0.6)
        accepted = bool(((C[i] < level - tol) if s > 0 else (C[i] > level + tol)) or pen > 0.8)
        return dict(tests=len(tests), reaction_first=round(first, 3),
                    reaction_last=round(last, 3), weakened=weakened,
                    accepted_through=accepted, penetration_atr=round(pen, 3))
    except Exception:
        return empty


# ─────────────────────────────────────────────────────────────────────────────
# 6. the seven continuation cases (directive §4.2)
# ─────────────────────────────────────────────────────────────────────────────

NO_PULLBACK = "NO_PULLBACK"
SHALLOW = "SHALLOW_PULLBACK"
MICRO_BASE = "MICRO_BASE_CONTINUATION"
FAILED_DEEP = "FAILED_DEEP_RETEST"
DEEP = "DEEP_RETEST"
EXHAUSTION = "IMPULSE_EXHAUSTION"
FALSE_IMPULSE = "FALSE_IMPULSE"


def continuation_stage(df: pd.DataFrame, i: int, direction: str) -> str:
    """Which of the seven situations is this continuation leg actually in?

    Uses the retrace depth relative to the leg, its duration, the presence of a
    reclaimed micro-base or opposing cluster, exhaustion texture, and whether
    price has given the base back (false impulse).
    """
    try:
        if i < 14:
            return NO_PULLBACK
        O, H, L, C = _arrays(df)
        a = _atr(df, i)
        s = _sgn(direction)
        look = min(i, 24)
        leg_lo = max(0, i - look)
        if s > 0:
            anchor = float(np.max(H[leg_lo:i + 1]))
            run_lo = float(np.min(L[leg_lo:i + 1]))
            retr = (anchor - C[i]) / max(anchor - run_lo, 1e-9)
            ext = (C[i] - run_lo) / a
        else:
            anchor = float(np.min(L[leg_lo:i + 1]))
            run_hi = float(np.max(H[leg_lo:i + 1]))
            retr = (C[i] - anchor) / max(run_hi - anchor, 1e-9)
            ext = (run_hi - C[i]) / a
        retr = max(0.0, float(retr))

        tx = vol_texture(df, i)
        base = micro_base(df, i, direction)
        clus = last_opposing_cluster(df, i, direction)

        # false impulse: price closed back through the base it launched from
        if base is not None and ((s > 0 and C[i] < base["base_lo"] - 0.1 * a) or
                                 (s < 0 and C[i] > base["base_hi"] + 0.1 * a)):
            return FALSE_IMPULSE
        # exhaustion: extended, wick-heavy, progress decaying
        if (ext >= 3.0 and (tx["two_sided"] or tx["fading"]) and retr >= 0.35):
            return EXHAUSTION
        if tx["spike"] and tx["spike_bar"] is not None and i - tx["spike_bar"] <= 2 \
                and retr < 0.25:
            return EXHAUSTION
        if clus is not None and clus["bars_since"] <= 6:
            return MICRO_BASE
        if base is not None and base["bars_since"] <= 12:
            return MICRO_BASE
        if retr >= 0.55:
            return DEEP
        if retr <= 0.12:
            return NO_PULLBACK
        return SHALLOW
    except Exception:
        return NO_PULLBACK


# ─────────────────────────────────────────────────────────────────────────────
# 7. anchor candidates — (entry, invalidation) pairs the selector can use
# ─────────────────────────────────────────────────────────────────────────────

def anchors(df: pd.DataFrame, i: int, direction: str) -> list:
    """Every structurally-justified (entry, invalidation) pair visible now.

    Ordered by distance from the close (nearest first).  `kind` says why the
    price is a reference; `bars_since` says how fresh it is.
    """
    out = []
    try:
        O, H, L, C = _arrays(df)
        a = _atr(df, i)
        close = float(C[i])
        s = _sgn(direction)

        base = micro_base(df, i, direction)
        if base is not None:
            out.append(dict(kind="micro_base", entry=float(base["near"]),
                            invalidation=float(base["far"]),
                            bars_since=base["bars_since"]))
            out.append(dict(kind="micro_base_far", entry=float(base["far"]),
                            invalidation=float(base["far"]),
                            bars_since=base["bars_since"]))

        clus = last_opposing_cluster(df, i, direction)
        if clus is not None:
            out.append(dict(kind="opposing_cluster", entry=float(clus["near"]),
                            invalidation=float(clus["far"]),
                            bars_since=clus["bars_since"]))

        org = displacement_origin(df, i, direction)
        if org is not None:
            out.append(dict(kind="displacement_origin", entry=float(org["origin"]),
                            invalidation=float(org["origin"]),
                            bars_since=org["bars_since"]))

        for c in out:
            c["dist_atr"] = round(abs(c["entry"] - close) / a, 3)
            c["on_retrace_side"] = bool((c["entry"] - close) * s < 0)
            c["risk_atr"] = round(abs(c["entry"] - c["invalidation"]) / a, 3)
        out.sort(key=lambda c: c["dist_atr"])
        return out
    except Exception:
        return out


def describe(df: pd.DataFrame, i: int, direction: str) -> dict:
    """One diagnostic bundle, for probes and reports."""
    return dict(stage=continuation_stage(df, i, direction),
                texture=vol_texture(df, i),
                base=micro_base(df, i, direction),
                cluster=last_opposing_cluster(df, i, direction),
                origin=displacement_origin(df, i, direction),
                anchors=anchors(df, i, direction))