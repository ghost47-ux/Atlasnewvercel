"""Swing / S-R Zone path — "HTF zone -> LTF sweep wick -> structural SL -> HTF target".

Implements the Swing-Trade Behavioural spec in the engine's own language:
  * ZONES not lines: wick zones from daily PDL/PDH (full range) and swing
    clusters (>=2 touches within 0.35 ATR) on the 15M frame — the same
    candidates Part A of the SR-Zone spec merges; read through the
    KeyLevelRegistry's A/V/PL/PH levels when present.
  * INTERACTION, not location: a level is only tradable after a sweep wick
    (penetration of the zone edge) that CLOSES back inside — spec sections
    6B/7/10.
  * STRICT-ON-THESIS: the structural break that upgrades wick->setup is the
    same 3-of-5 close test the sweep/candlestick layer already uses, so the
    swing path never fights the baseline's evidence model.
  * STRUCTURAL SL: beyond the wick extreme with the volatility-aware buffer
    (never a fixed multiple, spec s.14/15).
  * TARGET: nearest zone in the trade direction with weight (zone map), else
    session/daily extreme — never an RR-fantasy (spec s.16).
  * REFINE-DON'T-REMOVE: `transform_baseline_trade` converts an ALREADY
    selected baseline trade AT a qualifying zone into swing geometry
    (wick-anchored entry, structural SL, zone TP). It never invents a
    direction the baseline didn't fire; it re-anchors where the market
    interaction actually happened.
"""
from __future__ import annotations

from typing import Optional, List, Tuple, Dict, Any

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# HTF zone construction (15M frame, closed bars only)
# ─────────────────────────────────────────────────────────────────────────────

def _vol_buffer(atr: float) -> float:
    """Volatility-aware SL buffer (structural, not fixed)."""
    return float(np.clip(0.18 * atr, 0.6, 6.0))


def _pdl_pdh_zones(df: pd.DataFrame, i: int, atr: float) -> List[Dict[str, Any]]:
    """Previous-day H/L as full wick-range zones (spec: zone not line)."""
    zones: List[Dict[str, Any]] = []
    for col, pol, name in (("pdl", "support", "PDL_ZONE"), ("pdh", "resistance", "PDH_ZONE")):
        if col not in df.columns:
            continue
        v = df[col].iloc[i]
        if v is None or pd.isna(v):
            continue
        p = float(v)
        # zone width: 0.35 ATR band around the level (wick tolerance)
        zones.append(dict(
            name=name, polarity=pol, origin="daily",
            edge_lo=p - 0.35 * atr, edge_hi=p + 0.35 * atr, core=p,
            weight=0.75, source="pdl_pdh",
        ))
    return zones


def _h1_zone_layer(df: pd.DataFrame, i: int, atr: float) -> List[Dict[str, Any]]:
    """1H resampled structural zones (swing spec s.1: hierarchy).

    The 15M frame sees micro-structure; the SPEC demands the zone map carry
    1H+ significance — hourly swing pivots are the primary structure layer.
    NO-LOOKAHEAD: only bars 0..i are resampled, and shift(1) guarantees the
    1H bucket mapped to bar i COMPLETED before bar i opened (a bucket is
    only closed once all four of its 15M bars have printed).
    """
    if "datetime" not in df.columns or i < 12:
        return []
    try:
        sub = df.iloc[:i + 1]
        _dt = pd.to_datetime(sub["datetime"], utc=True)
        _h = sub.set_index(_dt)["high"].resample("1h").max().shift(1).dropna()
        _l = sub.set_index(_dt)["low"].resample("1h").min().shift(1).dropna()
    except Exception:
        return []
    if len(_h) < 6:
        return []
    hv = _h.to_numpy(float)
    lv = _l.to_numpy(float)
    piv_hi, piv_lo = [], []
    for k in range(2, len(hv) - 2):
        if hv[k] >= hv[k - 1] and hv[k] >= hv[k + 1] \
                and hv[k] >= hv[k - 2] and hv[k] >= hv[k + 2]:
            piv_hi.append(float(hv[k]))
        if lv[k] <= lv[k - 1] and lv[k] <= lv[k + 1] \
                and lv[k] <= lv[k - 2] and lv[k] <= lv[k + 2]:
            piv_lo.append(float(lv[k]))
    zones: List[Dict[str, Any]] = []
    tol = 0.5 * atr
    for piv, pol, name in ((piv_lo, "support", "H1_SWING_LO"),
                           (piv_hi, "resistance", "H1_SWING_HI")):
        used = [False] * len(piv)
        for a in range(len(piv)):
            if used[a]:
                continue
            grp = [piv[a]]
            used[a] = True
            for b in range(a + 1, len(piv)):
                if not used[b] and abs(piv[b] - piv[a]) <= tol:
                    grp.append(piv[b])
                    used[b] = True
            core = float(np.mean(grp))
            zones.append(dict(
                name=name, polarity=pol, origin="1H",
                edge_lo=core - 0.3 * atr, edge_hi=core + 0.3 * atr,
                core=core,
                # 1H significance outranks 15M clusters (0.9 base): a single
                # hourly pivot is 0.85, a cluster of hourly pivots up to 1.0.
                weight=min(1.0, 0.85 + 0.05 * (len(grp) - 1)),
                source="h1_swing", touches=len(grp),
            ))
    return zones


def _swing_cluster_zones(df: pd.DataFrame, i: int, atr: float,
                         lookback: int = 60) -> List[Dict[str, Any]]:
    """Swing high/low clusters (>=2 touches within 0.35 ATR) -> zones.

    Touch quality is DECLINING (spec s.4): later touches validate less —
    weight = 0.9 - 0.15*(n-1), floored at 0.35. Additionally the REACTION
    SIZE trend is behavioural evidence: a level whose bounces shrink
    (4400->4350, then 4400->4388) is losing its ability to reject and is
    more vulnerable to a break — its weight decays further. Growing/level
    reactions keep the full weight.
    """
    zones: List[Dict[str, Any]] = []
    lo = df["low"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    start = max(2, i - lookback)

    def _clusters(arr: np.ndarray, kind: str) -> List[Tuple[float, int, float]]:
        pivots = []
        opp = hi if kind == "low" else lo
        for j in range(start + 2, i - 1):
            if kind == "low":
                if arr[j] <= arr[j - 1] and arr[j] <= arr[j + 1] \
                        and arr[j] <= arr[j - 2] and arr[j] <= arr[j + 2]:
                    pivots.append((float(arr[j]), j))
            else:
                if arr[j] >= arr[j - 1] and arr[j] >= arr[j + 1] \
                        and arr[j] >= arr[j - 2] and arr[j] >= arr[j + 2]:
                    pivots.append((float(arr[j]), j))
        clusters = []
        tol = 0.35 * atr
        used = [False] * len(pivots)
        for a, (p1, j1) in enumerate(pivots):
            if used[a]:
                continue
            grp = [(p1, j1)]
            used[a] = True
            for b in range(a + 1, len(pivots)):
                if not used[b] and abs(pivots[b][0] - p1) <= tol:
                    grp.append(pivots[b])
                    used[b] = True
            if len(grp) >= 2:
                prices = [g[0] for g in grp]
                # REACTION QUALITY (spec s.4): bounce size away from each
                # touch within the following 8 bars. Declining reactions =
                # weakening level (returns <1.0); firm/growing = strong.
                reactions = []
                for p, j in grp:
                    seg = opp[j + 1:min(j + 9, i)]
                    if len(seg):
                        reactions.append(abs(float(np.max(seg)) - p)
                                         if kind == "low"
                                         else abs(p - float(np.min(seg))))
                rt = 1.0
                if len(reactions) >= 2 and reactions[0] > 1e-9:
                    ratio = reactions[-1] / reactions[0]
                    rt = 1.10 if ratio >= 1.0 else (
                        0.75 if ratio <= 0.6 else 0.95)
                clusters.append((float(np.mean(prices)), len(grp),
                                 max(g[1] for g in grp), rt))
        return clusters

    for mean_p, n, last_bar, reac_trend in _clusters(lo, "low"):
        zones.append(dict(
            name="SWING_LO_ZONE", polarity="support", origin="15M",
            edge_lo=mean_p - 0.25 * atr, edge_hi=mean_p + 0.25 * atr,
            core=mean_p,
            weight=max(0.30, (0.9 - 0.15 * (n - 1)) * reac_trend),
            source="swing_cluster", touches=n, formed=last_bar,
        ))
    for mean_p, n, last_bar, reac_trend in _clusters(hi, "high"):
        zones.append(dict(
            name="SWING_HI_ZONE", polarity="resistance", origin="15M",
            edge_lo=mean_p - 0.25 * atr, edge_hi=mean_p + 0.25 * atr,
            core=mean_p,
            weight=max(0.30, (0.9 - 0.15 * (n - 1)) * reac_trend),
            source="swing_cluster", touches=n, formed=last_bar,
        ))
    return zones


def htf_zones(df: pd.DataFrame, i: int, atr: float) -> List[Dict[str, Any]]:
    """All HTF/structural zones known at bar i (closed data only).

    Layers: daily PDL/PDH -> 1H resampled swing pivots (primary structure,
    swing spec s.1) -> 15M swing clusters with reaction-quality decay.
    """
    zones = []
    zones.extend(_pdl_pdh_zones(df, i, atr))
    zones.extend(_h1_zone_layer(df, i, atr))
    zones.extend(_swing_cluster_zones(df, i, atr))
    return zones


def htf_origin_weight(zones: List[Dict[str, Any]]) -> float:
    """HTF-ORIGIN GATE VALUE (Bounce Intelligence, Sep 21): swing's
    TERMINAL_ZONE only counts when the zone's weight comes from a
    1H/4H-sourced level (zone_engine's timeframe-origin weighting supports
    this). Returns the max weight among zones whose origin is HTF
    (source in {pdl_pdh, h1}) — 0.0 when only LTF cluster zones exist.
    Continuous, not a boolean: the caller grades with it.
    """
    best = 0.0
    for z in zones or []:
        if str(z.get("source", "")) in ("pdl_pdh", "h1"):
            best = max(best, float(z.get("weight", 0.0)))
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Zone interaction — sweep wick that closes back inside (spec ss. 6B/7/10)
# ─────────────────────────────────────────────────────────────────────────────

def sweep_wick_interaction(df: pd.DataFrame, i: int, zones: List[Dict[str, Any]],
                           direction: str, atr: float) -> Optional[Dict[str, Any]]:
    """Detect a sweep wick at a qualifying zone for the trade direction.

    LONG: support zone whose lower edge was pierced by the wick (penetration
    >= 0.10 ATR beyond edge_lo) but the CLOSE is back inside the zone
    (>= edge_lo + 0.15 ATR). Mirror for SHORT at resistance.

    Returns dict(zone, wick_extreme, penetration_atr, zone_weight) or None.
    """
    if not zones or i < 2 or atr <= 0:
        return None
    hi_ = float(df["high"].iloc[i])
    lo_ = float(df["low"].iloc[i])
    cl_ = float(df["close"].iloc[i])
    best = None
    for z in zones:
        if z["polarity"] == "support" and direction == "LONG":
            pierced = lo_ < z["edge_lo"] - 0.10 * atr
            back_inside = cl_ >= z["edge_lo"] + 0.15 * atr
            wick_x = lo_
        elif z["polarity"] == "resistance" and direction == "SHORT":
            pierced = hi_ > z["edge_hi"] + 0.10 * atr
            back_inside = cl_ <= z["edge_hi"] - 0.15 * atr
            wick_x = hi_
        else:
            continue
        if not (pierced and back_inside):
            continue
        pen = (z["edge_lo"] - lo_) / atr if direction == "LONG" \
            else (hi_ - z["edge_hi"]) / atr
        cand = dict(zone=z, wick_extreme=wick_x,
                    penetration_atr=round(pen, 2),
                    zone_weight=z["weight"])
        if best is None or cand["zone_weight"] > best["zone_weight"]:
            best = cand
    return best



def recent_sweep_interaction(df: pd.DataFrame, i: int,
                             zones: List[Dict[str, Any]], direction: str,
                             atr: float, look: int = 3) -> Optional[Dict[str, Any]]:
    """A sweep wick in the last `look` closed bars, not only on the signal bar.

    A swing zone is a process: the wick prints, the close rejects, and the
    entry is the retest one or two bars later.  Requiring the wick and the
    signal on the SAME 15M bar made the path structurally blind to the normal
    sequence.  The zone must have existed at the interaction bar (checked via
    its formed/last_bar stamp when present), so this cannot use a level the
    market printed after the wick.
    """
    if not zones or atr <= 0:
        return None
    for back in range(0, max(0, int(look))):
        j = i - back
        if j < 2:
            continue
        inter = sweep_wick_interaction(df, j, zones, direction, atr)
        if inter is None:
            continue
        z = inter.get("zone", {})
        formed = z.get("formed", z.get("last_bar"))
        try:
            if formed is not None and int(formed) > j:
                continue
        except Exception:
            pass
        out = dict(inter)
        out["interaction_bar"] = j
        out["bars_since"] = i - j
        return out
    return None


def _zone_clear_path(zones: List[Dict[str, Any]], direction: str,
                     entry: float, target: float,
                     skip_core: Optional[float] = None,
                     max_weight: float = 0.60) -> bool:
    """True when no heavy opposing zone sits between entry and target."""
    lo, hi = (entry, target) if entry <= target else (target, entry)
    for z in zones or []:
        c = float(z.get("core", 0.0))
        if c <= lo + 1e-9 or c >= hi - 1e-9:
            continue
        if skip_core is not None and abs(c - float(skip_core)) < 1e-9:
            continue
        if float(z.get("weight", 0.0)) >= max_weight:
            return False
    return True

def structural_break_confirmed(df: pd.DataFrame, i: int, direction: str,
                               atr: float) -> bool:
    """Meaningful structural break in the trade direction within 3 bars.

    Same close-discipline as the sweep layer: a body close BEYOND the most
    recent opposite 5-bar extreme — body, not wick (spec s.11: meaningful,
    not one-candle noise).
    """
    if i < 8:
        return False
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    for back in range(0, 3):
        j = i - back
        if direction == "LONG":
            # close above the max HIGH of the 5 bars before j (body break)
            if c[j] > float(np.max(h[max(0, j - 5):j])):
                return True
        else:
            if c[j] < float(np.min(l[max(0, j - 5):j])):
                return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Target selection — next zone with weight, never RR-fantasy
# ─────────────────────────────────────────────────────────────────────────────

def zone_target(df: pd.DataFrame, i: int, entry: float, direction: str,
                zones: List[Dict[str, Any]], atr: float,
                used_zone_core: Optional[float] = None,
                min_weight: float = 0.4,
                max_dist_atr: float = 6.0) -> Optional[float]:
    """Next zone in the trade direction that clears min weight (SR spec s.16)."""
    cands = []
    for z in zones:
        if used_zone_core is not None and abs(z["core"] - used_zone_core) < 1e-9:
            continue  # don't target the zone we're trading from
        if direction == "LONG":
            if z["core"] <= entry + 0.2 * atr:
                continue
            d = z["core"] - entry
        else:
            if z["core"] >= entry - 0.2 * atr:
                continue
            d = entry - z["core"]
        if d > max_dist_atr * atr:
            continue
        cands.append((z["weight"], d, z["core"]))
    if not cands:
        return None
    # nearest zone among those clearing min weight
    cands = [c for c in cands if c[0] >= min_weight]
    if not cands:
        return None
    cands.sort(key=lambda x: x[1])
    return float(cands[0][2])


def session_extreme_target(df: pd.DataFrame, i: int, direction: str) -> Optional[float]:
    """Session expanding extreme (already shifts(1) — no same-bar leak)."""
    col = "session_high" if direction == "LONG" else "session_low"
    if col not in df.columns:
        return None
    v = df[col].iloc[i]
    if v is None or pd.isna(v):
        return None
    return float(v)


# ─────────────────────────────────────────────────────────────────────────────
# Trade construction
# ─────────────────────────────────────────────────────────────────────────────

def build_swing_trade(df: pd.DataFrame, i: int, direction: str,
                      atr: float,
                      interaction: Optional[Dict[str, Any]] = None
                      ) -> Optional[Dict[str, Any]]:
    """Full swing setup at bar i: zone + sweep wick + structural SL + zone TP.

    Strict-on-thesis, flexible-on-form: the wick must pierce a REAL zone and
    close back inside; SL beyond the wick extreme with a volatility buffer;
    TP at the next weighted zone or session extreme. Minimum RR 1.5 — a
    swing entry at a zone must pay for the wider structural stop.
    """
    zones = htf_zones(df, i, atr)
    if not zones:
        return None
    # SHARED TURNING-POINT STATE, SCALED UP (Bounce Intelligence, Sep 21 —
    # audit fix: previously defined but never called). Swing's TERMINAL_ZONE
    # only counts when the zone's weight comes from a 1H/4H origin
    # (htf_origin_weight), and the state's progressive read grades the
    # setup. GRADE (max_rr_floor shifts), never a gate.
    _tp_htf_w = htf_origin_weight(zones)
    _tp_state_name = "NO_FORMATION"
    _tp_conf = 0.0
    _tp_bottleneck = ""
    try:
        from .turning_point import read_turning_point as _rtp
        _tp = _rtp(df, i, lookback=20)
        _tp_state_name = str(_tp.get("state", "NO_FORMATION"))
        _tp_conf = float(_tp.get("confidence", 0.0))
        _tp_bottleneck = str(_tp.get("transition", ""))
        if str(_tp.get("direction")) != direction:
            _tp_conf *= 0.5  # state disagrees with the sweep direction
    except Exception:
        pass
    inter = interaction
    if inter is None:
        inter = sweep_wick_interaction(df, i, zones, direction, atr)
    if inter is None:
        return None
    z = inter["zone"]
    wick_x = inter["wick_extreme"]
    buf = _vol_buffer(atr)

    # REJECTION CLOSE (spec s.7/8 — "the close is evidence"): the signal bar
    # must close in the REJECTION direction. A short at resistance whose bar
    # closed in the TOP half of its range is momentum INTO the level, not a
    # rejection of it (Sep 16/18 forensics: bars=1 stops on entry-bar rallies
    # through the zone). The close back in the rejection half IS the model-A
    # confirmation; without it the setup is not developed — wait (NO TRADE is
    # a valid output; missing a trade is acceptable, chasing is not).
    cl_0 = float(df["close"].iloc[i])
    hi_0 = float(df["high"].iloc[i])
    lo_0 = float(df["low"].iloc[i])
    rng_0 = max(hi_0 - lo_0, 1e-9)
    if direction == "SHORT" and cl_0 > lo_0 + 0.5 * rng_0:
        return None
    if direction == "LONG" and cl_0 < hi_0 - 0.5 * rng_0:
        return None

    # ENTRY — wick-body rule: the next reaction wick tends to form at the
    # prior BODY, not the wick tip. Anchor at the zone's inner body shelf:
    # for LONG at support, the close shelf the sweep bar printed (inside the
    # zone); for SHORT, mirrored. Falls back to the zone core.
    cl_ = float(df["close"].iloc[i])
    if direction == "LONG":
        entry = min(max(cl_, z["edge_lo"] + 0.15 * atr), z["core"])
    else:
        entry = max(min(cl_, z["edge_hi"] - 0.15 * atr), z["core"])

    # SL — beyond the wick extreme (structural invalidation), volatility buffer.
    # LH-STRUCTURAL REFINEMENT (Sep 18 bar-238 forensics): when the zone-wick
    # extreme is FAR beyond the operative pullback structure, the trade's real
    # invalidation is the most recent lower high / higher low (the last 5-bar
    # extreme): breaking it proves the pullback structure resumed long before
    # the wick extreme matters. An SL inside that structure (the baseline's)
    # dies to bar-1 noise on a winning thesis; the wick-extreme SL fails the
    # RR gate and silently ships the noise SL. Take the LH-based SL when it is
    # materially tighter (>1.6x) than the wick SL — for sweep entries the wick
    # IS the recent extreme, so this never loosens a sweep stop.
    sl = (wick_x - buf) if direction == "LONG" else (wick_x + buf)
    _w5 = slice(max(0, i - 4), i + 1)
    _lh_x = (float(np.max(df["high"].to_numpy(float)[_w5])) if direction == "SHORT"
             else float(np.min(df["low"].to_numpy(float)[_w5])))
    _lh_sl = (_lh_x - buf) if direction == "LONG" else (_lh_x + buf)
    _r_wick = abs(entry - sl)
    _r_lh = abs(entry - _lh_sl)
    if (_r_lh >= 0.4 * atr and _r_wick > 1.6 * max(_r_lh, 1e-9)
            and ((_lh_sl < entry < sl) if direction == "LONG"
                 else (sl < entry < _lh_sl))):
        sl = _lh_sl

    # TP — next weighted zone; else session extreme; else reject
    tp = zone_target(df, i, entry, direction, zones, atr, used_zone_core=z["core"])
    if tp is None:
        tp = session_extreme_target(df, i, direction)
    if tp is None:
        return None

    # 5R LEG TARGET (calibration: 20-120 pt runs, Sep 20): when the zone TP
    # pays < 2.5R, extend to the next ZONE beyond it that pays >= 3R (the
    # leg's real destination is the opposing liquidity, not the first shelf).
    risk0 = abs(entry - sl)
    if risk0 > 1e-9 and abs(tp - entry) < 2.5 * risk0:
        deeper = zone_target(df, i, entry, direction, zones, atr,
                             used_zone_core=None, min_weight=0.35,
                             max_dist_atr=10.0)
        if deeper is not None:
            d_rr = abs(deeper - entry) / risk0
            beyond = (deeper > tp) if direction == "LONG" else (deeper < tp)
            if (beyond and d_rr >= 3.0
                    and _zone_clear_path(zones, direction, entry, deeper,
                                         skip_core=z["core"],
                                         max_weight=max(0.60, 0.8 * float(z.get("weight", 0.0))))):
                tp = deeper

    # 10-25R ROOM CHECK (Bounce Intelligence, Sep 21): swing is the same
    # turning-point state machine scaled up — its target side needs room for
    # the 10-25R class, not just 5R. The zone TP stays structural (never
    # RR-fantasy, spec s.16), so this is graded as a PREFERENCE, not a gate:
    # when a deeper weighted zone/session extreme exists that pays >= 10R
    # without crossing a higher-weight zone, take it; otherwise keep the    # structural TP and record the room class in the trigger tag.
    risk0 = abs(entry - sl)
    if risk0 > 1e-9:
        _rr_now = abs(tp - entry) / risk0
        # A 10-25R target is only credible when the turning-point state or an
        # HTF-origin edge supports the larger move.  Extending to it on a
        # NO_FORMATION read with only a 15M cluster is a lottery ticket, not a
        # structural target; the 5R zone stays.
        _room_evidence = (_tp_state_name in ("REVERSAL_TRIGGER", "TERMINAL_ZONE")
                          or _tp_conf >= 0.55 or _tp_htf_w >= 0.60)
        if _rr_now < 10.0 and _room_evidence:
            deeper10 = zone_target(df, i, entry, direction, zones, atr,
                                   used_zone_core=None, min_weight=0.30,
                                   max_dist_atr=25.0)
            if deeper10 is not None:
                _d10_rr = abs(deeper10 - entry) / risk0
                _beyond = (deeper10 > tp) if direction == "LONG" else (deeper10 < tp)
                if (_beyond and _d10_rr >= 10.0
                        and _zone_clear_path(zones, direction, entry, deeper10,
                                             skip_core=z["core"],
                                             max_weight=max(0.60, 0.8 * float(z.get("weight", 0.0))))):
                    tp = deeper10

    risk = abs(entry - sl)
    reward = abs(tp - entry)
    if risk < 1e-9:
        return None
    rr = reward / risk
    # STATE-GRADED QUALITY FLOOR (grade, not gate): a REVERSAL_TRIGGER or
    # TERMINAL_ZONE read at an HTF-origin edge relaxes the RR floor to 1.6
    # (the turning-point evidence substitutes for raw RR); a NO_FORMATION
    # read at a non-HTF edge tightens it to 2.4 (the setup must pay more to
    # overcome the missing progressive evidence). Everything in between
    # keeps the baseline 2.0. The floor is the ONLY thing this moves —
    # candidate generation is untouched.
    _floor = 2.0
    if _tp_state_name in ("REVERSAL_TRIGGER", "TERMINAL_ZONE") and _tp_htf_w >= 0.6:
        _floor = 1.6
    elif _tp_state_name == "NO_FORMATION" and _tp_htf_w < 0.35:
        _floor = 2.4
    if rr < _floor:
        return None
    return dict(direction=direction, entry=round(entry, 2), sl=round(sl, 2),
                tp=round(tp, 2), rr=round(rr, 3),
                zone_name=z["name"], zone_weight=z["weight"],
                penetration_atr=inter["penetration_atr"],
                tp_state=_tp_state_name, tp_confidence=round(_tp_conf, 3),
                tp_bottleneck=_tp_bottleneck, htf_origin_weight=round(_tp_htf_w, 3),
                trigger="SWING_ZONE_SWEEP")


def transform_baseline_trade(df: pd.DataFrame, i: int, trade: dict,
                             atr: float) -> Optional[dict]:
    """Convert a baseline trade at a qualifying zone into swing geometry.

    Conditions (all must hold — strict on thesis):
      * the baseline direction has a sweep-wick interaction at a REAL zone
        (this bar or within the last 2 bars — the interaction that produced
        the signal),
      * no strong acceptance beyond the zone (body closes) — a genuine
        breakout through the zone kills the reversal thesis (spec s.21),
      * swing geometry improves the triple: RR stays >= 1.5 and the stop is
        STRUCTURAL (beyond the wick) rather than the baseline's level.

    Returns {entry, sl, tp, rr, zone_name, ...} or None (keep baseline).
    """
    direction = str(trade.get("direction", ""))
    if direction not in ("LONG", "SHORT"):
        return None
    zones = htf_zones(df, i, atr)
    if not zones:
        return None
    # interaction within the last 2 bars (the signal's cause)
    for back in range(0, 2):
        j = i - back
        if j < 2:
            continue
        inter = sweep_wick_interaction(df, j, zones, direction, atr)
        if inter is not None:
            break
    else:
        return None

    # acceptance check: any of the last 2 bars closing a large body BEYOND
    # the zone = acceptance, not rejection (spec s.21) -> not a swing trade
    cl2 = float(df["close"].iloc[i])
    op2 = float(df["open"].iloc[i])
    rng2 = max(float(df["high"].iloc[i]) - float(df["low"].iloc[i]), 1e-9)
    body_ratio = abs(cl2 - op2) / rng2
    z = inter["zone"]
    if body_ratio > 0.62:
        if direction == "LONG" and cl2 < z["edge_lo"] - 0.2 * atr:
            return None
        if direction == "SHORT" and cl2 > z["edge_hi"] + 0.2 * atr:
            return None

    # Build from the interaction that actually caused the signal.  The old
    # call re-detected the wick on the CURRENT bar, so a prior-bar wick (the
    # normal swing sequence) always returned None and the transform was dead.
    built = build_swing_trade(df, i, direction, atr, interaction=inter)
    if built is None:
        return None
    # must beat or equal the baseline's own RR to justify the re-anchor
    try:
        _b_ep = float(trade.get("entry_price", 0.0))
        _b_sl = float(trade.get("stop_loss", 0.0))
        _b_tp = float(trade.get("take_profit", 0.0))
        _b_rr = abs(_b_tp - _b_ep) / max(abs(_b_ep - _b_sl), 1e-9)
    except Exception:
        _b_rr = 0.0
    if built["rr"] < max(1.5, _b_rr * 0.9):
        return None
    return built
