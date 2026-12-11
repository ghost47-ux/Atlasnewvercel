"""Body-based CRT key-level map.

The CRT playbook distinguishes a liquidity sweep from a tradeable sweep: the
range must be anchored to a *closing-price* A/V/OC/SBR/RBS/QMR level.  This
module deliberately builds observations only from bars available at each row.
It is shared by CRT and APA; no signal is emitted here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _empty(n: int):
    return {
        "kl_support": np.full(n, np.nan), "kl_resistance": np.full(n, np.nan),
        "kl_support_type": np.full(n, "", dtype=object),
        "kl_resistance_type": np.full(n, "", dtype=object),
        "kl_support_fresh": np.zeros(n, bool), "kl_resistance_fresh": np.zeros(n, bool),
        "kl_support_tests": np.zeros(n, int), "kl_resistance_tests": np.zeros(n, int),
        "kl_qmr_support": np.full(n, np.nan), "kl_qmr_resistance": np.full(n, np.nan),
    }


def add_key_levels(df: pd.DataFrame, pivot_span: int = 2) -> pd.DataFrame:
    """Attach nearest body-based A/V/OC/SBR/RBS/QMR observations.

    A and V pivots are only known after ``pivot_span`` later closed bars.  A
    level becomes SBR/RBS only after a *body close* through it.  Freshness is
    based on wick tests since formation, which preserves the playbook's
    distinction between untouched and repeatedly consumed levels.
    """
    n = len(df)
    if not n or not {"open", "high", "low", "close"}.issubset(df.columns):
        return df
    out = _empty(n)
    op = df.open.to_numpy(float); hi = df.high.to_numpy(float)
    lo = df.low.to_numpy(float); cl = df.close.to_numpy(float)
    atr = df["atr"].to_numpy(float) if "atr" in df else np.full(n, np.nan)
    # Active levels are dictionaries, never future-labelled pivots.
    supports, resistances = [], []

    def add(bucket, price, kind, formed):
        if np.isfinite(price):
            bucket.append({"price": float(price), "kind": kind, "formed": formed,
                           "tests": 0, "broken": False})

    for i in range(n):
        # Confirm an A/V close pivot only now, not at its historical pivot bar.
        p = i - pivot_span
        if p >= pivot_span:
            window = cl[p - pivot_span:p + pivot_span + 1]
            if len(window) == 2 * pivot_span + 1:
                if cl[p] >= np.max(window): add(resistances, cl[p], "A", i)
                if cl[p] <= np.min(window): add(supports, cl[p], "V", i)
        # OC level: the gap/overlap interface between two consecutive
        # same-colour candles.  It is not a body midpoint: the level is the
        # near edge of the space (the edge price reaches first).  Bullish
        # pairs are demand/support; bearish pairs are supply/resistance.
        if i >= 1:
            prev_bull = cl[i - 1] >= op[i - 1]; bull = cl[i] >= op[i]
            width = abs(op[i] - cl[i - 1])
            a_i = atr[i] if np.isfinite(atr[i]) else 0.0
            tol = max(0.04 * a_i, 0.02)
            if prev_bull == bull and width > tol and width <= 1.5 * max(a_i, tol):
                edge = max(cl[i - 1], op[i]) if bull else min(cl[i - 1], op[i])
                add(supports if bull else resistances, edge, "OC", i)
        # A body close through a level changes role; do not change role on wicks.
        for src, dst, old, new, crossed in (
            (supports, resistances, "V", "SBR", lambda x: cl[i] < x),
            (resistances, supports, "A", "RBS", lambda x: cl[i] > x),
        ):
            for level in list(src):
                if not level["broken"] and crossed(level["price"]):
                    level["broken"] = True
                    dst.append({"price": level["price"], "kind": new, "formed": i,
                                "tests": 0, "broken": False})
        # Wick tests consume freshness, but cannot manufacture a break.
        for bucket in (supports, resistances):
            for level in bucket:
                if not level["broken"] and i > level["formed"] and lo[i] <= level["price"] <= hi[i]:
                    level["tests"] += 1
        # QMR approximation from confirmed close pivots: shoulder / head / break.
        # It is an observation until a later retest; never an instant entry.
        if i >= 6:
            recent = cl[max(0, i - 6):i + 1]
            if len(recent) == 7:
                if recent[2] > recent[1] and recent[2] > recent[4] and recent[4] > recent[5] and cl[i] < recent[3]:
                    out["kl_qmr_resistance"][i] = recent[2]
                    add(resistances, recent[2], "QMR", i)
                if recent[2] < recent[1] and recent[2] < recent[4] and recent[4] < recent[5] and cl[i] > recent[3]:
                    out["kl_qmr_support"][i] = recent[2]
                    add(supports, recent[2], "QMR", i)
        live_s = [x for x in supports if not x["broken"] and x["price"] <= cl[i]]
        live_r = [x for x in resistances if not x["broken"] and x["price"] >= cl[i]]
        if live_s:
            x = max(live_s, key=lambda z: z["price"])
            out["kl_support"][i], out["kl_support_type"][i] = x["price"], x["kind"]
            out["kl_support_tests"][i] = x["tests"]; out["kl_support_fresh"][i] = x["tests"] == 0
        if live_r:
            x = min(live_r, key=lambda z: z["price"])
            out["kl_resistance"][i], out["kl_resistance_type"][i] = x["price"], x["kind"]
            out["kl_resistance_tests"][i] = x["tests"]; out["kl_resistance_fresh"][i] = x["tests"] == 0
    for name, values in out.items(): df[name] = values
    return df


def key_level_for_sweep(row: pd.Series, side: str, atr: float,
                         registry=None):
    """Return the nearest relevant closed level across 4H, 1H, M15, AND zone engine.

    SPEC 15.1: The zone engine provides a unified S/R map. When available,
    zone-engine levels (A/V/OC/SBR/RBS/QMR) take priority because they
    carry confluence weight and lifecycle state.

    The source timeframe remains part of the evidence.  A lower-timeframe
    level is not allowed to masquerade as a Daily/4H level just because it is
    numerically closer to price.
    """
    suffix = "support" if side == "LONG" else "resistance"
    candidates = []
    for prefix, source, weight in (("mtf_4h_kl_", "4H", 0), ("mtf_1h_kl_", "1H", 1), ("kl_", "15M", 2)):
        col = f"{prefix}{suffix}"
        try:
            price = float(row.get(col, np.nan))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(price):
            continue
        kind = str(row.get(f"{prefix}{suffix}_type", ""))
        fresh = bool(row.get(f"{prefix}{suffix}_fresh", False))
        candidates.append((weight, abs(float(row.get("close", price)) - price), price, kind, fresh, source))

    # SPEC 15.1: Add zone engine levels as highest-priority candidates
    # Zone engine levels carry confluence weight and lifecycle state
    if registry is not None:
        try:
            from .zone_engine import ZoneEngine
            ze = ZoneEngine(registry)
            if ze.has_registry:
                px = float(row.get("close", 0.0))
                active = ze._active_levels()
                for lv in active:
                    # Only consider levels in the relevant direction
                    if side == "LONG" and lv.level_type.value in ("A", "RBS"):
                        continue  # A-Shape and RBS are resistance, not support
                    if side == "SHORT" and lv.level_type.value in ("V", "SBR"):
                        continue  # V-Shape and SBR are support, not resistance
                    dist = abs(px - lv.price)
                    if dist <= 1.5 * atr:  # within 1.5 ATR = relevant
                        # Zone weight determines priority (higher weight = more important)
                        zone_weight = getattr(lv, 'quality', 0.6)
                        # Give zone levels weight -1 (higher priority than 4H)
                        # because they carry confluence and lifecycle state
                        candidates.append((-1, dist, lv.price,
                                          f"ZONE_{lv.level_type.value}",
                                          lv.lifecycle.value == "FRESH",
                                          "ZONE"))
        except Exception:
            pass

    if not candidates:
        return None
    # Prefer zone engine levels first (weight -1), then 4H, 1H, 15M
    _, _, price, kind, fresh, source = min(candidates, key=lambda value: (value[0] if value[1] <= .35 * atr else 9, value[1], value[0]))
    return {"price": price, "type": f"{source}_{kind}", "fresh": fresh,
            "source_tf": source, "tolerance": max(0.20 * atr, 0.05)}
