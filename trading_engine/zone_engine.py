"""Zone Engine — Unified S/R zone map for entries, targets, and stops.

Consumes the KeyLevelRegistry and exposes zone-aware queries:

  - zone_proximity_score(price, direction, atr)
      Returns a 0-1 score representing how well the price is positioned
      near a high-weight zone in the favorable direction.

  - best_target(price, direction, atr, min_weight=0.3)
      Returns the next zone in the trade direction that clears a minimum
      weight threshold — used for TP selection.

  - structural_stop(price, direction, atr)
      Returns the far edge of the nearest opposing zone — used for SL
      placement. The stop meaning becomes "this zone failed to hold."

  - zone_ceiling_floor(price, atr)
      Returns (ceiling_weight, floor_weight) for scoring.py's
      contradiction penalty chain.

Usage in scoring.py:
    from .zone_engine import ZoneEngine
    ze = ZoneEngine(registry)
    proximity = ze.zone_proximity_score(price, "LONG", atr)

Usage in opportunity.py (_crt_sniper_trade, _compute_sl_tp):
    from .zone_engine import ZoneEngine
    ze = ZoneEngine(registry)
    tp = ze.best_target(entry, direction, atr)
    sl = ze.structural_stop(entry, direction, atr)

This module is a pure-read consumer of KeyLevelRegistry — it does NOT
detect levels, it only queries them.
"""
from __future__ import annotations

from typing import Optional, List, Tuple
import numpy as np

try:
    from .key_level_registry import (
        KeyLevelRegistry, KeyLevel, LifecycleState, LevelType,
    )
except ImportError:
    KeyLevelRegistry = None


# ── MTF origin weights (from spec Part D) ──────────────────────────────
_TF_WEIGHTS = {"4H": 0.30, "1H": 0.35, "15M": 0.25, "5M": 0.10}

# ── Touch quality decay (diminishing, eventually negative) ─────────────
# First touch = full validation. Each subsequent touch spends the zone.
# 0 touches = 1.0, 1 = 0.95, 2 = 0.85, 3 = 0.70, 4 = 0.50, 5+ = <0.5
_TOUCH_QUALITY = {0: 1.0, 1: 0.95, 2: 0.85, 3: 0.70, 4: 0.50, 5: 0.35, 6: 0.20}

# ── Freshness bonus ────────────────────────────────────────────────────
_FRESH_BONUS = 1.2   # untested zones get 20% weight boost
_TESTED_PENALTY = 0.8  # tested zones get 20% weight reduction


class ZoneEngine:
    """Lightweight zone-aware query layer over KeyLevelRegistry.

    This is a stateless read-only wrapper — it does NOT maintain its own
    level list.  All data comes from the registry scanned per-bar in
    build_enhancement.
    """

    def __init__(self, registry: Optional[KeyLevelRegistry] = None):
        self._reg = registry
        # PERF (Sep 27, profiled): weight cache — see _zone_weight.
        self._w_cache = {}

    @property
    def has_registry(self) -> bool:
        return self._reg is not None and len(self._reg.levels) > 0

    def _active_levels(self) -> List[KeyLevel]:
        """Return active, non-invalidated levels.

        Includes FRESH/TESTED/REACTED/APPROACHING/MITIGATED as full-weight,
        FLIPPED as reduced-weight (polarity flip = first retest is sharp),
        and recently-BROKEN (< 50 bars) as low-weight (structural residue).
        """
        if not self.has_registry:
            return []
        result = []
        for lv in self._reg.levels.values():
            if lv.invalidated:
                continue
            if lv.lifecycle == LifecycleState.INVALID:
                continue
            if lv.lifecycle == LifecycleState.BROKEN:
                # Only include recently broken levels as structural residue
                age = getattr(lv, 'last_reaction_bar', 0)
                if age > 0 and hasattr(self._reg, '_current_bar'):
                    bar_age = self._reg._current_bar - age
                else:
                    bar_age = 0
                if bar_age < 50:  # recently broken still has meaning
                    result.append(lv)
                continue
            result.append(lv)
        return result

    def _zone_weight(self, lv: KeyLevel) -> float:
        """Compute composite zone weight per spec Part B.

        PERF (Sep 27, profiled): 674k calls / 98s on one sep18 day because
        every zone query re-lists every level. A level's weight inputs
        (tests, source_tf, lifecycle, formed/last-test bars) change only
        inside registry.scan_bar, and the decision loop never rescans —
        so the weight is stable for the object's lifetime in this engine.
        Cached by id(): exact parity, not a shortcut.
        """
        cached = self._w_cache.get(id(lv))
        if cached is not None:
            return cached
        w = self._compute_zone_weight(lv)
        self._w_cache[id(lv)] = w
        return w

    def _compute_zone_weight(self, lv: KeyLevel) -> float:
        # 1. Confluence count (number of independent sources merged)
        #    We approximate this from the level's test count + quality
        confluence = 1.0 + min(lv.tests, 5) * 0.1  # 1.0 - 1.5

        # 2. Timeframe origin weight
        tf_weight = _TF_WEIGHTS.get(lv.source_tf, 0.15)

        # 3. Touch quality (diminishing)
        touch_q = _TOUCH_QUALITY.get(min(lv.tests, 6), 0.20)

        # 4. Freshness — FLIPPED gets bonus (first retest after flip is sharp)
        if lv.lifecycle == LifecycleState.FRESH:
            fresh_mult = _FRESH_BONUS
        elif lv.lifecycle == LifecycleState.FLIPPED:
            fresh_mult = 1.15  # flip bonus (throwback)
        elif lv.lifecycle == LifecycleState.BROKEN:
            fresh_mult = 0.6   # structural residue, reduced
        else:
            fresh_mult = _TESTED_PENALTY

        # 5. Age decay (never to zero)
        age = max(0, lv.last_test_bar - lv.formed_bar) if lv.last_test_bar > 0 else 0
        decay = max(0.3, 1.0 - 0.005 * age)  # ~30% floor over 140 bars

        weight = (
            0.35 * confluence
            + 0.30 * tf_weight
            + 0.20 * touch_q
            + 0.15 * fresh_mult
        ) * decay

        return float(np.clip(weight, 0.05, 1.0))

    def zone_proximity_score(self, price: float, direction: str,
                             atr: float, max_dist_atr: float = 3.0) -> float:
        """Score 0-1: how well is price positioned near a zone in the
        favorable direction.

        For LONG: proximity to support zones below price.
        For SHORT: proximity to resistance zones above price.

        Higher weight zones and closer distances score higher.
        """
        levels = self._active_levels()
        if not levels or atr <= 0:
            return 0.0

        best_score = 0.0
        for lv in levels:
            dist = abs(lv.price - price)
            if dist > max_dist_atr * atr:
                continue

            # Direction relevance
            if direction == "LONG" and lv.price >= price:
                continue
            if direction == "SHORT" and lv.price <= price:
                continue

            w = self._zone_weight(lv)
            # Distance factor: closer = stronger (exponential decay)
            dist_factor = np.exp(-2.0 * dist / (atr + 1e-9))
            score = w * dist_factor
            best_score = max(best_score, score)

        return float(np.clip(best_score, 0.0, 1.0))

    def best_target(self, price: float, direction: str, atr: float,
                    min_weight: float = 0.25,
                    max_dist_atr: float = 5.0) -> Optional[float]:
        """Return the next zone in the trade direction that clears a minimum
        weight threshold — used for TP selection.

        Does NOT skip past a strong zone to reach a weaker distant one.
        Returns None if no suitable zone found.
        """
        levels = self._active_levels()
        if not levels or atr <= 0:
            return None

        candidates = []
        for lv in levels:
            dist = abs(lv.price - price)
            if dist > max_dist_atr * atr:
                continue

            # Direction: target is in the direction of the trade
            if direction == "LONG" and lv.price <= price:
                continue
            if direction == "SHORT" and lv.price >= price:
                continue

            w = self._zone_weight(lv)
            if w < min_weight:
                continue

            candidates.append((lv.price, w, dist))

        if not candidates:
            return None

        # Sort by weight descending — prefer strongest zone first
        candidates.sort(key=lambda x: (-x[1], x[2]))
        return candidates[0][0]

    def structural_stop(self, price: float, direction: str, atr: float,
                        max_dist_atr: float = 3.0) -> Optional[float]:
        """Return the far edge of the nearest opposing zone — used for SL.

        For LONG: nearest resistance above (zone_top + buffer).
        For SHORT: nearest support below (zone_bot - buffer).

        The stop meaning becomes: "this zone failed to hold."
        """
        levels = self._active_levels()
        if not levels or atr <= 0:
            return None

        candidates = []
        for lv in levels:
            dist = abs(lv.price - price)
            if dist > max_dist_atr * atr:
                continue

            # Opposing zone
            if direction == "LONG" and lv.price <= price:
                continue
            if direction == "SHORT" and lv.price >= price:
                continue

            w = self._zone_weight(lv)
            candidates.append((lv.price, w, dist))

        if not candidates:
            return None

        # Sort by distance — nearest opposing zone
        candidates.sort(key=lambda x: x[2])
        zone_price = candidates[0][0]
        buf = 0.15 * atr  # small buffer beyond zone edge

        if direction == "LONG":
            return zone_price + buf
        else:
            return zone_price - buf

    def zone_ceiling_floor(self, price: float, atr: float,
                           max_dist_atr: float = 3.0) -> Tuple[float, float]:
        """Return (ceiling_weight, floor_weight) for scoring.py.

        ceiling = cumulative weight of resistance zones above price.
        floor = cumulative weight of support zones below price.

        Used in the contradiction penalty chain.
        """
        levels = self._active_levels()
        if not levels or atr <= 0:
            return 0.0, 0.0

        ceiling = 0.0
        floor = 0.0
        for lv in levels:
            dist = abs(lv.price - price)
            if dist > max_dist_atr * atr:
                continue

            w = self._zone_weight(lv)
            dist_factor = np.exp(-1.5 * dist / (atr + 1e-9))
            weighted = w * dist_factor

            if lv.price > price:
                ceiling += weighted
            elif lv.price < price:
                floor += weighted

        return float(np.clip(ceiling, 0.0, 1.0)), float(np.clip(floor, 0.0, 1.0))

    def nearest_zone_price(self, price: float, direction: str,
                           atr: float, max_dist_atr: float = 3.0) -> Optional[float]:
        """Return the nearest zone price in the given direction (for entry refinement)."""
        levels = self._active_levels()
        if not levels or atr <= 0:
            return None

        candidates = []
        for lv in levels:
            dist = abs(lv.price - price)
            if dist > max_dist_atr * atr:
                continue
            if direction == "LONG" and lv.price >= price:
                continue
            if direction == "SHORT" and lv.price <= price:
                continue
            candidates.append((lv.price, dist))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[1])
        return candidates[0][0]

    def get_zone_summary(self, price: float, atr: float) -> dict:
        """Return a diagnostic summary of nearby zones for logging."""
        levels = self._active_levels()
        nearby = []
        for lv in levels:
            dist = abs(lv.price - price)
            if dist > 5.0 * atr:
                continue
            nearby.append({
                "price": round(lv.price, 2),
                "type": lv.level_type.value,
                "tf": lv.source_tf,
                "weight": round(self._zone_weight(lv), 3),
                "tests": lv.tests,
                "lifecycle": lv.lifecycle.value,
                "dist_atr": round(dist / max(atr, 1e-9), 2),
            })
        nearby.sort(key=lambda x: x["dist_atr"])
        return {"zones_nearby": len(nearby), "top_5": nearby[:5]}
