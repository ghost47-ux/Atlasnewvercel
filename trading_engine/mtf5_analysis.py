"""
mtf5_analysis.py — 5M Timeframe Entry Analysis
================================================

The 5M timeframe is where intraday setups PLAY OUT. On the 5M chart,
10-15 sequential candles form a "leg" — a directional move. At the END
of these legs, price leaves WICKS at extreme levels. These wick extremes
become the SUPPORT/RESISTANCE ZONES where the market BOUNCES.

The bot should:
1. Analyze 5M candles in GROUPS of 10-15 (sequential legs)
2. Detect where legs END (wick extremes = bounce points)
3. Build S/R zones from looking LEFT at previous 5M wicks
4. Place LIMIT entries at these wick extremes when the 15M signal aligns
5. Use the wick extreme as the entry, with SL beyond the wick

This is how intraday traders actually trade:
- They don't enter at body closes
- They enter at wick extremes where the market bounced before
- They use LIMIT orders at these levels
- The wick IS the entry zone

All functions are no-lookahead: bar i only reads bars <= i.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class MTF5Leg:
    """A leg on the 5M timeframe: sequential candles in one direction."""
    start_idx: int
    end_idx: int
    direction: str          # "LONG" or "SHORT"
    length: int             # number of 5M candles
    displacement: float     # total price movement (points)
    displacement_atr: float # displacement in ATR units
    wick_extreme: float     # the most extreme wick (entry level)
    wick_extreme_idx: int   # bar index of the wick extreme
    body_quality: float     # avg body size / ATR (higher = cleaner leg)
    wick_quality: float     # avg wick ratio (higher = more rejection at extreme)
    close_quality: float    # avg close position (0=low, 1=high)


@dataclass
class MTF5Zone:
    """A support/resistance zone on the 5M timeframe."""
    price: float            # zone center
    zone_top: float         # zone upper bound
    zone_bot: float         # zone lower bound
    zone_type: str          # "SUPPORT" or "RESISTANCE"
    strength: int           # number of wick touches
    source: str             # "WICK_CLUSTER" | "LEG_EXTREME" | "SWEEP"
    bars: List[int]         # bar indices that touched this zone
    last_touch_idx: int     # most recent bar that touched
    distance_atr: float     # distance from current price in ATR


@dataclass
class MTF5Entry:
    """A LIMIT entry signal from 5M analysis."""
    price: float            # LIMIT entry price (wick extreme)
    direction: str          # "LONG" or "SHORT"
    sl: float               # stop loss (beyond the wick)
    tp: float               # take profit (next liquidity pool)
    rr: float               # risk:reward ratio
    zone: MTF5Zone          # the zone this entry is based on
    quality: float          # 0-1
    description: str        # human-readable


# ─── 5M LEG DETECTION ───────────────────────────────────────────────────────

def detect_5m_legs(
    m5_df: pd.DataFrame,
    end_idx: int,
    max_legs: int = 5,
    min_candles: int = 3,
    lookback_bars: int = 60,
) -> List[MTF5Leg]:
    """Detect legs on the 5M timeframe.

    A leg is a sequence of 10-15 (or more) sequential candles moving
    in one direction. The leg's END is where the wick extreme forms —
    this is the entry point for a LIMIT order.

    lookback_bars: how many 5M bars to look back (60 bars = 5 hours)
    """
    if m5_df is None or m5_df.empty or end_idx < 0 or end_idx >= len(m5_df):
        return []

    hi = m5_df["high"].to_numpy()
    lo = m5_df["low"].to_numpy()
    cl = m5_df["close"].to_numpy()
    op = m5_df["open"].to_numpy()

    start = max(0, end_idx - lookback_bars)

    # Compute ATR for normalization
    ranges = hi[start:end_idx+1] - lo[start:end_idx+1]
    ranges = np.maximum(ranges, 1e-10)
    atr = float(np.mean(ranges[-20:])) if len(ranges) >= 20 else float(np.mean(ranges))

    legs = []
    current_end = end_idx

    for _ in range(max_legs):
        if current_end - start < min_candles:
            break

        # Determine direction from the last candle
        if cl[current_end] >= op[current_end]:
            leg_dir = "LONG"
        else:
            leg_dir = "SHORT"

        # Walk back to find the leg start
        leg_start = current_end
        for j in range(current_end, start, -1):
            if leg_dir == "LONG":
                # Bullish leg: walk back while bearish candles or lower lows
                if cl[j] <= op[j] or (j > start and lo[j] < lo[j-1]):
                    leg_start = j
                else:
                    break
            else:
                # Bearish leg: walk back while bullish candles or higher highs
                if cl[j] >= op[j] or (j > start and hi[j] > hi[j-1]):
                    leg_start = j
                else:
                    break

        leg_len = current_end - leg_start + 1
        if leg_len < min_candles:
            break

        # Extract leg data
        leg_slice = slice(leg_start, current_end + 1)
        leg_hi = hi[leg_slice]
        leg_lo = lo[leg_slice]
        leg_cl = cl[leg_slice]
        leg_op = op[leg_slice]

        # Direction displacement
        if leg_dir == "LONG":
            displacement = float(leg_cl[-1] - leg_lo.min())
            wick_extreme = float(leg_lo.min())
            wick_extreme_idx = leg_start + int(np.argmin(leg_lo))
        else:
            displacement = float(leg_hi.max() - leg_cl[-1])
            wick_extreme = float(leg_hi.max())
            wick_extreme_idx = leg_start + int(np.argmax(leg_hi))

        disp_atr = displacement / max(atr, 1e-9)

        # Body quality: how clean are the candles?
        bodies = np.abs(leg_cl - leg_op)
        avg_body = float(np.mean(bodies)) / max(atr, 1e-9)

        # Wick quality: how much rejection at the extreme?
        if leg_dir == "LONG":
            # Lower wicks = rejection of lower prices
            lower_wicks = np.minimum(leg_cl, leg_op) - leg_lo
            wick_quality = float(np.mean(lower_wicks / np.maximum(ranges[leg_slice], 1e-10)))
        else:
            # Upper wicks = rejection of higher prices
            upper_wicks = leg_hi - np.maximum(leg_cl, leg_op)
            wick_quality = float(np.mean(upper_wicks / np.maximum(ranges[leg_slice], 1e-10)))

        # Close quality: where do candles close?
        close_pos = (leg_cl - leg_lo) / np.maximum(leg_hi - leg_lo, 1e-10)
        close_quality = float(np.mean(close_pos))

        legs.append(MTF5Leg(
            start_idx=leg_start,
            end_idx=current_end,
            direction=leg_dir,
            length=leg_len,
            displacement=displacement,
            displacement_atr=disp_atr,
            wick_extreme=wick_extreme,
            wick_extreme_idx=wick_extreme_idx,
            body_quality=avg_body,
            wick_quality=wick_quality,
            close_quality=close_quality,
        ))

        # Move to the prior leg
        current_end = leg_start - 1

    return legs


# ─── 5M SUPPORT/RESISTANCE ZONE DETECTION ───────────────────────────────────

def detect_5m_zones(
    m5_df: pd.DataFrame,
    current_idx: int,
    atr: float,
    lookback_bars: int = 120,
    cluster_tolerance_atr: float = 0.25,
    min_touches: int = 2,
) -> List[MTF5Zone]:
    """Detect support/resistance zones from 5M wick extremes.

    This is the KEY function: it looks LEFT at previous 5M candles
    and finds where wicks clustered at the same price level. These
    clusters are the zones where the market is likely to bounce.

    The zone detection works by:
    1. Collecting all wick extremes (lower wicks for support, upper for resistance)
    2. Clustering them by proximity (within cluster_tolerance_atr * ATR)
    3. Filtering for zones with min_touches or more touches
    4. Ranking by strength (more touches = stronger zone)
    """
    if m5_df is None or m5_df.empty or current_idx < lookback_bars:
        return []

    hi = m5_df["high"].to_numpy()
    lo = m5_df["low"].to_numpy()
    cl = m5_df["close"].to_numpy()
    op = m5_df["open"].to_numpy()

    start = max(0, current_idx - lookback_bars)
    tolerance = cluster_tolerance_atr * atr

    # Collect wick extremes
    support_candidates = []  # lower wicks = support
    resistance_candidates = []  # upper wicks = resistance

    for j in range(start, current_idx + 1):
        body_top = max(cl[j], op[j])
        body_bot = min(cl[j], op[j])
        range_val = hi[j] - lo[j]
        if range_val < 1e-10:
            continue

        # Lower wick = potential support (buyers stepped in)
        lower_wick = body_bot - lo[j]
        if lower_wick > 0.10 * atr:  # meaningful lower wick
            support_candidates.append((lo[j], j))

        # Upper wick = potential resistance (sellers stepped in)
        upper_wick = hi[j] - body_top
        if upper_wick > 0.10 * atr:  # meaningful upper wick
            resistance_candidates.append((hi[j], j))

    # Cluster support levels
    support_zones = _cluster_5m_zones(support_candidates, tolerance, "SUPPORT", atr, current_idx)

    # Cluster resistance levels
    resistance_zones = _cluster_5m_zones(resistance_candidates, tolerance, "RESISTANCE", atr, current_idx)

    # Filter for minimum touches
    zones = [z for z in support_zones + resistance_zones if z.strength >= min_touches]

    # Sort by strength (strongest first)
    zones.sort(key=lambda z: z.strength, reverse=True)

    return zones


def _cluster_5m_zones(
    candidates: list,
    tolerance: float,
    zone_type: str,
    atr: float,
    current_idx: int,
) -> List[MTF5Zone]:
    """Group wick extreme candidates into zones."""
    if not candidates:
        return []

    # Sort by price
    candidates.sort(key=lambda x: x[0])

    zones = []
    current_cluster = [candidates[0]]

    for price, bar_idx in candidates[1:]:
        if abs(price - current_cluster[-1][0]) <= tolerance:
            current_cluster.append((price, bar_idx))
        else:
            zone = _build_zone(current_cluster, zone_type, atr, current_idx)
            if zone is not None:
                zones.append(zone)
            current_cluster = [(price, bar_idx)]

    # Don't forget the last cluster
    zone = _build_zone(current_cluster, zone_type, atr, current_idx)
    if zone is not None:
        zones.append(zone)

    return zones


def _build_zone(
    cluster: list,
    zone_type: str,
    atr: float,
    current_idx: int,
) -> Optional[MTF5Zone]:
    """Build a zone from a cluster of wick extremes."""
    if not cluster:
        return None

    prices = [p for p, _ in cluster]
    bar_indices = [b for _, b in cluster]

    avg_price = float(np.mean(prices))
    zone_top = avg_price + 0.10 * atr  # small buffer
    zone_bot = avg_price - 0.10 * atr

    strength = len(cluster)
    source = "WICK_CLUSTER" if strength >= 3 else "LEG_EXTREME"

    # Distance from current price
    current_price_idx = min(current_idx, len(cluster) - 1)

    return MTF5Zone(
        price=avg_price,
        zone_top=zone_top,
        zone_bot=zone_bot,
        zone_type=zone_type,
        strength=strength,
        source=source,
        bars=bar_indices,
        last_touch_idx=max(bar_indices),
        distance_atr=0.0,  # will be computed by caller
    )


# ─── 5M LIQUIDITY ZONE DETECTION ────────────────────────────────────────────

def detect_5m_liquidity_zones(
    m5_df: pd.DataFrame,
    current_idx: int,
    atr: float,
    lookback_bars: int = 120,
) -> List[dict]:
    """Detect liquidity zones on the 5M timeframe.

    Liquidity zones are where STOP-LOSS ORDERS are clustered.
    These are the levels that smart money hunts aggressively:
    - Equal highs (EQH): multiple highs at the same level
    - Equal lows (EQL): multiple lows at the same level
    - Session highs/lows: where retail places stops

    The bot should TARGET these zones for entries — when price
    sweeps a liquidity zone and bounces, that's the CRT event.
    """
    if m5_df is None or m5_df.empty or current_idx < lookback_bars:
        return []

    hi = m5_df["high"].to_numpy()
    lo = m5_df["low"].to_numpy()

    start = max(0, current_idx - lookback_bars)
    tolerance = 0.20 * atr

    # Find equal highs (EQH) - clusters of highs at the same level
    eqh_candidates = [(hi[j], j) for j in range(start, current_idx + 1)]
    eqh_zones = _cluster_liquidity(eqh_candidates, tolerance, "EQH")

    # Find equal lows (EQL) - clusters of lows at the same level
    eql_candidates = [(lo[j], j) for j in range(start, current_idx + 1)]
    eql_zones = _cluster_liquidity(eql_candidates, tolerance, "EQL")

    # Combine and filter for significant clusters (3+ touches)
    zones = [z for z in eqh_zones + eql_zones if z["touches"] >= 3]
    zones.sort(key=lambda z: z["touches"], reverse=True)

    return zones


def _cluster_liquidity(candidates: list, tolerance: float, zone_type: str) -> list:
    """Cluster liquidity candidates into zones."""
    if not candidates:
        return []

    candidates.sort(key=lambda x: x[0])
    zones = []
    current_cluster = [candidates[0]]

    for price, bar_idx in candidates[1:]:
        if abs(price - current_cluster[-1][0]) <= tolerance:
            current_cluster.append((price, bar_idx))
        else:
            if len(current_cluster) >= 2:
                avg_price = float(np.mean([p for p, _ in current_cluster]))
                zones.append({
                    "price": avg_price,
                    "type": zone_type,
                    "touches": len(current_cluster),
                    "bars": [b for _, b in current_cluster],
                })
            current_cluster = [(price, bar_idx)]

    # Last cluster
    if len(current_cluster) >= 2:
        avg_price = float(np.mean([p for p, _ in current_cluster]))
        zones.append({
            "price": avg_price,
            "type": zone_type,
            "touches": len(current_cluster),
            "bars": [b for _, b in current_cluster],
        })

    return zones


# ─── 5M ENTRY SIGNAL GENERATION ─────────────────────────────────────────────

def generate_5m_entries(
    m5_df: pd.DataFrame,
    current_idx: int,
    direction_15m: str,
    atr_15m: float,
    lookback_bars: int = 120,
) -> List[MTF5Entry]:
    """Generate LIMIT entry signals from 5M analysis.

    This is the CORE function: it finds where the 5M market is likely
    to bounce and generates LIMIT entries at those wick extremes.

    The logic:
    1. Detect S/R zones from 5M wick clusters
    2. For LONG: find support zones below current price
    3. For SHORT: find resistance zones above current price
    4. Place LIMIT at the zone (wick extreme)
    5. SL beyond the zone (beyond the deepest wick)
    6. TP at the next liquidity pool in the trade direction
    """
    if m5_df is None or m5_df.empty or current_idx < 0:
        return []

    # Compute 5M ATR
    hi = m5_df["high"].to_numpy()
    lo = m5_df["low"].to_numpy()
    ranges = hi - lo
    ranges = np.maximum(ranges, 1e-10)
    atr_5m = float(np.mean(ranges[max(0, current_idx-20):current_idx+1]))

    # Detect zones
    zones = detect_5m_zones(m5_df, current_idx, atr_5m, lookback_bars)

    # Detect liquidity zones
    liquidity = detect_5m_liquidity_zones(m5_df, current_idx, atr_5m, lookback_bars)

    current_price = float(m5_df["close"].iloc[current_idx])

    entries = []

    if direction_15m == "LONG":
        # For LONG: find support zones below current price
        support_zones = [z for z in zones if z.zone_type == "SUPPORT" and z.price < current_price]

        for zone in support_zones[:3]:  # top 3 zones
            # Entry at the zone (wick extreme)
            entry_price = zone.price

            # SL below the zone (beyond the wicks)
            sl = zone.zone_bot - 0.15 * atr_5m

            # TP: next resistance zone or 2x risk
            tp = _find_next_target(current_price, "LONG", zones, liquidity, atr_5m)

            rr = abs(tp - entry_price) / max(abs(entry_price - sl), 1e-9)

            if rr >= 1.5:  # minimum RR for entry
                quality = min(1.0, zone.strength / 5.0)  # more touches = higher quality
                entries.append(MTF5Entry(
                    price=entry_price,
                    direction="LONG",
                    sl=sl,
                    tp=tp,
                    rr=rr,
                    zone=zone,
                    quality=quality,
                    description=f"LIMIT at support zone {entry_price:.1f} ({zone.strength} touches), SL {sl:.1f}, TP {tp:.1f}, RR {rr:.1f}",
                ))

    elif direction_15m == "SHORT":
        # For SHORT: find resistance zones above current price
        resistance_zones = [z for z in zones if z.zone_type == "RESISTANCE" and z.price > current_price]

        for zone in resistance_zones[:3]:  # top 3 zones
            entry_price = zone.price

            # SL above the zone
            sl = zone.zone_top + 0.15 * atr_5m

            # TP: next support zone or 2x risk
            tp = _find_next_target(current_price, "SHORT", zones, liquidity, atr_5m)

            rr = abs(tp - entry_price) / max(abs(entry_price - sl), 1e-9)

            if rr >= 1.5:
                quality = min(1.0, zone.strength / 5.0)
                entries.append(MTF5Entry(
                    price=entry_price,
                    direction="SHORT",
                    sl=sl,
                    tp=tp,
                    rr=rr,
                    zone=zone,
                    quality=quality,
                    description=f"LIMIT at resistance zone {entry_price:.1f} ({zone.strength} touches), SL {sl:.1f}, TP {tp:.1f}, RR {rr:.1f}",
                ))

    # Sort by quality (best first)
    entries.sort(key=lambda e: e.quality * e.rr, reverse=True)

    return entries


def _find_next_target(
    current_price: float,
    direction: str,
    zones: list,
    liquidity: list,
    atr: float,
) -> float:
    """Find the next target in the trade direction.

    Priority:
    1. Next liquidity zone (EQH/EQL cluster) in the direction
    2. Next S/R zone in the direction
    3. 2x risk fallback
    """
    if direction == "LONG":
        # Target: next resistance zone or liquidity above
        candidates = []

        # Resistance zones above
        for z in zones:
            if z.zone_type == "RESISTANCE" and z.price > current_price:
                candidates.append(z.price)

        # Liquidity zones above
        for lz in liquidity:
            if lz["type"] == "EQH" and lz["price"] > current_price:
                candidates.append(lz["price"])

        if candidates:
            return min(candidates)  # nearest target

        # Fallback: 2x ATR above
        return current_price + 2.0 * atr

    else:
        # Target: next support zone or liquidity below
        candidates = []

        for z in zones:
            if z.zone_type == "SUPPORT" and z.price < current_price:
                candidates.append(z.price)

        for lz in liquidity:
            if lz["type"] == "EQL" and lz["price"] < current_price:
                candidates.append(lz["price"])

        if candidates:
            return max(candidates)  # nearest target

        return current_price - 2.0 * atr


# ─── INTEGRATION WITH 15M SIGNAL ────────────────────────────────────────────

def refine_entry_with_5m(
    m5_df: pd.DataFrame,
    current_5m_idx: int,
    direction_15m: str,
    entry_price_15m: float,
    sl_15m: float,
    tp_15m: float,
    atr_15m: float,
) -> dict:
    """Refine a 15M signal entry using 5M analysis.

    Takes the 15M signal and looks at the 5M chart to find a BETTER
    entry point — a LIMIT at a wick extreme instead of a MARKET at close.

    Returns a dict with refined entry/sl/tp/rr, or the original values
    if no better 5M entry is found.
    """
    entries = generate_5m_entries(m5_df, current_5m_idx, direction_15m, atr_15m)

    if not entries:
        # No 5M entry found — keep original
        return {
            "entry": entry_price_15m,
            "sl": sl_15m,
            "tp": tp_15m,
            "rr": abs(tp_15m - entry_price_15m) / max(abs(entry_price_15m - sl_15m), 1e-9),
            "source": "15M_ORIGINAL",
            "description": "No 5M zone found, using 15M entry",
        }

    # Find the best 5M entry that's near the 15M entry
    best = None
    best_distance = float("inf")

    for e in entries:
        # The 5M entry should be within 1.5 ATR of the 15M entry
        distance = abs(e.price - entry_price_15m)
        if distance < 1.5 * atr_15m and distance < best_distance:
            best = e
            best_distance = distance

    if best is None:
        # No 5M entry near the 15M entry — keep original
        return {
            "entry": entry_price_15m,
            "sl": sl_15m,
            "tp": tp_15m,
            "rr": abs(tp_15m - entry_price_15m) / max(abs(entry_price_15m - sl_15m), 1e-9),
            "source": "15M_ORIGINAL",
            "description": "5M zones too far from 15M entry",
        }

    # Use the 5M entry
    return {
        "entry": best.price,
        "sl": best.sl,
        "tp": best.tp,
        "rr": best.rr,
        "source": "5M_WICK_ZONE",
        "description": best.description,
        "zone_strength": best.zone.strength,
    }


# ─── 5M FULL STRUCTURE STACK (anti-cosmetic audit, Sep 26) ──────────────────

def attach_mtf5_structure(df: pd.DataFrame, m5_df: pd.DataFrame) -> pd.DataFrame:
    """Run 5M's OWN BOS/MSS + liquidity-sweep stack per 15M bar (no lookahead).

    The Liquidity Sweep slide's nested-circle diagram: the LTF plays out its
    own complete structure — its own swing sequence, its own BOS, its own
    equal-highs liquidity — WHILE price approaches the HTF zone. The LTF
    sweep-and-reversal is part of the decision, not a post-decision fill
    refinement. This read gives 5M a vote in the decision layer (confluence,
    eligibility) instead of only anchoring fill prices.

    Semantics (mirrors perception._add_structural_breaks on the 5M frame,
    capped to a 5M-relative lookback):
      m5_bos_bull / m5_bos_bear   body-close beyond prior 5M swing level
      m5_mss                      +1 bullish shift, -1 bearish shift
      m5_ssl_sweep / m5_bsl_sweep stop-run through a prior 5M swing with a
                                  reclaim close inside the same 5M bar set
                                  (sweep+reclaim, the course's reversal tell)
      m5_liq_sweep_score          continuous 0-1: freshest sweep evidence
      m5_stack_events             human-readable census string

    Strictly past-only: each 15M bar reads 5M bars with timestamp <= its own
    close (same discipline as add_mtf5_zones).
    """
    empty = dict(m5_bos_bull=False, m5_bos_bear=False, m5_mss=0,
                 m5_ssl_sweep=False, m5_bsl_sweep=False,
                 m5_liq_sweep_score=0.0, m5_stack_events="")
    if df is None or m5_df is None or m5_df.empty:
        for k, v in empty.items():
            df[k] = v
        return df
    try:
        n15 = len(df)
        out = {k: ([v] * n15 if not isinstance(v, str) else [""] * n15)
               for k, v in empty.items()}

        if "datetime" not in m5_df.columns and m5_df.index.name == "datetime":
            m5_df = m5_df.reset_index()
        # Day caches can arrive newest-first (sep18 5m does) — the join below
        # needs an ascending time axis to pick the LAST 5M bar <= the 15M bar.
        m5_df = m5_df.sort_values("datetime").reset_index(drop=True)
        m5_hi = m5_df["high"].to_numpy(float)
        m5_lo = m5_df["low"].to_numpy(float)
        m5_cl = m5_df["close"].to_numpy(float)
        m5_times = pd.to_datetime(m5_df["datetime"], utc=True)
        df_times = pd.to_datetime(df["datetime"], utc=True)

        m5_rng = np.maximum(m5_hi - m5_lo, 1e-10)
        m5_atr = pd.Series(m5_rng).rolling(14, min_periods=5).mean().fillna(1.0).to_numpy()

        lb = 12          # 5M-relative structure lookback (one 15M bar = 3x5M)
        break_tol = 0.05  # body-close break tolerance in ATR fractions
        n5 = len(m5_df)

        for i in range(n15):
            t = df_times.iloc[i]
            m5_mask = m5_times <= t
            if not m5_mask.any():
                continue
            j = int(np.where(m5_mask)[0][-1])
            if j < 10:
                continue
            a = float(m5_atr[j]) if np.isfinite(m5_atr[j]) and m5_atr[j] > 0 else 1.0
            s = max(0, j - lb)
            hi_w = m5_hi[s:j + 1]
            lo_w = m5_lo[s:j + 1]
            cl_w = m5_cl[s:j + 1]

            # Prior 5M swing levels (confirmed pivots inside the window)
            sw_hi, sw_lo = [], []
            for k in range(1, len(hi_w) - 1):
                if hi_w[k] > hi_w[k - 1] and hi_w[k] > hi_w[k + 1]:
                    sw_hi.append(hi_w[k])
                if lo_w[k] < lo_w[k - 1] and lo_w[k] < lo_w[k + 1]:
                    sw_lo.append(lo_w[k])

            ev = []
            liq = 0.0
            bos_bull = bos_bear = False
            mss = 0
            ssl = bsl = False

            # BOS: body close beyond the most recent confirmed opposite swing
            prior_sh = max(sw_hi) if sw_hi else None
            prior_sl = min(sw_lo) if sw_lo else None
            if prior_sh is not None and cl_w[-1] > prior_sh + break_tol * a:
                bos_bull = True
                ev.append("M5_BOS_BULL@%.2f" % prior_sh)
                liq = max(liq, 0.35)
            if prior_sl is not None and cl_w[-1] < prior_sl - break_tol * a:
                bos_bear = True
                ev.append("M5_BOS_BEAR@%.2f" % prior_sl)
                liq = max(liq, 0.35)

            # MSS: the last bar's BOS is opposite to a BOS earlier in the
            # same window = structure shift at 5M scale.
            bull_bos_in_win = (prior_sh is not None
                               and bool(np.any(cl_w > prior_sh + break_tol * a)))
            bear_bos_in_win = (prior_sl is not None
                               and bool(np.any(cl_w < prior_sl - break_tol * a)))
            if bos_bull and bear_bos_in_win:
                mss = 1
                ev.append("M5_MSS_BULL")
                liq = max(liq, 0.55)
            elif bos_bear and bull_bos_in_win:
                mss = -1
                ev.append("M5_MSS_BEAR")
                liq = max(liq, 0.55)

            # Sweep+reclaim: a 5M bar wicks through a prior confirmed swing
            # and closes back beyond it on the SAME bar (the course's LTF
            # reversal tell — stop-run that failed).
            if prior_sl is not None:
                for k in range(len(lo_w)):
                    if lo_w[k] < prior_sl - 0.05 * a and cl_w[k] > prior_sl:
                        ssl = True
                        liq = max(liq, 0.8)
                        ev.append("M5_SSL_SWEEP_RECLAIM@%.2f" % prior_sl)
                        break
            if prior_sh is not None:
                for k in range(len(hi_w)):
                    if hi_w[k] > prior_sh + 0.05 * a and cl_w[k] < prior_sh:
                        bsl = True
                        liq = max(liq, 0.8)
                        ev.append("M5_BSL_SWEEP_RECLAIM@%.2f" % prior_sh)
                        break

            out["m5_bos_bull"][i] = bos_bull
            out["m5_bos_bear"][i] = bos_bear
            out["m5_mss"][i] = mss
            out["m5_ssl_sweep"][i] = ssl
            out["m5_bsl_sweep"][i] = bsl
            out["m5_liq_sweep_score"][i] = round(float(np.clip(liq, 0.0, 1.0)), 3)
            out["m5_stack_events"][i] = "|".join(ev[-4:])

        for k, v in out.items():
            df[k] = v
        return df
    except Exception:
        for k, v in empty.items():
            df[k] = v
        return df
