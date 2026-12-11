"""
liquidity.py — Liquidity Engine.

Measures the presence of trapped orders, liquidity sweeps, and reclaim behavior.

Liquidity concepts:
  1. Buy-side liquidity (BSL): rests above swing highs / equal highs (stop hunts)
  2. Sell-side liquidity (SSL): rests below swing lows / equal lows (stop hunts)
  3. PDH/PDL sweeps: prior day extremes are common liquidity targets
  4. Session H/L sweeps: intraday liquidity clusters
  5. Sweep + Reclaim: the MOST important pattern (price sweeps a level and snaps back)
  6. Trap behavior: breakout that fails within 3 bars → trapped countertrend traders

Returns continuous 0-1 scores (no binary gates).
"""

import numpy as np
import pandas as pd

from .config import LIQUIDITY as CFG
from . import utils as U


class LiquidityEngine:
    """
    Detects liquidity events and scores their quality.

    The sweep+reclaim pattern is the highest-conviction signal:
      - Price breaks below a key level (sweeping SSL)
      - Then reclaims it within N bars
      - This traps sellers and signals potential upside

    Similarly for buy-side sweeps.
    """

    def score_bar(self, df: pd.DataFrame, i: int) -> dict:
        """
        Score liquidity behavior at bar i.
        Returns dict with:
          liq_long:  evidence for LONG (sell-side swept, bulls reclaimed)
          liq_short: evidence for SHORT (buy-side swept, bears reclaimed)
          sweep_type: description of what was swept
          sweep_reclaim: True if sweep + reclaim pattern detected
        """
        if i < CFG["sweep_lookback_bars"] + 1:
            return self._neutral()

        def g(col, default=0.0):
            return U.safe_get(df, col, i, default)

        atr = g("atr", 1.0)
        if atr <= 0:
            atr = 1.0

        close  = float(df["close"].iloc[i])
        high_  = float(df["high"].iloc[i])
        low_   = float(df["low"].iloc[i])
        open_  = float(df["open"].iloc[i])

        lb = CFG["sweep_lookback_bars"]
        window = df.iloc[max(0, i - lb): i]

        # ── Find key levels that could be swept ──────────────────────────────
        levels = self._gather_levels(df, i, window, atr)

        # ── Detect sweeps and reclaims ────────────────────────────────────────
        liq_long_score  = 0.0
        liq_short_score = 0.0
        sweep_type      = "NONE"
        sweep_reclaim   = False
        events          = []

        # ITER_08 fix: track the highest-quality sweep per side so the label
        # reflects the most significant event, not merely the last one in loop
        # order.  Scores already used max(); now the label follows the score.
        _best_ssl_quality = 0.0   # best reclaim_score seen for a SSL sweep
        _best_bsl_quality = 0.0   # best reclaim_score seen for a BSL sweep

        for level_name, level_price, level_type in levels:
            if level_price is None or pd.isna(level_price):
                continue

            wick_above = high_ - level_price
            wick_below = level_price - low_

            min_wick = CFG["sweep_wick_atr_min"] * atr

            # SSL sweep (price dipped below level and closed back above)
            if level_type == "SSL":
                if (low_ < level_price) and (close > level_price) and (wick_below > min_wick):
                    quality = min(1.0, wick_below / (atr * 2.0))
                    # Reclaim within same bar = immediate snap-back
                    reclaim_score = quality * (1.2 if (close - open_) > 0 else 0.8)
                    liq_long_score = max(liq_long_score, reclaim_score)
                    sweep_reclaim = True
                    events.append(f"SSL_SWEEP_{level_name}:{quality:.2f}")
                    # Preserve label of the highest-quality SSL sweep, not the last
                    if reclaim_score > _best_ssl_quality:
                        _best_ssl_quality = reclaim_score
                        sweep_type = f"SSL_{level_name}"

                # Price approaching SSL (not yet swept — potential setup)
                elif (level_price - low_) < atr * 0.5 and not (low_ < level_price):
                    proximity = 1.0 - (level_price - low_) / (atr * 0.5)
                    liq_long_score = max(liq_long_score, proximity * 0.4)

            # BSL sweep (price pushed above level and closed back below)
            elif level_type == "BSL":
                if (high_ > level_price) and (close < level_price) and (wick_above > min_wick):
                    quality = min(1.0, wick_above / (atr * 2.0))
                    reclaim_score = quality * (1.2 if (open_ - close) > 0 else 0.8)
                    liq_short_score = max(liq_short_score, reclaim_score)
                    sweep_reclaim = True
                    events.append(f"BSL_SWEEP_{level_name}:{quality:.2f}")
                    # Preserve label of the highest-quality BSL sweep, not the last
                    if reclaim_score > _best_bsl_quality:
                        _best_bsl_quality = reclaim_score
                        sweep_type = f"BSL_{level_name}"

                elif (high_ - level_price) < atr * 0.5 and not (high_ > level_price):
                    proximity = 1.0 - (level_price - high_) / (atr * 0.5)
                    liq_short_score = max(liq_short_score, proximity * 0.4)

        # ── Check reclaim persistence (multi-bar) ─────────────────────────────
        # Look for sweeps in prior N bars (delayed reclaim)
        reclaim_bars = CFG["sweep_reclaim_bars"]
        for back in range(1, reclaim_bars + 1):
            idx = i - back
            if idx < 0:
                break
            prior_liq_l = U.safe_get(df, "liq_grab_bull", idx, 0.0)
            prior_liq_s = U.safe_get(df, "liq_grab_bear", idx, 0.0)
            if prior_liq_l:
                # Prior bar had SSL sweep — does current bar confirm with bullish close?
                conf = float((close - open_) > 0) * (1.0 - back * 0.2)
                liq_long_score = max(liq_long_score, conf * 0.7)
                events.append(f"DELAYED_SSL_RECLAIM(back={back})")
            if prior_liq_s:
                conf = float((open_ - close) > 0) * (1.0 - back * 0.2)
                liq_short_score = max(liq_short_score, conf * 0.7)
                events.append(f"DELAYED_BSL_RECLAIM(back={back})")

        # ── Trap detection (false breakout) ───────────────────────────────────
        trap_long, trap_short = self._detect_trap(df, i, atr)
        liq_long_score  = max(liq_long_score,  trap_long  * 0.6)
        liq_short_score = max(liq_short_score, trap_short * 0.6)
        if trap_long  > 0.5: events.append("BULL_TRAP_FADE")
        if trap_short > 0.5: events.append("BEAR_TRAP_FADE")

        # ── Context boost for liq grabs already in df ─────────────────────────
        liq_bull_col = U.safe_get(df, "liq_grab_bull", i, 0.0)
        liq_bear_col = U.safe_get(df, "liq_grab_bear", i, 0.0)
        if liq_bull_col:
            liq_long_score  = max(liq_long_score,  0.75)
        if liq_bear_col:
            liq_short_score = max(liq_short_score, 0.75)

        liq_long_score  = float(np.clip(liq_long_score,  0.0, 1.0))
        liq_short_score = float(np.clip(liq_short_score, 0.0, 1.0))

        return dict(
            liq_long       = liq_long_score,
            liq_short      = liq_short_score,
            sweep_type     = sweep_type,
            sweep_reclaim  = sweep_reclaim,
            events         = events,
        )

    def approach_sweep_score(self, df: pd.DataFrame, i: int, atr: float,
                             side: str = "LONG",
                             zone_price: float = None,
                             window_atr_mult: float = None) -> dict:
        """CHOCH CONFLUENCE SIGNAL 2 (course upgrade, Sep 26): pre-zone
        liquidity sweep in the APPROACH WINDOW before the HTF zone tap.

        The course's mechanical insight: the market needs liquidity for
        momentum — if none is swept before price reaches the key zone, the
        newly-formed ChoCH zone itself becomes the liquidity and gets swept
        through next (Scenario 6 vs 7 in the scenario reference).

        Existing sweep detection (score_bar above) grades the sweep AT the
        reversal candle; this read extends the same logic BACKWARD into the
        approach window: a genuine EQH/EQL cluster or swing-liquidity sweep
        occurring within `window_atr_mult * ATR` of price BEFORE the zone
        tap — window length in ATR, never fixed bars or fixed dollars.

        side="LONG"  : a DOWN-leg approaching a demand zone — looks for the
                       sell-side (SSL) pool swept on the way in.
        side="SHORT" : an UP-leg approaching a supply zone — buy-side (BSL).

        Returns dict(
            score      0-1 sweep evidence in the approach window
            events     human-readable event list (for census/reasons)
            window_bars resolved window length (ATR-scaled, auditable)
        ) — CONTINUOUS, never a gate; absent sweep = lower confidence, not
        a block (Scenario 7: 'smaller size or skip', priced not forbidden).
        """
        out = dict(score=0.0, events=[], window_bars=0, trendline=None)
        if df is None or i < 4 or atr <= 0:
            return out
        try:
            if window_atr_mult is None:
                from .config import CHOCH_APPROACH_WINDOW_ATR as _W
                window_atr_mult = _W
            from .config import LIQUIDITY as _LCFG
            hi = df["high"].to_numpy(float)
            lo = df["low"].to_numpy(float)
            cl = df["close"].to_numpy(float)
            op = df["open"].to_numpy(float)

            # ATR-scaled window: bars ≈ N*ATR worth of travel, bounded so a
            # huge ATR hour doesn't swallow the whole session.
            est = int(np.clip(round(window_atr_mult * 2.0), 4, 40))
            wstart = max(0, i - est)
            out["window_bars"] = i - wstart
            min_wick = float(_LCFG.get("sweep_wick_atr_min", 0.2)) * atr

            # The liquidity pools price swept on the way in: prior swing
            # highs/lows + EQH/EQL levels inside the window (same sources
            # _gather_levels uses, projected into the approach window).
            if "swing_high_level" in df.columns and "swing_low_level" in df.columns:
                sh = df["swing_high_level"].iloc[wstart:i].dropna()
                sl = df["swing_low_level"].iloc[wstart:i].dropna()
            else:
                sh = sl = None

            events = []
            best = 0.0
            # Diagonal-liquidity detector (anti-cosmetic audit, Sep 26): the
            # second pool kind from the Liquidity Sweep slide — a trendline
            # across same-direction swing points swept like a horizontal pool.
            from .trendline_liquidity import trendline_liquidity as _tl_det

            if side == "LONG":
                # sweep target zone: the demand zone being approached (below)
                zpx = float(zone_price) if zone_price is not None else float(lo[i])
                # 1) EQH/EQL pool taken inside the window
                if "liq_grab_bull" in df.columns:
                    grabs = df["liq_grab_bull"].iloc[wstart:i]
                    n_grab = int((grabs > 0).sum())
                    if n_grab:
                        recency = 1.0 - 0.5 * (float(i - int(np.flatnonzero(
                            (grabs > 0).to_numpy())[-1]) + wstart) - wstart) / max(1, i - wstart)
                        best = max(best, np.clip(0.55 + 0.15 * n_grab, 0.0, 0.9) * recency)
                        events.append(f"APPROACH_SSL_GRAB n={n_grab}")
                # 2) prior swing-low wick sweep inside the window
                if sl is not None and not sl.empty:
                    for lv in np.unique(np.round(sl.to_numpy(float), 2))[-6:]:
                        for k in range(wstart, i):
                            if lo[k] < lv - 0.05 * atr and cl[k] > lv and (lv - lo[k]) > min_wick:
                                q = min(1.0, (lv - lo[k]) / (2.0 * atr))
                                recency = (k - wstart + 1) / max(1, i - wstart)
                                best = max(best, q * (0.6 + 0.4 * recency))
                                events.append(f"APPROACH_SSL_SWEEP@{lv:.2f} q={q:.2f}")
                # 3) equal-lows cluster (static liquidity) inside the window
                if "eql_pool" in df.columns and bool(df["eql_pool"].iloc[wstart:i].any()):
                    best = max(best, 0.5)
                    events.append("APPROACH_EQL_POOL")
                # 4) DIAGONAL pool: body-close break of the rising swing-low
                # trendline = sell-side sweep, graded like the pools above.
                _tl = _tl_det(df, i, atr, side="LONG")
                out["trendline"] = _tl
                if _tl.get("score", 0.0) > 0:
                    best = max(best, float(_tl["score"]))
                    events.extend(_tl.get("events", []))
            else:
                zpx = float(zone_price) if zone_price is not None else float(hi[i])
                if "liq_grab_bear" in df.columns:
                    grabs = df["liq_grab_bear"].iloc[wstart:i]
                    n_grab = int((grabs > 0).sum())
                    if n_grab:
                        recency = 1.0 - 0.5 * (float(i - int(np.flatnonzero(
                            (grabs > 0).to_numpy())[-1]) + wstart) - wstart) / max(1, i - wstart)
                        best = max(best, np.clip(0.55 + 0.15 * n_grab, 0.0, 0.9) * recency)
                        events.append(f"APPROACH_BSL_GRAB n={n_grab}")
                if sh is not None and not sh.empty:
                    for lv in np.unique(np.round(sh.to_numpy(float), 2))[-6:]:
                        for k in range(wstart, i):
                            if hi[k] > lv + 0.05 * atr and cl[k] < lv and (hi[k] - lv) > min_wick:
                                q = min(1.0, (hi[k] - lv) / (2.0 * atr))
                                recency = (k - wstart + 1) / max(1, i - wstart)
                                best = max(best, q * (0.6 + 0.4 * recency))
                                events.append(f"APPROACH_BSL_SWEEP@{lv:.2f} q={q:.2f}")
                if "eqh_pool" in df.columns and bool(df["eqh_pool"].iloc[wstart:i].any()):
                    best = max(best, 0.5)
                    events.append("APPROACH_EQH_POOL")
                # 4) DIAGONAL pool: body-close break of the falling swing-high
                # trendline = buy-side sweep, graded like the pools above.
                _tl = _tl_det(df, i, atr, side="SHORT")
                out["trendline"] = _tl
                if _tl.get("score", 0.0) > 0:
                    best = max(best, float(_tl["score"]))
                    events.extend(_tl.get("events", []))

            out["score"] = float(np.clip(best, 0.0, 1.0))
            out["events"] = events[:8]
            return out
        except Exception:
            return out

    def _gather_levels(self, df, i, window, atr):
        """
        Gather candidate liquidity levels from multiple sources.
        Returns list of (name, price, type) tuples.
        """
        levels = []

        # Recent swing highs (BSL) and swing lows (SSL)
        if "swing_high_level" in df.columns and "swing_low_level" in df.columns:
            sh = window["swing_high_level"].dropna()
            sl = window["swing_low_level"].dropna()

            if not sh.empty:
                # Most recent swing high
                levels.append(("SWING_HIGH", float(sh.iloc[-1]), "BSL"))
                # Highest recent swing high (cluster)
                levels.append(("RECENT_HIGH", float(sh.max()), "BSL"))
            if not sl.empty:
                levels.append(("SWING_LOW",  float(sl.iloc[-1]), "SSL"))
                levels.append(("RECENT_LOW",  float(sl.min()), "SSL"))

        # Equal highs / equal lows (liquidity clusters)
        if "eqh_pool" in df.columns and bool(df["eqh_pool"].iloc[i]):
            sh_level = U.safe_get(df, "strong_high", i)
            if sh_level and not pd.isna(sh_level):
                levels.append(("EQUAL_HIGHS", sh_level, "BSL"))

        if "eql_pool" in df.columns and bool(df["eql_pool"].iloc[i]):
            sl_level = U.safe_get(df, "strong_low", i)
            if sl_level and not pd.isna(sl_level):
                levels.append(("EQUAL_LOWS", sl_level, "SSL"))

        # Prior Day High/Low
        pdh = U.safe_get(df, "pdh", i, None)
        pdl = U.safe_get(df, "pdl", i, None)
        if pdh and not pd.isna(pdh):
            levels.append(("PDH", float(pdh), "BSL"))
        if pdl and not pd.isna(pdl):
            levels.append(("PDL", float(pdl), "SSL"))

        # Session High/Low
        sh_sess = U.safe_get(df, "session_high", i, None)
        sl_sess = U.safe_get(df, "session_low",  i, None)
        if sh_sess and not pd.isna(sh_sess):
            levels.append(("SESSION_HIGH", float(sh_sess), "BSL"))
        if sl_sess and not pd.isna(sl_sess):
            levels.append(("SESSION_LOW",  float(sl_sess), "SSL"))

        # Round numbers
        rn = U.safe_get(df, "round_number_level", i, None)
        rn_close = U.safe_get(df, "close", i, 0.0)
        if rn and not pd.isna(rn):
            if rn > float(df["close"].iloc[i]):
                levels.append(("ROUND_NUMBER", float(rn), "BSL"))
            else:
                levels.append(("ROUND_NUMBER", float(rn), "SSL"))

        # SPEC 15.1: Add zone engine levels as liquidity targets
        # Zone engine provides high-weight zones that should be considered
        # as potential sweep targets (BSL above price, SSL below price)
        try:
            from .zone_engine import ZoneEngine
            from .key_level_registry import KeyLevelRegistry
            # Try to get registry from df metadata or create minimal lookup
            if hasattr(df, '_zone_registry') and df._zone_registry is not None:
                ze = ZoneEngine(df._zone_registry)
                if ze.has_registry:
                    px = float(df["close"].iloc[i])
                    active = ze._active_levels()
                    for lv in active:
                        if lv.price > px and abs(lv.price - px) <= 2.0 * atr:
                            levels.append((f"ZONE_{lv.level_type.value}",
                                          lv.price, "BSL"))
                        elif lv.price < px and abs(lv.price - px) <= 2.0 * atr:
                            levels.append((f"ZONE_{lv.level_type.value}",
                                          lv.price, "SSL"))
        except Exception:
            pass

        return levels

    def _detect_trap(self, df, i, atr):
        """
        Trap detection: price broke a level but failed to continue.
        False breakout = trapped traders, strong reversal signal.
        Returns (bull_trap_score, bear_trap_score).
        """
        max_bars = CFG["trap_max_bars_outside"]
        min_wick = CFG["trap_min_wick_atr"] * atr

        close = float(df["close"].iloc[i])
        high_ = float(df["high"].iloc[i])
        low_  = float(df["low"].iloc[i])

        bull_trap = 0.0
        bear_trap = 0.0

        # Look back for a break that failed
        for back in range(1, min(max_bars + 2, i)):
            idx = i - back
            prior_close = float(df["close"].iloc[idx])
            prior_high  = float(df["high"].iloc[idx])
            prior_low   = float(df["low"].iloc[idx])
            current_range = float(df["close"].iloc[i - 1] if i > 0 else df["close"].iloc[0])

            # Bull trap: prior bar broke above, current closes back below → fade
            if prior_high > current_range and close < current_range:
                trap_strength = min(1.0, (prior_high - close) / (atr * 2.0))
                if trap_strength > 0.2:
                    bear_trap = max(bear_trap, trap_strength * (1.0 - back * 0.2))

            # Bear trap: prior bar broke below, current closes back above → fade
            if prior_low < current_range and close > current_range:
                trap_strength = min(1.0, (close - prior_low) / (atr * 2.0))
                if trap_strength > 0.2:
                    bull_trap = max(bull_trap, trap_strength * (1.0 - back * 0.2))

        return float(np.clip(bull_trap, 0.0, 1.0)), float(np.clip(bear_trap, 0.0, 1.0))

    def _neutral(self):
        return dict(liq_long=0.3, liq_short=0.3, sweep_type="NONE",
                    sweep_reclaim=False, events=[])
