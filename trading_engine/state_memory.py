"""
state_memory.py — ITER_34 Layer 2 State Memory (directive Task 5).

A long-lived object carried across EVERY 15M decision cycle by the live bot and
the station. Unlike the per-bar columns in df (deterministic given the data),
this object persists EXPLICIT state across cycles so the engine remembers the
zones, their proximity, the active CRT candidate lifecycle and the MSNR
narrative progression — and knows when to zoom in (5M confluence/MSS) and out
(4H bias) as the market progresses.

State carried:
  * htf_bias        — Layer 1: current 4H SMC directional bias (open/close),
                      cached per 4H candle; in_discount / in_premium relative
                      to the 4H open. Layer 2 only surfaces long setups while
                      in_discount on a bull bias (and short setups while in
                      premium on a bear bias) — the steering input for hunting.
  * candidates      — active CRT candidates (sweep taken → hunt → filled /
                      invalidated). Each carries its structural zone geometry:
                      sweep extreme (SL anchor), entry level (LIMIT trigger),
                      range boundaries, opposite boundary (TP), confluence
                      type, structural R:R and lifecycle age.
  * narrative       — current MSNR narrative + direction, carried forward so
                      each new signal is a CONTINUATION of the story the market
                      is telling, never a re-score of one isolated candle.
  * defect_log      — structural_defect_log (Task 5): every signal that reaches
                      output while violating a structural precondition is
                      recorded here with a state snapshot. It exists to surface
                      defects for review, not as a safety net.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

MAX_CANDIDATE_AGE = 32        # bars a candidate may stay huntable (≈8h of 15M)
CANDIDATE_MAX_ACTIVE = 4      # max concurrently tracked candidates

# Continuation discipline (ITER_34): when the engine is stopped at the same
# structural zone+direction twice within a short window, it stops re-offering
# that level — the market is telling it the level is NOT being respected, and
# trading the same losing setup every 15M is fighting the tape, not
# continuing the story. The memory progresses; it does not repeat.
STOP_MAX_SAME_ZONE = 2         # losses at the same zone before cooling down
STOP_COOLDOWN_BARS = 6         # bars to skip that zone after the 2nd stop

# Direction streak guard (ITER_34, loss-sequence forensics 08-26/27/28):
# after a WIN the next trade wins 69-75% of the time, but after a LOSS the
# next trade wins only 25-38%. The engine re-offers a direction the market
# has rejected. When a direction takes LOSS_STREAK_BLOCK losses within
# STREAK_WINDOW_BARS, the RANGE_FILL baseline stops re-offering that
# direction for STREAK_COOLDOWN_BARS (a TIME-BOUNDED block — the guard must
# not deadlock: a direction blocked until it wins can never win, so it would
# stay blocked forever. After the cooldown the direction may retry; a fresh
# structural CRT event also overrides it). This is continuation discipline
# (don't fight the tape), not setup filtering.
LOSS_STREAK_BLOCK = 3        # losses in the window before blocking
STREAK_WINDOW_BARS = 8        # window over which the losses are counted
STREAK_COOLDOWN_BARS = 6      # bars the direction stays blocked


_PENDING_FILL_WINDOW = 8    # a resting order that has not filled within
# 2 hours is not a position: the staged-limit lifecycle retires it there.
# The book MUST use the same window or an unfilled 02:45 short vetoes the
# 04:45 reversal long (Oct 23) -- the phantom-position defect.
_BOOK_MAX_SCAN_BARS = 400   # bounded tape scan; a position older
# than this many bars is not one we can still advise on


class MarketMemory:
    """Persistent market memory across 15M decision cycles."""

    def __init__(self):
        self.htf_bias = {
            "direction": None,       # "LONG" | "SHORT" | None
            "open": None, "close": None,
            "in_discount": False,
            "in_premium": False,
            "since_bar": -1,
        }
        self.candidates = []         # active CRT candidates, newest last
        # APA candidates are independent continuation hypotheses.  They carry
        # their own POI/invalidation lifecycle and never masquerade as CRT.
        self.apa_candidates = []
        self.narrative = "NEUTRAL"
        self.narr_dir = 0.0
        self.bar = -1
        self.defect_log = []
        self._bias_key = None        # (open, close) of the 4H candle in force
        # continuation discipline: recent stop-outs by (rounded entry level,
        # direction) so the engine does not re-offer a zone the market is
        # rejecting. Entries: {bar, direction, entry_level}
        self._recent_stops = []
        # direction streak: {direction: [{bar, win}]} fed by the caller after
        # every filled trade (record_outcome). Powers the TIME-BOUNDED
        # losing-streak guard that stops re-offering a direction the market
        # keeps rejecting, and self-heals after the cooldown (no deadlock).
        self._dir_outcomes = {"LONG": [], "SHORT": []}
        self._dir_blocked_until = {"LONG": -10**9, "SHORT": -10**9}
        # Re-entry engine: tracks directional campaigns for continuation entries
        self._reentry_engine = None
        # Fired event IDs — prevents re-firing the same CRT event even after
        # the candidate gets expired/invalidated by _expire_candidates.
        self._fired_events = set()
        # Campaign tracking: prevents same-entry re-fires for baseline trades.
        # Key = (direction, rounded_entry), Value = {bar, count, last_bar}
        self._campaign_entries = {}
        # Churn guard: every shipped entry (any direction) recorded here so a
        # new entry within 0.5 ATR / 4 bars of a prior one (regardless of
        # direction) is refused — stops the Dec 3 22:30/23:15 opposite-
        # direction churn at ~3733.
        self._all_fires = []
        # A/V sweep zone tracking: separate from baseline zone-hot.
        # A/V sweep uses different entry logic (sweep + retest) so it should
        # not be blocked by baseline stops at the same zone.
        # Key = (direction, rounded_entry), Value = {bar, outcome}
        self._av_zone_history = {}
        # A/V zone lifecycle (Sep 23): a shipped A/V trade OPENS a
        # one-trade-per-zone campaign; it CLOSES on the trade's resolved
        # outcome (record_av_outcome). While open, a same-direction
        # candidate whose entry falls inside the same zone is the SAME
        # campaign — not a fresh setup (Sep 18 10:00-10:45: five LONGs
        # into the 4376-4378 supply zone, four stops, -33 PnL).
        self._av_zone_campaigns = []
        # GENERALIZED zone campaign (Oct 2, user directive "zone-campaign
        # re-arm" for CRT/APA/RANGE): the A/V one-trade-per-zone lifecycle
        # above is the template — a shipped trade OPENS a campaign for its
        # entry->stop span; while it is unresolved a same-direction
        # re-offer inside that span is the SAME thesis fired twice, not a
        # fresh setup (Sep 30 20:45-21:45: THREE SHORTs into the same
        # 4156-4157 supply shelf after a 3-hour dead base, -11.42).
        # Kept in a SEPARATE store so A/V behavior is untouched (the A/V
        # history carries its own SL-hot rule and pyramid exemptions).
        self._zone_campaigns = []
        # ── GLOBAL POSITION BOOK (v45 STEP 1) ─────────────────────────────
        # Every lifecycle above is scoped to a PRICE BAND, so a position at
        # 4156 never knew a position at 4157 existed. The v44 corpus audit
        # (concurrency_probe.py C1) found 32 bars where the bot held a LONG
        # AND a SHORT on XAU/USD simultaneously, and sep29's six late shorts
        # (-46.53) were ALL opened while the 07:00 long was still open and
        # winning. This is the missing global "what am I actually holding".
        # Resolution is by TAPE, not by a relayed outcome message, so
        # backtest and live read identically (same walk as
        # zone_campaign_block above).
        self._open_position = None
        # STAGED-SIGNAL LEDGER: every LIMIT recommendation is registered at
        # signal time. While it remains unfilled, the tape may make the thesis
        # obsolete before price returns to the planned level. Memory tracks
        # that validity lifecycle; it does not submit or cancel venue orders.
        # A later candidate at a meaningfully better same-direction entry is
        # blocked by campaign dedup unless the stale thesis is retired. A
        # missed favor-run or confirmed post-stage structure break retires
        # the recommendation so a fresh setup can be evaluated independently.
        # Recommendation validity/deduplication only; no venue order action.
        self._staged_limits = {}
        # The live selector uses a fixed-size rolling DataFrame, so its latest
        # positional index repeats on every 15M cycle. Keep the actual closed
        # candle timestamp as the stable sequence boundary for staged orders.
        self.last_bar_time = None
        self.last_open = 0.0
        self.last_atr = 0.0

    # ── per-cycle advance ─────────────────────────────────────────────────────
    def advance(self, df: pd.DataFrame, i: int) -> "MarketMemory":
        """Advance memory to bar i (no lookahead: only bars <= i are read)."""
        self.bar = int(i)
        # Session date stamp (causal): lets date-scoped consumers (e.g. the
        # untraded-session charter of the coverage path) distinguish this
        # session's campaign fires from hydrated prior-session records.
        try:
            self.session_date = str(df["datetime"].iloc[int(i)])[:10]
        except Exception:
            self.session_date = getattr(self, "session_date", None)
        # Staged-limit sweeper input: latest CLOSED bar's close AND extremes
        # (favor-run is judged by what the market actually REACHED, wick
        # included — a wick past the TP means the filled trade's target is
        # already gone even if the close came back).
        try:
            if 0 <= int(i) < len(df):
                self.last_open = float(df["open"].iloc[int(i)])
                self.last_close = float(df["close"].iloc[int(i)])
                self.last_high = float(df["high"].iloc[int(i)])
                self.last_low = float(df["low"].iloc[int(i)])
                _atr_start = max(0, int(i) - 13)
                _atr_slice = df.iloc[_atr_start:int(i) + 1]
                _atr_h = pd.to_numeric(_atr_slice["high"], errors="coerce")
                _atr_l = pd.to_numeric(_atr_slice["low"], errors="coerce")
                _atr_c = pd.to_numeric(_atr_slice["close"], errors="coerce")
                _atr_pc = _atr_c.shift(1)
                _atr_tr = pd.concat((_atr_h - _atr_l,
                                     (_atr_h - _atr_pc).abs(),
                                     (_atr_l - _atr_pc).abs()), axis=1).max(axis=1)
                _atr_value = (float(_atr_tr.dropna().mean())
                              if _atr_tr.notna().any() else 0.0)
                self.last_atr = _atr_value if np.isfinite(_atr_value) else 0.0
                _now = None
                _times = None
                if "datetime" in df.columns:
                    _times = pd.to_datetime(df["datetime"], utc=True,
                                            errors="coerce")
                    _now = _times.iloc[int(i)]
                    if pd.isna(_now):
                        _now = None
                self.last_bar_time = _now.isoformat() if _now is not None else None

                # Fold every newly closed candle into each resting stage's
                # since-stage extreme window. This is timestamp-based because
                # live_bot trims to a fixed 288-bar rolling frame: its newest
                # positional index is 287 on every cycle. The interval scan
                # also catches up bars missed during a delayed scheduler tick.
                for _st in self._staged_limits.values():
                    _new_bars = None
                    _seen_text = _st.get("last_seen_time") or _st.get("bar_time")
                    if _now is not None and _times is not None and _seen_text:
                        _seen = pd.to_datetime(_seen_text, utc=True, errors="coerce")
                        if not pd.isna(_seen) and _now > _seen:
                            _mask = (_times > _seen) & (_times <= _now)
                            _new_bars = df.loc[_mask]
                    if _new_bars is not None and len(_new_bars):
                        _st["age_bars"] = int(_st.get("age_bars", 0))
                        for _idx, _row in _new_bars.iterrows():
                            _st["age_bars"] += 1
                            if self._advance_staged_structure(
                                    _st, _row, int(_st["age_bars"])):
                                self._close_invalidated_av_stage_campaign(_st)
                        _h = float(_new_bars["high"].astype(float).max())
                        _l = float(_new_bars["low"].astype(float).min())
                        _st["last_seen_time"] = _now.isoformat()
                    else:
                        _last_seen_bar = int(_st.get("last_seen_bar",
                                                      _st.get("bar", int(i))))
                        _step = max(0, int(i) - _last_seen_bar)
                        # No timestamp (or a timestamp outside the rolling
                        # frame): retain fixed-frame/index behavior as fallback.
                        if _step:
                            _st["age_bars"] = int(_st.get("age_bars", 0))
                            _rows = df.iloc[max(0, _last_seen_bar + 1):int(i) + 1]
                            if len(_rows) == _step:
                                for _idx, _row in _rows.iterrows():
                                    _st["age_bars"] += 1
                                    if self._advance_staged_structure(
                                            _st, _row, int(_st["age_bars"])):
                                        self._close_invalidated_av_stage_campaign(_st)
                            else:
                                _st["age_bars"] += _step
                            _h, _l = self.last_high, self.last_low
                        elif _now is not None and _seen_text:
                            _seen = pd.to_datetime(_seen_text, utc=True, errors="coerce")
                            if not pd.isna(_seen) and _now > _seen:
                                # The previous boundary fell out of the
                                # rolling frame; the current candle is still
                                # a new, causally observed candle.
                                _st["age_bars"] = int(_st.get("age_bars", 0)) + 1
                                if self._advance_staged_structure(
                                        _st, df.iloc[int(i)], int(_st["age_bars"])):
                                    self._close_invalidated_av_stage_campaign(_st)
                                _h, _l = self.last_high, self.last_low
                                _st["last_seen_time"] = _now.isoformat()
                            else:
                                _h = _l = 0.0
                        else:
                            _h, _l = self.last_high, self.last_low
                            if _step == 0:
                                _h = _l = 0.0
                        if _h > 0.0 or _l > 0.0:
                            _st["last_seen_bar"] = int(i)
                    if _h > 0.0:
                        _st["hi"] = max(float(_st.get("hi", float("-inf"))), _h)
                    if _l > 0.0:
                        _st["lo"] = min(float(_st.get("lo", float("inf"))), _l)
                    _st["last_seen_bar"] = int(i)
        except Exception:
            pass
        self._update_htf_bias(df, i)
        self._expire_candidates(df, i)
        self._expire_apa_candidates(df, i)
        if "narrative" in df.columns and 0 <= i < len(df):
            self.narrative = str(df["narrative"].iloc[i])
            self.narr_dir = float(df["narr_dir"].iloc[i]) if "narr_dir" in df.columns else 0.0
        return self

    def register_apa_candidate(self, cand: dict) -> None:
        cand = dict(cand)
        cand.setdefault("created_bar", self.bar)
        cand.setdefault("state", "WAIT_RETEST")
        # STATE-BOUNDARY NORMALIZATION (Sep 28 audit): _create_candidate hands
        # us an asdict() where state/quality are still ENUM MEMBERS. Stored
        # raw, the next update_apa reconstruction compares string == enum and
        # every transition branch falls through — the state machine froze
        # after each candidate's first evaluation (WATCH candidates never
        # confirmed; test_crt_apa_integrity has been red on exactly this).
        # The boundary speaks strings; update_apa restores enums on read.
        for _f in ("state", "quality"):
            _v = cand.get(_f)
            if _v is not None and hasattr(_v, "value"):
                cand[_f] = _v.value
        self.apa_candidates = [c for c in self.apa_candidates
                               if not c.get("invalidated") and not c.get("expired")]
        # Same direction/POI is an update, not another order.
        for old in self.apa_candidates:
            if old.get("direction") == cand.get("direction") and abs(float(old.get("poi", 0)) - float(cand.get("poi", 0))) < 1e-6:
                old.update(cand); return
        self.apa_candidates.append(cand)

    def _expire_apa_candidates(self, df: pd.DataFrame, i: int) -> None:
        for cand in self.apa_candidates:
            if cand.get("invalidated") or cand.get("expired"): continue
            if i - int(cand.get("created_bar", i)) > 32:
                cand["expired"] = True; cand["reason"] = "age"; continue
            inv = cand.get("invalidation")
            if inv is None: continue
            if cand.get("direction") == "LONG" and float(df.low.iloc[i]) <= float(inv):
                cand["invalidated"] = True; cand["reason"] = "invalidation"
            elif cand.get("direction") == "SHORT" and float(df.high.iloc[i]) >= float(inv):
                cand["invalidated"] = True; cand["reason"] = "invalidation"

    # ── Layer 1: 4H bias (LEADING — price vs the CURRENT 4H open) ────────────
    # The sweep-detector spec (Part 4, Layer 1): "Is price above or below the
    # 4H Open? Set htf_bias = LONG or SHORT." The bias must be LEADING —
    # computed from the current forming 4H candle's open vs the live price —
    # NOT the last CLOSED candle's direction. Forensics (08-28): the engine
    # chased the closed-candle flip a full candle late; LONGs against the
    # stale SHORT bias won 82% while LONGs with the stale LONG bias lost 0%.
    # The 4H open is ffill'd per bar, so this is a pure read of bars <= i.
    def _update_htf_bias(self, df: pd.DataFrame, i: int) -> None:
        if "htf4_open" not in df.columns:
            return
        o4 = float(df["htf4_open"].iloc[i])
        if not np.isfinite(o4):
            return
        px = float(df["close"].iloc[i])
        # direction: LONG while price holds ABOVE the current 4H open (buyers
        # in control of the forming candle), SHORT while below (sellers).
        direction = "LONG" if px > o4 else ("SHORT" if px < o4 else None)
        key = (round(o4, 2), round(px, 2))
        if key != self._bias_key:
            self._bias_key = key
            self.htf_bias = {
                "direction": direction,
                "open": o4, "close": px,
                "in_discount": False, "in_premium": False,
                "since_bar": int(i),
            }
        # SMC premium/discount zones measured from the 4H open:
        # LONG only surfaces in discount (below open = buy cheap); SHORT only
        # in premium (above open = sell rich).
        self.htf_bias["in_discount"] = px < o4
        self.htf_bias["in_premium"] = px > o4
        # keep the direction field in sync with the live read every bar
        self.htf_bias["direction"] = direction
        self.htf_bias["close"] = px

    def bias_allows(self, direction: str) -> bool:
        """SMC premium/discount steering gate for the RANGE_FILL baseline.

        Forensics (3-day aggregate, ITER_34): trades taken WITH the live
        direction lost badly (LONG while price above the 4H open: -19.21;
        SHORT while below: -0.47) because they CHASE the extension, while
        fading back toward the 4H open won (+38.41 / +20.14). The rule:
          * LONG  only while price is BELOW the 4H open (discount — buy
            cheap, ride the return toward the open/extension above)
          * SHORT only while price is ABOVE the 4H open (premium — sell
            rich, ride the return toward the open/extension below)
        When the 4H open is unavailable we do not block (baseline decides)."""
        b = self.htf_bias
        if b["direction"] == "LONG":       # price above the 4H open = premium
            return direction == "SHORT"
        if b["direction"] == "SHORT":      # price below the 4H open = discount
            return direction == "LONG"
        return True

    # ── CRT candidate lifecycle ───────────────────────────────────────────────
    def register_candidate(self, cand: dict) -> None:
        """Register a fresh CRT candidate (from a crt_active bar)."""
        cand = dict(cand)
        cand.setdefault("event_id", "CRT:{side}:{formed}:{entry}".format(
            side=cand.get("side", ""), formed=cand.get("formed", self.bar),
            entry=round(float(cand.get("entry_level", 0.0)), 5)))
        # Event ownership is one-order semantics: a forward-filled detector row
        # updates the original lifecycle rather than creating another order.
        for old in self.candidates:
            if old.get("event_id") == cand["event_id"]:
                old.update({k: v for k, v in cand.items() if k not in ("age", "invalidated", "filled")})
                return
        # Track fired event IDs permanently — prevents re-firing after expiry.
        self._fired_events.add(cand["event_id"])
        cand["age"] = 0
        cand["invalidated"] = False
        cand.setdefault("state", "WAIT_RETEST")
        # Running extremes since registration: a candidate must be invalidated
        # if the SL zone was traded through AT ANY bar since it formed, not
        # only at the bar being checked (08-27 forensics: price spiked through
        # the stop, pulled back, and the stale candidate re-fired for hours).
        # Seeded from the registration bar (if the caller supplied it) so
        # invalidation is accurate from the very first cycle (reviewer #6).
        cand["max_hi"] = cand.pop("seed_hi", None)
        cand["min_lo"] = cand.pop("seed_lo", None)
        self.candidates.append(cand)
        if len(self.candidates) > CANDIDATE_MAX_ACTIVE:
            # keep the newest; drop the oldest finished/invalidated first
            active = [c for c in self.candidates if not c.get("invalidated")]
            excess = len(self.candidates) - CANDIDATE_MAX_ACTIVE
            for _ in range(excess):
                if active:
                    self.candidates.remove(active.pop(0))
                elif self.candidates:
                    self.candidates.pop(0)

    def _expire_candidates(self, df: pd.DataFrame, i: int) -> None:
        """Invalidate candidates whose SL or TP zone was traded through, or that
        aged out. SL = beyond the sweep extreme; TP = the opposite boundary."""
        if not self.candidates or "low" not in df.columns:
            return
        lo = df["low"].to_numpy(); hi = df["high"].to_numpy()
        for cand in self.candidates:
            cand["age"] += 1
            if cand.get("invalidated"):
                continue
            side = cand.get("side")
            extreme = cand.get("extreme")
            entry = cand.get("entry_level")
            opp = cand.get("opp_boundary")
            if extreme is None or not np.isfinite(float(extreme)):
                cand["invalidated"] = True
                continue
            # running extremes since formation (no lookahead)
            if cand["max_hi"] is None or not np.isfinite(cand["max_hi"]):
                cand["max_hi"] = float(hi[i])
            else:
                cand["max_hi"] = max(float(cand["max_hi"]), float(hi[i]))
            if cand["min_lo"] is None or not np.isfinite(cand["min_lo"]):
                cand["min_lo"] = float(lo[i])
            else:
                cand["min_lo"] = min(float(cand["min_lo"]), float(lo[i]))
            buf = max(0.10 * float(cand.get("atr", 1.0)), 0.10)
            if side == "LONG":
                if cand["min_lo"] < float(extreme) - buf:   # SL traded through
                    cand["invalidated"] = True
            else:
                if cand["max_hi"] > float(extreme) + buf:   # SL traded through
                    cand["invalidated"] = True
            # A limit is filled only if a *subsequent* bar trades through the
            # staged POI.  Do not infer TP from a bar that never filled the
            # order; that was a source of dishonest lifecycle statistics.
            formed = int(cand.get("formed", i))
            if not cand.get("invalidated") and i > formed and entry is not None and np.isfinite(float(entry)):
                if float(lo[i]) <= float(entry) <= float(hi[i]):
                    cand["filled"] = True
                    cand["state"] = "ORDER_FILLED"
                    cand["filled_bar"] = i
                elif opp is not None and np.isfinite(float(opp)) and (
                    (side == "LONG" and float(hi[i]) >= float(opp)) or
                    (side == "SHORT" and float(lo[i]) <= float(opp))
                ):
                    cand["filled"] = True
                    cand["missed"] = True
                    cand["state"] = "MISSED"
            if cand["age"] > MAX_CANDIDATE_AGE:
                cand["invalidated"] = True

    def live_candidates(self) -> list:
        """Candidates still being hunted (not invalidated, not filled)."""
        return [c for c in self.candidates
                if not c.get("invalidated") and not c.get("filled")]

    # ── continuation discipline ───────────────────────────────────────────────
    def record_stop(self, direction: str, entry_level: float,
                    bar: Optional[int] = None) -> None:
        """Remember a stop-out at a structural zone (level, direction) and
        invalidate any live candidate hunting that same zone — a zone the
        market just stopped us on must NOT be re-offered by continuation.

        `bar` should be the bar where the STOP actually hit (reviewer #3): the
        cooldown window is measured from the rejection, not from the entry — a
        trade stopped 20 bars later must not already be "cooled" by the time
        the zone is re-offered. Falls back to the current memory bar."""
        if entry_level is None or not np.isfinite(float(entry_level)):
            return
        stop_bar = self.bar if bar is None else int(bar)
        self._recent_stops.append(dict(bar=stop_bar, direction=direction,
                                       level=round(float(entry_level), 1)))
        if len(self._recent_stops) > 40:
            self._recent_stops.pop(0)
        # kill matching live candidates so continuation cannot re-fire them
        for cand in self.candidates:
            if cand.get("invalidated") or cand.get("side") != direction:
                continue
            cl = cand.get("entry_level")
            if cl is None or not np.isfinite(float(cl)):
                continue
            _atr = float(cand.get("atr", 1.0)) or 1.0
            if abs(float(cl) - float(entry_level)) <= max(0.6 * _atr, 1.0):
                cand["invalidated"] = True

    def zone_hot(self, direction: str, entry_level: float, atr: float,
                 bar: Optional[int] = None) -> bool:
        """True when the engine has been stopped >= STOP_MAX_SAME_ZONE times at
        this zone within STOP_COOLDOWN_BARS — the zone is 'hot' (rejected by the
        market) and should not be re-offered until it cools down."""
        if entry_level is None or not np.isfinite(float(entry_level)):
            return False
        b = self.bar if bar is None else int(bar)
        tol = max(0.6 * float(atr), 1.0)
        hits = [s for s in self._recent_stops
                if abs(s["level"] - float(entry_level)) <= tol
                and s["direction"] == direction
                and b - s["bar"] <= STOP_COOLDOWN_BARS]
        return len(hits) >= STOP_MAX_SAME_ZONE

    # ── direction streak guard (time-bounded, no deadlock) ────────────────────
    def record_outcome(self, direction: Optional[str], win: bool) -> None:
        """Feed the post-trade outcome (bar-stamped). When a direction takes
        LOSS_STREAK_BLOCK losses inside STREAK_WINDOW_BARS it is blocked for
        STREAK_COOLDOWN_BARS — the market is rejecting that side, stop
        fighting the tape. The block is TIME-BOUNDED: after the cooldown the
        direction may retry (a permanently blocked direction could never win
        and would deadlock forever)."""
        if direction not in self._dir_outcomes:
            return
        self._dir_outcomes[direction].append(
            dict(bar=self.bar, win=bool(win)))
        # keep only the window
        b0 = self.bar - STREAK_WINDOW_BARS
        self._dir_outcomes[direction] = [o for o in self._dir_outcomes[direction]
                                         if o["bar"] >= b0]
        outs = self._dir_outcomes[direction]
        losses = sum(1 for o in outs if not o["win"])
        wins = sum(1 for o in outs if o["win"])
        if losses >= LOSS_STREAK_BLOCK and wins == 0:
            self._dir_blocked_until[direction] = self.bar + STREAK_COOLDOWN_BARS

    def direction_hot(self, direction: Optional[str],
                      bar: Optional[int] = None) -> bool:
        """True while the direction is inside its time-bounded cooldown — the
        engine should not re-offer it (flat is preferred until the cooldown
        expires, the direction wins again, or a fresh CRT event overrides)."""
        if direction is None:
            return False
        b = self.bar if bar is None else int(bar)
        return b <= self._dir_blocked_until.get(direction, -10**9)

    def streak_status(self) -> dict:
        """Audit: current losses in window + blocked-until bar per direction."""
        return {
            d: dict(losses=sum(1 for o in outs if not o["win"]),
                    blocked_until=self._dir_blocked_until.get(d, -10**9))
            for d, outs in self._dir_outcomes.items()
        }

    # ── campaign tracking ──────────────────────────────────────────────────────
    def campaign_entry_key(self, direction: str, entry_level: float) -> str:
        """Key for campaign dedup: direction + rounded entry level."""
        return f"{direction}:{round(float(entry_level), 1)}"

    def is_campaign_fired(self, direction: str, entry_level: float,
                          atr: float = 1.0, bar: Optional[int] = None) -> bool:
        """True if this exact entry was already fired in this campaign.
        
        Allows re-entry when:
        - Price has moved away and come back (fresh test of same level)
        - Sufficient bars have passed since last fire
        """
        key = self.campaign_entry_key(direction, entry_level)
        b = self.bar if bar is None else int(bar)
        if key not in self._campaign_entries:
            return False
        entry_info = self._campaign_entries[key]
        bars_since = b - entry_info["last_bar"]
        # Allow re-entry after 8 bars (2 hours on 15M) — enough for
        # price to move away and potentially come back
        if bars_since >= 8:
            return False
        # Also allow if price has moved > 1 ATR since last fire
        # (the setup may have regenerated at the same level)
        return True

    def record_campaign_fire(self, direction: str, entry_level: float,
                             bar: Optional[int] = None) -> None:
        """Record that a campaign entry was fired at this level."""
        key = self.campaign_entry_key(direction, entry_level)
        b = self.bar if bar is None else int(bar)
        try:
            self._all_fires.append((b, float(entry_level), str(direction)))
        except Exception:
            pass
        if key in self._campaign_entries:
            self._campaign_entries[key]["count"] += 1
            self._campaign_entries[key]["last_bar"] = b
        else:
            self._campaign_entries[key] = {
                "bar": b, "count": 1, "last_bar": b,
                "date": getattr(self, "session_date", None)}

    def is_churn(self, entry_level: float, atr: float,
                 bar: Optional[int] = None, lookback_bars: int = 4,
                 price_tol_atr: float = 0.5) -> bool:
        """Direction-agnostic churn guard.

        Returns True if any shipped entry (any direction) within the last
        `lookback_bars` bars sits within `price_tol_atr` ATR of
        `entry_level`. Blocks the Dec 3 22:30/23:15 opposite-direction
        churn at ~3733 (three entries in a 1.3-pt band, two opposite).
        """
        b = self.bar if bar is None else int(bar)
        try:
            for (fb, fe, _fd) in getattr(self, "_all_fires", []):
                if b - int(fb) <= lookback_bars and \
                   abs(float(fe) - float(entry_level)) <= price_tol_atr * float(atr):
                    return True
        except Exception:
            pass
        return False

    def rollback_campaign_fire(self, direction: str, entry_level: float) -> None:
        # Remove from churn tracker too (last matching entry only).
        try:
            for k in range(len(self._all_fires) - 1, -1, -1):
                if (abs(self._all_fires[k][1] - float(entry_level)) < 1e-9
                        and self._all_fires[k][2] == str(direction)):
                    del self._all_fires[k]
                    break
        except Exception:
            pass
        """Undo a campaign fire whose trade was rejected downstream.

        GHOST-CAMPAIGN FIX (Sep 23): a fire recorded before _final_rr_gate
        survived the gate's rejection, leaving a phantom 'already fired'
        entry that blocked every later valid setup at that level (Sep 18
        10:45/11:00). Only trades that actually SHIP may occupy the dedup
        table — the caller rolls back when the gate returns None.
        """
        key = self.campaign_entry_key(direction, entry_level)
        info = self._campaign_entries.get(key)
        if info is None:
            return
        if info["count"] <= 1:
            self._campaign_entries.pop(key, None)
        else:
            info["count"] -= 1

    # ── staged-limit ledger (favor-run sweeper, production-parity) ───────────
    @staticmethod
    def _advance_staged_structure(st: dict, row, sequence: int) -> bool:
        """Causally invalidate a pending signal after its thesis breaks.

        The swing must form after staging, its right-hand candle must close,
        and a later candle must body-close through it. If price touches the
        planned entry first or on that break candle, the limit may have
        triggered and is not retroactively invalidated. Break/retest setups
        may also carry the reclaimed boundary that made the setup valid; a
        later close back through that boundary invalidates the still-unfilled
        recommendation without needing to wait for a new swing pivot.
        """
        try:
            o, h, l, c = (float(row[k]) for k in ("open", "high", "low", "close"))
            if not all(np.isfinite(v) for v in (o, h, l, c)):
                return
            direction = str(st["direction"])
            entry = float(st["entry"])
            tape = st.setdefault("structure_tape", [])
            candle = {"seq": int(sequence), "open": o, "high": h,
                      "low": l, "close": c}

            was_invalidated = bool(st.get("invalidated"))
            if not was_invalidated:
                buffer = max(float(st.get("structure_break_buffer", 0.10)), 0.10)
                touched_now = (l <= entry if direction == "LONG" else h >= entry)
                if touched_now:
                    st["touched"] = True

                # An M5 breakout/retest is valid only while the broken level
                # remains accepted. If price closes back through that exact
                # boundary before the staged entry is touched, the premise has
                # failed even if a new 15M swing has not yet formed. A touch
                # on the same candle takes precedence because OHLC cannot tell
                # whether the entry happened before the close-through.
                thesis_level = st.get("thesis_level")
                if (not st.get("touched") and thesis_level is not None
                        and np.isfinite(float(thesis_level))):
                    if direction == "LONG":
                        premise_broken = c < float(thesis_level) - buffer
                    else:
                        premise_broken = c > float(thesis_level) + buffer
                    if premise_broken:
                        st["invalidated"] = True
                        st["invalidation_reason"] = "reclaimed_boundary_lost"
                        st["invalidation_bar_seq"] = int(sequence)
                        st["invalidation_pivot"] = float(thesis_level)
                        st["invalidation_close"] = c

                pivot = st.get("structure_pivot")
                if (not st.get("invalidated") and pivot and not st.get("touched")
                        and int(pivot.get("seq", sequence)) <= int(sequence) - 2):
                    if direction == "LONG":
                        broken = c < float(pivot["price"]) - buffer
                    else:
                        broken = c > float(pivot["price"]) + buffer
                    if broken:
                        st["invalidated"] = True
                        st["invalidation_reason"] = "confirmed_post_stage_structure_break"
                        st["invalidation_bar_seq"] = int(sequence)
                        st["invalidation_pivot"] = float(pivot["price"])
                        st["invalidation_close"] = c

            tape.append(candle)
            if len(tape) > 4:
                del tape[:-4]
            # The middle bar is newly confirmed by its left and right
            # neighbors. The pivot itself must have formed after staging.
            if len(tape) >= 3:
                left, candidate, right = tape[-3], tape[-2], tape[-1]
                if int(candidate.get("seq", 0)) >= 1:
                    if direction == "LONG":
                        is_pivot = (candidate["low"] <= left["low"]
                                    and candidate["low"] <= right["low"]
                                    and (candidate["low"] < left["low"]
                                         or candidate["low"] < right["low"]))
                    else:
                        is_pivot = (candidate["high"] >= left["high"]
                                    and candidate["high"] >= right["high"]
                                    and (candidate["high"] > left["high"]
                                         or candidate["high"] > right["high"]))
                    if is_pivot:
                        st["structure_pivot"] = {
                            "seq": int(candidate["seq"]),
                            "price": float(candidate["low"] if direction == "LONG"
                                           else candidate["high"])}
            # The caller uses this transition to release the matching A/V
            # campaign only when its unfilled recommendation has become
            # invalid. A wick-only probe or same-candle entry touch does not
            # return True and therefore preserves the campaign.
            return (not was_invalidated and bool(st.get("invalidated"))
                    and not bool(st.get("touched")))
        except (KeyError, TypeError, ValueError, OverflowError):
            # Incomplete OHLC cannot safely invalidate a recommendation.
            return False

    def _close_invalidated_av_stage_campaign(self, stage: dict) -> None:
        """Release an A/V zone campaign when its unfilled limit thesis dies.

        A shipped A/V LIMIT is a recommendation, not proof of a fill. If its
        new retest level is body-closed through before the entry is touched,
        retaining the campaign as open would both suppress fresh same-zone
        reads and make an opposite SBR/RBS candidate look like a hedge. Keep
        realized SL/TP history untouched; this is a pending-signal invalidation.
        """
        if not isinstance(stage, dict) or not str(stage.get("path", "")).startswith("AV_"):
            return
        try:
            key = self.campaign_entry_key(
                str(stage["direction"]), float(stage["entry"]))
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        for campaign in reversed(self._av_zone_campaigns):
            if campaign.get("key") == key and not campaign.get("closed"):
                campaign["closed"] = True
                campaign["outcome"] = "INVALIDATED_UNFILLED"
                campaign["invalidation_reason"] = stage.get("invalidation_reason")
                campaign["invalidation_bar_seq"] = stage.get("invalidation_bar_seq")
                break

    def record_staged_limit(self, direction: str, entry_level: float,
                            tp_level: float, bar: Optional[int] = None,
                            path: str = "",
                            thesis_level: Optional[float] = None) -> None:
        """Register a LIMIT recommendation so later signals can retire it.

        This tracks signal validity only, not venue order management. A
        confirmed post-stage structure break can invalidate the setup before
        the planned level is reached; favor-run expiry can also retire a
        missed opportunity and allow a fresh signal at another level.
        """
        key = self.campaign_entry_key(direction, entry_level)
        b = self.bar if bar is None else int(bar)
        # Per-stage since-stage extreme window: the signal candle is already
        # closed when this order is created, so its earlier high/low cannot
        # count as post-staging movement. Start from the close (the price at
        # the decision boundary); subsequent advance() calls fold in complete
        # later candles.
        _c = float(getattr(self, "last_close", 0.0) or 0.0)
        _o = float(getattr(self, "last_open", _c) or _c)
        _h = float(getattr(self, "last_high", _c) or _c)
        _l = float(getattr(self, "last_low", _c) or _c)
        _atr = float(getattr(self, "last_atr", 0.0) or 0.0)
        _bar_time = getattr(self, "last_bar_time", None)
        self._staged_limits[key] = {
            "bar": b, "entry": float(entry_level),
            "tp": float(tp_level), "direction": str(direction),
            "path": str(path or ""),
            "thesis_level": (float(thesis_level)
                             if thesis_level is not None
                             and np.isfinite(float(thesis_level)) else None),
            "bar_time": _bar_time, "last_seen_time": _bar_time,
            "last_seen_bar": b, "age_bars": 0,
            "structure_break_buffer": max(0.05 * _atr, 0.10),
            "structure_tape": [{"seq": 0, "open": _o, "high": _h,
                                "low": _l, "close": _c}],
            "hi": _c if _c > 0.0 else float("-inf"),
            "lo": _c if _c > 0.0 else float("inf")}

    def _stage_is_stale(self, st: dict, b: int) -> bool:
        """Judge ONE resting stage: favor-run or stale-window expired.

        Favor-run (>= 2 bars old): the market traded PAST the stage's TP
        without ever touching the entry (Sep 18 12:00: SHORT staged 4379.74,
        TP 4356.20, market traded to 4355.05 — the fill 18 bars later was
        dead). Stale-window (Sep 23, #242 class): age >= 8 bars AND the
        market has since run >= 1.5R-equivalent (0.75x the entry->TP space,
        the ~2R norm) in the trade's favor without filling — the retrace the
        order was staged for is OVER (Sep 18 12:30: CRT SHORT staged 4380.46,
        filled 16 bars later into the bounce, full adverse). Uses the
        per-stage since-stage window ("hi"/"lo", folded in advance()) so a
        multi-bar move is seen even if the latest bar bounced back.
        """
        if st.get("invalidated"):
            return True
        _age = int(st.get("age_bars", b - st["bar"]))
        if _age < 2:
            return False
        _hi = float(st.get("hi", float("-inf")))
        _lo = float(st.get("lo", float("inf")))
        if _hi == float("-inf") and _lo == float("inf"):
            _hi = float(getattr(self, "last_high", 0.0) or 0.0)
            _lo = float(getattr(self, "last_low", 0.0) or 0.0)
            if _hi <= 0.0 and _lo <= 0.0:
                return False
        _risk = abs(float(st["entry"]) - float(st["tp"]))
        if _risk > 1e-9:
            _fav = ((_hi - float(st["entry"])) if str(st["direction"]) == "LONG"
                    else (float(st["entry"]) - _lo))
            if (_age >= 8
                    and _hi != float("-inf") and _lo != float("inf")
                    and _fav >= 0.75 * _risk):
                return True
        if str(st["direction"]) == "LONG":
            return _hi >= st["tp"]
        return _lo <= st["tp"]

    def staged_limit_stale(self, direction: str, entry_level: float,
                           bar: Optional[int] = None):
        """Key of a dead same-direction resting limit, else None.

        Checks the exact level first, then ANY same-direction stage — a
        re-arm candidate sits at a DIFFERENT level than the dead order it
        replaces (Sep 18: stage SHORT:4380.5 dead, candidate SHORT 4384.32;
        exact-key lookup alone never retires anything).
        """
        b = self.bar if bar is None else int(bar)
        key = self.campaign_entry_key(direction, entry_level)
        st = self._staged_limits.get(key)
        if st is not None:
            return key if self._stage_is_stale(st, b) else None
        for k, s in self._staged_limits.items():
            if s.get("direction") == str(direction) and self._stage_is_stale(s, b):
                return k
        return None

    def better_unfilled_staged_limit(self, direction: str, entry_level: float,
                                     atr: float, candidate_risk: float,
                                     path: str, bar: Optional[int] = None,
                                     df=None) -> Optional[dict]:
        """Find a live, better-priced same-path limit for a market add.

        A second market entry does not create another opportunity when a
        nearby, better-priced limit for the same directional setup is still
        waiting to express that very same campaign. Keep the patient order
        and avoid stacking the worse add. The staged order must still be
        unfilled on bars strictly AFTER its signal bar, within the existing
        staged-order lifetime, and in the same setup path. This is intentionally
        narrower than a one-position rule: distinct paths and separate levels
        remain eligible.
        """
        if df is None or not len(df) or not path:
            return None
        try:
            current_bar = self.bar if bar is None else int(bar)
            candidate = float(entry_level)
            risk_band = max(0.50 * float(atr or 0.0),
                            0.75 * float(candidate_risk or 0.0), 0.10)
            if not np.isfinite(candidate) or not np.isfinite(risk_band):
                return None
        except Exception:
            return None

        for key, stage in list(self._staged_limits.items()):
            try:
                if (stage.get("direction") != str(direction)
                        or stage.get("path", "") != str(path)):
                    continue
                staged_bar = int(stage.get("bar", current_bar))
                age_bars = int(stage.get("age_bars", current_bar - staged_bar))
                if age_bars <= 0 or self._stage_is_stale(
                        stage, staged_bar + age_bars):
                    continue
                staged_entry = float(stage["entry"])
                if str(direction) == "LONG":
                    better = staged_entry < candidate
                elif str(direction) == "SHORT":
                    better = staged_entry > candidate
                else:
                    continue
                if not better or abs(candidate - staged_entry) > risk_band:
                    continue

                # `advance()` accumulates highs/lows only AFTER the staging
                # close (the signal candle seeds from close, never its wick).
                # This remains valid when the live rolling frame shifts and
                # positional indices repeat or the staging bar rolls out.
                _hi = float(stage.get("hi", float("-inf")))
                _lo = float(stage.get("lo", float("inf")))
                if str(direction) == "LONG":
                    touched = _lo <= staged_entry
                else:
                    touched = _hi >= staged_entry
                if touched:
                    continue
                return {"key": key, "bar": staged_bar,
                        "entry": staged_entry, "path": str(path),
                        "age_bars": age_bars}
            except Exception:
                continue
        return None

    def clear_staged_limit(self, direction: str, entry_level: float) -> None:
        """Retire a staged-limit entry (favor-run or shipped-and-resolved)."""
        self._staged_limits.pop(
            self.campaign_entry_key(direction, entry_level), None)

    def clear_staged_limit_key(self, key: str) -> None:
        """Retire a staged-limit entry by its ledger key."""
        self._staged_limits.pop(key, None)

    # ── A/V one-trade-per-zone campaign lifecycle ────────────────────────────
    def av_zone_campaign_open(self, direction: str, entry_level: float,
                              zone_top: float = 0.0, zone_bot: float = 0.0,
                              bar: Optional[int] = None,
                              sl_level: float = 0.0,
                              tp_level: float = 0.0) -> None:
        """Open (or refresh) the one-trade campaign for an A/V zone.

        Called when an A/V trade SHIPS. The campaign stays open until the
        trade's resolved outcome arrives via record_av_outcome (production
        parity: the relay reports fills/exits; the engine must not re-offer
        the same zone while a position there is alive). sl_level/tp_level
        ride along so the opposite-stage conflict gate can judge RESOLUTION
        from tape (the backtest cannot wait for the relay's post-loop
        outcome messages — parity requires a bar-walk equivalent).
        """
        b = self.bar if bar is None else int(bar)
        _e = float(entry_level)
        self._av_zone_campaigns.append({
            "key": self.campaign_entry_key(direction, _e),
            "direction": str(direction),
            "entry": _e,
            "zone_top": float(zone_top) if zone_top else round(_e, 1) + 1.0,
            "zone_bot": float(zone_bot) if zone_bot else round(_e, 1) - 1.0,
            "sl": float(sl_level) if sl_level else 0.0,
            "tp": float(tp_level) if tp_level else 0.0,
            "bar": int(b)})
        if len(self._av_zone_campaigns) > 200:
            self._av_zone_campaigns = self._av_zone_campaigns[-100:]

    def av_zone_campaign_hot(self, direction: str, entry_level: float,
                             zone_top: float = 0.0, zone_bot: float = 0.0,
                             bar: Optional[int] = None) -> bool:
        """True while a same-direction campaign in the same zone is OPEN.

        Open = shipped and not yet resolved by record_av_outcome. Zone
        identity = candidate entry inside the campaign zone OR zone range
        overlap. A candidate carrying a DIFFERENT (non-overlapping) zone is
        a fresh setup and trades — this refines dedup to zone granularity;
        it removes nothing the exact-entry dedup did.
        """
        b = self.bar if bar is None else int(bar)
        e = float(entry_level)
        ct = float(zone_top) if zone_top else round(e, 1) + 1.0
        cb = float(zone_bot) if zone_bot else round(e, 1) - 1.0
        for zc in self._av_zone_campaigns:
            if zc.get("closed"):
                continue  # resolved via record_av_outcome — zone is fresh
            if zc["direction"] != str(direction):
                continue
            overlap = (min(ct, zc["zone_top"]) - max(cb, zc["zone_bot"])) > 0.0
            inside = zc["zone_bot"] <= e <= zc["zone_top"]
            if not (overlap or inside):
                continue
            if b - zc["bar"] >= 8:
                # safety expiry: outcome recording normally closes it
                continue
            return True
        return False

    # ── A/V sweep zone tracking ────────────────────────────────────────────────
    def opposite_av_stage_conflict(self, direction: str, entry_level: float,
                                   atr: float = 1.0,
                                   bar: Optional[int] = None,
                                   df=None) -> Optional[dict]:
        """CONFLICT FINDER (Oct 1, v29 offline forensics): return the OPEN
        opposite-direction A/V stage this candidate fights, if one is
        unresolved, <= 16 bars old (4h — beyond the 8-bar dedup safety
        window because an unresolved stage is exactly the case where no
        outcome ever arrived), and within 0.5 ATR of the candidate entry.

        Evidence (fresh-4H honest ledgers): sep17 4286.30 SHORT staged 2 bars
        after and 0.97 pts from the +74.25 LONG stage at the SAME defended
        floor (after two flush-reclaim closes off it) — the floor had proven
        itself twice; selling into it was the stop-chase side (−17.24, the
        day's Total DD). sep28 bar 286 LONG staged 4.89 pts (0.49 ATR) from
        the live SHORT stage 274 — the engine betting against its own OPEN
        thesis (−0.56). Every winner across all three days sits FAR from any
        unresolved opposite stage (nearest: sep18 222 SHORT at 4.4 ATR from
        the open 215 LONG). An unresolved, near-in-price opposite stage means
        the engine holds a live position in the other direction at the same
        level — taking both sides simultaneously is a hedge, not a trade.
        Returns the conflicting campaign dict (truthy) or None; the caller
        logs the defect.
        """
        b = self.bar if bar is None else int(bar)
        e = float(entry_level)
        _atr = float(atr) or 1.0
        _df = df
        for zc in self._av_zone_campaigns:
            if zc.get("closed"):
                continue
            if zc["direction"] == str(direction):
                continue
            age = b - int(zc.get("bar", b))
            if age < 0 or age > 16:
                continue
            if abs(e - float(zc.get("entry", e))) > 0.5 * _atr:
                continue
            # RESOLUTION PARITY: the backtest cannot wait for the relay's
            # outcome message (it arrives post-loop), so judge resolution
            # from the tape exactly like run_parity's one-trade-per-zone
            # mirror: SL or TP touched between the stage bar and the
            # candidate bar = the stage resolved and the zone is fresh.
            _sl = float(zc.get("sl", 0.0) or 0.0)
            _tp = float(zc.get("tp", 0.0) or 0.0)
            if _df is not None and _sl and _tp and 0 <= int(zc.get("bar", b)) < len(_df):
                _resolved = False
                for _j in range(int(zc["bar"]) + 1, min(int(b), len(_df))):
                    _jh = float(_df["high"].iloc[_j])
                    _jl = float(_df["low"].iloc[_j])
                    if zc["direction"] == "LONG":
                        if _jl <= _sl or _jh >= _tp:
                            _resolved = True
                            break
                    else:
                        if _jh >= _sl or _jl <= _tp:
                            _resolved = True
                            break
                if _resolved:
                    continue
            return zc
        return None

    def av_zone_hot(self, direction: str, entry_level: float,
                    bar: Optional[int] = None) -> bool:
        """A/V-specific zone-hot: only blocks if the SAME A/V zone was stopped.
        
        Unlike the general zone_hot (which blocks any strategy at a hot zone),
        this only blocks A/V sweep entries when the A/V strategy itself was
        stopped at this zone. This allows A/V to coexist with CRT/baseline.
        """
        key = f"{direction}:{round(float(entry_level), 1)}"
        b = self.bar if bar is None else int(bar)
        if key not in self._av_zone_history:
            return False
        last = self._av_zone_history[key]
        # Allow re-entry after 6 bars (1.5 hours) — enough for new setup
        if b - last["bar"] >= 6:
            return False
        return last["outcome"] == "SL"

    def record_av_outcome(self, direction: str, entry_level: float,
                          outcome: str, bar: Optional[int] = None) -> None:
        """Record A/V sweep outcome for zone tracking."""
        key = f"{direction}:{round(float(entry_level), 1)}"
        b = self.bar if bar is None else int(bar)
        self._av_zone_history[key] = {"bar": b, "outcome": outcome}
        # CLOSE the one-trade zone campaign on its resolved outcome — the
        # zone becomes tradeable again per the zone-hot 6-bar rule.
        _ckey = self.campaign_entry_key(direction, entry_level)
        for _zc in self._av_zone_campaigns:
            if _zc["key"] == _ckey and not _zc.get("closed"):
                _zc["closed"] = True
                _zc["outcome"] = str(outcome)
                break
        # Keep history manageable
        if len(self._av_zone_history) > 100:
            # Remove oldest entries
            oldest = min(self._av_zone_history.keys(),
                        key=lambda k: self._av_zone_history[k]["bar"])
            del self._av_zone_history[oldest]

    # ── generalized zone campaign (Oct 2) ────────────────────────────────────
    def zone_campaign_open(self, direction: str, entry_level: float,
                           sl_level: float, tp_level: float,
                           path: str = "", bar: Optional[int] = None) -> None:
        """Open (or refresh) the campaign for a SHIPPED non-A/V trade.

        The span recorded is the entry->stop zone the thesis is defended at.
        Staged entries register their STAGED geometry (what the relay would
        actually hold), so a later candidate is judged against the real open
        position rather than a retired thesis level.
        """
        b = self.bar if bar is None else int(bar)
        self._zone_campaigns.append({
            "key": self.campaign_entry_key(direction, entry_level),
            "direction": str(direction),
            "entry": float(entry_level),
            "sl": float(sl_level),
            "tp": float(tp_level),
            "path": str(path),
            "bar": int(b)})
        if len(self._zone_campaigns) > 200:
            self._zone_campaigns = self._zone_campaigns[-100:]

    def zone_campaign_block(self, direction: str, entry_level: float,
                            atr: float = 1.0, bar: Optional[int] = None,
                            df=None) -> Optional[dict]:
        """Return the OPEN campaign this candidate fights, else None.

        Scope (evidence-gated on the four v31/v34 ledgers, see
        probe_staged_cluster_entry.py):
          * same direction only;
          * age < 8 bars (the engine's existing dedup safety window — beyond
            it the thesis is no longer the live campaign);
          * span risk within [1.0, 2.5] ATR — a smaller span is noise, a
            larger one is a full position life, not a "same zone" call;
          * entry inside the prior entry->stop span +/- 0.25 ATR;
          * UNRESOLVED: neither the prior SL nor its TP was traded between
            the prior signal bar and this bar (tape resolution — production
            parity, same walk as the A/V opposite-stage conflict gate);
          * the candidate is WITH the regime bias. Counter-bias fades keep
            today's behavior 100% (sep17's 259/262 fade re-arms at the same
            level are the same campaign by anatomy but the fade class owns
            its own re-entry discipline).
        Momentum-join exemption (sep28 268, +8.30): a re-offer that JOINS the
        live trend regime (mkt_mode agrees with the trade AND the tape shows
        resumption — lr_slope_pct_rank >= 0.75 or sub_classifier RESUMPTION)
        is a continuation of the prior thesis, not a duplicate of it. Only
        squeezed/flat re-offers (sep30 276/279, COMPRESSION_SQUEEZE) are
        suppressed.
        """
        b = self.bar if bar is None else int(bar)
        e = float(entry_level)
        _atr = float(atr) or 1.0
        if df is None or not (0 <= b < len(df)):
            return None
        try:
            _bias = float(df["dir_bias"].iloc[b]) if "dir_bias" in df.columns else None
        except Exception:
            _bias = None
        if _bias is None:
            return None
        _with_bias = (_bias >= 0.6) if direction == "LONG" else (_bias <= 0.4)
        if not _with_bias:
            return None
        try:
            _mode = str(df["mkt_mode"].iloc[b]) if "mkt_mode" in df.columns else "RANGE"
            _sub = str(df["sub_classifier"].iloc[b]) if "sub_classifier" in df.columns else ""
            _lr = (float(df["lr_slope_pct_rank"].iloc[b])
                   if "lr_slope_pct_rank" in df.columns else None)
        except Exception:
            _mode, _sub, _lr = "RANGE", "", None
        if ((direction == "LONG" and _mode.startswith("TREND_UP"))
                or (direction == "SHORT" and _mode.startswith("TREND_DOWN"))):
            if (_lr is not None and _lr >= 0.75) or _sub == "RESUMPTION":
                return None
        _tol = 0.25 * _atr
        for _zc in self._zone_campaigns:
            if _zc["direction"] != str(direction):
                continue
            _age = b - int(_zc.get("bar", b))
            if _age <= 0 or _age >= 8:
                continue
            _risk = abs(float(_zc["entry"]) - float(_zc["sl"]))
            if not (1.0 * _atr <= _risk <= 2.5 * _atr):
                continue
            if direction == "LONG":
                if not (float(_zc["sl"]) - _tol <= e <= float(_zc["entry"]) + _tol):
                    continue
            else:
                if not (float(_zc["entry"]) - _tol <= e <= float(_zc["sl"]) + _tol):
                    continue
            _sl, _tp = float(_zc.get("sl", 0.0)), float(_zc.get("tp", 0.0))
            if _sl and _tp and 0 <= int(_zc.get("bar", b)) < len(df):
                _resolved = False
                for _j in range(int(_zc["bar"]) + 1, min(b, len(df))):
                    _jh = float(df["high"].iloc[_j])
                    _jl = float(df["low"].iloc[_j])
                    if direction == "LONG":
                        if _jl <= _sl or _jh >= _tp:
                            _resolved = True
                            break
                    else:
                        if _jh >= _sl or _jl <= _tp:
                            _resolved = True
                            break
                if _resolved:
                    continue
            return _zc
        return None

    def zone_campaign_close(self, direction: str, entry_level: float) -> None:
        """Close the campaign for a resolved trade (relay outcome parity)."""
        _ckey = self.campaign_entry_key(direction, entry_level)
        for _zc in self._zone_campaigns:
            if _zc["key"] == _ckey and not _zc.get("closed"):
                _zc["closed"] = True
                break

# ── GLOBAL POSITION BOOK (v45 STEP 1) ──────────────────────────────────
    def note_open(self, direction: str, entry: float, sl: float, tp: float,
                  bar: int, path: str = "",
                  execution_type: str = "MARKET",
                  bar_time: str = "") -> None:
        """Record a shipped market signal or a pending price-triggered signal.

        Called once per ship from _final_rr_gate (the universal choke
        point), so every path reports through one door. MARKET signals are
        treated as filled at the decision close. LIMIT/STOP signals remain
        pending until a later candle actually reaches their trigger price;
        their signal candle is never searched because its high/low occurred
        before the decision close. A same-direction re-ship REPLACES the
        record rather than queueing.
        """
        try:
            # ROLLING-FRAME ANCHOR (Dec 3-4 stale-book fix): `bar` is an
            # index into the DECISION frame, which is a rolling 288-row
            # window; the NEXT context also ends at index 287 with the
            # signal bar one row earlier, so an index-anchored SL/TP scan
            # of a MARKET position ranged over an empty slice forever and
            # the book veto never released (it blocked the +20 ATR Dec 4
            # reversal all afternoon). The timestamp is the anchor that
            # survives the rolling frame: position_live re-resolves it
            # against the CURRENT frame's datetimes before scanning.
            self._open_position = {
                "direction": str(direction), "entry": float(entry),
                "sl": float(sl), "tp": float(tp), "bar": int(bar),
                "path": str(path),
                "execution_type": str(execution_type or "MARKET").upper(),
                "bar_time": str(bar_time or ""),
            }
        except Exception:
            self._open_position = None

    def open_position(self) -> Optional[dict]:
        """Live position record, or None. Copy -- callers must not mutate."""
        return dict(self._open_position) if self._open_position else None

    def note_close(self, bar: Optional[int] = None, reason: str = "") -> None:
        """Release the book. The relay calls this on a resolved outcome."""
        self._open_position = None

    def open_position_blocks(self, direction: str, bar: Optional[int] = None,
                             df=None) -> bool:
        """True when `direction` OPPOSES a position still alive on the tape.

        This is deliberately a DIFFERENT question from the v44 counter-trend
        disciplines (_is_join_path / ZONE-SIDE FADE / DEFENDED-EXTREME),
        which ask "is this against the REGIME". A trade can be perfectly
        with-regime and still be suicide if the book is already leaning the
        other way -- that is exactly the sep29 case, where mkt_mode read
        TREND_DOWN for 62 of 96 bars and therefore blessed every short.

        A MARKET signal is live from its decision close. LIMIT/STOP signals
        become live only if a later candle reaches their order trigger. The
        signal candle itself is excluded: its OHLC printed before the close
        decision, so using its earlier high/low to infer a fill is lookahead.
        A pending order that never reaches its trigger is not a position.
        """
        op = self._open_position
        if not op:
            return False
        _dir = str(direction)
        if _dir not in ("LONG", "SHORT"):
            return False
        # ONE POSITION PER DIRECTION (opposition-only book). This block
        # ALSO ran as a blanket one-position rule (v46 experiment); that
        # variant is retired on measurement: it cost sep17 its entire
        # with-trend stack (+118 vs +246 baseline) and sep29 its stacked
        # bounce winners (+41 vs +112 baseline) to save two top-add
        # losses that BOTH passing baselines (g45, bj) carried anyway.
        # What the book answers is the question the counter-trend
        # disciplines never asked: "am I already exposed the OTHER way".
        # A same-direction candidate is a join or an add, and is governed
        # by its own path discipline, not by the book.
        if op.get("direction") == _dir:
            return False
        # Opposite-direction candidate: the veto is only real if the
        # position is genuinely still alive.  The old code scanned the whole
        # remaining day for a pending fill, so an unfilled 02:45 pullback
        # short "filled" at 09:00 on the rally and vetoed the real 04:45
        # reversal long.  Pending orders now use the SAME 8-bar life as the
        # staged-limit lifecycle.
        return self.position_live(bar=bar, df=df)

    def _resolve_bar(self, op: dict, bar: Optional[int], df) -> int:
        """Re-anchor a stored position bar into the CURRENT frame.

        The stored index refers to the frame the signal shipped in; this
        frame is a rolling window, so the index is meaningless later. The
        recorded bar_time (the signal bar's datetime) is matched against
        the current frame; when the timestamp is unavailable the anchor
        degrades to 'the most recent bars' which still lets the SL/TP
        scan see the tape AFTER the fill (never before it -- the scan
        must not look behind the signal bar's close).
        """
        b = self.bar if bar is None else int(bar)
        _ob = int(op.get("bar", b))
        _bt = str(op.get("bar_time", ""))
        if df is not None and len(df) and _bt:
            try:
                _key = _bt[:16]  # minute precision
                _dts = df["datetime"].astype(str).to_numpy()
                for _k in range(len(_dts) - 1, -1, -1):
                    if str(_dts[_k])[:16] == _key:
                        return int(_k)
            except Exception:
                pass
        # degrade: the signal bar sat at/near the frame end when shipped
        return max(0, min(_ob, b - 1))

    def position_live(self, bar: Optional[int] = None, df=None) -> bool:
        """True only when the recorded book trade actually reached the tape.

        MARKET: live from its decision close until SL/TP.
        LIMIT/STOP: live only after a later bar reaches the trigger, and only
        if that trigger occurs inside the staged-order life window.  The
        signal candle is never searched (its OHLC predates the close).
        """
        op = self._open_position
        if not op:
            return False
        b = self.bar if bar is None else int(bar)
        _ob = int(op.get("bar", b)) if __import__("os").environ.get("ATLAS_NO_STALEBOOK") else self._resolve_bar(op, bar, df)
        _kind = str(op.get("execution_type", "MARKET")).upper()
        if _kind == "MARKET":
            _sl = float(op.get("sl", 0.0))
            _tp = float(op.get("tp", 0.0))
            _long = op.get("direction") == "LONG"
            if df is not None and len(df) and 0 <= _ob < len(df):
                _scan_end = min(b, len(df) - 1)
                if _scan_end - _ob > _BOOK_MAX_SCAN_BARS:
                    _ob = _scan_end - _BOOK_MAX_SCAN_BARS
                for _j in range(_ob + 1, _scan_end + 1):
                    _h = float(df["high"].iloc[_j])
                    _l = float(df["low"].iloc[_j])
                    if _long:
                        if (_sl and _l <= _sl) or (_tp and _h >= _tp):
                            self._open_position = None
                            return False
                    else:
                        if (_sl and _h >= _sl) or (_tp and _l <= _tp):
                            self._open_position = None
                            return False
            return True
        if df is None or not len(df) or not 0 <= _ob < len(df):
            return False  # no tape proof of a pending-order fill -> no veto
        _sl = float(op.get("sl", 0.0))
        _tp = float(op.get("tp", 0.0))
        _en = float(op.get("entry", 0.0))
        _long = op.get("direction") == "LONG"
        _scan_end = min(b, len(df) - 1)
        if _scan_end - _ob > _BOOK_MAX_SCAN_BARS:
            _ob = _scan_end - _BOOK_MAX_SCAN_BARS
        _fill_end = min(_scan_end, _ob + _PENDING_FILL_WINDOW)
        try:
            _entered = False
            for _j in range(_ob + 1, _scan_end + 1):
                if not _entered and _j > _fill_end:
                    break
                _h = float(df["high"].iloc[_j])
                _l = float(df["low"].iloc[_j])
                if not _entered:
                    if _kind == "LIMIT":
                        _triggered = ((_long and _l <= _en) or
                                      (not _long and _h >= _en))
                    else:
                        _triggered = ((_long and _h >= _en) or
                                      (not _long and _l <= _en))
                    if _triggered:
                        _entered = True
                        continue  # don't invent barrier order in fill bar
                if _long:
                    if (_sl and _l <= _sl) or (_tp and _h >= _tp):
                        self._open_position = None
                        return False
                else:
                    if (_sl and _h >= _sl) or (_tp and _l <= _tp):
                        self._open_position = None
                        return False
            return bool(_entered)
        except Exception:
            return False                  # never kill a trade on a read error

    def same_direction_cluster_blocks(self, direction: str, entry: float,
                                      atr: float, bar: Optional[int] = None,
                                      df=None) -> bool:
        """True when a new same-side add is just the same campaign again.

        A human does not sell the same level twice because two modules agree.
        The v46 blanket one-position rule was too blunt (it taxed sep17/sep29
        stacked winners), so this blocks only a same-direction candidate whose
        entry sits INSIDE the live trade's entry->stop span -- the exact
        Oct 23 15:30 CRT short stacked on the 15:00 AV short and stopped out.
        A genuinely better add (outside the span) remains eligible.
        """
        op = self._open_position
        if not op or str(op.get("direction")) != str(direction):
            return False
        if not self.position_live(bar=bar, df=df):
            return False
        try:
            _en = float(op.get("entry", 0.0))
            _sl = float(op.get("sl", 0.0))
            _band = max(0.10 * float(atr or 0.0), 0.10)
            return (min(_en, _sl) - _band) <= float(entry) <= (max(_en, _sl) + _band)
        except Exception:
            return False

    # ── defect log (directive Task 5) ─────────────────────────────────────────
    def log_defect(self, defect: str, snapshot: Optional[dict] = None) -> None:
        entry = {"bar": self.bar, "defect": defect, "snapshot": snapshot or {}}
        self.defect_log.append(entry)
        if len(self.defect_log) > 200:   # cap memory, never block
            self.defect_log.pop(0)

    def defect_summary(self) -> dict:
        out = {}
        for e in self.defect_log:
            out[e["defect"]] = out.get(e["defect"], 0) + 1
        return out
