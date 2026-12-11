"""
live_bot.py — Production live bot loop.

Implements the exact architecture from BOT_INFRASTRUCTURE_AND_LIVE_GUIDE.md §5.7:

  5-MINUTE CYCLE (data hydration only):
    1. Fetch fresh candles — Bybit first, Twelve Data fallback (XAUUSD FX CFD).
    2. Update rolling cache files.
    3. Check whether a NEW 15M candle has closed since the last analysis.

  ON NEW 15M CANDLE CLOSE (signal generation):
    1. Load all 4 TF cache files.
    2. Build perception layer (15M).
    3. Build regime layer (15M).
    4. Attach MTF context (4H + 5M) via backward alignment.
    5. Compute HTF slope and the causal structural trend spine.
    6. Select and publish a MARKET / LIMIT / STOP signal recommendation.
    7. Update the shared BotState for the Gradio dashboard.

CRITICAL RULES (from the live guide):
  - Do NOT analyze incomplete 15M candles.
  - Do NOT generate a signal every 5 minutes — only on 15M candle close.
  - Production emits signal recommendations; local fill simulation is research-only.
  - Minimum 8 session bars + 60-bar warm-up before selecting.
"""

from __future__ import annotations

import os
import sys
import logging
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
import traceback

import pandas as pd
import numpy as np

# ─── LOGGING ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("live_bot")

# ─── PATH SETUP ───────────────────────────────────────────────────────────────
# Ensure project root is on the Python path
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ─── IMPORTS ──────────────────────────────────────────────────────────────────
from bybit_connector import (
    update_all_caches, update_cache, get_cache_paths, get_latest_closed_15m_bar_time,
    is_market_hours, is_session_open, CACHE_FILE_MAP,
)

# Engine pipeline
from trading_engine.data_loader import load_csv
from trading_engine.perception  import build_perception
from trading_engine.regime      import build_regime
from trading_engine.opportunity import select_daily_trade

# ITER_34: persistent MarketMemory carried across EVERY 15M cycle. The engine
# remembers the 4H bias, active CRT candidates, zones/proximity and the MSNR
# narrative so each signal CONTINUES the market's story instead of re-scoring
# one isolated candle from scratch. Module-level singleton: the live loop calls
# _run_session_analysis once per closed 15M candle in the same process.
_MARKET_MEMORY = None
_REGISTRY = None
_MEMORY_HYDRATED = False

def _get_market_memory():
    global _MARKET_MEMORY, _MEMORY_HYDRATED
    if _MARKET_MEMORY is None:
        try:
            from trading_engine.state_memory import MarketMemory
            _MARKET_MEMORY = MarketMemory()
        except Exception:
            _MARKET_MEMORY = None
    if _MARKET_MEMORY is not None and not _MEMORY_HYDRATED:
        # Serverless cold-start amnesia fix: a fresh process reconstructs a
        # BLANK memory — forgetting every fired CRT event, hot zone and
        # losing-streak guard (all continuation discipline). Hydrate once
        # per process from /tmp (warm) then Supabase (cold start).
        _MEMORY_HYDRATED = True
        try:
            from memory_store import load_memory
            info = load_memory(_MARKET_MEMORY)
            logger.info("[Memory] Cold-start hydration: %s", info)
        except Exception as e:
            logger.warning("[Memory] Hydration failed (continuing blank): %s", e)
    return _MARKET_MEMORY


def _persist_market_memory() -> None:
    """Save MarketMemory after every cycle (L1 /tmp + L2 Supabase). Fail-safe."""
    try:
        if _MARKET_MEMORY is None:
            return
        from memory_store import save_memory
        save_memory(_MARKET_MEMORY)
    except Exception as e:
        logger.warning("[Memory] Persist failed (non-fatal): %s", e)

# ITER_34: production zone-hot memory feed. Bybit manages the server-side
# SL/TP, so the bot can only LEARN a stop-out by polling the open position:
# when the last submitted live order is no longer open, the zone is recorded
# as hot (stopped) in MarketMemory so the engine stops re-offering that level.
# CRITICAL (reviewer): a vanished position may also mean TP hit (a WIN) or a
# manual close — recording those as "stops" would poison the zone-hot memory
# and suppress re-entries at zones the market actually honored. We only record
# a stop when the position disappeared while its last observed unrealized PnL
# was NEGATIVE (i.e. the SL side was being tested), never from profit.
_LIVE_POSITION = None   # dict(direction, entry_level, last_unrealized_pnl)


def _record_production_stop() -> None:
    """
    Fail-safe: poll Bybit once. If our tracked live position has vanished, record
    the stop in market memory ONLY if the last observed unrealized PnL was
    negative (SL side) — a profitable exit is a win, not a rejection. NEVER
    raises and NEVER blocks the scheduler: every failure path is a silent no-op.
    """
    global _LIVE_POSITION
    if _LIVE_POSITION is None:
        return
    mem = _get_market_memory()
    if mem is None:
        return
    try:
        from bybit_executor import get_open_position
        pos = get_open_position()
        if pos is None or not float(pos.get("size", 0) or 0) > 0:
            # Position gone. Only a stop-out if the last poll showed a loss.
            last_pnl = _LIVE_POSITION.get("last_unrealized_pnl")
            if last_pnl is not None and last_pnl < 0:
                mem.record_stop(_LIVE_POSITION["direction"],
                                float(_LIVE_POSITION["entry_level"]))
            _LIVE_POSITION = None
        else:
            # Still open: refresh the tracked entry level + unrealized PnL.
            avg = pos.get("avgPrice")
            if avg is not None:
                _LIVE_POSITION["entry_level"] = float(avg)
            upnl = pos.get("unrealisedPnl") or pos.get("unrealizedPnl")
            if upnl is not None:
                try:
                    _LIVE_POSITION["last_unrealized_pnl"] = float(upnl)
                except Exception:
                    pass
    except Exception:
        pass
from trading_engine.execution   import ExecutionPlanner
from trading_engine.config      import OPPORTUNITY as OPTY, DECISION as DCFG, PERCEPTION as PCFG
from trading_engine import utils as U

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
HYDRATION_INTERVAL_S = 5 * 60   # 5 minutes — background context hydration (1H/4H/5M/15M)
POST_CLOSE_BUFFER_S  = 5        # Wait this long after a 15M candle closes before fetching it
STALE_RETRY_DELAY_S  = 5        # If the provider hasn't published the new candle yet, retry once after this delay
# Session window removed — analysis runs for the full forex market week (24/5).
# is_market_hours() in bybit_connector.py governs when the loop is active.

# ─── BOT STATE (shared with Gradio dashboard) ─────────────────────────────────

class BotState:
    """
    Thread-safe shared state between the bot loop and the Gradio UI.
    The Gradio app reads from this — it never writes.
    """
    def __init__(self):
        self._lock = threading.RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self.status              = "STARTING"
            self.last_hydration      = None      # datetime
            self.last_signal_time    = None      # datetime of last new signal bar
            self.last_signal_bar_time = None     # exact signal candle identity
            self.last_15m_bar        = None      # datetime of last processed 15M close
            self.current_signal      = None      # dict or None
            self.current_exec_plan   = None      # ExecutionPlan dict or None
            self.recent_signals      = []        # list of last 20 DISTINCT signal bars (newest first)
            self.error_count         = 0
            self.session_date        = None      # date of current session
            self.bars_analyzed_today = 0
            self.data_freshness      = {}        # tf → datetime
            self.last_order_result   = None      # last Bybit execution result
            self.last_analysis_15m   = None      # 15M trigger bar for the last analysis run

    # ── Thread-safe accessors ────────────────────────────────────────────────

    def set_status(self, s: str):
        with self._lock: self.status = s

    def record_hydration(self, freshness: dict):
        with self._lock:
            self.last_hydration  = datetime.now(timezone.utc)
            self.data_freshness  = freshness

    def record_signal(self, signal: dict, exec_plan_dict: dict,
                      is_new_bar: bool = True, trigger_15m: Optional[datetime] = None):
        """
        Update current signal and optionally append to signal history.

        Args:
            signal:         The trade dict from the engine.
            exec_plan_dict: Execution plan dict.
            is_new_bar:     True when the SELECTED BAR has changed since the last
                            recorded history entry.  False = same bar re-confirmed
                            by a new 15M candle close (update current display only,
                            do NOT spam history with duplicates).
            trigger_15m:    The 15M bar close that triggered this analysis cycle.
        """
        with self._lock:
            now = datetime.now(timezone.utc)
            # Store fresh snapshots, not references that another pipeline
            # stage could mutate after the UI/notification handoff.
            self.current_signal    = dict(signal)
            self.current_exec_plan = dict(exec_plan_dict)
            self.last_analysis_15m = trigger_15m

            if is_new_bar:
                # New bar selected — record in history and update signal timestamp
                signal_bar_time = signal.get("bar_time")
                self.last_signal_time = signal_bar_time
                self.last_signal_bar_time = signal_bar_time
                entry = {
                    **self.current_signal,
                    "exec_plan":    dict(self.current_exec_plan),
                    "received_at":  now,
                    "trigger_15m":  trigger_15m,
                }
                self.recent_signals = [entry] + self.recent_signals[:19]

        # ── SURE-FIRE RELAY TRIGGER ───────────────────────────────────────────
        # The AtlasSignals Relay backend is the source of truth. The instant a
        # signal enters bot state (scheduled 15M cycle OR the manual Analyse
        # button), relay it to the backend IMMEDIATELY — before execution
        # planning, before anything else can fail. Fire-and-forget on a daemon
        # thread: delivery can never block the engine or UI. Duplicate keys are
        # deduped inside signal_relay (in-flight + last-delivered guards) and
        # the backend's UNIQUE idempotency_key makes any re-send a safe 409.
        if signal is not None and os.environ.get("ATLAS_SERVERLESS_TICK") != "1":
            try:
                from signal_relay import relay_signal_async
                # Shallow copy — the cycle mutates the trade dict in place later
                # (same defensive pattern as the state snapshots above).
                relay_signal_async(dict(signal))
            except Exception as e:
                logger.error(f"[Relay] Could not launch async relay: {e}")
        elif signal is not None:
            logger.info("[Relay] Serverless tick owns relay delivery synchronously; async handoff deferred.")

    def clear_signal(self, trigger_15m: Optional[datetime] = None):
        """
        Explicitly clear the current signal when the engine finds no valid trade
        for the current session.  Keeps recent_signals history intact.
        """
        with self._lock:
            self.current_signal    = None
            self.current_exec_plan = None
            self.last_analysis_15m = trigger_15m

    def record_15m_bar(self, bar_time: datetime, bars_today: int):
        with self._lock:
            self.last_15m_bar        = bar_time
            self.bars_analyzed_today = bars_today

    def record_order_result(self, result: dict):
        with self._lock:
            self.last_order_result = result

    def increment_errors(self):
        with self._lock: self.error_count += 1

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status":              self.status,
                "last_hydration":      self.last_hydration,
                "last_signal_time":    self.last_signal_time,
                "last_signal_bar_time": self.last_signal_bar_time,
                "last_15m_bar":        self.last_15m_bar,
                "current_signal":      self.current_signal,
                "current_exec_plan":   self.current_exec_plan,
                "recent_signals":      list(self.recent_signals),
                "error_count":         self.error_count,
                "session_date":        self.session_date,
                "bars_analyzed_today": self.bars_analyzed_today,
                "data_freshness":      dict(self.data_freshness),
                "last_order_result":   self.last_order_result,
                "last_analysis_15m":   self.last_analysis_15m,
            }


# Module-level singleton — imported by app.py
bot_state = BotState()

# Track the 15M bar time of the last completed analysis (used to detect new 15M closes)
_last_analyzed_bar: Optional[datetime] = None

# Track the bar_time of the signal that was last appended to recent_signals.
# Used to detect whether the engine selected a DIFFERENT bar vs. re-confirming the same one.
_last_signal_bar_time: Optional[object] = None   # pandas Timestamp or datetime

# A scheduled refresh and the manual Gradio Analyse button must not run the
# engine concurrently against different cache snapshots.
_ANALYSIS_LOCK = threading.RLock()
_PIPELINE_LOCK = threading.RLock()


# ─── DATA LOADING (live-mode wrapper) ────────────────────────────────────────

def _load_live_data() -> Optional[tuple]:
    """
    Load all four TF DataFrames from cache and run the engine pipeline.
    Returns (df_15m_processed, htf_slope_series) or None on failure.

    This is the live equivalent of backtest.prepare_data() — it calls
    the EXACT same engine functions in the EXACT same order.
    """
    cache = get_cache_paths()

    # ── 1. Load 15M and 1H ────────────────────────────────────────────────────
    path_15m = cache.get("15min")
    path_1h  = cache.get("1h")

    if not path_15m or not Path(path_15m).exists():
        logger.error("[Engine] 15M cache missing — cannot run analysis.")
        return None
    if not path_1h or not Path(path_1h).exists():
        logger.error("[Engine] 1H cache missing — cannot run analysis.")
        return None

    try:
        df_15m = load_csv(path_15m)
        df_1h  = load_csv(path_1h)
    except Exception as e:
        logger.error(f"[Engine] Failed to load OHLCV: {e}")
        return None

    # ── CONTEXT WINDOWS (shared with the backtest) ───────────────────────────
    # One spec for live and backtest: trading_engine/live_context.CONTEXT.
    # 15M is loaded with warm-up history so the features on the first bar the
    # selector sees are not warm-up-degraded, then trimmed to the analysis
    # window right after perception/regime are built.
    try:
        from trading_engine.live_context import CONTEXT as _CTX
        df_15m = df_15m.tail(_CTX["primary_warmup_bars"]).copy()
        df_1h  = df_1h.tail(_CTX["h1_bars"]).copy()
        logger.info(
            f"[Engine] Context window: 15M warm-up {len(df_15m)} -> "
            f"{_CTX['primary_bars']}, 1H {len(df_1h)}, 4H {_CTX['h4_bars']}, "
            f"5M {_CTX['m5_bars']} bars."
        )
    except Exception as e:
        logger.warning(f"[Engine] Context trim skipped: {e} — full cache context.")

    logger.info(
        f"[Engine] Data fetched: 15M={len(df_15m)} bars "
        f"({df_15m.index[0]} → {df_15m.index[-1]}), "
        f"1H={len(df_1h)} bars ({df_1h.index[0]} → {df_1h.index[-1]})"
    )

    if len(df_15m) < PCFG["warmup_bars"]:
        logger.warning(f"[Engine] Insufficient 15M bars: {len(df_15m)} < {PCFG['warmup_bars']}")
        return None

    # ── 2. Perception layer ───────────────────────────────────────────────────
    logger.info("[Engine] Building perception layer ...")
    df_15m = build_perception(df_15m)

    # ── 3. Regime layer ───────────────────────────────────────────────────────
    logger.info("[Engine] Building regime layer ...")
    df_15m = build_regime(df_15m)
    # selector window — identical to the backtest's tail(primary_bars)
    try:
        from trading_engine.live_context import CONTEXT as _CTX
        if len(df_15m) > _CTX["primary_bars"]:
            df_15m = df_15m.tail(_CTX["primary_bars"]).reset_index(drop=True)
    except Exception:
        pass

    # ── 4. MTF context (4H + 5M) ─────────────────────────────────────────────
    path_4h = cache.get("4h")
    path_5m = cache.get("5min")

    df_4h = None
    df_5m = None
    if path_4h and Path(path_4h).exists() and path_5m and Path(path_5m).exists():
        try:
            from trading_engine.mtf import MultiTimeframeEngine
            df_4h = pd.read_csv(path_4h)
            df_5m = pd.read_csv(path_5m)
            for _df in (df_4h, df_5m):
                if "datetime" in _df.columns:
                    _df["datetime"] = pd.to_datetime(_df["datetime"], utc=True)
                    # CACHE-DEDUP (Sep 27, parity with backtest loader): day
                    # caches can carry duplicate timestamps with stale values
                    # (sep18 5m/15m did). A dup row poisons the last-closed-bar
                    # join and the 5M structure stack. Keep the FIRST row
                    # (backtest loader semantics), sort ascending.
                    _df.drop_duplicates(subset="datetime", keep="first", inplace=True)
                    _df.sort_values("datetime", inplace=True)
                    _df.reset_index(drop=True, inplace=True)
            # 3-day rolling context on HTF/5M too (same parity rule).  Sort
            # BEFORE tail: fetched caches are newest-first, so tail() on the
            # raw frame kept the OLDEST 18 4H bars and starved the spine.
            try:
                from trading_engine.live_context import CONTEXT as _CTX
                _h4b, _m5b = _CTX["h4_bars"], _CTX["m5_bars"]
            except Exception:
                _h4b, _m5b = 24, 864
            df_4h = df_4h.tail(_h4b).copy()
            df_5m = df_5m.tail(_m5b).copy()

            mtf           = MultiTimeframeEngine()
            # Include 1H for APA continuation model (htf retracement detection)
            _df_1h_for_mtf = df_1h.copy() if df_1h is not None else df_4h
            tf_processed  = mtf.preprocess({"4H": df_4h, "1H": _df_1h_for_mtf, "15M": df_15m, "5M": df_5m})
            df_15m        = mtf.align_to_primary(df_15m, tf_processed)
            n_mtf_cols    = sum(1 for c in df_15m.columns if c.startswith("mtf_"))
            logger.info(f"[Engine] MTF: {n_mtf_cols} context columns attached (4H + 1H + 5M).")
        except Exception as e:
            logger.warning(f"[Engine] MTF skipped: {e} — continuing without MTF context.")
    else:
        logger.warning("[Engine] 4H or 5M cache missing — running without MTF context.")

    # ── 5. HTF slope context ─────────────────────────────────────────────────
    logger.info("[Engine] Computing HTF slope ...")
    htf_slope = _compute_htf_slope(df_15m, df_1h)

    # Match the parity path's structural context before any CRT/APA or
    # candidate-selection consumer runs. The spine reads only closed bars and
    # rewrites dir_bias/mkt_mode at the source, so existing paths can share
    # the same trend, leg, and exhaustion read instead of falling back to a
    # different live-only regime estimate.
    try:
        from trading_engine.trend_spine import attach_trend_spine
        df_15m = attach_trend_spine(df_15m, df_1h, df_4h, df_5m)
        _up = int((df_15m["mkt_mode"] == "TREND_UP").sum())
        _dn = int((df_15m["mkt_mode"] == "TREND_DOWN").sum())
        logger.info("[Engine] Structural trend spine: TREND_UP %d / "
                    "TREND_DOWN %d / RANGE %d bars.",
                    _up, _dn, len(df_15m) - _up - _dn)
    except Exception as e:
        logger.warning("[Engine] Trend spine skipped: %s — existing regime read retained.", e)

    # ── 6. ENHANCEMENT LAYER (CRT + MSNR + strict SMC + HTF-Open bias) ──────
    # Phase 2 upgrade — additive opportunistic layer. Builds the narrative /
    # SMC-zone / CRT / HTF-Open columns once per refresh; select_daily_trade
    # consumes them (additive score terms, target refinement, execution hints)
    # with full baseline fallback. If anything fails, the engine degrades to
    # the untouched baseline (same behaviour as before this upgrade).
    try:
        from trading_engine import enhancement as _E
        if _E.enabled():
            _h4 = None
            if df_4h is not None and not df_4h.empty:
                _h4 = df_4h.copy()
                _tc = "datetime" if "datetime" in _h4.columns else _h4.columns[0]
                _h4[_tc] = pd.to_datetime(_h4[_tc], utc=True)
                _h4 = _h4.set_index(_tc).sort_index()
            _m5 = None
            if df_5m is not None and not df_5m.empty:
                _m5 = df_5m.copy()
                _t5 = "datetime" if "datetime" in _m5.columns else _m5.columns[0]
                _m5[_t5] = pd.to_datetime(_m5[_t5], utc=True)
                _m5 = _m5.set_index(_t5).sort_index()
            _registry = None
            try:
                from trading_engine.key_level_registry import KeyLevelRegistry
                _registry = KeyLevelRegistry(max_levels=200, max_age_bars=500)
            except ImportError:
                pass
            _E.build_enhancement(df_15m, _h4, _m5, htf_slope, registry=_registry)
            # Store registry at module level for select_daily_trade
            global _REGISTRY
            _REGISTRY = _registry
            _n_enh = sum(1 for c in df_15m.columns
                         if c.startswith(("htf4", "crt_", "narr", "narrative",
                                          "nb_", "na_")))
            logger.info(f"[Engine] Enhancement layer: {_n_enh} columns attached "
                        f"(CRT+MSNR+SMC+HTF-Open).")
            if _registry is not None:
                logger.info(f"[Engine] Key-Level Registry: {_registry.get_level_count_by_type()}")
    except Exception as e:
        logger.warning(f"[Engine] Enhancement layer skipped: {e} — baseline engine.")

    return df_15m, htf_slope


def _compute_htf_slope(df_primary: pd.DataFrame, df_htf: pd.DataFrame) -> pd.Series:
    """Legacy HTF slope chain — one implementation, shared with the backtest."""
    from trading_engine.live_context import compute_htf_slope
    return compute_htf_slope(df_primary, df_htf)


# ─── SIGNAL GENERATION ────────────────────────────────────────────────────────

def _run_session_analysis(
    df: pd.DataFrame,
    htf_slope_series: pd.Series,
    analysis_bar_idx: Optional[int] = None,
) -> Optional[dict]:
    """
    Full-rolling-context analysis anchored to the latest completed 15M bar.

    DECISION TIMING
    ───────────────
    The final selection is always pinned to ``analysis_bar_idx`` (the latest
    closed 15M candle) via the three-pass selector in select_daily_trade.
    No signal is ever generated from an incomplete bar.

    CONTEXT WINDOW
    ──────────────
    The ENTIRE post-warmup rolling dataset (up to 4 000 15M bars) is used as
    the scoring pool instead of scoping to "today only".  This means:

      • Perception, regime, MTF, and HTF slope features are already built over
        the full rolling window — this function simply exposes all of that
        accumulated context to the three-pass selector.
      • The analysis_bar_idx constraint anchors the decision to the newest bar.
      • The bot generates a fresh signal on every 15M close without losing
        context at UTC midnight or at the start of a sparse day.

    WHY NOT "TODAY ONLY"
    ────────────────────
    The previous calendar-date scope caused signal dropouts at UTC midnight:
    0 bars "today" → warmup guard fails → engine returns None → no signal.
    The full rolling context removes that blind spot.  The engine now behaves
    like the backtester (full accumulated context) but with a live decision
    trigger on the newest completed candle.
    """
    warmup_bars  = OPTY.get("min_bars_before_selection", 8)
    total_warmup = PCFG["warmup_bars"]

    if "datetime" not in df.columns:
        df = df.reset_index()

    # ── Full rolling scoring pool — not just today's bars ─────────────────────
    # The perception/regime/MTF features on every row of df were already
    # computed over the full rolling window.  We pass all post-warmup rows to
    # the scorer so the engine has complete accumulated context for each bar it
    # evaluates.  The analysis_bar_idx argument to select_daily_trade then
    # constrains the three selection passes to the latest completed candle.
    all_idxs = [i for i in range(len(df)) if i >= total_warmup]

    if not all_idxs:
        logger.info("[Engine] Insufficient history for warm-up — no signal.")
        return None

    if len(all_idxs) < warmup_bars:
        logger.info(
            f"[Engine] Only {len(all_idxs)} post-warmup bars — "
            f"need {warmup_bars}. Waiting."
        )
        return None

    # ── HTF slope: median over the most recent ~1 day (96 15M bars) ──────────
    # Using a short recent window keeps the slope representative of current
    # market conditions rather than a 40-day aggregate of the full cache.
    recent_n    = min(96, len(all_idxs))
    recent_idxs = all_idxs[-recent_n:]
    day_htf     = float(htf_slope_series.iloc[recent_idxs].median())                   if recent_idxs else 0.5

    # ── Build records for every post-warmup bar ────────────────────────────────
    day_records = []
    for i in all_idxs:
        dt = df["datetime"].iloc[i]
        day_records.append(dict(
            bar_idx        = i,
            bar_time       = dt,
            main_regime    = str(df["main_regime"].iloc[i]),
            sub_classifier = str(df["sub_classifier"].iloc[i]),
            regime_score   = float(df["regime_score"].iloc[i]),
            session_label  = str(df["session_label"].iloc[i])
                             if "session_label" in df.columns else "default",
        ))

    today      = datetime.now(timezone.utc).date()
    bars_today = sum(
        1 for r in day_records
        if pd.to_datetime(r["bar_time"]).date() == today
    )
    logger.info(
        f"[Engine] Context pool: {len(day_records)} bars total "
        f"({bars_today} from today {today}). "
        f"HTF slope (recent {recent_n} bars): {day_htf:.3f}"
    )
    if analysis_bar_idx is not None:
        boundary_time = df["datetime"].iloc[analysis_bar_idx]
        logger.info(
            f"[Engine] Latest completed 15M boundary: idx={analysis_bar_idx} "
            f"time={boundary_time} close={df['close'].iloc[analysis_bar_idx]}"
        )

    trade = select_daily_trade(
        day_records      = day_records,
        df               = df,
        htf_slope_pct    = day_htf,
        analysis_bar_idx = analysis_bar_idx,
        memory           = _get_market_memory(),
        registry         = _REGISTRY,
    )

    if trade is None:
        logger.info("[Engine] No trade selected for this cycle.")
        return None

    logger.info(
        f"[Engine] Signal generated: {trade['direction']} @ {trade['entry_price']:.2f} "
        f"| score={float(trade.get('opportunity_score') or 0.0):.3f} | tier={trade.get('setup_tier','?')} "
        f"| bar_time={trade.get('bar_time')}"
    )
    return trade


def _latest_analysis_boundary(
    df: pd.DataFrame,
    trigger_15m: Optional[datetime],
) -> tuple[Optional[int], Optional[object]]:
    """
    Resolve the analysis boundary from the freshly loaded primary frame.

    The cache pointer is only a trigger.  The DataFrame loaded after hydration
    is the source of truth passed to the engine, so the signal cannot be built
    from a stale pre-hydration object or an older selected setup.
    """
    if df.empty:
        return None, None
    if "datetime" in df.columns:
        times = pd.to_datetime(df["datetime"], utc=True)
    else:
        times = pd.to_datetime(pd.Series(df.index), utc=True)

    latest_idx = int(len(df) - 1)
    latest_time = times.iloc[latest_idx]
    logger.info(
        f"[Engine] Latest completed 15M boundary from refreshed DataFrame: "
        f"idx={latest_idx} time={latest_time} close={df['close'].iloc[latest_idx]}"
    )
    if trigger_15m is not None and pd.Timestamp(latest_time) != pd.Timestamp(trigger_15m):
        logger.warning(
            f"[Engine] Trigger/cache boundary mismatch: trigger={trigger_15m} "
            f"dataframe_latest={latest_time}; using dataframe latest."
        )
    return latest_idx, latest_time


def _count_today_bars(df: pd.DataFrame) -> int:
    """Count bars in today's session for display purposes."""
    try:
        today = datetime.now(timezone.utc).date()
        if "datetime" not in df.columns:
            df = df.reset_index()
        df["_date"] = pd.to_datetime(df["datetime"]).dt.date
        return int((df["_date"] == today).sum())
    except Exception:
        return 0


# ─── BYBIT DEMO EXECUTION (fail-safe) ────────────────────────────────────────

def _execute_signal_on_bybit(signal: dict, exec_plan_dict: dict) -> None:
    """
    Submit the signal as a live order to Bybit demo account.
    COMPLETELY FAIL-SAFE — any error is caught and logged.
    This function NEVER raises, NEVER blocks, and NEVER affects
    the analysis loop, backend relay, or dashboard updates.
    """
    try:
        from bybit_executor import submit_order
        result = submit_order(signal, exec_plan_dict)
        bot_state.record_order_result(result)
        if result.get("success"):
            # ITER_34: track the live order so the scheduler can detect the
            # stop-out and mark the zone hot (persistent memory feed).
            global _LIVE_POSITION
            _LIVE_POSITION = {
                "direction":   signal.get("direction"),
                "entry_level": (signal.get("crt_entry_level")
                                 or signal.get("entry_price")),
            }
            logger.info(
                f"[Executor] ✅ Order placed on Bybit {result.get('mode','?')} | "
                f"orderId={result.get('order_id')} | {signal.get('direction')} "
                f"@ {signal.get('entry_price')}"
            )
        else:
            logger.warning(
                f"[Executor] ⚠️ Order not placed: {result.get('message')} — "
                "signal and backend relay unaffected."
            )
    except Exception as e:
        logger.error(f"[Executor] Unexpected error — skipping execution: {e}")


# ─── MAIN BOT LOOP ────────────────────────────────────────────────────────────

_exec_planner = ExecutionPlanner()


def _signals_same_bar(bar_time_a, bar_time_b) -> bool:
    """
    Compare two bar_time values (pandas Timestamp, datetime, or string).
    Returns True if they represent the same candle start time.
    """
    if bar_time_a is None and bar_time_b is None:
        return True
    if bar_time_a is None or bar_time_b is None:
        return False
    # Normalise to pandas Timestamp for reliable comparison
    try:
        ts_a = pd.Timestamp(bar_time_a)
        ts_b = pd.Timestamp(bar_time_b)
        return ts_a == ts_b
    except Exception:
        return str(bar_time_a) == str(bar_time_b)


def _run_analysis_cycle(trigger_15m: Optional[datetime] = None):
    """
    Full analysis cycle triggered on each new 15M candle close.

    Loads data → runs pipeline → generates signal → compares to last signal →
    updates state → executes on Bybit → relays to the AtlasSignals backend
    (source of truth).

    Execution and backend relay are both completely fail-safe: neither can
    ever block or alter the analysis itself.
    """
    with _PIPELINE_LOCK:
        with _ANALYSIS_LOCK:
            _run_analysis_cycle_locked(trigger_15m)


def _run_analysis_cycle_locked(trigger_15m: Optional[datetime] = None):
    """Run one analysis cycle while the caller holds ``_ANALYSIS_LOCK``."""
    global _last_analyzed_bar, _last_signal_bar_time

    bot_state.set_status("ANALYSING")
    logger.info("=" * 72)
    logger.info(
        f"[Loop] New 15M candle closed — running full analysis pipeline "
        f"| trigger bar: {trigger_15m}"
    )

    try:
        # ── [1] Load and hydrate market data ─────────────────────────────────
        logger.info("[Engine] Loading market data from cache ...")
        result = _load_live_data()
        if result is None:
            bot_state.set_status("DATA_ERROR")
            bot_state.increment_errors()
            logger.error("[Engine] Data loading failed — skipping analysis cycle.")
            return

        df, htf_slope = result

        # The freshly loaded DataFrame is the source of truth for the
        # analysis boundary.  The cache pointer only caused the cycle; never
        # let a trigger timestamp or an older selected setup choose the bar.
        analysis_bar_idx, analysis_bar_time = _latest_analysis_boundary(
            df, trigger_15m
        )
        if analysis_bar_idx is None:
            bot_state.set_status("DATA_ERROR")
            bot_state.increment_errors()
            logger.error("[Engine] Refreshed 15M DataFrame is empty.")
            return

        # ── [2] Run session analysis ──────────────────────────────────────────
        logger.info("[Engine] Analysis started ...")
        trade = _run_session_analysis(
            df,
            htf_slope,
            analysis_bar_idx=analysis_bar_idx,
        )
        logger.info("[Engine] Analysis completed.")

        if trade is None:
            # No valid trade for the current session (warmup or truncated session)
            logger.info(
                "[Engine] No signal for this cycle — clearing stale current_signal "
                "so UI does not display an outdated result."
            )
            bot_state.clear_signal(trigger_15m=analysis_bar_time)
            bot_state.record_15m_bar(analysis_bar_time,
                                     bars_today=_count_today_bars(df))
            bot_state.set_status("MONITORING")
            logger.info("[Engine] UI state updated (no signal).")
            _last_analyzed_bar = analysis_bar_time
            _persist_market_memory()
            return

        # ── [3] Detect whether the engine selected a NEW bar ─────────────────
        trade_bar_time = trade.get("bar_time")
        if not _signals_same_bar(trade_bar_time, analysis_bar_time):
            logger.error(
                f"[Engine] STALE SIGNAL REJECTED — selected bar={trade_bar_time} "
                f"but refreshed analysis boundary={analysis_bar_time}"
            )
            bot_state.clear_signal(trigger_15m=analysis_bar_time)
            bot_state.record_15m_bar(
                analysis_bar_time,
                bars_today=_count_today_bars(df),
            )
            _last_analyzed_bar = analysis_bar_time
            bot_state.set_status("DATA_ERROR")
            return

        is_new_bar = not _signals_same_bar(trade_bar_time, _last_signal_bar_time)

        if is_new_bar:
            logger.info(
                f"[Engine] ✅ Signal BAR CHANGED — new bar: {trade_bar_time} "
                f"(was: {_last_signal_bar_time})"
            )
        else:
            logger.info(
                f"[Engine] ⟳ Signal bar UNCHANGED — same bar re-confirmed: {trade_bar_time} "
                f"| direction={trade['direction']} @ {trade.get('entry_price', 0):.2f}"
            )

        logger.info(
            f"[Engine] Signal: {trade['direction']} @ {trade.get('entry_price', 0):.2f} "
            f"| score={trade['opportunity_score']:.3f} | tier={trade.get('setup_tier', '?')} "
            f"| regime={trade.get('sub_classifier', '?')}"
        )

        # ── [4] Build execution plan ──────────────────────────────────────────
        exec_plan   = _exec_planner.plan(trade, df)
        exec_plan_d = exec_plan.to_dict()

        # The selector's final gate already validated the order type against
        # the live close (a MARKET quote IS the close; off-close levels are
        # LIMIT/STOP). The plan is advisory: never let it relabel an honest
        # gated order as MARKET on an off-market level (Oct 30 live report).
        _gated_kind = str(trade.get("execution_type",
                                    trade.get("exec_kind", ""))).upper()
        trade["plan_execution_type"] = exec_plan.execution_type
        if _gated_kind not in ("MARKET", "LIMIT", "STOP"):
            trade["execution_type"] = exec_plan.execution_type
            trade["exec_kind"] = exec_plan.execution_type
        trade["r_prob"]         = exec_plan.retracement_prob
        trade["c_prob"]         = exec_plan.continuation_prob
        trade["exec_reasoning"] = exec_plan.reasoning

        # ── [5] Update shared state ───────────────────────────────────────────
        latest_15m = analysis_bar_time
        bot_state.record_signal(
            trade,
            exec_plan_d,
            is_new_bar=is_new_bar,
            trigger_15m=latest_15m,
        )
        bot_state.record_15m_bar(latest_15m, bars_today=_count_today_bars(df))
        logger.info(
            f"[Engine] UI state updated | is_new_bar={is_new_bar} "
            f"| trigger_15m={latest_15m}"
        )

        # ── [6] Signal-only deployment ────────────────────────────────────────
        # ExecutionPlanner above describes the recommended order type for the
        # signal payload; the HF Space must not submit or poll venue orders.
        # Keep broker execution local to the research/backtest environment.

        # ── [7] Relay — fired at signal-generation time ───────────────────────
        # The backend relay now happens inside BotState.record_signal (above),
        # the moment the signal enters state — BEFORE execution planning, so
        # nothing downstream can ever prevent delivery. No separate call needed
        # here; duplicate re-triggers are deduped by signal_relay.

        # ── [8] Advance state guards ─────────────────────────────────
        if is_new_bar:
            _last_signal_bar_time = trade_bar_time
        _last_analyzed_bar = latest_15m
        bot_state.set_status("SIGNAL_ACTIVE")
        _persist_market_memory()

    except Exception as e:
        logger.error(f"[Engine] Analysis cycle failed: {e}\n{traceback.format_exc()}")
        bot_state.increment_errors()
        bot_state.set_status("ERROR")


def _hydration_cycle():
    """
    5-minute data hydration cycle.
    Fetches fresh candles — Bybit first, Twelve Data fallback (XAUUSD FX CFD).
    Does NOT run analysis — only updates data.
    Returns data freshness info.
    """
    with _PIPELINE_LOCK:
        bot_state.set_status("HYDRATING")
        logger.info("[Hydration] Refreshing market data (Bybit XAUUSD → Twelve Data fallback) ...")

        try:
            cache_results = update_all_caches()
            freshness = {}
            for tf, path in cache_results.items():
                if path and Path(path).exists():
                    df = pd.read_csv(path, usecols=["datetime"])
                    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
                    latest = df["datetime"].max().to_pydatetime()
                    freshness[tf] = latest
                    logger.info(f"[Hydration] {tf}: latest bar after refresh={latest}")

            bot_state.record_hydration(freshness)
            logger.info(
                "[Hydration] Done. Freshness: "
                + " | ".join(
                    f"{k}: {v.strftime('%Y-%m-%d %H:%M') if v else 'N/A'}"
                    for k, v in freshness.items()
                )
            )
            return freshness

        except Exception as e:
            logger.error(f"[Hydration] Failed: {e}")
            bot_state.increment_errors()
            return {}


def _next_15m_boundary_utc(now: datetime) -> datetime:
    """
    Return the next 15-minute UTC candle-close boundary strictly after `now`.

    Boundaries fall on :00, :15, :30, :45 of every hour, UTC. This is computed
    from wall-clock time directly (not from cache contents) so the trigger
    fires at a precise, predictable instant regardless of hydration timing.
    """
    epoch = now.replace(hour=0, minute=0, second=0, microsecond=0)
    minutes_elapsed = (now - epoch).total_seconds() / 60.0
    next_slot_minutes = (int(minutes_elapsed // 15) + 1) * 15
    return epoch + timedelta(minutes=next_slot_minutes)


def _fetch_finalized_15m_candle() -> Optional[datetime]:
    """
    Fetch the just-closed 15M candle (Bybit primary, Twelve Data fallback —
    both go through bybit_connector.update_cache, which tries Bybit first and
    automatically falls back to Twelve Data on failure)
    and merge it into the rolling 15M cache. Returns the latest bar timestamp
    in the cache after the fetch, or None if the Bybit fetch failed entirely.
    """
    path = update_cache("15min")
    if not path:
        logger.error("[Scheduler] 15M fetch FAILED on both Bybit and Twelve Data — cache not updated.")
        return None
    latest = get_latest_closed_15m_bar_time()
    logger.info(f"[Scheduler] 15M fetch OK | latest bar in cache after fetch: {latest}")
    return latest


def _handle_15m_close(expected_close: datetime):
    """
    Executed once per 15M boundary, POST_CLOSE_BUFFER_S seconds after that
    boundary. Fetches the freshly closed candle, confirms the rolling cache
    actually advanced (guards against a provider that hasn't published the
    candle yet), and only then runs the full engine pipeline on the newest
    completed bar.
    """
    global _last_analyzed_bar

    with _PIPELINE_LOCK:
        prior_bar = _last_analyzed_bar
        logger.info(
            f"[Scheduler] Fetching newly closed 15M candle | expected_close={expected_close.isoformat()} "
            f"| previously analyzed bar={prior_bar}"
        )

        current_15m = _fetch_finalized_15m_candle()

        new_bar_available = (
            current_15m is not None
            and (prior_bar is None or current_15m > prior_bar)
        )

        if not new_bar_available:
            logger.warning(
                f"[Scheduler] Cache did not advance past {prior_bar} after the buffered fetch "
                f"(expected close={expected_close.isoformat()}, got={current_15m}) — "
                f"provider may still be settling the candle. Retrying once after {STALE_RETRY_DELAY_S}s ..."
            )
            time.sleep(STALE_RETRY_DELAY_S)
            current_15m = _fetch_finalized_15m_candle()
            new_bar_available = (
                current_15m is not None
                and (prior_bar is None or current_15m > prior_bar)
            )
            if not new_bar_available:
                logger.error(
                    f"[Scheduler] Still no new 15M candle after retry (latest={current_15m}) — "
                    "skipping this cycle rather than analysing stale/incomplete data."
                )
                bot_state.increment_errors()
                return

        logger.info(f"[Scheduler] ✅ New 15M candle confirmed in cache: {current_15m}")

        if not is_market_hours():
            logger.info(
                "[Scheduler] Market closed (weekend gap) — skipping analysis, advancing bar pointer."
            )
            _last_analyzed_bar = current_15m
            bot_state.set_status("MARKET_CLOSED")
            return

        logger.info(f"[Scheduler] Analysis start | trigger 15M bar={current_15m}")
        _run_analysis_cycle(trigger_15m=current_15m)
        logger.info(f"[Scheduler] Analysis end | trigger 15M bar={current_15m}")


def run_15m_trigger_loop():
    """
    Precision scheduler for the 15M signal trigger — runs forever in its own
    background thread, independent of the general hydration cadence.

    For every 15-minute UTC boundary:
      1. Sleep until exactly that boundary (computed from wall-clock time).
      2. Wait an additional POST_CLOSE_BUFFER_S seconds so the exchange/data
         provider has finished publishing the candle.
      3. Fetch the finalized candle and confirm the cache advanced.
      4. Run the full multi-timeframe engine pipeline on the newest bar.

    This is the ONLY place that triggers signal analysis. The 5-minute
    hydration loop (`_hydration_loop`) only refreshes cache freshness for
    context — it never triggers analysis, so there is exactly one analysis
    attempt per 15M candle, timed precisely 5 seconds after close.
    """
    global _last_analyzed_bar

    logger.info("[Scheduler] 15M trigger loop starting ...")

    # Seed _last_analyzed_bar so the first tick detects the *next* new close,
    # not the stale bar left over from a previous run/restart.
    _last_analyzed_bar = get_latest_closed_15m_bar_time()
    logger.info(f"[Scheduler] Seeded last-analyzed 15M bar: {_last_analyzed_bar}")

    while True:
        try:
            now = datetime.now(timezone.utc)
            boundary = _next_15m_boundary_utc(now)
            wait_s = (boundary - now).total_seconds()
            logger.info(
                f"[Scheduler] UTC now={now.strftime('%Y-%m-%d %H:%M:%S')} | "
                f"next 15M close expected at {boundary.strftime('%H:%M:%S')} UTC | "
                f"sleeping {wait_s:.1f}s"
            )
            if wait_s > 0:
                time.sleep(wait_s)

            close_reached_at = datetime.now(timezone.utc)
            logger.info(
                f"[Scheduler] 15M candle close reached: {boundary.strftime('%H:%M:%S')} UTC "
                f"(actual wake={close_reached_at.strftime('%H:%M:%S.%f')[:-3]} UTC) — "
                f"starting {POST_CLOSE_BUFFER_S}s post-close buffer"
            )
            time.sleep(POST_CLOSE_BUFFER_S)
            buffer_end_at = datetime.now(timezone.utc)
            logger.info(
                f"[Scheduler] Post-close buffer complete at "
                f"{buffer_end_at.strftime('%H:%M:%S.%f')[:-3]} UTC — proceeding to fetch"
            )

            # Record any stop-out from the PREVIOUS cycle's live order BEFORE
            # the new analysis runs, so the zone-hot guard is up to date when
            # the next signal is generated.
            try:
                _record_production_stop()
            except Exception:
                pass
            _handle_15m_close(expected_close=boundary)

        except Exception as e:
            logger.error(f"[Scheduler] Unexpected error in 15M trigger loop: {e}\n{traceback.format_exc()}")
            bot_state.increment_errors()
            bot_state.set_status("ERROR")
            time.sleep(5)  # Short back-off, then resume the boundary schedule


def _hydration_loop():
    """
    Background context-hydration loop — runs forever, independent of the 15M
    trigger loop. Keeps all four timeframe caches (15M/1H/4H/5M) fresh every
    HYDRATION_INTERVAL_S so the engine always has current HTF/precision
    context available, but this loop NEVER triggers analysis itself.
    """
    logger.info("[Hydration] Background hydration loop starting ...")
    while True:
        try:
            loop_start = time.monotonic()
            _hydration_cycle()
            elapsed = time.monotonic() - loop_start
            sleep_s = max(0, HYDRATION_INTERVAL_S - elapsed)
            logger.info(f"[Hydration] Cycle done in {elapsed:.1f}s — sleeping {sleep_s:.0f}s ...")
            time.sleep(sleep_s)
        except Exception as e:
            logger.error(f"[Hydration] Unexpected error: {e}\n{traceback.format_exc()}")
            bot_state.increment_errors()
            time.sleep(30)  # Back-off before retry


def start_bot_in_background() -> threading.Thread:
    """
    Start the hydration loop and the 15M trigger scheduler as background
    daemon threads. Called once from app.py at startup. Returns the hydration
    loop thread (kept for backward-compat with callers that hold a reference
    to "the" bot thread).
    """
    bot_state.set_status("STARTING")

    # Initial hydration, synchronously, before threads spin up, so the very
    # first analysis cycle has data to work with.
    try:
        _hydration_cycle()
    except Exception as e:
        logger.error(f"[Startup] Initial hydration failed: {e}")

    bot_state.set_status("MONITORING")

    # Background context hydration (15M/1H/4H/5M freshness, no analysis)
    t_hydration = threading.Thread(target=_hydration_loop, name="HydrationLoop", daemon=True)
    t_hydration.start()
    logger.info(f"[Loop] Hydration loop started in background thread: {t_hydration.name}")

    # Precision 15M-close + 5s-buffer signal trigger (the only analysis trigger)
    t_trigger = threading.Thread(target=run_15m_trigger_loop, name="15MTriggerLoop", daemon=True)
    t_trigger.start()
    logger.info(f"[Loop] 15M trigger loop started in background thread: {t_trigger.name}")

    return t_hydration


# ─── MANUAL TRIGGER (button press from Gradio) ────────────────────────────────

def manual_analyse() -> dict:
    """
    Triggered by the "Analyse Now" button in the Gradio UI.
    Runs a single on-demand analysis cycle against current cached data.
    Returns a snapshot of the result.
    """
    logger.info("[Manual] Manual analysis triggered via UI button.")
    # A manual analysis must use the same fresh-data contract as the
    # scheduled loop; otherwise the button can intentionally reproduce the
    # stale-cache symptom the live pipeline is designed to prevent.
    _hydration_cycle()
    current_15m = get_latest_closed_15m_bar_time()
    _run_analysis_cycle(trigger_15m=current_15m)
    return bot_state.snapshot()


def manual_fetch() -> dict:
    """
    Triggered by the "Fetch Data" button in the Gradio UI.
    Refreshes all cache files — Bybit first, Twelve Data fallback.
    Returns freshness info.
    """
    logger.info("[Manual] Manual data fetch triggered via UI button.")
    _hydration_cycle()
    return bot_state.snapshot()
