"""
signal_relay.py — AtlasSignals Relay webhook client (Hugging Face Space → Backend).

ROLE
====
The Hugging Face Space is the ANALYSIS ENGINE ONLY. It is NOT the source of
truth. The AtlasSignals Relay backend is the single source of truth for all
trading signals.

This module is the ONLY delivery path from the Space to the backend:

    1. receive the engine's completed signal dict (from live_bot._run_analysis_cycle_locked)
    2. map it into the canonical JSON event expected by the backend
       (see build_canonical_event / CANONICAL_FIELDS below)
    3. sign the exact request body with HMAC-SHA256 using WEBHOOK_SECRET
    4. POST it to ATLAS_WEBHOOK_URL with the `x-atlas-signature` header
    5. retry transient failures safely; never duplicate via a stable
       idempotency_key (the backend enforces uniqueness server-side too)
    6. log success/failure clearly and NEVER raise into the engine loop

DESIGN RULES
============
- This module NEVER modifies, inspects, or influences engine logic.
- It receives a fully-formed signal dict and forwards it as-is.
- Any failure (network, timeout, HTTP 4xx/5xx, missing config) is caught and
  logged — the engine, Bybit execution, and dashboard all continue normally.
  Delivery is best-effort with safe retries.

Idempotency
===========
The idempotency_key is derived from the signal's own content
(direction | entry | stop_loss | take_profit | bar_time). Re-sending the SAME
engine signal therefore always produces the SAME idempotency_key, so the
backend rejects duplicates (HTTP 409) and no signal is ever stored twice.
After a confirmed delivery (2xx or 409), the key is remembered locally so we
do not even re-send an identical signal during the same process lifetime.
If the backend was unreachable, nothing is remembered, so the next analysis
cycle naturally retries — and the backend's unique constraint still dedupes.

Env vars
========
    ATLAS_WEBHOOK_URL   — full URL of the backend webhook, e.g.
                          https://your-backend.vercel.app/webhooks/signal
    WEBHOOK_SECRET      — shared HMAC secret (MUST match the backend's
                          WEBHOOK_SECRET exactly)
    ANALYSIS_VERSION    — engine version tag on every event (default: ITER_32)
    ATLAS_SYMBOL        — symbol tag (default: XAU/USD)
    ATLAS_TIMEFRAME     — timeframe tag (default: 15M)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

import requests

try:
    import numpy as _np
except ImportError:  # numpy is only used to normalize engine scalars
    _np = None

logger = logging.getLogger(__name__)

# ─── CONFIGURATION (env-driven, no hardcoded secrets) ────────────────────────

SYMBOL          = os.environ.get("ATLAS_SYMBOL", "XAU/USD")
TIMEFRAME       = os.environ.get("ATLAS_TIMEFRAME", "15M")
ANALYSIS_VERSION = os.environ.get("ANALYSIS_VERSION", "ITER_32")

REQUEST_TIMEOUT_S = 10      # per HTTP attempt
MAX_ATTEMPTS      = 3       # total send attempts (1 initial + 2 retries)
RETRY_BACKOFF_S   = (1.0, 2.0)   # delay before retry #2 and #3

# Canonical fields the backend requires (from the webhook contract)
CANONICAL_FIELDS = (
    "signal_id",
    "symbol",
    "direction",
    "timeframe",
    "entry",
    "stop_loss",
    "take_profit",
    "confidence",
    "setup_name",
    "market_state",
    "analysis_version",
    "created_at",
    "idempotency_key",
)


def _get_webhook_url() -> str:
    return os.environ.get("ATLAS_WEBHOOK_URL", "").strip()


def _get_webhook_secret() -> str:
    return os.environ.get("WEBHOOK_SECRET", "").strip()


# ─── DIRECTION / GEOMETRY RECONCILIATION (presentation layer only) ──────────
#
# BUG CONTEXT: some engine paths (e.g. the narrative/flow confirmation flip in
# opportunity.py's CRT builder) reassign `direction` AFTER entry/SL/TP have
# already been computed from the original direction's wick geometry. The trade
# levels are correct; only the carried label is stale (e.g. Entry 4643.35 /
# SL 4647.56 / TP 4607.66 — a textbook SELL — labelled LONG→BUY).
# FIX SCOPE: presentation/output ONLY. We never touch the levels, scoring, or
# any engine calculation — we simply make the DISPLAYED direction reflect the
# finalized geometry everywhere it leaves this process.


def direction_from_geometry(entry: float, stop_loss: float,
                            take_profit: float) -> Optional[str]:
    """
    Derive the trade direction purely from finalized Entry/SL/TP geometry.

    BUY  : SL below entry AND TP above entry.
    SELL : SL above entry AND TP below entry.
    None : degenerate/ambiguous geometry (flat or crossed levels) — caller
           must fall back to the declared direction.
    """
    try:
        e  = float(entry)
        sl = float(stop_loss)
        tp = float(take_profit)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (e, sl, tp)):
        return None
    if sl < e < tp:
        return "BUY"
    if tp < e < sl:
        return "SELL"
    return None


def resolve_display_direction(signal: dict) -> str:
    """
    The single source of truth for the DISPLAYED direction of a signal.

    Trusts the finalized Entry/SL/TP geometry; falls back to the engine's
    declared `direction` field (LONG/SHORT → BUY/SELL) when geometry cannot
    be resolved (missing/degenerate levels). Never mutates the input dict and
    never touches the levels themselves.
    """
    geo = direction_from_geometry(
        signal.get("entry_price"),
        signal.get("stop_loss"),
        signal.get("take_profit"),
    )
    if geo is not None:
        return geo
    declared = str(signal.get("direction", "")).upper()
    return {"LONG": "BUY", "SHORT": "SELL"}.get(declared, declared)


def _as_float(signal: dict, key: str, default: Optional[float] = None) -> float:
    """Coerce a signal field to float. Raises ValueError if missing and no default."""
    value = signal.get(key)
    if value is None and default is not None:
        return float(default)
    if value is None:
        raise ValueError(f"missing required field: {key}")
    return float(value)


def _iso(value: Any) -> str:
    """Serialize a datetime/pandas.Timestamp to an ISO-8601 UTC string."""
    if hasattr(value, "isoformat"):
        dt = value
        # Normalize naive datetimes to UTC (assume engine emits UTC).
        if getattr(dt, "tzinfo", None) is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    return str(value)


def build_idempotency_key(signal: dict,
                          direction_override: Optional[str] = None) -> str:
    """
    Stable, content-derived key so the same engine signal can never create a
    duplicate backend record — even across process restarts or manual re-runs.

    `direction_override` lets build_canonical_event feed the geometry-
    reconciled direction in, so the stored key always matches what was
    actually relayed.
    """
    raw_dir = direction_override if direction_override else signal.get("direction", "")
    direction = str(raw_dir).upper()
    entry     = f"{_as_float(signal, 'entry_price', 0.0):.2f}"
    sl        = f"{_as_float(signal, 'stop_loss',   0.0):.2f}"
    tp        = f"{_as_float(signal, 'take_profit', 0.0):.2f}"
    bar_time  = _iso(signal.get("bar_time")) if signal.get("bar_time") is not None else "no-bar"
    raw       = f"{direction}|{entry}|{sl}|{tp}|{bar_time}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def build_canonical_event(signal: dict) -> dict:
    """
    Map the engine's trade dict into the backend's canonical signal event.

    Engine field            →  Canonical field
    ---------------------------  ---------------------
    direction (LONG/SHORT)   →  direction (BUY/SELL)
    entry_price              →  entry
    stop_loss                →  stop_loss
    take_profit              →  take_profit
    opportunity_score (0-1)  →  confidence (0-100)
    setup_scenario/tier      →  setup_name
    main_regime/sub_clf      →  market_state
    (generated)              →  signal_id (UUID)
    (generated)              →  created_at (ISO-8601 UTC)
    (content-derived)        →  idempotency_key

    Additional engine detail (tier, sweep, execution plan, regime labels…) is
    forwarded under "metadata" so nothing is lost and the backend can evolve
    without breaking the canonical shape.
    """
    declared_direction = str(signal.get("direction", "")).upper()
    direction = {"LONG": "BUY", "SHORT": "SELL"}.get(
        declared_direction, declared_direction
    )
    if direction not in ("BUY", "SELL"):
        raise ValueError(f"unrecognized signal direction: {signal.get('direction')!r}")

    entry = _as_float(signal, "entry_price")
    sl    = _as_float(signal, "stop_loss")
    tp    = _as_float(signal, "take_profit")

    # ── Presentation guard: the relayed/displayed direction MUST match the ──
    # finalized Entry/SL/TP geometry. Levels are authoritative and are never
    # modified here; only a stale direction label gets corrected.
    geo_direction = direction_from_geometry(entry, sl, tp)
    if geo_direction is not None and geo_direction != direction:
        logger.warning(
            "[Relay] Direction/geometry mismatch: declared %s but levels say %s "
            "(entry=%.2f sl=%.2f tp=%.2f). Displaying geometry-derived %s — "
            "trade levels untouched (presentation-only correction).",
            direction, geo_direction, entry, sl, tp, geo_direction,
        )
        direction = geo_direction

    score      = _as_float(signal, "opportunity_score", 0.0)
    confidence = max(0, min(100, int(round(score * 100))))

    setup_name = (
        str(signal.get("setup_scenario"))
        or str(signal.get("setup_tier"))
        or "OPPORTUNITY"
    )
    market_state = "{}/{}".format(
        signal.get("main_regime", "UNKNOWN"),
        signal.get("sub_classifier", "UNKNOWN"),
    )

    event = {
        "signal_id":        str(uuid.uuid4()),
        "symbol":           SYMBOL,
        "direction":        direction,
        "timeframe":        TIMEFRAME,
        "entry":            entry,
        "stop_loss":        sl,
        "take_profit":      tp,
        "confidence":       confidence,
        "setup_name":       setup_name,
        "market_state":     market_state,
        "analysis_version": ANALYSIS_VERSION,
        "created_at":       datetime.now(timezone.utc).isoformat(),
        "idempotency_key":  build_idempotency_key(
            signal, direction_override=direction
        ),
        # ── additive engine context (stored as raw_payload by the backend) ──
        "metadata": {
            "bar_time":           _iso(signal["bar_time"]) if signal.get("bar_time") is not None else None,
            "setup_tier":         str(signal.get("setup_tier", "")),
            "main_regime":        str(signal.get("main_regime", "")),
            "sub_classifier":     str(signal.get("sub_classifier", "")),
            "opportunity_score":  score,
            "position_size":      _json_safe(signal.get("position_size")),
            "tradeability":       _json_safe(signal.get("tradeability")),
            "execution_type":     str(signal.get("execution_type", "")),
            "r_prob":             _json_safe(signal.get("r_prob")),
            "c_prob":             _json_safe(signal.get("c_prob")),
            "sweep_type":         str(signal.get("sweep_type", "")),
            "sweep_reclaim":      bool(signal.get("sweep_reclaim", False)),
            "exhaustion_flipped": bool(signal.get("exhaustion_flipped", False)),
            "exhaustion_detected": bool(signal.get("exhaustion_detected", False)),
            "rejection_label":    str(signal.get("rejection_label", "")),
            "momentum_label":     str(signal.get("momentum_label", "")),
            "expansion_label":    str(signal.get("expansion_label", "")),
        },
    }
    return event


def _json_default(o: Any) -> Any:
    """
    JSON serializer fallback for non-native types.

    The engine emits numpy scalars (np.float64 / np.int64 / np.bool_) in its
    trade dict (e.g. r_prob, c_prob). Python's json module rejects them, so
    they are normalized here to native types.
    """
    if hasattr(o, "isoformat"):
        return _iso(o)
    if _np is not None:
        if isinstance(o, _np.integer):
            return int(o)
        if isinstance(o, _np.floating):
            return float(o)
        if isinstance(o, _np.bool_):
            return bool(o)
        if isinstance(o, _np.ndarray):
            return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _json_safe(value: Any) -> Any:
    """Coerce engine numerics (incl. numpy scalars) to native JSON-safe values."""
    if value is None or isinstance(value, (str, bool)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ─── SIGNING ─────────────────────────────────────────────────────────────────

def sign_payload(body_bytes: bytes, secret: str) -> str:
    """HMAC-SHA256 hex digest of the exact bytes being sent."""
    return hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()


# ─── DELIVERY ────────────────────────────────────────────────────────────────

# In-process duplicate guard: only set after a confirmed delivery (2xx or 409).
# CRITICAL: `_last_delivered_key` is ASSIGNED inside relay_signal() below, so it
# must be declared `global` there. Without that declaration Python treats it as
# a function-local and the first read raises UnboundLocalError — which silently
# killed every relay attempt (signals generated, never delivered).
_lock = threading.Lock()
_last_delivered_key: Optional[str] = None
_in_flight_keys: set = set()


def _send_once(url: str, body_bytes: bytes, signature: str, idem_key: str) -> tuple:
    """
    Single POST attempt. Returns (delivered: bool, reason: str).

    delivered=True  → backend accepted OR already had the signal (409).
    delivered=False → transient (retryable) or permanent (not retryable);
                      callers distinguish via the reason prefix.
    """
    headers = {
        "Content-Type":            "application/json",
        "x-atlas-signature":       signature,
        "x-atlas-idempotency-key": idem_key,
        "User-Agent":              "AtlasSignals-Space/1.0",
    }
    logger.info(
        "[Relay] POST attempt → %s | idempotency_key=%s signature=%s… | "
        "payload: entry=%s sl=%s tp=%s",
        url, idem_key, signature[:16],
        # Body is canonical JSON with sorted keys — safe to introspect cheaply:
        json.loads(body_bytes.decode("utf-8")).get("entry"),
        json.loads(body_bytes.decode("utf-8")).get("stop_loss"),
        json.loads(body_bytes.decode("utf-8")).get("take_profit"),
    )
    try:
        resp = requests.post(url, data=body_bytes, headers=headers, timeout=REQUEST_TIMEOUT_S)
    except requests.exceptions.Timeout:
        return False, "transient:timeout"
    except requests.exceptions.ConnectionError as e:
        return False, f"transient:connection_error: {type(e).__name__}"
    except Exception as e:
        return False, f"transient:request_error: {type(e).__name__}"

    status = resp.status_code
    snippet = resp.text[:300].replace("\n", " ")

    logger.info(
        "[Relay] HTTP exchange | url=%s method=POST sent_bytes=%d "
        "status=%d response_body=%r",
        url, len(body_bytes), status, snippet,
    )

    if 200 <= status < 300:
        return True, f"accepted:HTTP {status} ({snippet})"
    if status == 409:
        # Backend already holds this signal (idempotency) — considered delivered.
        return True, "duplicate:backend already has this signal (409)"
    if status == 429:
        # Rate limited — transient, retry with backoff.
        return False, "transient:HTTP 429 (rate limited)"
    if 400 <= status < 500:
        # Permanent rejection — retrying cannot help (bad signature, bad schema…).
        return False, f"permanent:HTTP {status} ({snippet})"
    return False, f"transient:HTTP {status} ({snippet})"


def relay_signal(signal: dict) -> dict:
    """
    Deliver one engine signal to the AtlasSignals backend.

    Returns a dict: {
        "delivered": bool,
        "reason":    str,
        "signal_id": str,        # canonical id of the event ("" on mapping failure)
        "idempotency_key": str,  # content-derived key ("" on mapping failure)
    }

    NEVER raises — the engine loop is never blocked by delivery.
    """
    global _last_delivered_key  # REQUIRED — assigned below; without this the
                                # duplicate guard crashes every single call.

    try:
        event = build_canonical_event(signal)
    except Exception as e:
        logger.error(f"[Relay] Could not build canonical event: {e} — signal skipped.")
        return {"delivered": False, "reason": f"mapping_error: {e}",
                "signal_id": "", "idempotency_key": ""}

    signal_id = event["signal_id"]
    idem_key  = event["idempotency_key"]

    # Local duplicate guard — identical signal already confirmed delivered, or
    # already being delivered by a concurrent trigger (dedupes the scheduled
    # cycle and the record_signal hook without double-POSTing).
    with _lock:
        if idem_key == _last_delivered_key:
            return {"delivered": True, "reason": "already delivered locally",
                    "signal_id": signal_id, "idempotency_key": idem_key}
        if idem_key in _in_flight_keys:
            return {"delivered": True, "reason": "already being delivered",
                    "signal_id": signal_id, "idempotency_key": idem_key}
        _in_flight_keys.add(idem_key)

    url = _get_webhook_url()
    secret = _get_webhook_secret()
    if not url or not secret:
        logger.warning(
            "[Relay] ATLAS_WEBHOOK_URL / WEBHOOK_SECRET not configured — signal NOT relayed."
        )
        with _lock:
            _in_flight_keys.discard(idem_key)
        return {"delivered": False, "reason": "ATLAS_WEBHOOK_URL/WEBHOOK_SECRET not configured",
            "signal_id": signal_id, "idempotency_key": idem_key}

    try:
        body_bytes = json.dumps(event, sort_keys=True, separators=(",", ":"),
                                default=_json_default).encode("utf-8")
        logger.info(
            "[Relay] Canonical event built | signal_id=%s symbol=%s direction=%s "
            "entry=%s sl=%s tp=%s confidence=%s setup=%s analysis_version=%s",
            signal_id, event["symbol"], event["direction"], event["entry"],
            event["stop_loss"], event["take_profit"], event["confidence"],
            event["setup_name"], event["analysis_version"],
        )
    except Exception as e:
        logger.error(f"[Relay] Could not serialize canonical event: {e} — signal skipped.")
        with _lock:
            _in_flight_keys.discard(idem_key)
        return {"delivered": False, "reason": f"serialization_error: {e}",
                "signal_id": signal_id, "idempotency_key": idem_key}
    signature = sign_payload(body_bytes, secret)

    try:
        last_reason = "unknown"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            delivered, reason = _send_once(url, body_bytes, signature, idem_key)
            last_reason = reason

            if delivered:
                with _lock:
                    _last_delivered_key = idem_key
                logger.info(
                    f"[Relay] ✅ signal {signal_id} relayed ({reason}) "
                    f"| {event['direction']} {event['symbol']} @ {event['entry']}"
                )
                return {"delivered": True, "reason": reason,
                        "signal_id": signal_id, "idempotency_key": idem_key}

            # Never retry permanent rejections (bad signature / schema / auth).
            if reason.startswith("permanent:"):
                break
            if attempt < MAX_ATTEMPTS:
                delay = RETRY_BACKOFF_S[min(attempt - 1, len(RETRY_BACKOFF_S) - 1)]
                logger.warning(f"[Relay] attempt {attempt}/{MAX_ATTEMPTS} failed ({reason}) — retrying in {delay}s")
                time.sleep(delay)

        logger.error(f"[Relay] ❌ signal {signal_id} NOT relayed after {MAX_ATTEMPTS} attempts: {last_reason}")
        return {"delivered": False, "reason": last_reason,
                "signal_id": signal_id, "idempotency_key": idem_key}
    finally:
        with _lock:
            _in_flight_keys.discard(idem_key)


def relay_signal_async(signal: dict) -> None:
    """
    Fire-and-forget delivery: relays `signal` on a daemon thread and returns
    immediately. The engine/UI never blocks on delivery — the POST happens the
    instant a new signal is generated, and the thread logs the outcome.

    This is the ONLY trigger used by the live bot (BotState.record_signal):
    every signal that enters the bot state is sent to the backend immediately.
    Duplicate keys are dropped by relay_signal's in-flight guard, and the
    backend's UNIQUE idempotency_key makes any re-send a safe 409.
    """
    def _worker() -> None:
        try:
            result = relay_signal(signal)
            if result.get("delivered"):
                logger.info(
                    f"[Relay] ✅ Async delivery confirmed ({result.get('reason', 'ok')})."
                )
            else:
                logger.warning(
                    f"[Relay] ⚠️ Async delivery NOT confirmed: {result.get('reason', 'unknown')}."
                )
        except Exception as e:  # absolute last resort — never escape the thread
            logger.error(f"[Relay] Async relay crashed: {e}")

    threading.Thread(target=_worker, name="RelayDelivery", daemon=True).start()


# ─── CLI SELF-TEST ───────────────────────────────────────────────────────────

def _sample_signal() -> dict:
    """A realistic synthetic engine signal for integration testing."""
    return {
        "direction": "LONG",
        "entry_price": 3365.42,
        "stop_loss": 3358.10,
        "take_profit": 3378.90,
        "opportunity_score": 0.84,
        "setup_tier": "A",
        "setup_scenario": "TIER_A_HIGH_QUALITY",
        "main_regime": "TRENDING_UP",
        "sub_classifier": "TRENDING",
        "bar_time": datetime(2026, 8, 7, 6, 15, tzinfo=timezone.utc),
        "sweep_type": "SSL_PDL",
        "sweep_reclaim": True,
        "exhaustion_flipped": False,
        "execution_type": "MARKET",
        "r_prob": 0.35,
        "c_prob": 0.65,
        "position_size": 2.0,
        "tradeability": 0.88,
    }


if __name__ == "__main__":
    import sys

    # python signal_relay.py [--test]   → send a synthetic signal through the
    # real webhook path and print the result (useful for verifying a local or
    # deployed backend without touching the engine).
    if "--test" in sys.argv:
        print(f"Relaying synthetic signal to: {_get_webhook_url() or '<not configured>'}")
        result = relay_signal(_sample_signal())
        print(json.dumps(result, indent=2))
    else:
        print(__doc__)
