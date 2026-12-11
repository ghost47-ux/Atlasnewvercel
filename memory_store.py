"""
memory_store.py — Durable MarketMemory persistence for serverless ticks.

PROBLEM
=======
The original HF Space runs live_bot.py inside ONE long-lived process, so the
module-level MarketMemory singleton naturally persists across every 15M cycle.
On Vercel, each tick is (at best) a warm function instance: /tmp survives warm
invocations, but any cold start reconstructs a BLANK MarketMemory — the engine
forgets every fired CRT event, every hot zone, and every losing-streak guard.
Consequences: CRT zones re-fire (duplicate orders), stopped zones re-offer,
and the engine repeats directions the market just rejected. All of the
continuation discipline that makes the engine behave like the backtest is
lost between cold starts.

SOLUTION — two-tier persistence
===============================
L1 (fast, warm path): /tmp/atlas-memory.json — survives warm invocations,
   zero network cost. Read on process start, written after every cycle.
L2 (durable, cold-start path): Supabase `bybit_bot_memory` table (env: ATLAS_MEMORY_TABLE) — a single
   row per bot identity holding the serialized memory. Read once on cold
   start (only when L1 misses), written after every cycle that produced or
   consumed memory. This is the same DB the relay already uses, so no new
   infrastructure is introduced.

Serialization
-------------
MarketMemory holds only JSON-safe primitives (dicts, lists, str/int/float/
bool) plus two sets (_fired_events) and a lazily-created ReentryEngine
(_reentry_engine). The ReentryEngine is rebuilt empty on restore — its
campaign state is derived from memory.candidates which IS serialized; losing
its internal counters on a cold start is acceptable (they re-accumulate
within one 15M cycle), whereas losing fired-events/hot-zones is not.

Env vars
--------
    SUPABASE_URL            — relay's Supabase project URL (optional; when
    SUPABASE_SERVICE_ROLE_KEY  absent, L2 is disabled and L1 alone is used)
    ATLAS_MEMORY_KEY        — row key, default "atlas-xauusd-fx-cfd"
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("atlas.memory")

# /tmp persists across warm invocations of the same function instance.
_L1_FILE = Path(os.environ.get("ATLAS_MEMORY_FILE", "/tmp/atlas-memory.json"))

# Supabase REST endpoints (no SDK dependency — plain HTTPS via requests,
# which is already a runtime dependency of signal_relay).
_SUPABASE_URL = (os.environ.get("SUPABASE_URL", "") or "").rstrip("/")
_SUPABASE_KEY = (os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "") or "")
_MEMORY_ROW_KEY = (os.environ.get("ATLAS_MEMORY_KEY", "") or "atlas-xauusd-fx-cfd")

_SAVE_COOLDOWN_S = 20          # throttle L2 writes (L1 writes are always cheap)
_last_l2_save_ts = 0.0
_MEMORY_TABLE = (os.environ.get("ATLAS_MEMORY_TABLE", "") or "bybit_bot_memory").strip("$")


def _l2_enabled() -> bool:
    return bool(_SUPABASE_URL and _SUPABASE_KEY)


# ─── Serialization ────────────────────────────────────────────────────────────

def serialize_memory(memory) -> dict:
    """MarketMemory → JSON-safe dict. Never raises on a valid memory."""
    data: dict[str, Any] = {}
    for attr in (
        "htf_bias", "candidates", "apa_candidates", "narrative", "narr_dir",
        "bar", "defect_log", "_bias_key", "_recent_stops", "_dir_outcomes",
        "_dir_blocked_until", "_campaign_entries", "_av_zone_history",
        # A/V zone campaigns are signal-thesis state, including whether a
        # pending unfilled setup was invalidated. Persist them across HF
        # cold starts so staged-limit retirement and re-arming stay coherent.
        "_av_zone_campaigns",
        # Pending recommendation validity/deduplication state must survive a
        # serverless cold start; it does not represent venue-order status.
        "_staged_limits", "last_bar_time",
    ):
        try:
            val = getattr(memory, attr)
            if val is not None:
                data[attr] = val
        except Exception:
            pass
    # Sets are not JSON-native — store as sorted lists.
    try:
        data["_fired_events"] = sorted(getattr(memory, "_fired_events", set()))
    except Exception:
        pass
    # _reentry_engine is intentionally NOT serialized (rebuilt empty on load).
    data["_version"] = 1
    data["_saved_at"] = time.time()
    return data


def _revive(obj: Any) -> Any:
    """Restore JSON round-tripped structures: lists → sets where expected."""
    if isinstance(obj, dict):
        return {k: _revive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_revive(v) for v in obj]
    return obj


def restore_memory(data: dict, memory) -> bool:
    """JSON dict → hydrate existing MarketMemory in place. Returns success."""
    if not isinstance(data, dict) or not data:
        return False
    try:
        for attr, val in data.items():
            if attr.startswith("_version") or attr.startswith("_saved_at"):
                continue
            if attr == "_fired_events":
                try:
                    memory._fired_events = set(val or [])
                except Exception:
                    pass
                continue
            if attr == "_reentry_engine":
                continue
            try:
                setattr(memory, attr, _revive(val))
            except Exception:
                pass
        return True
    except Exception as e:
        logger.warning("[Memory] Restore failed: %s", e)
        return False


# ─── L1: /tmp (warm invocations) ─────────────────────────────────────────────

def _l1_read() -> Optional[dict]:
    try:
        if _L1_FILE.exists():
            return json.loads(_L1_FILE.read_text("utf-8"))
    except Exception:
        pass
    return None


def _l1_write(data: dict) -> bool:
    try:
        _L1_FILE.parent.mkdir(parents=True, exist_ok=True)
        _L1_FILE.write_text(json.dumps(data, default=str), "utf-8")
        return True
    except Exception as e:
        logger.debug("[Memory] L1 write failed: %s", e)
        return False


# ─── L2: Supabase (durable across cold starts) ───────────────────────────────

def _l2_read() -> Optional[dict]:
    if not _l2_enabled():
        return None
    try:
        import requests
        url = f"{_SUPABASE_URL}/rest/v1/{_MEMORY_TABLE}"
        resp = requests.get(
            url,
            params={"key": f"eq.{_MEMORY_ROW_KEY}", "select": "memory"},
            headers={
                "apikey": _SUPABASE_KEY,
                "Authorization": f"Bearer {_SUPABASE_KEY}",
            },
            timeout=5,
        )
        if resp.status_code == 200:
            rows = resp.json()
            if rows and isinstance(rows[0].get("memory"), dict):
                return rows[0]["memory"]
        return None
    except Exception as e:
        logger.debug("[Memory] L2 read failed: %s", e)
        return None


def _l2_write(data: dict) -> bool:
    if not _l2_enabled():
        return False
    global _last_l2_save_ts
    try:
        import requests
        url = f"{_SUPABASE_URL}/rest/v1/{_MEMORY_TABLE}"
        payload = {
            "key": _MEMORY_ROW_KEY,
            "memory": data,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        resp = requests.post(
            url,
            json=payload,
            headers={
                "apikey": _SUPABASE_KEY,
                "Authorization": f"Bearer {_SUPABASE_KEY}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            },
            timeout=5,
        )
        if resp.status_code in (200, 201, 204):
            _last_l2_save_ts = time.time()
            return True
        logger.warning("[Memory] L2 write HTTP %s: %s", resp.status_code, resp.text[:200])
        return False
    except Exception as e:
        logger.warning("[Memory] L2 write failed: %s", e)
        return False


# ─── Public API ───────────────────────────────────────────────────────────────

def load_memory(memory) -> dict:
    """
    Hydrate `memory` from L1, falling back to L2 on a cold start.
    Returns {"source": "l1"|"l2"|"none", "fired_events": int}.
    """
    src = "none"
    data = _l1_read()
    if data and restore_memory(data, memory):
        src = "l1"
    else:
        data = _l2_read()
        if data and restore_memory(data, memory):
            src = "l2"
            # Warm L1 immediately so subsequent warm ticks skip the network.
            _l1_write(data)
    logger.info(
        "[Memory] Hydrated from %s | fired_events=%s candidates=%s",
        src, len(getattr(memory, "_fired_events", ()) or ()),
        len(getattr(memory, "candidates", ()) or ()),
    )
    return {"source": src, "fired_events": len(getattr(memory, "_fired_events", ()) or ())}


def save_memory(memory) -> None:
    """
    Persist memory to L1 always, and to L2 when the cooldown has elapsed
    (default 20s — one L2 write per tick at the 15M cadence is fine).
    Never raises.
    """
    try:
        data = serialize_memory(memory)
    except Exception as e:
        logger.warning("[Memory] Serialize failed: %s", e)
        return
    ok_l1 = _l1_write(data)
    ok_l2 = _l2_write(data)
    logger.info(
        "[Memory] Saved | l1=%s l2=%s fired_events=%s",
        ok_l1, ok_l2, len(data.get("_fired_events", [])),
    )
