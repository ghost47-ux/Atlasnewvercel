"""
api/analyze.py — AtlasSignals on Vercel: ONE analysis cycle per request.

Contract with cron-job.org (or any scheduler):
  GET /api/analyze  →  fetch fresh candles (quota-guarded), run exactly one
  engine analysis cycle on the latest closed 15M bar, and deliver any new
  signal to the AtlasSignals relay backend SYNCHRONOUSLY (serverless processes
  die when the response returns, so the daemon-thread relay used on the HF
  Space cannot be trusted here — the tick owns delivery, per the
  ATLAS_SERVERLESS_TICK contract in live_bot).

Idempotency: re-pings are safe. The engine re-analyzes the same closed bar and
signal_relay derives a content-based idempotency_key (direction | entry | SL |
TP | bar_time); the backend's UNIQUE constraint dedupes re-sends (409) and the
local last-delivered guard skips them entirely.

Env vars (set in the Vercel project):
  ATLAS_WEBHOOK_URL, WEBHOOK_SECRET   — relay delivery (required to send)
  SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY — cold-start memory hydration (optional)
  ATLAS_SERVERLESS_TICK               — forced to "1" here
  ATLAS_CACHE_DIR                     — forced to /tmp/atlas-cache here
"""
import os
import time
import logging

# ─── SERVERLESS CONTRACT (must be set before importing live_bot) ──────────────
os.environ["ATLAS_SERVERLESS_TICK"] = "1"
os.environ.setdefault("ATLAS_CACHE_DIR", "/tmp/atlas-cache")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")

from fastapi import FastAPI, Response           # noqa: E402
from fastapi.responses import JSONResponse      # noqa: E402

app = FastAPI(title="AtlasSignals Engine", docs_url=None, redoc_url=None)

_ENGINE = None  # lazy import cache: one cold start per instance, then warm


def _engine():
    global _ENGINE
    if _ENGINE is None:
        import live_bot as _lb   # noqa: F401  (heavy: trading_engine import)
        _ENGINE = _lb
    return _ENGINE


@app.get("/api/analyze")
def analyze():
    t0 = time.time()
    lb = _engine()
    result = {"ok": False, "elapsed_s": None}
    try:
        # 1) data hydration (quota-guarded: only refetches rolled-over bars)
        try:
            freshness = lb._hydration_cycle() or {}
            result["freshness"] = {k: str(v) for k, v in freshness.items()}
        except Exception as e:
            logging.getLogger("atlas_tick").error("hydration failed: %s", e)
            result["freshness_error"] = str(e)

        # 2) exactly one engine analysis cycle on the latest closed 15M bar
        lb._run_analysis_cycle()
        snap = lb.bot_state.snapshot()
        result["status"] = snap.get("status")
        result["last_analysis_15m"] = (str(snap.get("last_analysis_15m"))
                                       if snap.get("last_analysis_15m") else None)
        result["current_signal_bar"] = (str(snap.get("last_signal_bar_time"))
                                        if snap.get("last_signal_bar_time") else None)
        result["errors_total"] = snap.get("error_count")

        # 3) relay delivery — synchronous, the tick owns it on serverless
        sig = snap.get("current_signal")
        if sig:
            try:
                from signal_relay import relay_signal
                rr = relay_signal(dict(sig))
                result["relay"] = {"ok": rr.get("ok", rr.get("status")),
                                   "detail": str(rr)[:200]}
            except Exception as e:
                logging.getLogger("atlas_tick").error("relay failed: %s", e)
                result["relay"] = {"ok": False, "detail": str(e)}
        else:
            result["relay"] = {"ok": True, "detail": "no signal this bar"}

        result["ok"] = True
    except Exception as e:
        logging.getLogger("atlas_tick").exception("tick failed")
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        result["elapsed_s"] = round(time.time() - t0, 1)
    return JSONResponse(result, status_code=200)


@app.get("/api/health")
def health():
    """Cheap probe for cron-job.org — no engine run, no data fetch."""
    try:
        lb = _engine()
        snap = lb.bot_state.snapshot()
        return {"ok": True, "mode": "serverless-tick",
                "market_hours": lb.is_market_hours(),
                "status": snap.get("status"),
                "errors_total": snap.get("error_count")}
    except Exception as e:
        return {"ok": False, "error": str(e)}
