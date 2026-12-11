"""
app.py — AtlasSignals Gradio Dashboard.

Hugging Face Space entry point for the XAU/USD live trading bot.

Dashboard shows:
  • Live bot status, market hours, data freshness
  • Current signal (entry, SL, TP, confidence, regime, order type)
  • Signal history (last 10)
  • Manual Fetch / Analyse / Refresh buttons
  • Auto-refreshes every 30 seconds
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import gradio as gr
import pandas as pd

# ─── PATH SETUP ───────────────────────────────────────────────────────────────
_ROOT = Path(__file__).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ─── ENV VARS ─────────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─── LOGGING ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("atlas_app")

# ─── START BOT ────────────────────────────────────────────────────────────────
from live_bot import bot_state, manual_analyse, manual_fetch, start_bot_in_background
from signal_relay import resolve_display_direction

_bot_thread = start_bot_in_background()
logger.info("AtlasSignals bot started.")

# ─── STARTUP CONFIG DIAGNOSTIC ────────────────────────────────────────────────
# Fail loudly at boot if the backend relay cannot possibly deliver signals.
# HF Spaces inject secrets ONLY at container boot, so a missing var here is
# permanent for this process. The first log lines must make that obvious —
# otherwise every signal cycle quietly logs "not configured" and the backend
# never receives anything (the silent failure we are guarding against).
_webhook_url    = os.environ.get("ATLAS_WEBHOOK_URL", "").strip()
_webhook_secret = os.environ.get("WEBHOOK_SECRET", "").strip()
if _webhook_url and _webhook_secret:
    logger.info(
        "⚡ [Config] Signal relay configured — ATLAS_WEBHOOK_URL=%s (WEBHOOK_SECRET: %d chars)",
        _webhook_url,
        len(_webhook_secret),
    )
    # Sanity check: the relay's webhook lives at /webhooks/signal. A wrong
    # path (e.g. /signal) makes the backend return 404 for every signal.
    if not _webhook_url.rstrip("/").endswith("/webhooks/signal"):
        logger.error(
            "🚨 [Config] ATLAS_WEBHOOK_URL does not end with /webhooks/signal — "
            "the backend will return 404 for every signal. Expected e.g. "
            "https://atlassignals-relay.vercel.app/webhooks/signal (current: %s)",
            _webhook_url,
        )
else:
    logger.error(
        "🚨 [Config] ATLAS_WEBHOOK_URL / WEBHOOK_SECRET MISSING — signals will "
        "generate but will NOT reach the AtlasSignals backend. Add both as Space "
        "Secrets (Settings → Variables and secrets) and restart the Space."
    )

# ─── MARKET HOURS HELPER ──────────────────────────────────────────────────────
from bybit_connector import is_market_hours

# ─── STATUS CONFIG ────────────────────────────────────────────────────────────

STATUS_EMOJI = {
    "STARTING":       "🟡",
    "HYDRATING":      "🔵",
    "ANALYSING":      "🔄",
    "MONITORING":     "🟢",
    "SIGNAL_ACTIVE":  "📊",
    "MARKET_CLOSED":  "🌙",
    "OUT_OF_SESSION": "🌙",   # legacy alias
    "DATA_ERROR":     "🔴",
    "ERROR":          "🔴",
}

DIRECTION_EMOJI = {
    "LONG":  "📈 LONG  (BUY)",
    "SHORT": "📉 SHORT (SELL)",
    "BUY":   "📈 LONG  (BUY)",
    "SELL":  "📉 SHORT (SELL)",
}

TIER_LABEL = {
    "A": "🔵 Tier A — Full size",
    "B": "🟡 Tier B — Reduced",
    "C": "🟠 Tier C — Minimum",
}

ORDER_EMOJI = {
    "MARKET": "🟢 MARKET",
    "LIMIT":  "🔵 LIMIT",
    "STOP":   "🔴 STOP",
}


# ─── FORMAT HELPERS ───────────────────────────────────────────────────────────

def _fmt_time(dt: Optional[datetime]) -> str:
    if dt is None:
        return "—"
    if hasattr(dt, "strftime"):
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    return str(dt)[:16] + " UTC"


def _fmt_price(v) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.2f}"
    except Exception:
        return str(v)


def _rr_str(signal: Optional[dict]) -> str:
    if not signal:
        return "—"
    entry = float(signal.get("entry_price", 0))
    sl    = float(signal.get("stop_loss", 0))
    tp    = float(signal.get("take_profit", 0))
    sd    = abs(entry - sl)
    td    = abs(entry - tp)
    if sd == 0:
        return "—"
    return f"1:{td/sd:.1f}"


def _exec_plan(signal_entry: dict) -> dict:
    ep = signal_entry.get("exec_plan")
    if isinstance(ep, dict):
        return ep
    return {}


# ─── DASHBOARD RENDER ─────────────────────────────────────────────────────────

def render_dashboard():
    """Called on every auto-refresh or button click."""
    snap   = bot_state.snapshot()
    signal = snap.get("current_signal")
    plan   = snap.get("current_exec_plan") or {}
    status = snap.get("status", "UNKNOWN")
    errors = snap.get("error_count", 0)
    logger.info(
        "[UI] state refreshed | status=%s analysis_bar=%s signal_bar=%s history=%d",
        status,
        snap.get("last_analysis_15m"),
        snap.get("last_signal_bar_time"),
        len(snap.get("recent_signals", [])),
    )

    # ── Market / status block ────────────────────────────────────────────────
    emoji       = STATUS_EMOJI.get(status, "⚪")
    now_utc     = datetime.now(timezone.utc)
    now_str     = now_utc.strftime("%H:%M UTC")
    market_open = is_market_hours()
    market_str  = "🟢 **OPEN** — 24/5 forex" if market_open else "🌙 **CLOSED** — weekend gap"

    # ── Execution status ─────────────────────────────────────────────────────
    order_result = snap.get("last_order_result")
    if order_result:
        order_ok   = order_result.get("success", False)
        order_id   = order_result.get("order_id", "—")
        order_msg  = order_result.get("message", "—")
        order_mode = order_result.get("mode", "demo")
        exec_line  = (
            f"| 🟢 Last order | `{order_id}` ({order_mode}) |"
            if order_ok else
            f"| 🔴 Last order | {order_msg} |"
        )
    else:
        exec_line = "| 🔘 Execution | `No orders placed yet` |"

    last_analysis_15m = snap.get("last_analysis_15m")
    _relay_ok = bool(
        os.environ.get("ATLAS_WEBHOOK_URL", "").strip()
        and os.environ.get("WEBHOOK_SECRET", "").strip()
    )
    relay_str = "🟢 configured" if _relay_ok else "🚨 **MISSING — signals not sent to backend**"
    status_md = (
        f"### {emoji} Status: **{status}**\n\n"
        f"| | |\n|---|---|\n"
        f"| 🕐 Server time | `{now_str}` |\n"
        f"| 📅 Market | {market_str} |\n"
        f"| 📡 Backend relay | {relay_str} |\n"
        f"| 🔄 Last hydration | `{_fmt_time(snap.get('last_hydration'))}` |\n"
        f"| 📦 Last 15M bar | `{_fmt_time(snap.get('last_15m_bar'))}` |\n"
        f"| 🔍 Last analysis trigger | `{_fmt_time(last_analysis_15m)}` |\n"
        f"| 📊 Last new signal bar | `{_fmt_time(snap.get('last_signal_time'))}` |\n"
        f"| ⚠️ Errors | `{errors}` |\n"
        f"{exec_line}\n"
    )

    # ── Data freshness ───────────────────────────────────────────────────────
    fresh = snap.get("data_freshness", {})
    fresh_rows = "\n".join(
        f"| `{tf}` | `{_fmt_time(t)}` |"
        for tf, t in [
            ("15min", fresh.get("15min")),
            ("1h",    fresh.get("1h")),
            ("4h",    fresh.get("4h")),
            ("5min",  fresh.get("5min")),
        ]
    )
    freshness_md = (
        "### 📡 Data Freshness\n\n"
        "| Timeframe | Latest bar |\n|---|---|\n"
        + fresh_rows
    )

    # ── Current signal ───────────────────────────────────────────────────────
    if signal:
        # Presentation guard: display the direction the finalized Entry/SL/TP
        # geometry actually represents — never a stale engine label.
        direction = resolve_display_direction(signal)
        dir_label = DIRECTION_EMOJI.get(direction, direction)
        tier      = signal.get("setup_tier", "?")
        score     = float(signal.get("opportunity_score", 0))
        regime    = signal.get("sub_classifier", signal.get("main_regime", "?"))
        exec_type = plan.get("execution_type", signal.get("execution_type", "MARKET"))
        r_prob    = float(plan.get("retracement_prob", signal.get("r_prob", 0.5)))
        c_prob    = float(plan.get("continuation_prob", signal.get("c_prob", 0.5)))

        flags = []
        if signal.get("exhaustion_flipped"):
            flags.append("⚡ Direction flipped (exhaustion override)")
        if signal.get("exhaustion_detected"):
            flags.append("⚠️ Exhaustion detected")
        flag_block = "\n".join(f"| | {f} |" for f in flags)

        signal_md = (
            f"### 📊 Current Signal\n\n"
            f"| | |\n|---|---|\n"
            f"| Direction | **{dir_label}** |\n"
            f"| Entry | `{_fmt_price(signal.get('entry_price'))}` |\n"
            f"| Stop Loss | `{_fmt_price(signal.get('stop_loss'))}` |\n"
            f"| Take Profit | `{_fmt_price(signal.get('take_profit'))}` |\n"
            f"| Risk:Reward | `{_rr_str(signal)}` |\n"
            f"| Confidence | `{min(100, int(score*100))}%` |\n"
            f"| Regime | `{regime}` |\n"
            f"| Order Type | {ORDER_EMOJI.get(exec_type, exec_type)} |\n"
            f"| Tier | {TIER_LABEL.get(tier, tier)} |\n"
            f"| R-Prob | `{r_prob:.0%}` retracement |\n"
            f"| C-Prob | `{c_prob:.0%}` continuation |\n"
            f"| Bar time | `{_fmt_time(signal.get('bar_time'))}` |\n"
            + flag_block
        )
    else:
        signal_md = (
            "### 📊 Current Signal\n\n"
            "*No signal yet for the current session.*\n\n"
            "The engine scores every 15M bar continuously while the market is open. "
            "A signal will appear here and be relayed to the AtlasSignals backend when a qualifying setup is detected."
        )

    # ── Signal history ───────────────────────────────────────────────────────
    recent = snap.get("recent_signals", [])
    if recent:
        rows = []
        for s in recent[:10]:
            ep    = _exec_plan(s)
            etype = ep.get("execution_type", s.get("execution_type", "?"))
            rows.append({
                "Time":   _fmt_time(s.get("bar_time"))[:16],
                "Dir":    "▲ BUY" if resolve_display_direction(s) == "BUY" else "▼ SELL",
                "Entry":  _fmt_price(s.get("entry_price")),
                "SL":     _fmt_price(s.get("stop_loss")),
                "TP":     _fmt_price(s.get("take_profit")),
                "Score":  f"{float(s.get('opportunity_score', 0)):.2f}",
                "Tier":   s.get("setup_tier", "?"),
                "Order":  etype,
                "Regime": str(s.get("sub_classifier", "?"))[:18],
            })
        history_df = pd.DataFrame(rows)
    else:
        history_df = pd.DataFrame(
            columns=["Time", "Dir", "Entry", "SL", "TP", "Score", "Tier", "Order", "Regime"]
        )

    return status_md, freshness_md, signal_md, history_df


# ─── BUTTON HANDLERS ──────────────────────────────────────────────────────────

def handle_fetch():
    manual_fetch()
    return render_dashboard()


def handle_analyse():
    manual_analyse()
    return render_dashboard()


def handle_refresh():
    return render_dashboard()


# ─── GRADIO UI ────────────────────────────────────────────────────────────────

_CSS = """
.status-card   { background: #0d1117; border: 1px solid #30363d;
                 border-radius: 8px; padding: 12px; }
.signal-card   { background: #0d1117; border: 1px solid #ffd700;
                 border-radius: 8px; padding: 14px; }
.fresh-card    { background: #0d1117; border: 1px solid #30363d;
                 border-radius: 8px; padding: 10px; }
footer         { display: none !important; }
"""

with gr.Blocks(title="AtlasSignals — XAU/USD Live Bot") as demo:

    gr.HTML("""
    <div style="
        background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
        border: 1px solid #ffd700;
        border-radius: 12px;
        padding: 20px 24px 14px;
        margin-bottom: 4px;
    ">
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
            <span style="font-size:28px;">⚡</span>
            <div>
                <h1 style="margin:0; font-size:22px; color:#ffd700; font-weight:700;">
                    AtlasSignals
                </h1>
                <p style="margin:0; font-size:13px; color:#8b949e;">
                    XAU/USD Live Trading Bot — ITER_32 Opportunity Scoring Engine
                </p>
            </div>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px; font-size:12px; color:#c9d1d9;">
            <span style="background:#161b22; border:1px solid #30363d;
                         border-radius:20px; padding:3px 10px;">
                💹 XAU/USD
            </span>
            <span style="background:#161b22; border:1px solid #30363d;
                         border-radius:20px; padding:3px 10px;">
                🕐 24/5 — Full Forex Week
            </span>
            <span style="background:#161b22; border:1px solid #30363d;
                         border-radius:20px; padding:3px 10px;">
                📊 15M Candle Signals
            </span>
            <span style="background:#161b22; border:1px solid #30363d;
                         border-radius:20px; padding:3px 10px;">
                📡 Signal Relay
            </span>
            <span style="background:#161b22; border:1px solid #30363d;
                         border-radius:20px; padding:3px 10px;">
                🤖 @Atlas_sign_albot
            </span>
        </div>
    </div>
    """)

    # ── Control buttons ──────────────────────────────────────────────────────
    with gr.Row():
        btn_fetch   = gr.Button("📡 Fetch Data",   variant="secondary", size="sm")
        btn_analyse = gr.Button("🔍 Analyse Now",  variant="primary",   size="sm")
        btn_refresh = gr.Button("🔄 Refresh",       variant="secondary", size="sm")

    # ── Main panels ──────────────────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=1):
            status_md    = gr.Markdown("Loading...", elem_classes=["status-card"])
            freshness_md = gr.Markdown("Loading...", elem_classes=["fresh-card"])

        with gr.Column(scale=2):
            signal_md = gr.Markdown("Loading...", elem_classes=["signal-card"])

    # ── History ──────────────────────────────────────────────────────────────
    gr.Markdown("### 📋 Signal History (last 10)")
    _empty_history = pd.DataFrame(
        columns=["Time", "Dir", "Entry", "SL", "TP", "Score", "Tier", "Order", "Regime"]
    )
    history_table = gr.DataFrame(value=_empty_history, interactive=False, wrap=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    gr.HTML("""
    <div style="
        margin-top: 16px;
        padding: 12px 16px;
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 8px;
        font-size: 12px;
        color: #8b949e;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    ">
        <span>
            <b style="color:#c9d1d9;">Engine:</b> ITER_32 Dynamic Opportunity Scoring &nbsp;|&nbsp;
            <b style="color:#c9d1d9;">Data:</b> Bybit V5 → Twelve Data fallback &nbsp;|&nbsp;
            <b style="color:#c9d1d9;">TF:</b> 15M / 1H / 4H / 5M &nbsp;|&nbsp;
            <b style="color:#c9d1d9;">Session:</b> 24/5 forex market hours
        </span>
        <a href="https://atlas-digital-systems.lovable.app/"
           target="_blank"
           style="color:#ffd700; text-decoration:none; font-weight:600;">
            ⚡ ATLAS DIGITAL SYSTEMS
        </a>
    </div>
    """)

    # ── Wiring ───────────────────────────────────────────────────────────────
    _outputs = [status_md, freshness_md, signal_md, history_table]

    gr.Timer(value=30).tick(fn=handle_refresh, outputs=_outputs)
    btn_fetch.click(fn=handle_fetch,    outputs=_outputs)
    btn_analyse.click(fn=handle_analyse, outputs=_outputs)
    btn_refresh.click(fn=handle_refresh, outputs=_outputs)
    demo.load(fn=handle_refresh,        outputs=_outputs)


# ─── LAUNCH ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        show_error=True,
    )
