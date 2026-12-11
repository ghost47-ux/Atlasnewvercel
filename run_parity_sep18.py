"""Sep 18, 2026 parity backtest — XAUUSD FX CFD, honest fills.

Points trading_engine.config at the freshly fetched Sep 18 CSVs (chart
discipline: this bot's own XAUUSD FX CFD chart only), then invokes the
demo-lineage run_parity harness (3-day context, one decision per closed
15M bar, relay-faithful fill simulation).
"""
import warnings
warnings.filterwarnings("ignore")
import os
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
import sys
sys.stdout.reconfigure(encoding="utf-8")

import trading_engine.config as C

# ── CHART DISCIPLINE: bind the engine to the fetched XAUUSD FX CFD files ─────
C.DATA_FILE_15MIN = "cache/sep18_15m.csv"
C.DATA_FILE_1H    = "cache/sep18_1h.csv"
C.DATA_FILE_4H    = "cache/sep18_4h.csv"
C.DATA_FILE_5MIN  = "cache/sep18_5m.csv"

from run_parity import run_parity

if __name__ == "__main__":
    run_parity("2026-09-18", "2026-09-18", "sep18_port")
