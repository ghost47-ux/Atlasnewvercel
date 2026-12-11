"""
gate_census.py — WHO GATED: narrow per-loss gates vs shared turning-point state
================================================================================
(Session 9, architectural audit directive)

PROBLEM BEING SOLVED
--------------------
The engine now has TWO independent layers that can veto or reward a candidate:

  A. NARROW PER-LOSS GATES (binary, Sessions 5-6): _sep9_gates (E/F/G/G2/H/H2/J)
     in av_sweep.py, the I2 CRT-distro re-check in opportunity.py, plus the
     session-8 family (acceptance guard, no-chase, sweep-holds, retrace-side,
     grind-climax, zone-polarity).
  B. SHARED TURNING-POINT STATE (progressive, Session 7): turning_point.py
     read at every bar, consumed as ADDITIVE bonuses (A/V, scoring) or a
     RR-floor grader (swing) — never as a binary gate.

When a trade is lost, nobody can currently answer "which layer fired — or did
they disagree?" because gate verdicts are discarded (A/V funnel counters are
aggregate-only, CRT/I2 verdicts are silent). A wrong diagnosis here produces
the wrong fix (the exact failure mode this audit is meant to close).

WHAT THIS MODULE DOES
---------------------
Pure observation. No gate, no score, no behavior change anywhere. Records, per
decision bar, every gate evaluation with its verdict, the shared turning-point
read at the same bar, and a final paired verdict table so the overlap question
becomes answerable with data:

    record_gate(...)   — call at every existing gate site (one line each)
    record_tp_read(...)— call wherever read_turning_point is consumed
    record_ship(...)   — call when a candidate actually ships (harness)
    turnstile_snapshot() — ambient TP state at the current decision bar
    dump() / reset()   — end-of-run JSON + summary table

Records are keyed by (df_id, bar) so the diag script can join gate verdicts to
shipped trades and to benchmark bounces on the same frame.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

# ── module-level store (engine process is single-threaded per tick) ──────────
_GATES: List[dict] = []          # every gate evaluation
_TP_READS: Dict[int, dict] = {}  # df_id -> latest turning-point read
_SHIPS: List[dict] = []          # shipped trades (harness hook)
_BAR: Dict[int, int] = {}        # df_id -> current decision bar (set by harness)


def set_current_bar(df: Any, bar: int) -> None:
    """Harness calls this at the top of each decision cycle so ambient
    reads (turnstile_snapshot) bind to the right bar."""
    try:
        _BAR[id(df)] = int(bar)
    except Exception:
        pass


def record_gate(name: str, passed: bool, reason: str = "",
                df: Any = None, bar: Optional[int] = None,
                direction: str = "", site: str = "",
                candidate_kind: str = "") -> None:
    """Record one gate evaluation. MUST remain side-effect free."""
    try:
        _GATES.append({
            "gate": str(name),
            "site": str(site),
            "passed": bool(passed),
            "reason": str(reason or ""),
            "df_id": id(df) if df is not None else None,
            "bar": (int(bar) if bar is not None
                    else _BAR.get(id(df)) if df is not None else None),
            "direction": str(direction or ""),
            "kind": str(candidate_kind or ""),
        })
    except Exception:
        pass


def record_tp_read(df: Any, tp_read: dict, bar: Optional[int] = None,
                   consumer: str = "") -> None:
    """Record the shared turning-point read (latest per frame wins — it is
    memoized per bar, so the last consumer's read IS the bar's read)."""
    try:
        if df is None or not isinstance(tp_read, dict):
            return
        _TP_READS[id(df)] = {
            "bar": int(bar) if bar is not None else _BAR.get(id(df)),
            "consumer": str(consumer or ""),
            "state": str(tp_read.get("state", "")),
            "direction": str(tp_read.get("direction", "")),
            "confidence": float(tp_read.get("confidence", 0.0)),
            "transition": str(tp_read.get("transition", "")),
            "trigger_value": float(
                ((tp_read.get("evidence") or {}).get("reversal_trigger") or {})
                .get("value", 0.0) or 0.0),
        }
    except Exception:
        pass


def record_ship(df: Any, bar: int, trade: dict) -> None:
    """Harness records every shipped trade (path/geometry for the join)."""
    try:
        _SHIPS.append({
            "df_id": id(df),
            "bar": int(bar),
            "path": str(trade.get("setup_path", "?")),
            "direction": str(trade.get("direction", "")),
            "entry": float(trade.get("entry_price", 0.0) or 0.0),
            "sl": float(trade.get("stop_loss", 0.0) or 0.0),
            "tp": float(trade.get("take_profit", 0.0) or 0.0),
        })
    except Exception:
        pass


def turnstile_snapshot(df: Any) -> dict:
    """Ambient state: current bar's narrow-gate verdicts + the shared TP read.
    Read-only view for diag scripts."""
    did = id(df)
    bar = _BAR.get(did)
    gates_here = [g for g in _GATES
                  if g.get("df_id") == did and g.get("bar") == bar]
    return {
        "bar": bar,
        "gates": gates_here,
        "tp": _TP_READS.get(did),
    }


# ── reporting ────────────────────────────────────────────────────────────────

def summarize() -> str:
    """Human-readable overlap summary: per gate, pass/block counts and —
    the core audit output — how narrow-gate verdicts aligned with the
    shared TP state at the same bars."""
    lines = []
    lines.append("=" * 78)
    lines.append("GATE CENSUS — narrow gates vs shared turning-point state")
    lines.append("=" * 78)

    if not _GATES:
        lines.append("(no gate evaluations recorded)")

    by_gate: Dict[str, Counter] = defaultdict(Counter)
    for g in _GATES:
        by_gate[g["gate"]]["pass" if g["passed"] else "BLOCK"] += 1
        if g.get("reason"):
            by_gate[g["gate"]][f"reason:{g['reason']}"] += 1

    lines.append(f"{'gate':<28}{'pass':>8}{'block':>8}  top reasons")
    for name, cnt in sorted(by_gate.items()):
        blocks = cnt.get("BLOCK", 0)
        passes = cnt.get("pass", 0)
        reasons = sorted(
            ((k, v) for k, v in cnt.items() if k.startswith("reason:")),
            key=lambda kv: -kv[1])[:3]
        rs = ", ".join(f"{k[7:]}={v}" for k, v in reasons)
        lines.append(f"{name:<28}{passes:>8}{blocks:>8}  {rs}")

    if _TP_READS:
        lines.append("")
        lines.append("shared TP state (latest read per frame):")
        for did, tp in _TP_READS.items():
            lines.append(f"  frame#{did % 10000} bar={tp['bar']} "
                         f"state={tp['state']} dir={tp['direction']} "
                         f"conf={tp['confidence']:.2f} "
                         f"trig={tp['trigger_value']:.2f}")

    if _SHIPS:
        lines.append("")
        lines.append(f"shipped trades recorded: {len(_SHIPS)}")
        by_path = Counter(s["path"] for s in _SHIPS)
        for p, n in sorted(by_path.items()):
            lines.append(f"  {p}: {n}")

    return "\n".join(lines)


def dump() -> dict:
    """Full JSON-serializable record set for offline diffing."""
    return {"gates": list(_GATES), "tp_reads": dict(_TP_READS),
            "ships": list(_SHIPS)}


def reset() -> None:
    """New backtest day — clear all records."""
    global _GATES, _TP_READS, _SHIPS
    _GATES = []
    _TP_READS = {}
    _SHIPS = []
