"""
candidate_census.py — does the selector ever have more than one real choice?

The selector (`_select_daily_trade_core`) is a ladder: the first path that
produces a gate-passing trade returns it, and every path below is never asked.
That is only a defect if alternatives genuinely coexist.  This module records
what was produced at each decision bar WITHOUT changing any decision:

    record(...)    called wherever a path hands a trade to the selector
    reset(bar)     clears the bar's slate
    events()       every recorded candidate, for a probe or a journal

`rank()` is the comparison the selector does not currently make, expressed with
the same evidence a trader would use -- thesis validity (the tape's own
structure and pullback state), entry location quality, risk, and the remaining
reward -- and NOT with historical path PnL, which the directive forbids as a
global ordering.

Nothing here is active unless ATLAS_CANDIDATE_CENSUS=1, and even then it only
observes.
"""
from __future__ import annotations

import os
from typing import Optional

_EVENTS: list = []
_BAR: Optional[int] = None


def enabled() -> bool:
    return str(os.environ.get("ATLAS_CANDIDATE_CENSUS", "0")).strip().lower() \
        not in ("0", "false", "no", "")


def reset(bar: int) -> None:
    global _BAR
    _BAR = int(bar)


def record(path: str, trade: Optional[dict], bar: Optional[int] = None,
           note: str = "") -> None:
    """Record one candidate.  Never raises, never mutates the trade."""
    if not enabled() or trade is None:
        return
    try:
        _EVENTS.append(dict(
            bar=int(bar if bar is not None else (_BAR if _BAR is not None else -1)),
            path=str(path or trade.get("setup_path") or ""),
            direction=str(trade.get("direction", "")),
            entry=float(trade.get("entry_price")),
            stop=float(trade.get("stop_loss")),
            target=float(trade.get("take_profit")),
            note=str(note or trade.get("path_play") or ""),
        ))
    except Exception:
        pass


def events() -> list:
    return list(_EVENTS)


def clear() -> None:
    _EVENTS.clear()


def coexistence() -> dict:
    """How many distinct candidates were recorded per bar."""
    by_bar = {}
    for e in _EVENTS:
        by_bar.setdefault(e["bar"], []).append(e)
    multi = {b: v for b, v in by_bar.items() if len(v) > 1}
    return dict(bars=len(by_bar), multi=len(multi),
                max_multi=max((len(v) for v in by_bar.values()), default=0),
                by_bar=multi)


def rank(candidates: list, df=None, i: int = 0) -> list:
    """Order candidates by current evidence, not by path history.

    The score is deliberately interpretable and additive:

      + thesis     the tape's own structure/leg agrees with the direction
      + location   the entry is at a structural reference, and the stop is
                   beyond it (not inside the bar's own range)
      + risk       smaller risk in ATR is preferred, all else equal
      + room       more remaining reward to the unchanged target
      - tension    the pullback is still advancing against the entry

    Returns the same list, best first, each with a `census_score` and the
    reasons that produced it.
    """
    out = []
    for c in candidates:
        try:
            score, why = 0.0, []
            d = str(c.get("direction", "")).upper()
            s = 1 if d == "LONG" else -1
            entry, stop = float(c["entry"]), float(c["stop"])
            target = float(c["target"])
            risk = abs(entry - stop)
            if risk <= 0:
                continue
            if df is not None:
                from .price_action import pullback, levels, _atr
                a = _atr(df, i)
                pb = pullback(df, i, d)
                if pb is not None and pb.get("leg"):
                    if pb["leg"]["direction"] == d:
                        score += 0.30
                        why.append("leg agrees")
                    if pb["state"] in ("PAUSING", "REJECTING",
                                       "COMPLETE_UNCONFIRMED"):
                        score += 0.20
                        why.append(f"pullback {pb['state'].lower()}")
                    elif pb["state"] == "ADVANCING":
                        score -= 0.25
                        why.append("pullback still advancing")
                lv = [l for l in levels(df, i)
                      if abs(l["price"] - entry) <= 0.30 * a]
                if lv:
                    if lv[0]["state"] in ("DEFENDED", "FRESH"):
                        score += 0.15
                        why.append(f"entry at a {lv[0]['state'].lower()} level")
                    elif lv[0]["state"] in ("WEAKENING", "ACCEPTED"):
                        score -= 0.15
                        why.append(f"entry at a {lv[0]['state'].lower()} level")
                score += 0.20 * max(0.0, 1.0 - risk / (1.2 * a))
                why.append(f"risk {risk / a:.2f} ATR")
            room = abs(target - entry) / risk
            score += 0.15 * max(0.0, min(1.0, (room - 1.2) / 1.8))
            why.append(f"{room:.2f}R to target")
            cc = dict(c)
            cc["census_score"] = round(score, 3)
            cc["census_why"] = "; ".join(why)
            out.append(cc)
        except Exception:
            continue
    out.sort(key=lambda x: -x["census_score"])
    return out
