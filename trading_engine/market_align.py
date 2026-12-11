"""
market_align.py — the bot's own top-down read, used as a decision input.

Every trade already carries `trader_read`: H4 direction and strength, H1 regime,
scenario, quality, range position, whether the entry is at the edge or mid-range,
room to the first obstacle, extension in ATR, whether liquidity was taken for or
against, 5M alignment and warnings. That is the multi-timeframe picture the
supplement asks the engine to act on.

It was measured before being wired (final set, four tapes, 66 filled signals):

    H4 with the trade    46 fills, 52.2% WR, +540.07
    H4 against            9 fills, 66.7% WR, +137.88
    H4 undefined          4 fills, 25.0% WR,   -4.73
    5M aligned            7 fills, 57.1% WR, +103.95
    5M not aligned       52 fills, 51.9% WR, +569.27
    location_better       4 fills, 50.0% WR,  +15.62
    location poor        55 fills, 52.7% WR, +657.60
    sweep_for            15 fills, 66.7% WR, +220.60
    sweep_against        14 fills, 42.9% WR,  +22.66
    late_chase            7 fills, 57.1% WR,  +48.25
    not late            52 fills, 51.9% WR, +624.97

Only one bucket is negative: **no defined H4 direction at all**. Everything else
pays, including the counter-trend and "not aligned" buckets, so none of them
earns a filter — a rule there would cut profit to raise a percentage, which is
not what this system is for. Hence one rule ships, and the rest of the read stays
exactly where the engine already put it: on the trade, as evidence.
"""
from __future__ import annotations

import os
from typing import Optional


def _sw(name: str, default: str = "0") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def apply(trade: Optional[dict], read: Optional[dict] = None) -> Optional[dict]:
    """One switched rule: a trade needs a higher-timeframe direction to have a
    thesis. Everything else in the read is annotation, not a gate."""
    if trade is None:
        return trade
    rd = read if isinstance(read, dict) else trade.get("trader_read")
    if not isinstance(rd, dict) or not rd:
        return trade
    # OFF by default: measured +4.73 net across the four tapes, but it costs
    # 15.85 on the calm Sep 8 tape (70.0% -> 66.7% by removing a winner) while
    # gaining 13.01 and 7.57 on the November tapes. That is noise, not evidence,
    # and the rest of the read pays in every bucket, so the read stays on the
    # trade as evidence rather than becoming a gate.
    if not _sw("ATLAS_ALIGN_H4"):
        return trade
    h4 = str(rd.get("h4_direction", "") or "").upper()
    if h4 not in ("LONG", "SHORT"):
        return None
    return trade
