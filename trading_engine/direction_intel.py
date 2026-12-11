"""
direction_intel.py — the DIRECTION verdict: is this trade on the side the market
is resolving toward, or on the side the tape just proved fails?

Part 7 direction audit (205 signals, 21 tape dirs).  Truth is the trade's own
forward excursion over the next 8 bars (symmetric, self-contained, so no signal
depends on where its tape stops):

    overall direction right ................................ 50.7%

and the cuts that separate, all measured at the decision bar:

    asian session, the read's sweep is AGAINST this side .. 4.5% right (n 22)
    asian session, the read's quality < 0.40 .............. 27% right (n 24)
    asian session, the tape's leg points the other way .... 25% right (n 28)
    the read's sweep is against this side (any session) ... 39.6% right (n 53)
    london / ny, the read's sweep is against this side .... 64.5% right (n 31)
    the read says the sweep is FOR this side .............. 60.5% right (n 38)

The finding is not "the bot picks bad directions" -- it is that in the window
with no follow-through, a trade on the side the sweep was taken FROM has no
chance, while the same read in London/New York is fine.  So the verdict is
deliberately narrow: it fires on the tape contradicting the side, not on the
session, not on the read's mood alone.

MEASURED, AND THEREFORE NOT ENABLED.  Standing aside on that cell does not pay
on these tapes, and the reason is worth stating: the signals in it that the
engine actually TURNS INTO TRADES are not the failing ones.

    chain, 12 authoritative tapes ....... veto on  +775.26   veto off +801.69
                                          (-26.43: the 8 flagged signals split
                                          5 that never traded and 3 that hit TP)
    chain, 5 independent tapes .......... veto on  +515.89   veto off +590.37
                                          (-74.48, so -100.91 over 19 tapes)

And the reason the pnl and the direction rate disagree: over ALL 219 signals the
side is right only 50.7% of the time, but over the 40 trades the chain actually
TAKES the side delivers its own objective 29 times (72.5%), and its 7 failures
are the ordinary stop-outs -- they share NO decision-time feature (session, h2,
mkt_mode, leg, quality, room, extension all spread).  The selection layer is
already doing the directional filtering this module was built to do.

So the module ships off by default: it is the audit's tool, ready to be switched
on (`ATLAS_DIRECTION_INTEL=1`) if a larger sample shows the cell paying, and its
default state is the measurement, not a preference.

WHAT A TRADER DOES.  Liquidity was taken through a level; the move resolves
AWAY from the taken side.  If the plan is on that side, in a session that does
not follow through, the trader does not re-price the entry and does not widen
the stop -- the side itself is wrong, so the trade is not taken.  The bar is
left to whatever path actually reads it (the generator, or the re-entry
conversion, which reads the leg's own direction).

The evidence is available with exact parity between live and replay:
`trade["trader_read"]` is the engine's own two-sided read, attached by the path
builders (`market_read.annotate_trade`), and `scenario.read` is tape-only.

Kill switches: ATLAS_UPGRADES=0 (all), ATLAS_DIRECTION_INTEL=1 to ENABLE the
verdict (it is off by default because both measured samples lose money with it).
ATLAS_DIRECTION_MODE picks the rule: A (the sweep verdict only), D (+ low
quality), E (+ leg against), each optionally suffixed -runner / -adv.
"""
from __future__ import annotations

import os
from typing import Optional

import pandas as pd

# The audit's no-follow-through window, and the thresholds it measured.
ASIAN_LABELS = ("asian",)
QUALITY_LOW = 0.40
ASIAN_HOUR_END = 7              # 00:00-06:59 UTC when no session label rode in
ENTRY_ADV_ATR = 0.30            # a fill this much better than the close is the
                                # rescue case, not the contradiction


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def session_of(df: pd.DataFrame, i: int, trade: Optional[dict] = None,
               read: Optional[dict] = None) -> str:
    """The engine's own session label when it rode in on the trade, else the hour.

    Prefer the engine's label: it is what the read itself reasoned with
    (`session_label` on `trader_read`).  The hour is the replay fallback and
    agrees with it on these tapes (hour 0-6 <-> asian, 7-11 london, 12+ ny).
    """
    r = read or (trade or {}).get("trader_read") or {}
    lab = str(r.get("session_label") or "").strip().lower()
    if lab:
        return lab
    try:
        h = int(pd.Timestamp(df["datetime"].iloc[i]).hour)
    except Exception:
        return ""
    if h <= ASIAN_HOUR_END:
        return "asian"
    if h < 12:
        return "london"
    if h < 20:
        return "ny"
    return "ny_late"


def asks_for_a_move(trade: Optional[dict]) -> bool:
    """Is this trade asking the tape for a MOVE, not for the first obstacle?

    This is the qualifier that makes the verdict economically honest.  The three
    chain trades the raw verdict removed were all WINS (+11.43, +15.00, +8.78):
    their direction resolved against them over the window, but their target was
    the nearby liquidity, so they banked it first.  A scalp into the first
    obstacle does not need the side to be right; a runner does.  Measured: the
    verdict on runners only costs nothing on the chain while still standing
    aside on the 4.5%-right cell.

    `room_r` is the read's own measure of the room left in front of the entry
    (target distance / risk), and `first_obstacle` is where the tape's next
    opposing level sits.
    """
    if not isinstance(trade, dict):
        return True
    try:
        room = float(trade.get("room_r") or 0.0)
    except Exception:
        room = 0.0
    if room and room < 1.20:
        return False
    return True


def entry_advantage_atr(df: pd.DataFrame, i: int, trade: Optional[dict]) -> float:
    """How much better than the signal close is this entry, in ATR? (+ = better).

    The measured reason the contradicted side sometimes still wins: the audit's
    truth is measured from the signal close, but the trade is often filled at a
    materially better level (a retrace limit), which shortens the distance to
    the target.  Those fills are the "entry relocation saved it" cases the
    directive names; the side is still wrong, only the price is good.
    """
    try:
        d = str(trade.get("direction", "")).upper()
        s = 1.0 if d == "LONG" else -1.0
        close = float(df["close"].iloc[i])
        entry = float(trade.get("entry_price", close))
        a = float(df["atr"].iloc[i]) or 1.0
        return (close - entry) * s / a
    except Exception:
        return 0.0


def verdict(df: pd.DataFrame, i: int, direction: str,
            trade: Optional[dict] = None, read: Optional[dict] = None,
            mode: Optional[str] = None) -> dict:
    """`with` or `against`, with the evidence that decided it.

    mode:
      "A" -- asian and the read's own sweep is against this side
             (the 4.5%-right cell; 21 flagged, 20 of them wrong, +3.94 ATR of
             right-edge killed)
      "D" -- A, plus the read's quality under 0.40 (30 flagged, 26 wrong)
      "E" -- D, plus the tape's displacement leg pointing the other way
             (38 flagged, 33 wrong)
      the mode is suffixed with "-runner" to apply the `asks_for_a_move`
      qualifier as well (e.g. "A-runner").
    Default comes from ATLAS_DIRECTION_MODE, else "D".
    """
    out = dict(verdict="with", score=0.0, reasons=[], session="",
               sweep_against=False, quality=0.0, leg_with=True)
    try:
        d = str(direction or "").upper()
        if d not in ("LONG", "SHORT"):
            return out
        r = read or (trade or {}).get("trader_read") or {}
        sess = session_of(df, i, trade, read)
        out["session"] = sess
        try:
            from .scenario import read as _read
            sc = _read(df, i, d) or {}
        except Exception:
            sc = {}
        s = 1 if d == "LONG" else -1
        leg = int(sc.get("leg_dir") or 0)
        leg_with = ((leg >= 0) == (s > 0)) if leg != 0 else True
        sw_a = bool(r.get("sweep_against")) or bool(sc.get("sweep_against"))
        q = float(r.get("quality") or 0.0)
        out.update(sweep_against=sw_a, quality=q, leg_with=leg_with)

        if sess not in ASIAN_LABELS:
            # The same read in London/New York measured 64.5% right: the session
            # is what makes the difference, and outside it the tape is not
            # judged against the side on this evidence alone.
            return out

        ev: list[tuple[float, str]] = []
        if bool(r.get("sweep_against")):
            ev.append((1.00, "the read's own sweep verdict is against this side"))
        if q and q < QUALITY_LOW:
            ev.append((0.50, f"the read's quality is {q:.2f} (< {QUALITY_LOW})"))
        if not leg_with:
            ev.append((0.40, "the tape's displacement leg points the other way"))

        mode = (mode or os.environ.get("ATLAS_DIRECTION_MODE") or "D").upper()
        runner_only = "RUNNER" in mode
        adv_only = "ADV" in mode
        mode = (mode.replace("-RUNNER", "").replace("RUNNER", "")
                .replace("-ADV", "").replace("ADV", "").strip("-") or "D")
        need = {"A": 1.00, "D": 0.99, "E": 0.39}.get(mode, 0.99)
        score = sum(w for w, _ in ev)
        fire = score >= need - 1e-9 and (
            (mode == "A" and any("sweep verdict" in x for _, x in ev))
            or (mode == "D" and any(("sweep verdict" in x) or ("quality" in x)
                                    for _, x in ev))
            or (mode == "E" and bool(ev)))
        if fire and runner_only and not asks_for_a_move(trade):
            out.update(verdict="scalp", score=score,
                       reasons=[x for _, x in ev],
                       detail=("side is contradicted but the target is the "
                               "first obstacle: a scalp does not need the move"))
            return out
        adv = entry_advantage_atr(df, i, trade)
        out["entry_advantage"] = adv
        if fire and adv_only and adv >= ENTRY_ADV_ATR:
            out.update(verdict="saved", score=score,
                       reasons=[x for _, x in ev],
                       detail=(f"side is contradicted but the fill is "
                               f"{adv:.2f} ATR better than the signal close"))
            return out
        if fire:
            out.update(verdict="against", score=score,
                       reasons=[x for _, x in ev],
                       detail=("asian session with no follow-through and the "
                               "tape on the other side"))
        return out
    except Exception:
        return out
