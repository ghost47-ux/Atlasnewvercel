"""
entry_style.py — how the order is placed, given how the leg is behaving.

The complaint this answers: re-entries that keep riding a move are a good idea,
but they arrive as MARKET orders into the middle of a leg, take drawdown, and get
stopped. A trader does not buy the top of a displacement bar — they rest a limit
at the shallow pullback and let the market come to them. Equally, a limit parked
3-5 ATR away never fills, which is the opposite mistake.

So the ORDER STYLE is derived from the LEG, not from a fixed rule:

  DISPLACEMENT  (>=2.5 ATR of travel, low overlap) — the pullback that follows is
                shallow; rest the limit close to the bar (0.25 ATR) because a
                deep retest will not come.
  GRIND         (directional but overlapping) — a normal retest is available;
                rest at 0.5 ATR.
  CHOP          (high overlap, no net travel) — nothing is trending; the whole
                idea is suspect, so the order keeps the structural level but is
                clamped to a reachable distance.

Plus the supplement's structural rules that are concrete enough to encode:

  * no entry in the middle of the dealing range (35-65%) — location before
    direction;
  * no counter-trend entry while H4/H1 is in displacement — a pause is not a
    reversal;
  * targets are floors: a target closer than 1.5 ATR to the entry is replaced by
    the projection of the leg (measured move), not left as a tiny objective.

Every branch is switchable so it can be probed alone.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

DISPLACEMENT_ATR = 2.5
DISPLACEMENT_OVERLAP = 0.35
GRIND_OVERLAP = 0.55

# The house rule: a trade is worth taking at 1.2R (this is also what the
# selector's own _final_rr_gate enforces). Anything stricter in this module
# quietly threw away opportunities the market was offering -- RR is fixed by
# moving the ENTRY to a better price, never by widening the stop and never by
# shrinking the target.
RR_MIN = 1.2


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":
        return False
    return os.environ.get(name, default) != "0"


def _atr(df: pd.DataFrame, i: int) -> float:
    try:
        a = float(df["atr"].iloc[i])
    except Exception:
        a = float("nan")
    if not np.isfinite(a) or a <= 0:
        h, l = df["high"].iloc[max(0, i - 13):i + 1], df["low"].iloc[max(0, i - 13):i + 1]
        a = float((h - l).mean())
    return max(float(a), 1e-9)


def leg_state(df: pd.DataFrame, i: int, look: int = 16) -> dict:
    """Classify the leg that produced this bar: DISPLACEMENT / GRIND / CHOP."""
    if i < 4:
        return dict(kind="CHOP", speed=0.0, overlap=1.0)
    a = _atr(df, i)
    lo = max(1, i - look)
    seg = df.iloc[lo - 1:i + 1]
    h, l, c, o = (seg["high"].to_numpy(float), seg["low"].to_numpy(float),
                  seg["close"].to_numpy(float), seg["open"].to_numpy(float))
    rng = np.maximum(h[1:] - l[1:], 1e-9)
    ov = np.minimum(h[1:], h[:-1]) - np.maximum(l[1:], l[:-1])
    overlap = float(np.clip(ov / rng, 0.0, 1.0).mean())
    speed = abs(float(c[-1] - c[0])) / a
    if speed >= DISPLACEMENT_ATR and overlap <= DISPLACEMENT_OVERLAP:
        kind = "DISPLACEMENT"
    elif overlap <= GRIND_OVERLAP:
        kind = "GRIND"
    else:
        kind = "CHOP"
    return dict(kind=kind, speed=round(speed, 2), overlap=round(overlap, 2),
                direction="LONG" if c[-1] > c[0] else "SHORT")


def dealing_range_position(df: pd.DataFrame, i: int, look: int = 96) -> float:
    """Position of the close inside the recent dealing range, 0 = low, 1 = high."""
    lo = max(0, i - look)
    hi = float(df["high"].iloc[lo:i + 1].max())
    low = float(df["low"].iloc[lo:i + 1].min())
    if hi <= low:
        return 0.5
    return float((df["close"].iloc[i] - low) / (hi - low))


def mid_range_block(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """R3: no entry in the middle of the dealing range."""
    if trade is None or not _sw("ATLAS_MIDRANGE", "0"):
        return trade
    pos = dealing_range_position(df, i)
    if 0.35 <= pos <= 0.65:
        return None
    return trade


def htf_displacement(df: pd.DataFrame, i: int, look: int = 32) -> Optional[str]:
    """Direction of an unfinished high-timeframe displacement, else None."""
    a = _atr(df, i)
    lo = max(0, i - look)
    seg = df.iloc[lo:i + 1]
    run = float(seg["close"].iloc[-1] - seg["close"].iloc[0])
    if abs(run) < DISPLACEMENT_ATR * a:
        return None
    rng = np.maximum(seg["high"].to_numpy(float)[1:] - seg["low"].to_numpy(float)[1:], 1e-9)
    ov = (np.minimum(seg["high"].to_numpy(float)[1:], seg["high"].to_numpy(float)[:-1])
          - np.maximum(seg["low"].to_numpy(float)[1:], seg["low"].to_numpy(float)[:-1]))
    if float(np.clip(ov / rng, 0, 1).mean()) > DISPLACEMENT_OVERLAP:
        return None
    return "LONG" if run > 0 else "SHORT"


def counter_trend_block(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """R12: no counter-trend signal while the higher timeframe is displacing.

    EXEMPTION (range-fade charter): a RANGE_FADE whose side agrees with the
    larger multi-day context (mr_aligned) carries its own exhaustion
    evidence -- the bar's wick touched the opposing S/R edge and the close
    rejected it. That is the candle-pattern-of-exhaustion entry the
    charter demands; the block does not override the path's own regime
    read. The counter-context side keeps the full block.
    """
    if trade is None or not _sw("ATLAS_CT_DISPLACEMENT"):
        return trade
    if trade.get("setup_path") == "RANGE_FADE" and trade.get("mr_aligned"):
        return trade
    disp = htf_displacement(df, i)
    if disp and str(trade.get("direction", "")).upper() != disp:
        return None
    return trade


def restyle(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """
    Place the order where it can both fill and be worth filling.

    MARKET -> a shallow resting limit in the direction of the pullback that the
    market owes after this leg; the structural stop and target do not move.
    A resting quote further than 2.5 ATR is clamped into the reachable cluster.
    """
    if trade is None or not _sw("ATLAS_LIMIT_REENTRY", "0"):
        return trade
    try:
        a = _atr(df, i)
        close = float(df["close"].iloc[i])
        entry = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        d = str(trade.get("direction", "")).upper()
        kind = str(trade.get("execution_type",
                             trade.get("exec_kind", "")) or "").upper()
        st = leg_state(df, i)
        # how much of a pullback is owed after this kind of leg
        offset = 0.25 * a if st["kind"] == "DISPLACEMENT" else 0.5 * a
        changed = None
        if kind == "MARKET":
            cand = close + offset if d == "SHORT" else close - offset
            # must stay inside the recent tape so it is actually reachable
            lo3 = float(df["low"].iloc[max(0, i - 3):i + 1].min())
            hi3 = float(df["high"].iloc[max(0, i - 3):i + 1].max())
            cand = min(max(cand, lo3), hi3)
            if d == "SHORT" and cand > close + 1e-9:
                changed = cand
            elif d == "LONG" and cand < close - 1e-9:
                changed = cand
        else:
            # never park the order beyond a reachable retest
            if abs(entry - close) > 2.5 * a:
                cand = close + (2.5 * a if entry > close else -2.5 * a)
                changed = cand
        if changed is None:
            return trade
        risk = abs(changed - sl)
        if risk <= 1e-9 or abs(tp - changed) / risk < 1.5:
            return trade
        # A style re-quote may improve the price, but it may not widen the
        # entry-to-stop distance.  Moving only the entry toward the market and
        # leaving the stop is the heat source the final geometry had to repair.
        if risk > abs(entry - sl) + 1e-9:
            return trade
        out = dict(trade)
        out["entry_price"] = round(changed, 2)
        out["execution_type"] = "LIMIT"
        out["exec_kind"] = "LIMIT"
        out["structural_rr"] = round(abs(tp - out["entry_price"]) / risk, 3)
        out["entry_style"] = (f"{st['kind'].lower()} leg (speed {st['speed']} ATR, "
                              f"overlap {st['overlap']}) -> limit "
                              f"{abs(changed - close):.2f} from the close")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade


# ── ENTRY CONVERGENCE ─────────────────────────────────────────────────────
# The supplement's most important point, in its own words: "We do not want to
# enter somewhere in a broad supply or demand zone simply because it exists.
# We want the part of that zone where the available evidence suggests the
# strongest reaction is most likely to originate."
#
# The engine already picks a structural entry, but it is usually the NEAR edge
# of the zone -- the first price that is technically valid. A discretionary
# trader waits for the part of the zone where several independent measurements
# agree (the 4063-4066 region, not 4052).
#
# So: collect the independent price references that exist at analysis time,
# find the densest cluster of DISTINCT references near the candidate, and move
# the resting order into it. Nothing here is a forecast -- every reference is
# read from bars at or before i, and the shift is capped so the order stays
# reachable and the geometry stays a real trade.

CONV_WINDOW_ATR = 0.75      # references this far from the entry may matter
CONV_CLUSTER_ATR = 0.30     # references this close to each other "converge"
CONV_MAX_SHIFT_ATR = 0.60   # never move the order further than this
CONV_MIN_KINDS = 2          # distinct reference TYPES required to call it convergence


def _ref_swings(df: pd.DataFrame, i: int, look: int = 40, k: int = 2) -> list:
    """Confirmed minor swings -- the highs/lows a recovery is drawn to."""
    out = []
    lo = max(k, i - look)
    H, L = df["high"].to_numpy(float), df["low"].to_numpy(float)
    for j in range(lo, i - k + 1):
        if H[j] >= H[j - k:j + k + 1].max():
            out.append((float(H[j]), "swing_high"))
        if L[j] <= L[j - k:j + k + 1].min():
            out.append((float(L[j]), "swing_low"))
    return out


def _ref_imbalances(df: pd.DataFrame, i: int, look: int = 24) -> list:
    """Three-bar imbalance edges (FVG boundaries) -- inefficiencies price
    returns to. Both edges of each gap are references."""
    out = []
    lo = max(2, i - look)
    H, L = df["high"].to_numpy(float), df["low"].to_numpy(float)
    for j in range(lo, i + 1):
        if L[j] > H[j - 2]:
            out.append((float(H[j - 2]), "fvg_low"))
            out.append((float(L[j]), "fvg_high"))
        elif H[j] < L[j - 2]:
            out.append((float(H[j]), "fvg_low"))
            out.append((float(L[j - 2]), "fvg_high"))
    return out


def _ref_tape(df: pd.DataFrame, i: int) -> list:
    """Dealing-range extremes, the rolling open-close level, round numbers and
    any unswept liquidity pool -- the coarser references."""
    out = []
    a = _atr(df, i)
    try:
        H, L = df["high"].to_numpy(float), df["low"].to_numpy(float)
        hi = float(H[max(0, i - 96):i + 1].max())
        lo = float(L[max(0, i - 96):i + 1].min())
        out += [(hi, "range_high"), (lo, "range_low")]
        if i >= 24:
            seg = df.iloc[i - 23:i + 1]
            out.append((float(((seg["open"] + seg["close"]) / 2.0).mean()), "ocl"))
        step = 10.0 if a >= 8 else (5.0 if a >= 4 else 1.0)
        px = float(df["close"].iloc[i])
        base = round(px / step) * step
        for k in (-2, -1, 0, 1, 2):
            out.append((base + k * step, "round"))
    except Exception:
        pass
    for side in ("LONG", "SHORT"):
        try:
            from .anticipatory_limit import _unswept_pools
            for lvl, _n, kind in _unswept_pools(df, i, side, a):
                out.append((float(lvl), f"pool_{kind}"))
        except Exception:
            pass
    return out


def convergence_entry(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Move the entry into the part of the zone where independent references
    converge, instead of leaving it on the near edge.

    Only moves in the trade's favour (deeper into the zone), only within
    CONV_MAX_SHIFT_ATR, and only while the resulting stop/target geometry is
    still a real trade. If nothing converges, the entry is left alone.
    """
    # OFF by default: it does what the supplement asks (moves the order into
    # the converged part of the zone instead of its near edge) but the price of
    # that precision is fills. Measured on top of the accepted set it moved
    # Nov 16-20 PnL 289.74 -> 264.86 with two more misses, Nov 9-10 110.77 ->
    # 124.06, Sep 8 flat. Only shrinking the shift to 0.25 ATR looked positive,
    # and only on the week it was shrunk against -- that is tuning, not
    # evidence, so the switch stays available and off.
    if trade is None or not _sw("ATLAS_ENTRY_CONVERGE", "0"):
        return trade
    try:
        a = _atr(df, i)
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        close = float(df["close"].iloc[i])
        refs = _ref_swings(df, i) + _ref_imbalances(df, i) + _ref_tape(df, i)
        near = [(p, k) for p, k in refs if abs(p - e) <= CONV_WINDOW_ATR * a]
        if len(near) < 2:
            return trade
        best = None
        for price, _kind in near:
            cl = [r for r in near if abs(r[0] - price) <= CONV_CLUSTER_ATR * a]
            kinds = {r[1] for r in cl}
            if len(kinds) < CONV_MIN_KINDS:   # one reference repeated is not convergence
                continue
            score = (len(kinds), len(cl))
            if best is None or score > best[0]:
                best = (score, cl)
        if best is None:
            return trade
        cand = float(np.median([p for p, _ in best[1]]))
        favour = 1.0 if d == "SHORT" else -1.0   # "deeper into the zone"
        if (cand - e) * favour < 0.05 * a:       # not meaningfully better
            return trade
        if abs(cand - e) > CONV_MAX_SHIFT_ATR * a:
            cand = e + CONV_MAX_SHIFT_ATR * a * favour
        risk = abs(cand - sl)
        old_risk = abs(e - sl)
        if risk < 0.30 * a or old_risk <= 1e-9:
            return trade
        rr = abs(tp - cand) / risk
        if rr < RR_MIN or rr < abs(tp - e) / old_risk - 0.10:
            return trade
        out = dict(trade)
        out["entry_price"] = round(cand, 2)
        if abs(cand - close) > 0.02:
            out["execution_type"] = "LIMIT"
            out["exec_kind"] = "LIMIT"
        out["structural_rr"] = round(rr, 3)
        out["conv_n"] = len(best[1])
        out["conv_note"] = (f"entry moved {abs(cand - e):.2f} into "
                            f"{len(best[1])} converging refs "
                            f"({','.join(sorted({k for _, k in best[1]}))})")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade


# ── RISK FLOOR ────────────────────────────────────────────────────────────
# Measured over the four tapes (94 raw signals), by stop distance in ATR:
#
#   risk 0-0.45 ATR   0/5 fills,      -11.20
#   risk 0.45-0.6      37.5%,         +12.64
#   risk 0.6-0.9       27.3%,         -32.88
#   risk 0.9-1.5       48.3%,        +216.44
#   risk 1.5+          46.2%,        +104.29
#
# A stop inside half an ATR of the entry is not a stop, it is a coin flip on
# the next wiggle -- and it manufactures a reward-to-risk ratio the tape will
# not pay. "Do not use an artificially tiny stop to make the R:R look
# impressive." So a sub-floor stop is widened to the floor, and if the widened
# geometry no longer pays 1.2R the idea is not worth taking at all.
RISK_FLOOR_ATR = 0.45
RISK_FLOOR_MIN_RR = RR_MIN


def risk_floor(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Widen a noise-width stop to the measured floor, or drop the fake R:R."""
    if trade is None or not _sw("ATLAS_RISK_FLOOR"):
        return trade
    try:
        a = _atr(df, i)
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        risk = abs(e - sl)
        floor = RISK_FLOOR_ATR * a
        if risk >= floor:
            return trade
        new_sl = e - floor if d == "LONG" else e + floor
        if abs(tp - e) / floor < RISK_FLOOR_MIN_RR:
            return None          # the setup only "paid" because the stop was fake
        out = dict(trade)
        out["stop_loss"] = round(new_sl, 2)
        out["structural_rr"] = round(abs(tp - e) / floor, 3)
        out["risk_note"] = (f"stop widened {risk / a:.2f} -> {RISK_FLOOR_ATR:.2f} ATR "
                            f"(noise floor)")
        return out
    except Exception:
        return trade


# ── BETTER ENTRY, NOT A WIDER STOP ────────────────────────────────────────
# "Move entry to better price instead of widening SL." When a signal's
# reward-to-risk falls under the 1.2 house floor, the wrong repairs are to push
# the stop further out (inventing risk) or to pull the target in (shrinking the
# destination). The right repair is to take a better price: for either
# direction, moving the entry TOWARD the stop both cuts the risk and grows the
# reward:
#
#     (tp - e) = R * (e - sl)   ->   e = (tp + R * sl) / (1 + R)
#
# The moved entry must still be a limit the market can reach (inside
# BETTER_REACH_ATR of the close, on the retrace side), must stay on the right
# side of the stop, and must not leave a noise-width risk behind.
BETTER_REACH_ATR = 1.0
BETTER_MIN_RISK_ATR = 0.30


def better_entry(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Bring a sub-floor trade up to RR_MIN by improving the entry price."""
    if trade is None or not _sw("ATLAS_BETTER_ENTRY"):
        return trade
    try:
        a = _atr(df, i)
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        risk = abs(e - sl)
        if risk <= 1e-9 or abs(tp - e) / risk >= RR_MIN:
            return trade
        cand = (tp + RR_MIN * sl) / (1.0 + RR_MIN)
        close = float(df["close"].iloc[i])
        if d == "LONG":
            if cand > e or cand <= sl:        # must be a better price, above the stop
                return trade
            if cand >= close - 0.02:          # must remain a resting retest order
                cand = close - 0.02
            if abs(cand - close) > BETTER_REACH_ATR * a:
                return trade                 # not reachable: leave the order alone
        else:
            if cand < e or cand >= sl:
                return trade
            if cand <= close + 0.02:
                cand = close + 0.02
            if abs(cand - close) > BETTER_REACH_ATR * a:
                return trade
        new_risk = abs(cand - sl)
        if new_risk < BETTER_MIN_RISK_ATR * a:
            return trade
        out = dict(trade)
        out["entry_price"] = round(cand, 2)
        if abs(cand - close) > 0.02:
            out["execution_type"] = "LIMIT"
            out["exec_kind"] = "LIMIT"
        out["structural_rr"] = round(abs(tp - cand) / new_risk, 3)
        out["rr_note"] = (f"entry improved {abs(e - cand):.2f} toward the stop "
                          f"for {out['structural_rr']}R (SL and TP unchanged)")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade


# ── REACHABLE ENTRY ───────────────────────────────────────────────────────
# Measured fill rate by how far the resting order sat from the signal close:
#
#   0-0.5 ATR   47/47 filled
#   0.5-1.0      12/22
#   1.0-1.5       4/12
#   1.5-2.5       2/10
#   2.5+          1/3
#
# A quote a full ATR away is mostly a wish. A trader who wants the level waits
# for price to come to a level it can actually reach: re-anchor the order to the
# nearest defended reference inside the reachable band, and if that re-anchored
# geometry does not pay, take no trade.
REACH_MAX_ATR = 1.0
REACH_REF_ATR = 0.80
REACH_MIN_RR = RR_MIN


def reachable_entry(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Re-anchor an out-of-reach limit onto the nearest reference it can reach."""
    if trade is None or not _sw("ATLAS_REACHABLE"):
        return trade
    try:
        a = _atr(df, i)
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        d = str(trade.get("direction", "")).upper()
        kind = str(trade.get("execution_type", trade.get("exec_kind", "")) or "").upper()
        if d not in ("LONG", "SHORT") or kind == "MARKET":
            return trade
        close = float(df["close"].iloc[i])
        if abs(e - close) <= REACH_MAX_ATR * a:
            return trade
        favour = 1.0 if e > close else -1.0     # which side the order rests on
        refs = [p for p, _k in (_ref_swings(df, i) + _ref_tape(df, i))]
        cands = [p for p in refs
                 if 0 < (p - close) * favour <= REACH_MAX_ATR * a]
        cand = max(cands) if cands else close + REACH_MAX_ATR * a * favour
        # the order must still rest on the original side of the market
        if (cand - close) * favour <= 1e-9:
            return trade
        risk = abs(cand - sl)
        # Re-anchoring must never widen the stop's risk.  Moving the quote
        # closer to the market while leaving the stop where it was can turn a
        # 1.0-ATR risk into a 1.9-ATR one (Nov 18 10:00 AV: entry 3789.19 ->
        # 3780.00 with the stop at 3799.61), and the final geometry then
        # rejects a trade the path had already justified.  A closer entry is
        # only an improvement when it keeps or shrinks the risk.
        if risk > abs(e - sl) + 1e-9:
            return trade
        if risk <= 1e-9 or abs(tp - cand) / risk < RR_MIN:
            return None
        out = dict(trade)
        out["entry_price"] = round(cand, 2)
        out["structural_rr"] = round(abs(tp - cand) / risk, 3)
        out["reach_note"] = (f"entry re-anchored {abs(e - cand):.2f} closer "
                              f"({abs(e - close) / a:.2f} -> {abs(cand - close) / a:.2f} ATR "
                              f"from the close)")
        for k in ("crt_entry_level", "enh_entry_hint"):
            if k in out:
                out[k] = out["entry_price"]
        return out
    except Exception:
        return trade


# ── STOP CLEARANCE ────────────────────────────────────────────────────────
# "Do not use an artificially tiny stop to make the R:R look impressive."
# A stop parked a few cents beyond the sweep extreme is inside ordinary noise
# and gets taken by the wick that was going to reverse. Put it beyond the
# invalidation extreme with clearance sized from this tape's own overshoot.
STOP_CLEAR_MIN_ATR = 0.30   # never closer than this to the invalidation extreme
STOP_CLEAR_WICK_MULT = 0.80  # ... or this multiple of the typical overshoot
STOP_RISK_GROWTH_CAP = 1.35  # widening beyond this turns a tight stop into a wide one


def stop_clearance(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """Push the stop beyond the invalidation extreme by a tape-measured buffer."""
    # ON by default: measured alone on three tapes (probe, honest fills) it
    # improved WR, PnL and drawdown on every one -- Nov 16-20 41.4%/+177.76/4.17R
    # -> 44.8%/+225.54/3.17R; Nov 9-10 41.7%/+57.44/5.38R -> 50.0%/+75.86/4.38R;
    # Sep 8 50.0%/+31.98/2.00R -> 60.0%/+57.83/2.00R. On top of the accepted
    # set it adds +18.42 (Nov 9-10) and +25.85 (Sep 8); Nov 16-20 pays 4.10 for
    # it with identical drawdown.
    if trade is None or not _sw("ATLAS_STOP_CLEARANCE"):
        return trade
    try:
        a = _atr(df, i)
        e = float(trade["entry_price"])
        sl = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        lo = max(0, i - 12)
        seg = df.iloc[lo:i + 1]
        wick_lo = max(0, i - 24)
        w = df.iloc[wick_lo:i + 1]
        if d == "SHORT":
            ext = float(seg["high"].max())
            overshoot = float((w["high"] - w[["open", "close"]].max(axis=1)).clip(lower=0).median())
            clearance = sl - ext
            new_sl = ext + max(STOP_CLEAR_MIN_ATR * a, STOP_CLEAR_WICK_MULT * overshoot)
        else:
            ext = float(seg["low"].min())
            overshoot = float((w[["open", "close"]].min(axis=1) - w["low"]).clip(lower=0).median())
            clearance = ext - sl
            new_sl = ext - max(STOP_CLEAR_MIN_ATR * a, STOP_CLEAR_WICK_MULT * overshoot)
        need = max(STOP_CLEAR_MIN_ATR * a, STOP_CLEAR_WICK_MULT * overshoot)
        if clearance >= need:            # already outside the noise
            return trade
        old_risk = abs(e - sl)
        new_risk = abs(e - new_sl)
        if old_risk <= 1e-9:
            return trade
        # STRUCTURAL vs DISCRETIONARY widening (09-16 08:00 forensics):
        # a stop sitting INSIDE the invalidation extreme (clearance < 0)
        # is a broken pair, not a discretionary widening -- the rigid-pair
        # doctrine outranks the growth cap here, and the trade must then
        # afford the TRUE risk (1.6-ATR cap + RR floor) or decline. A stop
        # already beyond the extreme but under-buffered keeps the cap.
        # RECLAIM-class paths are exempt: their premise is that the sweep
        # extreme was REJECTED -- the invalidation is the reclaimed level,
        # not the flush extreme; a stop beyond the flush low prices a
        # double-flush the premise never feared (09-25 06:00 +21.05).
        _rp = str(trade.get("setup_path", "")).upper()
        _reclaim_class = "RECLAIM" in _rp or _rp in ("V_RECLAIM_CONT",)
        # The structural read is the IMMEDIATE tape: a stop inside the
        # last 3 bars' range is standing against the bars it must survive
        # (09-16: the 07:45 pullback bar's 4337.83 high). Wider structures
        # (a 13-bar ladder, a reclaim's flush) are the path's own domain.
        _near = df.iloc[max(0, i - 2):i + 1]
        _near_ext = float(_near["high"].max()) if d == "SHORT" else float(_near["low"].min())
        _near_bad = (_near_ext > sl) if d == "SHORT" else (_near_ext < sl)
        if _near_bad and not _reclaim_class:
            if new_risk > 1.60 * a or abs(tp - e) / new_risk < 1.2:
                return None
        elif new_risk > STOP_RISK_GROWTH_CAP * old_risk and not _reclaim_class:
            return trade
        if _reclaim_class and clearance < 0 and new_risk > 1.60 * a:
            return trade
        if abs(tp - e) / new_risk < 1.2:
            return trade
        out = dict(trade)
        out["stop_loss"] = round(new_sl, 2)
        out["structural_rr"] = round(abs(tp - e) / new_risk, 3)
        out["stop_note"] = (f"stop cleared to {abs(new_sl - ext):.2f} beyond "
                            f"{ext:.2f} (was {clearance:.2f}, need {need:.2f})")
        return out
    except Exception:
        return trade


# Measured over the four tapes, by how far the target sat from the entry:
#
#   target 0-1.5 ATR   20.0% WR,   -3.63
#   target 1.5-3 ATR   33.3% WR,   +2.92
#   target 3-5 ATR     66.7% WR, +254.20
#   target 5-7 ATR     28.6% WR,  +45.36
#
# A target just clear of the entry is not a destination, it is a scratch. The
# floor is where the evidence says a destination starts; the 6 ATR ceiling
# already exists (enhancement.target_cap_atr) so this only lifts, never reaches.
TP_FLOOR_ATR = 1.5


def tp_floor(trade: Optional[dict], df: pd.DataFrame, i: int) -> Optional[dict]:
    """R6: a target is a floor, but only when it is genuinely tiny.

    A target is replaced by the measured move only when it is BOTH closer than
    TP_FLOOR_ATR and worth less than the house RR_MIN.  The old ATR-only test
    rewrote targets that already paid 1.2R+ simply because their stop was
    tight, turning a real structural pool into a distant measured move.  The
    measured move is also copied into tp_fill_wait so the live pre-fill
    reference and the plan TP cannot disagree.
    """
    if trade is None or not _sw("ATLAS_TP_FLOOR"):
        return trade
    try:
        a = _atr(df, i)
        entry = float(trade["entry_price"])
        tp = float(trade["take_profit"])
        sl = float(trade["stop_loss"])
        risk = abs(entry - sl)
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT") or risk <= 1e-9:
            return trade
        # A target is a FLOOR only when it is both absolutely small and small
        # in R.  The old ATR-only test replaced a 1.57R structural pool 13.3
        # points away (1.38 ATR on that tape) with a 55.6-point measured move
        # (6.56R), turning a real first objective into a wish.  A target that
        # already pays the house RR is not tiny just because the stop is tight.
        _dist = abs(tp - entry)
        if _dist >= TP_FLOOR_ATR * a or _dist >= RR_MIN * risk:
            return trade
        look = 32
        lo = max(0, i - look)
        leg_hi = float(df["high"].iloc[lo:i + 1].max())
        leg_lo = float(df["low"].iloc[lo:i + 1].min())
        leg = max(leg_hi - leg_lo, a)
        new_tp = entry + leg if d == "LONG" else entry - leg
        # A measured move is a guess about distance. The first unswept pool
        # ahead is a price where orders actually rest — prefer it, and only
        # fall back to the measured move when there is no pool paying.
        pool_mode = ("1" if _sw("ATLAS_TP_POOL", "0")
                     else ("chop" if _sw("ATLAS_TP_POOL_CHOP", "0") else "0"))
        if pool_mode == "chop" and leg_state(df, i)["kind"] != "CHOP":
            pool_mode = "0"
        if pool_mode != "0":
            try:
                from .utils import first_structural_pool as _fsp
                pool = _fsp(df, i, d, entry, sl, min_r=RR_MIN)
                if pool is not None:
                    cand = float(pool)
                    if abs(cand - entry) / max(risk, 1e-9) >= RR_MIN and \
                            (cand - entry) * (1 if d == "LONG" else -1) > 0:
                        new_tp = cand
            except Exception:
                pass
        if risk <= 1e-9 or abs(new_tp - entry) / risk < RR_MIN:
            return trade
        out = dict(trade)
        out["take_profit"] = round(new_tp, 2)
        # Execution reads `tp_fill_wait` as the pre-fill "ran to target"
        # reference.  A rewritten target that leaves the old reference in
        # place makes the live plan disagree with its own TP.
        if out.get("tp_fill_wait") is not None:
            out["tp_fill_wait"] = round(new_tp, 2)
        out["structural_rr"] = round(abs(new_tp - entry) / risk, 3)
        out["tp_note"] = f"target floored to the measured move ({leg:.2f})"
        return out
    except Exception:
        return trade
