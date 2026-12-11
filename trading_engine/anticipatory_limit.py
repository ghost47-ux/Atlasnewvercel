"""Anticipatory limit placement -- a GENERAL entry primitive.

THE PROBLEM.  The generator decides once per closed 15M bar and then accepts
whatever price is available right now.  When the approach into that price is
still extending, price keeps travelling IN THE TRADE'S FAVOUR inside the blind
spot between decision bars, and the bot never re-analyses it.

THE FIX IS NOT MORE ANALYSIS AND NOT A FORECAST.  It is a resting order placed
once at generation, deep enough to catch that dip, anchored on something the
market has an actual reason to visit.

THIS IS A PRIMITIVE, NOT A STRATEGY.  Any path that currently enters at the
reclaim close or the current touch can call it.  It returns a price or None.

THREE SIGNALS, COMBINED CONTINUOUSLY (not a switch):

  1. IS THE APPROACH DONE?  behavior.exhaustion / momentum / candlestick over
     the final candles of the approach.  Already rejected here -> no reason to
     expect more, take what is there (returns None).  Still extending with no
     rejection evidence -> genuine reason to expect the leg is not finished.

  2. IS THERE REAL UNSWEPT LIQUIDITY BEYOND THE TOUCH?  This is the preferred
     anchor and is NOT a guess: an equal-low / prior-unswept-low / round-number
     pool sitting just past the current price is somewhere the market has a
     reason to go before reversing.  We rest there.

  3. NO POOL?  Fall back to a calibrated zone-penetration depth -- measured, not
     guessed (see CALIBRATED_PENETRATION).

STRICTLY CAUSAL.  Everything is read from bars at or before bar i.  The output
is a resting order price, which is the same object every other limit in this
system already is: if price trades there it fills, if not it does not.
"""
import numpy as np
import pandas as pd

# CALIBRATED_PENETRATION (ATR) -- how far INTO a liquidity pool price has
# historically travelled before the reversal trigger confirmed, measured over
# the BJ LONG corpus.  Used ONLY when no real pool exists below the touch, and
# it is the near/middle of the evidenced distribution, never the extreme.
CALIBRATED_PENETRATION = 0.30

# A pool further than this below the touch is not "just beyond" -- it is a
# different structure and waiting for it is a different bet.
MAX_POOL_DISTANCE_ATR = 0.55


def _round_numbers(price, atr):
    """Round-number pools near price, spaced by a volatility-scaled grid."""
    step = 10.0 if atr >= 8 else (5.0 if atr >= 4 else 1.0)
    base = round(price / step) * step
    out = []
    for k in (-1, -2, -3):
        out.append(base - step * abs(k))
    return out


def _unswept_pools(df, i, side, atr, lookback=48):
    """Liquidity pools on the trade's side of the CURRENT touch that price has
    not yet swept.  Causal: only bars <= i are read.

    LONG -> pools BELOW price (sell-side liquidity resting under the market)
    SHORT -> pools ABOVE price (buy-side liquidity)
    """
    if i < 12 or atr <= 0:
        return []
    a = max(0, i - lookback)
    h = df["high"].to_numpy(float)[a:i + 1]
    l = df["low"].to_numpy(float)[a:i + 1]
    px = float(df["close"].iloc[i])

    # equal-low / equal-high pools: a level touched more than once and not yet
    # violated is where stops rest.
    tol = 0.20 * atr
    pools = []
    if side == "LONG":
        for lvl in np.unique(np.round(l / tol) * tol):
            n_touch = int(np.sum(np.abs(l - lvl) <= tol))
            if 2 <= n_touch <= 8 and lvl < px - 0.15 * atr:
                swept = bool(np.any(l < lvl - tol))     # already taken out?
                if not swept:
                    pools.append((float(lvl), int(n_touch), "eql"))
        # prior swing lows: the lowest low of the window that is above a deeper
        # structure is itself a pool; the window low is the obvious one
        wl = float(l.min())
        n_wl = int(np.sum(np.abs(l - wl) <= tol))
        if wl < px - 0.15 * atr and n_wl <= 8:
            pools.append((wl, max(n_wl, 2), "swing_low"))
    else:
        for lvl in np.unique(np.round(h / tol) * tol):
            n_touch = int(np.sum(np.abs(h - lvl) <= tol))
            if 2 <= n_touch <= 8 and lvl > px + 0.15 * atr:
                swept = bool(np.any(h > lvl + tol))
                if not swept:
                    pools.append((float(lvl), int(n_touch), "eqh"))
        wh = float(h.max())
        n_wh = int(np.sum(np.abs(h - wh) <= tol))
        if wh > px + 0.15 * atr and n_wh <= 8:
            pools.append((wh, max(n_wh, 2), "swing_high"))

    for rn in _round_numbers(px, atr):
        if side == "LONG" and rn < px - 0.15 * atr:
            pools.append((rn, 1, "round"))
        elif side == "SHORT" and rn > px + 0.15 * atr:
            pools.append((rn, 1, "round"))

    pools.sort(key=lambda t: abs(t[0] - px))
    return pools


def approach_read(df, i, side, atr, n=4):
    """Signal 1: is the approach into the CURRENT touch already exhausted?

    Deliberately simple and auditable, measured over the final `n` candles:
      * rejection wick  -- sellers (buyers for SHORT) pushing price away
      * close position -- closing back off the extreme means rejection
      * progress       -- is each push still making new ground
    Returns (exhaustion 0..1, still_extending bool).
    """
    if i < n + 2 or atr <= 0:
        return 0.5, False
    h = df["high"].to_numpy(float)[i - n + 1:i + 1]
    l = df["low"].to_numpy(float)[i - n + 1:i + 1]
    o = df["open"].to_numpy(float)[i - n + 1:i + 1]
    c = df["close"].to_numpy(float)[i - n + 1:i + 1]
    rng = np.maximum(h - l, 1e-9)

    if side == "LONG":
        wick = (np.minimum(o, c) - l) / rng          # lower wick = rejection
        closepos = (c - l) / rng                     # 1.0 = closed on the high
        progress = float((c[-1] - c[0]) / atr)
    else:
        wick = (h - np.maximum(o, c)) / rng
        closepos = (l - c) / rng
        progress = float((c[0] - c[-1]) / atr)

    # exhaustion: rejection evidence at the current touch
    ex = float(np.clip(0.5 * float(wick[-1]) + 0.5 * (closepos[-1] if side == "LONG"
                                                      else 1.0 - closepos[-1]), 0, 1))
    # still extending: pushes continue to make progress in the trade's favour
    if side == "LONG":
        extending = float(np.mean(np.diff(l) < 0)) >= 0.5 and float(wick[-1]) < 0.35
    else:
        extending = float(np.mean(np.diff(h) > 0)) >= 0.5 and float(wick[-1]) < 0.35
    return ex, bool(extending)


def anticipate(df, i, side, atr, enabled=True, penetration=CALIBRATED_PENETRATION):
    """Return dict(entry=price|None, depth_atr, anchor, evidence, confidence).

    entry is BELOW the current price for LONG and ABOVE for SHORT, so it is a
    valid resting order for that side.  Returns entry=None when the approach is
    already exhausted -- the caller keeps its existing entry.
    """
    out = dict(entry=None, depth_atr=0.0, anchor=None, evidence="",
               confidence=0.0)
    try:
        if not enabled or i < 24 or atr <= 0 or not np.isfinite(atr):
            out["evidence"] = "disabled_or_short_history"
            return out
        px = float(df["close"].iloc[i])
        ex, extending = approach_read(df, i, side, atr)

        # --- SIGNAL 1: already exhausted at this touch -> take what's there
        if ex >= 0.62:
            out["evidence"] = f"exhausted({ex:.2f})"
            return out

        pools = _unswept_pools(df, i, side, atr)
        pools = [p for p in pools
                 if (px - p[0] if side == "LONG" else p[0] - px) <= MAX_POOL_DISTANCE_ATR * atr]

        conf = 0.0
        if pools:
            lvl, touches, kind = pools[0]
            dist = (px - lvl) if side == "LONG" else (lvl - px)
            if dist <= 0.12 * atr:
                out["evidence"] = f"pool_too_close({kind})"
                return out
            # rest INTO the pool, not at its near edge: a touch of the level is
            # exactly what a pool does before it is taken.
            depth_atr = (dist / atr) + penetration * 0.5
            conf = 0.55 + 0.10 * min(touches, 3) + (0.15 if extending else 0.0)
            anchor = f"{kind}@{lvl:.2f}x{touches}"
        elif extending:
            depth_atr = penetration
            conf = 0.35
            anchor = "calibrated_penetration"
        else:
            out["evidence"] = f"no_pool_no_extension(ex={ex:.2f})"
            return out

        entry = px - depth_atr * atr if side == "LONG" else px + depth_atr * atr
        if side == "LONG" and entry >= px:
            entry = px - 0.05 * atr
        if side == "SHORT" and entry <= px:
            entry = px + 0.05 * atr
        out.update(entry=float(entry), depth_atr=float(depth_atr),
                   anchor=anchor, confidence=float(min(conf, 0.95)),
                   evidence=f"ex={ex:.2f} ext={int(extending)} {anchor}")
        return out
    except Exception as exc:
        out["evidence"] = f"error:{type(exc).__name__}"
        return out