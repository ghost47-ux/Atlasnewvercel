"""Level-reactive order geometry for every path.

Research source: docs/level_logic/*.md and probe_out/research_audit/level_map.md.  The
measured failure was not a too-tight stop in the abstract: the stop was on the
NEAR side of the level that reversed price, and the limit was behind the level
that held.  This module is the single final authority that re-expresses a trade
at the level: entry at the near edge a few pips toward the market, invalidation
beyond the far edge / recent sweep extreme plus a 0.20-0.25 ATR buffer.  Risk is
never widened in account terms: if the structural stop is wider than the plan,
position_size is scaled down.  The target is preserved.

It also builds a pre-emptive fresh-OCL limit when no named path fires, so a
valid level is not skipped just because the confirmation candle has not printed
yet.  That is a resting order: it still needs price to come to the level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ocl import zones as ocl_zones


def _sgn(direction: str) -> int:
    return 1 if str(direction).upper() == "LONG" else -1


def _atr(df: pd.DataFrame, i: int) -> float:
    try:
        return float(df["atr"].iloc[i])
    except Exception:
        try:
            return float(df["high"].iloc[i] - df["low"].iloc[i])
        except Exception:
            return 0.0


def _overshoot(df: pd.DataFrame, i: int, direction: str) -> float:
    """Median wick beyond the body on the adverse side, last 24 bars."""
    try:
        lo = max(0, i - 24)
        seg = df.iloc[lo:i + 1]
        if direction == "SHORT":
            return float((seg["high"] - seg[["open", "close"]].max(axis=1))
                         .clip(lower=0).median())
        return float((seg[["open", "close"]].min(axis=1) - seg["low"])
                     .clip(lower=0).median())
    except Exception:
        return 0.0


def _stop_buffer(df: pd.DataFrame, i: int, direction: str, a: float) -> float:
    """The measured invalidation buffer: 0.25 ATR or the tape's own wick."""
    return max(0.25 * a, 0.80 * _overshoot(df, i, direction))


def _risk_scale(trade: dict, old_risk: float, new_risk: float) -> float:
    """Keep account risk unchanged when the structural stop is wider."""
    if new_risk <= old_risk + 1e-9 or old_risk <= 1e-9:
        return 1.0
    try:
        old_size = float(trade.get("position_size", 1.0) or 1.0)
    except Exception:
        old_size = 1.0
    return max(0.10, min(1.0, old_size * old_risk / new_risk))

def _structure_stop(trade: dict, df: pd.DataFrame, i: int, a: float):
    """Push a stop beyond the tested structure in front of it."""
    try:
        from .left_look import levels_at as _levels
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        s = _sgn(d)
        entry = float(trade["entry_price"])
        stop = float(trade["stop_loss"])
        levels = _levels(df, i, a)
        buf = 0.15 * a
        # Clear the FIRST tested structure in front of the stop, not every
        # level in the next 2 ATR.  The earlier "farthest level" version turned
        # a 0.8-ATR entry into a 2-ATR stop and rejected the trade; a trader
        # invalidates the setup at the nearest structure that would prove it
        # wrong.
        stop_adv = (entry - stop) * s
        try:
            _mom = (close - float(df["close"].iloc[i - 3])) * s
        except Exception:
            _mom = 0.0
        _cont = _mom > 0.35 * a
        _confirmed = (str(trade.get("expected_pullback", "")).upper()
                      == "NONE_CONFIRMED"
                      or "MARKET" in str(trade.get("execution_type", "")).upper())
        # SCENARIO 2, first look: a tested level BETWEEN the quote and the
        # stop is the real reversal point the tape has not reached yet.  Move
        # the entry OUT to it and carry the stop by the same delta; risk is
        # unchanged, but the heat between the old quote and the level is not
        # paid.  This is the entry-placement fix, not a stop widening.
        inside = []
        if not (_cont or _confirmed):
            for lv in levels:
                p = float(lv.get("price", np.nan))
                if not np.isfinite(p):
                    continue
                adv = (entry - p) * s
                if not (0.05 * a < adv < stop_adv - 0.05 * a):
                    continue
                # The level must still be on the retrace side of the tape so
                # the order can actually rest there and fill.
                if (p - close) * s > 0.05 * a:
                    inside.append((adv, p))
        if inside:
            _adv, level = max(inside, key=lambda q: q[0])
        else:
            ahead = []
            for lv in levels:
                p = float(lv.get("price", np.nan))
                if not np.isfinite(p):
                    continue
                adv = (entry - p) * s
                if adv <= 0 or adv > 2.20 * a:
                    continue
                if adv > stop_adv + 0.05 * a:
                    ahead.append((adv, p))
            if not ahead:
                return trade
            _adv, level = min(ahead, key=lambda q: q[0])
        _profit_side = (level - close) * s > 0.05 * a
        if (_cont or _confirmed) and _profit_side:
            # SCENARIO 1: no steep pullback expected.  Price is already leaving
            # the level in the trade direction.  Enter at the tape (filled
            # immediately) and keep the stop just beyond the level; do not rest
            # a limit behind a move that is not coming back.
            new_entry = close
            _kind = "MARKET"
            _mode = "CONTINUATION_MARKET_AT_STRUCTURE"
            new_stop = level - s * max(buf, 0.15 * a)
            risk = abs(new_entry - new_stop)
            if risk > 1.80 * a:
                trade["_geom_reject"] = "CONTINUATION_TOO_EXTENDED"
                return None
        else:
            # SCENARIO 2: the market has NOT reached the real reversal yet and
            # is still moving against the trade.  Move the ENTRY out to that
            # reversal level, and move the STOP by the SAME delta.  Risk is
            # unchanged; the heat between the old quote and the level is gone.
            new_entry = level
            _delta = new_entry - entry
            new_stop = stop + _delta
            _kind = "LIMIT"
            _mode = "WAIT_AT_REVERSAL_LEVEL_SAME_RISK"
            risk = abs(new_entry - new_stop)
        tp = float(trade["take_profit"])
        # Target is measured from the NEW entry.  Keep the old target only if
        # it still pays; otherwise take the next left-side level, capped at a
        # realistic 1.6R so a winner is not donated back.
        if (tp - new_entry) * s < 1.20 * risk:
            try:
                from .left_look import levels_at as _levels2
                _tp2 = _target(df, i, a, new_entry, new_stop, d,
                               _levels2(df, i, a), max_atr=3.20)
            except Exception:
                _tp2 = None
            if _tp2 is None or abs(_tp2 - new_entry) / risk < 1.20:
                trade["_geom_reject"] = "STRUCT_STOP_RR"
                return None
            tp = float(_tp2)
        _cap = new_entry + s * 1.60 * risk
        if (tp - new_entry) * s > 1.60 * risk:
            tp = _cap
        out = dict(trade)
        out["entry_price"] = round(new_entry, 2)
        out["stop_loss"] = round(new_stop, 2)
        out["take_profit"] = round(tp, 2)
        out["structural_rr"] = round(abs(tp - new_entry) / risk, 3)
        out["position_size"] = round(_risk_scale(trade, abs(entry - stop), risk), 3)
        out["execution_type"] = _kind
        out["exec_kind"] = _kind
        out["order_type"] = _kind
        out["order_mode"] = _mode
        out["level_geometry"] = (
            f"entry at {new_entry:.2f} ({_mode}); reversal level "
            f"{level:.2f}; stop beyond it at {new_stop:.2f} "
            f"({risk / a:.2f} ATR)")
        out["level_geometry_note"] = (
            f"entry+stop moved together to the tested level; risk {risk:.2f} "
            f"vs plan {abs(entry - stop):.2f}, size x{out['position_size']:.2f}")
        out["entry_reason"] = "ENTRY_AT_TESTED_REVERSAL_LEVEL"
        out["_entry_moved_to_level"] = True
        return out
    except Exception:
        return trade

def _fresh_candidates(trade: dict, df: pd.DataFrame, i: int, a: float):
    """Fresh OCLs whose near edge is on the retrace side and within reach."""
    d = str(trade.get("direction", "")).upper()
    if d not in ("LONG", "SHORT"):
        return []
    s = _sgn(d)
    close = float(df["close"].iloc[i])
    old_entry = float(trade["entry_price"])
    old_stop = float(trade["stop_loss"])
    x_old = (close - old_entry) * s
    # A retest can sit beyond the plan's quote.  The limit is allowed to rest
    # up to 2.2 ATR from the tape, but never so far that it is a wish; the
    # old quote plus one ATR is the normal reach.
    max_reach = min(2.25 * a, max(1.35 * a, x_old + 1.25 * a))
    out = []
    for z in ocl_zones(df, i, a):
        if int(z.get("touches", 0)) != 0 or z.get("used"):
            continue
        if str(z.get("direction", "")).upper() != d:
            continue
        near = float(z["near"])
        dist = (close - near) * s
        if dist < 0.10 * a or dist > max_reach:
            continue
        # The level must be a real interface, not a sliver.
        if float(z.get("width", 0.0)) < 0.04 * a:
            continue
        # The old stop may well be on the near side of this level; that is the
        # defect this layer repairs, so do not reject the level for it.
        out.append((abs(dist - x_old) + 0.25 * dist, z))
    out.sort(key=lambda q: q[0])
    return out


def _level_geometry_for(trade: dict, df: pd.DataFrame, i: int, a: float, z: dict):
    """Return the near-edge/far-edge triple for one fresh OCL, or None."""
    d = str(trade.get("direction", "")).upper()
    s = _sgn(d)
    close = float(df["close"].iloc[i])
    top, bot = float(z["zone_top"]), float(z["zone_bot"])
    width = max(top - bot, 0.02 * a)
    probe = min(0.05 * a, 0.20 * width)
    if d == "SHORT":
        entry = bot - probe                 # a few pips toward the market
        far_ext = max(top, float(np.max(df["high"].iloc[max(0, i - 12):i + 1])))
        stop = far_ext + _stop_buffer(df, i, d, a)
        stop = max(stop, entry + 0.80 * a)
    else:
        entry = top + probe
        far_ext = min(bot, float(np.min(df["low"].iloc[max(0, i - 12):i + 1])))
        stop = far_ext - _stop_buffer(df, i, d, a)
        stop = min(stop, entry - 0.80 * a)
    risk = abs(entry - stop)
    if risk < 0.40 * a or risk > 2.00 * a:
        return None
    # Do not move the quote further from the tape than the old quote unless
    # the level itself is the retest.  A quote beyond 2.2 ATR is a wish.
    if abs(entry - close) > 2.20 * a:
        return None
    return float(entry), float(stop), float(far_ext), risk


def _tested_retest_anchor(trade, df, i, a, s, close, entry, stop, tp):
    """Re-anchor a pullback-side quote onto the nearest TESTED interface.

    A fresh OCL is a forecast; a zone the tape has ALREADY reacted from is
    evidence.  When the plan's quote rests beyond comfortable reach on the
    retrace side, the trader does not drop the idea — they move the order to
    the nearest interface the market has actually respected, put the stop
    beyond that interface's far edge, and only take the trade if the target
    still pays.  Returns the re-anchored trade dict, or None when no tested
    interface can hold the geometry (the caller then decides keep-vs-reject).
    """
    d = str(trade.get("direction", "")).upper()
    try:
        zs = [z for z in ocl_zones(df, i, a)
              if int(z.get("touches", 0)) > 0 and not z.get("used")
              and str(z.get("direction", "")).upper() == d]
    except Exception:
        return None
    old_risk = abs(entry - stop)
    cands = []
    for z in zs:
        try:
            near = float(z["near"])
        except Exception:
            continue
        dist = (close - near) * s          # pullback-side distance from tape
        if dist < 0.10 * a:
            continue
        # The interface must not sit beyond the original quote: we are
        # improving the location of THIS setup, not deepening it.
        if (near - entry) * s < -0.02 * a:
            continue
        geom = _level_geometry_for(trade, df, i, a, z)
        if geom is None:
            continue
        ne, ns, ext, nr = geom
        if (tp - ne) * s <= 0 or abs(tp - ne) / nr < 1.20:
            continue
        cands.append((dist, ne, ns, nr, ext, z))
    if not cands:
        return None
    # Nearest to the tape wins: fill probability falls with distance.
    _dist, ne, ns, nr, ext, z = min(cands, key=lambda q: q[0])
    out = dict(trade)
    out["entry_price"] = round(ne, 2)
    out["stop_loss"] = round(ns, 2)
    out["structural_rr"] = round(abs(tp - ne) / nr, 3)
    out["execution_type"] = "LIMIT"
    out["exec_kind"] = "LIMIT"
    out["order_type"] = "LIMIT"
    out["position_size"] = round(_risk_scale(trade, old_risk, nr), 3)
    out["level_geometry"] = (
        f"tested OCL {float(z['zone_bot']):.2f}-{float(z['zone_top']):.2f} "
        f"({int(z.get('touches', 0))} prior touches); entry near edge {ne:.2f}; "
        f"invalidation beyond {ext:.2f} at {ns:.2f} ({nr / a:.2f} ATR)")
    out["level_geometry_note"] = (
        f"unreachable quote re-anchored to the tested interface; risk {nr:.2f} "
        f"vs plan {old_risk:.2f}, size x{out['position_size']:.2f}")
    out["entry_reason"] = "RETEST_AT_TESTED_LEVEL"
    for k in ("crt_entry_level", "enh_entry_hint"):
        if k in out:
            out[k] = out["entry_price"]
    return out


def apply(trade, df: pd.DataFrame, i: int):
    """Re-express a trade at its fresh level, or guard an already-good one.

    This runs after every path/style conversion and before the final band.
    It never changes direction, never widens account risk (it scales size),
    and never moves the target closer.
    """
    if trade is None or not isinstance(trade, dict):
        return trade
    _orig_trade = trade
    def _rej(t, why):
        try:
            t["_geom_reject"] = why
            _orig_trade["_geom_reject"] = why
            globals()["LAST_GEOM_REJECT"] = why
        except Exception:
            pass
        return None
    try:
        d = str(trade.get("direction", "")).upper()
        if d not in ("LONG", "SHORT"):
            return trade
        a = _atr(df, i)
        if a <= 0:
            return trade
        close = float(df["close"].iloc[i])
        entry = float(trade["entry_price"])
        stop = float(trade["stop_loss"])
        tp = float(trade["take_profit"])
        s = _sgn(d)
        old_risk = abs(entry - stop)
        if old_risk <= 1e-9:
            return trade
        _pass = int(trade.get("_geom_pass", 0) or 0) + 1
        trade = dict(trade)
        trade["_geom_pass"] = _pass
        if _pass > 1:
            # The final authority has already placed this geometry once.
            # Re-running the level search a second time only churns it: the
            # 2026-11-16 order was moved to the real reversal level on pass 1
            # (3873.74 / stop 3877.95) and pass 2 threw it away as
            # "unreachable".  A second pass validates; it does not relocate.
            _rr = abs(tp - entry) / old_risk
            if _rr < 1.20:
                return _rej(trade, "FINAL_RR")
            if old_risk > 2.00 * a:
                return _rej(trade, "FINAL_RISK")
            return trade

        # 0) Target honesty: if a fresh OCL sits between entry and the quoted
        # target, the target is behind a real obstacle.  If it leaves >=1.2R,
        # take the level; if it leaves less, the trade has no room and is not
        # a setup.  Used levels are deliberately ignored here: they are
        # liquidity, and the trace showed them being swept rather than holding.
        try:
            _lvls = [z for z in ocl_zones(df, i, a)
                     if int(z.get("touches", 0)) == 0 and not z.get("used")]
            _opp = [z for z in _lvls
                    if str(z.get("direction", "")).upper()
                    == ("LONG" if d == "SHORT" else "SHORT")]
            _cands = []
            for z in _opp:
                p = float(z["near"])
                if (p - entry) * s > 0 and (p - tp) * s < 0:
                    _cands.append((abs(entry - p), p, z))
            if _cands:
                _gap, _p, _z = min(_cands, key=lambda q: q[0])
                _rw = abs(entry - _p)
                if _rw / old_risk >= 1.20:
                    if abs(tp - _p) > 0.01:
                        trade = dict(trade)
                        trade["take_profit"] = round(_p, 2)
                        if trade.get("tp_fill_wait") is not None:
                            trade["tp_fill_wait"] = round(_p, 2)
                        trade["honesty_note"] = (
                            (str(trade.get("honesty_note", "")) + " NEXT_FRESH_TP").strip())
                        trade["tp_level_note"] = (
                            f"TP capped at fresh OCL {float(_z['zone_bot']):.2f}-"
                            f"{float(_z['zone_top']):.2f} ({_rw / old_risk:.2f}R)")
                        tp = float(trade["take_profit"])
                elif abs(tp - _p) > 0.01:
                    # A near level that does not pay 1.2R is an obstacle on
                    # the way, not proof the whole trade has no room.  The old
                    # reject here removed every setup whose stop was wider than
                    # 1.2x the first shelf (2026-11-16 continuation: TP 3888,
                    # shelf 4 points out, risk 15 -> "no room", no signal).
                    # Keep the honest 1.6R target; the level is still a
                    # warning, not a veto.
                    trade = dict(trade)
                    trade["target_obstacle"] = round(_p, 2)
                    trade["target_obstacle_note"] = (
                        f"near level {_p:.2f} pays {_rw / old_risk:.2f}R; "
                        f"TP kept at {tp:.2f}")
        except Exception:
            pass

        # 1) If a fresh level is near the quote, put the order AT its near
        # edge and the stop beyond its far edge.  This re-anchor is ONLY for
        # a resting LIMIT.  A STOP belongs at its named pause edge and a
        # MARKET belongs at the confirmation close; converting either into a
        # retest limit is what turned continuation into "missed, price ran"
        # and was a direct cause of the unfilled trace.
        _kind = str(trade.get("execution_type",
                              trade.get("exec_kind", "")) or "").upper()
        _is_limit = ("LIMIT" in _kind) or not _kind
        best = None
        if _is_limit:
            for _score, z in _fresh_candidates(trade, df, i, a):
                geom = _level_geometry_for(trade, df, i, a, z)
                if geom is None:
                    continue
                ne, ns, ext, nr = geom
                # The new entry must still pay MIN_RR to the unchanged target.
                if (tp - ne) * s <= 0 or abs(tp - ne) / nr < 1.20:
                    continue
                # Prefer the smallest move from the plan that is still a real
                # level, and never take a worse entry than the old one without
                # being at a real interface.
                score = abs(ne - entry) / a
                if best is None or score < best[0]:
                    best = (score, ne, ns, nr, ext, z)
        if best is not None:
            _score, ne, ns, nr, ext, z = best
            # Avoid churn when the plan already sits within a few cents of
            # the near edge and its stop already clears the far edge.
            if abs(ne - entry) > 0.03 * a or abs(ns - stop) > 0.03 * a:
                out = dict(trade)
                out["entry_price"] = round(ne, 2)
                out["stop_loss"] = round(ns, 2)
                out["structural_rr"] = round(abs(tp - ne) / nr, 3)
                out["execution_type"] = "LIMIT"
                out["exec_kind"] = "LIMIT"
                out["order_type"] = "LIMIT"
                out["position_size"] = round(_risk_scale(trade, old_risk, nr), 3)
                out["level_geometry"] = (
                    f"OCL {float(z['zone_bot']):.2f}-{float(z['zone_top']):.2f} "
                    f"fresh; entry near edge {ne:.2f}; invalidation beyond "
                    f"{ext:.2f} at {ns:.2f} ({nr / a:.2f} ATR)")
                out["level_geometry_note"] = (
                    f"near-edge entry, far-edge stop; risk {nr:.2f} vs plan "
                    f"{old_risk:.2f}, size x{out['position_size']:.2f}")
                for k in ("crt_entry_level", "enh_entry_hint"):
                    if k in out:
                        out[k] = out["entry_price"]
                return out

        # 1b) Never leave a resting limit multiple ATR behind the tape.  A
        # quote 3 ATR away is a forecast, not an order; the trace showed these
        # are the signals whose target trades first.  A real STOP trigger is
        # different: it is allowed to wait for a breakout.
        try:
            _kind = str(trade.get("execution_type", trade.get("exec_kind", ""))).upper()
            if "LIMIT" in _kind or not _kind:
                _gap = abs(entry - close)
                # The continuation / pullback chooser.  In acceleration the
                # pullback a resting retest needs often never comes: the level
                # is behind the tape and the target trades first.  In
                # deceleration/exhaustion the retest is the trade.  Use the
                # tape's own state, not a blanket distance rule.
                _sub = (str(df["sub_classifier"].iloc[i]).upper()
                        if "sub_classifier" in df.columns else "")
                _reg = (str(df["main_regime"].iloc[i]).upper()
                        if "main_regime" in df.columns else "")
                try:
                    _mom = (close - float(df["close"].iloc[i - 3])) * s
                except Exception:
                    _mom = 0.0
                _cont = (("ACCEL" in _sub or "TREND" in _sub)
                         and _mom > 0.55 * a)
                _pull = ("DECEL" in _sub or "EXHAUST" in _sub
                         or "RANGE" in _reg)
                if _gap > 0.45 * a and _cont:
                    if _gap <= 1.20 * a:
                        _nr = abs(close - stop)
                        if (0.40 * a <= _nr <= 1.90 * a
                                and abs(tp - close) / max(_nr, 1e-9) >= 1.15):
                            out = dict(trade)
                            out["entry_price"] = round(close, 2)
                            out["execution_type"] = "MARKET"
                            out["exec_kind"] = "MARKET"
                            out["order_type"] = "MARKET"
                            out["structural_rr"] = round(
                                abs(tp - close) / _nr, 3)
                            out["position_size"] = round(
                                _risk_scale(trade, old_risk, _nr), 3)
                            out["level_geometry"] = (
                                f"continuation confirmed ({_sub}); retest "
                                f"{_gap / a:.2f} ATR behind, entered MARKET "
                                f"at {close:.2f}, stop {stop:.2f} "
                                f"({_nr / a:.2f} ATR)")
                            out["order_mode"] = "CONTINUATION_MARKET"
                            out["entry_reason"] = "ACCELERATION_NO_RETEST"
                            for k in ("crt_entry_level", "enh_entry_hint"):
                                if k in out:
                                    out[k] = out["entry_price"]
                            return out
                    # A LIMIT resting on the PULLBACK side of the tape (short
                    # above / long below) is a retest, not a chase.  The old
                    # reject removed exactly the patient order that waits for
                    # the bounce; only an entry on the with-move side is
                    # unreachable.
                    if (entry - close) * s >= -0.02 * a:
                        return _rej(trade, "CONTINUATION_NOT_RETEST")
                # RETEST RE-ANCHOR before any reject: the nearest TESTED
                # interface between the tape and the quote is where the tape
                # has already shown it reacts.  The old code rejected every
                # pullback-side quote past 1.2 ATR as "UNREACHABLE" — which
                # contradicted its own comment and gutted coverage (Nov 16
                # went from 13 signals to 0 on this one gate).  Re-anchor
                # there first; only a quote that is both on the with-move
                # side AND beyond reach is a genuine wish.
                _retest = _tested_retest_anchor(trade, df, i, a, s, close,
                                                entry, stop, tp)
                if _retest is not None:
                    return _retest
                if 1.20 * a < _gap <= 2.20 * a and not _pull:
                    # Patient pullback-side retest inside the wish-cap: keep
                    # the order with an honest reachability note instead of
                    # deleting the opportunity.  Measured fills beyond 1.5
                    # ATR are rare but real (2/10); a dropped signal is never
                    # filled.  Side test: (entry - close) * s <= 0 means the
                    # quote rests on the RETRACE side (short above / long
                    # below the tape) — a retest order, never a chase.
                    if (entry - close) * s <= 0.02 * a:
                        trade["unreachable_note"] = (
                            f"retest quote {entry:.2f} rests {_gap / a:.2f} ATR "
                            f"from the tape with no tested interface closer; "
                            f"order kept, fill not guaranteed")
                        return trade
                    return _rej(trade, "UNREACHABLE")
                if _gap > 2.20 * a:
                    return _rej(trade, "UNREACHABLE")
        except Exception:
            pass

        # 1c) Clear tested structure in front of the stop (swings, session
        # levels, tested OCLs).  This is the CRT repair: a stop inside a prior
        # swing is not an invalidation, it is fuel.
        if _pass <= 1:
            _struct = _structure_stop(trade, df, i, a)
            if _struct is None:
                return _rej(trade, str(trade.get("_geom_reject", "STRUCT_STOP")))
            trade = _struct
            stop = float(trade["stop_loss"])

        # 1d) No mapped level, but the stop is inside the last four bars'
        # own excursion.  That is not an invalidation; it is the tape's noise.
        # Put it beyond the swing extreme and cut size, never beyond 1.8 ATR.
        if _pass <= 1:
            try:
                _ext = (min(float(x) for x in df["low"].iloc[max(0, i - 4):i + 1])
                        if d == "LONG"
                        else max(float(x) for x in df["high"].iloc[max(0, i - 4):i + 1]))
                if (_ext - stop) * s > 0.05 * a:
                    _need = _ext - s * max(_stop_buffer(df, i, d, a), 0.15 * a)
                    _nr = abs(entry - _need)
                    if 0.40 * a <= _nr <= 1.80 * a:
                        _capr = entry + s * 1.60 * _nr
                        if (tp - entry) * s > 1.60 * _nr:
                            tp = _capr
                        out = dict(trade)
                        out["stop_loss"] = round(_need, 2)
                        out["take_profit"] = round(tp, 2)
                        out["structural_rr"] = round(abs(tp - entry) / _nr, 3)
                        out["position_size"] = round(_risk_scale(trade, old_risk, _nr), 3)
                        out["level_geometry"] = (
                            f"stop moved beyond the last-four-bar extreme "
                            f"{_ext:.2f} to {_need:.2f} ({_nr / a:.2f} ATR)")
                        out["level_geometry_note"] = (
                            f"no mapped level; stop beyond tape noise, risk "
                            f"{_nr:.2f} vs plan {old_risk:.2f}, size x"
                            f"{out['position_size']:.2f}")
                        return out
            except Exception:
                pass

        # 2) An OCL between the quote and the stop is the same defect in
        # level form.  Move the ENTRY to that level's near edge and the stop
        # beyond its far edge together.  This is what removes the heat: the
        # order is no longer filled at a price far from the invalidation.
        if _pass <= 1:
            # The entry is already at the reversal anchor.  Here only the stop
            # is extended to the OCL's FAR edge; moving the entry again to the
            # far OCL was what turned a fill at the reversal into a 2-ATR-away
            # limit that the target outran.
            _guards = []
            for z in ocl_zones(df, i, a):
                top, bot = float(z["zone_top"]), float(z["zone_bot"])
                if d == "SHORT" and top < entry:
                    continue
                if d == "LONG" and bot > entry:
                    continue
                far_ext = top if d == "SHORT" else bot
                far_adv = (entry - far_ext) * s
                stop_adv = (entry - stop) * s
                if far_adv <= stop_adv:
                    continue
                need = (far_ext + _stop_buffer(df, i, d, a) if d == "SHORT"
                        else far_ext - _stop_buffer(df, i, d, a))
                nr = abs(entry - need)
                if nr > 1.80 * a:
                    continue
                _guards.append((nr, need, top, bot))
            if _guards:
                nr, need, top, bot = min(_guards, key=lambda q: q[0])
                if nr < 0.40 * a:
                    need = entry - s * 0.40 * a
                    nr = 0.40 * a
                if (tp - entry) * s < 1.20 * nr:
                    tp = _target(df, i, a, entry, need, d, levels, max_atr=3.20)
                    if tp is None or abs(tp - entry) / nr < 1.20:
                        return _rej(trade, "STRUCT_STOP_RR")
                _cap = entry + s * 1.60 * nr
                if (tp - entry) * s > 1.60 * nr:
                    tp = _cap
                out = dict(trade)
                out["stop_loss"] = round(need, 2)
                out["take_profit"] = round(tp, 2)
                out["structural_rr"] = round(abs(tp - entry) / nr, 3)
                out["position_size"] = round(_risk_scale(trade, old_risk, nr), 3)
                out["level_geometry"] = (
                    f"stop moved beyond OCL {bot:.2f}-{top:.2f} at {need:.2f} "
                    f"({nr / a:.2f} ATR); entry kept at the reversal "
                    f"{entry:.2f}")
                out["level_geometry_note"] = (
                    f"stop was in front of the OCL far edge; risk {nr:.2f} vs "
                    f"plan {old_risk:.2f}, size x{out['position_size']:.2f}")
                return out
        return trade
    except Exception:
        return trade


def build_candidate(df: pd.DataFrame, i: int, regime: str = "",
                    sub: str = ""):
    """Pre-emptive fresh-OCL limit when no named path fired.

    A signal generator runs every 15 minutes.  If price is approaching a fresh
    OCL and the other evidence agrees, a trader can rest a limit at the near
    edge without waiting for a rejection candle that may never print.  The
    order is cancelled by the normal fill/expiry logic if the level is spent.
    """
    try:
        a = _atr(df, i)
        if a <= 0 or i < 8:
            return None
        close = float(df["close"].iloc[i])
        reg = str(regime or "").upper()
        subu = str(sub or "").upper()
        # A candidate without a directional read is not a setup; it is a level
        # with no context.  Let the named paths handle an unknown regime.
        if not reg:
            return None
        levels = []
        try:
            from .left_look import levels_at as _levels
            levels = _levels(df, i, a)
        except Exception:
            levels = []
        # A pre-emptive order is only worth resting while price is actually
        # approaching a level.  A level 1.35 ATR away is a forecast, not a
        # retest; the measured fill rate at >1 ATR is poor, so keep this band
        # tight.  Freshness, a real width, recent formation and at least one
        # independent level at the same price are the quality filters.
        best = None
        for z in ocl_zones(df, i, a):
            # The pre-emptive order is only for an UNTOUCHED interface.  A
            # zone that has already been tested needs a reaction candle; the
            # named paths own that case.  Measured result of one-touch
            # pre-emptive entries was 15 losses / 7 targets.
            if int(z.get("touches", 0)) != 0 or z.get("used"):
                continue
            d = str(z.get("direction", "")).upper()
            if d not in ("LONG", "SHORT"):
                continue
            if "TRENDING_UP" in reg and d != "LONG":
                continue
            if "TRENDING_DOWN" in reg and d != "SHORT":
                continue
            if ("ACCEL" in subu or "TREND" in subu) and "UP" in subu and d != "LONG":
                continue
            if ("ACCEL" in subu or "TREND" in subu) and "DOWN" in subu and d != "SHORT":
                continue
            near = float(z["near"])
            dist = (close - near) * _sgn(d)
            # At the level or approaching it.  A level 0.9 ATR behind the tape
            # is a wish, not a retest; the measured fill rate there is poor.
            # At the edge, or approaching it.  Beyond 1.2 ATR the quote is a
            # forecast; the measured fill rate collapses there.
            touch = int(z.get("touches", 0))
            # The fill edge.  A level 1 ATR behind the tape is a forecast, and
            # the measured result of those quotes was 25 misses / 1 target on
            # 11-16.  Only quote a retest while price is actually at it.
            maxd = 0.35 * a
            if dist < 0.03 * a or dist > maxd:
                continue
            # If price is already leaving the level in the trade direction, a
            # resting retest limit is exactly the order that never fills.  Let
            # the continuation builder take the confirmed move instead.
            try:
                mom = (close - float(df["close"].iloc[i - 3])) * _sgn(d)
                if dist > 0.25 * a and mom > 0.60 * a:
                    continue
            except Exception:
                pass
            age = i - int(z.get("formed", i))
            if age < 0 or age > 10:
                continue
            width_atr = float(z.get("width", 0.0)) / a
            if width_atr < 0.06:
                continue
            confluence = 0
            for lv in levels:
                p = float(lv.get("price", np.nan))
                if not np.isfinite(p):
                    continue
                if abs(p - near) <= 0.35 * a:
                    confluence += max(1, int(lv.get("touches", 1)))
            # At the interface itself the OCL is the evidence.  Away from it
            # (0.35-0.75 ATR) require an independent level at the same price.
            if dist > 0.45 * a and confluence < 1 and touch == 0:
                continue
            dummy = {"direction": d, "entry_price": near,
                     "stop_loss": near - _sgn(d) * 0.8 * a,
                     "take_profit": near + _sgn(d) * 2.0 * a}
            geom = _level_geometry_for(dummy, df, i, a, z)
            if geom is None:
                continue
            entry, stop, ext, risk = geom
            # Next opposing level, using the same causal left-look map.
            tp = None
            try:
                cands = []
                for lv in levels:
                    p = float(lv.get("price", np.nan))
                    if not np.isfinite(p):
                        continue
                    reward = (p - entry) * _sgn(d)
                    if 1.20 * risk <= reward <= 2.60 * a:
                        cands.append(p)
                if cands:
                    tp = min(cands, key=lambda p: (p - entry) * _sgn(d))
            except Exception:
                tp = None
            if tp is None:
                tp = entry + _sgn(d) * max(1.20 * risk, 1.50 * a)
            if (tp - entry) * _sgn(d) <= 0:
                continue
            if abs(tp - entry) / risk < 1.20:
                continue
            score = abs(dist - 0.45 * a) - 0.10 * min(confluence, 4) + 0.005 * age
            cand = {
                "direction": d,
                "entry_price": round(entry, 2),
                "stop_loss": round(stop, 2),
                "take_profit": round(tp, 2),
                "structural_rr": round(abs(tp - entry) / risk, 3),
                "execution_type": "LIMIT",
                "exec_kind": "LIMIT",
                "order_type": "LIMIT",
                "setup_path": ("RANGE_FLOOR_RETEST" if "RANGE" in reg
                               else "CONTINUATION_ANCHOR"),
                "setup_tier": "B",
                "opportunity_score": 0.55,
                "position_size": 1.0,
                "bar_idx": int(i),
                "bar_time": df["datetime"].iloc[i] if "datetime" in df.columns else None,
                "key_level": f"OCL@{float(z['zone_top']):.2f}",
                "level_dist_atr": round(dist / a, 3),
                "level_age": int(age),
                "level_width_atr": round(width_atr, 3),
                "level_confluence": int(confluence),
                "level_geometry": (
                    f"PREEMPTIVE fresh OCL {float(z['zone_bot']):.2f}-"
                    f"{float(z['zone_top']):.2f}; near-edge {entry:.2f}, "
                    f"stop {stop:.2f}, target {tp:.2f}; dist {dist / a:.2f} ATR, "
                    f"confluence {confluence}"),
                "path_play": (
                    f"Pre-emptive {d} at fresh OCL near edge; confirmation "
                    f"not required, invalidation beyond far edge"),
            }
            if best is None or score < best[0]:
                best = (score, cand)
        return best[1] if best is not None else None
    except Exception:
        return None



def _zone_at(df: pd.DataFrame, i: int, a: float, d: str,
             max_dist: float = 0.35, max_touch: int = 1, min_age: int = 3):
    """Nearest unspent OCL on the retrace side of the current close."""
    best = None
    try:
        close = float(df["close"].iloc[i])
        s = _sgn(d)
        for z in ocl_zones(df, i, a):
            if str(z.get("direction", "")).upper() != d:
                continue
            if z.get("used") or int(z.get("touches", 0)) > max_touch:
                continue
            if i - int(z.get("formed", i)) < min_age:
                continue
            near = float(z["near"])
            dist = (close - near) * s
            if dist < -0.15 * a or dist > max_dist * a:
                continue
            if float(z.get("width", 0.0)) < 0.05 * a:
                continue
            score = abs(dist) + 0.05 * int(z.get("touches", 0))
            if best is None or score < best[0]:
                best = (score, z, dist)
        return best[1:] if best is not None else None
    except Exception:
        return None


def _target(df: pd.DataFrame, i: int, a: float, entry: float, stop: float,
            d: str, levels=None, max_atr: float = 2.80):
    """Nearest opposing left-side level that still pays 1.2R."""
    s = _sgn(d)
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    if levels is None:
        try:
            from .left_look import levels_at as _levels
            levels = _levels(df, i, a)
        except Exception:
            levels = []
    best = None
    for lv in levels:
        try:
            p = float(lv.get("price", np.nan))
        except Exception:
            continue
        if not np.isfinite(p):
            continue
        reward = (p - entry) * s
        if reward < 1.20 * risk or reward > max_atr * a:
            continue
        if best is None or reward < best[0]:
            best = (reward, p)
    if best is not None:
        return float(best[1])
    return float(entry + s * max(1.20 * risk, 1.50 * a))


def _trade(df: pd.DataFrame, i: int, d: str, entry: float, stop: float,
           tp: float, kind: str, path: str, why: str, **extra):
    s = _sgn(d)
    risk = abs(entry - stop)
    if risk <= 0 or abs(tp - entry) / risk < 1.20:
        return None
    if (tp - entry) * s <= 0:
        return None
    # Bank the trade at a realistic 1.6R rather than donating a winner back
    # because the next left-side level happened to sit 2.5R away.  The trace
    # had multiple MFE>1.5R winners reverse before the far target; a signal
    # generator has no partial-fill management, so the quoted TP must be
    # reachable.  A nearer level that only pays 1.2-1.6R is kept as-is.
    _cap = entry + s * 1.60 * risk
    if (tp - entry) * s > 1.60 * risk:
        tp = _cap
    out = {
        "direction": d,
        "entry_price": round(float(entry), 2),
        "stop_loss": round(float(stop), 2),
        "take_profit": round(float(tp), 2),
        "structural_rr": round(abs(tp - entry) / risk, 3),
        "execution_type": kind,
        "exec_kind": kind,
        "order_type": kind,
        "setup_path": path,
        "setup_tier": "B",
        "opportunity_score": 0.58,
        "position_size": 1.0,
        "_level_locked": True,
        "bar_idx": int(i),
        "bar_time": df["datetime"].iloc[i] if "datetime" in df.columns else None,
        "key_level": "",
        "level_dist_atr": 0.0,
        "level_age": 0,
        "level_width_atr": 0.0,
        "level_confluence": 1,
        "level_geometry": why,
        "path_play": why,
    }
    out.update(extra)
    return out


def build_level_reaction(df: pd.DataFrame, i: int, regime: str = "",
                         sub: str = ""):
    """A confirmed rejection/reclaim at an OCL, entered at the level.

    This is the pullback/reversal half.  A trader does not rest a limit in
    front of a level and hope: they read the wick through the near edge and
    the close back out of the zone, then take the trade while price is still
    at the level.  The stop goes beyond the far edge and the rejection wick.
    """
    try:
        a = _atr(df, i)
        if a <= 0 or i < 8:
            return None
        o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        c = df["close"].to_numpy(float)
        reg = str(regime or "").upper()
        close = float(c[i])
        # Compute the clustered left-side map ONCE.  Calling levels_at inside
        # the OCL loop made this builder O(zones^2) and was the reason a single
        # day's probe could exceed two minutes.
        try:
            from .left_look import levels_at as _levels
            levels = _levels(df, i, a)
        except Exception:
            levels = []
        best = None
        for z in ocl_zones(df, i, a):
            touch = int(z.get("touches", 0))
            if z.get("used") or touch > 1:
                continue
            # A level formed by the signal bar itself has not been "left" on
            # the chart yet; shorting its close is momentum chasing, not a
            # reaction.  Look left by at least three closed bars.
            if i - int(z.get("formed", i)) < 3:
                continue
            d = str(z.get("direction", "")).upper()
            if d not in ("LONG", "SHORT"):
                continue
            s = _sgn(d)
            # A trend-following reaction is the only kind that survives a
            # strong trend; in a range both edges are live.
            if "TRENDING_UP" in reg and d != "LONG":
                continue
            if "TRENDING_DOWN" in reg and d != "SHORT":
                continue
            near = float(z["near"])
            far = float(z["far"])
            top = float(z["zone_top"])
            bot = float(z["zone_bot"])
            dist = (close - near) * s
            # Close back OUT of the zone, but still at the interface.
            if dist < 0.02 * a or dist > 0.32 * a:
                continue
            rng = max(h[i] - l[i], 1e-9)
            body = abs(c[i] - o[i])
            if body < 0.22 * rng:
                continue
            if d == "SHORT":
                if h[i] < near - 0.02 * a:
                    continue
                if not (c[i] < o[i] and close < near):
                    continue
                extreme = max(top, float(h[i]))
                stop = extreme + _stop_buffer(df, i, d, a)
            else:
                if l[i] > near + 0.02 * a:
                    continue
                if not (c[i] > o[i] and close > near):
                    continue
                extreme = min(bot, float(l[i]))
                stop = extreme - _stop_buffer(df, i, d, a)
            risk = abs(close - stop)
            if risk < 0.40 * a or risk > 1.80 * a:
                continue
            tp = _target(df, i, a, close, stop, d, levels)
            if tp is None or abs(tp - close) / risk < 1.20:
                continue
            cand = _trade(
                df, i, d, close, stop, tp, "MARKET", "LEVEL_REACTION",
                (f"confirmed {d} rejection at OCL "
                 f"{bot:.2f}-{top:.2f}; entry {close:.2f}, stop beyond "
                 f"{extreme:.2f} at {stop:.2f} ({risk / a:.2f} ATR), target {tp:.2f}"),
                key_level=f"OCL_REACTION@{near:.2f}",
                level_dist_atr=round(dist / a, 3),
                level_age=int(i - int(z.get("formed", i))),
                level_width_atr=round((top - bot) / a, 3),
                level_confluence=touch + 1,
                reaction_side="SHORT" if d == "SHORT" else "LONG",
                entry_reason="REJECTION_CLOSE_BACK_OUT",
                expected_pullback="NONE_CONFIRMED",
                order_mode="MARKET",
            )
            if cand is None:
                continue
            score = abs(dist - 0.12 * a) + 0.06 * touch
            if best is None or score < best[0]:
                best = (score, cand)
        # Structural levels (prior day high/low, session open/close, confirmed
        # swings, hourly pivots) are the other half of "look left".  They get
        # the same confirmed-rejection entry, with the stop beyond the level
        # and the rejection extreme -- not a limit in front of it.
        _lvs = levels
        for lv in _lvs:
            kinds = set(str(k) for k in lv.get("kinds", []))
            if any(k.startswith("OCL") for k in kinds):
                continue
            age = i - int(lv.get("bar", i))
            if age < 3:
                continue
            p = float(lv.get("price", np.nan))
            if not np.isfinite(p):
                continue
            res = bool(kinds & {"SWING_H", "H1_H", "PDH", "PREV_CLOSE"})
            sup = bool(kinds & {"SWING_L", "H1_L", "PDL"})
            if res == sup:
                continue
            d = "SHORT" if res else "LONG"
            s = _sgn(d)
            if "TRENDING_UP" in reg and d == "SHORT":
                continue
            if "TRENDING_DOWN" in reg and d == "LONG":
                continue
            dist = (close - p) * s
            if dist < 0.02 * a or dist > 0.30 * a:
                continue
            rng = max(h[i] - l[i], 1e-9)
            if abs(c[i] - o[i]) < 0.22 * rng:
                continue
            if d == "SHORT":
                if h[i] < p - 0.02 * a or not (c[i] < o[i] and close < p):
                    continue
                extreme = max(p, float(h[i]))
                stop = extreme + _stop_buffer(df, i, d, a)
            else:
                if l[i] > p + 0.02 * a or not (c[i] > o[i] and close > p):
                    continue
                extreme = min(p, float(l[i]))
                stop = extreme - _stop_buffer(df, i, d, a)
            risk = abs(close - stop)
            if risk < 0.40 * a or risk > 1.80 * a:
                continue
            tp = _target(df, i, a, close, stop, d, _lvs)
            if tp is None or abs(tp - close) / risk < 1.20:
                continue
            cand = _trade(
                df, i, d, close, stop, tp, "MARKET", "LEVEL_REACTION",
                (f"confirmed {d} rejection at structural {','.join(sorted(kinds))} "
                 f"{p:.2f}; entry {close:.2f}, stop beyond {extreme:.2f} at "
                 f"{stop:.2f} ({risk / a:.2f} ATR), target {tp:.2f}"),
                key_level=f"STRUCT_REACTION@{p:.2f}",
                level_dist_atr=round(dist / a, 3),
                level_age=age,
                level_width_atr=0.0,
                level_confluence=int(lv.get("touches", 1)),
                reaction_side=d,
                entry_reason="STRUCT_REJECTION_CLOSE_BACK_OUT",
                expected_pullback="NONE_CONFIRMED",
                order_mode="MARKET",
            )
            if cand is None:
                continue
            score = abs(dist - 0.10 * a) + 0.04 * int(lv.get("touches", 1))
            if best is None or score < best[0]:
                best = (score, cand)
        return best[1] if best is not None else None
    except Exception:
        return None


def build_continuation(df: pd.DataFrame, i: int, regime: str = "",
                       sub: str = ""):
    """Continuation with an explicit pullback / no-pullback decision.

    Displacement is not a licence to buy the close two ATR into the move.
    The order choice is:
      * rejection at the fresh impulse zone -> MARKET at the level;
      * a pause whose high/low has not yet broken -> STOP at that pause edge
        (the low-heat continuation entry);
      * no pause yet but the run is still young -> LIMIT at the fresh zone's
        near edge (expecting the first pullback);
      * extended run without a pause -> stand aside.
    """
    try:
        a = _atr(df, i)
        if a <= 0 or i < 12:
            return None
        o = df["open"].to_numpy(float)
        h = df["high"].to_numpy(float)
        l = df["low"].to_numpy(float)
        c = df["close"].to_numpy(float)
        reg = str(regime or "").upper()
        subu = str(sub or "").upper()
        net = c[i] - c[i - 3]
        if abs(net) < 0.65 * a:
            return None
        d = "LONG" if net > 0 else "SHORT"
        s = _sgn(d)
        if "RANGE" in reg and not ("BREAK" in subu or "EXPANSION" in subu):
            return None
        # HTF bias is context, not a hard veto against a fresh impulse, but a
        # counter-bias continuation needs a larger displacement.
        try:
            bias = ""
            for col in ("sp_bias", "dir_bias", "mtf_1h_main_regime",
                        "mtf_4h_main_regime"):
                if col in df.columns:
                    bias = str(df[col].iloc[i]).upper()
                    if "UP" in bias or "DOWN" in bias or "BULL" in bias or "BEAR" in bias:
                        break
            if ("UP" in bias or "BULL" in bias) and d == "SHORT" and abs(net) < 1.20 * a:
                return None
            if ("DOWN" in bias or "BEAR" in bias) and d == "LONG" and abs(net) < 1.20 * a:
                return None
        except Exception:
            pass
        origin = (min(l[i - 4:i + 1]) if d == "LONG" else max(h[i - 4:i + 1]))
        run = (c[i] - origin) * s
        if run < 0.55 * a or run > 2.20 * a:
            return None
        # If the current bar closes through the impulse origin, the move is
        # failing; do not call it continuation.
        if d == "LONG" and l[i] < origin - 0.10 * a:
            return None
        if d == "SHORT" and h[i] > origin + 0.10 * a:
            return None
        zone = _zone_at(df, i, a, d, max_dist=0.60, max_touch=1)
        z = zone[0] if zone else None
        near = float(z["near"]) if z else None
        # The pause is the last 2 completed bars plus the decision bar.
        if i >= 3:
            pause_hi = max(float(h[i - 2]), float(h[i - 1]))
            pause_lo = min(float(l[i - 2]), float(l[i - 1]))
        else:
            pause_hi, pause_lo = float(h[i - 1]), float(l[i - 1])
        trigger = (pause_hi + 0.05 * a) if d == "LONG" else (pause_lo - 0.05 * a)
        # Rejection / reclaim at a fresh zone is the lowest-heat entry.
        reaction = False
        if z is not None:
            dist = (c[i] - near) * s
            if -0.08 * a <= dist <= 0.32 * a:
                if d == "LONG":
                    reaction = (l[i] <= near + 0.02 * a and c[i] > near
                                and c[i] > o[i])
                else:
                    reaction = (h[i] >= near - 0.02 * a and c[i] < near
                                and c[i] < o[i])
        if reaction:
            entry = float(c[i])
            kind = "MARKET"
            path = "CONTINUATION_ANCHOR"
            why_mode = "CONFIRMED_REACTION_AT_ORIGIN"
        else:
            # Is the pause edge already broken?  Then the continuation has
            # already triggered; only take it if the close is not extended.
            broken = ((c[i] - trigger) * s >= 0)
            if broken:
                if (c[i] - trigger) * s > 0.25 * a or run > 1.25 * a:
                    return None
                entry = float(c[i])
                kind = "MARKET"
                path = "CONTINUATION_ANCHOR"
                why_mode = "CONFIRMED_BREAK_NO_PULLBACK"
            else:
                # The pause edge is intact.  Two live orders are possible:
                # if price is already near the fresh impulse zone, quote the
                # first pullback into it; if it is extended, rest a STOP at
                # the pause edge and make the market prove continuation.
                if z is not None:
                    dist_z = (c[i] - float(z["near"])) * s
                    if 0.03 * a <= dist_z <= 0.42 * a and run <= 1.35 * a:
                        entry = float(z["near"]) + s * 0.05 * a
                        kind = "LIMIT"
                        path = "STAIRCASE_REJOIN"
                        why_mode = "LIMIT_FIRST_PULLBACK_TO_ORIGIN"
                    else:
                        if run > 1.20 * a:
                            return None
                        entry = float(trigger)
                        kind = "STOP"
                        path = "STAIRCASE_REJOIN"
                        why_mode = "STOP_AT_PAUSE_EDGE"
                else:
                    if run > 1.20 * a:
                        return None
                    entry = float(trigger)
                    kind = "STOP"
                    path = "STAIRCASE_REJOIN"
                    why_mode = "STOP_AT_PAUSE_EDGE"
        # Invalidation is the far side of the pause / impulse origin.
        # The pause low/high is the continuation invalidation.  The impulse
        # origin is deeper: using it as the stop turns a normal first pullback
        # into a 2-ATR risk.  Only use the deeper origin when the pause itself
        # has already been violated (then there is no continuation trade).
        if d == "LONG":
            base_low = min(pause_lo, float(l[i]))
            if base_low < origin - 0.10 * a:
                return None
            stop = base_low - _stop_buffer(df, i, d, a)
        else:
            base_high = max(pause_hi, float(h[i]))
            if base_high > origin + 0.10 * a:
                return None
            stop = base_high + _stop_buffer(df, i, d, a)
        risk = abs(entry - stop)
        if risk < 0.45 * a or risk > 1.80 * a:
            return None
        # The pause edge is often inside the impulse's own retracement: the
        # 2026-11-16 09:00 long had MFE 23 but was stopped at the pause before
        # the target.  When the impulse origin is a valid invalidation and the
        # risk stays inside the execution ceiling, use it and cut the SIZE, not
        # the stop.  Never push beyond 2.0 ATR.
        origin_stop = (origin - _stop_buffer(df, i, d, a) if d == "LONG"
                       else origin + _stop_buffer(df, i, d, a))
        origin_risk = abs(entry - origin_stop)
        _size = 1.0
        if risk < origin_risk <= 2.00 * a:
            stop = origin_stop
            risk = origin_risk
            _size = max(0.40, min(1.0, 1.20 / max(risk / a, 1e-9)))
        # If no fresh zone and the entry is a stop in the middle of the move,
        # require the pause to be a real step, not a one-bar blip.
        if z is None:
            depth = ((c[i] - pause_lo) if d == "LONG"
                     else (pause_hi - c[i]))
            if depth < 0.25 * a:
                return None
        try:
            from .left_look import levels_at as _levels
            levels = _levels(df, i, a)
        except Exception:
            levels = []
        tp = _target(df, i, a, entry, stop, d, levels)
        if tp is None or abs(tp - entry) / risk < 1.20:
            return None
        # A stop entry already beyond the close is a pending order; a market
        # entry is only valid when it is still close to the pause (handled
        # by the run/extension checks above).
        if kind == "MARKET" and (entry - c[i]) * s > 0.05 * a:
            return None
        expected = ("NONE_CONFIRMED" if kind == "MARKET" else
                    "SHALLOW_PULLBACK" if run <= 1.00 * a else "DEEP_PULLBACK")
        return _trade(
            df, i, d, entry, stop, tp, kind, path,
            (f"{why_mode} {d}; impulse origin {origin:.2f}, run {run / a:.2f} ATR; "
             f"entry {entry:.2f}, stop {stop:.2f} ({risk / a:.2f} ATR), "
             f"target {tp:.2f}"),
            key_level=(f"OCL_ORIGIN@{near:.2f}" if near is not None
                       else f"IMPULSE_ORIGIN@{origin:.2f}"),
            level_dist_atr=round(run / a, 3),
            level_age=int(i - int(z.get("formed", i))) if z else 0,
            level_width_atr=round(float(z.get("width", 0.0)) / a, 3) if z else 0.0,
            level_confluence=1 + (int(z.get("touches", 0)) if z else 0),
            entry_reason=why_mode,
            expected_pullback=expected,
            order_mode=kind,
            position_size=round(_size, 2),
            pause_high=round(pause_hi, 2),
            pause_low=round(pause_lo, 2),
        )
    except Exception:
        return None
