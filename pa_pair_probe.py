"""pa_pair_probe.py — the entry-and-TARGET pairing for a quote the tape never reaches.

The 28 never-filled theses measured in `pa_variants.py --miss` share one shape:
the plan's quote rests 0.7-7.4 ATR on the retrace side and the tape never comes
back for it.  Moving the entry nearer alone does not repair them, because the
plan's stop is priced from the widest counter extreme: at a nearer entry the
same stop carries MORE risk and the unchanged target then pays < 1.2R.

So the entry cannot be repaired on its own.  It has to be paired with the
invalidation and the objective in one step, which is what a trader does:

    entry  the price NEAREST to the market that still pays MIN_RR against the
           structural stop -- never a wish beyond it, never a chase past it
    stop   the pullback's own extreme (the low/high the counter-move made and
           failed to hold) plus the tape's clearance, floored at 0.35 ATR and
           NEVER further from the entry than the plan's own risk was
    target the plan's single target when it can pay MIN_RR from that entry;
           otherwise the leg's MEASURED objective -- the level the leg broke
           from, or the leg's own extension beyond it -- never a nearer target,
           so a target is only ever carried or extended, never tightened

This file measures every combination of those choices on the development tapes
and on the holdout tapes SEPARATELY, and prints per-signal detail, so whatever
ships can be reproduced.

  python3 pa_pair_probe.py                # dev vs holdout, per pairing family
  python3 pa_pair_probe.py --detail       # per-signal rows for the winners
  python3 pa_pair_probe.py --dirs <dirs>  # any tape group
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LEDGER = 8
MIN_RR = 1.20
TIGHT_FLOOR_ATR = 0.35
RISK_MAX_ATR = 2.20
WAIT_ATR = 0.25

DEV = ("results/nov16_20", "results/unseen_oct", "results/sept_base")
HOLD = ("results/oos_base", "results/nov12_13_base", "results/holdout_sept",
        "results/p0_week")


def build_df(recs) -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r.get("atr") or 1.0 for r in recs],
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })


def load(dirs):
    days = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            recs = [json.loads(line) for line in open(f)]
            if recs:
                days[os.path.basename(f).replace(".journal.jsonl", "")] = recs
    return dict(sorted(days.items()))


def sig_trade(sig) -> dict:
    return dict(direction=str(sig["direction"]).upper(),
                entry_price=float(sig["entry"]), stop_loss=float(sig["sl"]),
                take_profit=float(sig["tp"]),
                execution_type=sig.get("exec_kind", "LIMIT"),
                setup_path=str(sig.get("path", "")),
                take_profits=[float(sig["tp"])])


# ── the pairing arithmetic ─────────────────────────────────────────────────
def entry_for_rr(tp: float, stop: float, rr: float = MIN_RR) -> float:
    """The entry price at which exactly `rr` is paid against `stop`.

    LONG:  (tp - e) / (e - stop) = rr
    SHORT: (e - tp) / (stop - e) = rr
    Both reduce to e = (tp + rr*stop) / (1 + rr): with the stop on the
    invalidation side, the same expression holds in either direction.
    """
    return (tp + rr * stop) / (1.0 + rr)


FINISHED = ("COMPLETE_UNCONFIRMED", "PAUSING", "REJECTING")


def pairing(t, df, i, pb, a, target_kind="plan", entry_kind="rr",
            stop_kind="pb", risk_cap="plan", states=None, wish_prob=None):
    """Build one (entry, stop, target) pairing.  Returns a dict or None.

    Each refusal is a house rule, not a tunable:
      * the plan's quote must be a WISH (it rests further than the tape reaches)
        and the pullback must have finished -- otherwise the order fills at a
        better price by itself and there is nothing to repair;
      * the entry never becomes a chase past the market, and never rests further
        out than the plan's own quote;
      * the stop is the pullback's own extreme plus the tape's clearance, floored
        at 0.35 ATR: never a hairline, never inside ordinary movement;
      * the risk never exceeds the plan's own risk (risk_cap="plan") or the
        house budget of 2.20 ATR where the plan's quote never traded and its
        risk is therefore hypothetical (risk_cap="budget");
      * the target is the plan's single target, or the leg's MEASURED objective
        when the plan's target cannot pay; it is never brought nearer;
      * the arithmetic must pay MIN_RR exactly, on one target.
    """
    s = 1 if t["direction"] == "LONG" else -1
    close = float(df["close"].iloc[i])
    e0 = float(t["entry_price"])
    sl0 = float(t["stop_loss"])
    tp0 = float(t["take_profit"])
    risk0 = abs(e0 - sl0)
    x = (close - e0) * s
    if x <= WAIT_ATR * a:                 # not a wish
        return None
    if pb is None:
        return None
    if states and (pb.get("state") not in states):
        return None
    if wish_prob is not None:
        try:
            from trading_engine.entry_intel import fill_probability
            if float(fill_probability(df, i, t["direction"], e0)) >= wish_prob:
                return None
        except Exception:
            return None
    ce = pb.get("counter_extreme")
    lg = pb.get("leg")
    if ce is None or lg is None:
        return None
    clear = max(_clearance(df, i, a), 0.35 * a)

    # ── the invalidation: the pullback's own extreme ────────────────────────
    pb_stop = float(ce) - s * clear
    if stop_kind == "plan":
        stop = sl0
    elif stop_kind == "pb":
        stop = pb_stop
    elif stop_kind == "tighter":
        stop = pb_stop if abs(close - pb_stop) < abs(close - sl0) else sl0
    else:
        raise ValueError(stop_kind)
    if (close - stop) * s <= 0:           # the stop is not beyond the market
        return None

    # ── the target: carried, or the leg's measured objective ────────────────
    span = abs(float(lg["extreme"]) - float(lg["origin"]))
    if target_kind == "plan":
        tp = tp0
    elif target_kind == "legx":
        tp = float(lg["extreme"])
    elif target_kind == "ext0.5":
        tp = float(lg["extreme"]) + s * 0.5 * span
    elif target_kind == "ext1.0":
        tp = float(lg["extreme"]) + s * 1.0 * span
    else:
        raise ValueError(target_kind)
    if (tp - tp0) * s < -1e-9:            # never tightened toward the entry
        tp = tp0
    if (tp - close) * s <= 0:             # target already through the market
        return None

    # ── the entry: the nearest price to the market that pays MIN_RR ─────────
    e_rr = entry_for_rr(tp, stop, MIN_RR)
    if entry_kind == "rr":
        e = min(e_rr, close) if s > 0 else max(e_rr, close)
    elif entry_kind == "market":
        e = close
    elif entry_kind == "mid":
        e = min((close + e0) / 2.0, close) if s > 0 else max((close + e0) / 2.0, close)
    elif entry_kind == "shelf":
        sh = pb.get("shelf")
        if sh is None:
            return None
        e = float(sh)
    else:
        raise ValueError(entry_kind)

    # ── the house rules ────────────────────────────────────────────────────
    if (e - close) * s > 0:                # never a chase on the trade side
        return None
    if abs(close - e) >= abs(close - e0):  # never further than the plan's quote
        return None
    if abs(close - e) < 0.10 * a:          # at the tape: a market expression
        e = close
    risk = abs(e - stop)
    if risk < TIGHT_FLOOR_ATR * a:
        return None
    if risk > RISK_MAX_ATR * a:
        return None
    cap = risk0 if risk_cap == "plan" else RISK_MAX_ATR * a
    if risk > cap + 1e-9:                  # never a wider risk than allowed
        return None
    if (tp - e) * s / risk < MIN_RR - 1e-9:
        return None
    return dict(entry=round(float(e), 2), stop=round(float(stop), 2),
                tp=round(float(tp), 2), risk=risk, risk0=risk0,
                target_kind=target_kind, stop_kind=stop_kind,
                entry_kind=entry_kind, risk_cap=risk_cap,
                market=bool(abs(e - close) < 0.10 * a),
                rr=(tp - e) * s / risk)


def _clearance(df, i, a):
    from trading_engine.opportunity_gen import _clearance as cl
    return cl(df, i, a)


FAMILIES = {
    # name -> pairing() kwargs.  The first four differ only in how much risk a
    # quote that never traded is allowed to carry (see pairing()).
    "carry/plan-cap": dict(target_kind="plan", entry_kind="rr",
                           stop_kind="pb", risk_cap="plan"),
    "carry/cap-budget": dict(target_kind="plan", entry_kind="rr",
                             stop_kind="pb", risk_cap="budget"),
    "carry/cap-budget/finished": dict(target_kind="plan", entry_kind="rr",
                                      stop_kind="pb", risk_cap="budget",
                                      states=FINISHED),
    "carry/cap-budget/wish55": dict(target_kind="plan", entry_kind="rr",
                                    stop_kind="pb", risk_cap="budget",
                                    wish_prob=0.55),
    "carry/cap-budget/finished+wish": dict(target_kind="plan", entry_kind="rr",
                                           stop_kind="pb", risk_cap="budget",
                                           states=FINISHED, wish_prob=0.55),
    "tighter-stop/cap-budget": dict(target_kind="plan", entry_kind="rr",
                                    stop_kind="tighter", risk_cap="budget"),
    "market/cap-budget": dict(target_kind="plan", entry_kind="market",
                              stop_kind="pb", risk_cap="budget"),
    "shelf/cap-budget": dict(target_kind="plan", entry_kind="shelf",
                             stop_kind="pb", risk_cap="budget"),
    "legx/cap-budget": dict(target_kind="legx", entry_kind="rr",
                            stop_kind="pb", risk_cap="budget"),
    "ext0.5/cap-budget": dict(target_kind="ext0.5", entry_kind="rr",
                              stop_kind="pb", risk_cap="budget"),
    "ext1.0/cap-budget": dict(target_kind="ext1.0", entry_kind="rr",
                              stop_kind="pb", risk_cap="budget"),
    "legx/cap-plan": dict(target_kind="legx", entry_kind="rr",
                          stop_kind="pb", risk_cap="plan"),
}


def run(dirs):
    from fast_parity import simulate
    from trading_engine.price_action import pullback as pb_read

    days = load(dirs)
    rows = []
    for day, recs in days.items():
        df = build_df(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            t = sig_trade(sig)
            a = float(r.get("atr") or 1.0) or 1.0
            pb = pb_read(df, i, t["direction"])
            base = simulate(i, t["direction"], t["entry_price"],
                            t["stop_loss"], t["take_profit"], H, L, C, LEDGER)
            outs = {}
            for name, kw in FAMILIES.items():
                try:
                    p = pairing(t, df, i, pb, a, **kw)
                except Exception:
                    p = None
                if p is None:
                    outs[name] = None
                    continue
                o = simulate(i, t["direction"], p["entry"], p["stop"], p["tp"],
                             H, L, C, LEDGER)
                outs[name] = dict(outcome=o["outcome"], pnl=o["pnl"],
                                  r=o["r_multiple"], **p)
            rows.append(dict(day=day, i=i, t=r["t"], path=t["setup_path"],
                             dir=t["direction"], a=a, close=float(C[i]),
                             entry=t["entry_price"], sl=t["stop_loss"],
                             tp=t["take_profit"], pb=pb, base=base, outs=outs,
                             df=df))
    return rows


def delta(rows, key):
    """What the pairing does to the PORTFOLIO: every converted trade replaces
    its own base trade, so the honest number is new - base per signal."""
    tot = 0.0
    for r in rows:
        p = r["outs"].get(key)
        if p is None:
            continue
        if p["outcome"] not in ("TP", "SL", "EOD"):
            continue
        tot += p["pnl"] - r["base"]["pnl"]
    return tot


def score_rows(rows, key=None):
    outs = [r["base"] if key is None else r["outs"][key] for r in rows]
    filled = [o for o in outs if o and o["outcome"] in ("TP", "SL", "EOD")]
    res = [o for o in filled if o["outcome"] in ("TP", "SL")]
    wins = [o for o in res if o["outcome"] == "TP"]
    pnl = sum(o["pnl"] for o in filled)
    return dict(n=len(outs), fills=len(filled), tp=len(wins),
                wr=100.0 * len(wins) / max(1, len(res)), pnl=pnl)


def report(dev_rows, hold_rows):
    print(f"{'pairing':32s} | {'dev (n=%d)' % len(dev_rows):38s} | holdout (n=%d)"
          % len(hold_rows))
    print(f"{'':32s} | {'fills TP  WR':22s} {'DELTA':>9s} {'cap':>4s} {'chg':>4s} | "
          f"{'fills TP  WR':22s} {'DELTA':>9s} {'cap':>4s} {'chg':>4s}")
    print("-" * 116)
    d, h = score_rows(dev_rows), score_rows(hold_rows)
    print(f"{'baseline (plan geometry)':32s} | {d['fills']:3d} {d['tp']:4d} "
          f"{d['wr']:5.1f}% {d['pnl']:+9.2f} {'-':>4s} {'-':>4s} | "
          f"{h['fills']:3d} {h['tp']:4d} {h['wr']:5.1f}% {h['pnl']:+9.2f} "
          f"{'-':>4s} {'-':>4s}")
    for k in FAMILIES:
        dd, hh = score_rows(dev_rows, k), score_rows(hold_rows, k)
        cd = sum(1 for r in dev_rows if r["outs"][k])
        ch = sum(1 for r in hold_rows if r["outs"][k])
        # how many never-filled theses this pairing actually converts
        capd = sum(1 for r in dev_rows
                   if r["base"]["outcome"] == "MISSED" and r["outs"][k]
                   and r["outs"][k]["outcome"] in ("TP", "SL", "EOD"))
        caph = sum(1 for r in hold_rows
                   if r["base"]["outcome"] == "MISSED" and r["outs"][k]
                   and r["outs"][k]["outcome"] in ("TP", "SL", "EOD"))
        changed = sum(1 for r in dev_rows if r["outs"][k])
        flag = "  <== positive both" if (dd["pnl"] > 0 and hh["pnl"] > 0) else ""
        dl_d, dl_h = delta(dev_rows, k), delta(hold_rows, k)
        print(f"{k:32s} | {dd['fills']:3d} {dd['tp']:4d} {dd['wr']:5.1f}% "
              f"{dl_d:+9.2f} {capd:4d} {changed:4d} | "
              f"{hh['fills']:3d} {hh['tp']:4d} {hh['wr']:5.1f}% "
              f"{dl_h:+9.2f} {caph:4d} {ch:4d}{flag}")


def detail(rows, keys, title):
    print(f"\n== {title}")
    print(f"{'time':17s} {'path':18s} {'dir':5s} {'state':20s} {'x':>5s} "
          f"{'risk0':>5s} {'entry':>8s} {'stop':>8s} {'tp':>8s} {'rr':>5s} "
          f"{'out':6s} {'pnl':>8s}  base")
    for r in rows:
        pb = r["pb"] or {}
        s = 1 if r["dir"] == "LONG" else -1
        x = (r["close"] - r["entry"]) * s / r["a"]
        for k in keys:
            p = r["outs"].get(k)
            if not p:
                continue
            print(f"{r['t'][:16]:17s} {r['path'][:18]:18s} {r['dir']:5s} "
                  f"{(pb.get('state') or '-'):20s} {x:+5.2f} "
                  f"{abs(r['entry'] - r['sl']) / r['a']:5.2f} "
                  f"{p['entry']:8.2f} {p['stop']:8.2f} {p['tp']:8.2f} "
                  f"{p['rr']:5.2f} {p['outcome']:6s} {p['pnl']:+8.2f}  "
                  f"{r['base']['outcome']:6s}({r['base']['pnl']:+.2f})")


def diag(rows):
    """Why each wish is or is not re-priceable: the binding quantity per case."""
    print(f"{'time':17s} {'path':18s} {'dir':5s} {'state':18s} {'x':>5s} "
          f"{'risk0':>5s} {'ce_d':>5s} {'mk_r':>5s} {'e0_r':>5s} "
          f"{'e_rr':>7s} {'e_d':>5s} {'rr_mk':>5s} {'rr_e0':>5s} why")
    for r in rows:
        pb = r["pb"] or {}
        s = 1 if r["dir"] == "LONG" else -1
        a = r["a"]
        close = r["close"]
        e0, sl0, tp0 = r["entry"], r["sl"], r["tp"]
        x = (close - e0) * s / a
        risk0 = abs(e0 - sl0) / a
        ce = pb.get("counter_extreme")
        if ce is None:
            print(f"{r['t'][:16]:17s} {r['path'][:18]:18s} {r['dir']:5s} "
                  f"{(pb.get('state') or '-'):18s} {x:+5.2f} {risk0:5.2f} "
                  f"{'--':>5s} {'--':>5s} {'--':>5s} {'--':>7s} {'--':>5s} "
                  f"{'--':>5s} {'--':>5s} no pullback (leg extending)")
            continue
        clear = max(_clearance(r["df"], r["i"], a), 0.35 * a)
        stop_pb = float(ce) - s * clear
        ce_d = (float(ce) - close) * s / a
        mk_r = abs(close - stop_pb) / a
        e0_r = abs(e0 - stop_pb) / a
        e_rr = entry_for_rr(tp0, stop_pb, MIN_RR)
        e_d = (close - e_rr) * s / a
        rr_mk = abs(tp0 - close) / max(mk_r * a, 1e-9)
        rr_e0 = abs(tp0 - e0) / max(e0_r * a, 1e-9)
        why = []
        if (stop_pb - e0) * s <= 0:
            why.append("pb stop not on stop side")
        if e0_r >= risk0:
            why.append("pb stop wider at plan entry")
        if e_d <= 0 or e_d >= x:
            why.append("1.2R entry is not nearer")
        if mk_r > RISK_MAX_ATR:
            why.append("market risk > budget")
        if abs(tp0 - e_rr) / max(abs(e_rr - stop_pb), 1e-9) < MIN_RR - 1e-9:
            why.append("rr solve")
        print(f"{r['t'][:16]:17s} {r['path'][:18]:18s} {r['dir']:5s} "
              f"{(pb.get('state') or '-'):18s} {x:+5.2f} {risk0:5.2f} "
              f"{ce_d:+5.2f} {mk_r:5.2f} {e0_r:5.2f} {e_rr:7.2f} {e_d:+5.2f} "
              f"{rr_mk:5.2f} {rr_e0:5.2f} {'; '.join(why) or 'OK'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=None)
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--keys", nargs="+", default=None)
    args = ap.parse_args()
    if args.dirs:
        rows = run(args.dirs)
        print(f"{len(rows)} signals")
        for k in (list(FAMILIES) if not args.keys else args.keys):
            sc = score_rows(rows, k)
            print(f"{k:32s} fills {sc['fills']:3d} TP {sc['tp']:3d} "
                  f"WR {sc['wr']:5.1f}% pnl {sc['pnl']:+8.2f}")
        if args.detail:
            detail(rows, args.keys or list(FAMILIES), "custom")
        if args.diag:
            diag(rows)
        return
    dev, hold = run(DEV), run(HOLD)
    print(f"dev {len(dev)} signals / holdout {len(hold)} signals")
    report(dev, hold)
    if args.detail:
        keys = args.keys or list(FAMILIES)
        detail(dev, keys, "dev")
        detail(hold, keys, "holdout")


if __name__ == "__main__":
    main()
