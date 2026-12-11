"""pa_variants.py — per-signal decision table + honest A/B of candidate rules.

Every candidate change to the signal layer is expressed here FIRST as a rule
that maps `(trade, tape, pullback read) -> trade | None`, and scored on the same
honest fill model the machine uses (`fast_parity.simulate`).  A rule only goes
into `trading_engine/` if it beats the baseline on the tapes, and the numbers
that decided it are printed here so they can be reproduced.

  python3 pa_variants.py --table          per-signal read + outcome
  python3 pa_variants.py --rules          baseline vs each candidate rule
  python3 pa_variants.py --cells          outcome by pullback cell x rule
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LEDGER = 8
DIRS = ("results/nov16_20", "results/unseen_oct", "results/sept_base")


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


# ── the candidate rules under test ──────────────────────────────────────────
# Each takes (trade, df, i, pb, a) and returns a trade dict or None (stand down).
# They are deliberately expressed as TRADER DECISIONS, not as PnL filters.

def r_base(t, df, i, pb, a):
    return t


def r_standdown_rejecting(t, df, i, pb, a):
    """A wick that refused the pullback but did not reclaim the counter-leg's
    extreme is a level being consumed, not defended: no bid belongs on it."""
    if pb and pb["state"] == "REJECTING" and not pb["reclaim"]:
        return None
    return t


def r_standdown_advancing(t, df, i, pb, a):
    """The entry is being rested while the counter-move is still travelling:
    the order is filled mid-pullback by construction."""
    if pb and pb["state"] == "ADVANCING" and pb["counters"] >= 2:
        return None
    return t


def r_standdown_invalidating(t, df, i, pb, a):
    if pb and pb["state"] == "INVALIDATING":
        return None
    return t


def r_standdown_both(t, df, i, pb, a):
    t = r_standdown_rejecting(t, df, i, pb, a)
    if t is None:
        return None
    return r_standdown_advancing(t, df, i, pb, a)


def _rewrite(t, entry):
    out = dict(t)
    out["entry_price"] = round(float(entry), 2)
    out["execution_type"] = "LIMIT"
    return out


def r_reject_market(t, df, i, pb, a):
    """Buy the rejection at the market instead of bidding under the wick."""
    if pb and pb["state"] == "REJECTING" and not pb["reclaim"]:
        close = float(df["close"].iloc[i])
        s = 1 if t["direction"] == "LONG" else -1
        risk = abs(close - float(t["stop_loss"]))
        if risk > 0 and (float(t["take_profit"]) - close) * s / risk >= 1.2:
            return _rewrite(t, close)
    return t


def r_advancing_shelf(t, df, i, pb, a):
    """Rest the quote where an advancing pullback completes (same stop/target)."""
    if not pb or pb["state"] != "ADVANCING" or pb["counters"] < 2:
        return t
    shelf = pb.get("shelf")
    if shelf is None:
        return t
    s = 1 if t["direction"] == "LONG" else -1
    close = float(df["close"].iloc[i])
    if (close - float(shelf)) * s <= 0.05 * a:
        return t
    risk_new = abs(float(shelf) - float(t["stop_loss"]))
    if risk_new < 0.35 * a:
        return t
    if risk_new > abs(float(t["entry_price"]) - float(t["stop_loss"])):
        return t
    if (float(t["take_profit"]) - float(shelf)) * s / risk_new < 1.2:
        return t
    return _rewrite(t, shelf)


def r_invalidating_opposite(t, df, i, pb, a):
    """The leg has been given back: the thesis is dead, keep the bar."""
    return t


def _budget_ok(t, entry, a, risk_cap=2.20, keep_tp=True):
    s = 1 if t["direction"] == "LONG" else -1
    risk = abs(float(entry) - float(t["stop_loss"]))
    if risk <= 0 or risk > risk_cap * a:
        return False
    if keep_tp and (float(t["take_profit"]) - float(entry)) * s / risk < 1.2:
        return False
    return True


def _reach(t, df, i, pb, a, far, where, risk_cap=2.20):
    """The plan's quote is a wish: further than the tape reaches, so it is
    never filled.  Re-express the SAME thesis (same structural stop, same single
    target) at the price the retracement actually completes at, inside the risk
    budget.  Nothing is widened: the stop is unchanged and still the structural
    invalidation; only the entry stops being a wish."""
    if not pb:
        return t
    s = 1 if t["direction"] == "LONG" else -1
    close = float(df["close"].iloc[i])
    e = float(t["entry_price"])
    x = (close - e) * s
    if x <= far * a:
        return t
    shelf = pb.get("shelf")
    if where == "shelf":
        if shelf is None:
            return t
        cand = float(shelf)
        if (close - cand) * s <= 0.05 * a or (close - cand) * s >= x:
            return t
    else:
        cand = close
    if not _budget_ok(t, cand, a, risk_cap):
        return t
    return _rewrite(t, cand)


def r_reach_shelf_1(t, df, i, pb, a):
    return _reach(t, df, i, pb, a, 1.0, "shelf")


def r_reach_shelf_15(t, df, i, pb, a):
    return _reach(t, df, i, pb, a, 1.5, "shelf")


def r_reach_market_1(t, df, i, pb, a):
    return _reach(t, df, i, pb, a, 1.0, "market")


def r_reach_shelf_1_cap1(t, df, i, pb, a):
    return _reach(t, df, i, pb, a, 1.0, "shelf", risk_cap=1.20)


def r_reach_shelf_1_complete(t, df, i, pb, a):
    """Same, but only when the pullback has demonstrably finished -- a wish
    inside a pullback that is still travelling is not the same thesis."""
    if pb.get("state") not in ("COMPLETE_UNCONFIRMED", "PAUSING", "REJECTING"):
        return t
    return _reach(t, df, i, pb, a, 1.0, "shelf")


def _clear(df, i, a):
    from trading_engine.opportunity_gen import _clearance
    return _clearance(df, i, a)


def _stop_at(t, df, i, pb, a, pad, floor=0.35):
    """Price the invalidation from the structure that actually decided the bar:
    the pullback's own extreme, not the leg-wide counter extreme.  Tighter risk
    is allowed only where the tape gives a real invalidation to price it from.
    """
    if not pb or pb.get("counter_extreme") is None:
        return t
    s = 1 if t["direction"] == "LONG" else -1
    ce = float(pb["counter_extreme"])
    e = float(t["entry_price"])
    if (e - ce) * s <= 0:          # the counter extreme is not on the stop side
        return t
    clear = max(_clear(df, i, a), pad * a)
    stop = ce - s * clear
    risk_new = abs(e - stop)
    risk_old = abs(e - float(t["stop_loss"]))
    if risk_new >= risk_old:       # never wider
        return t
    if risk_new < floor * a:       # inside ordinary movement: not an invalidation
        return t
    if (float(t["take_profit"]) - e) * s / risk_new < 1.2:
        return t
    out = dict(t)
    out["stop_loss"] = round(stop, 2)
    return out


def r_stop_pb_035(t, df, i, pb, a):
    return _stop_at(t, df, i, pb, a, 0.35)


def r_stop_pb_050(t, df, i, pb, a):
    return _stop_at(t, df, i, pb, a, 0.50)


def r_stop_pb_075(t, df, i, pb, a):
    return _stop_at(t, df, i, pb, a, 0.75)


def r_stop_pb_complete(t, df, i, pb, a):
    if not pb or pb.get("state") not in ("COMPLETE_UNCONFIRMED", "PAUSING"):
        return t
    return _stop_at(t, df, i, pb, a, 0.50)


def _market_if_waiting(t, df, i, pb, a, states):
    """The pullback has finished.  A quote resting further out is a bet on a
    DEEPER pullback -- i.e. on the read being wrong -- so it fills precisely
    when the thesis has failed.  Take the finished pullback where it is."""
    if not pb or pb.get("state") not in states:
        return t
    s = 1 if t["direction"] == "LONG" else -1
    close = float(df["close"].iloc[i])
    e = float(t["entry_price"])
    x = (close - e) * s
    if x <= 0.25 * a:              # already at the market: nothing to convert
        return t
    risk = abs(close - float(t["stop_loss"]))
    if risk <= 0 or risk > 2.20 * a:
        return t
    if (float(t["take_profit"]) - close) * s / risk < 1.2:
        return t
    return _rewrite(t, close)


def r_complete_market(t, df, i, pb, a):
    return _market_if_waiting(t, df, i, pb, a,
                              ("COMPLETE_UNCONFIRMED", "PAUSING"))


def r_complete_market_all(t, df, i, pb, a):
    return _market_if_waiting(t, df, i, pb, a,
                              ("COMPLETE_UNCONFIRMED", "PAUSING", "REJECTING"))


def r_complete_market_cap(t, df, i, pb, a):
    """Same, but the risk the market entry now carries must still sit inside
    the plan's own budget (x beyond which the market entry is a chase)."""
    if pb and (pb.get("state") or "") in ("COMPLETE_UNCONFIRMED", "PAUSING"):
        s = 1 if t["direction"] == "LONG" else -1
        close = float(df["close"].iloc[i])
        e = float(t["entry_price"])
        x = (close - e) * s
        if 0.25 * a < x <= 0.80 * a:
            risk = abs(close - float(t["stop_loss"]))
            if risk > 0 and abs(e - float(t["stop_loss"])) * 1.25 >= risk \
                    and (float(t["take_profit"]) - close) * s / risk >= 1.2:
                return _rewrite(t, close)
    return t


def r_stop_pb_035_valid(t, df, i, pb, a):
    """Tighter invalidation, but only where the pullback is a real pullback
    (not INVALIDATING, which is the leg being given back)."""
    if pb and pb.get("state") == "INVALIDATING":
        return t
    return _stop_at(t, df, i, pb, a, 0.35)


def r_stop_pb_035_standdown_inv(t, df, i, pb, a):
    if pb and pb.get("state") == "INVALIDATING":
        return None
    return _stop_at(t, df, i, pb, a, 0.35)


def _prob(df, i, t):
    try:
        from trading_engine.entry_intel import fill_probability
        return float(fill_probability(df, i, t["direction"],
                                      float(t["entry_price"])))
    except Exception:
        return 1.0


def r_complete_market_wish(t, df, i, pb, a):
    """Take it at the market only where the resting quote is a WISH -- the
    tape's own fill probability says the order was not going to be filled."""
    if not pb or pb.get("state") not in ("COMPLETE_UNCONFIRMED", "PAUSING",
                                        "REJECTING"):
        return t
    if _prob(df, i, t) >= 0.55:
        return t
    return _market_if_waiting(t, df, i, pb, a,
                              ("COMPLETE_UNCONFIRMED", "PAUSING", "REJECTING"))


def r_reject_market_wish(t, df, i, pb, a):
    if not pb or pb.get("state") != "REJECTING":
        return t
    if _prob(df, i, t) >= 0.55:
        return t
    return _market_if_waiting(t, df, i, pb, a, ("REJECTING",))


def r_combo_wish(t, df, i, pb, a):
    t = r_complete_market_wish(t, df, i, pb, a)
    if t is None:
        return None
    return _stop_at(t, df, i, pb, a, 0.35)


def r_combo(t, df, i, pb, a):
    """Both decisions together: take a finished pullback where it is, and price
    the invalidation from that same pullback's extreme."""
    t = _market_if_waiting(t, df, i, pb, a,
                           ("COMPLETE_UNCONFIRMED", "PAUSING", "REJECTING"))
    if t is None:
        return None
    return _stop_at(t, df, i, pb, a, 0.35)


def r_combo_sd_inv(t, df, i, pb, a):
    """Both decisions, and stand down when the leg is being given back."""
    if pb and pb.get("state") == "INVALIDATING":
        return None
    return r_combo(t, df, i, pb, a)


RULES = {
    "base": r_base,
    "standdown_rejecting": r_standdown_rejecting,
    "standdown_advancing": r_standdown_advancing,
    "standdown_invalidating": r_standdown_invalidating,
    "standdown_both": r_standdown_both,
    "reject_market": r_reject_market,
    "advancing_shelf": r_advancing_shelf,
    "reach_shelf_1.0": r_reach_shelf_1,
    "reach_shelf_1.5": r_reach_shelf_15,
    "reach_market_1.0": r_reach_market_1,
    "reach_shelf_cap1.2": r_reach_shelf_1_cap1,
    "reach_shelf_complete": r_reach_shelf_1_complete,
    "stop_pb_0.35": r_stop_pb_035,
    "stop_pb_0.50": r_stop_pb_050,
    "stop_pb_0.75": r_stop_pb_075,
    "stop_pb_complete": r_stop_pb_complete,
    "stop_pb_0.35_valid": r_stop_pb_035_valid,
    "stop_pb_0.35+sd_inv": r_stop_pb_035_standdown_inv,
    "complete_market": r_complete_market,
    "complete_market_all": r_complete_market_all,
    "complete_market_cap": r_complete_market_cap,
    "combo": r_combo,
    "combo+sd_inv": r_combo_sd_inv,
    "complete_market_wish": r_complete_market_wish,
    "reject_market_wish": r_reject_market_wish,
    "combo_wish": r_combo_wish,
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
        atr = df["atr"].to_numpy(float)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            t = sig_trade(sig)
            d = t["direction"]
            a = float(atr[i]) or 1.0
            pb = pb_read(df, i, d)
            base = simulate(i, d, t["entry_price"], t["stop_loss"],
                            t["take_profit"], H, L, C, LEDGER)
            outs = {}
            for name, fn in RULES.items():
                try:
                    nt = fn(dict(t), df, i, pb, a)
                except Exception:
                    nt = dict(t)
                if nt is None:
                    outs[name] = dict(outcome="STANDDOWN", pnl=0.0, r=None,
                                      entry=None)
                    continue
                o = simulate(i, nt["direction"], float(nt["entry_price"]),
                             float(nt["stop_loss"]), float(nt["take_profit"]),
                             H, L, C, LEDGER)
                outs[name] = dict(outcome=o["outcome"], pnl=o["pnl"],
                                  r=o["r_multiple"], entry=float(nt["entry_price"]))
            rows.append(dict(day=day, i=i, t=r["t"], path=t["setup_path"], dir=d,
                             a=a, close=float(C[i]), entry=t["entry_price"],
                             sl=t["stop_loss"], tp=t["take_profit"],
                             pb=pb, base=base, outs=outs))
    return rows


def table(rows):
    print(f"{'time':17s} {'path':20s} {'dir':5s} {'close':>8s} {'entry':>8s} "
          f"{'x':>5s} {'risk':>5s} {'rr':>5s} {'state':16s} {'cmp':>5s} "
          f"{'cnt':>3s} {'dep':>5s} {'dec':>5s} {'pse':>3s} {'rcl':>3s} {'out':6s} {'pnl':>8s}")
    for r in rows:
        pb = r["pb"] or {}
        s = 1 if r["dir"] == "LONG" else -1
        x = (r["close"] - r["entry"]) * s / r["a"]
        risk = abs(r["entry"] - r["sl"]) / r["a"]
        rr = abs(r["tp"] - r["entry"]) / max(abs(r["entry"] - r["sl"]), 1e-9)
        print(f"{r['t'][:16]:17s} {r['path'][:20]:20s} {r['dir']:5s} "
              f"{r['close']:8.2f} {r['entry']:8.2f} {x:+5.2f} {risk:5.2f} "
              f"{rr:5.2f} {(pb.get('state') or '-'):16s} "
              f"{(pb.get('completion') if pb else 0):5.2f} "
              f"{(pb.get('counters') if pb else 0):3d} "
              f"{(pb.get('depth_frac') if pb else 0):5.2f} "
              f"{(pb.get('decel') if pb else 0):5.2f} "
              f"{str(pb.get('pause') if pb else '-'):>3s} "
              f"{str(pb.get('reclaim') if pb else '-'):>3s} "
              f"{r['base']['outcome']:6s} {r['base']['pnl']:+8.2f}")


def score(rows, name, label=None):
    outs = [r["outs"][name] for r in rows]
    fills = [o for o in outs if o["outcome"] in ("TP", "SL", "EOD")]
    res = [o for o in outs if o["outcome"] in ("TP", "SL")]
    wins = [o for o in res if o["outcome"] == "TP"]
    pnl = sum(o["pnl"] for o in outs)
    sd = sum(1 for o in outs if o["outcome"] == "STANDDOWN")
    ms = sum(1 for o in outs if o["outcome"] == "MISSED")
    print(f"  {label or name:22s} fills {len(fills):3d}  TP {len(wins):3d}  "
          f"WR {100 * len(wins) / max(1, len(res)):5.1f}%  pnl {pnl:+8.2f}  "
          f"standdown {sd:2d}  missed {ms:2d}")


def rules(rows):
    print(f"signals: {len(rows)}")
    for name in RULES:
        score(rows, name)


def cells(rows):
    print("cell x rule (fills / WR / pnl):")
    states = sorted({(r["pb"] or {}).get("state") or "NONE" for r in rows})
    for st in states:
        sub = [r for r in rows if ((r["pb"] or {}).get("state") or "NONE") == st]
        print(f"\n-- {st} (n={len(sub)})")
        for name in RULES:
            outs = [r["outs"][name] for r in sub]
            res = [o for o in outs if o["outcome"] in ("TP", "SL")]
            wins = [o for o in res if o["outcome"] == "TP"]
            print(f"   {name:22s} n {len(outs):2d} fills "
                  f"{sum(1 for o in outs if o['outcome'] in ('TP','SL','EOD')):2d} "
                  f"WR {100 * len(wins) / max(1, len(res)):5.1f}% "
                  f"pnl {sum(o['pnl'] for o in outs):+8.2f}")


def debug_miss(rows):
    print(f"{'time':17s} {'path':18s} {'dir':5s} {'x':>5s} {'shelf_d':>8s} "
          f"{'risk':>5s} {'risk_new':>8s} {'rr_new':>6s} {'state':16s} {'leg':>5s}")
    for r in rows:
        if r["base"]["outcome"] != "MISSED":
            continue
        pb = r["pb"] or {}
        s = 1 if r["dir"] == "LONG" else -1
        x = (r["close"] - r["entry"]) * s / r["a"]
        sh = pb.get("shelf")
        sd = (r["close"] - float(sh)) * s / r["a"] if sh is not None else float("nan")
        rn = abs(float(sh) - r["sl"]) / r["a"] if sh is not None else float("nan")
        rrn = ((r["tp"] - float(sh)) * s / abs(float(sh) - r["sl"])) \
            if sh is not None and abs(float(sh) - r["sl"]) > 0 else float("nan")
        lg = (pb.get("leg") or {}).get("size_atr", 0)
        print(f"{r['t'][:16]:17s} {r['path'][:18]:18s} {r['dir']:5s} {x:+5.2f} "
              f"{sd:8.2f} {abs(r['entry'] - r['sl']) / r['a']:5.2f} {rn:8.2f} "
              f"{rrn:6.2f} {(pb.get('state') or '-'):16s} {lg:5.2f}")


def changes(rows, which=("combo",)):
    for name in which:
        print(f"\n-- {name}: every signal whose decision changed")
        for r in rows:
            b, o = r["base"], r["outs"][name]
            if (b["outcome"], round(b["pnl"], 2)) == (o["outcome"], round(o["pnl"], 2)):
                continue
            pb = r["pb"] or {}
            s = 1 if r["dir"] == "LONG" else -1
            x = (r["close"] - r["entry"]) * s / r["a"]
            print(f"   {r['t'][:16]} {r['path'][:20]:20s} {r['dir']:5s} "
                  f"{(pb.get('state') or '-'):16s} x={x:+.2f} "
                  f"entry {r['entry']:.2f}->{(o['entry'] if o['entry'] else 0):.2f} "
                  f"| {b['outcome']:6s}({b['pnl']:+7.2f}) -> "
                  f"{o['outcome']:6s}({o['pnl']:+7.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=list(DIRS))
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--cells", action="store_true")
    ap.add_argument("--miss", action="store_true")
    ap.add_argument("--changes", action="store_true")
    args = ap.parse_args()
    rows = run(args.dirs)
    if args.table:
        table(rows)
    if args.rules:
        rules(rows)
    if args.cells:
        cells(rows)
    if args.miss:
        debug_miss(rows)
    if args.changes:
        changes(rows, ("combo", "stop_pb_0.35", "complete_market_all"))
    if not (args.table or args.rules or args.cells):
        rules(rows)


if __name__ == "__main__":
    main()
