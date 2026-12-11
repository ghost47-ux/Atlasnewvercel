"""pa_audit.py — the evidence layer for the adaptive-trading directive.

Three jobs, all from the journal tapes + their own OHLC (no engine run):

  1. CANONICAL COUNTS.  One definition per metric, computed once, so no report
     mixes a TP/SL-resolved win rate with a win-share of all fills.
  2. DEAD-ON-ARRIVAL, RECOMPUTED.  For every filled trade, walk the bars after
     the fill and measure MFE/MAE independently of the journal's own outcome
     dict.  Report the share of losers that never reached 1/3 of planned reward
     and the median MFE/reward of the losers.
  3. MISSED DISPLACEMENT.  Scan every bar, including bars where the engine
     emitted nothing, for a CAUSAL opportunity: an intact leg whose pullback
     has finished (price_action.pullback state PAUSING/REJECTING/
     COMPLETE_UNCONFIRMED), a shelf entry that pays >= MIN_RR to the leg's own
     extreme, and a stop inside the risk budget.  Only after the decision is
     fixed are the following bars read, to score the outcome.  Overlapping bars
     describing the same move are deduplicated.

  python3 pa_audit.py [--dirs D ...] [--json out.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

LEDGER = 8
MIN_RR = 1.20
RISK_MIN_ATR = 0.35
RISK_MAX_ATR = 2.20
CLEAR = 0.30          # structural clearance beyond the invalidation, ATR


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


def canon(days, simulate):
    """Canonical counts over every journal day, one definition each."""
    c = Counter()
    pnl = defaultdict(float)
    fills = []
    for day, recs in days.items():
        df = build_df(recs)
        H, L, C = df["high"].to_numpy(float), df["low"].to_numpy(float), \
            df["close"].to_numpy(float)
        sig_bars = 0
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            sig_bars += 1
            c["signals"] += 1
            try:
                o = simulate(i, str(sig["direction"]).upper(), float(sig["entry"]),
                             float(sig["sl"]), float(sig["tp"]), H, L, C, LEDGER)
            except Exception:
                continue
            oc = o["outcome"]
            c["exec_" + oc] += 1
            if oc == "MISSED":
                continue
            c["fills"] += 1
            pnl["fills"] += float(o["pnl"])
            pnl[oc] += float(o["pnl"])
            if oc == "EOD":
                c["eod"] += 1
            if oc == "TP":
                c["tp"] += 1
            if oc == "SL":
                c["sl"] += 1
            fills.append(dict(day=day, i=i, path=str(sig.get("path")),
                              dir=str(sig["direction"]).upper(),
                              entry=float(sig["entry"]), sl=float(sig["sl"]),
                              tp=float(sig["tp"]), outcome=oc,
                              pnl=float(o["pnl"]), fill_bar=o.get("fill_price"),
                              mfe=float(o.get("mfe") or 0.0),
                              mae=float(o.get("mae") or 0.0),
                              bars=o.get("bars_held") or 0,
                              risk=abs(float(sig["entry"]) - float(sig["sl"]))))
    resolved = c["tp"] + c["sl"]
    c["resolved"] = resolved
    return c, pnl, fills


def doa(days, fills, simulate):
    """Independent MFE/MAE walk from the fill bar, and the DoA share."""
    rows = []
    by_day = {}
    for day, recs in days.items():
        df = build_df(recs)
        by_day[day] = (df, df["high"].to_numpy(float),
                       df["low"].to_numpy(float), df["close"].to_numpy(float))
    for f in fills:
        if f["outcome"] not in ("SL", "TP", "EOD"):
            continue
        df, H, L, C = by_day[f["day"]]
        # the fill bar under the honest model
        i = f["i"]
        e, sl, tp = f["entry"], f["sl"], f["tp"]
        s = 1 if f["dir"] == "LONG" else -1
        close = float(C[i])
        fill_bar = i if abs(e - close) <= 5.0 else None
        if fill_bar is None:
            for j in range(i + 1, len(C)):
                if (L[j] <= e) if s > 0 else (H[j] >= e):
                    fill_bar = j
                    break
        if fill_bar is None:
            continue
        risk = abs(e - sl)
        if risk <= 0:
            continue
        mfe = mae = 0.0
        exit_bar = None
        for j in range(fill_bar + 1, len(C)):
            fav = (H[j] - e) * s
            adv = (e - L[j]) * s
            # adverse is what the bar actually did against the fill
            adv = (e - L[j]) if s > 0 else (H[j] - e)
            mfe = max(mfe, fav)
            mae = max(mae, adv)
            if (L[j] <= sl) if s > 0 else (H[j] >= sl):
                exit_bar = j
                break
            if (H[j] >= tp) if s > 0 else (L[j] <= tp):
                exit_bar = j
                break
        reward = abs(tp - e)
        rows.append(dict(**f, mfe_r=mfe / risk, mae_r=mae / risk,
                         mfe_share=(mfe / reward) if reward else 0.0,
                         bars_to_exit=(exit_bar - fill_bar) if exit_bar else None))
    losers = [r for r in rows if r["outcome"] == "SL"]
    winners = [r for r in rows if r["outcome"] == "TP"]
    out = dict(n=len(rows), losers=len(losers), winners=len(winners))
    if losers:
        out.update(
            los_doa_third=sum(1 for r in losers if r["mfe_share"] < 1 / 3),
            los_med_mfe_share=float(np.median([r["mfe_share"] for r in losers])),
            los_med_mfe_r=float(np.median([r["mfe_r"] for r in losers])),
            los_med_mae_r=float(np.median([r["mae_r"] for r in losers])),
            los_mae_p25=float(np.percentile([r["mae_r"] for r in losers], 25)),
            los_mae_p75=float(np.percentile([r["mae_r"] for r in losers], 75)),
            los_reached_half_r=sum(1 for r in losers if r["mfe_r"] >= 0.5),
            los_med_bars=float(np.median([r["bars_to_exit"] or 0 for r in losers])),
        )
    if winners:
        out.update(win_med_mfe_r=float(np.median([r["mfe_r"] for r in winners])),
                   win_med_bars=float(np.median([r["bars_to_exit"] or 0
                                                 for r in winners])))
    return out, rows


def missed(days, simulate):
    """Causal opportunities the engine never emitted, deduplicated."""
    from trading_engine.price_action import pullback as pb_read

    drop = Counter()
    opps = []
    for day, recs in days.items():
        df = build_df(recs)
        H, L, C = df["high"].to_numpy(float), df["low"].to_numpy(float), \
            df["close"].to_numpy(float)
        atr = df["atr"].to_numpy(float)
        sig_bars = {}
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if sig:
                sig_bars.setdefault(str(sig["direction"]).upper(), set()).add(i)
        last_by_dir = {}
        for i in range(12, len(recs) - 1):
            for d in ("LONG", "SHORT"):
                if d in sig_bars and any(abs(i - k) <= 2 for k in sig_bars[d]):
                    continue                       # the engine already took it
                if d in last_by_dir and i - last_by_dir[d] < 4:
                    continue                       # same move, already counted
                pb = pb_read(df, i, d)
                if not pb:
                    drop["no_leg"] += 1
                    continue
                if pb["state"] not in (
                        "PAUSING", "REJECTING", "COMPLETE_UNCONFIRMED"):
                    drop["pb_" + pb["state"].lower()] += 1
                    continue
                if pb["completion"] < 0.55:
                    drop["not_complete"] += 1
                    continue
                lg = pb["leg"]
                if not lg or lg["size_atr"] < 1.5:
                    drop["small_leg"] += 1
                    continue
                s = 1 if d == "LONG" else -1
                a = float(atr[i])
                entry = float(pb["shelf"]) if pb["state"] == "PAUSING" else float(C[i])
                # the pullback entry's own invalidation: beyond the counter-leg
                # extreme (the leg origin is the wider, later invalidation and
                # is what made most of these plans exceed the risk budget)
                ce = float(pb.get("counter_extreme", lg["origin"]))
                stop = (min(ce, entry) - CLEAR * a) if s > 0 else (max(ce, entry) + CLEAR * a)
                risk = abs(entry - stop)
                if not (RISK_MIN_ATR * a <= risk <= RISK_MAX_ATR * a):
                    drop["risk"] += 1
                    continue
                # The single target: the leg's own extreme when that pays; the
                # measured-move projection of the leg when the retracement is
                # too deep for the retest alone to pay MIN_RR.
                span = abs(float(lg["extreme"]) - float(lg["origin"]))
                tp = float(lg["extreme"])
                reward = (tp - entry) * s
                if reward <= 0 or reward / risk < MIN_RR:
                    tp = float(lg["extreme"]) + s * 0.5 * span
                    reward = (tp - entry) * s
                if reward <= 0 or reward / risk < MIN_RR:
                    drop["rr"] += 1
                    continue
                o = simulate(i, d, entry, stop, tp, H, L, C, LEDGER)
                if o["outcome"] == "MISSED":
                    drop["unfilled"] += 1
                    continue
                opps.append(dict(day=day, bar=i, t=recs[i]["t"], dir=d,
                                 state=pb["state"], path="PULLBACK_COMPLETION",
                                 entry=entry, stop=stop, tp=tp,
                                 risk_atr=risk / a, rr=reward / risk,
                                 outcome=o["outcome"], pnl=float(o["pnl"]),
                                 mfe_atr=(abs(tp - entry) / a),
                                 completion=pb["completion"],
                                 depth=pb["depth_frac"]))
                last_by_dir[d] = i
    return opps, drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+",
                    default=["results/nov16_20", "results/unseen_oct",
                             "results/sept_base"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    sys_path = os.path.dirname(os.path.abspath(__file__))
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from fast_parity import simulate

    days = load(args.dirs)
    c, pnl, fills = canon(days, simulate)
    d_stats, rows = doa(days, fills, simulate)
    opps, drop = missed(days, simulate)

    print(f"days: {len(days)}  bars: {sum(len(r) for r in days.values())}")
    print("\n── CANONICAL COUNTS ─────────────────────────────────────────────")
    print(f"  emitted signals          {c['signals']}")
    print(f"  filled trades            {c['fills']}")
    print(f"  TP-resolved              {c['tp']}")
    print(f"  SL-resolved              {c['sl']}")
    print(f"  EOD / other              {c['eod']}")
    print(f"  unresolved fills         "
          f"{c['fills'] - c['tp'] - c['sl'] - c['eod']}")
    print(f"  missed orders            {c['exec_MISSED']}"
          f"  ({dict((k[5:], v) for k, v in c.items() if k.startswith('exec_') and k != 'exec_MISSED')})")
    print(f"  TP/SL-resolved WR        "
          f"{100 * c['tp'] / max(1, c['resolved']):.1f}%")
    print(f"  win share of all fills   "
          f"{100 * c['tp'] / max(1, c['fills']):.1f}%")
    print(f"  PnL (fills)              {pnl['fills']:+.2f}")

    print("\n── DEAD-ON-ARRIVAL, RECOMPUTED FROM OHLC ────────────────────────")
    for k, v in d_stats.items():
        print(f"  {k:22s} {v:.2f}" if isinstance(v, float) else
              f"  {k:22s} {v}")

    print("\n── MISSED DISPLACEMENT (causal pullback-completion) ────────────")
    if opps:
        by_out = Counter(o["outcome"] for o in opps)
        tp = by_out.get("TP", 0)
        res = tp + by_out.get("SL", 0)
        print(f"  unique opportunities     {len(opps)}")
        print(f"  outcomes                 {dict(by_out)}")
        print(f"  TP share (resolved)      {100 * tp / max(1, res):.1f}%")
        print(f"  pnl                      {sum(o['pnl'] for o in opps):+.2f}")
        print(f"  median favourable        "
              f"{np.median([o['mfe_atr'] for o in opps]):.2f} ATR")
        print(f"  median RR                {np.median([o['rr'] for o in opps]):.2f}")
        print("  by state: " + str(dict(Counter(o["state"] for o in opps))))
        print("  by dir:   " + str(dict(Counter(o["dir"] for o in opps))))
        for o in opps[:12]:
            print(f"    {o['t']} {o['dir']:5s} {o['state']:20s} "
                  f"entry {o['entry']:.2f} rr {o['rr']:.2f} -> "
                  f"{o['outcome']} {o['pnl']:+.2f}")
    else:
        print("  none")
    print(f"  funnel: {dict(drop)}")

    if args.json:
        json.dump(dict(counts=dict(c), pnl=dict(pnl), doa=d_stats,
                       missed=opps), open(args.json, "w"), indent=1, default=str)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
