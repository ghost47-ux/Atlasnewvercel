"""
final_report.py — per-day performance of the harnessed chain, with and without
the play layer, over any set of result dirs.

Accounting is identical to play_probe's chain: every bar of every day is passed
through post_chain (the signal when the engine shipped one, None when it did
not, so the generator can price the bar), generator trades are de-duplicated 8
bars per direction, and every taken trade is simulated by fast_parity.simulate
(MARKET fills at the close, LIMIT/STOP only when a later bar trades the level,
SL beats TP inside one bar, TP never on the fill bar, resting orders expire
after the ledger window).

Usage:
    python final_report.py --dirs results/nov16_20
    python final_report.py --dirs results/unseen_oct --json /tmp/unseen.json
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict

import play_probe as P
from fast_parity import simulate

LEDGER = P.LEDGER


def days_of(dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.journal.jsonl")):
            day = f.split("/")[-1][:10]
            recs = [json.loads(l) for l in open(f)]
            recs.sort(key=lambda r: r["t"])
            if len(recs) >= 40:
                out[(d, day)] = recs
    return out


def arm(recs, df, i, sig, with_plays, last):
    ps = None
    if sig:
        ps = dict(bar_idx=i, direction=str(sig["direction"]).upper(),
                  entry_price=float(sig["entry"]), stop_loss=float(sig["sl"]),
                  take_profit=float(sig["tp"]),
                  execution_type=sig.get("exec_kind", "LIMIT"),
                  setup_path=str(sig.get("path", "")),
                  trader_read=(sig.get("trade") or {}).get("trader_read"))
    tr = P.post_chain(dict(ps), df, i, with_plays) if ps else P.post_chain(None, df, i, with_plays)
    if tr is not None and tr.get("gen_note"):
        if any(abs(i - j) < 8 for j in last.get(tr["direction"], [])):
            tr = None
        else:
            last.setdefault(tr["direction"], []).append(i)
    if tr is None:
        return None
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    s = simulate(i, tr["direction"], float(tr["entry_price"]),
                 float(tr["stop_loss"]), float(tr["take_profit"]), H, L, C, LEDGER)
    s["path"] = tr.get("setup_path", "")
    s["dir"] = tr["direction"]
    return s


def metrics(rows):
    fills = [r for r in rows if r and r["outcome"] in ("TP", "SL", "EOD")]
    tp = sum(1 for r in fills if r["outcome"] == "TP")
    sl = sum(1 for r in fills if r["outcome"] == "SL")
    eod = sum(1 for r in fills if r["outcome"] == "EOD")
    missed = sum(1 for r in rows if r and r["outcome"] == "MISSED")
    pnl = sum(r["pnl"] for r in fills)
    wins = [r["pnl"] for r in fills if r["pnl"] > 0]
    losses = [r["pnl"] for r in fills if r["pnl"] <= 0]
    eq = peak = dd = 0.0
    for r in fills:
        eq += r["pnl"]
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return dict(bars=len(rows), fills=len(fills), tp=tp, sl=sl, eod=eod, missed=missed,
                wr=100 * tp / max(tp + sl + eod, 1), pnl=pnl,
                ev=pnl / max(len(fills), 1),
                pf=(sum(wins) / abs(sum(losses))) if losses else float("inf"),
                dd=dd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    data = days_of(args.dirs)
    if not data:
        print("no journals found")
        return

    per_day = {}
    tot_off = defaultdict(float)
    tot_on = defaultdict(float)
    cnt_off = defaultdict(int)
    cnt_on = defaultdict(int)
    modes = Counter()
    paths_on = defaultdict(lambda: [0, 0, 0.0])   # fills, wins, pnl
    all_off, all_on = [], []

    for (d, day), recs in sorted(data.items(), key=lambda kv: kv[0][1]):
        df = P.build(recs)
        last_off, last_on = {}, {}
        rows_off, rows_on = [], []
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if r.get("mkt_mode"):
                modes[str(r["mkt_mode"])] += 1
            rows_off.append(arm(recs, df, i, sig, False, last_off))
            rows_on.append(arm(recs, df, i, sig, True, last_on))
        # r was the loop variable above; keep it simple: recompute modes separately
        m_off, m_on = metrics(rows_off), metrics(rows_on)
        per_day[day] = dict(off=m_off, on=m_on)
        for k, v in m_off.items():
            tot_off[k] += v
        for k, v in m_on.items():
            tot_on[k] += v
        all_off += [x for x in rows_off if x]
        all_on += [x for x in rows_on if x]
        for x in rows_on:
            if x and x["outcome"] in ("TP", "SL", "EOD"):
                b = paths_on[x["path"]]
                b[0] += 1
                b[1] += 1 if x["outcome"] == "TP" else 0
                b[2] += x["pnl"]

    print(f"## PERFORMANCE BY DAY   ({', '.join(args.dirs)}; {len(per_day)} days)")
    print(f"{'day':12s} | {'BASE fills':>10s} {'WR':>6s} {'pnl':>9s} | "
          f"{'PLAYS fills':>11s} {'TP':>3s} {'SL':>3s} {'EOD':>3s} {'MISS':>4s} "
          f"{'WR':>6s} {'pnl':>9s} {'EV':>7s} {'PF':>6s} {'DD':>8s}")
    for day in sorted(per_day):
        o, n = per_day[day]["off"], per_day[day]["on"]
        print(f"{day:12s} | {o['fills']:10d} {o['wr']:5.1f}% {o['pnl']:+9.2f} | "
              f"{n['fills']:11d} {n['tp']:3d} {n['sl']:3d} {n['eod']:3d} {n['missed']:4d} "
              f"{n['wr']:5.1f}% {n['pnl']:+9.2f} {n['ev']:+7.2f} "
              f"{n['pf']:6.2f} {n['dd']:+8.2f}")
    print("-" * 118)
    print(f"{'TOTAL':12s} | {int(tot_off['fills']):10d} {100*tot_off['tp']/max(tot_off['fills'],1):5.1f}% "
          f"{tot_off['pnl']:+9.2f} | {int(tot_on['fills']):11d} {int(tot_on['tp']):3d} "
          f"{int(tot_on['sl']):3d} {int(tot_on['eod']):3d} {int(tot_on['missed']):4d} "
          f"{100*tot_on['tp']/max(tot_on['fills'],1):5.1f}% {tot_on['pnl']:+9.2f} "
          f"{tot_on['pnl']/max(tot_on['fills'],1):+7.2f} "
          f"{(tot_on['tp'] and (sum(x['pnl'] for x in all_on if x['pnl']>0)/abs(sum(x['pnl'] for x in all_on if x['pnl']<=0)))) or 0:6.2f} "
          f"{tot_on['dd']:+8.2f}")
    print(f"\n   play layer delta: {tot_on['pnl'] - tot_off['pnl']:+.2f} pnl on "
          f"{int(tot_on['fills']) - int(tot_off['fills']):+d} fills, "
          f"WR {100*tot_on['tp']/max(tot_on['fills'],1):.1f}% vs {100*tot_off['tp']/max(tot_off['fills'],1):.1f}%")
    print(f"   regime mix (all bars): {dict(modes.most_common())}")
    print("\n## by path (with plays)")
    for p in sorted(paths_on, key=lambda p: -paths_on[p][2]):
        f, w, pnl = paths_on[p]
        print(f"   {p:22s} {f:3d} fills  WR {100*w/max(f,1):5.1f}%  pnl {pnl:+8.2f}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(dirs=args.dirs, per_day=per_day,
                           total_off={k: v for k, v in tot_off.items()},
                           total_on={k: v for k, v in tot_on.items()},
                           regime_mix=dict(modes),
                           by_path={p: dict(fills=v[0], wins=v[1], pnl=v[2])
                                    for p, v in paths_on.items()}, indent=1), fh)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
