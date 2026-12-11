"""
entry_probe.py — where the chain's own geometry stands vs what the entry-intel
layer (Part 4) and the stop diagnosis (Part 5) would decide.

For every journal signal this prints, at the bar the engine decided on:
  * the chain's FINAL geometry (the real post-selection chain WITH path_plays)
  * the scenario read: family / stage / impulse_continuation / unstable_vol
  * `select_entry`'s proposal (entry, stop, fillP, validity) and whether it
    differs from the shipped quote
  * `diagnose_stop`'s verdict on the shipped quote

Nothing here decides anything; it is the evidence a wiring change has to answer.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import play_probe as P
from fast_parity import simulate
from trading_engine.scenario import read as scread
from trading_engine.micro_structure import continuation_stage, vol_texture
from trading_engine.entry_intel import select_entry, fill_probability
from trading_engine.path_plays import diagnose_stop, GEARS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=list(P.FINAL_DIRS))
    ap.add_argument("--only-missed", action="store_true")
    args = ap.parse_args()

    recs_by_day = P.load(tuple(args.dirs))
    verdicts = Counter()
    proposals = Counter()
    rows = []
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = P.build(recs)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            d = str(sig["direction"]).upper()
            path = str(sig.get("path", ""))
            ps = dict(bar_idx=i, direction=d, entry_price=float(sig["entry"]),
                      stop_loss=float(sig["sl"]), take_profit=float(sig["tp"]),
                      execution_type=sig.get("exec_kind", "LIMIT"), setup_path=path)
            tr = P.post_chain(dict(ps), df, i, True)
            if tr is None:
                continue
            a = float(df["atr"].iloc[i]) or 1.0
            close = float(df["close"].iloc[i])
            s = 1 if d == "LONG" else -1
            e, sl, tp = (float(tr["entry_price"]), float(tr["stop_loss"]),
                         float(tr["take_profit"]))
            sim = simulate(i, d, e, sl, tp, df["high"].to_numpy(float),
                           df["low"].to_numpy(float), df["close"].to_numpy(float), P.LEDGER)
            sc = scread(df, i, d)
            stage = continuation_stage(df, i, d)
            x = (close - e) * s / a
            risk = abs(e - sl) / a
            budget = abs(e - sl)
            cur_fp = fill_probability(df, i, d, e)
            pick = select_entry(df, i, d, tp, budget) if budget > 0 else None
            diag = diagnose_stop(tr, df, i)
            verdicts[diag] += 1
            if pick is not None:
                proposals["HAS_PICK"] += 1
                if abs(pick["entry"] - e) >= 0.10 * a:
                    proposals["PICK_DIFFERS"] += 1
            else:
                proposals["NO_PICK"] += 1
            rows.append(dict(
                t=r["t"][:16], path=path, gear=path in GEARS, dir=d,
                out=sim["outcome"], pnl=sim["pnl"], x=round(x, 2), risk=round(risk, 2),
                fam=sc.get("family"), stage=stage, imp=sc.get("impulse_continuation"),
                uvol=sc.get("unstable_vol"), diag=diag,
                curfp=round(cur_fp, 2),
                pk=None if pick is None else (round(pick["entry"], 2),
                                              round(pick["fill"], 2),
                                              round(pick["validity"], 2),
                                              round(pick["risk_atr"], 2),
                                              pick["kind"])))

    print(f"tapes: {', '.join(args.dirs)}  ({len(rows)} signals)\n")
    print("## diagnose_stop verdicts on the SHIPPED chain geometry")
    for k, n in verdicts.most_common():
        print(f"   {k:22s} {n}")
    print("\n## select_entry proposals")
    for k, n in proposals.most_common():
        print(f"   {k:14s} {n}")

    print("\n## GEAR COVERAGE (path -> has its own gear)")
    cov = defaultdict(lambda: [0, 0])
    for r in rows:
        cov[r["path"]][0] += 1
        cov[r["path"]][1] += 1 if r["gear"] else 0
    for p in sorted(cov):
        n, g = cov[p]
        print(f"   {'GEAR ' if g else 'NONE '}{p:24s} n={n}")

    print("\n## PER SIGNAL")
    for r in rows:
        if args.only_missed and r["out"] != "MISSED":
            continue
        pk = r["pk"]
        pks = "no-pick" if pk is None else \
            f"entry {pk[0]} fillP {pk[1]} val {pk[2]} risk {pk[3]}A {pk[4]}"
        print(f"   {r['t']} {r['path'][:22]:22s} {r['dir']:5s} {r['out']:6s} "
              f"pnl{r['pnl']:+7.2f} x={r['x']:+.2f} risk={r['risk']:.2f} "
              f"curFP={r['curfp']} | {r['fam']}/{r['stage']} imp={r['imp']} "
              f"uv={r['uvol']} | diag={r['diag']}\n        -> {pks}")

    print("\n## WEAK CELLS (fills, WR<=50% or net<0)")
    cells = defaultdict(list)
    for r in rows:
        cells[(r["path"], r["fam"], r["stage"])].append(r)
    for key in sorted(cells, key=lambda k: sum(x["pnl"] for x in cells[k])):
        rs = cells[key]
        fills = [x for x in rs if x["out"] in ("TP", "SL")]
        if not fills:
            continue
        wins = [x for x in fills if x["out"] == "TP"]
        pnl = sum(x["pnl"] for x in rs)
        if len(wins) == len(fills) and pnl >= 0:
            continue
        print(f"   {key[0][:22]:22s} {key[1]:19s} {key[2]:22s} n={len(rs)} "
              f"fills={len(fills)} WR={100*len(wins)/len(fills):5.1f}% pnl={pnl:+8.2f} "
              f"diag={dict(Counter(x['diag'] for x in rs))}")


if __name__ == "__main__":
    main()
