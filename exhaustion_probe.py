"""exhaustion_probe.py — fast A/B of scenario-stage rules on the journal tapes.

For every signal: rebuild the day frame, run the engine's own play layer, then
apply a candidate rule and score with the honest fill model.  No engine run.

The hypothesis under test (from the loss forensics): the losing signals sit in
IMPULSE_EXHAUSTION / FALSE_IMPULSE / POST_SPIKE_DIGESTION -- the move the path
wants to join is already spent -- and the path still ships a continuation order.
A trader does not join a spent move.

Usage: python3 exhaustion_probe.py
"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter

from fast_play_probe import build_df, to_trade

DIRS = ["results/nov16_20", "results/unseen_oct", "results/sept_base",
        "results/holdout_sept", "results/nov12_13_base", "results/oos_base"]
LEDGER = 8
EXHAUST = {"IMPULSE_EXHAUSTION", "FALSE_IMPULSE"}
SPENT_FAM = {"POST_SPIKE_DIGESTION", "CLIMAX_EXHAUSTION", "IMPULSE_EXHAUSTION"}
PROTECT = {"SWING_ZONE", "STAIRCASE_REJOIN"}


def main():
    from fast_parity import simulate
    from trading_engine.path_plays import play
    from trading_engine.micro_structure import continuation_stage
    from trading_engine import scenario as SC

    rows = []
    for d in DIRS:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            recs = [json.loads(l) for l in open(f)]
            for i, r in enumerate(recs):
                sig = r.get("signal")
                if not sig or sig.get("pnl") is None:
                    continue
                df = build_df(recs)
                H = df["high"].to_numpy(float)
                L = df["low"].to_numpy(float)
                C = df["close"].to_numpy(float)
                base = to_trade(sig)
                dirn = base["direction"]
                try:
                    stage = continuation_stage(df, i, dirn)
                    sc = SC.read(df, i, dirn)
                except Exception:
                    stage, sc = "?", {}
                try:
                    played = play(dict(base), df, i, None)
                except Exception:
                    played = dict(base)
                if played is None:
                    res = dict(outcome="STANDDOWN", pnl=0.0)
                else:
                    tr = to_trade(played) if isinstance(played, dict) else base
                    res = simulate(i, tr["direction"], float(tr["entry_price"]),
                                   float(tr["stop_loss"]), float(tr["take_profit"]),
                                   H, L, C, LEDGER)
                rows.append(dict(path=str(sig.get("path")), dir=dirn,
                                 day=r["t"][:10], stage=stage,
                                 fam=str(sc.get("family", "?")), res=res,
                                 H=H, L=L, C=C, i=i,
                                 atr=float(df["atr"].iloc[i]) or 1.0,
                                 close=float(C[i]), lots=len(C)))

    def report(label, rule):
        n = w = stand = 0
        pnl = 0.0
        for r in rows:
            if rule(r):
                stand += 1
                continue
            o = r["res"]
            if o["outcome"] == "MISSED":
                continue
            n += 1
            pnl += o["pnl"]
            w += 1 if o["pnl"] > 0 else 0
        print(f"  {label:52s} n={n:3d} WR={100*w/max(1,n):5.1f}% "
              f"pnl={pnl:+9.2f} standdown={stand}")

    print(f"signals: {len(rows)}")
    report("baseline (engine play layer, no rule)", lambda r: False)
    report("rule: stage FALSE_IMPULSE", lambda r: r["stage"] == "FALSE_IMPULSE")
    report("rule: stage in EXHAUST (any family)",
           lambda r: r["stage"] in EXHAUST)
    report("rule: fam in SPENT (any stage)", lambda r: r["fam"] in SPENT_FAM)
    report("rule: EXHAUST & SPENT",
           lambda r: r["stage"] in EXHAUST and r["fam"] in SPENT_FAM)
    report("rule: (EXHAUST|SPENT) & not protected",
           lambda r: (r["stage"] in EXHAUST or r["fam"] in SPENT_FAM)
           and r["path"] not in PROTECT)
    # ── CONVERT: an exhausted continuation becomes the opposite-side reversal.
    def reversal(r, stop_atr=1.0, rr=2.0):
        """Opposite side at the close; stop behind the recent extreme + buffer;
        target = rr x risk.  Only for signals in an exhaustion stage."""
        H, L, C, i = r["H"], r["L"], r["C"], r["i"]
        a = r["atr"]
        e = r["close"]
        opp = "SHORT" if r["dir"] == "LONG" else "LONG"
        lo = max(0, i - 12)
        if opp == "LONG":
            sl = float(L[lo:i + 1].min()) - 0.5 * a
        else:
            sl = float(H[lo:i + 1].max()) + 0.5 * a
        risk = abs(e - sl)
        if risk <= 0.2 * a or risk > 2.5 * a:
            return None
        tp = e + rr * risk if opp == "LONG" else e - rr * risk
        return simulate(i, opp, e, sl, tp, H, L, C, LEDGER)

    def report_convert(label, cond, stop_atr, rr):
        n = w = conv = 0
        pnl = 0.0
        for r in rows:
            if cond(r):
                o = reversal(r, stop_atr, rr)
                if o is None:
                    o = r["res"]          # cannot convert -> keep the engine's trade
                else:
                    conv += 1
            else:
                o = r["res"]
            if o["outcome"] == "MISSED":
                continue
            n += 1
            pnl += o["pnl"]
            w += 1 if o["pnl"] > 0 else 0
        print(f"  {label:52s} n={n:3d} WR={100*w/max(1,n):5.1f}% "
              f"pnl={pnl:+9.2f} converted={conv}")

    print("\n-- conversion candidates (exhausted continuation -> reversal) --")
    ex = lambda r: r["stage"] in EXHAUST
    report_convert("convert EXHAUST -> reversal (1.0ATR, 2R)", ex, 1.0, 2.0)
    report_convert("convert EXHAUST -> reversal (1.0ATR, 1.5R)", ex, 1.0, 1.5)
    report_convert("convert EXHAUST -> reversal (1.0ATR, 3R)", ex, 1.0, 3.0)
    report_convert("convert FALSE_IMPULSE -> reversal (1.0ATR, 2R)",
                   lambda r: r["stage"] == "FALSE_IMPULSE", 1.0, 2.0)

    print("\n-- the converted trades (EXHAUST stage), with what they replaced --")
    for r in rows:
        if r["stage"] in EXHAUST:
            o = reversal(r, 1.0, 2.0)
            if o is None:
                print(f"   {r['day']} {r['path']:22s} {r['dir']:5s} {r['stage']:20s} "
                      f"orig {r['res']['pnl']:+7.2f} | NO CONVERT (risk out of band)")
                continue
            print(f"   {r['day']} {r['path']:22s} {r['dir']:5s} {r['stage']:20s} "
                  f"orig {r['res']['pnl']:+7.2f} -> rev {o['pnl']:+7.2f} ({o['outcome']})")

    print("\n-- per period --")
    for label, days in (("NOV16-20", "2026-11-16"), ("NOV-rest", "2026-11-0"),
                        ("OCT", "2026-10"), ("SEPT", "2026-09")):
        def sel(r):
            return r["day"].startswith(days) if days != "2026-11-16" \
                else r["day"] >= "2026-11-16"
        v = [r for r in rows if sel(r)]
        b = sum(r["res"]["pnl"] for r in v if r["res"]["outcome"] != "MISSED")
        conv = 0.0
        for r in v:
            if r["stage"] in EXHAUST:
                o = reversal(r, 1.0, 2.0)
                conv += (o["pnl"] if o is not None else r["res"]["pnl"])
            else:
                conv += r["res"]["pnl"]
        print(f"   {label:10s} n={len(v):3d} base {b:+8.2f} -> convert {conv:+8.2f} "
              f"(delta {conv-b:+8.2f})")

    print("\nstage x family census (signals):")
    for k, v in Counter((r["stage"], r["fam"]) for r in rows).most_common(16):
        print(f"   {str(k):56s} {v}")


if __name__ == "__main__":
    main()
