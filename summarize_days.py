"""
summarize_days.py — the engine's own per-day performance, straight from the
fast_parity day summaries (the honest simulator applied to the SHIPPED signal,
so this is what the bot actually did, not a re-processed chain).

Usage: python summarize_days.py results/nov16_20_final [results/nov16_20_base ...]
"""
from __future__ import annotations

import argparse
import glob
import json


def row(path):
    d = json.load(open(path))
    m = d.get("metrics", {}) or {}
    return dict(day=d.get("day"), label=d.get("label"),
                decisions=d.get("decisions"), signals=m.get("signals"),
                filled=m.get("filled"), missed=m.get("missed"),
                wins=m.get("wins"), losses=m.get("losses"), wr=m.get("wr"),
                pnl=m.get("pnl"), ev=m.get("ev"), pf=m.get("pf"), dd=m.get("dd"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    args = ap.parse_args()

    for d in args.dirs:
        files = sorted(glob.glob(f"{d}/*.summary.json"))
        if not files:
            print(f"{d}: no day summaries yet")
            continue
        rows = [row(f) for f in files]
        tag = rows[0]["label"] or d
        print(f"\n## {d}  (label {tag}; {len(rows)} days)")
        print(f"{'day':12s} {'dec':>4s} {'sig':>4s} {'fill':>5s} {'miss':>5s} "
              f"{'W':>3s} {'L':>3s} {'WR':>6s} {'pnl':>9s} {'EV':>7s} {'PF':>6s} {'DD':>8s}")
        T = dict(sig=0, fill=0, miss=0, w=0, l=0, pnl=0.0)
        for r in rows:
            print(f"{r['day']:12s} {r['decisions'] or 0:4d} {r['signals'] or 0:4d} "
                  f"{r['filled'] or 0:5d} {r['missed'] or 0:5d} {r['wins'] or 0:3d} "
                  f"{r['losses'] or 0:3d} {r['wr'] or 0:5.1f}% {r['pnl'] or 0:+9.2f} "
                  f"{r['ev'] or 0:+7.2f} {(r['pf'] or 0):6.2f} {r['dd'] or 0:+8.2f}")
            T["sig"] += r["signals"] or 0
            T["fill"] += r["filled"] or 0
            T["miss"] += r["missed"] or 0
            T["w"] += r["wins"] or 0
            T["l"] += r["losses"] or 0
            T["pnl"] += r["pnl"] or 0
        n = T["w"] + T["l"]
        pf = (sum((r["pnl"] or 0) for r in rows if (r["pnl"] or 0) > 0) /
              max(1e-9, abs(sum((r["pnl"] or 0) for r in rows if (r["pnl"] or 0) <= 0))))
        print("-" * 100)
        print(f"{'TOTAL':12s} {'':4s} {T['sig']:4d} {T['fill']:5d} {T['miss']:5d} "
              f"{T['w']:3d} {T['l']:3d} {100*T['w']/max(n,1):5.1f}% {T['pnl']:+9.2f} "
              f"{T['pnl']/max(T['fill'],1):+7.2f} {pf:6.2f}")


if __name__ == "__main__":
    main()
