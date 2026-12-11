"""
band_probe.py — isolate one band/geometry conversion's own effect on the chain.

Some conversions live in `_band_judge` (the final geometry), not in
`path_plays.play`.  `play_probe.py`'s A/B cannot separate those, because the
band runs in BOTH arms.  This probe holds the plays layer fixed and toggles a
single switch through the environment, then reports each signal whose honest
outcome moved -- which is the evidence a cell-gated conversion needs.

Usage:
    python band_probe.py ATLAS_ATMARKET_REPAIR
"""
from __future__ import annotations

import os
import sys

import play_probe as P
from fast_parity import simulate


def run(recs_by_day, with_plays: bool):
    rows = []
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = P.build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            ps = None
            if sig:
                ps = dict(bar_idx=i, direction=str(sig["direction"]).upper(),
                          entry_price=float(sig["entry"]), stop_loss=float(sig["sl"]),
                          take_profit=float(sig["tp"]),
                          execution_type=sig.get("exec_kind", "LIMIT"),
                          setup_path=str(sig.get("path", "")))
            tr = P.post_chain(dict(ps), df, i, with_plays) if ps else \
                P.post_chain(None, df, i, with_plays)
            if tr is not None:
                s = simulate(i, tr["direction"], float(tr["entry_price"]),
                             float(tr["stop_loss"]), float(tr["take_profit"]),
                             H, L, C, P.LEDGER)
                rows.append(dict(t=r["t"][:16], out=s["outcome"], pnl=s["pnl"],
                                 e=round(float(tr["entry_price"]), 2),
                                 sl=round(float(tr["stop_loss"]), 2),
                                 path=str(tr.get("setup_path", "")),
                                 note=str(tr.get("noise_relocate") or
                                          tr.get("path_play") or "")[:90]))
            else:
                rows.append(dict(t=r["t"][:16], out=None, pnl=0.0, e=None, sl=None,
                                 path="", note=""))
    return rows


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "ATLAS_ATMARKET_REPAIR"
    dirs = P.FINAL_DIRS
    recs_by_day = P.load(dirs)

    os.environ[name] = "0"
    off = run(recs_by_day, True)
    os.environ[name] = "1"
    on = run(recs_by_day, True)

    p0 = sum(r["pnl"] for r in off)
    p1 = sum(r["pnl"] for r in on)
    f0 = sum(1 for r in off if r["out"] in ("TP", "SL"))
    f1 = sum(1 for r in on if r["out"] in ("TP", "SL"))
    print(f"{name}: OFF pnl {p0:+.2f} fills {f0}  ->  ON pnl {p1:+.2f} fills {f1} "
          f"({p1 - p0:+.2f})")
    print("## SIGNALS THE SWITCH MOVES")
    for a, b in zip(off, on):
        if (a["e"], a["sl"], a["out"]) == (b["e"], b["sl"], b["out"]):
            continue
        print(f"   {a['t']} {b['path'][:20]:20s} "
              f"{a['e']}/{a['sl']} {str(a['out']):6s}({a['pnl']:+7.2f}) -> "
              f"{b['e']}/{b['sl']} {str(b['out']):6s}({b['pnl']:+7.2f})  "
              f"delta {b['pnl'] - a['pnl']:+7.2f}\n        {b['note']}")


if __name__ == "__main__":
    main()