"""
setup_probe.py — measure two trader-classic setups the bot has no path for,
on OHLC only, before anything is wired.

Census that pointed here (no-trade bars with a >=2 ATR one-sided leg over 2h):

  COMPRESSION_SQUEEZE   18 blind bars, mean leg 4.3-5.5 ATR, no dedicated path
  DECELERATING_EXHAUST  11 blind bars, 0 trades ever

A 12-bar range on these tapes is 3.57 ATR at the median (p10 2.39, p90 5.17),
so "compression" cannot be an absolute ATR threshold -- it has to be relative to
the day's own norm, which is exactly how a trader sees it ("this went quiet").

  SQZ  compression -> expansion.  The last 12 bars span a small fraction of what
       12 bars normally span here, then a decisive close outside that base.  Buy
       the retest of the broken boundary, stop back inside the base (the base
       failing both ways is the invalidation), target the base width projected
       from the break (measured move).

  EXH  exhaustion -> reversal.  A run extended >= E ATR from its 24-bar mean,
       decelerating (the last 4 bars travel a fraction of the previous 4), then
       a close back through the swing the run left.  Fade at that swing, stop
       beyond the extreme, objective the opposite 48-bar extreme.

Usage:  python setup_probe.py [--dirs ...] [--rows] [--grid]
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

import play_probe as P
from fast_parity import simulate

LEDGER = P.LEDGER


def unique_days(dirs=None):
    """One representative tape per calendar day (dirs overlap heavily)."""
    seen = {}
    for d in (dirs or sorted(glob.glob("results/*"))):
        for f in sorted(glob.glob(f"{d}/*.journal.jsonl")):
            day = f.split("/")[-1][:10]
            seen.setdefault(day, (d.split("/")[-1], f))
    for day in sorted(seen):
        src, f = seen[day]
        recs = [json.loads(l) for l in open(f)]
        recs.sort(key=lambda r: r["t"])
        if len(recs) < 40:
            continue
        yield src, day, recs


def prep(recs):
    df = P.build(recs)
    return (df["high"].to_numpy(float), df["low"].to_numpy(float),
            df["close"].to_numpy(float), df["atr"].to_numpy(float))


def norm12(H, L, i, look=96):
    """The typical 12-bar range over the last `look` bars (the day's own norm)."""
    j0 = max(13, i - look)
    vals = []
    for j in range(j0, i + 1):
        vals.append(float(H[j - 12:j].max()) - float(L[j - 12:j].min()))
    return float(np.median(vals)) if vals else 0.0


def scan_sqz(recs, H, L, C, A, comp=0.60, body=0.45, stop_in=0.10, tgt_w=1.0):
    out = []
    for i in range(14, len(recs)):
        a = A[i] or 1.0
        lo, hi = float(L[i - 12:i].min()), float(H[i - 12:i].max())
        width = hi - lo
        norm = norm12(H, L, i)
        if width <= 0 or norm <= 0 or width > comp * norm:
            continue
        c, o = float(C[i]), float(recs[i]["o"])
        up = c > hi + 0.05 * a and (c - o) >= body * a
        dn = c < lo - 0.05 * a and (o - c) >= body * a
        if not (up or dn):
            continue
        d = "LONG" if up else "SHORT"
        entry = hi if up else lo
        stop = lo - stop_in * a if up else hi + stop_in * a
        risk = abs(entry - stop)
        if risk <= 0 or risk > 1.8 * a:
            continue
        move = max(tgt_w * width, 1.25 * risk)
        tp = entry + move if up else entry - move
        r = simulate(i, d, entry, stop, tp, H, L, C, LEDGER)
        if r["outcome"] in ("TP", "SL", "EOD"):
            out.append((recs[i]["t"][:16], d, round(width / a, 2), r["outcome"], r["pnl"]))
    return out


def scan_exh(recs, H, L, C, A, ext_min=2.0, dec=0.45, stop_in=0.15):
    out = []
    for i in range(30, len(recs)):
        a = A[i] or 1.0
        c = float(C[i])
        m24 = float(np.mean(C[i - 24:i]))
        e = (c - m24) / a
        t_prev = abs(float(C[i - 4]) - float(C[i - 8]))
        t_last = abs(c - float(C[i - 4]))
        if t_prev < 1.0 * a or t_last > dec * t_prev:
            continue
        for d, run in (("SHORT", 1), ("LONG", -1)):
            if run > 0 and e < ext_min:
                continue
            if run < 0 and e > -ext_min:
                continue
            if run > 0:
                swing = float(L[i - 12:i].min())
                if not c < swing - 0.05 * a:
                    continue
                entry, stop = swing, float(H[i - 6:i + 1].max()) + stop_in * a
                tp = float(L[max(0, i - 48):i].min())
            else:
                swing = float(H[i - 12:i].max())
                if not c > swing + 0.05 * a:
                    continue
                entry, stop = swing, float(L[i - 6:i + 1].min()) - stop_in * a
                tp = float(H[max(0, i - 48):i].max())
            risk = abs(entry - stop)
            if risk <= 0 or risk > 1.8 * a or abs(tp - entry) < 1.2 * risk:
                continue
            r = simulate(i, d, entry, stop, tp, H, L, C, LEDGER)
            if r["outcome"] in ("TP", "SL", "EOD"):
                out.append((recs[i]["t"][:16], d, round(abs(e), 2), r["outcome"], r["pnl"]))
    return out


def report(name, rows, per_src=None):
    tp = sum(1 for x in rows if x[3] == "TP")
    sl = sum(1 for x in rows if x[3] == "SL")
    eod = sum(1 for x in rows if x[3] == "EOD")
    n = tp + sl + eod
    pnl = sum(x[4] for x in rows)
    print(f"   {name:34s} n {n:3d}  TP {tp:2d} SL {sl:2d} EOD {eod:2d}  "
          f"WR {100*tp/max(n,1):5.1f}%  pnl {pnl:+8.2f}  exp {pnl/max(n,1):+6.2f}")
    if per_src is not None:
        for src in sorted(per_src):
            g = per_src[src]
            t = sum(1 for x in g if x[3] == "TP")
            print(f"       {src:16s} n {len(g):3d}  TP {t:2d}  pnl {sum(x[4] for x in g):+8.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*")
    ap.add_argument("--rows", action="store_true")
    ap.add_argument("--grid", action="store_true")
    args = ap.parse_args()

    days_map = {}
    data = []
    for src, day, recs in unique_days(args.dirs):
        days_map[day] = (src, recs)
        data.append((src, day, prep(recs)))

    print(f"{len(data)} unique days")
    if args.grid:
        print("\n## SQZ grid (compression factor x body x target width)")
        for comp in (0.45, 0.55, 0.60, 0.70, 0.85):
            for body in (0.35, 0.45):
                for tw in (1.0, 1.5):
                    rows = []
                    for src, day, (H, L, C, A) in data:
                        rows += scan_sqz(days_map[day][1], H, L, C, A,
                                         comp=comp, body=body, tgt_w=tw)
                    report(f"comp {comp} body {body} tgt {tw}", rows)
        print("\n## EXH grid (extension x deceleration)")
        for em in (1.5, 2.0, 2.5):
            for dc in (0.35, 0.45, 0.60):
                rows = []
                for src, day, (H, L, C, A) in data:
                    rows += scan_exh(days_map[day][1], H, L, C, A, ext_min=em, dec=dc)
                report(f"ext {em} dec {dc}", rows)
        return

    rows = []
    per_src = {}
    for src, day, (H, L, C, A) in data:
        g = scan_sqz(days_map[day][1], H, L, C, A)
        rows += g
        per_src.setdefault(src, []).extend(g)
    print("\n## SQZ compression->expansion")
    report("default comp 0.60 body 0.45", rows, per_src)
    if args.rows:
        for x in rows:
            print("       ", x)

    rows, per_src = [], {}
    for src, day, (H, L, C, A) in data:
        g = scan_exh(days_map[day][1], H, L, C, A)
        rows += g
        per_src.setdefault(src, []).extend(g)
    print("\n## EXH exhaustion->reversal")
    report("default ext 2.0 dec 0.45", rows, per_src)
    if args.rows:
        for x in rows:
            print("       ", x)


if __name__ == "__main__":
    main()
