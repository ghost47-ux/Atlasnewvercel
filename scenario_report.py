"""
scenario_report.py — per-path x scenario and per-day scorecard over finished journals.

Reads the decision journals (probe-style, seconds, no engine run), replays the
shipped pipeline, reads the scenario at each signal's own bar, and prints:

  1. scenario families overall (n / fills / WR / PnL)
  2. path x scenario cell table          -> the routing table
  3. per path: in-family WR vs out-of-family WR -> the separator, or its absence
  4. per day: signals / fills / WR by path      -> "each path and each day"
  5. coverage: signals vs fills vs blocked per day

Usage:
    python3 scenario_report.py
    python3 scenario_report.py --dirs results/p0_week,results/oos_base
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

import numpy as np

import probe
from trading_engine import scenario as SC

# the shipped default set (MSNR_IMPLEMENTATION.md 12.3 / 13.1)
FINAL_SET = {
    "ATLAS_ARM_RANGE_RETEST", "ATLAS_ARM_CONT", "ATLAS_QT_PHASE", "ATLAS_TP_FLOOR",
    "ATLAS_STORY_DEDUP", "ATLAS_STOP_CLEARANCE", "ATLAS_PB_AV_SWEEP",
    "ATLAS_PB_LEG_RETEST", "ATLAS_PB_RANGE_FILL", "ATLAS_PB_BOUNCE_JOIN",
    "ATLAS_BETTER_ENTRY", "ATLAS_VAR_REANCHOR", "ATLAS_VAR_LEG_RETEST",
    "ATLAS_SCENARIO", "ATLAS_VAR_CONFIRM",
}

DEFAULT_DIRS = "results/p0_week,results/oos_base,results/sept_base,results/nov12_13_base"


def load(dirs):
    recs_by_day = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.journal.jsonl")):
            for line in open(f):
                r = json.loads(line)
                recs_by_day[r["t"][:10]].append(r)
    for d in recs_by_day:
        recs_by_day[d].sort(key=lambda r: r["t"])
    return recs_by_day


def replay(recs_by_day, enabled=FINAL_SET):
    """One row per signal: path, day, filled, win, pnl, R, scenario, blocked."""
    rows = []
    for day, recs in recs_by_day.items():
        df = probe.build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        shim = probe.Shim()
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            t = probe.apply_pipeline(sig["trade"], df, i, shim, enabled)
            sc = SC.read(df, i, sig["trade"].get("direction"))
            if t is None:
                rows.append(dict(path=sig["path"], day=day, filled=False, win=False,
                                 pnl=0.0, R=0.0, blocked=True, scenario=sc,
                                 entry_delta=round(float(sig["trade"]["entry_price"]) - C[i], 2)))
                continue
            o = probe.simulate(i, t["direction"], float(t["entry_price"]),
                               float(t["stop_loss"]), float(t["take_profit"]),
                               H, L, C, 8)
            risk = abs(float(t["entry_price"]) - float(t["stop_loss"]))
            filled = o["outcome"] not in (None, "MISSED")
            rows.append(dict(
                path=sig["path"], day=day, filled=filled, win=filled and o["pnl"] > 0,
                pnl=o["pnl"] if filled else 0.0,
                R=(round(o["pnl"] / risk, 2) if filled and risk > 0 else 0.0),
                blocked=False, outcome=o["outcome"],
                entry_delta=round(float(t["entry_price"]) - C[i], 2),
                scenario=t.get("scenario") or sc,
            ))
    return rows


def wr(rows):
    f = [r for r in rows if r["filled"]]
    w = [r for r in f if r["win"]]
    return (len(f), len(w), round(100 * len(w) / len(f), 1) if f else 0.0,
            round(sum(r["pnl"] for r in f), 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", default=DEFAULT_DIRS)
    ap.add_argument("--min-cell", type=int, default=1)
    ap.add_argument("--add", default="",
                    help="extra switches added on top of the shipped set")
    args = ap.parse_args()

    dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
    recs_by_day = load(dirs)
    enabled = set(FINAL_SET)
    enabled |= {s.strip() for s in args.add.split(",") if s.strip()}
    if args.add:
        print(f"extra switches on top of the shipped set: {sorted(enabled - FINAL_SET)}")
    rows = replay(recs_by_day, enabled)

    n_fill, n_win, w, pnl = wr(rows)
    print(f"\n== {len(rows)} signals, {n_fill} filled, {n_win} wins, WR {w}%, PnL {pnl:+.2f} "
          f"({len(recs_by_day)} days)")
    print(f"   blocked {sum(1 for r in rows if r['blocked'])}, "
          f"missed {sum(1 for r in rows if not r['blocked'] and not r['filled'])}")

    # 1. families overall
    print("\n-- scenarios overall")
    print(f"{'family':<22}{'n':>4s}{'fill':>5s}{'WR':>8s}{'PnL':>10s}")
    by_fam = defaultdict(list)
    for r in rows:
        by_fam[r["scenario"]["family"]].append(r)
    for fam in sorted(by_fam, key=lambda k: -len(by_fam[k])):
        f, wn, w_, p = wr(by_fam[fam])
        print(f"{fam:<22}{len(by_fam[fam]):>4d}{f:>5d}{w_:>7.1f}%{p:>+10.2f}")

    # 2. path x family
    print("\n-- path x scenario (n, WR%, PnL)")
    by_path = defaultdict(list)
    for r in rows:
        by_path[r["path"]].append(r)
    for path in sorted(by_path, key=lambda p: -len(by_path[p])):
        cells = defaultdict(list)
        for r in by_path[path]:
            cells[r["scenario"]["family"]].append(r)
        marks = []
        for fam, rs in sorted(cells.items(), key=lambda kv: -len(kv[1])):
            f, wn, w_, p = wr(rs)
            if len(rs) >= args.min_cell:
                marks.append(f"{fam}:{len(rs)}/{w_:.0f}%/{p:+.0f}")
        f, wn, w_, p = wr(by_path[path])
        print(f"  {path:<22}{len(by_path[path]):>3d} sig {f:>2d} fill {w_:>5.1f}% {p:>+8.2f}  "
              f"{' | '.join(marks)}")

    # 3. in-family vs out-of-family, per path (the separator test)
    print("\n-- per path: its own best family vs everything else")
    for path in sorted(by_path, key=lambda p: -len(by_path[p])):
        cells = defaultdict(list)
        for r in by_path[path]:
            cells[r["scenario"]["family"]].append(r)
        best = None
        for fam, rs in cells.items():
            f, wn, w_, p = wr(rs)
            if f >= 2 and (best is None or w_ > best[1]):
                best = (fam, w_, f, p, rs)
        if not best:
            continue
        fam, w_, f, p, rs = best
        rest = [r for r in by_path[path] if r["scenario"]["family"] != fam]
        f2, _, w2, p2 = wr(rest)
        print(f"  {path:<22} {fam:<20} {f:>2d} fill {w_:>5.1f}% {p:>+8.2f}   "
              f"| rest {f2:>2d} fill {w2:>5.1f}% {p2:>+8.2f}")

    # 4. per day, per path (paths with the weakest totals first)
    print("\n-- per day x path (n / WR% / PnL)")
    days = sorted(recs_by_day)
    weak = [p for p in sorted(by_path, key=lambda p: wr(by_path[p])[2])]
    for path in weak:
        line = f"  {path:<22}"
        for d in days:
            rs = [r for r in by_path[path] if r["day"] == d]
            f, _, w_, p = wr(rs)
            line += f" {d[5:]}: {len(rs)}/{w_:.0f}%/{p:+.0f}"
        print(line)

    # 4b. the opportunities that did not fill: what did the read say?
    print("\n-- unfilled signals (missed = quote never traded / TP first, blocked = vetoed)")
    print(f"  {'day':<11}{'path':<22}{'what':<9}{'family':<21}{'no-retest':>9s}{'unstable':>9s}"
          f"{'retr':>6s}{'eff':>6s}  entry-vs-close")
    unf = [r for r in rows if not r["filled"]]
    n_noret = sum(1 for r in unf if r["scenario"].get("impulse_continuation", 0) >= 0.5)
    for r in sorted(unf, key=lambda r: (r["day"], r["path"])):
        s = r["scenario"]
        what = "blocked" if r["blocked"] else "missed"
        print(f"  {r['day']:<11}{r['path']:<22}{what:<9}{s.get('family', ''):<21}"
              f"{s.get('impulse_continuation', 0):>9.2f}{s.get('unstable_vol', 0):>9.2f}"
              f"{s.get('retrace_frac', 0):>6.2f}{s.get('eff', 0):>6.2f}  "
              f"{(r.get('entry_delta') or 0):+.2f}")
    print(f"  -> {n_noret}/{len(unf)} unfilled signals carried a high no-retest read (>=0.5)")

    # 5. coverage per day
    print("\n-- coverage per day")
    for d in days:
        rs = [r for r in rows if r["day"] == d]
        f, _, w_, p = wr(rs)
        print(f"  {d}  bars {len(recs_by_day[d]):>3d}  signals {len(rs):>2d}  fills {f:>2d}  "
              f"blocked {sum(1 for r in rs if r['blocked']):>2d}  WR {w_:>5.1f}%  PnL {p:>+8.2f}")


if __name__ == "__main__":
    main()
