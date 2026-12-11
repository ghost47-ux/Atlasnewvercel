"""
probe.py — fast per-switch probe against a finished journal.

The journal already contains, for every decision bar, exactly what the bot saw:
OHLC, ATR, regime, sub-classifier, market mode. So a POST-SELECTION module can
be evaluated in seconds by rebuilding that tape from the journal and replaying
the same decisions with the module on or off — no engine run, no extra data,
and the same honest fill model as the full harness.

Full runs are for final verification only.

Usage:
    python probe.py --dir results/p0_week
    python probe.py --dir results/p0_week --all-on
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from fast_parity import simulate
from trading_engine import regime_arm as RA
from trading_engine import entry_style as ES
from trading_engine import path_playbook as PB
from trading_engine import path_variant as PV
from trading_engine import market_align as MA
from trading_engine import scenario as SC
from trading_engine.opportunity import _reprice_unreachable_retest

SWITCHES = [
    "ATLAS_ARM_RANGE_RETEST",   # CRT_RANGE / RANGE_* only in a respected range
    "ATLAS_ARM_LEG_RETEST",     # no leg retest while the leg is accelerating
    "ATLAS_ARM_CONT",           # continuation needs trend + IDM + not extended
    "ATLAS_ARM_SWEEP",          # counter-trend sweep needs range or defended OCL
    "ATLAS_IDM",                # the inducement requirement itself
    "ATLAS_QT_PHASE",           # no continuation in the accumulation quarter
    "ATLAS_STORY_DEDUP",        # one trade per leg per direction
    "ATLAS_MIDRANGE",           # no entry mid dealing-range
    "ATLAS_CT_DISPLACEMENT",    # no counter-trend during an HTF displacement
    "ATLAS_LIMIT_REENTRY",      # market re-entry -> reachable limit
    "ATLAS_TP_FLOOR",           # tiny target -> measured move
    "ATLAS_SEQ_RETEST",         # continuation only where the break is defended
    "ATLAS_TP_POOL",            # floor the target at the first resting pool
    "ATLAS_TP_POOL_CHOP",       # ... only when the leg has no follow-through
    "ATLAS_ENTRY_CONVERGE",     # entry into the converged part of the zone
    "ATLAS_STOP_CLEARANCE",     # stop beyond the invalidation extreme + noise
    "ATLAS_RISK_FLOOR",         # no stop inside the noise band
    "ATLAS_BETTER_ENTRY",       # sub-1.2R -> better price, not a wider stop
    "ATLAS_REACHABLE",          # no limit quote the market cannot reach
    "ATLAS_PB_AV_SWEEP",        # AV sweep needs an extreme / with-trend sweep
    "ATLAS_PB_MICRO_RECLAIM",   # with-trend reclaim needs a fresh sweep
    "ATLAS_PB_TREND_CONT",      # continuation needs its break defended
    "ATLAS_PB_LEG_RETEST",      # leg retest needs the break defended
    "ATLAS_PB_RANGE_FILL",      # range fill only at a range edge
    "ATLAS_PB_BOUNCE_JOIN",     # no bounce join into exhaustion
    "ATLAS_VAR_REANCHOR",       # unreachable quote -> nearest reachable reference
    "ATLAS_VAR_RANGE_EDGE",     # range paths -> the edge, with the edge's stop
    "ATLAS_VAR_SWEEP_JOIN",     # with-trend sweep -> join at the market
    "ATLAS_VAR_RECLAIM_JOIN",   # with-trend reclaim -> continuation entry
    "ATLAS_VAR_LEG_RETEST",     # leg retest -> the broken level itself
    "ATLAS_VAR_NORETEST",       # no-retest read -> nearest reference in reach
    "ATLAS_VAR_VOL_RELOCATE",   # unstable vol -> far side of the expansion
    "ATLAS_VAR_ANCHOR",         # micro-base / cluster / origin anchor (off)
    "ATLAS_VAR_CONFIRM",        # sweep reversal -> enter on the reclaim
    "ATLAS_ALIGN_H4",           # no trade without a defined H4 direction
    "ATLAS_SCENARIO",           # the shared scenario read (annotation + plays)
    "ATLAS_NO_REPRICE",         # inverted switch (P0). Included for completeness.
]


class Shim:
    """Minimal memory stand-in so the story dedup can run inside the probe."""
    def __init__(self):
        self._story_last = None
        self.defect_log = []

    def log_defect(self, *a, **k):
        self.defect_log.append(a)


def build(recs):
    """Rebuild the day tape from journal rows; returns df + row->index map."""
    df = pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r["atr"] for r in recs],
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })
    return df


def learn_vetoes(recs_by_day, min_n=4):
    """A path is vetoed inside a regime only when that pairing has lost money on
    at least `min_n` signals. Nothing is vetoed on one or two observations."""
    agg = defaultdict(lambda: [0, 0.0])
    for day, recs in recs_by_day.items():
        for r in recs:
            sig = r.get("signal")
            if not sig or not sig.get("outcome"):
                continue
            # n counts every signal the pairing produced; pnl only what filled
            key = (str(r.get("regime", "")), str(sig["path"]))
            agg[key][0] += 1
            if sig.get("outcome") not in ("MISSED",):
                agg[key][1] += float(sig.get("pnl", 0.0))
    return {k for k, (n, pnl) in agg.items() if n >= min_n and pnl < 0}, agg


def apply_pipeline(trade, df, i, shim, enabled, vetoes=frozenset()):
    t = dict(trade)
    if "ATLAS_ARM_RANGE_RETEST" in enabled or "ATLAS_ARM_LEG_RETEST" in enabled \
            or "ATLAS_ARM_CONT" in enabled or "ATLAS_ARM_SWEEP" in enabled \
            or "ATLAS_QT_PHASE" in enabled or "ATLAS_STORY_DEDUP" in enabled \
            or "ATLAS_SEQ_RETEST" in enabled:
        # temporarily force every arm sub-switch to the requested state
        for sw in ("ATLAS_ARM_RANGE_RETEST", "ATLAS_ARM_LEG_RETEST",
                   "ATLAS_ARM_CONT", "ATLAS_ARM_SWEEP", "ATLAS_IDM",
                   "ATLAS_QT_PHASE", "ATLAS_STORY_DEDUP", "ATLAS_SEQ_RETEST"):
            os.environ[sw] = "1" if sw in enabled else "0"
        t = RA.arm(t, df, i, shim)
    if t is None:
        return None
    if vetoes:
        reg = (str(df["main_regime"].iloc[i]) if "main_regime" in df.columns else "")
        if (reg, str(t.get("setup_path", ""))) in vetoes:
            return None
    for _name, _fn in PB.RULES:
        os.environ[_name] = "1" if _name in enabled else "0"
    t = PB.apply(t, df, i)
    if t is None:
        return None
    for _name, _fn in PV.VARIANTS:
        os.environ[_name] = "1" if _name in enabled else "0"
    t = PV.apply(t, df, i)
    if t is None:
        return None
    os.environ["ATLAS_ALIGN_H4"] = "1" if "ATLAS_ALIGN_H4" in enabled else "0"
    t = MA.apply(t)
    if t is None:
        return None
    os.environ["ATLAS_SCENARIO"] = "1" if "ATLAS_SCENARIO" in enabled else "0"
    t = SC.annotate(t, df, i)
    if t is None:
        return None
    for sw, fn in (("ATLAS_MIDRANGE", ES.mid_range_block),
                   ("ATLAS_CT_DISPLACEMENT", ES.counter_trend_block),
                   ("ATLAS_LIMIT_REENTRY", ES.restyle),
                   ("ATLAS_TP_FLOOR", ES.tp_floor),
                   ("ATLAS_REACHABLE", ES.reachable_entry),
                   ("ATLAS_ENTRY_CONVERGE", ES.convergence_entry),
                   ("ATLAS_RISK_FLOOR", ES.risk_floor),
                   ("ATLAS_STOP_CLEARANCE", ES.stop_clearance),
                   ("ATLAS_BETTER_ENTRY", ES.better_entry)):
        os.environ[sw] = "1" if sw in enabled else "0"
        os.environ["ATLAS_TP_POOL"] = "1" if "ATLAS_TP_POOL" in enabled else "0"
        os.environ["ATLAS_TP_POOL_CHOP"] = "1" if "ATLAS_TP_POOL_CHOP" in enabled else "0"
        t = fn(t, df, i)
        if t is None:
            return None
    if "ATLAS_NO_REPRICE" not in enabled:
        one = pd.DataFrame({"high": [df["high"].iloc[i]], "low": [df["low"].iloc[i]],
                            "close": [df["close"].iloc[i]]})
        t = _reprice_unreachable_retest(t, one, 0)
    return t


def run_arm(recs_by_day, enabled, vetoes=frozenset()):
    rows = []
    for day, recs in recs_by_day.items():
        df = build(recs)
        H = df["high"].to_numpy(float); L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        shim = Shim()
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            t = apply_pipeline(sig["trade"], df, i, shim, enabled, vetoes)
            if t is None:
                rows.append(dict(path=sig["path"], t=r["t"], out="BLOCKED", pnl=0.0,
                                 R=0.0, reason="blocked", entry_delta=0.0))
                continue
            o = simulate(i, t["direction"], float(t["entry_price"]),
                         float(t["stop_loss"]), float(t["take_profit"]),
                         H, L, C, 8)
            risk = abs(float(t["entry_price"]) - float(t["stop_loss"]))
            o["R"] = round(o["pnl"] / risk, 2) if risk > 0 and o["outcome"] != "MISSED" else 0.0
            o["path"] = sig["path"]; o["t"] = r["t"]
            o["entry_delta"] = round(float(t["entry_price"]) - float(sig["trade"]["entry_price"]), 2)
            o["blocked"] = False
            rows.append(o)
    return rows


def stats(rows):
    filled = [r for r in rows if r.get("outcome") not in (None, "MISSED", "BLOCKED")]
    wins = [r for r in filled if r["pnl"] > 0]
    eq = np.concatenate([[0.0], np.cumsum([r["R"] for r in filled])]) if filled else np.array([0.0])
    dd = float((np.maximum.accumulate(eq) - eq).max())
    return dict(n=len(rows), filled=len(filled),
                blocked=sum(1 for r in rows if r.get("blocked")),
                missed=sum(1 for r in rows if r.get("outcome") == "MISSED"),
                wr=round(100 * len(wins) / len(filled), 1) if filled else 0.0,
                pnl=round(sum(r["pnl"] for r in filled), 2),
                R=round(sum(r["R"] for r in filled), 2), dd=round(dd, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/p0_week")
    ap.add_argument("--all-on", action="store_true")
    ap.add_argument("--veto-from", default=None,
                    help="learn (regime,path) vetoes from this journal dir")
    ap.add_argument("--min-n", type=int, default=4)
    ap.add_argument("--enable", default=None,
                    help="comma list of switches to test as one set")
    args = ap.parse_args()

    recs_by_day = defaultdict(list)
    for f in sorted(glob.glob(f"{args.dir}/*.journal.jsonl")):
        for line in open(f):
            r = json.loads(line)
            recs_by_day[r["t"][:10]].append(r)
    for d in recs_by_day:
        recs_by_day[d].sort(key=lambda r: r["t"])

    base = run_arm(recs_by_day, set())
    b = stats(base)
    print(f"\nprobe over {args.dir}: {b['n']} signals, {b['filled']} filled")
    print(f"{'arm':<34}{'n':>4s}{'fill':>5s}{'blk':>5s}{'miss':>5s}{'WR':>7s}{'PnL':>9s}{'R':>8s}{'DD':>7s}")
    print(f"{'baseline (P0 only)':<34}{b['n']:>4d}{b['filled']:>5d}{b['blocked']:>5d}"
          f"{b['missed']:>5d}{b['wr']:>6.1f}%{b['pnl']:>+9.2f}{b['R']:>+8.2f}{b['dd']:>7.2f}")

    results = {"baseline": b}
    for sw in SWITCHES:
        if sw == "ATLAS_NO_REPRICE":
            continue
        rows = run_arm(recs_by_day, {sw})
        s = stats(rows)
        results[sw] = s
        print(f"{sw:<34}{s['n']:>4d}{s['filled']:>5d}{s['blocked']:>5d}"
              f"{s['missed']:>5d}{s['wr']:>6.1f}%{s['pnl']:>+9.2f}{s['R']:>+8.2f}{s['dd']:>7.2f}")

    if args.veto_from:
        vrec = defaultdict(list)
        for f in sorted(glob.glob(f"{args.veto_from}/*.journal.jsonl")):
            for line in open(f):
                r = json.loads(line)
                vrec[r["t"][:10]].append(r)
        vetoes, agg = learn_vetoes(vrec, args.min_n)
        print(f"\nvetoes learned from {args.veto_from} (n>={args.min_n}):")
        for k in sorted(vetoes):
            n, pnl = agg[k]
            print(f"  VETO {k[0]:<18} {k[1]:<22} n={n:>2d} pnl={pnl:+.2f}")
        vb = stats(run_arm(vrec, set()))
        vt = stats(run_arm(vrec, set(), vetoes))
        print(f"  learning sample: {vb['wr']}% / {vb['pnl']:+.2f} -> "
              f"{vt['wr']}% / {vt['pnl']:+.2f}  (fill {vb['filled']} -> {vt['filled']})")
        tb = stats(run_arm(recs_by_day, set()))
        tt = stats(run_arm(recs_by_day, set(), vetoes))
        print(f"  UNSEEN {args.dir}: {tb['wr']}% / {tb['pnl']:+.2f} / DD {tb['dd']} -> "
              f"{tt['wr']}% / {tt['pnl']:+.2f} / DD {tt['dd']}  "
              f"(fill {tb['filled']} -> {tt['filled']})")
        return

    if args.enable:
        uset = {x.strip() for x in args.enable.split(",") if x.strip()}
        rows = run_arm(recs_by_day, uset)
        s2 = stats(rows)
        print(f"\n{'SET: ' + str(len(uset)) + ' switches':<34}{s2['n']:>4d}{s2['filled']:>5d}"
              f"{s2['blocked']:>5d}{s2['missed']:>5d}{s2['wr']:>6.1f}%{s2['pnl']:>+9.2f}"
              f"{s2['R']:>+8.2f}{s2['dd']:>7.2f}")
        bkey = {(r["t"], r["path"]): r for r in base}
        print("  trades whose result the set changes:")
        for r in rows:
            b = bkey.get((r["t"], r["path"]))
            if b is None:
                continue
            changed = (b.get("outcome") != r.get("outcome")) or \
                      abs(b.get("R", 0) - r.get("R", 0)) > 0.01 or r.get("blocked")
            if changed:
                print(f"    {r['t'][5:16]} {r['path']:<21} "
                      f"{str(b.get('outcome')):>6s}{b.get('R',0):+7.2f}R -> "
                      f"{str(r.get('outcome')):>6s}{r.get('R',0):+7.2f}R"
                      + ("  BLOCKED" if r.get("blocked") else ""))
        for p in sorted({r["path"] for r in base}):
            sb = stats([r for r in base if r["path"] == p])
            ss = stats([r for r in rows if r["path"] == p])
            print(f"  {p:<22}{sb['n']:>4d}{sb['wr']:>6.1f}%{ss['wr']:>6.1f}%"
                  f"{sb['pnl']:>+9.2f}{ss['pnl']:>+9.2f}{ss['dd']:>7.2f}")
        return

    all_on = run_arm(recs_by_day, {s for s in SWITCHES if s != "ATLAS_NO_REPRICE"})
    s = stats(all_on)
    results["ALL_ON"] = s
    print(f"{'ALL ON':<34}{s['n']:>4d}{s['filled']:>5d}{s['blocked']:>5d}"
          f"{s['missed']:>5d}{s['wr']:>6.1f}%{s['pnl']:>+9.2f}{s['R']:>+8.2f}{s['dd']:>7.2f}")

    print("\nper path (baseline -> ALL ON):")
    paths = sorted({r["path"] for r in base})
    print(f"  {'path':<22}{'n':>4s}{'WRb':>7s}{'WRon':>7s}{'PnLb':>9s}{'PnLon':>9s}{'DDon':>7s}")
    for p in paths:
        sb = stats([r for r in base if r["path"] == p])
        so = stats([r for r in all_on if r["path"] == p])
        print(f"  {p:<22}{sb['n']:>4d}{sb['wr']:>6.1f}%{so['wr']:>6.1f}%"
              f"{sb['pnl']:>+9.2f}{so['pnl']:>+9.2f}{so['dd']:>7.2f}")

    ch = [r for r in all_on if abs(r.get("entry_delta", 0)) > 0.001 and not r.get("blocked")]
    print(f"\nentries re-priced: {len(ch)}")
    for r in ch[:25]:
        print(f"  {r['t'][5:16]} {r['path']:<21} moved {r['entry_delta']:+7.2f} -> "
              f"{r['outcome']:<5}{r['R']:+6.2f}R")


if __name__ == "__main__":
    main()
