"""
scenario_audit60.py — find the master-prompt scenarios in the actual cached tape.

For each detector group it scans the 12 final-set days bar by bar, records the
first real occurrences with exact timestamps and the candle data that produced
them, and reports what the bot actually did within +/-2 bars (from the journal).

It prints a compact evidence table used by MSNR_IMPLEMENTATION.md §15.  A
scenario that no detector finds is reported as NOT_OBSERVED — it is never
invented.

Usage:
    python scenario_audit60.py
"""
from __future__ import annotations

import glob
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from trading_engine import micro_structure as MS
from trading_engine import scenario as SC

DIRS = ("results/p0_week", "results/oos_base", "results/sept_base", "results/nov12_13_base")


def load():
    recs = defaultdict(list)
    for d in DIRS:
        for f in sorted(glob.glob(f"{d}/*.journal.jsonl")):
            for line in open(f):
                r = json.loads(line)
                recs[r["t"][:10]].append(r)
    for k in recs:
        recs[k].sort(key=lambda r: r["t"])
    return recs


def frame(recs):
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r["atr"] for r in recs],
    })


def what_bot_did(recs, i, w=2):
    for k in range(max(0, i - w), min(len(recs), i + w + 1)):
        s = recs[k].get("signal")
        if s:
            return f"{recs[k]['t'][11:16]} {s['path']} {s['direction']} {s['outcome']}"
    return "no signal"


def main():
    recs_by_day = load()
    hits = defaultdict(list)

    def record(group, day, i, recs, note):
        if len(hits[group]) < 4:
            r = recs[i]
            hits[group].append(
                f"{r['t']}  O{r['o']:.2f} H{r['h']:.2f} L{r['l']:.2f} C{r['c']:.2f}"
                f"  | {note} | bot: {what_bot_did(recs, i)}")

    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = frame(recs)
        H, L, C, A = (df["high"].to_numpy(float), df["low"].to_numpy(float),
                      df["close"].to_numpy(float), df["atr"].to_numpy(float))
        for i in range(24, len(df) - 1):
            d = "LONG" if C[i] >= C[i - 4] else "SHORT"
            sc = SC.read(df, i, d)
            stage = MS.continuation_stage(df, i, d)
            tx = MS.vol_texture(df, i)
            a = float(A[i])

            if float(sc["impulse_continuation"]) >= 0.62 and stage in (MS.NO_PULLBACK, MS.SHALLOW):
                fam = "strong displacement / shallow-or-no retest (1,2,6,10,18,19,27)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs,
                           f"no-retest {sc['impulse_continuation']:.2f}, eff {sc['eff']:.2f}, "
                           f"retr {sc['retrace_frac']:.2f}, leg {sc['leg_size']:.2f}ATR")
            if stage == MS.MICRO_BASE and sc["family"] in ("SHALLOW_PULLBACK", "UNCLEAR"):
                fam = "micro-base continuation (3,4,11,12,13,42,45)"
                if family_open(hits, fam, df, i):
                    b = MS.micro_base(df, i, d)
                    record(fam, day, i, recs,
                           f"base {b['base_lo']:.2f}-{b['base_hi']:.2f} {b['bars']} bars, "
                           f"post {b['post_move_atr']:.2f}ATR" if b else "base")
            if float(sc["climax"]) >= 0.58:
                fam = "momentum exhaustion / climax (5,7,43)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs, f"climax {sc['climax']:.2f}, ext {sc['ext_atr']:.2f}ATR")
            if bool(sc["failed_up"]) or bool(sc["failed_dn"]):
                fam = "false break / failed continuation (11,15,25,26)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs,
                           f"failed_{'up' if sc['failed_up'] else 'dn'}, close {C[i]:.2f}")
            if bool(sc["sweep_against"]):
                fam = "sweep followed by rejection (9,21,22)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs, f"sweep against {d}")
            if bool(sc["sweep_for"]):
                fam = "sweep followed by continuation (10,19,20)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs, f"sweep for {d}")
            if tx["spike"]:
                fam = "single spike then normal action (4,14,45,47)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs, "one-bar shock, neighbours ordinary")
            if tx["two_sided"]:
                fam = "two-sided churn / overlapping expansion (52,45)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs, f"wick {tx['wick_frac']:.2f}, eff {tx['dir_eff']:.2f}")
            if tx["directional"] and tx["expanding"]:
                fam = "directional expansion (5,13,51)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs, f"eff {tx['dir_eff']:.2f}, body {tx['body_frac']:.2f}")
            lvl = float(H[i - 1])
            cons = MS.level_consumption(df, i, lvl, d, look=40)
            if cons["tests"] >= 3 and cons["weakened"]:
                fam = "repeated tests weaken a level (14,B)"
                if family_open(hits, fam, df, i):
                    record(fam, day, i, recs,
                           f"{cons['tests']} tests, reaction {cons['reaction_first']:.2f}->"
                           f"{cons['reaction_last']:.2f}ATR")

        # signal-level groups
        for k, r in enumerate(recs):
            s = r.get("signal")
            if not s:
                continue
            dist = abs(float(s["entry"]) - C[k]) / float(A[k])
            if dist > 1.5 and s["outcome"] == "MISSED":
                fam = "stale / unreachable limit (29,31,33,28)"
                if family_open(hits, fam, df, k):
                    record(fam, day, k, recs,
                           f"{s['path']} quote {dist:.2f}ATR away, MISSED {s.get('reason','')}")
            if s["outcome"] == "MISSED" and s.get("reason") == "TP_CONSUMED":
                fam = "target reached before the limit filled (32)"
                if family_open(hits, fam, df, k):
                    record(fam, day, k, recs, f"{s['path']} {dist:.2f}ATR quote, TP first")

        # two paths, same bar, same/opposite direction
        by_t = defaultdict(list)
        for r in recs:
            if r.get("signal"):
                by_t[r["t"]].append(r["signal"])
        for t, ss in by_t.items():
            if len(ss) >= 2:
                dirs = {x["direction"] for x in ss}
                fam = ("two paths, opposite directions (56)" if len(dirs) == 2
                       else "two paths, same direction (55,58)")
                if family_open(hits, fam, df, 0):
                    hits[fam].append(f"{t}  " + " | ".join(
                        f"{x['path']} {x['direction']} e{x['entry']}" for x in ss))

    print("\n== real occurrences in the 12-day final set ==")
    for fam in sorted(hits):
        print(f"\n{fam}")
        for h in hits[fam][:3]:
            print(f"   {h}")

    print("\n== detector groups with no occurrence ==")
    all_groups = [
        "strong displacement / shallow-or-no retest (1,2,6,10,18,19,27)",
        "micro-base continuation (3,4,11,12,13,42,45)",
        "momentum exhaustion / climax (5,7,43)",
        "false break / failed continuation (11,15,25,26)",
        "sweep followed by rejection (9,21,22)",
        "sweep followed by continuation (10,19,20)",
        "single spike then normal action (4,14,45,47)",
        "two-sided churn / overlapping expansion (52,45)",
        "directional expansion (5,13,51)",
        "repeated tests weaken a level (14,B)",
        "stale / unreachable limit (29,31,33,28)",
        "target reached before the limit filled (32)",
        "two paths, same direction (55,58)",
        "two paths, opposite directions (56)",
    ]
    for g in all_groups:
        if g not in hits:
            print(f"   {g}")


def family_open(hits, fam, df, i):
    """One example per distinct hour, so the table is not 4 bars of one move."""
    if len(hits[fam]) >= 4:
        return False
    if hits[fam]:
        try:
            prev = pd.Timestamp(hits[fam][-1].split("  ")[0])
            if abs((pd.Timestamp(df["datetime"].iloc[i]) - prev).total_seconds()) < 3600:
                return False
        except Exception:
            pass
    return True


if __name__ == "__main__":
    main()