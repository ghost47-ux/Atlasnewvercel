"""
probe_micro.py — deterministic probes for the micro-structure layer.

Two kinds of test, both fast:

A. NO-LOOKAHEAD on real journal tapes.
   For every day, at sampled bars, compute the full read twice:
     * on the prefix df[:i+1]  (what the engine could have known);
     * on the whole day        (what a leaky implementation might read).
   And once more with every bar AFTER i multiplied by 1000.  All three must be
   identical.  The same check runs on scenario.read().

B. SYNTHETIC FIXTURES (labelled synthetic — they are mechanics tests, not market
   evidence) for the distinctions the corrective directive requires:
     * a tight pause that price leaves  -> micro_base found
     * a single OVERSIZED opposing candle -> last_opposing_cluster rejects it
     * one-bar shock vs sustained expansion -> vol_texture separates them
     * impulse + tight pause -> MICRO_BASE_CONTINUATION
     * impulse + 60% retrace -> DEEP_RETEST

Usage:
    python probe_micro.py
Exit code 0 only if every check passes.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict

import pandas as pd

from trading_engine import micro_structure as MS
from trading_engine import scenario as SC

FINAL_DIRS = ("results/p0_week", "results/oos_base",
              "results/sept_base", "results/nov12_13_base")

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))


def load(dirs) -> dict:
    recs = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.journal.jsonl")):
            for line in open(f):
                r = json.loads(line)
                recs[r["t"][:10]].append(r)
    for k in recs:
        recs[k].sort(key=lambda r: r["t"])
    return recs


def frame(recs) -> pd.DataFrame:
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r["atr"] for r in recs],
    })


# ── A. no-lookahead ─────────────────────────────────────────────────────────

def test_no_lookahead(recs_by_day) -> None:
    print("\nA. no-lookahead (prefix invariance + future mutation)")
    checked = 0
    bad = []
    for day in sorted(recs_by_day):
        df = frame(recs_by_day[day])
        n = len(df)
        for i in range(20, n, max(1, n // 7)):
            for d in ("LONG", "SHORT"):
                base = MS.describe(df, i, d)
                pref = MS.describe(df.iloc[:i + 1].reset_index(drop=True), i, d)
                fut = df.copy()
                fut.loc[i + 1:, ["open", "high", "low", "close", "atr"]] *= 1000.0
                mut = MS.describe(fut, i, d)
                s_base = SC.read(df, i, d)
                s_pref = SC.read(df.iloc[:i + 1].reset_index(drop=True), i, d)
                s_mut = SC.read(fut, i, d)
                checked += 1
                if base != pref or base != mut or s_base != s_pref or s_base != s_mut:
                    bad.append((day, i, d))
    check(f"micro_structure + scenario prefix/future invariance ({checked} bars)", not bad,
          f"{len(bad)} mismatches, first {bad[:2]}")


# ── B. synthetic fixtures ───────────────────────────────────────────────────

def mk(rows, atr=1.0) -> pd.DataFrame:
    """rows = [(o,h,l,c), ...] with a constant ATR, labelled SYNTHETIC."""
    return pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=len(rows), freq="15min", tz="UTC"),
        "open": [r[0] for r in rows], "high": [r[1] for r in rows],
        "low": [r[2] for r in rows], "close": [r[3] for r in rows],
        "atr": [atr] * len(rows),
    })


def trend_fixture(tight_pause: bool, deep_retrace: bool) -> pd.DataFrame:
    rows = []
    p = 100.0
    for _ in range(12):                      # orderly rise
        rows.append((p, p + 0.8, p - 0.2, p + 0.6)); p += 0.6
    if tight_pause:
        for _ in range(3):                   # tight pause at ~107.5
            rows.append((p, p + 0.35, p - 0.05, p + 0.25))
        for _ in range(5):                   # resume strongly
            rows.append((p, p + 1.2, p - 0.1, p + 1.0)); p += 1.0
    elif deep_retrace:
        for k in range(8):                   # straight retrace (no reclaim)
            rows.append((p, p + 0.05, p - 1.1, p - 1.0)); p -= 1.0
    return mk(rows)


def test_micro_base() -> None:
    print("\nB1. micro-base (SYNTHETIC)")
    df = trend_fixture(tight_pause=True, deep_retrace=False)
    b = MS.micro_base(df, len(df) - 1, "LONG")
    check("micro_base finds the tight pause price left", b is not None,
          "None returned")
    if b:
        check("base height <= 1 ATR and post-move >= 1 ATR",
              0.4 <= b["height_atr"] <= 1.0 and b["post_move_atr"] >= 1.0,
              str(b))
    st = MS.continuation_stage(df, len(df) - 1, "LONG")
    check("stage = MICRO_BASE_CONTINUATION after the pause", st == MS.MICRO_BASE, st)


def test_deep_retest() -> None:
    print("\nB2. deep retest vs no pullback (SYNTHETIC)")
    df = trend_fixture(tight_pause=False, deep_retrace=True)
    st = MS.continuation_stage(df, len(df) - 1, "LONG")
    check("60% retrace with no reclaim -> DEEP_RETEST", st == MS.DEEP, st)


def test_oversized_opposing() -> None:
    print("\nB3. one oversized opposing candle is not a base (SYNTHETIC)")
    rows = []
    p = 100.0
    for _ in range(10):
        rows.append((p, p + 0.6, p - 0.1, p + 0.5)); p += 0.5
    rows.append((p, p + 0.1, p - 2.4, p - 2.2)); p -= 2.2       # 2.5 ATR bearish
    for _ in range(3):
        rows.append((p, p + 0.5, p - 0.1, p + 0.4)); p += 0.4
    df = mk(rows)
    c = MS.last_opposing_cluster(df, len(df) - 1, "LONG")
    check("2.5-ATR opposing candle is rejected as a cluster", c is None,
          str(c) if c else "")


def test_vol_texture() -> None:
    print("\nB4. spike vs sustained expansion (SYNTHETIC)")
    base = [(100.0, 100.5, 99.5, 100.2)] * 30
    spike = base + [(100.2, 101.5, 98.7, 99.0),          # 2.8 ATR one-bar shock
                    (99.0, 99.6, 98.9, 99.4), (99.4, 100.0, 99.2, 99.8)]
    t1 = MS.vol_texture(mk(spike), len(spike) - 1)
    check("one-bar 2.8-ATR shock -> spike=True", t1["spike"] is True, str(t1["kind"]))
    sust = base + [(100.2, 101.8, 99.9, 101.6)] * 5      # five wide directional bars
    t2 = MS.vol_texture(mk(sust), len(sust) - 1)
    check("five wide directional bars -> sustained=True", t2["sustained"] is True,
          str(t2))
    check("... and classified directional, not spike",
          t2["directional"] and not t2["spike"], t2["kind"])


def test_level_consumption() -> None:
    print("\nB5. level consumption (SYNTHETIC)")
    rows = []
    p = 96.0
    for _ in range(8):                       # rise to just above the zone
        rows.append((p, p + 0.35, p - 0.05, p + 0.3)); p += 0.3
    rows.append((p, 100.6, p, 100.4))
    # Each test is one bar that straddles the 0.15-ATR band around 100.0; the
    # reaction bar is entirely above the band so it does not count as a test.
    for r in (2.2, 1.6, 1.0, 0.4):           # each test reacts less
        rows.append((100.3, 100.3, 99.90, 100.0))            # test (straddles)
        rows.append((100.20, 100.20 + r, 100.20, 100.20 + r))  # reaction above band
    df = mk(rows)
    c = MS.level_consumption(df, len(df) - 1, 100.0, "LONG")
    check("four tests with decaying reaction -> weakened", c["weakened"] is True, str(c))
    check("... and not 'accepted through'", c["accepted_through"] is False, str(c))


def main() -> int:
    recs = load(FINAL_DIRS)
    test_no_lookahead(recs)
    test_micro_base()
    test_deep_retest()
    test_oversized_opposing()
    test_vol_texture()
    test_level_consumption()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("failed:", FAIL)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())