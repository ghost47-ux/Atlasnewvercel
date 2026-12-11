"""
direction_probe2.py — the actionable cut: which DECISION-TIME, TAPE-DERIVED
feature separates a right direction from a wrong one?

direction_probe.py showed the engine's own numbers (htf_median, sweep flags).
This one rebuilds the same tape the play layer sees (bare OHLC) and measures the
features the play layer could actually compute:

  * the HTF lean from the tape itself -- where the close sits in the last 48 /
    96 bars, and the net displacement over 24 / 96 bars in ATR;
  * the same quantities SIGNED AGAINST THE TRADE (with-trend vs against-trend);
  * the scenario read (family/stage/sweep flags) and the session hour;
  * a truncation filter: a signal whose 4h forward window runs past the tape's
    end is dropped, so late-day signals cannot look wrong just because the tape
    stopped (this is what made hours 20-23 look like a 0% window).

Usage:
    python direction_probe2.py
    python direction_probe2.py --wrong
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict

import numpy as np
import pandas as pd

import play_probe as P


def load_all() -> list[tuple[str, list[dict]]]:
    out = []
    for f in sorted(glob.glob("results/*/*.journal.jsonl")):
        recs = [json.loads(l) for l in open(f)]
        recs.sort(key=lambda r: r["t"])
        out.append((f.split("/")[1], recs))
    return out


def tape_feats(df: pd.DataFrame, i: int, d: str) -> dict:
    """Features computable from the tape alone at bar i (no lookahead)."""
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    C = df["close"].to_numpy(float)
    a = float(df["atr"].iloc[i]) or 1.0
    s = 1.0 if d == "LONG" else -1.0

    def pos(n: int) -> float:
        lo = max(0, i - n + 1)
        hi, low = float(H[lo:i + 1].max()), float(L[lo:i + 1].min())
        if hi - low < 1e-9:
            return 0.5
        return (C[i] - low) / (hi - low)

    def disp(n: int) -> float:
        lo = max(0, i - n)
        return (C[i] - C[lo]) / a

    def slope(n: int) -> float:
        lo = max(0, i - 2 * n)
        if i - lo < n + 1:
            return 0.0
        return (float(C[i - n + 1:i + 1].mean()) - float(C[lo:i - n + 1].mean())) / a

    p48, p96 = pos(48), pos(96)
    t24, t96 = disp(24), disp(96)
    sl48, sl96 = slope(24), slope(48)
    return dict(
        p48=p48, p96=p96, t24=t24, t96=t96, sl48=sl48, sl96=sl96,
        # signed for the trade: positive = the tape leans WITH the trade
        lean48=(p48 - 0.5) * 2 * s,
        lean96=(p96 - 0.5) * 2 * s,
        with24=t24 * s,
        with96=t96 * s,
        with_slope=sl48 * s,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrong", action="store_true")
    args = ap.parse_args()

    from trading_engine.scenario import read as scread
    from trading_engine.micro_structure import continuation_stage

    rows, dropped = [], 0
    for src, recs in load_all():
        df = P.build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        for i, r in enumerate(recs):
            if not r.get("signal"):
                continue
            if i + 9 >= len(recs):            # truncated 4h window
                dropped += 1
                continue
            fwd = r.get("fwd") or {}
            up = float(fwd.get("next4h_up_atr") or 0.0)
            dn = float(fwd.get("next4h_down_atr") or 0.0)
            d = str(r["signal"].get("direction", "")).upper()
            if d not in ("LONG", "SHORT"):
                continue
            ok = (up > dn) if d == "LONG" else (dn > up)
            edge = (up - dn) if d == "LONG" else (dn - up)
            f = tape_feats(df, i, d)
            sc = scread(df, i, d)
            st = continuation_stage(df, i, d)
            f.update(path=str(r["signal"].get("path", "")),
                     dir=d, outcome=str(r.get("outcome", "")),
                     hour=int(str(r["t"])[11:13]),
                     fam=str(sc.get("family", "")), stage=st,
                     sw_for=int(bool(sc.get("sweep_for"))),
                     sw_against=int(bool(sc.get("sweep_against"))),
                     imp=float(sc.get("impulse_continuation") or 0.0))
            rows.append((f, ok, edge))
    print(f"signals {len(rows)}  (dropped {dropped} with a truncated forward window)")
    okn = sum(1 for _, t, _ in rows if t)
    print(f"DIRECTION RIGHT {okn}/{len(rows)} = {100 * okn / len(rows):.1f}%\n")

    groups = defaultdict(list)
    for f, t, e in rows:
        key = []
        key.append(("trade WITH the 48-bar lean" if f["lean48"] > 0.25 else
                    "trade AGAINST the 48-bar lean" if f["lean48"] < -0.25 else
                    "lean flat"))
        key.append(("24-bar displacement with trade" if f["with24"] > 0.5 else
                    "24-bar displacement against trade" if f["with24"] < -0.5 else
                    "24-bar flat"))
        key.append(("trade WITH the HTF slope" if f["with_slope"] > 0.1 else
                    "trade AGAINST the HTF slope" if f["with_slope"] < -0.1 else
                    "slope flat"))
        for k in key:
            groups[k].append((f, t, e))

    print("## conditioned on the trade's side of the tape's own lean")
    for k in sorted(groups, key=lambda k: -len(groups[k])):
        g = groups[k]
        o = sum(1 for _, t, _ in g if t)
        print(f"   {k:38s} n {len(g):3d}  right {100 * o / len(g):5.1f}%")

    print("\n## the decisive three, as a trader reads them")
    for name, sel in (
        ("with the 48-bar lean", lambda f: f["lean48"] > 0.25),
        ("against the 48-bar lean", lambda f: f["lean48"] < -0.25),
        ("against lean AND sweep_against", lambda f: f["lean48"] < -0.25 and f["sw_against"]),
        ("against lean AND no sweep", lambda f: f["lean48"] < -0.25 and not f["sw_for"] and not f["sw_against"]),
        ("with lean AND sweep_for", lambda f: f["lean48"] > 0.25 and f["sw_for"]),
        ("against the 96-bar lean", lambda f: f["lean96"] < -0.25),
        ("24-bar displacement against, >=1 ATR", lambda f: f["with24"] < -1.0),
        ("WITH 24-bar displacement", lambda f: f["with24"] > 0.5),
    ):
        g = [r for r in rows if sel(r[0])]
        if not g:
            print(f"   {name:40s} -")
            continue
        o = sum(1 for _, t, _ in g if t)
        edge = sum(e for _, _, e in g)
        print(f"   {name:40s} n {len(g):3d}  right {100 * o / len(g):5.1f}%  "
              f"forward edge sum {edge:+7.2f} ATR")

    if args.wrong:
        print("\n## WRONG-DIRECTION SIGNALS (truncation-filtered)")
        for f, _, e in sorted([r for r in rows if not r[1]], key=lambda r: r[2]):
            print(f"   {f['path'][:22]:22s} {f['dir']:5s} edge {e:+5.2f} "
                  f"lean48 {f['lean48']:+.2f} lean96 {f['lean96']:+.2f} "
                  f"with24 {f['with24']:+5.2f} slope {f['with_slope']:+.2f} "
                  f"sw {f['sw_for']}{f['sw_against']} {f['stage'][:16]:16s} "
                  f"{f['fam'][:16]:16s} h{f['hour']:02d} {f['outcome']}")


if __name__ == "__main__":
    main()
