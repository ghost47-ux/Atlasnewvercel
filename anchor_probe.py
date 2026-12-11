"""
anchor_probe.py — emitted geometry vs micro-structure-anchored geometry.

A *targeted replay*, not a full-day engine run.  It takes the signals the
shipped engine actually emitted (the 12-day final set), rebuilds the exact 15M
tape the harness used (the journal's own per-bar OHLC/ATR, which is the tape the
run saw — the cached CSVs are later re-fetches and need not match), and applies
two decisions to the same bars:

  OLD   the geometry the signal carried when it was emitted;
  NEW   the geometry ATLAS_VAR_ANCHOR would have written at the same bar.

Both execute through fast_parity.simulate() — MARKET at the signal close,
LIMIT/STOP only when a LATER bar trades the level, TP before fill = MISSED,
SL before a STOP trigger = MISSED, SL before TP inside a bar, TP never on the
fill bar, 8-bar ledger window.

Nothing here runs in the engine.  It exists to show a decision delta or its
absence on real bars.

Usage:
    python anchor_probe.py                    # final set
    python anchor_probe.py --all              # every results dir, deduped
    python anchor_probe.py --only VAR_ANCHOR  # single switch label
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import pandas as pd

FINAL_DIRS = ("results/p0_week", "results/oos_base",
              "results/sept_base", "results/nov12_13_base")


def load(dirs) -> dict:
    recs_by_day = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.journal.jsonl"))):
            for line in open(f):
                r = json.loads(line)
                recs_by_day[r["t"][:10]].append(r)
    for day in recs_by_day:
        recs_by_day[day].sort(key=lambda r: r["t"])
    return recs_by_day


def build(recs) -> pd.DataFrame:
    """The exact tape the harness decided on, from the journal."""
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r["atr"] for r in recs],
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dirs", nargs="*", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--variant", default="both",
                    choices=("anchor", "confirm", "both"))
    args = ap.parse_args()

    from fast_parity import simulate
    from trading_engine import micro_structure as MS
    from trading_engine.path_variant import (variant_confirm_entry,
                                             variant_micro_anchor)

    variants = {"anchor": ("ATLAS_VAR_ANCHOR", variant_micro_anchor),
                "confirm": ("ATLAS_VAR_CONFIRM", variant_confirm_entry)}
    use = list(variants) if args.variant == "both" else [args.variant]
    for _n, (_sw, _fn) in variants.items():
        os.environ[_sw] = "1" if _n in use else "0"

    dirs = args.dirs or (sorted(d for d in glob.glob("results/*") if os.path.isdir(d))
                         if args.all else list(FINAL_DIRS))
    recs_by_day = load(dirs)

    rows, seen = [], set()
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            key = (r["t"], sig.get("path"), sig.get("direction"),
                   round(float(sig.get("entry") or 0), 2),
                   round(float(sig.get("sl") or 0), 2),
                   round(float(sig.get("tp") or 0), 2))
            if key in seen:
                continue
            seen.add(key)
            d = str(sig["direction"]).upper()
            old_e, old_sl, old_tp = (float(sig["entry"]), float(sig["sl"]),
                                     float(sig["tp"]))
            old = simulate(i, d, old_e, old_sl, old_tp, H, L, C, 8)
            pseudo = dict(direction=d, entry_price=old_e, stop_loss=old_sl,
                          take_profit=old_tp,
                          execution_type=sig.get("exec_kind", "LIMIT"),
                          setup_path=sig.get("path", ""))
            a = MS._atr(df, i)
            tx = MS.vol_texture(df, i)
            stage = MS.continuation_stage(df, i, d)
            for name in use:
                _switch, fn = variants[name]
                new_tr = fn(dict(pseudo), df, i)
                changed = (new_tr is not None and
                           (round(float(new_tr["entry_price"]), 2) != round(old_e, 2) or
                            round(float(new_tr["stop_loss"]), 2) != round(old_sl, 2)))
                new = (simulate(i, d, float(new_tr["entry_price"]),
                                float(new_tr["stop_loss"]), float(new_tr["take_profit"]),
                                H, L, C, 8) if changed else old)
                rows.append(dict(
                    which=name, day=day, t=r["t"], path=sig["path"], dir=d,
                    old_e=old_e, old_sl=old_sl, old_tp=old_tp,
                    dist_atr=round(abs(old_e - C[i]) / a, 2),
                    stage=stage, texture=tx["kind"], changed=changed,
                    new_e=float(new_tr["entry_price"]) if changed else old_e,
                    new_sl=float(new_tr["stop_loss"]) if changed else old_sl,
                    note=str(new_tr.get("variant", "")) if changed else "",
                    old_out=old["outcome"], old_pnl=old["pnl"],
                    new_out=new["outcome"], new_pnl=new["pnl"],
                    journal_out=sig.get("outcome"), journal_pnl=sig.get("pnl"),
                ))

    def agg(rs, side):
        fills = [r for r in rs if r[f"{side}_out"] in ("TP", "SL")]
        wins = [r for r in fills if r[f"{side}_out"] == "TP"]
        pnl = sum(r[f"{side}_pnl"] for r in rs)
        return len(fills), (100.0 * len(wins) / len(fills) if fills else 0.0), pnl

    for name in use:
        rs_all = [r for r in rows if r["which"] == name]
        ch = [r for r in rs_all if r["changed"]]
        print(f"\n## {name.upper()}: {len(rs_all)} signals, {len(recs_by_day)} days, {len(ch)} changed")
        for label, rs in (("ALL", rs_all), ("CHANGED", ch)):
            for side in ("old", "new"):
                n, w, p = agg(rs, side)
                print(f"   {label:8s} {side:3s}: fills {n:3d}  WR {w:5.1f}%  pnl {p:+9.2f}")
        agree = sum(1 for r in rs_all if r["old_out"] == r["journal_out"])
        print(f"   emitted-geometry replay agrees with journal: {agree}/{len(rs_all)}")
        if ch:
            print("   changed cases (OLD -> NEW):")
            for r in sorted(ch, key=lambda x: x["t"])[:40]:
                print(f"   {r['t'][:16]} {r['path'][:19]:19s} {r['dir']:5s} "
                      f"{r['old_e']:.2f}/{r['old_sl']:.2f} {r['old_out']:6s}"
                      f"({r['old_pnl']:+7.2f}) -> {r['new_e']:.2f}/{r['new_sl']:.2f} "
                      f"{r['new_out']:6s}({r['new_pnl']:+7.2f}) | {r['stage']}/{r['texture']}")
            if len(ch) > 40:
                print(f"   ... {len(ch) - 40} more")


if __name__ == "__main__":
    main()