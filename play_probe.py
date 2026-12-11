"""
play_probe.py — targeted replay of the per-path play layer on the journal tapes.

Not a full-day engine run.  It rebuilds the 15M tape each signal decided on
(the journal's own OHLC/ATR) and asks, for every signal the engine emitted:

  1. what does the volatility/noise relocation do to the exact order the engine
     sent?  (baseline vs relocate)
  2. what does the full per-path play layer do?  (baseline vs play)
  3. which path/scenario branch fired, and what did it change?

Honest fill model is fast_parity.simulate, identical to gen_probe.py: MARKET at
the close, LIMIT/STOP only when a later bar trades the level, TP before the
fill is MISSED, SL beats TP inside a bar, TP never on the fill bar, 8-bar
ledger window.

Usage:
    python play_probe.py
    python play_probe.py --path AV_SWEEP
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
LEDGER = 8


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
    return pd.DataFrame({
        "datetime": [pd.Timestamp(r["t"]) for r in recs],
        "open": [r["o"] for r in recs], "high": [r["h"] for r in recs],
        "low": [r["l"] for r in recs], "close": [r["c"] for r in recs],
        "atr": [r["atr"] for r in recs],
        "main_regime": [r.get("regime", "") for r in recs],
        "sub_classifier": [r.get("sub", "") for r in recs],
        "mkt_mode": [r.get("mkt_mode", "") for r in recs],
    })


def post_chain(trade, df, i, with_plays: bool, memory=None):
    """Mirror select_daily_trade's post-selection chain exactly.

    This is the honest A/B: the engine's own builder output (the journal signal)
    is fed through the same conversions the live bot runs, with and without the
    new path_plays layer, and then through the live _final_geometry.
    """
    from trading_engine import regime_arm, path_playbook, path_variant
    from trading_engine import market_align, scenario, entry_style
    from trading_engine.path_plays import play as _play
    from trading_engine.opportunity import (_final_geometry as _fg,
                                            _reprice_unreachable_retest as _rep)
    try:
        trade = regime_arm.arm(trade, df, i, memory)
    except Exception:
        pass
    try:
        trade = path_playbook.apply(trade, df, i)
    except Exception:
        pass
    try:
        trade = path_variant.apply(trade, df, i)
    except Exception:
        pass
    if with_plays:
        # The plays run on the geometry the builder produced, BEFORE the
        # entry_style styling: measured, judging them on the post-styling
        # geometry instead cost -23.92 (it converted fills into misses).
        try:
            trade = _play(trade, df, i)
        except Exception:
            pass
    try:
        trade = market_align.apply(trade)
    except Exception:
        pass
    try:
        trade = scenario.annotate(trade, df, i)
    except Exception:
        pass
    try:
        trade = entry_style.mid_range_block(trade, df, i)
        trade = entry_style.counter_trend_block(trade, df, i)
        trade = entry_style.restyle(trade, df, i)
        trade = entry_style.tp_floor(trade, df, i)
        trade = entry_style.reachable_entry(trade, df, i)
        trade = entry_style.convergence_entry(trade, df, i)
        trade = entry_style.risk_floor(trade, df, i)
        trade = entry_style.stop_clearance(trade, df, i)
        trade = entry_style.better_entry(trade, df, i)
    except Exception:
        pass
    trade = _rep(trade, df, i)
    return _fg(trade, df, i, memory)


def gaps(args) -> None:
    """The real chain's leftover misses and weak cells, with the read at the bar.

    This is the target list a gear shift has to answer: where the chain's own
    execution leaves a valid thesis unfilled, or fills it in the wrong shape.
    """
    from fast_parity import simulate
    from trading_engine.scenario import read as scread
    from trading_engine.micro_structure import continuation_stage, vol_texture
    recs_by_day = load(args.dirs)
    print(f"tapes: {', '.join(args.dirs)}")
    missed, cells = [], defaultdict(list)
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        last = {}
        for i, r in enumerate(recs):
            sig = r.get("signal")
            ps = None
            if sig:
                ps = dict(bar_idx=i, direction=str(sig["direction"]).upper(),
                          entry_price=float(sig["entry"]), stop_loss=float(sig["sl"]),
                          take_profit=float(sig["tp"]),
                          execution_type=sig.get("exec_kind", "LIMIT"),
                          setup_path=str(sig.get("path", "")),
                          trader_read=(sig.get("trade") or {}).get("trader_read"))
            tr = post_chain(dict(ps), df, i, False) if ps else post_chain(None, df, i, False)
            if tr is not None and tr.get("gen_note"):
                if any(abs(i - j) < 8 for j in last.get(tr["direction"], [])):
                    tr = None
                else:
                    last.setdefault(tr["direction"], []).append(i)
            if tr is None:
                continue
            d = tr["direction"]
            a = float(df["atr"].iloc[i]) or 1.0
            s = simulate(i, d, float(tr["entry_price"]), float(tr["stop_loss"]),
                         float(tr["take_profit"]), H, L, C, LEDGER)
            path = str(tr.get("setup_path", ""))
            sc = scread(df, i, d)
            stage = continuation_stage(df, i, d)
            x = (float(df["close"].iloc[i]) - float(tr["entry_price"])) * (1 if d == "LONG" else -1)
            row = dict(t=r["t"][:16], path=path, dir=d, out=s["outcome"],
                       pnl=s["pnl"], x=round(x / a, 2),
                       risk=round(abs(float(tr["entry_price"]) - float(tr["stop_loss"])) / a, 2),
                       fam=sc.get("family"), imp=sc.get("impulse_continuation"),
                       stage=stage, tex=vol_texture(df, i)["kind"],
                       kind=str(tr.get("execution_type", "")))
            cells[(path, sc.get("family"), stage)].append(row)
            if row["out"] == "MISSED":
                missed.append(row)
    print(f"\n## CHAIN MISSES ({len(missed)})")
    for r in sorted(missed, key=lambda x: x["t"]):
        print(f"   {r['t']} {r['path'][:20]:20s} {r['dir']:5s} {r['kind']:6s} "
              f"x={r['x']:+.2f} risk={r['risk']:.2f} | {r['fam']}/{r['stage']} "
              f"imp={r['imp']} tex={r['tex']}")
    print(f"\n## WEAK CELLS (fills with WR<=50% or net<0, n>0)")
    for key in sorted(cells, key=lambda k: sum(r['pnl'] for r in cells[k])):
        rows = cells[key]
        fills = [r for r in rows if r["out"] in ("TP", "SL")]
        wins = [r for r in fills if r["out"] == "TP"]
        pnl = sum(r["pnl"] for r in rows)
        if not fills or len(fills) == len(wins):
            continue
        print(f"   {key[0][:20]:20s} {key[1]:20s} {key[2]:22s} n={len(rows)} "
              f"fills={len(fills)} WR={100 * len(wins) / len(fills):5.1f}% "
              f"pnl={pnl:+8.2f}  x=[{','.join(str(r['x']) for r in rows)}]")


def matrix(args) -> None:
    """Per-path x scenario/stage baseline outcomes: where each path's default
    entry is wrong.  The evidence a gear shift has to answer."""
    from fast_parity import simulate
    from trading_engine.scenario import read as scread
    from trading_engine.micro_structure import continuation_stage
    recs_by_day = load(args.dirs)
    cells = defaultdict(list)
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
            d = str(sig["direction"]).upper()
            path = str(sig.get("path", ""))
            a = float(df["atr"].iloc[i]) or 1.0
            sc = scread(df, i, d)
            stage = continuation_stage(df, i, d)
            s = simulate(i, d, float(sig["entry"]), float(sig["sl"]),
                         float(sig["tp"]), H, L, C, LEDGER)
            x = (float(df["close"].iloc[i]) - float(sig["entry"])) * (1 if d == "LONG" else -1)
            key = (path, sc.get("family", "?"), stage)
            cells[key].append(dict(out=s["outcome"], pnl=s["pnl"],
                                   x=round(x / a, 2),
                                   risk=round(abs(float(sig["entry"]) - float(sig["sl"])) / a, 2),
                                   mig=sc.get("impulse_continuation"),
                                   vol=sc.get("unstable_vol"), t=r["t"][:16]))
    print(f"tapes: {', '.join(args.dirs)}")
    print(f"{'path':22s} {'scenario':20s} {'stage':22s} {'n':>2s} {'fills':>5s} "
          f"{'WR':>6s} {'pnl':>9s}  entries(x ATR) / missed")
    for key in sorted(cells, key=lambda k: (k[0], -sum(r['pnl'] for r in cells[k]))):
        rows = cells[key]
        fills = [r for r in rows if r["out"] in ("TP", "SL")]
        wins = [r for r in fills if r["out"] == "TP"]
        xs = ",".join(str(r["x"]) for r in rows)
        miss = sum(1 for r in rows if r["out"] == "MISSED")
        print(f"{key[0]:22s} {key[1]:20s} {key[2]:22s} {len(rows):2d} "
              f"{len(fills):5d} {100 * len(wins) / max(len(fills), 1):5.1f}% "
              f"{sum(r['pnl'] for r in rows):+9.2f}  [{xs}] missed={miss}")


# per-path summary in either direction
def _rep(label, rows):
    fills = [r for r in rows if r["out"] in ("TP", "SL")]
    wins = [r for r in fills if r["out"] == "TP"]
    print(f"   {label:24s} n {len(rows):3d}  fills {len(fills):3d}  "
          f"WR {100 * len(wins) / max(len(fills), 1):5.1f}% "
          f"({len(wins)}/{len(fills)})  pnl {sum(r['pnl'] for r in rows):+9.2f}  "
          f"exits {dict(Counter(r['out'] for r in rows))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=list(FINAL_DIRS))
    ap.add_argument("--path", default=None)
    ap.add_argument("--show", type=int, default=40)
    ap.add_argument("--no-combined", action="store_true")
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--gaps", action="store_true")
    ap.add_argument("--faithful", action="store_true",
                    help="feed the plays the journaled pre-play geometry instead "
                         "of the final styled trade (matches the live call)")
    args = ap.parse_args()

    if args.matrix:
        return matrix(args)
    if args.gaps:
        return gaps(args)

    from fast_parity import simulate
    from trading_engine.path_plays import play, relocate_noise

    recs_by_day = load(args.dirs)
    print(f"tapes: {', '.join(args.dirs)}  ({len(recs_by_day)} days)")

    base, reloc, full = [], [], []
    changed_reloc, changed_play = [], []
    by_path = defaultdict(lambda: defaultdict(list))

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
            path = str(sig.get("path", ""))
            if args.path and path != args.path:
                continue
            d = str(sig["direction"]).upper()
            e, sl, tp = float(sig["entry"]), float(sig["sl"]), float(sig["tp"])
            ps = dict(bar_idx=i, direction=d, entry_price=e, stop_loss=sl,
                      take_profit=tp, execution_type=sig.get("exec_kind", "LIMIT"),
                      setup_path=path)
            s_base = simulate(i, d, e, sl, tp, H, L, C, LEDGER)
            rt = relocate_noise(dict(ps), df, i)
            s_rel = (simulate(i, d, float(rt["entry_price"]), float(rt["stop_loss"]),
                              float(rt["take_profit"]), H, L, C, LEDGER)
                     if rt is not None else s_base)
            ft = play(dict(ps), df, i)
            s_full = (simulate(i, d, float(ft["entry_price"]), float(ft["stop_loss"]),
                               float(ft["take_profit"]), H, L, C, LEDGER)
                      if ft is not None else s_base)
            a = float(df["atr"].iloc[i])
            base.append(dict(out=s_base["outcome"], pnl=s_base["pnl"]))
            reloc.append(dict(out=s_rel["outcome"], pnl=s_rel["pnl"]))
            full.append(dict(out=s_full["outcome"], pnl=s_full["pnl"]))
            by_path[path]["base"].append(dict(out=s_base["outcome"], pnl=s_base["pnl"]))
            by_path[path]["reloc"].append(dict(out=s_rel["outcome"], pnl=s_rel["pnl"]))
            by_path[path]["full"].append(dict(out=s_full["outcome"], pnl=s_full["pnl"]))
            if rt is not None and (round(float(rt["entry_price"]), 2) != round(e, 2)
                                   or round(float(rt["stop_loss"]), 2) != round(sl, 2)):
                changed_reloc.append(dict(t=r["t"], path=path, dir=d, a=a,
                                          risk=(abs(e - sl) / a),
                                          old=s_base, new=s_rel,
                                          note=rt.get("noise_relocate", "")))
            if ft is not None and (round(float(ft["entry_price"]), 2) != round(e, 2)
                                   or round(float(ft["stop_loss"]), 2) != round(sl, 2)):
                changed_play.append(dict(t=r["t"], path=path, dir=d, a=a,
                                         old=s_base, new=s_full,
                                         reloc=rt is not ft,
                                         note=ft.get("path_play", "")
                                              or ft.get("noise_relocate", "")))

    print("\n## ALL SIGNALS (isolated effects; the chain is the FULL CHAIN section)")
    _rep("BASELINE", base)
    _rep("+NOISE_RELOCATE only", reloc)
    _rep("+SCENARIO PLAY only", full)

    print(f"\n## CHANGED BY RELOCATE — {len(changed_reloc)} signals")
    for r in sorted(changed_reloc, key=lambda x: x["t"]):
        print(f"   {r['t'][:16]} {r['path'][:20]:20s} {r['dir']:5s} "
              f"risk {r['risk']:.2f} ATR | {r['old']['outcome']:6s}"
              f"({r['old']['pnl']:+7.2f}) -> {r['new']['outcome']:6s}"
              f"({r['new']['pnl']:+7.2f})\n        {r['note']}")

    print(f"\n## CHANGED BY PLAYS — {len(changed_play)} signals")
    for r in sorted(changed_play, key=lambda x: x["t"])[: args.show]:
        print(f"   {r['t'][:16]} {r['path'][:20]:20s} {r['dir']:5s} "
              f"| {r['old']['outcome']:6s}({r['old']['pnl']:+7.2f}) -> "
              f"{r['new']['outcome']:6s}({r['new']['pnl']:+7.2f})\n"
              f"        {r['note']}")

    if not args.no_combined:
        print("\n## FULL CHAIN — the real post-selection chain, WITHOUT vs WITH path_plays")
        old_rows, new_rows = [], []
        for day in sorted(recs_by_day):
            recs = recs_by_day[day]
            df = build(recs)
            H = df["high"].to_numpy(float)
            L = df["low"].to_numpy(float)
            C = df["close"].to_numpy(float)
            last_old, last_new = {}, {}
            for i, r in enumerate(recs):
                sig = r.get("signal")
                ps = None
                if sig:
                    _t = sig.get("trade") or {}
                    _pre = _t.get("pre_play") if getattr(args, "faithful", False) else None
                    if isinstance(_pre, dict) and _pre.get("entry_price") is not None:
                        # FAITHFUL: feed the plays exactly the geometry the live
                        # call judged (journaled on the trade as `pre_play`),
                        # not the final styled trade the record normally holds.
                        ps = dict(bar_idx=i,
                                  direction=str(_pre.get("direction") or sig["direction"]).upper(),
                                  entry_price=float(_pre.get("entry_price")),
                                  stop_loss=float(_pre.get("stop_loss")),
                                  take_profit=float(_pre.get("take_profit")),
                                  execution_type=str(_pre.get("execution_type")
                                                     or _pre.get("exec_kind") or "LIMIT"),
                                  setup_path=str(_pre.get("setup_path")
                                                 or sig.get("path", "")),
                                  structural_rr=_pre.get("structural_rr"),
                                  trader_read=_pre.get("trader_read") or _t.get("trader_read"))
                    else:
                        ps = dict(bar_idx=i, direction=str(sig["direction"]).upper(),
                                  entry_price=float(sig["entry"]), stop_loss=float(sig["sl"]),
                                  take_profit=float(sig["tp"]),
                                  execution_type=sig.get("exec_kind", "LIMIT"),
                                  setup_path=str(sig.get("path", "")),
                                  trader_read=(sig.get("trade") or {}).get("trader_read"))
                for with_plays, rows, last in ((False, old_rows, last_old),
                                               (True, new_rows, last_new)):
                    tr = post_chain(dict(ps), df, i, with_plays) if ps else \
                        post_chain(None, df, i, with_plays)
                    if tr is not None and tr.get("gen_note"):
                        if any(abs(i - j) < 8 for j in last.get(tr["direction"], [])):
                            tr = None
                        else:
                            last.setdefault(tr["direction"], []).append(i)
                    if tr is not None:
                        ss = simulate(i, tr["direction"], float(tr["entry_price"]),
                                      float(tr["stop_loss"]), float(tr["take_profit"]),
                                      H, L, C, LEDGER)
                        rows.append(dict(out=ss["outcome"], pnl=ss["pnl"],
                                         path=tr.get("setup_path", ""),
                                         geo=(str(tr["direction"]),
                                              round(float(tr["entry_price"]), 4),
                                              round(float(tr["stop_loss"]), 4),
                                              round(float(tr["take_profit"]), 4),
                                              str(tr.get("exec_kind") or tr.get("execution_type") or ""))))
                    else:
                        rows.append(dict(out=None, pnl=0.0, path="", geo=None))
        conv = sum(1 for a, b in zip(old_rows, new_rows) if a["geo"] != b["geo"])
        _rep("CHAIN without path_plays", old_rows)
        _rep("CHAIN with path_plays", new_rows)
        print(f"   play-layer conversions on this set: {conv} bars")
        print("   per path (without -> with):")
        for p in sorted({r["path"] for r in old_rows + new_rows if r["path"]}):
            o = [r for r in old_rows if r["path"] == p]
            n = [r for r in new_rows if r["path"] == p]
            of = [r for r in o if r["out"] in ("TP", "SL")]
            nf = [r for r in n if r["out"] in ("TP", "SL")]
            ow = len([r for r in of if r["out"] == "TP"])
            nw = len([r for r in nf if r["out"] == "TP"])
            print(f"     {p:22s} {len(of):3d}/{100 * ow / max(len(of), 1):5.1f}% "
                  f"{sum(r['pnl'] for r in o):+8.2f}  ->  {len(nf):3d}/"
                  f"{100 * nw / max(len(nf), 1):5.1f}% {sum(r['pnl'] for r in n):+8.2f}")

    # no lookahead: play() on the full frame must equal play() on the prefix
    print("\n## NO-LOOKAHEAD (prefix invariance, play())")
    bad = checked = 0
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = build(recs)
        for i in range(30, len(df), 5):
            sig = recs[i].get("signal")
            if not sig:
                continue
            ps = dict(bar_idx=i, direction=str(sig["direction"]).upper(),
                      entry_price=float(sig["entry"]), stop_loss=float(sig["sl"]),
                      take_profit=float(sig["tp"]),
                      execution_type=sig.get("exec_kind", "LIMIT"),
                      setup_path=str(sig.get("path", "")),
                          trader_read=(sig.get("trade") or {}).get("trader_read"))
            full = play(dict(ps), df, i)
            pref = df.iloc[:i + 1].reset_index(drop=True)
            pre = play(dict(ps), pref, len(pref) - 1)
            checked += 1
            key = lambda t: None if t is None else (
                round(float(t["entry_price"]), 2), round(float(t["stop_loss"]), 2),
                round(float(t["take_profit"]), 2), t.get("path_play"),
                t.get("noise_relocate"))
            if key(full) != key(pre):
                bad += 1
                if bad <= 5:
                    print(f"   LEAK {day} bar {i}: full={key(full)} prefix={key(pre)}")
    print(f"   {checked - bad}/{checked} identical  ({'PASS' if bad == 0 else 'FAIL'})")

    print("\n## PER PATH (base / reloc / full)")
    for p in sorted(by_path):
        for k in ("base", "reloc", "full"):
            rows = by_path[p][k]
            fills = [r for r in rows if r["out"] in ("TP", "SL")]
            wins = [r for r in fills if r["out"] == "TP"]
            print(f"   {p:22s} {k:5s} n {len(rows):3d} fills {len(fills):3d} "
                  f"WR {100 * len(wins) / max(len(fills), 1):5.1f}% "
                  f"pnl {sum(r['pnl'] for r in rows):+8.2f}")
        print()


if __name__ == "__main__":
    main()
