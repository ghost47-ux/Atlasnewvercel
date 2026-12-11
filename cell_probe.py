"""
cell_probe.py — the evidence table for signature-gated conversions.

For every signal the engine emits on the journal tapes, replay the REAL
post-selection chain twice (without / with the play layer) and record, per
decision:

  * the decision-time signature the taxonomy classifies on (path, family,
    stage, texture, quote distance x, risk, fill probability, sweep flags);
  * the honest outcome of the chain without the plays and with them;
  * which play/relocation note fired.

Output: per-cell (path, family, stage) delta, and per-signal list, so a
conversion can be gated to exactly the cells it improves and left out of the
cells it damages.  Read-only: it never writes to the repo, it only prints.

Usage:
    python cell_probe.py                 # cells + changed signals
    python cell_probe.py --cell AV_SWEEP --fam SWEEP_CONTINUATION
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import play_probe as P
from fast_parity import simulate


def signature(df, i, trade):
    """Everything the taxonomy keys on, all computed causally at the bar."""
    from trading_engine.scenario import read as scread
    from trading_engine.micro_structure import continuation_stage, vol_texture
    from trading_engine.entry_intel import fill_probability
    from trading_engine.path_plays import noise_envelope

    d = str(trade.get("direction", "")).upper()
    s = 1 if d == "LONG" else -1
    a = float(df["atr"].iloc[i]) or 1.0
    close = float(df["close"].iloc[i])
    e = float(trade["entry_price"])
    sl = float(trade["stop_loss"])
    tp = float(trade["take_profit"])
    sc = scread(df, i, d)
    tex = vol_texture(df, i)
    return dict(
        direction=d,
        path=str(trade.get("setup_path", "")),
        fam=str(sc.get("family", "")),
        stage=continuation_stage(df, i, d),
        tex=tex["kind"],
        two_sided=bool(tex["two_sided"]),
        x=(close - e) * s / a,
        risk=abs(e - sl) / a,
        rr=abs(tp - e) / max(abs(e - sl), 1e-9),
        fp=fill_probability(df, i, d, e),
        sweep_against=bool(sc.get("sweep_against")),
        sweep_for=bool(sc.get("sweep_for")),
        imp=float(sc.get("impulse_continuation", 0.0) or 0.0),
        env=noise_envelope(df, i, d) / a,
        exec_kind=str(trade.get("execution_type", "")),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="*", default=list(P.FINAL_DIRS))
    ap.add_argument("--cell", default=None, help="path filter")
    ap.add_argument("--fam", default=None, help="family filter")
    ap.add_argument("--stage", default=None, help="stage filter")
    ap.add_argument("--rows", action="store_true", help="print every matching row")
    args = ap.parse_args()

    recs_by_day = P.load(args.dirs)
    rows = []
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = P.build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            path = str(sig.get("path", ""))
            if args.cell and path != args.cell:
                continue
            d = str(sig["direction"]).upper()
            ps = dict(bar_idx=i, direction=d, entry_price=float(sig["entry"]),
                      stop_loss=float(sig["sl"]), take_profit=float(sig["tp"]),
                      execution_type=sig.get("exec_kind", "LIMIT"),
                      setup_path=path)
            t0 = P.post_chain(dict(ps), df, i, False)
            t1 = P.post_chain(dict(ps), df, i, True)
            if t0 is None and t1 is None:
                continue
            s0 = simulate(i, t0["direction"], float(t0["entry_price"]),
                          float(t0["stop_loss"]), float(t0["take_profit"]),
                          H, L, C, P.LEDGER) if t0 is not None else dict(outcome=None, pnl=0.0)
            s1 = simulate(i, t1["direction"], float(t1["entry_price"]),
                          float(t1["stop_loss"]), float(t1["take_profit"]),
                          H, L, C, P.LEDGER) if t1 is not None else dict(outcome=None, pnl=0.0)
            sg = signature(df, i, t0 if t0 is not None else t1)
            changed = (t0 is None) != (t1 is None)
            if t0 is not None and t1 is not None:
                changed = (round(float(t0["entry_price"]), 2) != round(float(t1["entry_price"]), 2)
                           or round(float(t0["stop_loss"]), 2) != round(float(t1["stop_loss"]), 2))
            note = ""
            if t1 is not None:
                note = str(t1.get("path_play") or t1.get("noise_relocate") or "")
            rows.append(dict(t=r["t"][:16], **sg,
                             out0=s0["outcome"], pnl0=s0["pnl"],
                             out1=s1["outcome"], pnl1=s1["pnl"],
                             changed=changed, note=note))
            if args.fam and sg["fam"] != args.fam:
                continue
            if args.stage and sg["stage"] != args.stage:
                continue

    # ── per-cell table ────────────────────────────────────────────────────
    cells = defaultdict(list)
    for r in rows:
        cells[(r["path"], r["fam"], r["stage"])].append(r)
    print(f"signals: {len(rows)}  cells: {len(cells)}")
    print(f"{'path':20s} {'family':20s} {'stage':20s} {'n':>3s} {'chg':>4s} "
          f"{'pnl0':>9s} {'pnl1':>9s} {'delta':>8s}")
    order = sorted(cells, key=lambda k: sum(r["pnl1"] - r["pnl0"] for r in cells[k]))
    for key in order:
        cs = cells[key]
        chg = sum(1 for r in cs if r["changed"])
        p0 = sum(r["pnl0"] for r in cs)
        p1 = sum(r["pnl1"] for r in cs)
        if chg == 0 and p0 == 0 and p1 == 0:
            continue
        print(f"{key[0][:20]:20s} {key[1][:20]:20s} {key[2][:20]:20s} "
              f"{len(cs):3d} {chg:4d} {p0:+9.2f} {p1:+9.2f} {p1 - p0:+8.2f}")

    if args.rows:
        print("\n## ROWS")
        for r in sorted(rows, key=lambda r: r["t"]):
            print(f"   {r['t']} {r['path'][:18]:18s} {r['fam'][:20]:20s} "
                  f"{r['stage'][:20]:20s} d={r['direction'][:5]:5s} x={r['x']:+.2f} "
                  f"r={r['risk']:.2f} rr={r['rr']:.2f} fp={r['fp']:.2f} "
                  f"sw={int(r['sweep_for'])}{int(r['sweep_against'])} imp={r['imp']:.2f} "
                  f"env={r['env']:.2f} | {str(r['out0']):6s}({r['pnl0']:+7.2f}) -> "
                  f"{str(r['out1']):6s}({r['pnl1']:+7.2f}) {r['note'][:60]}")

    print("\n## CHANGED SIGNALS (top by |delta|)")
    for r in sorted([r for r in rows if r["changed"]],
                    key=lambda r: -abs(r["pnl1"] - r["pnl0"]))[:60]:
        print(f"   {r['t']} {r['path'][:18]:18s} {r['fam'][:18]:18s} "
              f"{r['stage'][:18]:18s} x={r['x']:+.2f} r={r['risk']:.2f} "
              f"fp={r['fp']:.2f} | {str(r['out0']):6s}({r['pnl0']:+7.2f}) -> "
              f"{str(r['out1']):6s}({r['pnl1']:+7.2f}) {r['note'][:70]}")


if __name__ == "__main__":
    main()