"""
analyze_losses.py — read the OHLC of every losing trade and ask what a trader
would have done.

For each <dir>/*.journal.jsonl:
  - every bar with a `signal` is a candidate ticket; its `outcome` is the honest
    fill/exit from the parity simulator
  - losses (pnl < 0, i.e. SL / timeout / adverse) get a full forensic block:
      geometry, the market read at signal time, the regime/session/atr context,
      the exact forward OHLC bars until the exit, and the MFE/MAE in ATR

Writes  results/_loss_forensics/<label>.md  and prints a compact table.

Usage: python3 analyze_losses.py results/nov16_20 [results/... ]
       python3 analyze_losses.py results/nov16_20 --bars 12 --all
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

CACHE = {
    "recent": "cache/recent",
    "sept": "cache/sept",
    "unseen_oct": "cache/unseen_oct",
}


def load_15m(dirname: str):
    """Return {iso_time: (o,h,l,c)} for the day's 15m bars (cache dir inferred)."""
    # find the 15m csv in any cache dir
    cands = []
    for c in CACHE.values():
        cands += glob.glob(os.path.join(c, "*15m*.csv"))
    out = {}
    for p in cands:
        try:
            with open(p) as f:
                head = f.readline().lower()
                rows = f.readlines()
        except OSError:
            continue
        # detect time column
        for r in rows:
            parts = r.strip().split(",")
            if len(parts) < 5:
                continue
            try:
                t = parts[0]
                o, h, l, c = (float(x) for x in parts[1:5])
            except ValueError:
                continue
            out.setdefault(_norm(t), (o, h, l, c))
    return out


def _norm(t: str) -> str:
    t = t.strip().replace("/", "-")
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    return t


def bar_series(journal: str):
    bars = []
    for line in open(journal):
        d = json.loads(line)
        bars.append(d)
    return bars


def losses_from(dirname: str, want_all=False):
    recs = []
    for p in sorted(glob.glob(os.path.join(dirname, "*.journal.jsonl"))):
        day = os.path.basename(p).split(".")[0]
        bars = bar_series(p)
        for i, d in enumerate(bars):
            sig = d.get("signal")
            if not sig:
                continue
            pnl = sig.get("pnl")
            if pnl is None:
                continue
            is_loss = pnl < 0
            if not (is_loss or want_all):
                continue
            recs.append((day, i, d, sig, bars))
    return recs


def fwd_bars(bars, i, n):
    return bars[i + 1:i + 1 + n]


def fmt_ohlc(bars, start_i):
    out = []
    for j, b in enumerate(bars):
        out.append(
            f"    +{j:>2d} {b.get('t','?'):<20s} "
            f"O{b.get('o'):>8.2f} H{b.get('h'):>8.2f} L{b.get('l'):>8.2f} "
            f"C{b.get('c'):>8.2f}"
        )
    return "\n".join(out)


def atr_at(d):
    return d.get("atr") or 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--bars", type=int, default=10)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default="results/_loss_forensics")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    grand = Counter()

    for dirname in args.dirs:
        label = os.path.basename(dirname.rstrip("/"))
        recs = losses_from(dirname, want_all=args.all)
        if not recs:
            print(f"{dirname}: no matching trades")
            continue
        lines = [f"# Loss forensics — {dirname}", "",
                 f"trades: {len(recs)}", ""]
        bypath = Counter()
        bydir = Counter()
        bysession = Counter()
        for day, i, d, sig, bars in recs:
            pnl = sig.get("pnl") or 0.0
            path = sig.get("path") or "?"
            scen = sig.get("scenario") or "?"
            direction = sig.get("direction") or "?"
            out = sig.get("outcome") or {}
            if not isinstance(out, dict):
                out = {"outcome": str(out)}
            atr = atr_at(d)
            bypath[path] += 1
            bydir[direction] += 1
            bysession[d.get("session")] += 1
            grand[(label, path)] += 1
            header = (f"## {day} {sig.get('bar_time')}  [{path}] "
                      f"{direction}  pnl {pnl:+.2f}  ({out.get('outcome')})")
            lines.append(header)
            lines.append(
                f"- regime={d.get('regime')} sub={d.get('sub')} "
                f"score={d.get('regime_score')} session={d.get('session')} "
                f"atr={atr:.2f} dir_bias={d.get('dir_bias')} "
                f"mkt_mode={d.get('mkt_mode')} htf_median={d.get('htf_median')}"
            )
            lines.append(
                f"- entry={sig.get('entry')} sl={sig.get('sl')} tp={sig.get('tp')} "
                f"score={sig.get('score')} struct_rr={sig.get('structural_rr')} "
                f"tier={sig.get('tier')} exec={sig.get('exec_kind')}"
            )
            lines.append(
                f"- fill={out.get('fill_price')} exit={out.get('exit_price')} "
                f"bars_held={out.get('bars_held')} mfe={out.get('mfe')} "
                f"mae={out.get('mae')} r={sig.get('r_multiple')}"
            )
            lines.append(f"- narrative: {sig.get('narrative')}")
            if sig.get("enh_note"):
                lines.append(f"- enh: {sig.get('enh_note')}")
            if sig.get("reason"):
                lines.append(f"- reason: {sig.get('reason')}")
            rd = sig.get("read")
            if isinstance(rd, dict):
                rdir = rd.get(direction) or rd.get("long") or rd.get("short")
                if isinstance(rdir, dict):
                    keep = {k: v for k, v in rdir.items()
                            if k in ("verdict", "reason", "note", "score",
                                     "bias", "state", "stance", "summary")}
                    lines.append(f"- read[{direction}]: {json.dumps(keep, default=str)}")
            lines.append("- signal-bar OHLC + forward path:")
            lines.append(fmt_ohlc([d] + fwd_bars(bars, i, args.bars), 0))
            lines.append("")
        lines.append("### path census")
        for k, v in bypath.most_common():
            lines.append(f"- {k}: {v}")
        lines.append(f"### dir census: {dict(bydir)}")
        lines.append(f"### session census: {dict(bysession)}")
        path_out = os.path.join(args.out, f"{label}.md")
        with open(path_out, "w") as f:
            f.write("\n".join(lines))
        print(f"wrote {path_out}  ({len(recs)} trades)")
        print(f"  paths: {dict(bypath)}")
        print(f"  dirs:  {dict(bydir)}")
        print(f"  sess:  {dict(bysession)}")


if __name__ == "__main__":
    main()
