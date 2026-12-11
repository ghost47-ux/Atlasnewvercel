"""pa_report.py — one Markdown performance report from engine journals.

Nothing here decides anything: it reads the day summaries and per-bar journals
written by `fast_parity.py` and turns them into ONE file a human can read --
aggregate metrics per period, every day broken out, per path, per direction,
per execution kind, the miss census, and (when two labels are given) what the
change actually did to each trade that differs between them.

  python3 pa_report.py --base results/pa_bt_base --new results/pa_bt_new \
                       --out PERFORMANCE_REPORT.md
  python3 pa_report.py --new results/pa_bt_new --out PERFORMANCE_REPORT.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
from collections import Counter, defaultdict

PERIODS = (("November week", "2026-11-16", "2026-11-20"),
           ("October period", "2026-10-12", "2026-10-14"),
           ("September period", "2026-09-08", "2026-09-10"))

FIELDS = ("signals", "filled", "missed", "wins", "losses")


def load(dirs):
    days = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.summary.json"))):
            s = json.load(open(f))
            days[s["day"]] = s
    return dict(sorted(days.items()))


def agg(days, lo=None, hi=None):
    sel = [d for k, d in days.items() if (lo is None or lo <= k <= hi)]
    m = dict.fromkeys(FIELDS, 0)
    pnl = 0.0
    rs = []
    reasons = Counter()
    peaks, dd = 0.0, 0.0
    for d in sel:
        x = d["metrics"]
        for k in FIELDS:
            m[k] += x.get(k, 0) or 0
        pnl += x.get("pnl", 0.0) or 0.0
        for r, n in (x.get("missed_reasons") or {}).items():
            reasons[r] += n
        for s in d.get("signals") or []:
            if s.get("outcome") in ("TP", "SL", "EOD"):
                rs.append(s.get("r_multiple") or 0.0)
        peaks = max(peaks, pnl)
        dd = max(dd, peaks - pnl)
    res = m["wins"] + m["losses"]
    gross_w = sum((s.get("pnl") or 0.0) for d in sel
                  for s in (d.get("signals") or []) if (s.get("pnl") or 0) > 0)
    gross_l = -sum((s.get("pnl") or 0.0) for d in sel
                   for s in (d.get("signals") or []) if (s.get("pnl") or 0) < 0)
    return dict(days=len(sel), **{k: m[k] for k in FIELDS},
                wr=(100.0 * m["wins"] / res) if res else 0.0,
                pnl=pnl, ev=(pnl / m["filled"]) if m["filled"] else 0.0,
                pf=(gross_w / gross_l) if gross_l > 0 else None,
                dd=dd, avg_r=(sum(rs) / len(rs)) if rs else 0.0,
                reasons=dict(reasons))


def fmt_pf(pf):
    return "—" if pf is None else f"{pf:.2f}"


def row(label, a):
    return (f"| {label} | {a['days']} | {a['signals']} | {a['filled']} | "
            f"{a['wins']} | {a['losses']} | {a['missed']} | {a['wr']:.1f}% | "
            f"{a['pnl']:+.2f} | {a['ev']:+.2f} | {fmt_pf(a['pf'])} | "
            f"{a['dd']:.2f} | {a['avg_r']:+.2f} |")


HEAD = ("| tape | days | signals | fills | TP | SL | missed | WR | "
        "PnL | EV/trade | PF | max DD | avg R |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def by_key(days, key, lo=None, hi=None):
    out = defaultdict(lambda: {"signals": 0, "filled": 0, "wins": 0,
                               "losses": 0, "missed": 0, "pnl": 0.0})
    for k, d in days.items():
        if lo is not None and not (lo <= k <= hi):
            continue
        for name, v in (d.get(key) or {}).items():
            o = out[name]
            for f in ("signals", "filled", "wins", "losses", "missed"):
                o[f] += v.get(f, 0) or 0
            o["pnl"] += v.get("pnl", 0.0) or 0.0
    return out


def changes(base_days, new_days):
    """Every signal whose order geometry differs between the two runs."""
    out = []
    for day, b in base_days.items():
        n = new_days.get(day)
        if not n:
            continue
        nb = {s["bar_time"]: s for s in (n.get("signals") or [])}
        for s in (b.get("signals") or []):
            t = nb.get(s["bar_time"])
            if not t:
                continue
            geo_b = (round(float(s["entry"]), 2), round(float(s["sl"]), 2),
                     round(float(s["tp"]), 2))
            geo_n = (round(float(t["entry"]), 2), round(float(t["sl"]), 2),
                     round(float(t["tp"]), 2))
            if geo_b == geo_n:
                continue
            out.append(dict(t=s["bar_time"], path=s.get("path"),
                            dir=s.get("direction"), geo_b=geo_b, geo_n=geo_n,
                            o_b=s.get("outcome"), o_n=t.get("outcome"),
                            p_b=s.get("pnl") or 0.0, p_n=t.get("pnl") or 0.0,
                            note=str(t.get("trade", {}).get("path_play")
                                     or "")[:110]))
    return sorted(out, key=lambda r: r["t"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None)
    ap.add_argument("--new", nargs="+", required=True)
    ap.add_argument("--base-label", default="before (plan geometry)")
    ap.add_argument("--new-label", default="after (shipped)")
    ap.add_argument("--title", default="Live-engine performance")
    ap.add_argument("--note", default=None)
    ap.add_argument("--out", default="PERFORMANCE_REPORT.md")
    args = ap.parse_args()

    new_days = load(args.new)
    base_days = load([args.base]) if args.base else {}
    if not new_days:
        raise SystemExit("no summaries found in " + " ".join(args.new))

    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    L = []
    L.append(f"# {args.title}\n")
    L.append(f"Generated from the live engine's own journals "
             f"(`fast_parity.py`, the live-shaped parity harness: the same "
             f"`live_context` builder, one decision per closed 15M bar, MARKET "
             f"at the signal bar's close, LIMIT/STOP only when a later bar "
             f"trades the level, TP-before-fill = MISSED, SL beats TP inside a "
             f"bar, TP never on the fill bar, 8-bar ledger).\n")
    L.append(f"- code under test: `{head}` (local, not pushed)")
    if args.note:
        L.append(f"- {args.note}")
    L.append(f"- days: {', '.join(new_days)}")
    L.append("")

    L.append("## Aggregate\n")
    L.append(HEAD)
    for name, lo, hi in PERIODS:
        if base_days:
            L.append(row(f"{name} — {args.base_label}",
                         agg(base_days, lo, hi)))
        L.append(row(f"{name} — {args.new_label}", agg(new_days, lo, hi)))
    if base_days:
        L.append(row("**all days** — " + args.base_label, agg(base_days)))
    L.append(row("**all days** — " + args.new_label, agg(new_days)))
    L.append("")

    day_lo = min(new_days)
    day_hi = max(new_days)
    if base_days:
        day_lo = min([day_lo] + list(base_days))
        day_hi = max([day_hi] + list(base_days))
    a_b, a_n = (agg(base_days, day_lo, day_hi) if base_days else None), \
        agg(new_days, day_lo, day_hi)
    L.append(f"`WR` counts resolved fills only (TP + SL); `missed` = theses "
             f"the tape never filled. `avg R` is the mean realised R multiple "
             f"of resolved fills. `EV/trade` is PnL per fill.\n")
    if a_b:
        L.append(f"Net change over the same days: **{a_n['pnl'] - a_b['pnl']:+.2f}** "
                 f"({a_b['pnl']:+.2f} → {a_n['pnl']:+.2f}), fills "
                 f"{a_b['filled']} → {a_n['filled']}, TP {a_b['wins']} → "
                 f"{a_n['wins']}, missed {a_b['missed']} → {a_n['missed']}.\n")

    L.append("## Every day\n")
    cols = ["day", "signals", "fills", "TP", "SL", "EOD", "missed", "WR",
            "PnL", "avg R"]
    L.append("| " + " | ".join(cols) + " |")
    L.append("|" + "---|" * len(cols))
    for day in sorted(set(new_days) | set(base_days)):
        for days, tag in ((base_days, "before"), (new_days, "after")):
            d = days.get(day)
            if not d:
                continue
            m = d["metrics"]
            rs = [s.get("r_multiple") or 0.0 for s in (d.get("signals") or [])
                  if s.get("outcome") in ("TP", "SL", "EOD")]
            L.append(f"| {day} ({tag}) | {m.get('signals', 0)} | "
                     f"{m.get('filled', 0)} | {m.get('wins', 0)} | "
                     f"{m.get('losses', 0)} | "
                     f"{sum(1 for s in (d.get('signals') or []) if s.get('outcome') == 'EOD')} | "
                     f"{m.get('missed', 0)} | {(m.get('wr') or 0):.1f}% | "
                     f"{(m.get('pnl') or 0):+.2f} | "
                     f"{(sum(rs) / len(rs) if rs else 0):+.2f} |")
    L.append("")

    if base_days:
        L.append("## Day-by-day change\n")
        L.append("| day | before PnL | after PnL | delta | before fills/TP | "
                 "after fills/TP |")
        L.append("|---|---|---|---|---|---|")
        tot = 0.0
        for day in sorted(set(new_days) & set(base_days)):
            b, n = base_days[day]["metrics"], new_days[day]["metrics"]
            d = (n.get("pnl") or 0) - (b.get("pnl") or 0)
            tot += d
            L.append(f"| {day} | {(b.get('pnl') or 0):+.2f} | "
                     f"{(n.get('pnl') or 0):+.2f} | {d:+.2f} | "
                     f"{b.get('filled', 0)}/{b.get('wins', 0)} | "
                     f"{n.get('filled', 0)}/{n.get('wins', 0)} |")
        L.append(f"| **total** |  |  | **{tot:+.2f}** |  |  |\n")

    L.append("## Per path (all days, after)\n")
    L.append("| path | signals | fills | TP | SL | WR | PnL |")
    L.append("|---|---|---|---|---|---|---|")
    bp = by_key(new_days, "by_path")
    for name, o in sorted(bp.items(), key=lambda kv: kv[1]["pnl"], reverse=True):
        res = o["wins"] + o["losses"]
        L.append(f"| {name} | {o['signals']} | {o['filled']} | {o['wins']} | "
                 f"{o['losses']} | "
                 f"{(100.0 * o['wins'] / res) if res else 0:.1f}% | "
                 f"{o['pnl']:+.2f} |")
    L.append("")

    for key, title in (("by_direction", "Direction"),
                       ("by_exec_kind", "Execution kind")):
        L.append(f"## {title} (all days, after)\n")
        L.append("| bucket | signals | fills | TP | SL | WR | PnL |")
        L.append("|---|---|---|---|---|---|---|")
        for name, o in sorted(by_key(new_days, key).items()):
            res = o["wins"] + o["losses"]
            L.append(f"| {name} | {o['signals']} | {o['filled']} | {o['wins']} "
                     f"| {o['losses']} | "
                     f"{(100.0 * o['wins'] / res) if res else 0:.1f}% | "
                     f"{o['pnl']:+.2f} |")
        L.append("")

    L.append("## Missed theses (all days, after)\n")
    reasons = Counter()
    for d in new_days.values():
        for r, n in (d["metrics"].get("missed_reasons") or {}).items():
            reasons[r] += n
    if reasons:
        L.append("| reason | count |")
        L.append("|---|---|")
        for r, n in reasons.most_common():
            L.append(f"| {r} | {n} |")
    else:
        L.append("none")
    L.append("")

    if base_days:
        ch = changes(base_days, new_days)
        L.append("## What the change did, trade by trade\n")
        L.append(f"{len(ch)} signals have different order geometry between the "
                 f"two runs.\n")
        if ch:
            L.append("| bar | path | dir | entry | stop | target | before | "
                     "after | PnL before → after |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for r in ch:
                L.append(f"| {r['t'][:16]} | {r['path']} | {r['dir']} | "
                         f"{r['geo_b'][0]:.2f} → {r['geo_n'][0]:.2f} | "
                         f"{r['geo_b'][1]:.2f} → {r['geo_n'][1]:.2f} | "
                         f"{r['geo_b'][2]:.2f} → {r['geo_n'][2]:.2f} | "
                         f"{r['o_b']} | {r['o_n']} | "
                         f"{r['p_b']:+.2f} → {r['p_n']:+.2f} |")
            L.append("")

    L.append("## How to reproduce\n")
    L.append("```bash")
    L.append("# the two conditions, same days, same tapes")
    L.append("ATLAS_PA_INVALIDATION=0 python3 fast_parity.py --start 2026-11-16 "
             "--end 2026-11-20 --data-dir cache/recent --workers 2 "
             "--label pa_bt_base")
    L.append("python3 fast_parity.py --start 2026-11-16 --end 2026-11-20 "
             "--data-dir cache/recent --workers 2 --label pa_bt_new")
    L.append("# october / september tapes")
    L.append("python3 fast_parity.py --start 2026-10-12 --end 2026-10-14 "
             "--data-dir cache/unseen_oct --label pa_bt_new")
    L.append("python3 fast_parity.py --start 2026-09-08 --end 2026-09-10 "
             "--data-dir cache/sept --label pa_bt_new")
    L.append("# this report")
    L.append("python3 pa_report.py --base results/pa_bt_base --new "
             "results/pa_bt_new --out PERFORMANCE_REPORT.md")
    L.append("```")

    open(args.out, "w").write("\n".join(L) + "\n")
    print(f"wrote {args.out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
