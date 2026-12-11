
"""Render the two-week probe as a self-contained trader report."""
from __future__ import annotations

import html
import json
from pathlib import Path

D = json.loads(Path("probe_out/corrected_metrics.json").read_text(encoding="utf-8"))
ROWS = D["rows"]


def room_of(r):
    v = r.get("room_r_final")
    return r.get("room_r") if v is None else v


LOW_W = [r for r in ROWS if r["pnl"] > 0 and (room_of(r) or 9) < 0.5]
LOW_L = [r for r in ROWS if r["pnl"] < 0 and (room_of(r) or 9) < 0.5]
LOW_W_PNL = sum(r["pnl"] for r in LOW_W)
LOW_L_PNL = sum(r["pnl"] for r in LOW_L)
EQ = D["equity"]
BY = D["by_path"]
WIN = D["by_window"]
M = D["metrics"]


def esc(s):
    return html.escape(str(s if s is not None else ""))


def svg_open(w, h):
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
            'role="img" xmlns="http://www.w3.org/2000/svg">')


def line_chart(rows, title, color):
    w, h = 680, 220
    ml, mr, mt, mb = 46, 20, 26, 30
    pts = [(r["time"][:16], r["cum"], r["pnl"], r["path"]) for r in rows]
    if not pts:
        return ""
    ys = [0.0] + [p[1] for p in pts]
    lo, hi = min(ys), max(ys)
    pad = max(8.0, (hi - lo) * 0.15)
    lo, hi = lo - pad, hi + pad
    x0, x1 = ml, w - mr
    y0, y1 = h - mb, mt

    def sx(i):
        return x0 + (x1 - x0) * (i / max(1, len(pts) - 1))

    def sy(v):
        return y0 - (y0 - y1) * ((v - lo) / (hi - lo))

    out = [svg_open(w, h)]
    # grid
    for frac in (0.0, 0.5, 1.0):
        v = lo + (hi - lo) * frac
        y = sy(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                   'stroke="var(--border)" stroke-width="1" opacity=".65"/>')
        out.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" '
                   'font-size="10" fill="var(--muted-foreground)">'
                   f'{v:+.0f}</text>')
    zero = sy(0)
    out.append(f'<line x1="{x0}" y1="{zero:.1f}" x2="{x1}" y2="{zero:.1f}" '
               'stroke="var(--muted-foreground)" stroke-width="1" opacity=".5"/>')
    # area
    area = [f"M {sx(0):.1f} {zero:.1f}"]
    for i, p in enumerate(pts):
        area.append(f"L {sx(i):.1f} {sy(p[1]):.1f}")
    area.append(f"L {sx(len(pts)-1):.1f} {zero:.1f} Z")
    out.append(f'<path d="{" ".join(area)}" fill="{color}" opacity=".10"/>')
    # line
    d = " ".join(("M" if i == 0 else "L") + f" {sx(i):.1f} {sy(p[1]):.1f}"
                 for i, p in enumerate(pts))
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2" '
               'stroke-linejoin="round"/>')
    for i, p in enumerate(pts):
        out.append(f'<circle cx="{sx(i):.1f}" cy="{sy(p[1]):.1f}" r="3.2" '
                   f'fill="{color}"><title>{esc(p[0])}  {p[2]:+.2f}  '
                   f'cum {p[1]:+.2f}  {esc(p[3])}</title></circle>')
    out.append(f'<text x="{x0}" y="{h-8}" font-size="10" '
               'fill="var(--muted-foreground)">' + esc(pts[0][0][:10]) + '</text>')
    out.append(f'<text x="{x1}" y="{h-8}" text-anchor="end" font-size="10" '
               'fill="var(--muted-foreground)">' + esc(pts[-1][0][:10]) + '</text>')
    out.append(f'<text x="{x1}" y="{mt-8}" text-anchor="end" font-size="11" '
               f'fill="{color}" font-weight="600">{pts[-1][1]:+.2f}</text>')
    out.append('</svg>')
    return "".join(out)


def bar_chart():
    items = sorted(BY.items(), key=lambda kv: kv[1]["pnl"])
    w = 680
    row = 27
    top = 18
    h = top + row * len(items) + 18
    label_w = 154
    x0, x1 = label_w, w - 18
    vmax = max(1.0, max(abs(v["pnl"]) for _, v in items))
    zero = x0 + (x1 - x0) * (vmax / (2 * vmax))
    out = [svg_open(w, h)]
    out.append(f'<line x1="{zero:.1f}" y1="{top-6}" x2="{zero:.1f}" '
               f'y2="{h-18}" stroke="var(--muted-foreground)" opacity=".45"/>')
    for k, (name, v) in enumerate(items):
        y = top + k * row
        pnl = v["pnl"]
        length = (x1 - x0) * abs(pnl) / (2 * vmax)
        if pnl >= 0:
            bx, bw = zero, length
        else:
            bx, bw = zero - length, length
        col = "var(--good)" if pnl >= 0 else "var(--bad)"
        out.append(f'<text x="{label_w-10}" y="{y+14}" text-anchor="end" '
                   f'font-size="11" fill="var(--foreground)">{esc(name)}</text>')
        out.append(f'<rect x="{bx:.1f}" y="{y+4}" width="{max(1,bw):.1f}" '
                   f'height="14" rx="3" fill="{col}" opacity=".82"/>')
        tx = bx + bw + 6 if pnl >= 0 else bx - 6
        anchor = "start" if pnl >= 0 else "end"
        out.append(f'<text x="{tx:.1f}" y="{y+15}" text-anchor="{anchor}" '
                   f'font-size="10" fill="var(--muted-foreground)">'
                   f'{pnl:+.1f}  ({v["filled"]}f {v["wr"]:.0f}%)</text>')
    out.append('</svg>')
    return "".join(out)


def scatter():
    w, h = 680, 300
    ml, mr, mt, mb = 48, 22, 24, 40
    x0, x1 = ml, w - mr
    y0, y1 = h - mb, mt
    xmax = 3.5
    ys = [-1.2, 3.5]

    def sx(v):
        return x0 + (x1 - x0) * min(max(v, 0), xmax) / xmax

    def sy(v):
        v = min(max(v, ys[0]), ys[1])
        return y0 - (y0 - y1) * ((v - ys[0]) / (ys[1] - ys[0]))

    out = [svg_open(w, h)]
    for v in (0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        x = sx(v)
        out.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y1}" '
                   'stroke="var(--border)" opacity=".55"/>')
        out.append(f'<text x="{x:.1f}" y="{h-18}" text-anchor="middle" '
                   'font-size="10" fill="var(--muted-foreground)">'
                   f'{v:.1f}</text>')
    for v in (-1, 0, 1, 2, 3):
        y = sy(v)
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                   'stroke="var(--border)" opacity=".55"/>')
        out.append(f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" '
                   'font-size="10" fill="var(--muted-foreground)">'
                   f'{v:+d}R</text>')
    out.append(f'<line x1="{x0}" y1="{sy(0):.1f}" x2="{x1}" y2="{sy(0):.1f}" '
               'stroke="var(--muted-foreground)" opacity=".5"/>')
    for r in ROWS:
        rr = r.get("r")
        if rr is None:
            rr = 0.0
        room = room_of(r)
        if room is None:
            room = 0.0
        x, y = sx(float(room)), sy(float(rr))
        oc = r["outcome"]
        if oc == "MISSED":
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="none" '
                       'stroke="var(--muted-foreground)" stroke-width="1.6"/>')
        else:
            col = ("var(--good)" if r["pnl"] > 0 else
                   "var(--bad)" if r["pnl"] < 0 else "var(--warn)")
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="{col}" '
                       f'opacity=".85"><title>{esc(r["time"][:16])} '
                       f'{esc(r["path"])} {r["pnl"]:+.2f}  room {room:.3f}</title>'
                       '</circle>')
    out.append(f'<text x="{x0}" y="{h-2}" font-size="10" '
               'fill="var(--muted-foreground)">room to first opposing level (R)</text>')
    out.append('</svg>')
    return "".join(out)


def table(rows, cols):
    out = ['<div class="tw"><table><thead><tr>']
    for c, _ in cols:
        out.append(f"<th>{esc(c)}</th>")
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>")
        for _, fn in cols:
            out.append(f"<td>{fn(r)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


losses = [r for r in ROWS if r["outcome"] == "SL"]
misses = [r for r in ROWS if r["outcome"] == "MISSED"]
losses.sort(key=lambda r: r["time"])
misses.sort(key=lambda r: r["time"])


def pnl_cell(r):
    cls = "good" if r["pnl"] > 0 else "bad" if r["pnl"] < 0 else "muted"
    return f'<span class="{cls}">{r["pnl"]:+.2f}</span>'


def room_cell(r):
    v = room_of(r)
    if v is None:
        return '<span class="muted">—</span>'
    cls = "warn" if v < 0.5 else "muted"
    return f'<span class="{cls}">{v:.3f}</span>'


loss_table = table(losses, [
    ("time", lambda r: esc(r["time"][:16])),
    ("path", lambda r: esc(r["path"])),
    ("order", lambda r: esc(r["order"])),
    ("entry / stop / TP", lambda r: f'{r["entry"]:.2f} / {r["stop"]:.2f} / {r["tp"]:.2f}'),
    ("room", room_cell),
    ("result", pnl_cell),
])

miss_table = table(misses, [
    ("time", lambda r: esc(r["time"][:16])),
    ("path", lambda r: esc(r["path"])),
    ("order", lambda r: esc(r["order"])),
    ("entry", lambda r: f'{r["entry"]:.2f}'),
    ("why", lambda r: esc(r["reason"].replace("_", " ").title())),
    ("room", room_cell),
])

nov_rows = [r for r in EQ if r["time"].startswith("2026-11")]
sep_rows = [r for r in EQ if r["time"].startswith("2026-09")]

body = f"""
<div class="wrap">
  <header class="hero">
    <div class="eyebrow">AtlasSignals · XAU/USD · 15M decisions</div>
    <h1>Two weeks, read like a trader</h1>
    <p class="lede">Production <code>prepare_live_context</code> + <code>select_daily_trade</code>,
    every second closed 15M bar, filled with the engine's own order type. The old
    probe inferred MARKET from distance to the close and made eight resting limits
    fill at the wrong price. This is the corrected tape.</p>
    <div class="chips">
      <span>27 signals</span><span>18 fills</span><span>9 never filled</span>
      <span>10 trading days</span><span>one position at a time</span>
    </div>
  </header>

  <section class="kpis">
    <div class="kpi"><div class="lab">Net, price points</div><div class="val good">+238.96</div><div class="sub">old model +233.95</div></div>
    <div class="kpi"><div class="lab">Win rate, filled</div><div class="val">72.2%</div><div class="sub">13W / 5L</div></div>
    <div class="kpi"><div class="lab">Profit factor</div><div class="val">6.62</div><div class="sub">gross 281.47 / 42.51</div></div>
    <div class="kpi"><div class="lab">Max drawdown</div><div class="val warn">17.87</div><div class="sub">both tapes, price points</div></div>
  </section>

  <section>
    <h2>Equity, tape by tape</h2>
    <p class="note">Separate curves, not one concatenated line: the two windows are
    five weeks apart and joining them would invent a path that never traded.</p>
    <div class="grid2">
      <div class="panel"><div class="ptitle">Last week of November <span class="muted">+133.37 · 10 fills · 70%</span></div>{line_chart(nov_rows, "November", "var(--chart-1)")}</div>
      <div class="panel"><div class="ptitle">Last week of September <span class="muted">+105.59 · 8 fills · 75%</span></div>{line_chart(sep_rows, "September", "var(--chart-2)")}</div>
    </div>
  </section>

  <section>
    <h2>Where the edge actually came from</h2>
    <div class="panel">{bar_chart()}</div>
    <p class="note"><b>STAIRCASE_REJOIN</b> and <b>BOUNCE_JOIN</b> carried the sample:
    81.05 and 104.77 on 9 fills. <b>CONTINUATION_ANCHOR</b> was the weak path:
    8 signals, only 5 filled, 60% and +24.96, with both losses shorting into a
    level 0.2–0.4R away. That is a quote-quality problem, not a direction problem.</p>
  </section>

  <section>
    <h2>Room to the first level is not a veto</h2>
    <div class="panel">{scatter()}</div>
    <p class="note">{len(LOW_W)} winners made <b>+{LOW_W_PNL:.2f}</b> with less than 0.5R of room
    to the first opposing level. The {len(LOW_L)} low-room losses gave back <b>{-LOW_L_PNL:.2f}</b>.
    A blanket <code>room_r &lt; 0.5</code> gate would have destroyed the edge.
    What a trader can say is narrower: a <em>continuation short</em> whose target
    sits through nearby support is a break-or-fail bet, and the engine only warns
    (<code>target_through_obstacle</code>), it does not price the break.</p>
  </section>

  <section>
    <h2>The five losses</h2>
    {loss_table}
    <p class="note">All five were shorts. Three had the first opposing level
    just 0.2–0.4R away; 09-22 15:30 had a 1.57R obstacle and the original target
    sat beyond it (the TP-floor repair pulled the plan back to the level);
    11-16 22:30 used a 3.90 stop inside rollover noise. Both patterns are
    visible before entry in <code>first_obstacle</code> / <code>room_r</code>;
    neither is silently hidden by the engine.</p>
  </section>

  <section>
    <h2>The nine misses — all resting orders</h2>
    {miss_table}
    <p class="note">Five were <b>TP_CONSUMED</b>: price reached the target before
    the retrace limit was touched. That is not a bad direction call; it is a
    quote that asked for a pullback which never came. Three expired, one was
    never touched. Fixing this means re-pricing the quote or accepting the
    chase where it applies — a separate, measurable decision, not a silent fill.</p>
  </section>

  <section>
    <h2>What was repaired in this pass</h2>
    <div class="cards">
      <div class="card"><div class="ct">1 · Fill parity</div><p>The simulator now
      takes the engine's final <code>execution_type</code>. A deliberate LIMIT
      inside the $5 market band is no longer filled as a MARKET at the close.
      Four November and four September signals changed; two September “wins”
      became honest misses.</p></div>
      <div class="card"><div class="ct">2 · TP floor</div><p>A target is extended
      only when it is both below 1.5 ATR <em>and</em> below 1.2R. The old rule
      turned a 1.57R structural pool into a 6.56R measured move on 09-22 15:30.
      Every rewritten TP now also rewrites <code>tp_fill_wait</code>.</p></div>
      <div class="card"><div class="ct">3 · Reversal side</div><p>When
      <code>EXHAUSTION_REVERSAL</code> fades a spent leg, it copies the old
      trade. It now reprices <code>tp_fill_wait</code>, order fields and
      <code>trader_read</code> for the new side. 11-20 19:00 was a LONG carrying
      a SHORT target below its entry.</p></div>
      <div class="card"><div class="ct">4 · Final read</div><p>After every
      post-selection layer, the tape is re-read against the geometry that ships.
      <code>room_r</code>, <code>first_obstacle</code> and the analysis notes no
      longer describe the builder's order instead of the executed one.</p></div>
      <div class="card"><div class="ct">5 · Level conflict visibility</div><p>A
      target beyond the first level is now flagged whenever it happens, not only
      when less than 1R of room remains. The old code called a 1.5R target
      through a level “clean.” No veto was added; the read is honest.</p></div>
    </div>
  </section>

  <section>
    <h2>What I did not ship, and why</h2>
    <ul class="limits">
      <li><b>No room veto.</b> The sample says it would remove {LOW_W_PNL:.2f} of
      winners to save {-LOW_L_PNL:.2f} of losses. The next test needs a
      chronological holdout, not a threshold fitted to these ten days.</li>
      <li><b>No volume, order book, news or spread model.</b> The vendor feed is
      OHLC only. Inventing a volume proxy and calling it confirmation would be
      decoration, not edge.</li>
      <li><b>No partials, break-even or trailing.</b> The probe is a signal and
      fill audit, not a management study. Those need a separate simulation with
      the same bar path; changing them here would make the before/after
      incomparable.</li>
      <li><b>No “connect all 81 unused columns.”</b> The inventory records them.
      Wiring a column because it exists is how decorative features get added;
      each one needs a hypothesis and a measured ablation.</li>
    </ul>
  </section>

  <footer>
    <div>Sample: 10 sessions, 236 + 236 decisions, stride 2 (every second closed
    15M bar). Price-point PnL, one unit, no spread or commission. Not a full
    backtest and not a forward test.</div>
    <div class="muted">Artifacts: <code>probe_out/corrected_metrics.json</code> ·
    <code>ATLAS_FEATURE_INVENTORY.csv</code> ·
    <code>probe_out/*/sim_correction.json</code></div>
  </footer>
</div>
"""

css = """
:root { --good:#2f9e6d; --bad:#cf5b50; --warn:#c3922f; }
* { box-sizing: border-box; }
html, body { margin:0; background:transparent; color:var(--foreground);
  font-family:var(--font-sans, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif); }
.wrap { max-width: 760px; margin: 0 auto; padding: 4px 0 24px; }
.hero { padding: 10px 0 6px; }
.eyebrow { font-size: 11px; letter-spacing:.14em; text-transform:uppercase;
  color:var(--muted-foreground); font-weight:600; }
h1 { font-size: 30px; line-height:1.1; letter-spacing:-.02em; margin:8px 0 8px; }
.lede { font-size: 14px; line-height:1.55; color:var(--muted-foreground); max-width: 66ch; margin:0; }
code { font-family:var(--font-mono, ui-monospace, SFMono-Regular, Consolas, monospace);
  font-size:.9em; background:var(--code-background); color:var(--code-foreground);
  padding:1px 4px; border-radius:4px; }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:12px; }
.chips span { font-size:11px; color:var(--muted-foreground); border:1px solid var(--border);
  border-radius:999px; padding:3px 9px; }
section { margin-top: 26px; }
h2 { font-size: 17px; letter-spacing:-.01em; margin:0 0 8px; }
.note { font-size:12.5px; line-height:1.55; color:var(--muted-foreground); margin:8px 0 0; }
.kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-top:18px; }
.kpi { border:1px solid var(--border); border-radius:var(--radius,10px); padding:10px 11px;
  background:var(--card); }
.kpi .lab { font-size:10px; text-transform:uppercase; letter-spacing:.08em;
  color:var(--muted-foreground); }
.kpi .val { font-size:22px; font-weight:700; letter-spacing:-.03em; margin-top:3px; }
.kpi .sub { font-size:10.5px; color:var(--muted-foreground); margin-top:2px; }
.good { color:var(--good); } .bad { color:var(--bad); } .warn { color:var(--warn); }
.muted { color:var(--muted-foreground); }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
.panel { border:1px solid var(--border); border-radius:var(--radius,10px);
  background:var(--card); padding:8px 10px 2px; }
.ptitle { font-size:12px; font-weight:600; margin:2px 0 0; }
.ptitle .muted { font-weight:400; font-size:11px; }
.tw { overflow-x:auto; border:1px solid var(--border); border-radius:var(--radius,10px); }
table { width:100%; border-collapse:collapse; font-size:11.5px; }
th { text-align:left; font-weight:600; color:var(--muted-foreground); font-size:10px;
  text-transform:uppercase; letter-spacing:.06em; padding:7px 8px;
  border-bottom:1px solid var(--border); white-space:nowrap; }
td { padding:6px 8px; border-bottom:1px solid var(--border); white-space:nowrap; }
tr:last-child td { border-bottom:0; }
.cards { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.card { border:1px solid var(--border); border-radius:var(--radius,10px);
  background:var(--card); padding:10px 11px; }
.card .ct { font-size:12px; font-weight:700; margin-bottom:3px; }
.card p { font-size:11.5px; line-height:1.5; color:var(--muted-foreground); margin:0; }
.limits { margin:0; padding-left:18px; font-size:12.5px; line-height:1.6;
  color:var(--muted-foreground); }
.limits li { margin-bottom:7px; }
.limits b { color:var(--foreground); }
footer { margin-top:28px; padding-top:12px; border-top:1px solid var(--border);
  font-size:10.5px; line-height:1.55; color:var(--muted-foreground); }
footer code { font-size:10px; }
@media (max-width:640px) {
  h1 { font-size:24px; } .kpis { grid-template-columns:1fr 1fr; }
  .grid2, .cards { grid-template-columns:1fr; }
}
"""

doc = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AtlasSignals — two-week probe</title><style>{css}</style></head>
<body>{body}</body></html>"""
Path("ATLAS_PROBE_REPORT.html").write_text(doc, encoding="utf-8")
print("wrote ATLAS_PROBE_REPORT.html", len(doc))
