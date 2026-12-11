import csv, json, os, datetime as dt

ROOT=os.path.dirname(os.path.abspath(__file__))
J=json.load(open(os.path.join(ROOT,'probe_out','research_audit','level_map.json'),encoding='utf-8'))
E=J['events']
rows=[]
with open(os.path.join(ROOT,'probe_data','q4_2026','XAUUSD_15min.csv'),encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append({'t':dt.datetime.fromisoformat(r['datetime']),'o':float(r['open']),'h':float(r['high']),'l':float(r['low']),'c':float(r['close'])})

def f(x):
    return ('%.2f' % float(x))

selected=[
 ('2026-11-18','CONTINUATION_ANCHOR','STOP_THEN_TP'),
 ('2026-11-18','CRT_SNIPER','STOP_THEN_TP'),
 ('2026-09-01','CONTINUATION_ANCHOR','STOP_THEN_TP'),
 ('2026-09-01','STAIRCASE_REJOIN','STOP_THEN_TP'),
 ('2026-09-01','CRT_SNIPER','WINNER_HEAT'),
 ('2026-11-20','CRT_SNIPER','UNFILLED'),
]
def pick(day,path,kind):
    for e in E:
        if e['day']==day and e['path']==path and e['kind']==kind:
            return e
    raise SystemExit('missing '+day+path+kind)

COL={'bg':'#0d1117','panel':'#131a24','text':'#dbe4ef','muted':'#8b9bb4','up':'#2dd4bf','down':'#f87171','ocl':'#f59e0b','entry':'#60a5fa','sl':'#f87171','tp':'#34d399','swing':'#e879f9','anchor':'#fbbf24'}

def svg_panel(e):
    W,H=760,320; pl,pr,pt,pb=52,72,26,26
    ai=int(e['anchor_bar']); xi=int(e.get('exit_i',ai)); ti=int(e.get('tp_i',ai))
    start=max(0,min(ai,xi,ti)-58); end=min(len(rows)-1,max(ai,xi,ti)+20)
    win=rows[start:end+1]
    prices=[r['h'] for r in win]+[r['l'] for r in win]
    for k in ('entry','sl','tp','anchor_price'):
        if e.get(k) is not None: prices.append(float(e[k]))
    if e.get('closest') is not None: prices.append(float(e['closest']))
    for z in e['features'].get('ocl',[]):
        prices += [float(z['top']),float(z['bot'])]
    for z in e['features'].get('swing',[]):
        prices.append(float(z['price']))
    lo=min(prices); hi=max(prices); pad=max((hi-lo)*0.09,0.45); lo-=pad; hi+=pad
    n=len(win); step=(W-pl-pr)/max(n,1)
    def X(i): return pl+(i-start+0.5)*step
    def Y(p): return pt+(hi-float(p))/(hi-lo)*(H-pt-pb)
    out=[]
    out.append('<svg viewBox="0 0 %d %d" role="img" aria-label="%s %s %s">' % (W,H,e['day'],e['path'],e['kind']))
    out.append('<rect x="0" y="0" width="%d" height="%d" fill="%s"/>' % (W,H,COL['panel']))
    # left-look shade
    out.append('<rect x="%s" y="%d" width="%s" height="%d" fill="#ffffff" opacity="0.025"/>' % (pl,pt,max(0,X(ai)-pl),H-pt-pb))
    # horizontal grid
    for k in range(5):
        p=hi-(hi-lo)*k/4; y=Y(p)
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#263041" stroke-width="1"/>' % (pl,y,W-pr,y))
        out.append('<text x="%d" y="%.1f" fill="%s" font-size="10" text-anchor="start" font-family="ui-monospace,monospace">%s</text>' % (W-pr+6,y+3,COL['muted'],f(p)))
    # OCL bands
    for zi,z in enumerate(e['features'].get('ocl',[])):
        y1=Y(z['top']); y2=Y(z['bot']); h=max(abs(y2-y1),2)
        out.append('<rect x="%d" y="%.1f" width="%d" height="%.1f" fill="%s" opacity="0.16"/>' % (pl,min(y1,y2),W-pl-pr,h,COL['ocl']))
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1" stroke-dasharray="3 4" opacity="0.8"/>' % (pl,min(y1,y2),W-pr,min(y1,y2),COL['ocl']))
        if zi==0:
            out.append('<text x="%d" y="%.1f" fill="%s" font-size="10" font-family="ui-monospace,monospace" paint-order="stroke" stroke="#131a24" stroke-width="3">%s %s-%s t%d</text>' % (pl+4,min(y1,y2)-3,COL['ocl'],z['side'],f(z['bot']),f(z['top']),z['touches']))
    # swing / htf levels
    for z in e['features'].get('swing',[]):
        y=Y(z['price'])
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1" stroke-dasharray="2 5" opacity="0.9"/>' % (pl,y,W-pr,y,COL['swing']))
        if not e['features'].get('ocl'):
            out.append('<text x="%d" y="%.1f" fill="%s" font-size="10" font-family="ui-monospace,monospace" paint-order="stroke" stroke="#131a24" stroke-width="3">%s %s</text>' % (pl+4,y-3,COL['swing'],z['kind'],f(z['price'])))
    # entry, sl, tp lines
    for key,col,lab in (('entry',COL['entry'],'ENTRY'),('sl',COL['sl'],'SL'),('tp',COL['tp'],'TP')):
        if e.get(key) is None: continue
        y=Y(e[key])
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="%s" stroke-width="1.4" stroke-dasharray="%s"/>' % (pl,y,W-pr,y,col,'6 4' if key!='entry' else '8 4'))
        out.append('<text x="%d" y="%.1f" fill="%s" font-size="10" font-weight="700" text-anchor="end" font-family="ui-monospace,monospace" paint-order="stroke" stroke="#131a24" stroke-width="3">%s %s</text>' % (W-pr-4,y-4,col,lab,f(e[key])))
    # candles
    bw=max(2.0,step*0.58)
    for idx,r in enumerate(win):
        x=X(start+idx); o=r['o']; c=r['c']; h=r['h']; l=r['l']
        col=COL['up'] if c>=o else COL['down']
        out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>' % (x,Y(h),x,Y(l),col))
        y1=Y(max(o,c)); y2=Y(min(o,c))
        out.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s"/>' % (x-bw/2,y1,bw,max(1.0,y2-y1),col))
    # event markers
    ax=X(ai)
    out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1" stroke-dasharray="2 3" opacity="0.8"/>' % (ax,pt,ax,H-pb,COL['anchor']))
    label={'STOP_THEN_TP':'SWEEP EXTREME','WINNER_HEAT':'HEAT EXTREME','UNFILLED':'CLOSEST','LOSER_NO_TP':'WORST','EXPIRED_TOUCHED':'MFE'}.get(e['kind'],'ANCHOR')
    out.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="#0d1117" stroke-width="1.5"/>' % (ax,Y(e['anchor_price']),COL['anchor']))
    out.append('<text x="%.1f" y="%.1f" fill="%s" font-size="9" font-weight="700" text-anchor="middle">%s</text>' % (ax,pt-8,COL['anchor'],label))
    if e['kind'] in ('STOP_THEN_TP','LOSER_NO_TP') and e.get('exit_i') is not None:
        sx=X(int(e['exit_i']))
        out.append('<path d="M %.1f %.1f l 6 6 l -6 6 l -6 -6 z" fill="%s" stroke="#0d1117" stroke-width="1"/>' % (sx,Y(e['sl']),COL['sl']))
        out.append('<text x="%.1f" y="%.1f" fill="%s" font-size="9" text-anchor="middle">STOP</text>' % (sx,Y(e['sl'])+22,COL['sl']))
    if e.get('closest') is not None:
        cx=X(ai); cy=Y(e['closest'])
        out.append('<path d="M %.1f %.1f l 5 5 l -5 5 l -5 -5 z" fill="#c084fc" stroke="#0d1117" stroke-width="1"/>' % (cx,cy))
        out.append('<text x="%.1f" y="%.1f" fill="#c084fc" font-size="9" text-anchor="middle">CLOSEST</text>' % (cx,cy+16))
    if e.get('tp_i') is not None and int(e['tp_i'])<=end:
        tx=X(int(e['tp_i']))
        out.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s"/>' % (tx,Y(e['tp']),COL['tp']))
    # time labels
    for frac in (0,0.33,0.66,1.0):
        idx=start+int((n-1)*frac); t=rows[idx]['t'].strftime('%m-%d %H:%M')
        out.append('<text x="%.1f" y="%d" fill="%s" font-size="9" text-anchor="%s" font-family="ui-monospace,monospace">%s</text>' % (X(idx),H-8,COL['muted'],'start' if frac==0 else ('end' if frac==1 else 'middle'),t))
    out.append('</svg>')
    return '\n'.join(out)

cards=[]
for day,path,kind in selected:
    e=pick(day,path,kind)
    title='%s  %s  %s' % (day,path,e['direction'])
    meta='%s  |  entry %s  SL %s  TP %s  |  anchor %s' % (e['kind'],f(e['entry']),f(e['sl']),f(e['tp']),f(e['anchor_price']))
    cards.append('<div class="card"><div class="head"><div><div class="title">%s</div><div class="meta">%s</div></div><div class="tag">%s</div></div>%s</div>' % (title,meta,e['features']['pattern'],svg_panel(e)))

CSS='''
*{box-sizing:border-box}
body{margin:0;background:#0d1117;color:#dbe4ef;font-family:Inter,Segoe UI,system-ui,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:28px 18px 40px}
h1{font-size:26px;line-height:1.2;margin:0 0 8px}
.sub{color:#8b9bb4;font-size:13px;line-height:1.55;max-width:980px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:18px 0 20px}
.kpi{background:#131a24;border:1px solid #263041;border-radius:10px;padding:12px 14px}
.kpi b{display:block;font-size:22px;color:#fbbf24;line-height:1.1}
.kpi span{display:block;color:#8b9bb4;font-size:11px;margin-top:4px}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:#8b9bb4;font-size:11px;margin:0 0 14px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{background:#131a24;border:1px solid #263041;border-radius:12px;padding:12px 12px 8px;overflow:hidden}
.head{display:flex;justify-content:space-between;gap:8px;align-items:flex-start;margin-bottom:4px}
.title{font-size:13px;font-weight:700;letter-spacing:.01em}
.meta{font-size:10.5px;color:#8b9bb4;margin-top:3px;font-family:ui-monospace,monospace}
.tag{font-size:9px;color:#fbbf24;border:1px solid #4b3a17;background:#2a2110;border-radius:99px;padding:2px 7px;white-space:nowrap}
svg{width:100%;height:auto;display:block;border-radius:8px}
.note{color:#8b9bb4;font-size:11px;line-height:1.6;margin-top:18px;border-top:1px solid #263041;padding-top:12px}
@media(max-width:820px){.grid{grid-template-columns:1fr}.kpis{grid-template-columns:1fr}}
'''
legend='<div class="legend"><span><i class="dot" style="background:#f59e0b"></i>OCL zone</span><span><i class="dot" style="background:#e879f9"></i>prior swing</span><span><i class="dot" style="background:#fbbf24"></i>event extreme</span><span><i class="dot" style="background:#60a5fa"></i>entry</span><span><i class="dot" style="background:#f87171"></i>stop</span><span><i class="dot" style="background:#34d399"></i>take profit</span><span><i class="dot" style="background:#c084fc"></i>closest approach</span></div>'
html='<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Level map: stops, heat, unfilled</title><style>'+CSS+'</style></head><body><div class="wrap">'
html+='<h1>The level was on the chart. The order was on the wrong side of it.</h1>'
html+='<div class="sub">15M XAU/USD, 2026-09-01 to 2026-11-20. Every panel is a production signal. Amber is the level that actually held; blue/red/green are what the bot quoted. The shaded left side is information available before the move. Research only; no bot code changed.</div>'
html+='<div class="kpis"><div class="kpi"><b>10 / 11</b><span>losses: stop in front of the reversal level</span></div><div class="kpi"><b>9 / 9</b><span>unfilled TP limits: quoted behind the price</span></div><div class="kpi"><b>USD 1.15</b><span>nearest miss: limit at the far edge of a fresh OCL</span></div></div>'
html+=legend+'<div class="grid">'+''.join(cards)+'</div>'
html+='<div class="note">Data: probe_out/research_audit/level_map.json; candles from probe_data/q4_2026/XAUUSD_15min.csv. Panels: 2026-11-18 CONT/CRT stop-then-TP; 2026-09-01 CONT/STAIR stop-then-TP; 2026-09-01 CRT winner heat (same 4374.84 level as the STAIR loss); 2026-11-20 CRT unfilled by 1.15. The exact SIM/account path is not a sequential equity curve; counts are signal-level.</div>'
html+='</div></body></html>'
open(os.path.join(ROOT,'probe_out','research_audit','level_map_visual.html'),'w',encoding='utf-8').write(html)
print('wrote',len(html),'bytes',len(cards),'panels')