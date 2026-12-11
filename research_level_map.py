#!/usr/bin/env python3
"""Level-map trace for every measured event. Research only. No bot changes."""
import json, os, math, glob, statistics as st
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

from trading_engine import ocl

ROOT=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(ROOT,"probe_data","q4_2026")
OUT=os.path.join(ROOT,"probe_out","research_audit")
os.makedirs(OUT,exist_ok=True)

def load(name):
    d=pd.read_csv(os.path.join(DATA,name))
    d["datetime"]=pd.to_datetime(d["datetime"],utc=True)
    return d.sort_values("datetime").drop_duplicates("datetime",keep="last").reset_index(drop=True)

D=load("XAUUSD_15min.csv")
H1=load("XAUUSD_1h.csv")
H4=load("XAUUSD_4h.csv")

def atr14(d):
    h,l,c=d.high.values,d.low.values,d.close.values
    pc=np.r_[c[0],c[:-1]]
    tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    return pd.Series(tr).rolling(14).mean().bfill().values

A=atr14(D)

def idx_time(t):
    t=pd.Timestamp(t)
    if t.tzinfo is None: t=t.tz_localize("UTC")
    x=D.index[D.datetime==t].tolist()
    if x: return x[0]
    return int((D.datetime-t).abs().idxmin())

def pivots_before(i, look=192, w=3, kind=None):
    out=[]; H=D.high.values; L=D.low.values
    for k in range(max(w+1,i-look), i-w):
        hi=H[k]==H[k-w:k+w+1].max(); lo=L[k]==L[k-w:k+w+1].min()
        if hi and not lo and kind in (None,"H"): out.append((k,"H",float(H[k])))
        if lo and not hi and kind in (None,"L"): out.append((k,"L",float(L[k])))
    return out

def htf_levels(d, t, look=48, w=2):
    x=d.index[d.datetime<=pd.Timestamp(t)].tolist()
    if not x: return []
    i=x[-1]; H=d.high.values; L=d.low.values; out=[]
    for k in range(max(w+1,i-look), i-w):
        if H[k]==H[k-w:k+w+1].max(): out.append((k,"H",float(H[k])))
        if L[k]==L[k-w:k+w+1].min(): out.append((k,"L",float(L[k])))
    return out

def session_name(h):
    if 0<=h<7: return "ASIA"
    if 7<=h<12: return "LONDON"
    if 12<=h<21: return "NY"
    return "LATE"

def session_levels(i):
    t=D.datetime.iloc[i]; date=t.date(); h=t.hour; sess=session_name(h)
    # current session so far (strictly before anchor)
    lo=hi=None
    for k in range(i-1,max(0,i-120),-1):
        tk=D.datetime.iloc[k]
        if tk.date()!=date or session_name(tk.hour)!=sess: break
        hi=D.high.iloc[k] if hi is None else max(hi,float(D.high.iloc[k]))
        lo=D.low.iloc[k] if lo is None else min(lo,float(D.low.iloc[k]))
    # prior day
    pdh=pdl=None
    prev=date-pd.Timedelta(days=1)
    for k in range(i-1,max(0,i-400),-1):
        if D.datetime.iloc[k].date()==prev:
            pdh=D.high.iloc[k] if pdh is None else max(pdh,float(D.high.iloc[k]))
            pdl=D.low.iloc[k] if pdl is None else min(pdl,float(D.low.iloc[k]))
        elif D.datetime.iloc[k].date()<prev and pdh is not None: break
    return {"session":sess,"session_high":hi,"session_low":lo,"pdh":pdh,"pdl":pdl}

def ocl_at(i, price, direction):
    a=float(A[max(0,i-1)]) or 1.0
    zs=ocl.zones(D,max(1,i-1),a,look=96)
    hits=[]
    for z in zs:
        lo,hi=float(z["zone_bot"]),float(z["zone_top"])
        inter=max(0.0,min(hi,price+0.15*a)-max(lo,price-0.15*a))
        d=0.0 if lo<=price<=hi else min(abs(price-hi),abs(price-lo))
        if d>0.65*a: continue
        if str(z["direction"])!=direction: continue
        hits.append({"side":z["side"],"top":round(hi,2),"bot":round(lo,2),"near":round(float(z["near"]),2),
                     "width":round(float(z["width"]),2),"touches":int(z["touches"]),"used":bool(z["used"]),
                     "reason":z["reason"],"dist":round(float(d),2),"formed":int(z["formed"]),
                     "inter":round(float(inter),2),"swept":bool(z["swept"])})
    hits.sort(key=lambda x:(x["dist"],x["touches"]))
    return hits

def fvg_at(i, price):
    out=[]; H=D.high.values; L=D.low.values
    for k in range(max(3,i-64),i):
        # bullish imbalance: candle k-2 high < candle k low
        if L[k]>H[k-2]:
            lo,hi=float(H[k-2]),float(L[k])
            if lo<=price<=hi or min(abs(price-hi),abs(price-lo))<=0.5*(float(A[i]) or 1):
                out.append({"kind":"BULL_FVG","top":round(hi,2),"bot":round(lo,2),"formed":int(k)})
        if H[k]<L[k-2]:
            lo,hi=float(H[k]),float(L[k-2])
            if lo<=price<=hi or min(abs(price-hi),abs(price-lo))<=0.5*(float(A[i]) or 1):
                out.append({"kind":"BEAR_FVG","top":round(hi,2),"bot":round(lo,2),"formed":int(k)})
    return out

def nearest_round(price):
    best=None
    for step in (5,10,25,50,100):
        v=round(price/step)*step
        d=abs(price-v)
        if best is None or d<best[0]: best=(d,v,step)
    return best

def features(i, price, direction):
    a=float(A[max(0,i-1)]) or 1.0
    zs=ocl_at(i,price,direction)
    ps=pivots_before(i,192,3)
    swings=[]
    for k,kind,p in ps:
        d=abs(price-p)
        if d<=0.55*a:
            swings.append({"kind":kind,"price":round(p,2),"dist":round(d,2),"bar":int(k),"age":int(i-k)})
    swings.sort(key=lambda x:x["dist"])
    eq=0
    for s in swings:
        if s["dist"]>0.20*a: continue
        near=[q for q in ps if q[1]==s["kind"] and abs(q[2]-s["price"])<=0.12*a]
        eq=max(eq,len(near)-1)
    swept=False; swept_level=None
    if swings:
        s=swings[0]
        if direction=="SHORT" and s["kind"]=="H" and price>=s["price"]+0.05*a: swept=True; swept_level=s
        if direction=="LONG" and s["kind"]=="L" and price<=s["price"]-0.05*a: swept=True; swept_level=s
    ss=session_levels(i)
    rnd=nearest_round(price)
    h1=htf_levels(H1,D.datetime.iloc[i]); h4=htf_levels(H4,D.datetime.iloc[i],24,2)
    htf=[]
    for source,ls in (("1H",h1),("4H",h4)):
        for k,kind,p in ls:
            d=abs(price-p)
            if d<=0.40*a: htf.append({"tf":source,"kind":kind,"price":round(p,2),"dist":round(d,2),"age":int(i-k)})
    htf.sort(key=lambda x:x["dist"])
    cat={}
    if zs and zs[0]["dist"]<=0.35*a: cat["OCL"]=zs[0]
    if swings and swings[0]["dist"]<=0.28*a: cat["SWING"]=swings[0]
    if swept: cat["SWEEP"]=swings[0]
    if ss.get("session_high") is not None:
        d=abs(price-ss["session_high"]) if direction=="SHORT" else abs(price-ss["session_low"])
        if d<=0.40*a: cat["SESSION"]={"level":ss["session_high"] if direction=="SHORT" else ss["session_low"],"dist":round(d,2),"name":ss["session"]}
    if ss.get("pdh") is not None:
        d=abs(price-ss["pdh"]) if direction=="SHORT" else abs(price-ss["pdl"])
        if d<=0.50*a: cat["PREVDAY"]={"level":ss["pdh"] if direction=="SHORT" else ss["pdl"],"dist":round(d,2)}
    if rnd and rnd[0]<=0.12*a: cat["ROUND"]={"level":rnd[1],"dist":round(rnd[0],2),"step":rnd[2]}
    fv=fvg_at(i,price)
    if fv:
        fv=[z for z in fv if min(abs(price-z["top"]),abs(price-z["bot"]))<=0.25*a]
    if fv: cat["FVG"]=fv[0]
    if htf: cat["HTF"]=htf[0]
    cats=list(cat.keys()); structural=[c for c in cats if c!="ROUND"]
    if len(structural)>=3 or ("OCL" in cats and len(structural)>=2):
        pattern="CONFLUENCE"
    elif "OCL" in cats and "SWEEP" in cats: pattern="OCL_SWEEP"
    elif "OCL" in cats: pattern="OCL_REACTION"
    elif "SWEEP" in cats: pattern="LIQUIDITY_SWEEP"
    elif "SESSION" in cats or "PREVDAY" in cats: pattern="HTF_EXTREME"
    elif "FVG" in cats: pattern="IMBALANCE"
    elif "HTF" in cats: pattern="HTF_LEVEL"
    elif "SWING" in cats: pattern="SWING_LEVEL"
    elif "ROUND" in cats: pattern="ROUND_LEVEL"
    else: pattern="NO_STRUCTURE"
    return {"atr":round(a,2),"ocl":zs[:3],"swing":swings[:3],"swept":swept,"swept_level":swept_level,
            "equal_touches":eq,"session":ss,"round":rnd,"fvg":fv[:2],"htf":htf[:2],
            "cats":cats,"pattern":pattern,"confluence":len(structural)}

def extreme_scan(start, end, direction, mode="adverse"):
    """Return extreme bar/price between start and end (inclusive), where mode adverse means max high for short / min low for long."""
    best=None; bi=None
    for k in range(start,end+1):
        p=float(D.high.iloc[k]) if direction=="SHORT" else float(D.low.iloc[k])
        if best is None or (p>best if direction=="SHORT" else p<best): best=p; bi=k
    return bi,best

def run_start(ext_i, direction, tp_i):
    """First bar after extreme that breaks the extreme bar's opposite side, else first directional close."""
    if ext_i is None: return None
    a=float(A[ext_i]) or 1.0
    for k in range(ext_i+1,tp_i+1):
        if direction=="SHORT" and float(D.close.iloc[k])<float(D.low.iloc[ext_i]): return k
        if direction=="LONG" and float(D.close.iloc[k])>float(D.high.iloc[ext_i]): return k
    for k in range(ext_i+1,tp_i+1):
        if direction=="SHORT" and float(D.close.iloc[k])<float(D.close.iloc[ext_i])-0.10*a: return k
        if direction=="LONG" and float(D.close.iloc[k])>float(D.close.iloc[ext_i])+0.10*a: return k
    return ext_i+1

def run_quality(run_i, tp_i, direction, tp, anchor):
    if run_i is None or tp_i is None: return {}
    run_ext=float(anchor); retr=0.0
    for k in range(run_i+1,min(tp_i,len(D)-1)+1):
        if direction=="SHORT":
            run_ext=min(run_ext,float(D.low.iloc[k])); retr=max(retr,float(D.high.iloc[k])-run_ext)
        else:
            run_ext=max(run_ext,float(D.high.iloc[k])); retr=max(retr,run_ext-float(D.low.iloc[k]))
    denom=max(abs(float(anchor)-float(tp)),1e-9)
    ratio=retr/denom
    return {"run_retrace":round(retr,2),"run_retrace_pct_tp":round(ratio*100,1),
            "straight_run":bool(ratio<=0.25),"bars_run_to_tp":int(tp_i-run_i)}

def regress(i, direction, anchor, sl, entry=None):
    feat=features(i,anchor,direction)
    a=feat["atr"]
    dist_sl=abs(anchor-sl)
    side="SHORT" if direction=="SHORT" else "LONG"
    in_ocl=False
    for z in feat["ocl"]:
        if z["bot"]-0.10*a<=sl<=z["top"]+0.10*a: in_ocl=True
    beyond=(sl>anchor+0.05) if direction=="SHORT" else (sl<anchor-0.05)
    return {"anchor_bar":int(i),"anchor_price":round(anchor,2),"sl":sl,"dist_sl":round(dist_sl,2),
            "sl_in_ocl":in_ocl,"sl_beyond_anchor":beyond,"entry":entry,
            "dist_entry":None if entry is None else round(abs(entry-anchor),2),
            "features":feat}

def signal_map():
    out={}
    for label in ("deploy_nov","q4_final"):
        for f in glob.glob(os.path.join(ROOT,"probe_out",label,"2026-*.json")):
            j=json.load(open(f,encoding="utf-8"))
            for s in j.get("signals",[]):
                out[(j["day"],s.get("bar_time"),s.get("setup_path"),s.get("direction"))]=s
    return out

def trade_events():
    J=json.load(open(os.path.join(OUT,"research.json"),encoding="utf-8"))
    smap=signal_map(); rows=[]
    for r in J["trades"]:
        src=smap.get((r["_day"],r.get("bar_time"),r["setup_path"],r["direction"]),{})
        sp=src.get("signal_price")
        if r["outcome"]=="MISSED":
            m=r.get("miss") or {}
            sig_i=idx_time(r["bar_time"])
            if m.get("touched_tp"):
                tp_i=sig_i+int(m.get("bars_tp") or 0)
                ext_i,ext=extreme_scan(sig_i+1,tp_i,r["direction"])
                rs=run_start(ext_i,r["direction"],tp_i) if ext_i is not None else None
                reg=regress(ext_i,r["direction"],ext,float(r["stop_loss"]),entry=float(r["entry_price"]))
                reg.update(kind="UNFILLED",day=r["_day"],path=r["setup_path"],direction=r["direction"],pnl=None,
                           entry=r["entry_price"],tp=r["take_profit"],label=r.get("reason"),
                           signal_price=sp,tp_i=int(tp_i),tp_time=str(D.datetime.iloc[tp_i]),bars_to_tp=int(tp_i-sig_i),
                           closest=round(float(ext),2),closest_minus_entry=round(abs(float(ext)-float(r["entry_price"])),2),
                           entry_distance=None if sp is None else round(abs(float(r["entry_price"])-float(sp)),2),
                           run_i=int(rs) if rs is not None else None)
                reg.update(run_quality(rs,tp_i,r["direction"],r["take_profit"],ext))
                rows.append(reg)
            else:
                sig_date=D.datetime.iloc[sig_i].date()
                day_i=max(k for k in range(sig_i,len(D)) if D.datetime.iloc[k].date()==sig_date)
                end=min(day_i,sig_i+96)
                if m.get("touched_entry"):
                    # Trade filled, then expired flat: anchor the exact MFE bar, not a later lower low.
                    fav=float(r["entry_price"])-float(m.get("max_fav") or 0) if r["direction"]=="SHORT" else float(r["entry_price"])+float(m.get("max_fav") or 0)
                    cands=[]
                    for k in range(sig_i+1,end+1):
                        px=float(D.low.iloc[k]) if r["direction"]=="SHORT" else float(D.high.iloc[k])
                        cands.append((abs(px-fav),k,px))
                    _,ext_i,ext=min(cands)
                    kind="EXPIRED_TOUCHED"
                else:
                    # Limit never filled: anchor the closest approach to the limit.
                    ext_i,ext=extreme_scan(sig_i+1,end,r["direction"])
                    kind="UNFILLED_NO_TP"
                reg=regress(ext_i,r["direction"],ext,float(r["stop_loss"]),entry=float(r["entry_price"]))
                reg.update(kind=kind,day=r["_day"],path=r["setup_path"],direction=r["direction"],pnl=None,
                           entry=r["entry_price"],tp=r["take_profit"],label=r.get("reason"),signal_price=sp,
                           closest=round(float(ext),2),closest_minus_entry=round(abs(float(ext)-float(r["entry_price"])),2),
                           entry_distance=None if sp is None else round(abs(float(r["entry_price"])-float(sp)),2),
                           bars_to_fav=int(ext_i-sig_i),touched_entry=bool(m.get("touched_entry")),
                           bars_entry=m.get("bars_entry"),max_fav=m.get("max_fav"),max_adv=m.get("max_adv"))
                rows.append(reg)
        elif r.get("pnl",0)>0:
            entry_i=idx_time(r["bar_time"])+int(r.get("fill_delay") or 0)
            exit_i=entry_i+int(r.get("bars_held") or 0)
            ext_i,ext=extreme_scan(entry_i,min(exit_i,len(D)-1),r["direction"])
            reg=regress(ext_i,r["direction"],ext,float(r["stop_loss"]))
            rs=run_start(ext_i,r["direction"],exit_i)
            reg.update(kind="WINNER_HEAT",day=r["_day"],path=r["setup_path"],direction=r["direction"],pnl=r["pnl"],
                       entry=r["entry_price"],tp=r["take_profit"],bars=int(r.get("bars_held") or 0),
                       mae_pct=round(float(r.get("mae") or 0)/max(abs(float(r["entry_price"])-float(r["stop_loss"])),1e-9)*100,1),
                       heat_price=round(float(ext),2),heat_i=int(ext_i),exit_i=int(exit_i),run_i=int(rs) if rs is not None else None)
            if r.get("outcome")=="TP": reg.update(run_quality(rs,exit_i,r["direction"],r["take_profit"],ext))
            rows.append(reg)
        else:
            entry_i=idx_time(r["bar_time"])+int(r.get("fill_delay") or 0)
            exit_i=entry_i+int(r.get("bars_held") or 0)
            if (r.get("after_sl") or {}).get("tp_after_sl"):
                tp_t=r["after_sl"]["time"]; tp_i=idx_time(tp_t)
                ext_i,ext=extreme_scan(exit_i,tp_i,r["direction"])
                rs=run_start(ext_i,r["direction"],tp_i) if ext_i is not None else None
                reg=regress(ext_i,r["direction"],ext,float(r["stop_loss"]))
                reg.update(kind="STOP_THEN_TP",day=r["_day"],path=r["setup_path"],direction=r["direction"],pnl=r["pnl"],
                           entry=r["entry_price"],tp=r["take_profit"],exit_i=int(exit_i),tp_i=int(tp_i),
                           tp_time=str(tp_t),bars_after_stop=int(tp_i-exit_i),bars_extreme_to_tp=int(tp_i-ext_i) if ext_i is not None else None,
                           run_i=int(rs) if rs is not None else None,
                           extra_beyond_sl=round(abs(float(ext)-float(r["stop_loss"])),2))
                reg.update(run_quality(rs,tp_i,r["direction"],r["take_profit"],ext))
                rows.append(reg)
            else:
                ext_i,ext=extreme_scan(entry_i,min(exit_i,len(D)-1),r["direction"])
                reg=regress(ext_i,r["direction"],ext,float(r["stop_loss"]))
                reg.update(kind="LOSER_NO_TP",day=r["_day"],path=r["setup_path"],direction=r["direction"],pnl=r["pnl"],
                           entry=r["entry_price"],tp=r["take_profit"],bars=int(r.get("bars_held") or 0),
                           mfe_pct_tp=round(float(r.get("mfe") or 0)/max(abs(float(r["take_profit"])-float(r["entry_price"])),1e-9)*100,1),
                           mae_pct=round(float(r.get("mae") or 0)/max(abs(float(r["entry_price"])-float(r["stop_loss"])),1e-9)*100,1),
                           heat_price=round(float(ext),2),heat_i=int(ext_i),exit_i=int(exit_i))
                rows.append(reg)
    return rows

def leg_events():
    J=json.load(open(os.path.join(OUT,"research.json"),encoding="utf-8"))
    out=[]
    for L in J["legs"]:
        s=int(L["start_bar"]); e=int(L["end_bar"]); direction=L["direction"]
        dirn="LONG" if direction=="UP" else "SHORT"
        # start is low for UP, high for DOWN
        start_price=float(L["start"]); end_price=float(L["end"])
        fs=features(s,start_price,dirn)
        fe=features(e,end_price,dirn)
        # first meaningful pullback/continuation between start and end
        run=start_price; pb_i=None; pb_price=None
        for k in range(s+2,e):
            if direction=="UP":
                run=max(run,float(D.high.iloc[k]))
                dd=run-float(D.low.iloc[k])
            else:
                run=min(run,float(D.low.iloc[k]))
                dd=float(D.high.iloc[k])-run
            if dd>=0.30*float(A[k]) and pb_i is None:
                pb_i=k; pb_price=float(D.low.iloc[k]) if direction=="UP" else float(D.high.iloc[k])
        fc=features(pb_i,pb_price,dirn) if pb_i is not None else None
        out.append({"day":L["day"],"direction":direction,"start_time":L["start_time"],"end_time":L["end_time"],
                    "start_bar":s,"end_bar":e,"move":L["move"],"bars":L["bars"],"quality":L["quality"],
                    "eff":L["eff"],"pullback_ratio":L["pullback_ratio"],"counter":L["counter_ratio"],"overlap":L["overlap"],
                    "start_features":fs,"end_features":fe,"continuation_features":fc,
                    "continuation_bar":pb_i,"continuation_price":round(pb_price,2) if pb_price is not None else None})
    return out

def pct(n,d): return round(100.0*n/d,1) if d else 0.0

def summarize(events,legs):
    out={"events":events,"legs":legs,"summary":{}}
    S={}
    for kind in ("STOP_THEN_TP","UNFILLED","WINNER_HEAT","LOSER_NO_TP","EXPIRED_TOUCHED"):
        es=[e for e in events if e["kind"]==kind]
        S[kind]={"n":len(es),
                 "patterns":dict(Counter(e["features"]["pattern"] for e in es)),
                 "cat_counts":dict(Counter(c for e in es for c in e["features"]["cats"])),
                 "sl_in_ocl":sum(1 for e in es if e.get("sl_in_ocl")),
                 "sl_beyond_anchor":sum(1 for e in es if e.get("sl_beyond_anchor")),
                 "avg_confluence":round(st.mean([e["features"]["confluence"] for e in es]),2) if es else 0}
    losses=[e for e in events if e["kind"] in ("STOP_THEN_TP","LOSER_NO_TP")]
    S["LOSS_ALL"]={"n":len(losses),
                   "sl_beyond_anchor":sum(1 for e in losses if e.get("sl_beyond_anchor")),
                   "sl_in_ocl":sum(1 for e in losses if e.get("sl_in_ocl")),
                   "stop_in_front":sum(1 for e in losses if not e.get("sl_beyond_anchor")),
                   "avg_dist_sl_to_anchor":round(st.mean([e["dist_sl"] for e in losses]),2) if losses else 0,
                   "patterns":dict(Counter(e["features"]["pattern"] for e in losses)),
                   "cat_counts":dict(Counter(c for e in losses for c in e["features"]["cats"]))}
    exp=[e for e in events if e["kind"]=="EXPIRED_TOUCHED"]
    S["EXPIRED_TOUCHED"]={"n":len(exp),"max_fav":{e["day"]+":"+e["path"]:e.get("max_fav") for e in exp},
                          "cats":dict(Counter(c for e in exp for c in e["features"]["cats"])),
                          "patterns":dict(Counter(e["features"]["pattern"] for e in exp))}
    # legs by quality
    for q in ("CLEAN","MIXED","CHOPPY"):
        ls=[l for l in legs if l["quality"]==q]
        S["LEG_"+q]={"n":len(ls),
                     "start_patterns":dict(Counter(l["start_features"]["pattern"] for l in ls)),
                     "end_patterns":dict(Counter(l["end_features"]["pattern"] for l in ls)),
                     "cont_patterns":dict(Counter(l["continuation_features"]["pattern"] for l in ls if l["continuation_features"])),
                     "start_cat_counts":dict(Counter(c for l in ls for c in l["start_features"]["cats"])),
                     "avg_start_confluence":round(st.mean([l["start_features"]["confluence"] for l in ls]),2) if ls else 0}
    # clean move start features detail
    clean=[l for l in legs if l["quality"]=="CLEAN"]
    S["CLEAN"]={"n":len(clean),
                "with_ocl":sum(1 for l in clean if "OCL" in l["start_features"]["cats"]),
                "with_sweep":sum(1 for l in clean if "SWEEP" in l["start_features"]["cats"]),
                "with_swing":sum(1 for l in clean if "SWING" in l["start_features"]["cats"]),
                "with_round":sum(1 for l in clean if "ROUND" in l["start_features"]["cats"]),
                "with_session":sum(1 for l in clean if "SESSION" in l["start_features"]["cats"]),
                "with_prevday":sum(1 for l in clean if "PREVDAY" in l["start_features"]["cats"]),
                "with_fvg":sum(1 for l in clean if "FVG" in l["start_features"]["cats"]),
                "with_htf":sum(1 for l in clean if "HTF" in l["start_features"]["cats"]),
                "no_structure":sum(1 for l in clean if l["start_features"]["pattern"]=="NO_STRUCTURE")}
    out["summary"]=S
    json.dump(out,open(os.path.join(OUT,"level_map.json"),"w",encoding="utf-8"),indent=1,default=str)
    return out

def main():
    events=trade_events(); legs=leg_events(); data=summarize(events,legs)
    print("EVENTS",len(events),"LEGS",len(legs))
    for k,v in data["summary"].items():
        print(k,json.dumps(v))
    print("\nDEEP EVENTS")
    for e in events:
        f=e["features"]
        print(e["kind"],e["day"],e["path"],e["direction"],"anchor",e["anchor_price"],"bar",str(D.datetime.iloc[e["anchor_bar"]]),
              "pattern",f["pattern"],"cats",f["cats"],"ocl",f["ocl"][:1],"swing",f["swing"][:1],
              "sl_in_ocl",e.get("sl_in_ocl"),"beyond",e.get("sl_beyond_anchor"),"dist_sl",e.get("dist_sl"),
              "ctx",{k2:e.get(k2) for k2 in ("entry_distance","closest_minus_entry","bars_after_stop","bars_to_tp","heat_price","mae_pct","run_retrace_pct_tp","straight_run") if e.get(k2) is not None})
    print("\nCLEAN LEG START EXAMPLES")
    for l in legs:
        if l["quality"]=="CLEAN":
            print(l["day"],l["direction"],l["move"],l["bars"],l["start_time"][11:16],"pattern",l["start_features"]["pattern"],
                  "cats",l["start_features"]["cats"],"cont",None if not l["continuation_features"] else l["continuation_features"]["pattern"],
                  "end",l["end_features"]["pattern"])

if __name__=="__main__": main()
