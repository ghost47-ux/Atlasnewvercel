#!/usr/bin/env python3
"""Fast research audit: displacement legs + trade forensics."""
import json, glob, os
from collections import defaultdict
import numpy as np
import pandas as pd

ROOT=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(ROOT,"probe_out","research_audit"); os.makedirs(OUT,exist_ok=True)
DATA=os.path.join(ROOT,"probe_data","q4_2026","XAUUSD_15min.csv")

def load():
    d=pd.read_csv(DATA); d["datetime"]=pd.to_datetime(d["datetime"],utc=True)
    return d.sort_values("datetime").drop_duplicates("datetime",keep="last").reset_index(drop=True)

def atr14(d):
    h,l,c=d.high.values,d.low.values,d.close.values
    pc=np.r_[c[0],c[:-1]]
    tr=np.maximum(h-l,np.maximum(abs(h-pc),abs(l-pc)))
    return pd.Series(tr).rolling(14).mean().values

def pivots(d, day, w=3):
    date=pd.Timestamp(day,tz="UTC").date(); idx=d.index[d.datetime.dt.date==date].tolist()
    if not idx: return []
    a=max(0,idx[0]-w); b=min(len(d)-1,idx[-1]+w); H,L=d.high.values,d.low.values
    out=[]
    for i in range(a+w,b-w+1):
        hi=H[i]==H[i-w:i+w+1].max(); lo=L[i]==L[i-w:i+w+1].min()
        if hi and not lo: out.append((i,"H",H[i]))
        elif lo and not hi: out.append((i,"L",L[i]))
    alt=[]
    for p in out:
        if alt and alt[-1][1]==p[1]:
            if (p[1]=="H" and p[2]>=alt[-1][2]) or (p[1]=="L" and p[2]<=alt[-1][2]): alt[-1]=p
        else: alt.append(p)
    return alt

def legs(d, day, min_usd=10.0, min_bars=2):
    ps=pivots(d,day); date=pd.Timestamp(day,tz="UTC").date(); idx=d.index[d.datetime.dt.date==date].tolist()
    if not ps or not idx: return []
    A=atr14(d); out=[]
    for pos,(a,b) in enumerate(zip(ps,ps[1:])):
        i,j=a[0],b[0]; bars=j-i; move=b[2]-a[2]
        if bars<min_bars or abs(move)<min_usd: continue
        direction="UP" if move>0 else "DOWN"; sign=1 if direction=="UP" else -1
        closes=d.close.values[i:j+1]; opens=d.open.values[i:j+1]; highs=d.high.values[i:j+1]; lows=d.low.values[i:j+1]
        path=float(np.abs(np.diff(closes)).sum()) if len(closes)>1 else 0.0
        eff=abs(move)/path if path>0 else 0.0
        ext=closes[0]; pb=0.0
        for c in closes:
            if direction=="UP": ext=max(ext,c); pb=max(pb,ext-c)
            else: ext=min(ext,c); pb=max(pb,c-ext)
        pb_ratio=pb/abs(move) if move else 9
        bodies=(closes-opens)*sign
        counter=float((bodies<0).sum())/max(1,len(bodies))
        signed=float(bodies.sum())/max(1e-9,float(np.abs(bodies).sum()))
        overlaps=[]
        for k in range(1,len(closes)):
            top=min(highs[k],highs[k-1]); bot=max(lows[k],lows[k-1])
            env=max(highs[k],highs[k-1])-min(lows[k],lows[k-1])
            overlaps.append(max(0.0,top-bot)/max(1e-9,env))
        overlap=float(np.mean(overlaps)) if overlaps else 0.0
        clean=(not (eff<0.42 or pb_ratio>0.45 or counter>0.35 or overlap>0.50))
        chop=(eff<0.32 or pb_ratio>0.55 or counter>=0.42 or overlap>=0.55 or abs(move)/max(1,bars)<0.35*(float(A[i]) if np.isfinite(A[i]) else 1.0))
        nxt=None
        for c in ps[pos+1:]:
            nm=c[2]-b[2]
            if abs(nm)>=5: nxt=("UP" if nm>0 else "DOWN",round(nm,2),c[0]-j); break
        reversal=bool(nxt and nxt[0]!=direction and abs(nxt[1])>=abs(move)*0.35)
        continuation=bool(nxt and nxt[0]==direction)
        out.append({"day":day,"direction":direction,"start_time":str(d.datetime.iloc[i]),"end_time":str(d.datetime.iloc[j]),
                    "start_bar":int(i),"end_bar":int(j),"start":round(a[2],2),"end":round(b[2],2),
                    "move":round(move,2),"bars":int(bars),"atr":round(float(A[i]),2) if np.isfinite(A[i]) else None,
                    "eff":round(eff,3),"pullback":round(pb,2),"pullback_ratio":round(pb_ratio,3),
                    "counter_ratio":round(counter,3),"signed_body":round(signed,3),"overlap":round(overlap,3),
                    "quality":"CLEAN" if clean else ("CHOPPY" if chop else "MIXED"),
                    "next":nxt,"continuation":continuation,"reversal":reversal})
    return out

def chop_windows(d, day, w=8, min_range=10.0):
    date=pd.Timestamp(day,tz="UTC").date(); idx=d.index[d.datetime.dt.date==date].tolist()
    if len(idx)<w: return []
    H,L,C=d.high.values,d.low.values,d.close.values; out=[]
    for k in range(len(idx)-w+1):
        ii=idx[k]; jj=idx[k+w-1]
        rng=float(H[ii:jj+1].max()-L[ii:jj+1].min())
        net=abs(float(C[jj]-C[ii]))
        if rng<min_range: continue
        ratio=net/rng if rng>0 else 0
        if ratio<0.25:
            out.append({"day":day,"start_time":str(d.datetime.iloc[ii]),"end_time":str(d.datetime.iloc[jj]),
                        "range":round(rng,2),"net":round(net,2),"range_eff":round(ratio,3)})
    return out

def find_bar(d,t):
    t=pd.Timestamp(t)
    if t.tzinfo is None: t=t.tz_localize("UTC")
    x=d.index[d.datetime==t].tolist()
    if x: return x[0]
    delta=(d.datetime-t).abs(); i=int(delta.idxmin())
    return i if delta.iloc[i]<=pd.Timedelta(minutes=20) else None

def missed(d,i,entry,tp,direction,bars=96):
    out={"touched_entry":False,"touched_tp":False,"tp_before_entry":False,"bars_entry":None,"bars_tp":None,"closest_entry":None,"max_fav":0.0,"max_adv":0.0}
    closest=1e9
    for j in range(i+1,min(len(d),i+bars+1)):
        h,l=d.high.iloc[j],d.low.iloc[j]
        if direction=="LONG":
            re=l<=entry; rt=h>=tp; dist=entry-l; fav=h-entry; adv=entry-l
        else:
            re=h>=entry; rt=l<=tp; dist=h-entry; fav=entry-l; adv=h-entry
        if not re: closest=min(closest,abs(dist))
        if re and not out["touched_entry"]: out["touched_entry"]=True; out["bars_entry"]=j-i
        if rt and not out["touched_tp"]:
            out["touched_tp"]=True; out["bars_tp"]=j-i
            if not out["touched_entry"]: out["tp_before_entry"]=True
        out["max_fav"]=max(out["max_fav"],float(fav)); out["max_adv"]=max(out["max_adv"],float(adv))
        if out["touched_entry"] or out["touched_tp"]: break
    out["closest_entry"]=None if closest==1e9 else round(float(closest),2)
    out["max_fav"]=round(out["max_fav"],2); out["max_adv"]=round(out["max_adv"],2)
    return out

def after_sl(d, exit_time, direction, tp, bars=96):
    i=find_bar(d,exit_time)
    if i is None: return {"tp_after_sl":False,"bars":None}
    for j in range(i+1,min(len(d),i+bars+1)):
        if (direction=="LONG" and d.high.iloc[j]>=tp) or (direction=="SHORT" and d.low.iloc[j]<=tp):
            return {"tp_after_sl":True,"bars":j-i,"time":str(d.datetime.iloc[j])}
    return {"tp_after_sl":False,"bars":None}

def load_signals():
    rows=[]
    for label in ("deploy_nov","q4_final"):
        for f in sorted(glob.glob(os.path.join(ROOT,f"probe_out/{label}/2026-*.json"))):
            j=json.load(open(f,encoding="utf-8"))
            for s in j.get("signals",[]):
                s=dict(s); s["_day"]=j["day"]; s["_label"]=label; rows.append(s)
    return rows

def main():
    d=load(); sigs=load_signals(); days=sorted(set(s["_day"] for s in sigs)); all_legs=[]; byday={}; all_chop={}
    for day in days:
        ls=legs(d,day,10.0,2); all_legs+=ls; byday[day]=ls
        cw=chop_windows(d,day); all_chop[day]=cw
        c=[x for x in ls if x["quality"]=="CLEAN"]
        print(f"DAY {day}: legs={len(ls)} clean={len(c)} mixed={sum(1 for x in ls if x['quality']=='MIXED')} chop={sum(1 for x in ls if x['quality']=='CHOPPY')} clean_abs={round(sum(abs(x['move']) for x in c),2)} chop_windows={len(cw)}")
    rows=[]
    for s in sigs:
        i=find_bar(d,s["bar_time"]); direction=s["direction"]; entry=float(s["entry_price"]); sl=float(s["stop_loss"]); tp=float(s["take_profit"])
        r={k:s.get(k) for k in ["_day","_label","bar_time","setup_path","direction","entry_price","stop_loss","take_profit","outcome","reason","pnl","r_multiple","fill_delay","bars_held","mfe","mae","execution_type","order_type","analysis_scenario","pullback_state","leg_state","vol_texture","room_r","structural_rr","risk_atr"]}
        r["risk"]=round(abs(entry-sl),2); r["reward"]=round(abs(tp-entry),2)
        if i is None: r["error"]="bar_not_found"; rows.append(r); continue
        if s["outcome"]=="MISSED": r["miss"]=missed(d,i,entry,tp,direction)
        else:
            risk=max(abs(entry-sl),1e-9); mae=float(s.get("mae") or 0); mfe=float(s.get("mfe") or 0)
            r["mae_pct_risk"]=round(mae/risk*100,1); r["mfe_pct_tp"]=round(mfe/max(abs(tp-entry),1e-9)*100,1)
            if s.get("pnl",0)<=0:
                et=pd.Timestamp(s["bar_time"])+pd.Timedelta(minutes=15*(int(s.get("fill_delay") or 0)+int(s.get("bars_held") or 0)))
                r["after_sl"]=after_sl(d,et,direction,tp)
        rows.append(r)
    json.dump({"days":days,"legs":all_legs,"chop_windows":all_chop,"trades":rows},open(os.path.join(OUT,"research.json"),"w",encoding="utf-8"),indent=1,default=str)
    L=["# Market displacement + trade forensics\n"]
    for day in days:
        ls=byday[day]; c=[x for x in ls if x["quality"]=="CLEAN"]
        L.append(f"## {day}\n")
        L.append(f"Legs >= 10 USD: {len(ls)} | clean {len(c)} | choppy {sum(1 for x in ls if x['quality']=='CHOPPY')} | mixed {sum(1 for x in ls if x['quality']=='MIXED')} | chop-windows {len(all_chop.get(day,[]))}")
        for x in sorted(ls,key=lambda z:-abs(z["move"]))[:6]:
            L.append(f"- {x['direction']} {x['move']} USD over {x['bars']} bars [{x['quality']}] start {x['start_time'][11:16]} -> {x['end_time'][11:16]} eff={x['eff']} pb={x['pullback_ratio']} next={x['next']}")
        L.append("")
    L.append("# Trade forensics\n")
    for r in rows:
        L.append(f"## {r['_day']} {r['bar_time'][11:16]} {r['setup_path']} {r['direction']} {r['outcome']} pnl={r.get('pnl')}")
        L.append(f"entry={r['entry_price']} sl={r['stop_loss']} tp={r['take_profit']} risk={r['risk']} reward={r['reward']} rr={r.get('structural_rr')} room_r={r.get('room_r')} pullback={r.get('pullback_state')} leg={r.get('leg_state')} vol={r.get('vol_texture')}")
        if r["outcome"]=="MISSED":
            m=r["miss"]
            L.append(f"MISS {r.get('reason')}: entry_touched={m['touched_entry']} bars={m['bars_entry']} tp_touched={m['touched_tp']} bars={m['bars_tp']} tp_before_entry={m['tp_before_entry']} closest={m['closest_entry']} max_fav={m['max_fav']} max_adv={m['max_adv']}")
        else:
            L.append(f"mae={r.get('mae')} ({r.get('mae_pct_risk')}% risk) mfe={r.get('mfe')} ({r.get('mfe_pct_tp')}% tp) bars={r.get('bars_held')}")
            if r.get("after_sl"): L.append(f"after_sl: {r['after_sl']}")
        L.append("")
    open(os.path.join(OUT,"report.md"),"w",encoding="utf-8").write("\n".join(L))
    print("WROTE",OUT)
    for r in rows:
        if r["outcome"]=="MISSED":
            m=r["miss"]; print("MISS",r["_day"],r["setup_path"],r["direction"],r.get("reason"),"entry_touch",m["touched_entry"],"tp_before",m["tp_before_entry"],"bars_tp",m["bars_tp"],"closest",m["closest_entry"])
        else:
            print(r["outcome"],r["_day"],r["setup_path"],r["direction"],"pnl",r.get("pnl"),"mae_pct_risk",r.get("mae_pct_risk"),"mfe_pct_tp",r.get("mfe_pct_tp"),"after_sl",r.get("after_sl"))

if __name__=="__main__": main()
