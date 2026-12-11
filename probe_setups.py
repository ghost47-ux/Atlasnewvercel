"""Fast setup probe: reaction + continuation + preemptive candidate."""
import argparse, json, sys
from collections import Counter, defaultdict
import numpy as np, pandas as pd
from fast_parity import simulate, metrics
from trading_engine.level_geometry import (build_level_reaction,
    build_continuation, build_candidate, apply as final_geometry)

def atr(df,n=14):
    h,l,c=(df[x].to_numpy(float) for x in ("high","low","close"))
    tr=np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))
    out=np.zeros(len(df)); out[1:]=pd.Series(tr).rolling(n,min_periods=1).mean().to_numpy(); return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--days",nargs="*",default=["2026-11-18"]); ap.add_argument("--step",type=int,default=1); ap.add_argument("--out",default="probe_out/setups.json"); ap.add_argument("--builders",default="reaction,continuation,candidate")
    a=ap.parse_args(); df=pd.read_csv("probe_data/q4_2026/XAUUSD_15min.csv"); df["datetime"]=pd.to_datetime(df["datetime"],utc=True); df["atr"]=atr(df)
    df["ema20"]=df.close.ewm(span=20,adjust=False).mean(); df["ema50"]=df.close.ewm(span=50,adjust=False).mean()
    H,L,C=(df[x].to_numpy(float) for x in ("high","low","close")); rows=[]; seen=set(); builders=[x.strip() for x in a.builders.split(",") if x.strip()]; rejects=Counter()
    for day in a.days:
        pos=np.flatnonzero(df.datetime.dt.strftime("%Y-%m-%d").to_numpy()==day); end=pos[-1]
        if not len(pos): continue
        for i in range(int(pos[0]),int(end)+1,a.step):
            c=float(C[i]); e20=float(df.ema20.iloc[i]); e50=float(df.ema50.iloc[i])
            reg=("TRENDING_UP" if c>e50 and e20>e50 else "TRENDING_DOWN" if c<e50 and e20<e50 else "RANGE")
            for b in builders:
                fn={"reaction":build_level_reaction,"continuation":build_continuation,"candidate":build_candidate}[b]
                tr=fn(df,i,reg,"")
                if not tr: continue
                _orig=tr
                tr=final_geometry(tr,df,i)
                if not tr:
                    rejects[str(_orig.get("_geom_reject","?"))]+=1
                    continue
                key=(day,b,tr["direction"],round(float(tr["entry_price"]),1),round(float(tr["stop_loss"]),1))
                if key in seen: continue
                seen.add(key)
                r=simulate(i,tr["direction"],tr["entry_price"],tr["stop_loss"],tr["take_profit"],H[:end+1],L[:end+1],C[:end+1],ledger_window=8,kind=tr.get("execution_type"))
                risk=abs(float(tr["entry_price"])-float(tr["stop_loss"])); heat=float(r.get("mae") or 0)/risk if risk>0 else 0
                rows.append(dict(day=day,bar=i,time=str(df.datetime.iloc[i]),builder=b,reg=reg,direction=tr["direction"],path=tr.get("setup_path"),kind=tr.get("execution_type"),entry=tr["entry_price"],sl=tr["stop_loss"],tp=tr["take_profit"],rr=tr.get("structural_rr"),outcome=r.get("outcome"),reason=r.get("reason"),pnl=r.get("pnl"),fill_delay=r.get("fill_delay"),mfe=r.get("mfe"),mae=r.get("mae"),heat=round(heat,2),mode=tr.get("entry_reason"),expected=tr.get("expected_pullback")))
    print(json.dumps({"signals":len(rows),"by_builder":{b:dict(Counter(r["outcome"] or "?" for r in rows if r["builder"]==b)) for b in builders},"by_day":{d:dict(Counter(r["outcome"] or "?" for r in rows if r["day"]==d)) for d in a.days},"metrics":metrics(rows),"fill_rate":round(sum(1 for r in rows if r["outcome"]!="MISSED")/max(1,len(rows))*100,1),"avg_heat":round(float(np.mean([r["heat"] for r in rows if r["outcome"] not in ("MISSED",)]) or 0),2),"med_heat":round(float(np.median([r["heat"] for r in rows if r["outcome"] not in ("MISSED",)]) or 0),2),"rejects":dict(rejects)},indent=1,default=str))
    import pathlib; pathlib.Path(a.out).write_text(json.dumps(rows,indent=1,default=str))
    for r in rows[:12]: print(r)

if __name__=="__main__": main()