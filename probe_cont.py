"""Fast continuation-only probe: count and simulate every candidate."""
import json, sys
from collections import Counter
import pandas as pd, numpy as np
from fast_parity import simulate, metrics
from trading_engine.level_geometry import build_continuation

def atr(df,n=14):
    h,l,c=(df[x].to_numpy(float) for x in ("high","low","close"))
    tr=np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))
    out=np.zeros(len(df)); out[1:]=pd.Series(tr).rolling(n,min_periods=1).mean().to_numpy(); return out

def main():
    days=sys.argv[1:] or ["2026-11-18"]
    df=pd.read_csv("probe_data/q4_2026/XAUUSD_15min.csv")
    df["datetime"]=pd.to_datetime(df["datetime"],utc=True); df["atr"]=atr(df)
    H,L,C=(df[x].to_numpy(float) for x in ("high","low","close"))
    rows=[]
    for day in days:
        pos=np.flatnonzero(df["datetime"].dt.strftime("%Y-%m-%d").to_numpy()==day)
        if not len(pos): continue
        end=pos[-1]
        for i in pos:
            tr=build_continuation(df,i,"TRENDING_DOWN" if df.close.iloc[i]<df.close.iloc[max(0,i-8)] else "TRENDING_UP","")
            if not tr: continue
            r=simulate(i,tr["direction"],tr["entry_price"],tr["stop_loss"],tr["take_profit"],H[:end+1],L[:end+1],C[:end+1],ledger_window=8,kind=tr["execution_type"])
            rows.append(dict(day=day,time=str(df.datetime.iloc[i]),**{k:tr.get(k) for k in ("direction","execution_type","entry_price","stop_loss","take_profit","structural_rr")},**r))
    # dedup same level/direction, keep first decision
    seen=set(); out=[]
    for r in rows:
        key=(r["day"],r["direction"],round(float(r["entry_price"]),1),round(float(r["stop_loss"]),1))
        if key in seen: continue
        seen.add(key); out.append(r)
    print(json.dumps({"candidates":len(rows),"dedup":len(out),"by_day":dict(Counter(r["day"] for r in out)),"outcomes":dict(Counter((r.get("outcome") or "?") for r in out)),"metrics":metrics(out)},indent=1,default=str))
    print(json.dumps(out[:8],indent=1,default=str))

if __name__=="__main__": main()