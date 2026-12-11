import pandas as pd, numpy as np
from trading_engine.level_geometry import _atr, build_continuation
df=pd.read_csv("probe_data/q4_2026/XAUUSD_15min.csv"); df["datetime"]=pd.to_datetime(df["datetime"],utc=True)
h,l,c,o=[df[x].to_numpy(float) for x in ("high","low","close","open")]
tr=pd.concat([df.high-df.low,(df.high-df.close.shift()).abs(),(df.low-df.close.shift()).abs()],axis=1).max(axis=1); df["atr"]=tr.rolling(14,min_periods=1).mean()
pos=np.flatnonzero(df["datetime"].dt.strftime("%Y-%m-%d").to_numpy()=="2026-11-18")
from collections import Counter
cnt=Counter()
for i in pos:
    a=df.atr.iloc[i]; net=c[i]-c[i-3]
    if abs(net)<0.7*a: continue
    cnt["net"]+=1; d="LONG" if net>0 else "SHORT"; s=1 if d=="LONG" else -1
    rng=max(h[i]-l[i],1e-9); body=abs(c[i]-o[i]); loc=(c[i]-l[i])/rng
    if body<0.3*rng: continue
    cnt["body"]+=1
    if d=="LONG" and (c[i]<=c[i-1] or loc<0.58): continue
    if d=="SHORT" and (c[i]>=c[i-1] or loc>0.42): continue
    cnt["close"]+=1
    origin=min(l[i-4:i+1]) if d=="LONG" else max(h[i-4:i+1]); run=(c[i]-origin)*s
    if not (0.55*a<=run<=2.2*a): continue
    cnt["run"]+=1
    if build_continuation(df,i,"TRENDING_UP" if d=="LONG" else "TRENDING_DOWN",""): cnt["built"]+=1
print(cnt)