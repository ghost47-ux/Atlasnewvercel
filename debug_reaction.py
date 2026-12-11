import pandas as pd,numpy as np
from trading_engine.entry_style import _atr
from trading_engine.ocl import zones
from trading_engine.level_geometry import build_level_reaction,apply
df=pd.read_csv("probe_data/q4_2026/XAUUSD_15min.csv"); df["datetime"]=pd.to_datetime(df["datetime"],utc=True)
for t in ["2026-11-16 14:00","2026-11-16 14:45","2026-11-16 09:00","2026-11-16 17:15"]:
 i=int(np.flatnonzero(df.datetime.dt.strftime("%Y-%m-%d %H:%M")==t)[0]); a=float(_atr(df,i)); c=float(df.close.iloc[i])
 print("\n",t,"i",i,"O/H/L/C",[round(float(df[x].iloc[i]),2) for x in ("open","high","low","close")],"atr",round(a,2),"close",c)
 for z in zones(df,i,a):
  if z["touches"]<=1 and not z["used"] and abs(float(z["near"])-c)<1.2*a:
   print("  ",z["side"],z["direction"],"formed",z["formed"],"zone",round(z["zone_bot"],2),round(z["zone_top"],2),"near",round(z["near"],2),"far",round(z["far"],2),"touch",z["touches"],z["reason"])
 tr=build_level_reaction(df,i,"TRENDING_DOWN" if t.endswith("14:00") else "TRENDING_UP" if t.endswith("14:45") else "TRENDING_DOWN" if t.endswith("09:00") else "RANGE","")
 print("  built",tr)
 if tr: print("  applied",apply(tr,df,i))