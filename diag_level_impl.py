import io, json, warnings
from contextlib import redirect_stdout
import pandas as pd
warnings.filterwarnings("ignore")
from probe_replay import _load_raw
from trading_engine.live_context import prepare_live_context, last_registry
from trading_engine.opportunity import select_daily_trade
from trading_engine.state_memory import MarketMemory
from trading_engine.config import PERCEPTION as PCFG
raw=_load_raw("probe_data/q4_2026")
as_of=pd.Timestamp("2026-11-18 09:00:00",tz="UTC")
ctx=prepare_live_context(raw["15min"],raw["1h"],raw["4h"],raw["5min"],as_of=as_of)
df,htf=ctx; i=len(df)-1
recs=[dict(bar_idx=j,bar_time=df["datetime"].iloc[j],main_regime=str(df["main_regime"].iloc[j]),sub_classifier=str(df["sub_classifier"].iloc[j]),regime_score=float(df["regime_score"].iloc[j]),session_label=str(df["session_label"].iloc[j]) if "session_label" in df.columns else "default") for j in range(len(df)) if j>=max(int(PCFG["warmup_bars"]),8)]
med=float(htf.iloc[-96:].median())
t=select_daily_trade(day_records=recs,df=df,htf_slope_pct=med,analysis_bar_idx=i,memory=MarketMemory(),registry=last_registry())
print("bar",df.datetime.iloc[i],"close",df.close.iloc[i],"atr",df.atr.iloc[i])
if t is None: print("NO TRADE")
else:
  from trading_engine.level_geometry import apply as _lg, _fresh_candidates, _level_geometry_for
  print("CAND",[(round(s,2),z.get("zone_bot"),z.get("zone_top"),z.get("touches"),z.get("used")) for s,z in _fresh_candidates(t,df,i,float(df.atr.iloc[i]))])
  from trading_engine.ocl import zones as _z
  print("OCL",[(round(z["zone_bot"],2),round(z["zone_top"],2),z["touches"],z["used"],z["reason"],z["direction"]) for z in _z(df,i,float(df.atr.iloc[i]))])
  t2=_lg(t,df,i)
  print("GEOM",t2.get("level_geometry") if t2 else None, t2.get("entry_price") if t2 else None, t2.get("stop_loss") if t2 else None, t2.get("position_size") if t2 else None)
  for k in ("direction","setup_path","entry_price","stop_loss","take_profit","execution_type","entry_kind","structural_rr","key_level","fresh_level","ocl_zone","play_notes","path_note","reprice_note","stop_diagnosis","trader_read","level_reach_atr","room_r","first_obstacle"): print(k,"=",t.get(k))
  print("ALL_KEYS",sorted(t.keys()))