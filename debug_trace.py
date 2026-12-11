import json,pandas as pd,warnings,io
warnings.filterwarnings("ignore")
from probe_replay import _load_raw,_sim_inputs
from trading_engine.live_context import prepare_live_context
from trading_engine.level_geometry import apply
from fast_parity import simulate
raw=_load_raw("probe_data/q4_2026"); H,L,C,O,DTS=_sim_inputs(raw)
dfull=raw["15min"].reset_index(drop=True); dfull["datetime"]=pd.to_datetime(dfull["datetime"],utc=True)
ts=json.load(open("probe_out/research_audit/research.json"))["trades"]
for n in [2,6,9,10,11,13,15,16,19,23,24,25,27]:
 t0=ts[n]; tsig=pd.Timestamp(t0["bar_time"]); g=int(dfull.index[dfull.datetime==tsig][0])
 df,htf=prepare_live_context(raw["15min"],raw["1h"],raw["4h"],raw["5min"],as_of=tsig)
 i=len(df)-1
 t={"direction":t0["direction"],"entry_price":t0["entry_price"],"stop_loss":t0["stop_loss"],"take_profit":t0["take_profit"],"execution_type":t0.get("execution_type") or "LIMIT","setup_path":t0["setup_path"],"bar_idx":i,"expected_pullback":"","position_size":1.0,"_level_locked":True}
 o=apply(t,df,i)
 if not o: print(n,"REJECT",t.get("_geom_reject")); continue
 kind=(o.get("execution_type") or "LIMIT").upper(); day_end=int(dfull.index[dfull.datetime.dt.strftime("%Y-%m-%d")==t0["_day"]][-1])
 sim=simulate(g,o["direction"],float(o["entry_price"]),float(o["stop_loss"]),float(o["take_profit"]),H[:day_end+1],L[:day_end+1],C[:day_end+1],ledger_window=8,kind=kind)
 print(n,t0["_day"],t0["bar_time"][11:16],t0["setup_path"],"OLD",round(t0["entry_price"],1),round(t0["stop_loss"],1),round(t0["take_profit"],1),"NEW",round(o["entry_price"],1),round(o["stop_loss"],1),round(o["take_profit"],1),kind,"sim",sim.get("outcome"),round(sim.get("pnl") or 0,2),"note",o.get("order_mode"),"|",(o.get("level_geometry") or "")[:120])