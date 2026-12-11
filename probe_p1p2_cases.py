"""Focused P1/P2 probe: exact backtest trades through production geometry."""
import json, warnings, io
from contextlib import redirect_stdout
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
warnings.filterwarnings("ignore")
_R=None; _H=None; _L=None; _C=None; _D=None
def init():
 global _R,_H,_L,_C,_D
 from probe_replay import _load_raw,_sim_inputs
 _R=_load_raw("probe_data/q4_2026"); _H,_L,_C,_O,_D=_sim_inputs(_R)
def run(job):
 n,t=job
 from trading_engine.live_context import prepare_live_context
 from trading_engine.level_geometry import apply
 from fast_parity import simulate
 tsig=pd.Timestamp(t["bar_time"]); d15=_R["15min"].reset_index(drop=True); d15["datetime"]=pd.to_datetime(d15["datetime"],utc=True)
 g=int(d15.index[d15.datetime==tsig][0]); day_end=int(d15.index[d15.datetime.dt.strftime("%Y-%m-%d")==t["_day"]][-1])
 with redirect_stdout(io.StringIO()):
  df,htf=prepare_live_context(_R["15min"],_R["1h"],_R["4h"],_R["5min"],as_of=tsig)
 i=len(df)-1
 tr={"direction":t["direction"],"entry_price":t["entry_price"],"stop_loss":t["stop_loss"],"take_profit":t["take_profit"],"execution_type":t.get("execution_type") or "LIMIT","setup_path":t["setup_path"],"bar_idx":i,"expected_pullback":"","position_size":1.0,"_level_locked":True}
 o=apply(tr,df,i)
 if not o: return n,dict(old=t,reject=tr.get("_geom_reject"))
 kind=(o.get("execution_type") or "LIMIT").upper()
 sim=simulate(g,o["direction"],float(o["entry_price"]),float(o["stop_loss"]),float(o["take_profit"]),_H[:day_end+1],_L[:day_end+1],_C[:day_end+1],ledger_window=8,kind=kind)
 return n,dict(old=t,new={k:o.get(k) for k in ("entry_price","stop_loss","take_profit","execution_type","order_mode","level_geometry","structural_rr")},sim=sim)
def main():
 ts=json.load(open("probe_out/research_audit/research.json"))["trades"]
 ids=[2,6,9,10,11,13,15,16,19,23,24,25,27]
 out={}
 with ProcessPoolExecutor(max_workers=6,initializer=init) as ex:
  futs=[ex.submit(run,(n,ts[n])) for n in ids]
  for f in as_completed(futs):
   n,r=f.result(); out[n]=r
 open("probe_out/p1p2_probe.json","w").write(json.dumps(out,indent=1,default=str))
 for n in ids:
  r=out[n]; t=r["old"]; print("\n",n,t["_day"],t["bar_time"][11:16],t["setup_path"],"OLD",round(t["entry_price"],1),round(t["stop_loss"],1),round(t["take_profit"],1))
  if r.get("reject"): print("  REJECT",r["reject"]); continue
  q=r["new"]; print("  NEW",round(q["entry_price"],1),round(q["stop_loss"],1),round(q["take_profit"],1),q["execution_type"],q.get("order_mode"))
  s=r["sim"]; print("  SIM",s.get("outcome"),round(s.get("pnl") or 0,2),"entry",s.get("fill_price"),"exit",s.get("exit_price"),"bars",s.get("bars_held"))
if __name__=="__main__": main()