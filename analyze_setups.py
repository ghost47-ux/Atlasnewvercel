import json,glob,statistics
from collections import Counter,defaultdict
rows=[]
for f in glob.glob("probe_out/setups_2026*.json"): rows+=json.load(open(f))
for b in ("reaction","continuation","candidate"):
    s=[r for r in rows if r["builder"]==b]; f=[r for r in s if r["outcome"]!="MISSED"]; w=[r for r in f if r["outcome"]=="TP"]
    print(b,"n",len(s),"fills",len(f),"wins",len(w),"wr",round(100*len(w)/max(1,len(f)),1),"pnl",round(sum(r["pnl"] or 0 for r in f),2),"heat_med",round(statistics.median([r["heat"] for r in f]) if f else 0,2),"heat_avg",round(statistics.mean([r["heat"] for r in f]) if f else 0,2),"rr_med",round(statistics.median([r["rr"] for r in s]) if s else 0,2))
    for reg,grp in __import__("itertools").groupby(sorted(f,key=lambda x:x["reg"]),key=lambda x:x["reg"]):
        g=list(grp); print("  ",reg,len(g),sum(1 for x in g if x["outcome"]=="TP"))
print("--- reaction rows")
for r in [x for x in rows if x["builder"]=="reaction"][:20]: print(r["day"],r["time"][11:16],r["reg"],r["direction"],r["entry"],r["sl"],r["tp"],r["rr"],r["outcome"],r["heat"],r["mode"])