import sys; sys.path.insert(0,"tests")
from test_level_geometry import _aged
from trading_engine.entry_style import _atr
from trading_engine.ocl import zones
from trading_engine.level_geometry import build_level_reaction
from trading_engine.left_look import levels_at
df=_aged((100.08,100.25,99.90,99.99,1.0)); i=len(df)-1; a=_atr(df,i); print("atr",a)
for z in zones(df,i,a): print(z["formed"],z["direction"],z["zone_bot"],z["zone_top"],z["near"],z["touches"],z["used"],z.get("reason"))
print("levels",[(round(l["price"],2),l["kinds"],l["bar"]) for l in levels_at(df,i,a)])
print(build_level_reaction(df,i,"TRENDING_DOWN",""))