import pandas as pd
from tests.test_level_geometry import _df, _short_trade
from trading_engine.level_geometry import _fresh_candidates,_level_geometry_for,apply
df=_df((100.1,100.1,99.7,99.8,1.0)); i=len(df)-1; a=float(df.atr.iloc[i])
print("a",a,"close",df.close.iloc[i])
for s,z in _fresh_candidates(_short_trade(),df,i,a):
    print(z.get("zone_bot"),z.get("zone_top"),z.get("touches"),z.get("used"),"geom",_level_geometry_for(_short_trade(),df,i,a,z))
print(apply(_short_trade(),df,i))