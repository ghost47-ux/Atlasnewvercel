"""Check if av_zone_hot throws error."""
import sys; sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, '.')
from trading_engine.state_memory import MarketMemory

mem = MarketMemory()
try:
    result = mem.av_zone_hot("SHORT", 4228.84, bar=320)
    print(f'av_zone_hot result: {result}')
except Exception as e:
    print(f'av_zone_hot ERROR: {e}')
    import traceback
    traceback.print_exc()

# Check if the method exists
print(f'Has av_zone_hot: {hasattr(mem, "av_zone_hot")}')
print(f'Has _av_zone_history: {hasattr(mem, "_av_zone_history")}')
