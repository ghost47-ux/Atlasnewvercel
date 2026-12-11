"""Fix SBR/RBS missing op variable."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/key_level_registry.py', 'r', encoding='utf-8') as f:
    code = f.read()

old = '    def _detect_sbr_rbs(self, df: pd.DataFrame, i: int, atr: float) -> None:\n        """Detect SBR/RBS: body-close through an existing A/V level flips its role."""\n        cl = df["close"].to_numpy(float)'
new = '    def _detect_sbr_rbs(self, df: pd.DataFrame, i: int, atr: float) -> None:\n        """Detect SBR/RBS: body-close through an existing A/V level flips its role."""\n        cl = df["close"].to_numpy(float)\n        op = df["open"].to_numpy(float)'

if old in code:
    code = code.replace(old, new, 1)
    print('OK: op variable added to _detect_sbr_rbs')
else:
    print('FAIL: string not found')

with open('trading_engine/key_level_registry.py', 'w', encoding='utf-8') as f:
    f.write(code)
