"""Remove leftover old QMR code."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/key_level_registry.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Find and remove the old QMR code that comes after the new code
# The old code starts with "            self.levels[level_id] = KeyLevel(" after the new bullish QMR block
old = """                        )
            self.levels[level_id] = KeyLevel(
                level_id=level_id,
                level_type=LevelType.QMR,
                price=float(recent[2]),
                source_tf="15M",
                formed_bar=i,
                lifecycle=LifecycleState.FRESH,
                quality=0.65,
                freshness=1.0,
                direction="SHORT",
                zone_top=float(recent[2]) + 0.15 * atr,
                zone_bot=float(recent[2]) - 0.15 * atr,
            )

        # Bullish QMR: shoulder(low) < head < shoulder(high), then break
        if (recent[2] < recent[1] and recent[2] < recent[4]
                and recent[4] < recent[5] and cl[i] > recent[3]):
            level_id = self._next_id(LevelType.QMR, "15M")"""

new = """                        )"""

if old in code:
    code = code.replace(old, new, 1)
    print('OK: old QMR code removed')
else:
    print('FAIL: old QMR code not found')

with open('trading_engine/key_level_registry.py', 'w', encoding='utf-8') as f:
    f.write(code)
