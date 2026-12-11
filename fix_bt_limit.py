"""Fix limit fill simulation in backtest."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('micro_bt_fix.py', 'r', encoding='utf-8') as f:
    bt_code = f.read()

# Replace the trade simulation to handle LIMIT orders
old_sim = """        outcome, bars_held, mfe, mae = 'OPEN', 0, 0.0, 0.0
        for j in range(bar_idx + 1, len(df)):
            bars_held += 1
            bh, bl = df['high'].iloc[j], df['low'].iloc[j]
            if d == 'LONG':
                mfe = max(mfe, (bh - ep) / risk if risk > 0 else 0)
                mae = max(mae, (ep - bl) / risk if risk > 0 else 0)
                if bl <= sl: outcome = 'SL'; break
                if bh >= tp: outcome = 'TP'; break
            else:
                mfe = max(mfe, (ep - bl) / risk if risk > 0 else 0)
                mae = max(mae, (bh - ep) / risk if risk > 0 else 0)
                if bh >= sl: outcome = 'SL'; break
                if bl <= tp: outcome = 'TP'; break
        if outcome == 'OPEN': outcome = 'EOD'"""

new_sim = """        is_limit = trade.get('is_limit_order', False)
        filled = not is_limit
        actual_entry = ep
        actual_sl = sl
        actual_tp = tp
        actual_risk = risk
        actual_rr = rr

        outcome, bars_held, mfe, mae = 'OPEN', 0, 0.0, 0.0
        for j in range(bar_idx + 1, min(bar_idx + 30, len(df))):
            bars_held += 1
            bh, bl = df['high'].iloc[j], df['low'].iloc[j]

            if not filled:
                if d == 'LONG' and bl <= ep:
                    filled = True
                    actual_entry = ep
                    actual_risk = abs(ep - actual_sl)
                    actual_rr = abs(actual_tp - ep) / actual_risk if actual_risk > 0 else 0
                elif d == 'SHORT' and bh >= ep:
                    filled = True
                    actual_entry = ep
                    actual_risk = abs(actual_sl - ep)
                    actual_rr = abs(ep - actual_tp) / actual_risk if actual_risk > 0 else 0
                if not filled and bars_held > 10:
                    outcome = 'MISSED'
                    break
                continue

            if d == 'LONG':
                mfe = max(mfe, (bh - actual_entry) / actual_risk if actual_risk > 0 else 0)
                mae = max(mae, (actual_entry - bl) / actual_risk if actual_risk > 0 else 0)
                if bl <= actual_sl: outcome = 'SL'; break
                if bh >= actual_tp: outcome = 'TP'; break
            else:
                mfe = max(mfe, (actual_entry - bl) / actual_risk if actual_risk > 0 else 0)
                mae = max(mae, (bh - actual_entry) / actual_risk if actual_risk > 0 else 0)
                if bh >= actual_sl: outcome = 'SL'; break
                if bl <= actual_tp: outcome = 'TP'; break
        if outcome == 'OPEN': outcome = 'EOD'
        ep = actual_entry; sl = actual_sl; tp = actual_tp; risk = actual_risk; rr = actual_rr"""

if old_sim in bt_code:
    bt_code = bt_code.replace(old_sim, new_sim, 1)
    print('OK: backtest LIMIT fill simulation added')
else:
    print('FAIL: backtest simulation block not found')

with open('micro_bt_fix.py', 'w', encoding='utf-8') as f:
    f.write(bt_code)
