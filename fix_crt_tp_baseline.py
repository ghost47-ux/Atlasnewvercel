"""Add CRT structural look-left TP to the BASELINE path where CRT_RANGE trades fire."""
import sys
sys.stdout.reconfigure(encoding='utf-8')

with open('trading_engine/opportunity.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Insert the CRT look-left TP right after _setup_path is set for CRT_RANGE
old = '''            _setup_path = "CRT_RANGE" if _geo.get("source") == "CRT" else "RANGE_FILL"
            if _enh_res is None:
                _enh_res = {}
            if _geo.get("source") == "CRT":
                _enh_res["entry_hint"] = "CRT_SNIPER"
            else:
                _enh_res["entry_hint"] = "RANGE_FILL"


    # Narrative labels'''

new = '''            _setup_path = "CRT_RANGE" if _geo.get("source") == "CRT" else "RANGE_FILL"
            if _enh_res is None:
                _enh_res = {}
            if _geo.get("source") == "CRT":
                _enh_res["entry_hint"] = "CRT_SNIPER"
            else:
                _enh_res["entry_hint"] = "RANGE_FILL"

            # ── CRT STRUCTURAL LOOK-LEFT TP (predominant for CRT_RANGE) ────
            # GAVE_BACK investigation: MFE peaks at ~9pts but TP is 20pts away.
            # Fix: look left at previous candle bodies for structural targets.
            if _setup_path == "CRT_RANGE" and i >= 5:
                _lookback_b = min(10, i)
                _sl_dist_b = abs(entry_price - sl) if np.isfinite(sl) else 0
                _body_candidates = []
                for _kb in range(max(0, i - _lookback_b), i):
                    _ob = float(df["open"].iloc[_kb])
                    _cb = float(df["close"].iloc[_kb])
                    if direction == "LONG":
                        _bt = max(_ob, _cb)
                        if _bt > entry_price and _bt < entry_price + 2.0 * atr:
                            _body_candidates.append(_bt)
                    else:
                        _bb = min(_ob, _cb)
                        if _bb < entry_price and _bb > entry_price - 2.0 * atr:
                            _body_candidates.append(_bb)
                if _body_candidates and _sl_dist_b > 0.5:
                    # Pick nearest body that gives >= 0.9R
                    _min_dist = _sl_dist_b * 0.9
                    if direction == "LONG":
                        _valid_b = [b for b in _body_candidates if (b - entry_price) >= _min_dist]
                        if _valid_b:
                            _look_tp = float(min(_valid_b, key=lambda b: b - entry_price))
                            _look_rr = (_look_tp - entry_price) / _sl_dist_b
                            if _look_rr >= 1.0:
                                tp = _look_tp
                                _enh_note += " CRT_LOOKLEFT_TP"
                    else:
                        _valid_b = [b for b in _body_candidates if (entry_price - b) >= _min_dist]
                        if _valid_b:
                            _look_tp = float(max(_valid_b, key=lambda b: entry_price - b))
                            _look_rr = (entry_price - _look_tp) / _sl_dist_b
                            if _look_rr >= 1.0:
                                tp = _look_tp
                                _enh_note += " CRT_LOOKLEFT_TP"

    # Narrative labels'''

if old in code:
    code = code.replace(old, new, 1)
    print('OK: CRT look-left TP added to BASELINE path')
else:
    print('FAIL: target block not found')
    # Try to find what's there
    import re
    m = re.search(r'_setup_path = "CRT_RANGE".*?# Narrative labels', code, re.DOTALL)
    if m:
        print(f'Found at chars {m.start()}-{m.end()}')
        print(repr(code[m.start():m.start()+200]))

with open('trading_engine/opportunity.py', 'w', encoding='utf-8') as f:
    f.write(code)

print('Done')
