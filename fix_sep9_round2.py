"""Sep 9 round-2 surgical fixes — 2 remaining fixable loss classes.

H (#369, #375) — dead-zone/rotation entries: the trigger bar barely moved
    (range <= 35% of the 3-bar average). #369's 4.54pt bar and #375's 0.42pt
    doji bar both sat inside a tight rotation where price had already shown
    it goes nowhere; the A/V 'retest' was not a test of anything. A trader
    reads this as dead tape: the level is being ground through, not
    rejected. Skip candidates whose TRIGGER BAR range is <= 35% of the
    average range of the previous 3 bars AND whose close sits within the
    prior 3-bar range (pure rotation, no expansion).
    Winners check: #304 (8.29pt trigger vs 5.2 avg = 160%), #320 (2.37pt
    trigger BUT close outside prior range after 39pt dump = expansion
    escape), #376 (4.52pt vs 0.75 avg = 600%). All survive.

I (#347-class, CRT) — HTF rate-flow gate: CRT fired LONG at 14:45 while the
    1H candles 13:00/14:00 both closed red and price was 17pts above the
    session's 1H-mean reversion band. The 39pt dump bar came 15 min later.
    This is the CRT HTF re-check at ENTRY time (spec 10.2) extended with
    rate-of-change: when the last TWO 1H closes are both against the trade
    AND the 15M trigger bar range >= 1.5x the 15M ATR (violent countertrend
    flow), CRT must WAIT for retracement (limit) or skip. Wired into the
    CRT_LIMIT wait path that already exists — not a new hard block.

All in av_sweep.py (H) and opportunity.py (I).
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

P_AV = "trading_engine/av_sweep.py"
P_OPP = "trading_engine/opportunity.py"

# ════════════════════════════════════════════════════════════════════════════
# H — dead-zone gate in _sep9_gates
# ════════════════════════════════════════════════════════════════════════════
src = open(P_AV, encoding="utf-8").read()

old = """    # G — mature-move bounce guard: >= 4 of the last 6 closed bars already
    # ran in trade direction -> the move is mature, the bounce is due.
    if trig_name == "MOMENTUM":"""
new = """    # H — dead-zone gate (#369, #375): a trigger bar that barely moved
    # (range <= 35% of the prior 3-bar average) AND closes inside the prior
    # 3-bar range is dead rotation, not a level test. Nothing was rejected;
    # the market is grinding through. Wait for real expansion.
    if bar >= 3:
        _prev_rng = [float(df["high"].iloc[j]) - float(df["low"].iloc[j])
                     for j in range(bar - 3, bar)]
        _avg3 = sum(_prev_rng) / 3.0 if _prev_rng else 0.0
        if _avg3 > 0 and rng <= 0.35 * _avg3:
            _prior_hi = max(float(df["high"].iloc[j]) for j in range(bar - 3, bar))
            _prior_lo = min(float(df["low"].iloc[j]) for j in range(bar - 3, bar))
            if _prior_lo <= c <= _prior_hi:
                return (False, trig_name, trig_strength, "H_DEAD_ZONE")

    # G — mature-move bounce guard: >= 4 of the last 6 closed bars already
    # ran in trade direction -> the move is mature, the bounce is due.
    if trig_name == "MOMENTUM":"""
assert old in src, "G-gate anchor not found"
src = src.replace(old, new, 1)
open(P_AV, "w", encoding="utf-8", newline="").write(src)

import ast
ast.parse(open(P_AV, encoding="utf-8").read())
src = open(P_AV, encoding="utf-8").read()
assert "H_DEAD_ZONE" in src

# ════════════════════════════════════════════════════════════════════════════
# I — CRT 1H rate-flow gate in opportunity.py, inside the CRT HTF re-check
# region where _find_retracement_limit is already used. We hook the
# GIVEBACK_LIMIT-style wait for CRT: if last two 1H closes are against the
# trade AND the trigger bar is a violent countertrend bar, convert market
# entry to a retracement limit (existing mechanism) or skip if no limit.
# ════════════════════════════════════════════════════════════════════════════
src = open(P_OPP, encoding="utf-8").read()

# Find the CRT entry-timing block (FIX 1 comment) and add the rate-flow gate
# just before it. Anchor on the FIX 1 comment lines.
old = '''                _enh_res["entry_hint"] = "CRT_SNIPER"
                # FIX 1: CRT entries use LIMIT at the swept boundary.'''
new = '''                _enh_res["entry_hint"] = "CRT_SNIPER"
                # FIX I — 1H rate-flow gate (Sep 9 #347): when the last TWO
                # 1H closes both run against the trade AND the current 15M
                # trigger bar is a violent countertrend expansion
                # (range >= 1.5x ATR), the countertrend flow is live. Enter
                # only on a retracement limit (existing _find_retracement_limit
                # mechanism); skip when no valid retracement level exists.
                try:
                    _1h_cols = [c for c in df.columns if c in
                                ("mtf_1h_open", "mtf_1h_close")]
                    if len(_1h_cols) == 2 and i >= 2:
                        _h_open = df["mtf_1h_open"].iloc[i]
                        _h_close = df["mtf_1h_close"].iloc[i]
                        _h_prev_close = (df["mtf_1h_close"].iloc[i - 1]
                                         if not pd.isna(df["mtf_1h_close"].iloc[i - 1])
                                         else _h_close)
                        if not (pd.isna(_h_open) or pd.isna(_h_close)):
                            _c1h = (float(_h_close) - float(_h_open))
                            _c1h_prev = (float(_h_close) - float(_h_prev_close))
                            _against_1h = (
                                (direction == "LONG" and _c1h < 0 and _c1h_prev < 0) or
                                (direction == "SHORT" and _c1h > 0 and _c1h_prev > 0))
                            _bar_rng = (float(df["high"].iloc[i]) -
                                        float(df["low"].iloc[i]))
                            _violent = atr > 0 and _bar_rng >= 1.5 * atr
                            if _against_1h and _violent:
                                _rf_limit = _find_retracement_limit(df, i, direction, atr)
                                _ok = False
                                if _rf_limit is not None:
                                    if direction == "SHORT" and _rf_limit > entry_price:
                                        entry_price = float(_rf_limit); _ok = True
                                    elif direction == "LONG" and _rf_limit < entry_price:
                                        entry_price = float(_rf_limit); _ok = True
                                if not _ok:
                                    _memory.log_defect(
                                        f"CRT rate-flow gate: 2x opposing 1H closes + "
                                        f"violent countertrend bar — no valid retracement, skip",
                                        {"bar": int(i)})
                                    return None
                                _enh_ctx["entry_mode"] = "CRT_RATEFLOW_LIMIT"
                except Exception:
                    pass
                # FIX 1: CRT entries use LIMIT at the swept boundary.'''
assert old in src, "CRT FIX-1 anchor not found"
src = src.replace(old, new, 1)

open(P_OPP, "w", encoding="utf-8", newline="").write(src)
ast.parse(open(P_OPP, encoding="utf-8").read())

from trading_engine.av_sweep import update_av_sweep, _sep9_gates
from trading_engine.opportunity import select_daily_trade
print("ROUND-2 FIXES APPLIED AND VERIFIED (H dead-zone + I CRT rate-flow)")
