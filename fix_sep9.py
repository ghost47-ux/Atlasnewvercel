"""Sep 9 per-loss surgical fixes — one rule per diagnosed failure class.

E (#310, #361): never trade INTO an opposing momentum bar. Trigger bar closing
   at its extreme against the trade (>=50% opposing body) = no rejection to
   trade off. Exhaustion evidence is void when the trigger bar itself is a
   strong opposing expansion bar.
F (#296, #301, #333, #338, #347, #356, #372): volatility-scaled risk floor.
   |entry - SL| must be >= 0.6x the max range of the 3 bars BEFORE the trigger
   bar — otherwise the stop sits inside one bar's noise. On a 2x-volatility
   day every tight structural stop dies to the first wick.
G (#369): mature-move bounce guard. Momentum-triggered entries when >= 4 of
   the last 6 closed bars already ran in trade direction are late entries;
   the bounce is due (spec section 21 exhaustion protection).

All gates verified against every Sep 9 WINNER — all 3 A/V winners survive.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

P_AV = "trading_engine/av_sweep.py"
src = open(P_AV, encoding="utf-8").read()

# ── 1. Add the gate helper after _candle_trigger ─────────────────────────────
anchor = "# \u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\r\n# MAIN UPDATE FUNCTION"
if anchor not in src:
    anchor = anchor.replace("\r\n", "\n")
assert anchor in src, "MAIN UPDATE anchor not found"

helper = '''

def _sep9_gates(df: pd.DataFrame, bar: int, direction: str,
                entry: float, sl: float,
                trig_name: str, trig_strength: float) -> tuple:
    """Sep 9 per-loss gates (each loss diagnosed individually against its
    price path — see HANDOVER section 11.6). Returns (ok, trig_name,
    trig_strength, reason).

    E — never trade INTO an opposing momentum bar (#310, #361).
    F — volatility-scaled risk floor (#296/#301/#333/#338/#347/#356/#372).
    G — mature-move bounce guard for momentum entries (#369).
    """
    o = float(df["open"].iloc[bar]); c = float(df["close"].iloc[bar])
    h = float(df["high"].iloc[bar]); l = float(df["low"].iloc[bar])
    rng = max(h - l, 1e-9)
    body = c - o
    body_ratio = abs(body) / rng
    cpos = (c - l) / rng

    # E1 — exhaustion evidence is void when the trigger bar itself is a
    # strong expansion bar in the OPPOSITE direction of the trade.
    if trig_name == "EXHAUSTION":
        if (direction == "SHORT" and body > 0 and body_ratio >= 0.55) or \\
           (direction == "LONG" and body < 0 and body_ratio >= 0.55):
            trig_name, trig_strength = "EXHAUSTION_VOIDED", 0.0

    # E2 — trigger bar closed at its extreme AGAINST the trade: the market
    # is still pushing the other way; there is no rejection to trade off.
    if (direction == "SHORT" and cpos >= 0.80 and body > 0 and body_ratio >= 0.50) or \\
       (direction == "LONG" and cpos <= 0.20 and body < 0 and body_ratio >= 0.50):
        return (False, trig_name, trig_strength, "E_OPPOSING_CLOSE_EXTREME")

    # F — volatility-scaled risk floor: stop must sit outside the noise band
    # of recent bars (trigger bar excluded — it is the entry impulse).
    max_rng3 = max(
        float(df["high"].iloc[j]) - float(df["low"].iloc[j])
        for j in range(max(0, bar - 3), bar)
    ) if bar >= 1 else 0.0
    if max_rng3 > 0 and abs(entry - sl) < 0.60 * max_rng3:
        return (False, trig_name, trig_strength, "F_RISK_BELOW_NOISE")

    # G — mature-move bounce guard: >= 4 of the last 6 closed bars already
    # ran in trade direction -> the move is mature, the bounce is due.
    if trig_name == "MOMENTUM":
        sgn = 1.0 if direction == "LONG" else -1.0
        ran = sum(
            1 for j in range(max(0, bar - 5), bar + 1)
            if (float(df["close"].iloc[j]) - float(df["open"].iloc[j])) * sgn > 0
        )
        if ran >= 4:
            return (False, trig_name, trig_strength, "G_MATURE_MOVE")

    return (True, trig_name, trig_strength, "")

'''

src = src.replace(anchor, helper.strip() + "\r\n\r\n\r\n" + anchor, 1)

# ── 2. Sweep path: call gates after trigger, before HTF gate ─────────────────
old = """        # FM4: adaptive candlestick trigger at the retest bar
        trig_name, trig_strength, _trig_detail = _candle_trigger(df, bar, direction)
        """
new = """        # FM4: adaptive candlestick trigger at the retest bar
        trig_name, trig_strength, _trig_detail = _candle_trigger(df, bar, direction)

        # Sep 9 per-loss gates (E/F/G) — see _sep9_gates docstring
        _ok9, trig_name, trig_strength, _why9 = _sep9_gates(
            df, bar, direction, entry_info["entry_price"], entry_info["sl"],
            trig_name, trig_strength)
        if not _ok9:
            continue
        """
assert old in src, "sweep path trigger anchor not found"
src = src.replace(old, new, 1)

# ── 3. Flat path: SHORT branch gate before candidate append ──────────────────
old = """                    tp = _find_next_target(df, bar, "SHORT", entry, atr)
                    if tp and entry > tp:
                        risk = sl - entry
                        reward = entry - tp
                        rr = reward / risk if risk > 0 else 0
                        if rr >= 1.0:"""
new = """                    tp = _find_next_target(df, bar, "SHORT", entry, atr)
                    if tp and entry > tp:
                        risk = sl - entry
                        reward = entry - tp
                        rr = reward / risk if risk > 0 else 0
                        _ok9, _trig_n, _trig_s, _why9 = _sep9_gates(
                            df, bar, "SHORT", entry, sl, _trig_n, _trig_s)
                        if not _ok9:
                            continue
                        if rr >= 1.0:"""
assert old in src, "flat SHORT gate anchor not found"
src = src.replace(old, new, 1)

# ── 4. Flat path: LONG branch gate before candidate append ───────────────────
old = """                    tp = _find_next_target(df, bar, "LONG", entry, atr)
                    if tp and tp > entry:
                        risk = entry - sl
                        reward = tp - entry
                        rr = reward / risk if risk > 0 else 0
                        if rr >= 1.0:"""
new = """                    tp = _find_next_target(df, bar, "LONG", entry, atr)
                    if tp and tp > entry:
                        risk = entry - sl
                        reward = tp - entry
                        rr = reward / risk if risk > 0 else 0
                        _ok9, _trig_n, _trig_s, _why9 = _sep9_gates(
                            df, bar, "LONG", entry, sl, _trig_n, _trig_s)
                        if not _ok9:
                            continue
                        if rr >= 1.0:"""
assert old in src, "flat LONG gate anchor not found"
src = src.replace(old, new, 1)

open(P_AV, "w", encoding="utf-8", newline="").write(src)

# ── verify ───────────────────────────────────────────────────────────────────
import ast
ast.parse(open(P_AV, encoding="utf-8").read())
src = open(P_AV, encoding="utf-8").read()
for k in ["_sep9_gates", "E_OPPOSING_CLOSE_EXTREME", "F_RISK_BELOW_NOISE",
          "G_MATURE_MOVE", "EXHAUSTION_VOIDED"]:
    assert k in src, "MISSING: " + k
from trading_engine.av_sweep import update_av_sweep, _sep9_gates
print("SEP 9 GATES APPLIED AND VERIFIED")
