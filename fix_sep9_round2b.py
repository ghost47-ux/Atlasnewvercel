"""ROUND-2B SURGICAL FIXES for the 4 remaining Sep 9 losses.

Each fix is derived from the actual post-entry price path (see
post_entry_paths.py output) and checked against every winner so aligned
trades survive. Refine, don't remove — each gate is conditional on the
exact pattern that produced its target loss.

Losses addressed (individually diagnosed):
  #369 AV SHORT @4395.10 — bar 369 closed at 17% of range (shorting the LOW
       of a dump bar). Gate G only guarded MOMENTUM triggers; this fired via
       a different trigger. -> Extend G to all trigger names (G2).
  #375 AV SHORT @4402.13 — 5 consecutive sub-1.2pt bars vs day-ATR ~5-6:
       ABSOLUTE compression, not relative. H's 35%-relative test passed
       (0.42 vs avg3 0.67 = 63%). -> H2: absolute floor vs rolling ATR.
  #303 AV LONG @4377.15 — bought MID-pullback: bars 300-303 alternate
       red/green, trigger closed 34% (no flush yet), and the flush came the
       NEXT bar (bar 304 low 4370.57 — where the re-entry winner fired).
       -> J: unresolved-pullback gate (alternating sequence + no flush +
            entry not near recent extreme).
  #347 CRT LONG @4412.58 — two consecutive closes at 7%/1% of range after a
       14pt vertical run: distribution rejection at the top. The 39pt dump
       bar came next. The 1H rate-flow gate (I) was the wrong instrument
       (1H closes were green). -> I2: CRT entry-time distribution-rejection
       re-check (spec 10.2 refine-not-remove: converts to LIMIT below the
       rejected extreme instead of blocking).
"""
import ast

P_AV = "trading_engine/av_sweep.py"
P_OPP = "trading_engine/opportunity.py"

# ════════════════════════════════════════════════════════════════════════════
# 1) av_sweep.py — H2 (absolute compression) + G2 (extend G to all triggers)
#    + J (unresolved-pullback gate). Replace the duplicated H block + G block
#    with one coherent section.
# ════════════════════════════════════════════════════════════════════════════
src = open(P_AV, encoding="utf-8").read()

old_h = """    # H — dead-zone gate (#369, #375): a trigger bar that barely moved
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

    # H — dead-zone gate (#369, #375): a trigger bar that barely moved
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
    if trig_name == "MOMENTUM":
        sgn = 1.0 if direction == "LONG" else -1.0
        ran = sum(
            1 for j in range(max(0, bar - 5), bar + 1)
            if (float(df["close"].iloc[j]) - float(df["open"].iloc[j])) * sgn > 0
        )
        if ran >= 4:
            return (False, trig_name, trig_strength, "G_MATURE_MOVE")

    return (True, trig_name, trig_strength, "")"""

new_h = """    # H — dead-zone gate (relative form, #369-class): trigger bar barely
    # moved vs its own recent context AND closes inside the prior 3-bar
    # range — dead rotation, not a level test.
    if bar >= 3:
        _prev_rng = [float(df["high"].iloc[j]) - float(df["low"].iloc[j])
                     for j in range(bar - 3, bar)]
        _avg3 = sum(_prev_rng) / 3.0 if _prev_rng else 0.0
        _prior_hi = max(float(df["high"].iloc[j]) for j in range(bar - 3, bar))
        _prior_lo = min(float(df["low"].iloc[j]) for j in range(bar - 3, bar))
        if _avg3 > 0 and rng <= 0.35 * _avg3 and _prior_lo <= c <= _prior_hi:
            return (False, trig_name, trig_strength, "H_DEAD_ZONE")

        # H2 — ABSOLUTE compression dead-zone (#375): five consecutive
        # sub-1.2pt bars while the day trades 4-8pt ranges. No level test
        # can be meaningful inside a vacuum; the "sweep" and the "retest"
        # are both noise. Use rolling 20-bar mean range as the scale.
        _w0 = max(0, bar - 19)
        _mean20 = sum(
            float(df["high"].iloc[j]) - float(df["low"].iloc[j])
            for j in range(_w0, bar)
        ) / max(1, bar - _w0)
        if _mean20 > 0:
            _run = 0
            for j in range(bar, max(_w0, bar - 5) - 1, -1):
                if float(df["high"].iloc[j]) - float(df["low"].iloc[j]) <= 0.25 * _mean20:
                    _run += 1
                else:
                    break
            if _run >= 5:
                return (False, trig_name, trig_strength, "H2_ABSOLUTE_DEAD_ZONE")

    # G — mature-move bounce guard, ALL triggers (G2, #369): >= 4 of the
    # last 6 closed bars (incl. trigger) already ran in trade direction ->
    # the move is mature, the bounce is due. Entering here buys/sells the
    # extreme of an extended leg. Originally MOMENTUM-only; #369 fired on
    # another trigger with the same geometry, so it now applies to every
    # trigger type.
    sgn = 1.0 if direction == "LONG" else -1.0
    ran = sum(
        1 for j in range(max(0, bar - 5), bar + 1)
        if (float(df["close"].iloc[j]) - float(df["open"].iloc[j])) * sgn > 0
    )
    if ran >= 4:
        return (False, trig_name, trig_strength, "G2_MATURE_MOVE")

    # J — unresolved-pullback gate (#303): the bot bought MID-pullback.
    # Tell: last 4 bars alternate direction (no resolved flush), trigger
    # bar closes mid-range (no rejection), and the entry sits >1.2x trigger
    # range away from the recent 4-bar extreme (price is mid-air, not at a
    # level). The flush/resolution came the NEXT bar — wait for it.
    if bar >= 4:
        _dirs = [
            (float(df["close"].iloc[j]) - float(df["open"].iloc[j]))
            for j in range(bar - 3, bar + 1)
        ]
        _alt = all(_dirs[k] * _dirs[k + 1] < 0 for k in range(3))
        _mid_close = 0.25 <= cpos <= 0.75
        _ext = max(float(df["high"].iloc[j]) for j in range(bar - 3, bar)) if direction == "LONG" \\
            else min(float(df["low"].iloc[j]) for j in range(bar - 3, bar))
        _far_from_extreme = abs(entry - _ext) > 1.2 * rng
        if _alt and _mid_close and _far_from_extreme:
            return (False, trig_name, trig_strength, "J_UNRESOLVED_PULLBACK")

    return (True, trig_name, trig_strength, "")"""

assert old_h in src, "H+G block anchor not found"
src = src.replace(old_h, new_h, 1)
open(P_AV, "w", encoding="utf-8", newline="").write(src)
ast.parse(open(P_AV, encoding="utf-8").read())
print("av_sweep.py: H2 + G2 + J applied and parsed OK")

# ════════════════════════════════════════════════════════════════════════════
# 2) opportunity.py — I2: CRT distribution-rejection entry-time re-check.
#    Refine-not-remove: does NOT block. If the LAST TWO closed 15M bars both
#    shut at the extreme of an extended run (cpos <=0.15 or >=0.85) while the
#    CRT trade wants to continue INTO that wall, stage a LIMIT at the
#    re-entry level (below the rejected extreme for LONG / above for SHORT)
#    instead of filling market. If a GIVEBACK_LIMIT-style field already
#    exists on the trade dict, we reuse it.
# ════════════════════════════════════════════════════════════════════════════
src2 = open(P_OPP, encoding="utf-8").read()

# Anchor: the end of the CRT trade construction, right before the CRT path
# returns/records. We hook where the CRT trade dict is finalized. Find the
# CRT rate-flow FIX I block added earlier and place I2 right after it.
anchor = "# FIX I — 1H rate-flow gate (Sep 9 #347)"
if anchor not in src2:
    # Fall back: hook at the generic CRT finalize point
    anchor = None
print(f"opportunity.py: FIX I anchor present = {anchor is not None}")

# Locate the CRT trade dict finalize — the block that sets 'strategy_source': 'CRT'
import re
m = list(re.finditer(r"strategy_source[\"']\s*:\s*[\"']CRT[\"']", src2))
print(f"opportunity.py: CRT strategy_source occurrences = {len(m)}")
for mm in m:
    ln = src2[:mm.start()].count("\n") + 1
    print(f"  line {ln}")
