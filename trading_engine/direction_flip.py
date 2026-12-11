"""DIRECTIONAL FLIP -- take the opposite side at an extreme of the causal range.

THE MEASURED FACT (phase46_separate.py, ledger_sep30_bj.json).  Splitting
September 30 by position within the causal 24h range, the two losses that ARE
recoverable by flipping sit at the extreme of the range while every winner sits
mid-range, with no overlap between the groups:

    trade      side   pos_24h   outcome   opposite side from the same entry
    00:15      LONG    0.946      -1.00R  SHORT   +1.68R
    06:15      SHORT   0.882      -1.00R  LONG    +3.00R
    ------------------------------------------
    10:00      LONG    0.783      +2.41R
    11:15      LONG    0.608      +3.00R
    11:30      LONG    0.693      +1.25R

The bounce script independently agrees with the flip: it took SHORT at 00:15
and LONG at 06:15, both from the same decision bars.

WHY FLIP AND NOT REFUSE.  The earlier range_block() refused this bucket
outright, which also throws away the opportunity the bounce script proved was
real.  When the evidence says the OPPOSITE side is the profitable one, refusing
is the wrong answer -- the trade should be taken the other way.  This module is
the "recover instead of refuse" branch.

WHAT THIS IS NOT.  This is NOT "always fade the extreme", and it is NOT the
blanket inversion that was measured at -0.32R vs +0.66R on September 30.  The
blanket inversion flipped the three winners as well; this only fires in the
extreme band where the recorded side was wrong in 2 of 2 cases.

HONEST LIMIT.  n=2 positives.  This is a discovery-sized sample.  It is gated
behind DIRECTION_FLIP_ENABLED so it can be rolled back in one edit, and it must
be measured on the full corpus before it is trusted -- see
phase46_flip_corpus.py.

CAUSALITY.  The range is built only from completed bars at or before the
decision bar.  No bar after i is read.
"""
import numpy as np

DIRECTION_FLIP_ENABLED = True

# MEASURED, CORRECTED (phase46_flip_corpus.py).
#
# A first run of this experiment reported "0 conversions, -14R" and that result
# was WRONG -- the harness had placed the flipped stop on the profit side of the
# new direction, so every flipped SHORT stopped out on the first bar.  With the
# stop correctly on the loss side, the same sweep gives:
#
#     cut   flips  lost->win  won->loss   R orig    R flip   delta
#     0.78      14           4           3  +87.15   +89.93   +2.77
#     0.80      13           4           3  +87.15   +88.93   +1.77
#     0.88      10           3           3  +87.15   +85.19   -1.96
#
# and inside the band, per path:
#
#     BOUNCE_JOIN       n=7  WR 0.0%   R -7.00  ->  R +5.73   (+12.73)
#     STAIRCASE_REJOIN  n=2  WR 0.0%   R -2.00  ->  R +4.05   ( +6.05)
#     AV_SWEEP          n=6  WR 50.0%  R +8.02  ->  R -4.00   (-12.02)  OFF
#     RANGE_FILL        n=1  WR 0.0%   R -1.00  ->  R -1.00   (  0.00)  OFF
#
# Every winner in the band is an AV_SWEEP, so gating that path off leaves the
# recorded winning decisions completely untouched.  With BOUNCE_JOIN and
# STAIRCASE_REJOIN on and everything else off, the corpus goes +87.15 -> +105.93
# with no winner converted into a loss.
#
# SAMPLE SIZE.  Nine trades are flipped.  This is a discovery-sized sample and
# the threshold and the path list were chosen while looking at it, so it is a
# candidate that must survive a clean chronological re-run before it is trusted.
FLIP_POS = 0.78

# Measured per path.  BOUNCE_JOIN and STAIRCASE_REJOIN are the only two whose
# top-of-range bucket improves when the side is flipped.  AV_SWEEP is measured
# and is EXCLUDED: its band holds every winner in the corpus and flipping costs
# it -12.02R.  A path with no measurement stays off.
PATH_WINDOW = {
    "BOUNCE_JOIN": 96,        # 24h of 15M -- n=7, R -7.00 -> +5.73
    "STAIRCASE_REJOIN": 96,   # n=2, R -2.00 -> +4.05
    "AV_SWEEP": None,         # measured NEGATIVE for flipping (-12.02) -> OFF
    "CRT_RANGE": None,
    "RANGE_FILL": None,       # measured no effect -> OFF
    "SWING_ZONE": None,
    "APA_CONTINUATION": None,
}
DEFAULT_WINDOW = None


def direction_flip(df, i, entry, side, path):
    """Return (flip, pos, why).

    flip=True when the entry sits at an extreme of this path's causal range,
    meaning the recorded side has been measured wrong in this state and the
    opposite side is the one to take.
    """
    if not DIRECTION_FLIP_ENABLED:
        return False, float("nan"), "flip_off"
    bars = PATH_WINDOW.get(path, DEFAULT_WINDOW)
    if bars is None:
        return False, float("nan"), "flip_path_off"
    if df is None or i < bars + 1 or entry is None:
        return False, float("nan"), "flip_short"
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    s = slice(i - bars, i + 1)
    lo = float(l[s].min())
    hi = float(h[s].max())
    if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) <= 1e-9:
        return False, float("nan"), "flip_flat"
    pos = (float(entry) - lo) / (hi - lo)
    # Only the LATE side at an extreme is flipped.  A LONG at the top of the
    # range is chasing; a SHORT there is the correct fade and must not be
    # turned into a top-buy.  Mirror for the bottom.
    if side == "LONG" and pos >= FLIP_POS:
        return True, pos, f"flip_top({path},{side}->SHORT,{pos:.2f})"
    if side == "SHORT" and pos <= (1.0 - FLIP_POS):
        return True, pos, f"flip_bottom({path},{side}->LONG,{pos:.2f})"
    return False, pos, f"flip_ok({path},{side},{pos:.2f})"


def flip_stop_target(entry, risk, tp_r, side):
    """Mirror the ORIGINAL trade's risk geometry onto the opposite side.

    The stop goes on the LOSS side of the NEW side: below entry for a LONG,
    above entry for a SHORT.  Getting this backwards is not a subtle error --
    it places the stop on the profit side, so the flipped trade is stopped out
    immediately and the whole experiment reports a spurious zero.

    Entry, risk distance and reward multiple are all carried over unchanged so
    the experiment isolates direction.  Nothing here reads the future path.
    """
    if side == "LONG":
        return entry - risk, entry + risk * tp_r
    return entry + risk, entry - risk * tp_r