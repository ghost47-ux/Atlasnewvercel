"""Range-location blocker -- universal MECHANISM, per-path ACTIVATION.

THE MEASURED FACT.  Contrasting only the trades where the bot acted near a
bounce-script truth signal (contrast_won_vs_lost.py) and splitting by recorded
outcome: winners entered at mean 0.456 of the causal 24h range, losers at
0.597.  By quartile of pos_24h the top quartile is the ONLY negative bucket:

    Q0 n=16 WR 56.2% +119.94 | Q1 n=15 WR 80.0% +408.04
    Q2 n=15 WR 73.3% +178.17 | Q3 n=16 WR 18.8%  -26.29

Held out (cut never fitted on it): refused n=8 WR 0.0% -64.83; kept n=11
WR 63.6% +94.20;  +29.37 -> +94.20, WR 36.8% -> 63.6%.

WHY IT IS PER-PATH AND NOT BLIND.  Applying the same window everywhere is
wrong, and the data says so directly (per_path_range.py, cut 0.75, top-quartile
PnL of the bucket that would be refused):

    BOUNCE_JOIN       6h -35.25  12h -26.91  24h -50.43  48h -32.98   <- all usable
    STAIRCASE_REJOIN  6h +115.25 12h +108.88                            <- POSITIVE
    corpus            6h +110.03 12h +111.87 24h -26.29  48h +47.21

STAIRCASE's top quartile is net POSITIVE, so refusing it would destroy money --
exactly the failure mode that killed the five earlier veto attempts.  So the
MECHANISM is universal and the ACTIVATION is measured per path.  A path with no
negative top quartile, or too few trades to measure, stays OFF rather than
inheriting a rule it was never validated against.

CAUSALITY.  The range is built only from completed bars at or before the
decision bar.  Nothing after the signal is read.
"""
import numpy as np

RANGE_BLOCK_ENABLED = True
RANGE_BLOCK_POS = 0.75

# Measured per path.  BOUNCE_JOIN is the only path with a net-negative
# top-of-range bucket at n>=3; everything else is explicitly off rather than
# silently defaulting to BJ's window.
PATH_WINDOW = {
    "BOUNCE_JOIN": 96,        # 24h of 15M -- validated
    # STAIRCASE_REJOIN: measured, top quartile is +115.25 -> do NOT apply
    "STAIRCASE_REJOIN": None,
    "CRT_RANGE": None,        # n=5, too few to measure
    "RANGE_FILL": None,
    "SWING_ZONE": None,
    "AV_SWEEP": None,
    "APA_CONTINUATION": None,
}
DEFAULT_WINDOW = None        # unknown path -> no rule, never a blind default


def range_block(df, i, entry, side, path):
    """Return (blocked, pos, why).

    blocked when the entry sits in the top RANGE_BLOCK_POS of the causal range
    for THIS path's measured window -- i.e. buying the top of the range or
    selling the bottom of it, where this generator's losses concentrate.
    """
    if not RANGE_BLOCK_ENABLED:
        return False, float("nan"), "range_block_off"
    bars = PATH_WINDOW.get(path, DEFAULT_WINDOW)
    if bars is None:
        return False, float("nan"), "range_block_path_off"
    if df is None or i < bars + 1 or entry is None:
        return False, float("nan"), "range_block_short"
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    s = slice(i - bars, i + 1)
    lo = float(l[s].min()); hi = float(h[s].max())
    if not np.isfinite(lo) or not np.isfinite(hi) or (hi - lo) <= 1e-9:
        return False, float("nan"), "range_block_flat"
    pos = (float(entry) - lo) / (hi - lo)
    # Top-of-range is only a warning against a FADE, not against a join.
    # BOUNCE_JOIN's own leg test already requires a higher high + higher low
    # for a LONG.  When the tape is in TREND_UP, price spending time at the
    # top of its 24h range is the trend, not a reason to refuse it.  In a
    # RANGE the same location remains the measured losing bucket.
    try:
        mode = str(df["mkt_mode"].iloc[i]) if "mkt_mode" in df.columns else ""
        if (str(side).upper() == "LONG" and mode == "TREND_UP"
                and path == "BOUNCE_JOIN"):
            return False, pos, f"range_ok_trend_up({path},{pos:.2f})"
    except Exception:
        pass
    # Only the LATE side is blocked.  A LONG at the top is chasing the range;
    # a SHORT there is the fade the range asks for.  Mirror at the bottom.
    # The old top-only test blocked both sides, which also blocked every
    # direction-flip (the flipped side was immediately range-blocked again).
    if str(side).upper() == "LONG" and pos >= RANGE_BLOCK_POS:
        return True, pos, f"range_block_top({path},{pos:.2f})"
    if (str(side).upper() == "SHORT"
            and pos <= (1.0 - RANGE_BLOCK_POS)):
        return True, pos, f"range_block_bottom({path},{pos:.2f})"
    return False, pos, f"range_ok({path},{pos:.2f})"