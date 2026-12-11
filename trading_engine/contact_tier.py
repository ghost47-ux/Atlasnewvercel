"""HIGH-CONTACT TIER -- elevated confidence, never a refusal.

THE EVIDENCE (PLAN 31.5). `net5` = m5_support_touches - m5_resistance_touches,
made side-aligned: a LONG wants prior SUPPORT contact at the level, a SHORT
wants prior RESISTANCE contact. Bucketed over the whole corpus:

    side-aligned contact [-99, -1)   n=27   WR 55.6%   +256.09
                        [ -1,  1)   n=13   WR 53.8%   +101.75
                        [  1,  3)   n=11   WR 54.5%   +133.51
                        [  3, 99)   n=19   WR 68.4%   +272.64

The top tier is the highest-WR population found anywhere in this project.

WHY IT IS A TIER AND NOT A GATE. Every bucket is POSITIVE expectancy, so
PLAN 31.5's Step 3 found no negative-EV population to remove -- there is
nothing to filter. And a gate on `m5_resistance_touches` would have destroyed
this very bucket, because most of its trades carry heavy contact on their OWN
side. That is the protocol's forbidden mechanism: breaking winners to fix
losers.

So the tier moves the OTHER way. These trades earn MORE confidence, and under
the signal-generator architecture that means something decided once at
generation -- never a mid-trade adjustment.

WHAT IT ACTUALLY DOES:
    raises the opportunity's composite/confidence score when side-aligned
    contact is at or above the tier, which is what the position book and the
    scorer read. It cannot refuse anything, so it cannot delete a winner.
    If a caller has no 5M contact data it does nothing.

MEASURED, NOT ASSUMED: the tier threshold is the corpus's own boundary
between the 54-56% mass and the 68.4% tier, not a value fitted to outcomes.
Both columns are already computed by the engine (m5_support_touches,
m5_resistance_touches), so nothing new is computed per bar.
"""
import numpy as np

TIER_CONTACT = 3          # side-aligned contact for the elevated tier
MAX_BOOST = 0.12          # confidence ceiling; never re-ranks a refusal


def contact_tier(df, i: int, direction: str):
    """(tiered: bool, contact: float, detail: str).

    Returns (False, nan, ...) rather than raising when the columns are absent,
    so every caller keeps exactly its previous behaviour.
    """
    try:
        sup_c, res_c = "m5_support_touches", "m5_resistance_touches"
        if df is None or sup_c not in df.columns or res_c not in df.columns:
            return False, float("nan"), "no_contact_columns"
        s = pd_numeric(df, sup_c, i)
        r = pd_numeric(df, res_c, i)
        if not (np.isfinite(s) and np.isfinite(r)):
            return False, float("nan"), "no_contact_value"
        contact = (s - r) if str(direction).upper() == "LONG" else (r - s)
        if contact >= TIER_CONTACT:
            return True, float(contact), f"contact_tier_{contact:.0f}"
        return False, float(contact), f"contact_below_tier_{contact:.0f}"
    except Exception:
        return False, float("nan"), "tier_error"


def pd_numeric(df, col, i):
    import pandas as pd
    v = pd.to_numeric(pd.Series([df[col].iloc[i]]), errors="coerce").iloc[0]
    return float(v)


def tier_boost(score: float, tiered: bool) -> float:
    """Additive confidence lift, clipped. Never lowers and never refuses."""
    if not tiered:
        return float(score)
    return float(min(1.0, float(score) + MAX_BOOST))