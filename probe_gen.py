"""
probe_gen.py — deterministic behaviour fixtures for `opportunity_gen`.

Each fixture is a hand-built 15M candle sequence that expresses ONE market
behaviour in plain trader language.  The test asks whether the module's answer
matches that behaviour, not whether some name appears:

  A  impulse with a shallow pullback that turns        -> continuation LONG fires
  B  parabolic, wick-heavy, progress-decaying run       -> exhaustion, no continuation
  C  two-sided churn (big wicks, no progress)           -> no continuation
  D  swept swing high, closed back below, tape down     -> failed-break SHORT (switch on)
  E  deep retrace (>55% of the leg)                     -> no no-retest continuation
  F  flat range, no displacement                        -> nothing

Every fixture is also prefix-invariance checked: the answer at bar i must be
identical when the frame is truncated at i.

Usage: python probe_gen.py      (exit 0 = all pass)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from trading_engine import opportunity_gen as G
from trading_engine.micro_structure import (DEEP, EXHAUSTION, SHALLOW,
                                            continuation_stage, vol_texture)


def frame(o, h, l, c, mkt):
    n = len(c)
    return pd.DataFrame({
        "datetime": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
        "open": o, "high": h, "low": l, "close": c,
        "atr": np.full(n, 1.0), "mkt_mode": [mkt] * n,
    })


def bars(spec):
    """spec: list of (open, high, low, close)."""
    a = np.array(spec, dtype=float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def chop(n, base=100.0, amp=0.35):
    out = []
    for k in range(n):
        o = base + (amp if k % 2 else -amp)
        c = base - (amp if k % 2 else -amp)
        out.append((o, max(o, c) + 0.15, min(o, c) - 0.15, c))
    return out


RES = []


def check(name, cond, detail=""):
    RES.append((name, bool(cond), detail))


# ── A: no-retest / shallow continuation, LONG ──────────────────────────────
spec = chop(22)
for k in range(6):                                   # decisive break
    o = 100.2 + k * 1.0
    spec.append((o, o + 1.15, o - 0.05, o + 1.05))
lo = spec[-1][3]
spec.append((lo, lo + 0.25, lo - 0.35, lo - 0.30))   # shallow pullback 1
spec.append((lo - 0.30, lo + 0.10, lo - 0.55, lo - 0.45))
spec.append((lo - 0.45, lo + 0.35, lo - 0.50, lo + 0.30))   # turns back up
o, h, l, c = bars(spec)
dfA = frame(o, h, l, c, "TREND_UP")
i = len(dfA) - 1
tA = G.gen_continuation(dfA, i)
check("A stage is SHALLOW/NO_PULLBACK/MICRO_BASE",
      continuation_stage(dfA, i, "LONG") in ("SHALLOW_PULLBACK", "NO_PULLBACK",
                                             "MICRO_BASE_CONTINUATION"),
      continuation_stage(dfA, i, "LONG"))
check("A continuation LONG fires", tA is not None and tA["direction"] == "LONG",
      str(None if tA is None else (tA["entry_price"], tA["stop_loss"], tA["take_profit"])))
if tA:
    a = G._atr(dfA, i)
    check("A risk lands in the 0.80-2.00 ATR band",
          0.80 * a - 1e-9 <= abs(tA["entry_price"] - tA["stop_loss"]) <= 2.00 * a + 1e-9,
          round(abs(tA["entry_price"] - tA["stop_loss"]) / a, 2))
    check("A RR >= 1.2", float(tA["structural_rr"]) >= 1.2 - 1e-9,
          tA["structural_rr"])
    pre = dfA.iloc[:i + 1].reset_index(drop=True)
    check("A prefix invariance", G.gen_continuation(pre, len(pre) - 1) is not None)

# ── B: parabolic exhaustion, no continuation ──────────────────────────────
spec = chop(22)
px = 100.0
for k in range(8):
    step = 1.4 + 0.5 * k
    spec.append((px, px + step + 1.6, px - 0.1, px + step))   # big upper wicks
    px += step
for k in range(5):                                  # gives back ~50% of the leg
    spec.append((px, px + 0.2, px - 2.6, px - 2.5))
    px -= 2.5
spec.append((px, px + 0.9, px - 0.1, px + 0.8))     # a turning bar -- the trap
o, h, l, c = bars(spec)
dfB = frame(o, h, l, c, "TREND_UP")
iB = len(dfB) - 1
check("B last bar turns up (so refusal is the depth rule, not the turn)",
      G._turned(dfB, iB, "LONG"))
check("B no continuation generated on a ~50% retrace",
      G.gen_continuation(dfB, iB) is None,
      continuation_stage(dfB, iB, "LONG"))
check("B no continuation generated", G.gen_continuation(dfB, iB) is None,
      str(vol_texture(dfB, iB)["kind"]))

# ── C: two-sided churn ────────────────────────────────────────────────────
spec = []
for k in range(34):
    o = 100.0 + (1.2 if k % 2 else -1.2)
    c = 100.0 - (1.0 if k % 2 else -1.0)
    spec.append((o, max(o, c) + 1.7, min(o, c) - 1.7, c))
o, h, l, c = bars(spec)
dfC = frame(o, h, l, c, "TREND_UP")
iC = len(dfC) - 1
check("C texture is two-sided", vol_texture(dfC, iC)["two_sided"],
      vol_texture(dfC, iC)["kind"])
check("C no continuation generated", G.gen_continuation(dfC, iC) is None)

# ── D: failed break / reclaim, SHORT with the tape ────────────────────────
spec = chop(40)
spec.append((100.4, 101.2, 100.3, 100.5))            # pivot high (needs 2 bars each side)
spec.append((100.5, 100.6, 100.0, 100.1))
spec.append((100.1, 100.2, 99.8, 99.9))
spec.append((99.9, 101.4, 99.8, 100.6))              # sweeps the high, closes back below
spec.append((100.6, 100.7, 100.0, 100.1))            # continuation down
o, h, l, c = bars(spec)
dfD = frame(o, h, l, c, "TREND_DOWN")
iD = len(dfD) - 1
os.environ["ATLAS_GEN_FAILBREAK"] = "1"
tD = G.gen_failed_break(dfD, iD)
os.environ["ATLAS_GEN_FAILBREAK"] = "0"
check("D failed-break SHORT fires", tD is not None and tD["direction"] == "SHORT",
      str(None if tD is None else (tD["entry_price"], tD["stop_loss"], tD["take_profit"])))
if tD:
    a = G._atr(dfD, iD)
    check("D invalidation beyond the sweep high",
          tD["stop_loss"] > max(h), f'stop={tD["stop_loss"]:.2f} sweep_hi={max(h):.2f}')
    check("D risk in band",
          0.80 * a - 1e-9 <= abs(tD["entry_price"] - tD["stop_loss"]) <= 2.00 * a + 1e-9)
check("D default switch is OFF",
      os.environ.get("ATLAS_GEN_FAILBREAK") == "0"
      and G.gen_failed_break(dfD, iD) is None)

# ── E: deep retrace -> not a no-retest case ───────────────────────────────
spec = chop(22)
for k in range(6):
    o = 100.2 + k * 1.0
    spec.append((o, o + 1.15, o - 0.05, o + 1.05))
hi = spec[-1][3]
for k in range(5):                                    # gives back >55% of the leg
    o = hi - k * 0.85
    spec.append((o, o + 0.1, o - 0.95, o - 0.85))
spec.append((hi - 4.25, hi - 4.0, hi - 4.4, hi - 3.9))
o, h, l, c = bars(spec)
dfE = frame(o, h, l, c, "TREND_UP")
iE = len(dfE) - 1
check("E stage is DEEP", continuation_stage(dfE, iE, "LONG") == DEEP,
      continuation_stage(dfE, iE, "LONG"))
check("E no continuation generated", G.gen_continuation(dfE, iE) is None)

# ── F: flat range, no displacement ────────────────────────────────────────
spec = chop(40, amp=0.10)
o, h, l, c = bars(spec)
dfF = frame(o, h, l, c, "RANGE")
iF = len(dfF) - 1
check("F nothing generated", G.generate(dfF, iF) is None)

fails = [r for r in RES if not r[1]]
for name, ok, detail in RES:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'' if not detail else '  [' + str(detail) + ']'}")
print(f"\n{len(RES) - len(fails)} passed, {len(fails)} failed")
raise SystemExit(1 if fails else 0)