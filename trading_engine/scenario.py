"""
scenario.py — the shared scenario read (recon prompt §3, master prompt Part 2).

One read per decision bar, computed from closed OHLC only, every measure
ATR-relative, so it is identical in the live engine and in the probe.

It answers the master prompt's question ("what is price doing right now, and
which behaviour is it showing?") instead of another regime label, and it
exposes the two graded estimates the recon prompt names:

    impulse_continuation  -> "this one is not going to retest"  (§4.1)
    unstable_vol          -> "the same setup, in unusual volatility" (§4.2)

It is deliberately NOT a filter. Nothing here returns a yes/no to block a
trade; it returns evidence. Paths consume it to choose a play (entry anchor +
order type + stop anchor + target) and to set the confidence tier. The
scenario master switch `ATLAS_SCENARIO` gates whether it runs at all, and each
consumer has its own switch, so every decision it changes is ablations.

No lookahead: bars i..i are the last closed bar; nothing after i is read.
"""

from __future__ import annotations

import os

import numpy as np


def _sw(name: str, default: str = "1") -> bool:
    if os.environ.get("ATLAS_UPGRADES") == "0":      # master ablation
        return False
    return str(os.environ.get(name, default)).strip().lower() not in ("0", "false", "no", "")


# ─────────────────────────────────────────────────────────────────────────────
# small numeric helpers
# ─────────────────────────────────────────────────────────────────────────────

def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        return float(min(hi, max(lo, x)))
    except Exception:
        return lo


def _safe(x, default: float = 0.0) -> float:
    try:
        v = float(x)
        return default if not np.isfinite(v) else v
    except Exception:
        return default


def _mean(xs) -> float:
    xs = [float(x) for x in xs if np.isfinite(_safe(x, np.nan))]
    return float(np.mean(xs)) if xs else 0.0


def _atr_series(df) -> np.ndarray:
    """Engine ATR when present (it is, on both the live df and the probe tape),
    else the classic 14-bar true range mean."""
    try:
        if "atr" in df.columns:
            a = df["atr"].to_numpy(dtype=float)
            if np.isfinite(a).any():
                return a
        h = df["high"].to_numpy(dtype=float)
        l = df["low"].to_numpy(dtype=float)
        c = df["close"].to_numpy(dtype=float)
        pc = np.roll(c, 1)
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        return np.nan_to_num(tr, nan=0.0)
    except Exception:
        return np.ones(len(df), dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# the read
# ─────────────────────────────────────────────────────────────────────────────

_EMPTY = dict(
    family="UNCLEAR", score=0.0, scores={}, eff=0.0, eff_prev=0.0, leg_dir=0,
    leg_size=0.0, retrace=0.0, retrace_bars=0, overlap=1.0, range_atr=0.0,
    range_ratio=1.0, vol_ratio=1.0, wick_ratio=0.0, cont_body=0.0,
    cntr_body=0.0, cntr_wick=0.0, ext_atr=0.0, loc=0.5, edge_atr=0.0,
    fresh_extreme=False, sweep_against=False, sweep_for=False,
    broke_up=False, broke_dn=False, failed_up=False, failed_dn=False,
    impulse_continuation=0.0, unstable_vol=0.0, climax=0.0,
)


def read(df, i: int, direction: str | None = None) -> dict:
    """Describe the state of price action at the close of bar `i`.

    `direction` is the thesis the caller is testing (LONG/SHORT); it only
    decides whether `ext_atr` measures extension from the low or the high.
    Everything else is direction-neutral evidence.
    """
    try:
        if not _sw("ATLAS_SCENARIO"):
            return dict(_EMPTY)
        n = len(df)
        i = int(i)
        if n < 6 or i < 3:
            return dict(_EMPTY)

        A = _atr_series(df)
        H = df["high"].to_numpy(dtype=float)
        L = df["low"].to_numpy(dtype=float)
        C = df["close"].to_numpy(dtype=float)
        atr = _safe(A[i], 0.0)
        if atr <= 0:
            rng = H[max(0, i - 14):i + 1] - L[max(0, i - 14):i + 1]
            atr = _safe(np.nanmean(rng), 0.0) or 1.0

        # ── 1. net progress vs overlap: is the market going somewhere? ────────
        w = min(i, 12)
        seg = C[i - w:i + 1]
        steps = np.abs(np.diff(seg)) if len(seg) > 1 else np.array([0.0])
        net = float(seg[-1] - seg[0])
        gross = float(np.nansum(steps))
        eff = _clamp(abs(net) / gross if gross > 0 else 0.0)
        leg_dir = 1 if net > 0 else (-1 if net < 0 else 0)
        leg_size = abs(net) / atr

        # momentum change: the last four bars against the four before them
        w4 = min(i, 8)
        if w4 >= 4:
            recent = C[i] - C[i - 4]
            prior = C[i - 4] - C[i - w4]
            eff_prev = (recent / (prior if abs(prior) > 1e-9 else np.sign(recent) * 1e-9))
            eff_prev = _clamp(eff_prev, -2.0, 2.0)
        else:
            eff_prev = eff

        # ── 2. the counter move: how deep, how long, how forceful? ────────────
        lb = min(i, 23)
        hi_win = H[i - lb:i + 1]
        lo_win = L[i - lb:i + 1]
        range_hi = _safe(np.nanmax(hi_win), C[i])
        range_lo = _safe(np.nanmin(lo_win), C[i])
        width = max(range_hi - range_lo, 1e-9)
        loc = _clamp((C[i] - range_lo) / width)
        edge_atr = min(C[i] - range_lo, range_hi - C[i]) / atr
        range_atr = width / atr

        if leg_dir >= 0:
            anchor = _safe(np.nanmax(H[max(0, i - 23):max(0, i - 11) + 1]), C[i]) if i >= 12 else range_hi
            anchor = max(anchor, range_hi)
            retrace = (anchor - C[i]) / atr
            run_atr = (anchor - range_lo) / atr
            retrace_px = anchor - C[i]
            ext_atr = (C[i] - range_lo) / atr
        else:
            anchor = _safe(np.nanmin(L[max(0, i - 23):max(0, i - 11) + 1]), C[i]) if i >= 12 else range_lo
            anchor = min(anchor, range_lo)
            retrace = (C[i] - anchor) / atr
            run_atr = (range_hi - anchor) / atr
            retrace_px = C[i] - anchor
            ext_atr = (range_hi - C[i]) / atr
        retrace = max(0.0, retrace)
        retrace_frac = _clamp(retrace / run_atr if run_atr > 1e-9 else 0.0)

        # bars since the extreme that started this retrace
        retrace_bars = 0
        for k in range(i, max(0, i - 24), -1):
            if (leg_dir >= 0 and H[k] >= anchor - 1e-9) or (leg_dir < 0 and L[k] <= anchor + 1e-9):
                retrace_bars = i - k
                break

        # counter-trend force: bodies and adverse wicks over the last four bars
        j0 = max(0, i - 3)
        cbody, kont, awick = [], [], []
        for k in range(j0, i + 1):
            body = abs(C[k] - df["open"].to_numpy(dtype=float)[k]) if "open" in df.columns else abs(C[k] - C[k - 1])
            rng = max(H[k] - L[k], 1e-9)
            if leg_dir >= 0:
                adverse = H[k] - max(C[k], df["open"].to_numpy(dtype=float)[k]) if "open" in df.columns else H[k] - C[k]
                against = C[k] < (df["open"].to_numpy(dtype=float)[k] if "open" in df.columns else C[k - 1])
            else:
                adverse = min(C[k], df["open"].to_numpy(dtype=float)[k]) - L[k] if "open" in df.columns else C[k] - L[k]
                against = C[k] > (df["open"].to_numpy(dtype=float)[k] if "open" in df.columns else C[k - 1])
            (kont if against else cbody).append(body / atr)
            awick.append(max(0.0, adverse) / atr)
        cont_body = _mean(cbody)
        cntr_body = _mean(kont)
        cntr_wick = _mean(awick)

        # ── 3. compression / expansion, against this tape's own distribution ─
        r6 = _mean([(H[k] - L[k]) / atr for k in range(max(0, i - 5), i + 1)])
        r12p = [range_atr]
        if i >= 24:
            prev_lo = _safe(np.nanmin(L[i - 23:i - 11]), L[i])
            prev_hi = _safe(np.nanmax(H[i - 23:i - 11]), H[i])
            r12p = [(prev_hi - prev_lo) / atr]
        range_ratio = _safe(r6 / r12p[0], 1.0) if r12p[0] > 1e-9 else 1.0

        med_atr = _safe(np.nanmedian(A[max(0, i - 47):i + 1]), atr) or atr
        vol_ratio = _safe(atr / med_atr, 1.0)

        wick_ratio = _safe(cntr_wick / (cntr_body + 1e-9), 0.0)

        # ── 4. liquidity events and acceptance (visible on closed bars) ───────
        prior_hi = _safe(np.nanmax(H[max(0, i - 12):i]), C[i])
        prior_lo = _safe(np.nanmin(L[max(0, i - 12):i]), C[i])
        broke_up = C[i] > prior_hi
        broke_dn = C[i] < prior_lo
        failed_up = H[i] > prior_hi and C[i] < prior_hi
        failed_dn = L[i] < prior_lo and C[i] > prior_lo

        sweep_against = sweep_for = False
        for k in (i, i - 1):
            if k < 1:
                continue
            ref_hi = _safe(np.nanmax(H[max(0, k - 12):k]), H[k])
            ref_lo = _safe(np.nanmin(L[max(0, k - 12):k]), L[k])
            if H[k] > ref_hi and C[k] < ref_hi:      # swept a high, closed back in
                sweep_for = sweep_for or (leg_dir >= 0)
                sweep_against = sweep_against or (leg_dir < 0)
            if L[k] < ref_lo and C[k] > ref_lo:      # swept a low, closed back in
                sweep_for = sweep_for or (leg_dir < 0)
                sweep_against = sweep_against or (leg_dir >= 0)

        fresh_extreme = (leg_dir >= 0 and C[i] >= range_hi - 0.05 * atr) or \
                        (leg_dir < 0 and C[i] <= range_lo + 0.05 * atr)

        # ── 5. the two graded estimates the recon prompt asks for ────────────
        # "this one is not going to retest": strong net progress, shallow brief
        # retrace, weak opposing candles, no sweep against, several ATR consumed.
        impulse_continuation = _clamp(
            0.26 * eff
            + 0.18 * (1.0 - _clamp(retrace_frac / 0.5))
            + 0.16 * _clamp(cont_body / (cont_body + cntr_body + 1e-9))
            + 0.12 * (1.0 - _clamp(cntr_wick / 0.8))
            + 0.12 * (1.0 - _clamp(retrace_bars / 6.0))
            + 0.16 * _clamp(leg_size / 4.0)
        )
        if sweep_against:
            impulse_continuation *= 0.8

        # "unusual volatility": range far above this tape's own median, wick
        # heavy bars, and little progress for the distance travelled.
        unstable_vol = _clamp(
            0.40 * _clamp((vol_ratio - 1.0) / 0.6)
            + 0.25 * _clamp(wick_ratio / 1.2)
            + 0.20 * (1.0 - eff)
            + 0.15 * _clamp((range_ratio - 1.0) / 1.0)
        )

        progress_decay = _clamp(1.0 - _clamp(abs(eff_prev) if eff_prev else 0.0))
        climax = _clamp(
            0.35 * _clamp((ext_atr - 2.5) / 2.5)
            + 0.30 * _clamp((cntr_wick - 0.4) / 0.8)
            + 0.20 * progress_decay
            + 0.15 * (1.0 - _clamp(cont_body / 1.0))
        )

        # ── 6. score the scenario families (recon §5, master addendum A-I) ────
        scores = {
            "IMPULSE_NO_RETEST": _clamp(impulse_continuation * _clamp(leg_size / 3.0)),
            "SHALLOW_PULLBACK": _clamp(eff * 1.2) * (1.0 - _clamp(retrace_frac / 0.35)),
            "DEEP_PULLBACK": _clamp(retrace_frac / 0.5) * _clamp(eff / 0.5),
            "COMPRESSION": _clamp((1.0 - _clamp(range_ratio / 1.0))) * (1.0 - eff) * _clamp(1.4 - vol_ratio),
            "BALANCED_ROTATION": (1.0 - eff) * _clamp(1.0 - abs(loc - 0.5) * 2.0),
            "STAIRCASE": _clamp(eff / 0.6) * (1.0 - _clamp(retrace_bars / 4.0)) * _clamp(leg_size / 3.0),
            "SWEEP_REVERSE": 1.0 if sweep_against else 0.0,
            "SWEEP_CONTINUATION": 1.0 if sweep_for else 0.0,
            "CLIMAX_EXHAUSTION": climax,
            "FAILED_BREAK": 1.0 if (failed_up or failed_dn) else 0.0,
            "SLOW_GRIND": _clamp(1.3 - vol_ratio) * _clamp(eff / 0.5) * (1.0 - _clamp(cont_body / 0.7)),
            "POST_SPIKE_DIGESTION": 1.0 if (max((H[k] - L[k]) for k in range(max(0, i - 7), i + 1)) / atr > 2.0
                                           and r6 < 2.0) else 0.0,
        }
        best = max(scores, key=lambda k: scores[k])
        best_score = scores[best]
        family = best if best_score >= 0.45 else "UNCLEAR"

        # ── 6b. the addendum's additional situations (Part 2.2) ──────────────
        # These are reported alongside the family, not instead of it, so every
        # existing consumer is unchanged; they exist so the reasoning layer and
        # the path plays can recognise the cases the base twelve do not name.
        _broke = bool(broke_up or broke_dn)
        addendum = {
            "BREAKOUT_NO_RETEST": _clamp(eff) * (1.0 - _clamp(retrace_frac / 0.30)) if _broke else 0.0,
            "BREAKOUT_DEEP_RETEST": _clamp(retrace_frac / 0.60) if _broke else 0.0,
            "ACCEPTANCE_OUTSIDE_RANGE": (1.0 - _clamp(edge_atr / 0.30)) * _clamp(eff / 0.5) if _broke else 0.0,
            "SWEEP_NO_RECLAIM": 1.0 if ((H[i] > prior_hi and C[i] >= prior_hi - 0.10 * atr)
                                        or (L[i] < prior_lo and C[i] <= prior_lo + 0.10 * atr)) else 0.0,
            "LEVEL_WEAKENING": _clamp(wick_ratio / 1.2) * (1.0 - _clamp(eff / 0.5)),
            "CLIMACTIC_MOMENTUM": _clamp((ext_atr - 2.5) / 2.5) * _clamp(1.0 - progress_decay + 0.4),
            "EXTENDED_MOVE": _clamp((leg_size - 3.0) / 3.0),
            "COMPRESSION_BEFORE_EXPANSION": (_clamp(1.0 - range_ratio) * (1.0 - eff)
                                              * _clamp(1.4 - vol_ratio)),
        }
        reasoning = {
            "what": family,
            "no_retest_likely": round(_clamp(impulse_continuation * _clamp(leg_size / 3.0)), 3),
            "pullback_expected_deep": round(retrace_frac, 3),
            "volatility_unusual": round(unstable_vol, 3),
            "momentum_weakening": round(progress_decay, 3),
            "location": ("near_edge" if edge_atr <= 0.6 else
                         "mid_range" if abs(loc - 0.5) <= 0.15 else "in_range"),
            "close": round(C[i], 2),
        }

        out = dict(
            family=family, score=round(best_score, 3),
            scores={k: round(v, 3) for k, v in scores.items()},
            eff=round(eff, 3), eff_prev=round(_safe(eff_prev), 3), leg_dir=leg_dir,
            leg_size=round(leg_size, 2), retrace=round(retrace, 2),
            retrace_bars=int(retrace_bars), retrace_frac=round(retrace_frac, 3),
            overlap=round(1.0 - eff, 3), range_atr=round(range_atr, 2),
            range_ratio=round(range_ratio, 3), vol_ratio=round(vol_ratio, 3),
            wick_ratio=round(wick_ratio, 3), cont_body=round(cont_body, 3),
            cntr_body=round(cntr_body, 3), cntr_wick=round(cntr_wick, 3),
            ext_atr=round(ext_atr, 2), loc=round(loc, 3), edge_atr=round(edge_atr, 2),
            fresh_extreme=bool(fresh_extreme),
            sweep_against=bool(sweep_against), sweep_for=bool(sweep_for),
            broke_up=bool(broke_up), broke_dn=bool(broke_dn),
            failed_up=bool(failed_up), failed_dn=bool(failed_dn),
            impulse_continuation=round(impulse_continuation, 3),
            unstable_vol=round(unstable_vol, 3), climax=round(climax, 3),
            scenarios={k: round(v, 3) for k, v in addendum.items()},
            reasoning=reasoning,
        )
        return out
    except Exception:
        return dict(_EMPTY)


# ─────────────────────────────────────────────────────────────────────────────
# wiring: annotate every trade with the read it fired in
# ─────────────────────────────────────────────────────────────────────────────

def annotate(trade, df, i: int):
    """Attach the scenario read to the trade. Pure annotation — it changes no
    geometry. Consumers (path plays, gear shifts) read `trade['scenario']`."""
    if trade is None or not _sw("ATLAS_SCENARIO"):
        return trade
    try:
        trade = dict(trade)
        trade["scenario"] = read(df, i, trade.get("direction"))
    except Exception:
        pass
    return trade


def brief(scenario: dict) -> str:
    """One trader sentence, for logs and reports."""
    if not scenario:
        return "no read"
    return (f"{scenario.get('family', 'UNCLEAR')} "
            f"(eff {scenario.get('eff')}, retrace {scenario.get('retrace_frac')} "
            f"of {scenario.get('leg_size')} ATR, vol x{scenario.get('vol_ratio')}, "
            f"no-retest {scenario.get('impulse_continuation')}, "
            f"unstable {scenario.get('unstable_vol')})")
