"""
sweep_probe.py — why the reclaim conversion is (not) applied.

For every signal whose tape swept a level against the thesis, print the
reclaim geometry the play would quote and the exact constraint that refuses
it, so the conversion is fixed at its cause instead of being loosened.

Usage:
    python sweep_probe.py
"""
from __future__ import annotations

import numpy as np

import play_probe as P


def main() -> None:
    from trading_engine.scenario import read as scread
    from trading_engine.path_plays import (_atr, _sgn, _play_sweep,
                                           _valid_rewrite, _clearance,
                                           TIGHT_FLOOR_ATR, MAX_MOVE_ATR,
                                           MIN_RR, _arrays)

    recs_by_day = P.load(P.FINAL_DIRS)
    n = 0
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = P.build(recs)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            d = str(sig["direction"]).upper()
            sc = scread(df, i, d)
            if not (bool(sc.get("sweep_against")) or bool(sc.get("sweep_for"))):
                continue
            a = _atr(df, i)
            s = _sgn(d)
            close = float(df["close"].iloc[i])
            e, sl, tp = float(sig["entry"]), float(sig["sl"]), float(sig["tp"])
            O, H, L, C = _arrays(df)
            lo = max(0, i - 8)
            lvl = float(np.min(L[lo:i + 1])) if s > 0 else float(np.max(H[lo:i + 1]))
            stop = (lvl - _clearance(df, i, a)) if s > 0 else (lvl + _clearance(df, i, a))
            risk_old = abs(e - sl)
            risk_new = abs(lvl - stop)
            x_new = (close - lvl) * s
            why = []
            if abs(close - lvl) > MAX_MOVE_ATR * a:
                why.append("beyond MAX_MOVE")
            if abs(lvl - e) <= 0.10 * a:
                why.append("already at the level")
            if not (TIGHT_FLOOR_ATR * a <= risk_new <= MAX_MOVE_ATR * a):
                why.append(f"risk {risk_new / a:.2f} outside floor/ceiling")
            if risk_new > risk_old + 1e-9:
                why.append(f"wider stop {risk_new / a:.2f} > {risk_old / a:.2f}")
            if (tp - lvl) * s <= 0:
                why.append("target on the wrong side")
            elif abs(tp - lvl) / max(risk_new, 1e-9) < MIN_RR - 1e-9:
                why.append(f"RR {abs(tp - lvl) / risk_new:.2f} < {MIN_RR}")
            ps = dict(bar_idx=i, direction=d, entry_price=e, stop_loss=sl,
                      take_profit=tp, execution_type=sig.get("exec_kind", "LIMIT"),
                      setup_path=str(sig.get("path", "")))
            out = _play_sweep(dict(ps), df, i, sc, "")
            n += 1
            print(f"{r['t'][:16]} {str(sig.get('path'))[:20]:20s} {d:5s} "
                  f"x={x_new / a:+.2f} reclaim={lvl:.2f} risk {risk_old / a:.2f}"
                  f"->{risk_new / a:.2f} | {'APPLIED' if out is not ps else 'refused'}"
                  f" {('; '.join(why))[:90]}")
    print(f"\n{n} sweep signals")


if __name__ == "__main__":
    main()