"""
carry_probe.py — why the geometry-preserving carry is refused.

Runs the chain, then re-plays `_nearer_carry` on each MISSED quote and prints
every constraint with its value, so the conversion is fixed at its cause.

Usage:
    python carry_probe.py
"""
from __future__ import annotations

import play_probe as P
from fast_parity import simulate


def main() -> None:
    from trading_engine.path_plays import (_atr, _sgn, _nearer_carry, _valid_rewrite,
                                           TIGHT_FLOOR_ATR, MIN_RR, MIN_DELTA_ATR,
                                           MAX_MOVE_ATR, FILL_WISH_ATR, FILL_MIN_PROB)
    from trading_engine.entry_style import _ref_swings, _ref_tape
    from trading_engine.entry_intel import fill_probability

    recs_by_day = P.load(P.FINAL_DIRS)
    for day in sorted(recs_by_day):
        recs = recs_by_day[day]
        df = P.build(recs)
        H = df["high"].to_numpy(float)
        L = df["low"].to_numpy(float)
        C = df["close"].to_numpy(float)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            ps = None
            if sig:
                ps = dict(bar_idx=i, direction=str(sig["direction"]).upper(),
                          entry_price=float(sig["entry"]), stop_loss=float(sig["sl"]),
                          take_profit=float(sig["tp"]),
                          execution_type=sig.get("exec_kind", "LIMIT"),
                          setup_path=str(sig.get("path", "")))
            tr = P.post_chain(dict(ps), df, i, True) if ps else None
            if tr is None:
                continue
            s0 = simulate(i, tr["direction"], float(tr["entry_price"]),
                          float(tr["stop_loss"]), float(tr["take_profit"]),
                          H, L, C, P.LEDGER)
            if s0["outcome"] != "MISSED":
                continue
            d = str(tr["direction"]).upper()
            s = _sgn(d)
            a = _atr(df, i)
            close = float(df["close"].iloc[i])
            e, sl, tp = (float(tr["entry_price"]), float(tr["stop_loss"]),
                         float(tr["take_profit"]))
            x = (close - e) * s / a
            why = []
            carried = _nearer_carry(tr, df, i, 0.60)
            refs = [float(p) for p, _k in (_ref_swings(df, i) + _ref_tape(df, i))
                    if 0.05 * a < (close - float(p)) * s < (close - e) * s]
            if not refs:
                why.append("no nearer reference")
            else:
                cand = max(refs, key=lambda p: (close - p) * s)
                why.append(f"nearest ref x={(close - cand) * s / a:.2f}")
                if abs(cand - e) < MIN_DELTA_ATR * a:
                    why.append("delta < MIN_DELTA")
                if (close - cand) * s / a > FILL_WISH_ATR:
                    why.append("still a wish")
                if fill_probability(df, i, d, cand) < FILL_MIN_PROB:
                    why.append(f"fp {fill_probability(df, i, d, cand):.2f} < {FILL_MIN_PROB}")
                risk_old = abs(e - sl)
                if abs(tp - cand) / risk_old < MIN_RR:
                    why.append(f"RR@carry {abs(tp - cand) / risk_old:.2f} < {MIN_RR}")
                if not (TIGHT_FLOOR_ATR * a <= risk_old <= MAX_MOVE_ATR * a):
                    why.append("risk outside floor/ceiling")
                if (tp - cand) * s <= 0:
                    why.append("target wrong side")
            print(f"{r['t'][:16]} {str(tr.get('setup_path'))[:22]:22s} {d:5s} "
                  f"x={x:+.2f} risk={abs(e - sl) / a:.2f} "
                  f"{'CARRIED' if carried is not None else 'refused'} | "
                  f"{'; '.join(why)[:110]}")


if __name__ == "__main__":
    main()