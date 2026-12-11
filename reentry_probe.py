"""
reentry_probe.py — where the `direction_correct_entry_wrong` re-entry dies.

Replays every bar of the journal tapes through the same gates `_reentry_play`
uses, in the same order, and prints how many bars survive each one.  The first
gate whose count collapses is the cause, not a guess.

Usage:
    python reentry_probe.py
"""
from __future__ import annotations

import numpy as np

import play_probe as P
from trading_engine.path_plays import (REENTRY_LOOK, MIN_RR,
                                       REENTRY_MAX_RISK_ATR, REENTRY_MIN_RISK_ATR,
                                       REENTRY_MIN_SCORE, TIGHT_FLOOR_ATR,
                                       _atr, _htf_proxy, _reentry_setup, _sgn)


def main() -> None:
    from trading_engine.reentry import ReentryEngine

    gate = {k: 0 for k in ("bars", "setup", "risk_ok", "rr_ok", "engine_ok",
                           "trade")}
    refusals = {}
    hits = []
    for day in sorted(P.load(P.FINAL_DIRS)):
        recs = P.load(P.FINAL_DIRS)[day]
        df = P.build(recs)
        for i in range(REENTRY_LOOK + 4, len(df)):
            a = _atr(df, i)
            if not np.isfinite(a) or a <= 0:
                continue
            slope = _htf_proxy(df, i)
            for d in ("LONG", "SHORT"):
                s = _sgn(d)
                gate["bars"] += 1
                st = _reentry_setup(df, i, d)
                if st is None:
                    continue
                gate["setup"] += 1
                level = float(st["level"])
                k0 = int(st["base_idx"])
                ext, ext_i = float(st["sweep"]), int(st["sweep_idx"])
                target, close = float(st["target"]), float(st["close"])
                stop = ext - s * max(TIGHT_FLOOR_ATR, 0.30) * a
                risk = (close - stop) * s
                if not (REENTRY_MIN_RISK_ATR * a <= risk <= REENTRY_MAX_RISK_ATR * a):
                    k = f"risk {risk / a:.2f} ATR outside cap"
                    refusals[k] = refusals.get(k, 0) + 1
                    continue
                gate["risk_ok"] += 1
                if (target - close) * s < MIN_RR * risk:
                    k = f"RR {abs(target - close) / max(risk, 1e-9):.2f} < {MIN_RR}"
                    refusals[k] = refusals.get(k, 0) + 1
                    continue
                gate["rr_ok"] += 1
                eng = ReentryEngine(max_reentries=1)
                eng.start_campaign(d, "REENTRY_RECLAIM", entry_price=level,
                                   stop_loss=stop, target=target,
                                   htf_bias=slope, bar_idx=k0, origin="SWEEP_RECLAIM")
                eng.campaign.last_displacement_bar = k0
                cand = eng.probe_reentry(df, i, slope, registry=None,
                                         min_score=REENTRY_MIN_SCORE,
                                         poi_hint=level, stop_hint=stop,
                                         target_hint=target, min_rr=MIN_RR)
                if cand is None:
                    why = ("lifecycle invalidated" if not eng.campaign.is_active()
                           else "lifecycle exhausted"
                           if eng.campaign.exhaustion_score > 0.75
                           else "no POI / geometry / score")
                    refusals[f"engine: {why}"] = refusals.get(f"engine: {why}", 0) + 1
                    continue
                gate["engine_ok"] += 1
                gate["trade"] += 1
                hits.append((df["datetime"].iloc[i], d, level, ext, close,
                             (close - stop) / a, abs(target - close) / risk,
                             i - ext_i, cand.score))
    print("## FUNNEL")
    for k, v in gate.items():
        print(f"   {k:10s} {v:5d}")
    print("\n## REFUSALS after 'leg found'")
    for k, v in sorted(refusals.items(), key=lambda kv: -kv[1])[:12]:
        print(f"   {v:5d}  {k}")
    print(f"\n## RE-ENTRIES THAT WOULD FIRE ({len(hits)})")
    for t, d, lvl, ext, cl, rk, rr, age, sc in hits[:40]:
        print(f"   {str(t)[:16]} {d:5s} base {lvl:.2f} swept {ext:.2f} at {cl:.2f} "
              f"| risk {rk:.2f} ATR RR {rr:.2f} sweep age {age} score {sc:.2f}")


if __name__ == "__main__":
    main()