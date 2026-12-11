"""
separator_test.py — find which decision-time OHLC dimension actually separates
winning from losing signals, over the recorded journals.

Computes MFE (in R) from the forward bars, and the read's own location/extension
features, then buckets PnL and WR by each.

Usage: python3 separator_test.py results/nov16_20 results/fix results/fix17
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict


def feats(d, s, bars):
    direction = str(s.get("direction") or "").upper()
    if direction not in ("LONG", "SHORT"):
        return None
    entry = s.get("entry")
    sl = s.get("sl")
    r = d.get("read_long") if direction == "LONG" else d.get("read_short")
    r = r or {}
    atr = d.get("atr") or 0.0
    try:
        risk = abs(float(entry) - float(sl))
    except Exception:
        risk = 0.0
    # MFE from forward bars (journal has the bar's own OHLC + we locate index)
    idx = None
    for j, b in enumerate(bars):
        if b is d:
            idx = j
            break
    mfe = 0.0
    mfe_res = None  # outcome the MFE path resolves to
    if idx is not None and risk > 0:
        try:
            ep = float(entry)
            slf, tpf = float(sl), float(s.get("tp"))
            for b in bars[idx + 1:]:
                if direction == "LONG":
                    fav = (b["h"] - ep) / risk
                    hit_sl = b["l"] <= slf
                    hit_tp = b["h"] >= tpf
                else:
                    fav = (ep - b["l"]) / risk
                    hit_sl = b["h"] >= slf
                    hit_tp = b["l"] <= tpf
                mfe = max(mfe, fav)
                if hit_sl:
                    mfe_res = "SL"
                    break
                if hit_tp:
                    mfe_res = "TP"
                    break
            if mfe_res is None:
                mfe_res = "EOD"
        except Exception:
            pass
    return dict(day=d.get("t", "")[:10], direction=direction,
                path=s.get("path"), pnl=s.get("pnl") or 0.0,
                win=1 if (s.get("pnl") or 0) > 0 else 0,
                mfe=round(mfe, 2), mfe_res=mfe_res,
                regime=str(d.get("regime") or ""),
                sub=str(d.get("sub") or ""),
                rscore=float(d.get("regime_score") or 0.0),
                session=str(d.get("session") or ""),
                ext=float(r.get("extension_atr") or 0.0),
                rpos=float(r.get("range_position") or 0.5),
                room=float(r.get("room_r") or 0.0),
                qual=float(r.get("quality") or 0.0),
                late=bool(r.get("late_chase")),
                hc=bool(r.get("hard_contradiction")),
                atr=float(atr or 0.0))


def main():
    dirs = sys.argv[1:] or ["results/nov16_20"]
    rows = []
    for dirname in dirs:
        for p in sorted(glob.glob(os.path.join(dirname, "*.journal.jsonl"))):
            bars = [json.loads(l) for l in open(p)]
            for d in bars:
                s = d.get("signal")
                if not s or s.get("pnl") is None:
                    continue
                f = feats(d, s, bars)
                if f:
                    rows.append(f)
    print(f"total trades: {len(rows)}   wins: {sum(r['win'] for r in rows)}")

    def bucket(name, key):
        g = defaultdict(list)
        for r in rows:
            g[key(r)].append(r)
        print(f"\n## {name}")
        for k in sorted(g, key=lambda x: str(x)):
            v = g[k]
            w = sum(x["win"] for x in v)
            print(f"  {str(k):24s} n={len(v):3d} W={w:2d} WR={100*w/len(v):5.1f}% "
                  f"pnl={sum(x['pnl'] for x in v):+9.2f} "
                  f"avgMFE={sum(x['mfe'] for x in v)/len(v):5.2f}")

    bucket("extension ATR", lambda r: ("<=0.5" if r["ext"] <= 0.5 else
                                       "0.5-1.0" if r["ext"] <= 1.0 else
                                       "1.0-1.5" if r["ext"] <= 1.5 else
                                       "1.5-2.0" if r["ext"] <= 2.0 else ">2.0"))
    bucket("range position", lambda r: ("bottom<=0.25" if r["rpos"] <= 0.25 else
                                        "0.25-0.45" if r["rpos"] <= 0.45 else
                                        "mid" if r["rpos"] <= 0.55 else
                                        "0.55-0.75" if r["rpos"] <= 0.75 else
                                        "top>=0.75"))
    bucket("regime score", lambda r: ("<=0.5" if r["rscore"] <= 0.5 else
                                      "0.5-0.62" if r["rscore"] <= 0.62 else
                                      "0.62-0.7" if r["rscore"] <= 0.70 else ">0.7"))
    bucket("sub-classifier", lambda r: r["sub"])
    bucket("session", lambda r: r["session"])
    bucket("room_r", lambda r: ("<1" if r["room"] < 1 else
                                "1-2" if r["room"] < 2 else ">=2"))
    bucket("read quality", lambda r: ("<0.4" if r["qual"] < 0.4 else
                                      "0.4-0.6" if r["qual"] < 0.6 else ">=0.6"))
    bucket("late_chase", lambda r: r["late"])
    bucket("hard_contradiction", lambda r: r["hc"])
    bucket("ATR", lambda r: ("<6" if r["atr"] < 6 else "6-10" if r["atr"] < 10 else ">=10"))
    # the gave-back population: won in the run but closed at a loss
    print("\n## gave-back (loss with MFE>=1R)")
    gb = [r for r in rows if r["win"] == 0 and r["mfe"] >= 1.0]
    print(f"  n={len(gb)}  pnl={sum(r['pnl'] for r in gb):+.2f}  "
          f"recovered if scratch={-sum(r['pnl'] for r in gb):+.2f}")
    for r in gb:
        print(f"   {r['day']} {r['path']:26s} {r['direction']:5s} "
              f"pnl {r['pnl']:+7.2f}  MFE {r['mfe']:.2f}R  {r['session']}")
    print("\n## near-miss (loss with MFE>=0.5R)")
    nm = [r for r in rows if r["win"] == 0 and 0.5 <= r["mfe"] < 1.0]
    print(f"  n={len(nm)}")


if __name__ == "__main__":
    main()
