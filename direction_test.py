"""
direction_test.py — does REGIME + DIRECTION AGREEMENT separate winners from
losers in the recorded journals?  Builds the consensus from the engine's own
two-sided read + the bar's regime/mkt_mode/dir_bias and buckets PnL by whether
the emitted trade agrees.

Usage: python3 direction_test.py results/nov16_20 results/fix results/fix17
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict


def consensus(d, direction):
    """Return (score, parts) for agreement between the trade direction and the
    bar's own read.  score > 0 = agrees, < 0 = contradicts."""
    parts = {}
    # 1. mkt_mode
    mm = str(d.get("mkt_mode") or "").upper()
    mm_dir = "LONG" if mm == "TREND_UP" else ("SHORT" if mm == "TREND_DOWN" else None)
    parts["mkt_mode"] = (0 if mm_dir is None else (1 if mm_dir == direction else -1))
    # 2. regime
    reg = str(d.get("regime") or "").upper()
    reg_dir = "LONG" if reg.endswith("UP") else ("SHORT" if reg.endswith("DOWN") else None)
    parts["regime"] = (0 if reg_dir is None else (1 if reg_dir == direction else -1))
    # 3. dir_bias (row)
    try:
        db = float(d.get("dir_bias") or 0.0)
    except Exception:
        db = 0.0
    db_dir = "LONG" if db > 0.15 else ("SHORT" if db < -0.15 else None)
    parts["dir_bias"] = (0 if db_dir is None else (1 if db_dir == direction else -1))
    # 4. the read's own H4 direction for THIS side
    r = d.get("read_long") if direction == "LONG" else d.get("read_short")
    r = r or {}
    h4 = str(r.get("h4_direction") or "").upper()
    parts["h4"] = (0 if h4 not in ("LONG", "SHORT") else (1 if h4 == direction else -1))
    parts["scenario"] = str(r.get("scenario") or "")
    parts["quality"] = float(r.get("quality") or 0.0)
    parts["h4_strength"] = float(r.get("h4_strength") or 0.0)
    return sum(parts[k] for k in ("mkt_mode", "regime", "dir_bias", "h4")), parts


def main():
    dirs = sys.argv[1:] or ["results/nov16_20"]
    rows = []
    for dirname in dirs:
        for p in sorted(glob.glob(os.path.join(dirname, "*.journal.jsonl"))):
            for line in open(p):
                d = json.loads(line)
                s = d.get("signal")
                if not s:
                    continue
                pnl = s.get("pnl")
                if pnl is None:
                    continue
                direction = str(s.get("direction") or "").upper()
                if direction not in ("LONG", "SHORT"):
                    continue
                score, parts = consensus(d, direction)
                rows.append(dict(dir=dirname, day=os.path.basename(p)[:10],
                                 direction=direction, path=s.get("path"),
                                 pnl=pnl, score=score, **parts))
    print(f"total trades: {len(rows)}")

    def bucket(name, key):
        g = defaultdict(list)
        for r in rows:
            g[key(r)].append(r)
        print(f"\n## {name}")
        for k in sorted(g, key=lambda x: str(x)):
            v = g[k]
            w = sum(1 for r in v if r["pnl"] > 0)
            pnl = sum(r["pnl"] for r in v)
            print(f"  {str(k):22s} n={len(v):3d} W={w:2d} "
                  f"WR={100*w/len(v):5.1f}% pnl={pnl:+9.2f}")

    bucket("agreement score (sum of 4 dims)", lambda r: r["score"])
    bucket("score sign", lambda r: "AGREE" if r["score"] > 0 else
           ("NEUTRAL" if r["score"] == 0 else "CONTRADICT"))
    bucket("h4 agrees?", lambda r: r["h4"])
    bucket("mkt_mode agrees?", lambda r: r["mkt_mode"])
    bucket("regime agrees?", lambda r: r["regime"])
    bucket("dir_bias agrees?", lambda r: r["dir_bias"])
    bucket("read scenario", lambda r: r["scenario"])
    bucket("h4_strength bucket", lambda r: ("strong" if r["h4_strength"] >= 0.5
                                            else "weak"))
    # the key interaction: strong H4 read + contradiction
    print("\n## strong-H4 (>=0.5) contradiction")
    for label, key in [("H4 contradicted & strong",
                        lambda r: r["h4"] == -1 and r["h4_strength"] >= 0.5),
                       ("H4 contradicted & quality>=0.5",
                        lambda r: r["h4"] == -1 and r["quality"] >= 0.5),
                       ("score<=-2", lambda r: r["score"] <= -2)]:
        v = [r for r in rows if key(r)]
        if v:
            w = sum(1 for r in v if r["pnl"] > 0)
            print(f"  {label:32s} n={len(v):3d} W={w:2d} WR={100*w/len(v):5.1f}% "
                  f"pnl={sum(r['pnl'] for r in v):+9.2f}")


if __name__ == "__main__":
    main()
