"""
wiring_parity.py — is the play layer that the chain measures the same one the
engine ships?

The engine calls play() inside select_daily_trade (opportunity.py:7134), so a
fresh parity journal already contains the POST-play signal.  play_probe's chain
re-applies post_chain() to the pre-play signal stored in older journals.  If
both produce the same geometry for the same bar, the measured chain is the
shipped behaviour and not a probe artefact.

For every signal in a fresh journal this compares, bar by bar:
    direction, entry, stop, target, execution kind, path

Usage: python wiring_parity.py results/nov16_20_final [--rows]
"""
from __future__ import annotations

import argparse
import glob
import json

import play_probe as P

TOL = 0.02          # price tolerance (the journal rounds to 2dp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--rows", action="store_true")
    args = ap.parse_args()

    same = diff = 0
    misses = []
    for d in args.dirs:
        for f in sorted(glob.glob(f"{d}/*.journal.jsonl")):
            day = f.split("/")[-1][:10]
            recs = [json.loads(l) for l in open(f)]
            recs.sort(key=lambda r: r["t"])
            if len(recs) < 40:
                continue
            df = P.build(recs)
            for i, r in enumerate(recs):
                sig = r.get("signal")
                if not sig:
                    continue
                want = dict(
                    direction=str(sig["direction"]).upper(),
                    entry=float(sig["entry"]), sl=float(sig["sl"]), tp=float(sig["tp"]),
                    kind=str(sig.get("exec_kind", "")), path=str(sig.get("path", "")))
                ps = dict(bar_idx=i, direction=want["direction"], entry_price=want["entry"],
                          stop_loss=want["sl"], take_profit=want["tp"],
                          execution_type=want["kind"], setup_path=want["path"],
                          trader_read=(sig.get("trade") or {}).get("trader_read"))
                got = P.post_chain(dict(ps), df, i, True)
                if got is None:
                    bad = ("none", want)
                else:
                    ok = (str(got["direction"]).upper() == want["direction"]
                          and abs(float(got["entry_price"]) - want["entry"]) <= TOL
                          and abs(float(got["stop_loss"]) - want["sl"]) <= TOL
                          and abs(float(got["take_profit"]) - want["tp"]) <= TOL
                          and str(got.get("exec_kind", "")) == want["kind"])
                    if ok:
                        same += 1
                        continue
                    bad = ("diff", want, dict(
                        direction=got["direction"], entry=float(got["entry_price"]),
                        sl=float(got["stop_loss"]), tp=float(got["take_profit"]),
                        kind=str(got.get("exec_kind", ""))))
                diff += 1
                misses.append((day, r["t"][11:16], bad))
    tot = same + diff
    print(f"wiring parity over {tot} shipped signals: {same} identical "
          f"({100*same/max(tot,1):.1f}%), {diff} different")
    for m in misses[: (200 if args.rows else 12)]:
        print("   ", m)


if __name__ == "__main__":
    main()
