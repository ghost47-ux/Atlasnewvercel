"""
direction_probe.py — was the DIRECTION right, and what did it look like at the
decision bar?

For every signal the engine emitted on every journal tape:

  truth(d) = the 4h forward excursion on the signal's side exceeds the other
             side (`fwd.next4h_up_atr` vs `next4h_down_atr`, same horizon for
             every signal, no lookahead into the entry geometry).

Then the wrong ones are cross-tabbed against everything the engine already knew
at that bar -- its own two-sided market read, dir_bias, mkt_mode, htf_median,
h4/h1 regime, CRT flags, sweep flags, range position, extension -- because the
question is not "was it wrong" but "what did the read say while it did that".

Usage:
    python direction_probe.py                 # summary tables + worst cells
    python direction_probe.py --wrong         # every wrong-direction signal
    python direction_probe.py --min-edge 0.5  # only decisive forward moves
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import Counter, defaultdict


def load_all() -> list[dict]:
    out = []
    for f in sorted(glob.glob("results/*/*.journal.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if not r.get("signal"):
                continue
            r["_src"] = f.split("/")[1]
            out.append(r)
    return out


def truth(r: dict) -> tuple[bool, float]:
    """(direction correct, edge in ATR) over the same 4h horizon."""
    fwd = r.get("fwd") or {}
    up = float(fwd.get("next4h_up_atr") or fwd.get("up_atr") or 0.0)
    dn = float(fwd.get("next4h_down_atr") or fwd.get("down_atr") or 0.0)
    d = str(r["signal"].get("direction", "")).upper()
    if d == "LONG":
        return up > dn, up - dn
    return dn > up, dn - up


def features(r: dict) -> dict:
    sig = r["signal"]
    d = str(sig.get("direction", "")).upper()
    o = "SHORT" if d == "LONG" else "LONG"
    rl, rs = r.get("read_long") or {}, r.get("read_short") or {}
    mine, other = (rl, rs) if d == "LONG" else (rs, rl)
    fwd = r.get("fwd") or {}
    return dict(
        path=str(sig.get("path", "")),
        dir=d,
        quality=float(mine.get("quality") or 0.0),
        quality_other=float(other.get("quality") or 0.0),
        q_edge=float(mine.get("quality") or 0.0) - float(other.get("quality") or 0.0),
        scenario=str(mine.get("scenario", "")),
        h4_dir=str(mine.get("h4_direction", "")),
        h4_strength=float(mine.get("h4_strength") or 0.0),
        h4_regime=str(mine.get("h4_regime", "")),
        h1_regime=str(mine.get("h1_regime", "")),
        regime=str(r.get("regime", "")),
        sub=str(r.get("sub", "")),
        dir_bias=float(r.get("dir_bias") or 0.5),
        mkt_mode=str(r.get("mkt_mode", "")),
        htf_median=float(r.get("htf_median") or 0.0),
        session=str(r.get("session", "")),
        sweep_for=int(bool(mine.get("sweep_for"))),
        sweep_against=int(bool(mine.get("sweep_against"))),
        range_pos=float(mine.get("range_position") or 0.0),
        extension=float(mine.get("extension_atr") or 0.0),
        room_r=float(mine.get("room_r") or 0.0),
        loc_better=int(bool(mine.get("location_better"))),
        at_edge=int(bool(mine.get("at_range_edge"))),
        quality_up=float(r.get("read_long", {}).get("quality") or 0.0) > float(
            r.get("read_short", {}).get("quality") or 0.0),
        crt_dir=float((r.get("crt_flags") or {}).get("crt_dir") or 0.0),
        crt_htf_ok=int(bool((r.get("crt_flags") or {}).get("crt_htf_ok"))),
        crt_rr=float((r.get("crt_flags") or {}).get("crt_structural_rr") or 0.0),
        exec_kind=str(sig.get("exec_kind", "")),
        hour=int(str(r.get("t", ""))[11:13] or 0),
        outcome=str(r.get("outcome", "")),
        up4=float(fwd.get("next4h_up_atr") or 0.0),
        dn4=float(fwd.get("next4h_down_atr") or 0.0),
    )


def rate(rows: list[dict]) -> str:
    if not rows:
        return "   -"
    ok = sum(1 for _, t, _ in rows if t)
    pnl = sum(e if t else -e for _, t, e in rows)
    return f"n {len(rows):3d}  dir-right {100 * ok / len(rows):5.1f}%  edge-sum {pnl:+7.2f}"


def bucket(rows, name, fn) -> None:
    groups = defaultdict(list)
    for r in rows:
        groups[fn(r)].append(r)
    print(f"\n## by {name}")
    for k in sorted(groups, key=lambda k: str(k)):
        print(f"   {str(k):22s} {rate(groups[k])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrong", action="store_true")
    ap.add_argument("--min-edge", type=float, default=0.0,
                    help="only count signals whose forward move was at least this "
                         "many ATR one-sided")
    args = ap.parse_args()

    recs = load_all()
    rows = []
    for r in recs:
        t, edge = truth(r)
        if abs(edge) < args.min_edge:
            continue
        rows.append((features(r), t, edge))

    ok = sum(1 for _, t, _ in rows if t)
    print(f"signals {len(rows)} from {len({r['_src'] for r in recs})} tape dirs  "
          f"(min forward edge {args.min_edge} ATR)")
    print(f"DIRECTION RIGHT {ok}/{len(rows)} = {100 * ok / len(rows):.1f}%")
    wrong = [(f, t, e) for f, t, e in rows if not t]
    print(f"wrong: {len(wrong)}  worst |edge|: "
          f"{sorted((round(abs(e), 2) for _, _, e in wrong), reverse=True)[:8]}")

    bucket(rows, "path", lambda r: r[0]["path"])
    bucket(rows, "the engine's own read (quality edge)",
           lambda r: ("read agrees" if r[0]["q_edge"] > 0.05 else
                      "read disagrees" if r[0]["q_edge"] < -0.05 else "read flat"))
    bucket(rows, "dir_bias bucket",
           lambda r: f"{int(r[0]['dir_bias'] * 10) / 10:.1f}")
    bucket(rows, "mkt_mode", lambda r: r[0]["mkt_mode"])
    bucket(rows, "h4 direction vs signal", lambda r: r[0]["h4_dir"])
    bucket(rows, "h4 strength", lambda r: f"{int(r[0]['h4_strength'] * 5) / 5:.1f}")
    bucket(rows, "sweep read", lambda r: ("sweep_against" if r[0]["sweep_against"]
                                          else "sweep_for" if r[0]["sweep_for"]
                                          else "no sweep"))
    bucket(rows, "range position",
           lambda r: ("premium >0.7" if r[0]["range_pos"] > 0.7 else
                      "discount <0.3" if r[0]["range_pos"] < 0.3 else "mid"))
    bucket(rows, "extension atr",
           lambda r: (">2.0" if r[0]["extension"] > 2.0 else
                      ">1.0" if r[0]["extension"] > 1.0 else "<=1.0"))
    bucket(rows, "session hour (UTC)", lambda r: f"{r[0]['hour']:02d}")
    bucket(rows, "htf_median side",
           lambda r: ("above 0.5" if r[0]["htf_median"] > 0.5 else "below 0.5"))
    bucket(rows, "exec kind", lambda r: r[0]["exec_kind"])

    print("\n## compound: read disagreement + trend mode")
    for combo, sel in (
        ("read disagrees & TREND_*", lambda r: r[0]["q_edge"] < -0.05 and r[0]["mkt_mode"].startswith("TREND")),
        ("read disagrees & sweep_against", lambda r: r[0]["q_edge"] < -0.05 and r[0]["sweep_against"]),
        ("read agrees & no sweep", lambda r: r[0]["q_edge"] > 0.05 and not r[0]["sweep_for"] and not r[0]["sweep_against"]),
        ("dir_bias strong against", lambda r: (r[0]["dir_bias"] > 0.65 and r[0]["dir"] == "SHORT")
         or (r[0]["dir_bias"] < 0.35 and r[0]["dir"] == "LONG")),
        ("premium LONG / discount SHORT", lambda r: (r[0]["range_pos"] > 0.7 and r[0]["dir"] == "LONG")
         or (r[0]["range_pos"] < 0.3 and r[0]["dir"] == "SHORT")),
    ):
        sub = [r for r in rows if sel(r)]
        print(f"   {combo:32s} {rate(sub)}")

    if args.wrong:
        print("\n## EVERY WRONG-DIRECTION SIGNAL")
        for f, _, e in sorted(wrong, key=lambda r: r[2]):
            print(f"   {f['path'][:22]:22s} {f['dir']:5s} edge {e:+5.2f} "
                  f"q {f['quality']:.2f}/{f['quality_other']:.2f} bias {f['dir_bias']:.2f} "
                  f"{f['mkt_mode']:8s} h4 {f['h4_dir'][:5]:5s}({f['h4_strength']:.2f}) "
                  f"sw {f['sweep_for']}{f['sweep_against']} pos {f['range_pos']:.2f} "
                  f"ext {f['extension']:.2f} {f['sub'][:18]:18s} {f['outcome']}")


if __name__ == "__main__":
    main()
