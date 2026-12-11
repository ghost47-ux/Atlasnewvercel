"""
path_audit.py — which path works in which market state.

The complaint this answers: "different scenarios need different adaptations".
A single accept/reject verdict per path is not that answer -- a path can be
right in a trend and wrong in a range. This reads finished journals (raw
baseline signals, honest fills) and cross-tabulates every path against the
scenario features that were true at the decision bar:

  regime            TRENDING_UP / TRENDING_DOWN / RANGING / ...
  sub-classifier    ACCELERATING / DECELERATING / COMPRESSION / ...
  leg character     DISPLACEMENT / GRIND / CHOP   (entry_style.leg_state)
  location          where the close sat in the 96-bar dealing range
  agreement         did the trade direction agree with the market mode

Nothing is simulated here beyond the same honest fill model probe.py uses, so
the numbers are directly comparable with `probe.py --enable`.

Usage:
    python path_audit.py results/p0_week results/oos_base results/sept_base
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict

import probe
from trading_engine import entry_style as ES
from trading_engine import regime_arm as RA


def load(dirs):
    recs = defaultdict(list)
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.journal.jsonl")):
            for line in open(f):
                r = json.loads(line)
                recs[r["t"][:10]].append(r)
    for k in recs:
        recs[k].sort(key=lambda r: r["t"])
    return recs


def _pos_bucket(df, i):
    p = ES.dealing_range_position(df, i)
    if p >= 0.66:
        return "range_high"
    if p <= 0.34:
        return "range_low"
    return "range_mid"


def collect(recs_by_day):
    """One row per raw signal, with the state features that were true then."""
    rows = []
    for day, recs in recs_by_day.items():
        df = probe.build(recs)
        for i, r in enumerate(recs):
            sig = r.get("signal")
            if not sig:
                continue
            t = dict(sig["trade"])
            one = probe.pd.DataFrame({"high": [df["high"].iloc[i]], "low": [df["low"].iloc[i]],
                                      "close": [df["close"].iloc[i]]})
            t = probe._reprice_unreachable_retest(t, one, 0)
            o = probe.simulate(i, t["direction"], float(t["entry_price"]),
                               float(t["stop_loss"]), float(t["take_profit"]),
                               df["high"].to_numpy(float), df["low"].to_numpy(float),
                               df["close"].to_numpy(float), 8)
            risk = abs(float(t["entry_price"]) - float(t["stop_loss"]))
            o["R"] = round(o["pnl"] / risk, 2) if risk > 0 and o["outcome"] != "MISSED" else 0.0
            trend = ("LONG" if "UP" in str(r.get("mkt_mode", ""))
                     else "SHORT" if "DOWN" in str(r.get("mkt_mode", "")) else "RANGE")
            d = str(t.get("direction", "")).upper()
            rows.append(dict(
                path=sig["path"], t=r["t"], outcome=o["outcome"], pnl=o["pnl"], R=o["R"],
                regime=str(r.get("regime", "")), sub=str(r.get("sub", "")),
                leg=ES.leg_state(df, i)["kind"], pos=_pos_bucket(df, i),
                agree=("with_trend" if trend == d else
                       "counter" if trend != "RANGE" else "no_trend"),
                extension=round(RA.extension_atr(df, i, d), 2),
            ))
    return rows


def table(rows, key, title, min_n=2):
    agg = defaultdict(list)
    for r in rows:
        agg[(r["path"], r[key])].append(r)
    print(f"\n{title}")
    print(f"  {'path':<22}{key:<16}{'n':>3s}{'fill':>5s}{'WR':>7s}{'PnL':>9s}{'R':>7s}")
    for (path, val), rs in sorted(agg.items()):
        s = probe.stats(rs)
        if s["n"] < min_n:
            continue
        print(f"  {path:<22}{str(val):<16}{s['n']:>3d}{s['filled']:>5d}"
              f"{s['wr']:>6.1f}%{s['pnl']:>+9.2f}{s['R']:>+7.2f}")


def main():
    dirs = sys.argv[1:] or ["results/p0_week"]
    recs = load(dirs)
    rows = collect(recs)
    print(f"path audit over {', '.join(dirs)}: {len(rows)} raw signals, "
          f"{sum(1 for r in rows if r['outcome'] not in (None, 'MISSED'))} filled")
    for key, title in (("regime", "path x regime"),
                       ("sub", "path x sub-classifier"),
                       ("leg", "path x leg character"),
                       ("pos", "path x dealing-range location"),
                       ("agree", "path x trend agreement")):
        table(rows, key, title)
    print("\nper-path totals")
    s = probe.stats(rows)
    print(f"  {'path':<22}{'n':>3s}{'fill':>5s}{'WR':>7s}{'PnL':>9s}")
    for p in sorted({r["path"] for r in rows}):
        ps = probe.stats([r for r in rows if r["path"] == p])
        print(f"  {p:<22}{ps['n']:>3d}{ps['filled']:>5d}{ps['wr']:>6.1f}%{ps['pnl']:>+9.2f}")


if __name__ == "__main__":
    main()
