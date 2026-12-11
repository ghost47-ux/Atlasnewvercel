"""pa_tape_study.py — read the tape itself, before deciding anything.

Every number here comes from the continuous 15M gold tape (and its hourly
aggregate), not from engine labels.  The questions are the ones a trader asks
in front of the chart:

  1. LEVELS.  When gold reaches a price it has already traded at, does it hold
     there or sweep through?  By kind (15M swing, H1 pivot, prior day, session
     open) and by how many times the price was already tested.
  2. PULLBACK DEPTH.  After a real displacement, how deep does the retrace
     actually go, in ATR?  A quote deeper than that is a wish.
  3. ENTRY DISTANCE.  In a trend worth joining, does entering closer pay more
     than waiting for a deeper retrace -- and by how much, in R?
  4. TARGET.  Given that entry, what objective has the best expectancy: a fixed
     R multiple, or the next level the tape has to travel to?
  5. CONTINUATION vs FADE by regime, from forward returns.

  python3 pa_tape_study.py
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

CACHES = ("cache/sept", "cache/unseen_oct", "cache/recent")


def load_tf(tf: str) -> pd.DataFrame:
    frames = []
    for c in CACHES:
        f = os.path.join(c, f"XAUUSD_{tf}.csv")
        if os.path.exists(f):
            frames.append(pd.read_csv(f, parse_dates=["datetime"]))
    if not frames:
        raise SystemExit("no cache data")
    df = pd.concat(frames).drop_duplicates("datetime").sort_values("datetime")
    return df.reset_index(drop=True)


def atr(df: pd.DataFrame, n: int = 14) -> np.ndarray:
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    out = pd.Series(tr).rolling(n).mean().to_numpy().copy()
    out[:n] = tr[:n].mean()
    return out


def pct(xs, qs=(0.25, 0.5, 0.75, 0.9)):
    if not len(xs):
        return "-"
    return " ".join(f"{np.percentile(xs, q * 100):.2f}" for q in qs)


def build_levels(df, i, a, h1):
    """The same left-look the decision layer gets: pivots, H1 pivots, PDH/PDL,
    prior close and session open, clustered within 0.18 ATR."""
    H, L = df["high"].to_numpy(float), df["low"].to_numpy(float)
    pts = []
    k, look = 2, 96
    for j in range(max(k, i - look), i - k + 1):
        if H[j] >= H[j - k:j + k + 1].max():
            pts.append((H[j], "SWING", j))
        if L[j] <= L[j - k:j + k + 1].min():
            pts.append((L[j], "SWING", j))
    # H1 pivots from the hourly frame, only hours that closed
    dt = df["datetime"].iloc[i]
    hh = h1[h1["datetime"] <= dt]
    if len(hh) > 6:
        hh = hh.tail(40).reset_index(drop=True)
        for j in range(1, len(hh) - 1):
            if hh["high"].iloc[j] >= hh["high"].iloc[j - 1] and \
                    hh["high"].iloc[j] >= hh["high"].iloc[j + 1]:
                pts.append((float(hh["high"].iloc[j]), "H1", j))
            if hh["low"].iloc[j] <= hh["low"].iloc[j - 1] and \
                    hh["low"].iloc[j] <= hh["low"].iloc[j + 1]:
                pts.append((float(hh["low"].iloc[j]), "H1", j))
    # prior day
    day = dt.date()
    mask = df["datetime"].dt.date.to_numpy() < day
    if mask.any():
        prev = df[mask].iloc[-96:]
        if len(prev):
            pts.append((float(prev["high"].max()), "PDH", i))
            pts.append((float(prev["low"].min()), "PDL", i))
            pts.append((float(prev["close"].iloc[-1]), "PREV_CLOSE", i))
    today = df[(df["datetime"].dt.date == day) & (df.index <= i)]
    if len(today):
        pts.append((float(today["open"].iloc[0]), "SESSION_OPEN", i))
    # cluster
    pts.sort(key=lambda p: p[0])
    tol = 0.18 * a
    groups = [[pts[0]]] if pts else []
    for p in pts[1:]:
        if p[0] - groups[-1][-1][0] <= tol:
            groups[-1].append(p)
        else:
            groups.append([p])
    out = []
    for g in groups:
        out.append(dict(price=float(np.mean([p[0] for p in g])),
                        touches=len(g),
                        kinds=sorted({p[1] for p in g})))
    return out


def level_reactions(df, a, h1, look_fwd=8, tol=0.08, min_gap=8):
    """First touch of a left-hand level: does it hold, or is it swept?"""
    H, L, C = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    rows = []
    n = len(df)
    for i in range(200, n - look_fwd - 4, 3):
        at = a[i]
        if not np.isfinite(at) or at <= 0:
            continue
        for lv in build_levels(df, i, at, h1):
            p = lv["price"]
            # touched this bar, and not touched in the previous min_gap bars
            touched_low = L[i] <= p + tol * at and L[i] >= p - 0.6 * at
            touched_high = H[i] >= p - tol * at and H[i] <= p + 0.6 * at
            if not (touched_low or touched_high):
                continue
            recent = (L[max(0, i - min_gap):i] <= p + tol * at) & \
                     (L[max(0, i - min_gap):i] >= p - 0.6 * at)
            if recent.any():
                continue
            fwd = df.iloc[i + 1:i + 1 + look_fwd]
            if not len(fwd):
                continue
            up = (fwd["high"].max() - p) / at
            dn = (p - fwd["low"].min()) / at
            held_up = bool((fwd["close"] > p + 0.10 * at).any())
            broke_dn = bool((fwd["close"] < p - 0.25 * at).any())
            rows.append(dict(kind="+".join(lv["kinds"]), touches=lv["touches"],
                             up=up, dn=dn, held_up=held_up, broke_dn=broke_dn))
    return pd.DataFrame(rows)


def pullback_depth(df, a, min_leg=1.5, max_bars=8):
    H, L, C = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    out = []
    n = len(df)
    for i in range(200, n - 24):
        at = a[i]
        for s in (1, -1):
            # displacement leg ending at i
            for back in range(3, max_bars + 1):
                j = i - back
                if j < 1:
                    continue
                leg = (C[i] - C[j]) * s
                if leg < min_leg * at:
                    continue
                ext = H[i] if s > 0 else L[i]
                fut = df.iloc[i + 1:i + 17]
                if not len(fut):
                    continue
                depth = ((ext - fut["low"].min()) if s > 0
                         else (fut["high"].max() - ext)) / at
                out.append(dict(side="LONG" if s > 0 else "SHORT",
                                leg=leg / at, depth=max(0.0, depth)))
                break
    return pd.DataFrame(out)


def entry_distance(df, a, eff_min=0.35, stop_atr=1.0, fills=8, hold=24,
                   targets=(1.2, 2.0, 3.0)):
    """In an efficient trend, wait for X ATR retrace or take the market?"""
    H, L, C = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    res = {d: {t: [] for t in targets} for d in (0.0, 0.3, 0.5, 0.8)}
    reached = {d: 0 for d in (0.0, 0.3, 0.5, 0.8)}
    n = len(df)
    for i in range(200, n - hold - fills - 2):
        at = a[i]
        if not np.isfinite(at) or at <= 0:
            continue
        j = i - 24
        seg = C[j:i + 1]
        travel = np.abs(np.diff(seg)).sum()
        if travel <= 0:
            continue
        eff = (C[i] - C[j]) / travel
        if abs(eff) < eff_min:
            continue
        s = 1 if eff > 0 else -1
        close = C[i]
        for d in (0.0, 0.3, 0.5, 0.8):
            entry = close - s * d * at
            if d == 0.0:
                filled, fb = True, i
            else:
                filled, fb = False, None
                for k in range(i + 1, i + 1 + fills):
                    if (L[k] <= entry) if s > 0 else (H[k] >= entry):
                        filled, fb = True, k
                        break
            if not filled:
                continue
            reached[d] += 1
            stop = entry - s * stop_atr * at
            seg2 = df.iloc[fb:fb + hold]
            for t in targets:
                tp = entry + s * t * stop_atr * at
                hit = False
                for _, row in seg2.iterrows():
                    if s > 0:
                        if row["low"] <= stop:
                            break
                        if row["high"] >= tp:
                            hit = True
                            break
                    else:
                        if row["high"] >= stop:
                            break
                        if row["low"] <= tp:
                            hit = True
                            break
                res[d][t].append(t if hit else -1.0)
    rows = []
    for d in res:
        r = [f"{d:.1f} ATR", reached[d]]
        for t in targets:
            xs = res[d][t]
            if xs:
                r += [f"{100 * sum(1 for x in xs if x > 0) / len(xs):.0f}%",
                      f"{np.mean(xs):+.2f}R"]
            else:
                r += ["-", "-"]
        rows.append(r)
    return rows


def regime_forward(df, a):
    """What the tape did next, split by its own trend state (no labels)."""
    H, L, C = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    buckets = {"strong up": [], "weak up": [], "rotational": [],
               "weak down": [], "strong down": []}
    for i in range(200, len(df) - 16):
        at = a[i]
        j = i - 24
        seg = C[j:i + 1]
        travel = np.abs(np.diff(seg)).sum()
        if travel <= 0 or not np.isfinite(at):
            continue
        eff = (C[i] - C[j]) / travel
        fwd = (C[i + 16] - C[i]) / at
        key = ("strong up" if eff > 0.35 else "weak up" if eff > 0.15
               else "strong down" if eff < -0.35 else
               "weak down" if eff < -0.15 else "rotational")
        buckets[key].append(fwd)
    return {k: (len(v), np.mean(v) if v else 0.0,
                np.percentile(v, 75) if v else 0.0) for k, v in buckets.items()}


def main():
    d15 = load_tf("15min")
    h1 = load_tf("1h")
    a = atr(d15)
    print(f"tape: {len(d15)} 15M bars  {d15['datetime'].iloc[0]} -> "
          f"{d15['datetime'].iloc[-1]}   H1 bars {len(h1)}")

    print("\n== 1. LEVEL REACTIONS (first touch, next 8 bars)")
    lr = level_reactions(d15, a, h1)
    if len(lr):
        lr["group"] = np.where(lr["touches"] >= 2, ">=2 touches", "1 touch")
        for g, sub in lr.groupby("group"):
            print(f"  {g:12s} n={len(sub):4d}  held={100 * sub['held_up'].mean():5.1f}%"
                  f"  swept={100 * sub['broke_dn'].mean():5.1f}%"
                  f"  up p50/p75={np.percentile(sub['up'], 50):.2f}/"
                  f"{np.percentile(sub['up'], 75):.2f} ATR"
                  f"  dn p50/p75={np.percentile(sub['dn'], 50):.2f}/"
                  f"{np.percentile(sub['dn'], 75):.2f} ATR")
        for k, sub in lr.groupby("kind"):
            if len(sub) >= 25:
                print(f"  {k:22s} n={len(sub):4d} held={100 * sub['held_up'].mean():5.1f}%"
                      f" swept={100 * sub['broke_dn'].mean():5.1f}%")

    print("\n== 2. PULLBACK DEPTH after a >=1.5 ATR displacement")
    pd_ = pullback_depth(d15, a)
    if len(pd_):
        print(f"  n={len(pd_)}  depth ATR p25/p50/p75/p90 = {pct(pd_['depth'])}")
        for side, sub in pd_.groupby("side"):
            print(f"  {side:5s} n={len(sub):4d}  {pct(sub['depth'])}")

    print("\n== 3. ENTRY DISTANCE in an efficient trend (stop 1.0 ATR, 24-bar hold)")
    for row in entry_distance(d15, a):
        print("  " + "  ".join(str(x) for x in row))

    print("\n== 4. WHAT THE TAPE DID NEXT by its own state (16 bars, ATR)")
    for k, v in regime_forward(d15, a).items():
        print(f"  {k:11s} n={v[0]:5d}  mean {v[1]:+.2f}  p75 {v[2]:+.2f}")


if __name__ == "__main__":
    main()
