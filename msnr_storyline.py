"""
msnr_storyline.py — "Fibo Story Line / cut the stem and the leaves" detector.

Read from the deck's pages 55-57. The pictures, not the translated text, define
the setup, and they define a SEQUENCE on two timeframes — which is exactly the
thing the bot currently lacks:

    H1   key low K  ->  rally  ->  pullback  ->  BOS leg to C (takes the prior high)
         ->  deep retracement that TESTS K and does not close through it
    M15  trigger: first close back above the recent swing after the test
    ENTRY  at that close (the reversal), STOP behind K, TARGET = fib extension
           of the whole stem K->C (the deck's examples print 35R / 57R)

Sell mirror: key high K, BOS down to C, rally back to test K, break down.

The "stem" is K->C; the "leaves" are the internal waves; "cut the stem and the
leaves" = place the entry where the retracement reaches the stem's origin and
project the target as an extension of the stem, not the next minor level.

Honest simulation: entry is the trigger close (a real price), SL beats TP inside
a bar, no exit on the entry bar.

Usage:
    python msnr_storyline.py --start 2026-11-09 --end 2026-11-21
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd


def _atr(df: pd.DataFrame, n: int = 14) -> np.ndarray:
    pc = df["close"].shift()
    tr = np.maximum(df["high"] - df["low"],
                    np.maximum((df["high"] - pc).abs(), (df["low"] - pc).abs()))
    return tr.rolling(n).mean().bfill().to_numpy(float)


def _pivots(df: pd.DataFrame, k: int):
    H, L = df["high"].to_numpy(float), df["low"].to_numpy(float)
    hi, lo = [], []
    for j in range(k, len(df) - k):
        if H[j] == H[j - k:j + k + 1].max():
            hi.append(j)
        if L[j] == L[j - k:j + k + 1].min():
            lo.append(j)
    return hi, lo


def h1_sequences(h1: pd.DataFrame, atr: np.ndarray, k: int = 3,
                 test_lo: float = -0.3, test_hi: float = 1.5,
                 min_leg_atr: float = 2.0):
    """
    Yield the H1 story contexts: a BOS leg whose origin key is being retested.

    Each context is dict(dir, key, key_time, bos, bos_time, test_time) and stays
    valid until the key is closed through or the BOS high is exceeded.
    """
    hi_p, lo_p = _pivots(h1, k)
    H, L, C = (h1["high"].to_numpy(float), h1["low"].to_numpy(float),
               h1["close"].to_numpy(float))
    T = h1["datetime"].to_numpy()
    out = []

    for K in lo_p:                                  # BUY: origin key low
        a = atr[K]
        if not np.isfinite(a) or a <= 0:
            continue
        after_hi = [j for j in hi_p if j > K + k]
        if len(after_hi) < 2:
            continue
        A = after_hi[0]
        for C_idx in [j for j in after_hi[1:] if H[j] > H[A] + 1e-9]:   # BOS
            leg = H[C_idx] - L[K]
            if leg < min_leg_atr * a:
                continue
            # a deep retracement that returns to the key zone, on a later bar
            test = None
            for j in range(C_idx + 1, min(C_idx + 120, len(h1))):
                if C[j] < L[K] - 0.3 * a:           # key broken on a close
                    break
                if L[j] <= L[K] + test_hi * a and L[j] >= L[K] + test_lo * a:
                    test = j
                    break
                if H[j] > H[C_idx]:                 # leg extended away; wait for a new C
                    break
            if test is None:
                continue
            out.append(dict(dir="LONG", key=float(L[K]), key_idx=int(K),
                            bos=float(H[C_idx]), bos_idx=int(C_idx),
                            test_idx=int(test), atr=float(a),
                            key_time=T[K], bos_time=T[C_idx], test_time=T[test]))
            break

    for K in hi_p:                                  # SELL: origin key high
        a = atr[K]
        if not np.isfinite(a) or a <= 0:
            continue
        after_lo = [j for j in lo_p if j > K + k]
        if len(after_lo) < 2:
            continue
        A = after_lo[0]
        for C_idx in [j for j in after_lo[1:] if L[j] < L[A] - 1e-9]:
            leg = H[K] - L[C_idx]
            if leg < min_leg_atr * a:
                continue
            test = None
            for j in range(C_idx + 1, min(C_idx + 120, len(h1))):
                if C[j] > H[K] + 0.3 * a:
                    break
                if H[j] >= H[K] - test_hi * a and H[j] <= H[K] - test_lo * a:
                    test = j
                    break
                if L[j] < L[C_idx]:
                    break
            if test is None:
                continue
            out.append(dict(dir="SHORT", key=float(H[K]), key_idx=int(K),
                            bos=float(L[C_idx]), bos_idx=int(C_idx),
                            test_idx=int(test), atr=float(a),
                            key_time=T[K], bos_time=T[C_idx], test_time=T[test]))
            break

    return out


def run(m15: pd.DataFrame, h1: pd.DataFrame, min_rr: float = 1.5,
        trig_lookback: int = 3) -> list[dict]:
    atr1 = _atr(h1)
    atr15 = _atr(m15)
    seqs = h1_sequences(h1, atr1)

    H, L, C = (m15["high"].to_numpy(float), m15["low"].to_numpy(float),
               m15["close"].to_numpy(float))
    T = m15["datetime"].to_numpy()
    t15 = m15["datetime"]

    rows = []
    for s in seqs:
        win = np.flatnonzero((t15 >= pd.Timestamp(s["test_time"])).to_numpy())
        if len(win) == 0:
            continue
        start = int(win[0])
        end = min(start + 48, len(m15))              # the test window: 12 hours
        for i in range(max(start, trig_lookback), end):
            a = atr15[i]
            rng = H[i] - L[i]
            clpos = (C[i] - L[i]) / rng if rng > 0 else 0.5
            if s["dir"] == "LONG":
                # invalidate if the key is closed through, or the leg is exceeded
                if C[i] < s["key"] - 0.2 * atr1[s["key_idx"]]:
                    break
                if C[i] > s["bos"]:
                    break
                # DISPLACEMENT, not any uptick: a real rejection bar
                trig = (C[i] > max(H[i - trig_lookback:i])
                        and C[i] > m15["open"].iloc[i]
                        and rng >= 0.5 * a and clpos >= 0.6)
            else:
                if C[i] > s["key"] + 0.2 * atr1[s["key_idx"]]:
                    break
                if C[i] < s["bos"]:
                    break
                trig = (C[i] < min(L[i - trig_lookback:i])
                        and C[i] < m15["open"].iloc[i]
                        and rng >= 0.5 * a and clpos <= 0.4)
            if not trig:
                continue
            # the test swing itself is the invalidation, not the key line alone
            tswing = (min(L[start:i + 1]) if s["dir"] == "LONG"
                      else max(H[start:i + 1]))
            if s["dir"] == "LONG":
                sl = min(tswing, s["key"]) - 0.25 * a
                risk = C[i] - sl
                tp = s["key"] + 1.618 * (s["bos"] - s["key"])
                if risk <= 0.2 * a or (tp - C[i]) / risk < min_rr:
                    continue
            else:
                sl = max(tswing, s["key"]) + 0.25 * a
                risk = sl - C[i]
                tp = s["key"] - 1.618 * (s["key"] - s["bos"])
                if risk <= 0.2 * a or (C[i] - tp) / risk < min_rr:
                    continue
            rows.append(dict(dir=s["dir"], i=int(i), t=T[i], key=s["key"],
                             bos=s["bos"], entry=float(C[i]), sl=float(sl),
                             tp=float(tp), rr=round(abs(tp - C[i]) / risk, 2),
                             atr=float(a), seq=s))
            break                                        # one entry per context
    return rows


def simulate(m15: pd.DataFrame, s: dict) -> dict:
    H, L, C = (m15["high"].to_numpy(float), m15["low"].to_numpy(float),
               m15["close"].to_numpy(float))
    i, d, e, sl, tp = s["i"], s["dir"], s["entry"], s["sl"], s["tp"]
    for j in range(i + 1, len(m15)):
        if d == "LONG":
            if L[j] <= sl:
                return dict(out="SL", pnl=round(sl - e, 2), bars=j - i, exit_bar=int(j))
            if H[j] >= tp:
                return dict(out="TP", pnl=round(tp - e, 2), bars=j - i, exit_bar=int(j))
        else:
            if H[j] >= sl:
                return dict(out="SL", pnl=round(e - sl, 2), bars=j - i, exit_bar=int(j))
            if L[j] <= tp:
                return dict(out="TP", pnl=round(e - tp, 2), bars=j - i, exit_bar=int(j))
    return dict(out="OPEN",
                pnl=round((C[-1] - e) if d == "LONG" else (e - C[-1]), 2),
                bars=len(m15) - 1 - i, exit_bar=int(len(m15) - 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-09")
    ap.add_argument("--end", default="2026-11-21")
    ap.add_argument("--min-rr", type=float, default=1.5)
    args = ap.parse_args()

    def load(tf):
        d = pd.read_csv(f"cache/recent/XAUUSD_{tf}.csv")
        d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
        return d.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)

    m15, h1 = load("15min"), load("1h")
    lo = pd.Timestamp(args.start, tz="UTC")
    hi = pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1)
    m15 = m15[(m15["datetime"] >= lo) & (m15["datetime"] < hi)].reset_index(drop=True)
    h1 = h1[(h1["datetime"] >= lo - pd.Timedelta(days=5)) & (h1["datetime"] < hi)].reset_index(drop=True)

    rows = run(m15, h1, min_rr=args.min_rr)
    if not rows:
        print("no story-line entries in window")
        return
    for s in rows:
        s.update(simulate(m15, s))
    df = pd.DataFrame(rows)
    filled = df[df.out != "MISS"]
    wins = filled[filled.pnl > 0]
    print(f"story-line entries: {len(df)} "
          f"(LONG {len(df[df.dir=='LONG'])}, SHORT {len(df[df.dir=='SHORT'])})")
    print(f"  WR {100*len(wins)/max(len(filled),1):.1f}% ({len(wins)}/{len(filled)})  "
          f"PnL {df.pnl.sum():+.2f}  avg/trade {df.pnl.mean():+.2f}  "
          f"median RR {df.rr.median():.1f}")
    print(f"  exits: {dict(Counter(df.out))}")
    for _, r in df.iterrows():
        print(f"  {str(r.t)[5:16]} {r.dir:<5} key={r.key:8.2f} bos={r.bos:8.2f} "
              f"e={r.entry:8.2f} sl={r.sl:8.2f} tp={r.tp:8.2f} rr={r.rr:5.1f} "
              f"-> {r.out:<4} {r.pnl:+8.2f} ({r.bars}b)")


if __name__ == "__main__":
    main()
