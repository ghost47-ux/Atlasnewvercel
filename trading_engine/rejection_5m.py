"""5M REJECTION CONFIRMATION -- additive, never a filter.

THE SURVIVORS (probe_5m_sweep.py, stable across 4 window lengths):

    pattern            W hit    L hit     gap     pnl
    SHOOTING_STAR     17.1%     3.4%   +13.6pp   +79.64   script >=5R: 100%
    LONG_LEGGED_DOJI   9.8%     0.0%    +9.8pp   +80.33
    DOJI               9.8%     0.0%    +9.8pp   +80.33
    HAMMER             7.3%     0.0%    +7.3pp   +95.95

MARUBOZU_BULL measured +0.4pp and is EXCLUDED -- that is noise, and a rule
built on it would be fitting noise.

WHY THIS CANNOT BE A REFUSAL. Only 7 of the 41 winners in the corpus carry a
rejection pattern. Refusing the trades without one would delete ~34 winners
worth +541.40 to rescue one loser. That is the seventh repetition of the
leakage pattern and it is exactly what the rules forbid.

SO IT IS BUILT AS CONFIRMATION, ADDITIVE, ON THE ONE SIGNAL WITH THE BEST
EVIDENCE. The strongest measured result in this project is `att_level`
(PLAN 27.3): re-entries into a level the bot has already traded win at 79.3%
against 43.9% for first attempts. sep18's 14:00-15:45 block -- +187.51 of the
day -- is entirely re-entries.

A re-entry is also the one thing in this engine that is currently BLOCKED for a
reason unrelated to quality: the touch gate refuses a pivot that has been
touched 6+ times. That is why the bot takes one shot at a level and leaves,
while the measured evidence says the second and third shots are the good ones.

THE RULE. A re-entry at an already-traded level is permitted when the 5M
sub-structure of the signal bar shows a rejection pattern. First attempts are
untouched -- they keep the existing touch gate unchanged, so nothing is removed
and nothing that currently trades is refused.

This is a path CONDITION, which is the only shape that has ever moved this
corpus (touch gate, FRESH-FLOOR, objR deadband, un-truncation).

Knowable at the 15M close: the 5M bars composing the signal bar are in the
past. No lookahead, no second calendar (18.3).
"""
import numpy as np
import pandas as pd

REJECTION_PATTERNS = ("SHOOTING_STAR", "LONG_LEGGED_DOJI", "DOJI", "HAMMER")
DEFAULT_WINDOW = 9          # 45 minutes of 5M; the sweep was flat 6..15


def bar_has_rejection(df5: pd.DataFrame, ts, window: int = DEFAULT_WINDOW,
                      atr5: float = None) -> tuple:
    """(hit, names) -- does the 5M window ending at `ts` show a rejection?

    Knowable at the 15M close: every 5M bar here has already printed.
    Returns (False, []) rather than raising if the window is unavailable, so a
    caller that has no 5M frame behaves exactly as it did before this existed.
    """
    if df5 is None or len(df5) < 3:
        return False, []
    try:
        v = df5["datetime"].values.astype("datetime64[ns]").astype("int64")
        m = np.where(np.abs(v - pd.Timestamp(ts).value) <= 8 * 60 * 10 ** 9)[0]
        if not len(m):
            return False, []
        k = int(m[-1])
    except Exception:
        return False, []
    if k < window:
        return False, []
    try:
        from trading_engine.candle_library import Candle, _REGISTRY, _trend_ctx
        o = df5["open"].to_numpy(float)[k - window + 1:k + 1]
        h = df5["high"].to_numpy(float)[k - window + 1:k + 1]
        low = df5["low"].to_numpy(float)[k - window + 1:k + 1]
        c = df5["close"].to_numpy(float)[k - window + 1:k + 1]
        if atr5 is None or not np.isfinite(atr5) or atr5 <= 0:
            hh = df5["high"].to_numpy(float)
            ll = df5["low"].to_numpy(float)
            cc = df5["close"].to_numpy(float)
            tr = np.maximum(hh[1:] - ll[1:],
                            np.maximum(np.abs(hh[1:] - cc[:-1]),
                                       np.abs(ll[1:] - cc[:-1])))
            idx = min(k, len(cc) - 2)
            if idx < 14:
                return False, []
            atr5 = float(pd.Series(tr).rolling(14).mean().iloc[idx])
        if not np.isfinite(atr5) or atr5 <= 0:
            return False, []
        w = [Candle.build(o[i], h[i], low[i], c[i], atr5) for i in range(len(c))]
        t = _trend_ctx(w, atr5, lookback=6)
        names = []
        for e in _REGISTRY:
            if e["name"] not in REJECTION_PATTERNS or len(w) < e["span"]:
                continue
            geo, direction, sv = e["fn"](w, t, atr5)
            if geo and geo > 0.0:
                names.append(e["name"])
        return bool(names), names
    except Exception:
        return False, []


_FRAME_CACHE = {}


def get_5m_frame():
    """Load and cache the 5M frame for the configured file.

    _bounce_join_trade's signature is (df, i, memory) and it is called from many
    places, so the frame is fetched here rather than threaded through every
    caller. Cached by (path, mtime, size) so a re-run picks up a changed file
    but a hot loop does not re-read it. Returns None when there is no 5M data,
    which makes every caller fall back to its previous behaviour.
    """
    try:
        import os
        import trading_engine.config as C
        path = getattr(C, "DATA_FILE_5MIN", "") or ""
        if not path or not os.path.exists(path):
            return None
        st = os.stat(path)
        key = (path, st.st_mtime, st.st_size)
        if key in _FRAME_CACHE:
            return _FRAME_CACHE[key]
        d = pd.read_csv(path)
        d.columns = [c.lower() for c in d.columns]
        if "datetime" not in d.columns:
            return None
        d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
        d = d.sort_values("datetime").reset_index(drop=True)
        _FRAME_CACHE.clear()
        _FRAME_CACHE[key] = d
        return d
    except Exception:
        return None


def reentry_enabled(df5: pd.DataFrame, ts, touch_n: int,
                    window: int = DEFAULT_WINDOW,
                    atr5: float = None) -> tuple:
    """The rule: a re-entry past the touch gate needs 5M rejection evidence.

    Returns (allowed, why). `touch_n` is the existing touch count. First
    attempts (touch_n < gate) are returned untouched so no currently-trading
    behaviour changes.
    """
    gate = 6
    try:
        from trading_engine.opportunity import _BJ_MAX_TOUCHES as _g
        if isinstance(_g, int) and _g > 0:
            gate = _g
    except Exception:
        pass
    if touch_n < gate:
        return True, "first_attempt_unchanged"
    hit, names = bar_has_rejection(df5, ts, window, atr5)
    if hit:
        return True, "reentry_confirmed_" + ",".join(names)
    return False, f"reentry_no_rejection_touch{touch_n}"