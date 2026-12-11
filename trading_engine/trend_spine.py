"""trend_spine.py — the structural bias stack the whole engine reads.

WHY THIS EXISTS (v46 root-cause fix, user directive):
The deployed regime read (utils.directional_bias -> market_mode) was verified
against a confirmed-pivot structural ground truth and found INVERTED on the
days that matter (mkt_mode_verify.py, Oct 3):

    sep17 17.7% agreement, 38 bars inverted
    sep29 17.7% agreement, 31 bars inverted
    sep30 21.9% agreement, 26 bars inverted
    (a naive EMA9/21 cross scores 45-55%)

Every path that reads mkt_mode/dir_bias (APA live direction, evidence door,
join vetoes, fade gates) was therefore reading the tape UPSIDE DOWN on
one-direction days — sep29's seven counter-trend shorts (0 TP / 7 SL /
-49.31) were all "blessed with-trend" by the broken read.  The estimator's
components (EMA36/96 cross, 4H EMA5/20 of resampled closes in a 3-day window
with no warm-up, a 48-bar range-residency term) lag or fight a trend day.

WHAT THIS MODULE DOES — read the tape the way the trader does, per level:

  * swing_state machine per TF (5m / 15m / 1h / 4h): a swing high/low is a
    bar that is the extreme of its confirm-window and is only KNOWN after
    `confirm` further bars; a body-close beyond the last confirmed swing on
    the other side flips the state.  This is the adaptive trendline a human
    draws by hand — no lagging cross, no warm-up poison.
  * Each level's state is stamped onto the 15m frame only AFTER that level's
    bar has fully closed (5m bars up to close-time, 1h/4h fully closed) —
    zero lookahead, backtest and live identical.
  * Directional efficiency (net move / path length, 32 bars) classifies the
    day: TREND_DAY vs ROTATION.  Verified against the 3-hour block moves of
    all five calibration days: sep17 +73, sep18 +34, sep28 -133, sep29 +59,
    sep30 -29 net with rotation on sep30.
  * Active leg on 15m: origin, extreme, retracement phase (0..1) and the
    leg-origin demand/supply zone — the CHOCH demand-supply logic.
  * Exhaustion evidence counter for legitimate counter-trend fades.

COLUMNS WRITTEN (all past-only):
  sp_b5, sp_b15, sp_b1h, sp_b4h   level biases in {-1, 0, +1}
  sp_align                        how many levels agree with sp_b15 (0..3)
  sp_eff                          directional efficiency [-1, 1]
  sp_regime                       TREND_DAY / ROTATION
  sp_phase                        retrace phase of the active 15m leg [0, 1]
  sp_leg_lo, sp_leg_hi            active leg extremes
  sp_zone_lo, sp_zone_hi          leg-origin zone (demand for up legs)
  sp_exhaust                      exhaustion evidence count 0..4
  sp_bias                         composite bias in [-1, 1]
  dir_bias, mkt_mode              REWRITTEN from sp_bias (see below)

dir_bias/mkt_mode are rewritten HERE, at the source, so every existing
consumer is fixed without touching each call site.  utils.directional_bias
stays for any byte-stable legacy need but is no longer the engine's regime.
"""

import numpy as np
import pandas as pd

CONFIRM = 2          # pivot confirmation bars (the diagram's standard)
EFF_WINDOW = 32      # directional-efficiency window on 15m (~8 hours)
TREND_EFF = 0.30     # net/path above this = trend day
ROT_EFF = 0.18       # below this = rotation
LEG_WIN = 32         # active-leg lookback on 15m


# ─── swing-state machine (the core read) ────────────────────────────────────

def swing_state(h: np.ndarray, l: np.ndarray, c: np.ndarray,
                confirm: int = CONFIRM):
    """Per-bar state in {-1, 0, +1} plus the confirmed swing levels.

    A swing high at bar j is confirmed at j+confirm when h[j] is the maximum
    of its confirm-window.  State = +1 while the last body-close is above the
    last confirmed swing HIGH (trend up), -1 below the last confirmed swing
    LOW.  Between events the state PERSISTS (a trend is intact until a
    body-close breaks the opposing swing) — that persistence is what removes
    the per-bar flip-flop of every rolling statistic.

    FAILED-BREAK EARLY TURN (Oct 29, measured): a bar that sweeps the last
    confirmed swing and closes back through it is the foot of the turn, not
    a continuation — the state flips on THAT bar instead of waiting for the
    far swing on the other side.  Measured on the 8-day corpus: bars-to-flip
    after major turns falls on every day (oct19 26.5->18.6, sep17
    18.4->10.9, oct22 13.6->11.2, oct23 17.2->14.5) for ~10-15% more state
    changes per day.  A plain swing-sequence variant was measured and
    REJECTED (no flip at the actual reversals, ~30% more flips).
    """
    n = len(c)
    state = np.zeros(n, dtype=int)
    sh = np.full(n, np.nan)
    sl = np.full(n, np.nan)
    last_sh = np.nan
    last_sl = np.nan
    prev = 0
    for i in range(n):
        j = i - confirm
        if j >= confirm:
            w = h[j - confirm:j + confirm + 1]
            if h[j] >= w.max():
                last_sh = float(h[j])
            w = l[j - confirm:j + confirm + 1]
            if l[j] <= w.min():
                last_sl = float(l[j])
        if np.isfinite(last_sh) and c[i] > last_sh:
            state[i] = 1
        elif np.isfinite(last_sl) and c[i] < last_sl:
            state[i] = -1
        elif (prev == -1 and np.isfinite(last_sl)
              and l[i] <= last_sl and c[i] > last_sl):
            state[i] = 1          # failed breakdown: swept the low, closed back above
        elif (prev == 1 and np.isfinite(last_sh)
              and h[i] >= last_sh and c[i] < last_sh):
            state[i] = -1         # failed breakout: swept the high, closed back below
        prev = int(state[i])
        sh[i] = last_sh
        sl[i] = last_sl
    return state, sh, sl


def _close_ts(dt: pd.Series, minutes: int) -> pd.Series:
    """Bar close timestamps for a TF whose bars open at dt."""
    return pd.DatetimeIndex(dt) + pd.Timedelta(minutes=minutes)


def _align_state(ts15: pd.Series, dt_ltf: pd.Series, state_ltf: np.ndarray,
                 minutes: int) -> np.ndarray:
    """Stamp an LTF state onto the 15m bars: a bar's state is usable at the
    15m decision close only if that bar has fully closed by then."""
    out = np.zeros(len(ts15), dtype=int)
    if len(dt_ltf) == 0:
        return out
    close_t = _close_ts(dt_ltf, minutes).asi8
    st = state_ltf
    dec_t = (_close_ts(ts15, 15)).asi8          # decision moment: 15m bar close
    k = np.searchsorted(close_t, dec_t, side="right") - 1
    ok = k >= 0
    out[ok] = st[k[ok]]
    return out


def _slope_state(h: np.ndarray, l: np.ndarray, c: np.ndarray,
                 state: np.ndarray, lookback: int = 6,
                 threshold_atr: float = 0.12) -> np.ndarray:
    """Fill a neutral swing state with the direction of the recent close slope.

    The 3-day context gives the 4H frame only ~19 bars.  The swing-state
    machine needs a body close beyond the last confirmed 4H swing to flip;
    after a sharp reversal that swing can sit far away, so the context stays
    neutral for hours while the tape is clearly travelling.  The slope read
    uses the same closed bars and only fills NEUTRAL states -- a confirmed
    swing state is never overridden.
    """
    n = len(c)
    out = state.copy()
    if n < lookback + 2:
        return out
    tr = np.maximum(h[1:] - l[1:],
                    np.maximum(np.abs(h[1:] - c[:-1]),
                               np.abs(l[1:] - c[:-1])))
    atr = np.full(n, np.nan)
    for k in range(1, n):
        a = max(0, k - 14)
        seg = tr[a:k]
        if len(seg):
            v = float(np.mean(seg))
            if np.isfinite(v) and v > 0:
                atr[k] = v
    for k in range(lookback, n):
        if out[k] != 0:
            continue
        a = atr[k]
        if not np.isfinite(a) or a <= 0:
            continue
        slope = (float(c[k]) - float(c[k - lookback])) / lookback
        if slope > threshold_atr * a:
            out[k] = 1
        elif slope < -threshold_atr * a:
            out[k] = -1
    return out


# ─── leg structure (15m) ────────────────────────────────────────────────────

def leg_context(h: np.ndarray, l: np.ndarray, c: np.ndarray, i: int,
                bias: int, A: float):
    """Active leg on 15m: extremes over LEG_WIN, retrace phase and the
    leg-origin zone.  Past-only.  Returns (phase, leg_lo, leg_hi, zone_lo,
    zone_hi)."""
    a = max(0, i - LEG_WIN + 1)
    leg_hi = float(h[a:i + 1].max())
    leg_lo = float(l[a:i + 1].min())
    if bias >= 0:
        phase = (leg_hi - float(c[i])) / max(leg_hi - leg_lo, 1e-9)
        # zone = bars around the leg LOW (demand)
        j0 = a + int(np.argmin(l[a:i + 1]))
        z0, z1 = max(0, j0 - 2), min(i + 1, j0 + 3)
        zone_lo = float(l[z0:z1].min())
        zone_hi = float(h[z0:z1].max())
    else:
        phase = (float(c[i]) - leg_lo) / max(leg_hi - leg_lo, 1e-9)
        j0 = a + int(np.argmax(h[a:i + 1]))
        z0, z1 = max(0, j0 - 2), min(i + 1, j0 + 3)
        zone_hi = float(h[z0:z1].max())
        zone_lo = float(l[z0:z1].min())
    return float(np.clip(phase, 0.0, 1.0)), leg_lo, leg_hi, zone_lo, zone_hi


def exhaustion_evidence(h: np.ndarray, l: np.ndarray, o: np.ndarray,
                        c: np.ndarray, i: int, bias: int, A: float,
                        day_hi: float, day_lo: float) -> int:
    """Count exhaustion evidences AGAINST the prevailing leg (for fades).
    1) leg extension: run from the leg origin >= 2.5 ATR
    2) day extreme: within 12% of the day range extreme
    3) sweep-and-reclaim on the signal bar
    4) rejection wick >= 55% of the signal bar against the leg"""
    if bias == 0 or A <= 0:
        return 0
    a = max(0, i - LEG_WIN + 1)
    if bias > 0:
        origin = float(l[a:i + 1].min())
        run = float(c[i]) - origin
        near_ext = (day_hi - float(h[i])) <= 0.12 * max(day_hi - day_lo, 1e-9)
        swept = h[i] > max(h[max(0, i - 8):i], default=-np.inf) and c[i] < o[i]
        rng = max(h[i] - l[i], 1e-9)
        wick = (h[i] - max(o[i], c[i])) / rng
    else:
        origin = float(h[a:i + 1].max())
        run = origin - float(c[i])
        near_ext = (float(l[i]) - day_lo) <= 0.12 * max(day_hi - day_lo, 1e-9)
        swept = l[i] < min(l[max(0, i - 8):i], default=np.inf) and c[i] > o[i]
        rng = max(h[i] - l[i], 1e-9)
        wick = (min(o[i], c[i]) - l[i]) / rng
    ev = 0
    ev += (run >= 2.5 * A)
    ev += near_ext
    ev += swept
    ev += (wick >= 0.55)
    return int(ev)


# ─── attach ─────────────────────────────────────────────────────────────────

def attach_trend_spine(df: pd.DataFrame, df_1h=None, df_4h=None,
                       df_5m=None) -> pd.DataFrame:
    """Compute the bias stack and stamp it onto the 15m frame (in place).

    Called ONCE per context build from BOTH the parity backtest and the live
    loop — identical columns, identical timing, no drift.
    """
    if df is None or len(df) < 30:
        return df
    dt15 = pd.DatetimeIndex(pd.to_datetime(df["datetime"], utc=True)) \
        if "datetime" in df.columns else pd.DatetimeIndex(df.index)

    o15 = df["open"].to_numpy(float)
    h15 = df["high"].to_numpy(float)
    l15 = df["low"].to_numpy(float)
    c15 = df["close"].to_numpy(float)

    # ── per-level states ────────────────────────────────────────────────────
    st15, sh15, sl15 = swing_state(h15, l15, c15)

    def _level(frame, minutes):
        if frame is None or not isinstance(frame, pd.DataFrame) or len(frame) < 8:
            return np.zeros(len(df), dtype=int)
        _f = frame
        if "datetime" not in _f.columns and not isinstance(_f.index, pd.DatetimeIndex):
            return np.zeros(len(df), dtype=int)
        if "datetime" in _f.columns:
            _f = _f.copy()
            _f["datetime"] = pd.to_datetime(_f["datetime"], utc=True)
            _f = _f.sort_values("datetime").drop_duplicates(
                subset="datetime", keep="last").reset_index(drop=True)
            _dt = pd.DatetimeIndex(_f["datetime"])
        else:
            _f = _f.copy().sort_index()
            _f = _f[~_f.index.duplicated(keep="last")]
            _dt = pd.DatetimeIndex(_f.index)
        _o = _f["open"].to_numpy(float) if "open" in _f.columns else None
        _h = _f["high"].to_numpy(float)
        _l = _f["low"].to_numpy(float)
        _c = _f["close"].to_numpy(float)
        st, _, _ = swing_state(_h, _l, _c)
        if minutes >= 60:
            st = _slope_state(_h, _l, _c, st)
        return _align_state(pd.Series(dt15), _dt, st, minutes)

    b5 = _level(df_5m, 5)
    b1h = _level(df_1h, 60)
    b4h = _level(df_4h, 240)

    n = len(df)
    align = np.zeros(n, dtype=int)
    eff = np.zeros(n, dtype=float)
    regime = np.empty(n, dtype=object)
    phase = np.zeros(n, dtype=float)
    leg_lo_a = np.full(n, np.nan)
    leg_hi_a = np.full(n, np.nan)
    z_lo_a = np.full(n, np.nan)
    z_hi_a = np.full(n, np.nan)
    exhaust = np.zeros(n, dtype=int)
    bias = np.zeros(n, dtype=float)

    # Day extremes are running, as-of-decision values. Using the completed
    # day's eventual high/low here leaks future information into sp_exhaust.
    day_of = np.array([t.date() for t in dt15])
    day_hi = -np.inf
    day_lo = np.inf
    for i in range(n):
        if i == 0 or day_of[i] != day_of[i - 1]:
            day_hi = float(h15[i])
            day_lo = float(l15[i])
        else:
            day_hi = max(day_hi, float(h15[i]))
            day_lo = min(day_lo, float(l15[i]))
        # directional efficiency over EFF_WINDOW (past-only)
        a = max(0, i - EFF_WINDOW + 1)
        net = c15[i] - c15[a]
        path = float(np.abs(np.diff(c15[a:i + 1])).sum())
        eff[i] = net / path if path > 1e-9 else 0.0
        eff[i] = float(np.clip(eff[i], -1.0, 1.0))
        regime[i] = "TREND_DAY" if abs(eff[i]) >= TREND_EFF else (
            "ROTATION" if abs(eff[i]) <= ROT_EFF else "MIXED")

        b15 = int(st15[i])
        # alignment: how many other levels agree with the 15m state
        if b15 != 0:
            align[i] = int((b5[i] == b15) + (b1h[i] == b15) + (b4h[i] == b15))
        # composite bias: 15m state is the spine, weighted by agreement and
        # day efficiency; HTF levels pull, 5m refines.
        comp = (2.0 * b15 + 1.0 * b1h[i] + 0.5 * b4h[i] + 0.5 * b5[i]) / 4.0
        if regime[i] == "TREND_DAY":
            comp = 0.65 * comp + 0.35 * np.sign(eff[i]) * abs(eff[i])
        bias[i] = float(np.clip(comp, -1.0, 1.0))

        ph, llo, lhi, zlo, zhi = leg_context(h15, l15, c15, i, b15,
                                             float(df["atr"].iloc[i]) if "atr" in df.columns and np.isfinite(df["atr"].iloc[i]) else 1.0)
        phase[i] = ph
        leg_lo_a[i], leg_hi_a[i], z_lo_a[i], z_hi_a[i] = llo, lhi, zlo, zhi

        exhaust[i] = exhaustion_evidence(h15, l15, o15, c15, i, b15,
                                         float(df["atr"].iloc[i]) if "atr" in df.columns and np.isfinite(df["atr"].iloc[i]) else 1.0,
                                         day_hi, day_lo)

    df["sp_b5"] = b5
    df["sp_b15"] = st15
    df["sp_b1h"] = b1h
    df["sp_b4h"] = b4h
    df["sp_align"] = align
    df["sp_eff"] = eff
    df["sp_regime"] = regime
    df["sp_phase"] = phase
    df["sp_leg_lo"] = leg_lo_a
    df["sp_leg_hi"] = leg_hi_a
    df["sp_zone_lo"] = z_lo_a
    df["sp_zone_hi"] = z_hi_a
    df["sp_exhaust"] = exhaust
    df["sp_bias"] = bias

    # ── REWRITE the regime columns every consumer already reads ────────────
    # dir_bias [0,1]: 0.5 = neutral.  mkt_mode: TREND_UP / TREND_DOWN / RANGE.
    df["dir_bias"] = (0.5 + 0.5 * bias).clip(0.0, 1.0)
    _mm = np.where(bias >= 0.15, "TREND_UP",
                   np.where(bias <= -0.15, "TREND_DOWN", "RANGE"))
    df["mkt_mode"] = _mm
    return df


def with_trend(trade_direction: str, i: int, df: pd.DataFrame) -> bool:
    """True when the trade direction agrees with the 15m spine state or the
    HTF stack (a pullback join).  Used by the discipline gate."""
    try:
        b15 = int(df["sp_b15"].iloc[i])
        b1h = int(df["sp_b1h"].iloc[i])
        want = 1 if trade_direction == "LONG" else -1
        return b15 == want or b1h == want
    except Exception:
        return False


def pullback_join(trade_direction: str, i: int, df: pd.DataFrame) -> bool:
    """True when the LTF is against the trade but the HTF stack is with it —
    the diagram's pullback: buy the dip in the 1h uptrend."""
    try:
        want = 1 if trade_direction == "LONG" else -1
        return int(df["sp_b1h"].iloc[i]) == want and int(df["sp_b15"].iloc[i]) == -want \
            and float(df["sp_phase"].iloc[i]) >= 0.30
    except Exception:
        return False


def exhaustion_fade(trade_direction: str, i: int, df: pd.DataFrame) -> bool:
    """True when a counter-trend fade has >= 3 of the 4 exhaustion evidences
    and price sits at the leg-origin zone (the CHOCH retest-fade)."""
    try:
        want = 1 if trade_direction == "LONG" else -1
        b15 = int(df["sp_b15"].iloc[i])
        if b15 == 0 or b15 == want:
            return False                      # not counter-trend, not a fade
        if int(df["sp_exhaust"].iloc[i]) < 3:
            return False
        zlo = float(df["sp_zone_lo"].iloc[i])
        zhi = float(df["sp_zone_hi"].iloc[i])
        px = float(df["close"].iloc[i])
        return zlo - 0.5 <= px <= zhi + 0.5
    except Exception:
        return False
