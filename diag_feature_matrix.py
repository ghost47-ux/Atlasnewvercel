"""FEATURE MATRIX — every v3 trade + every 15M benchmark bounce, with every
engine tool's read at the decision bar. The gap analysis input: which features
separate the bounces we MISSED from the trades we LOST on."""
import warnings
warnings.filterwarnings("ignore")
import os
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
import sys
sys.stdout.reconfigure(encoding="utf-8")

import trading_engine.config as C
C.DATA_FILE_15MIN = "cache/sep18_15m.csv"
C.DATA_FILE_1H    = "cache/sep18_1h.csv"
C.DATA_FILE_4H    = "cache/sep18_4h.csv"
C.DATA_FILE_5MIN  = "cache/sep18_5m.csv"

from run_parity import load_context
import pandas as pd
import numpy as np
from trading_engine.zone_engine import ZoneEngine
from trading_engine.key_level_registry import KeyLevelRegistry
from trading_engine import enhancement as E

df, htf_slope_series = load_context("2026-09-18", "2026-09-18")
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

# Registry rebuilt exactly like the harness (full-pass scan)
registry = KeyLevelRegistry(max_levels=200, max_age_bars=500)
df4 = pd.read_csv(C.DATA_FILE_4H, sep=None, engine="python")
if df4.shape[1] == 1:
    df4 = pd.read_csv(C.DATA_FILE_4H, sep=";")
df4.columns = [c.lower().strip() for c in df4.columns]
df4["datetime"] = pd.to_datetime(df4["datetime"], utc=True)
h4 = df4.set_index("datetime").sort_index()
E.build_enhancement(df, h4, None,
                    htf_slope_series.tail(len(df)).reset_index(drop=True),
                    registry=registry)
ze = ZoneEngine(registry)

o = df["open"].to_numpy(float); h = df["high"].to_numpy(float)
l = df["low"].to_numpy(float);  c = df["close"].to_numpy(float)

def bar_at(hhmm):
    for i in range(len(df)):
        if str(df["datetime"].iloc[i])[11:16] == hhmm and str(df["datetime"].iloc[i])[:10] == "2026-09-18":
            return i
    return None

def features(i):
    atr = float(df["atr"].iloc[i])
    close = c[i]
    zs = ze.get_zone_summary(close, atr)
    near = zs["top_5"][0] if zs["top_5"] else None
    # candle geometry at decision bar + prior bar
    rng = max(h[i] - l[i], 1e-9)
    body_frac = abs(c[i] - o[i]) / rng
    up_w = (h[i] - max(c[i], o[i])) / rng
    dn_w = (min(c[i], o[i]) - l[i]) / rng
    cpos = (c[i] - l[i]) / rng
    # 5-bar net leg
    net5 = (c[i] - c[i - 5]) / atr if i >= 5 else 0.0
    # 12-bar grind window (FIX F window)
    gi = i - 12
    glo, ghi = float(np.min(l[gi:i+1])), float(np.max(h[gi:i+1]))
    gspan = (ghi - glo) / atr
    gnet = (c[i] - c[gi]) / atr
    gcpos = (c[i] - glo) / max(ghi - glo, 1e-9)
    # fresh 15M extreme?
    hi20 = float(np.max(h[max(0, i-20):i]))
    lo20 = float(np.min(l[max(0, i-20):i]))
    out = {
        "atr": round(atr, 2),
        "narr": str(df["narrative"].iloc[i])[:28],
        "htf4": int(bool(df["htf4_bull"].iloc[i])),
        "lr": round(float(df["lr_slope_pct"].iloc[i]), 4),
        "rng_x": round(rng / atr, 2), "body_f": round(body_frac, 2),
        "up_w": round(up_w, 2), "dn_w": round(dn_w, 2), "cpos": round(cpos, 2),
        "net5": round(net5, 2),
        "g_span": round(gspan, 2), "g_net": round(gnet, 2), "g_cpos": round(gcpos, 2),
        "new_hi20": int(h[i] > hi20), "new_lo20": int(l[i] < lo20),
        "zn_d": (near["dist_atr"] if near else None),
        "zn_w": (near["weight"] if near else None),
        "zn_tf": (near["tf"] if near else None),
        "zn_lc": (near["lifecycle"] if near else None),
        "zn_t": (near["type"] if near else None),
        "zn_n": zs["zones_nearby"],
    }
    # CRT sweep state if present
    for col in ("crt_event_active", "crt_sweep_depth_atr", "crt_quality"):
        if col in df.columns:
            v = df[col].iloc[i]
            out[col.replace("crt_", "")] = (round(float(v), 2) if not pd.isna(v) else None)
    return out

# v3 trades (from parity18v3_out.txt signal lines)
V3 = [
    ("00:45", "AV SHORT -5.72"), ("01:00", "CRT LONG -9.32"),
    ("03:00", "AV LONG -5.23"), ("03:15", "CRT LONG +39.84 WIN"),
    ("05:00", "AV SHORT -4.23"), ("06:45", "AV SHORT +19.16 WIN"),
    ("09:00", "AV SHORT +6.56 WIN"), ("09:45", "AV LONG -7.10"),
    ("11:45", "AV LONG -10.47"), ("12:30", "CRT SHORT -7.42"),
    ("13:15", "AV LONG -5.05"), ("14:00", "RF LONG -4.32"),
    ("14:15", "RF LONG +34.11 WIN"), ("14:30", "RF LONG UNFILLED"),
    ("15:00", "CRT LONG +28.50 WIN"), ("17:00", "AV SHORT -5.80"),
    ("18:00", "AV SHORT +15.06 WIN"), ("19:00", "CRT LONG -5.78"),
    ("19:30", "CRT LONG +4.23"), ("21:00", "CRT LONG +0.00"),
    ("21:15", "AV LONG +0.10"), ("23:45", "AV SHORT +0.00"),
]
print("=" * 118)
print("V3 TRADES — tool state at decision bar")
print("=" * 118)
hdr = ["time", "tag", "atr", "narr", "h4", "lr", "rng", "bod", "upw", "dnw",
       "cps", "n5", "gsp", "gnt", "gcp", "nH", "nL", "z_d", "z_w", "z_tf", "z_lc", "z_t", "zN"]
print(" | ".join(f"{x:>7}" for x in hdr))
for hhmm, tag in V3:
    i = bar_at(hhmm)
    if i is None:
        continue
    f = features(i)
    row = [hhmm, tag[:14], f["atr"], f["narr"][:14], f["htf4"], f["lr"],
           f["rng_x"], f["body_f"], f["up_w"], f["dn_w"], f["cpos"], f["net5"],
           f["g_span"], f["g_net"], f["g_cpos"], f["new_hi20"], f["new_lo20"],
           f["zn_d"], f["zn_w"], f["zn_tf"], f["zn_lc"], f["zn_t"], f["zn_n"]]
    print(" | ".join(f"{str(x)[:7]:>7}" for x in row))

# Benchmark 15M bounces (recompute pivot method inline — same as benchmark)
print()
print("=" * 118)
print("15M BENCHMARK BOUNCES (pivot->reclaim, died excluded)")
print("=" * 118)
used = []
for i in range(21, min(len(df) - 1, 380)):
    if str(df["datetime"].iloc[i])[:10] != "2026-09-18" and str(df["datetime"].iloc[max(0,i-1)])[:10] != "2026-09-18":
        continue
    a = float(df["atr"].iloc[i])
    if a <= 0:
        continue
    for side in ("LONG", "SHORT"):
        piv = None
        if side == "LONG" and l[i] <= l[i-1] and l[i] <= l[i+1]:
            piv = i
        if side == "SHORT" and h[i] >= h[i-1] and h[i] >= h[i+1]:
            piv = i
        if piv is None:
            continue
        if any(u[0] == side and abs(u[1] - i) < 8 for u in used):
            continue
        ext = l[piv] if side == "LONG" else h[piv]
        sl = ext - 0.5 * a if side == "LONG" else ext + 0.5 * a
        entry = c[piv + 1]
        risk = abs(entry - sl)
        if risk < 0.2 * a:
            continue
        m = min(len(df) - 1, piv + 1 + 24)
        seg_h = h[piv + 2:m + 1]; seg_l = l[piv + 2:m + 1]
        if len(seg_h) == 0:
            continue
        died = False; mfe = 0.0
        for k in range(len(seg_h)):
            adv = (entry - seg_l[k]) if side == "LONG" else (seg_h[k] - entry)
            fav = (seg_h[k] - entry) if side == "LONG" else (entry - seg_l[k])
            mfe = max(mfe, fav)
            if adv >= risk:
                died = True; break
        if died:
            used.append((side, i))
            continue
        used.append((side, i))
        if mfe < 5.0 * risk:
            continue
        t = str(df["datetime"].iloc[piv])[11:16]
        f = features(piv)
        row = [t, f"{side} {round(mfe/risk,1)}R", f["atr"], f["narr"][:14], f["htf4"], f["lr"],
               f["rng_x"], f["body_f"], f["up_w"], f["dn_w"], f["cpos"], f["net5"],
               f["g_span"], f["g_net"], f["g_cpos"], f["new_hi20"], f["new_lo20"],
               f["zn_d"], f["zn_w"], f["zn_tf"], f["zn_lc"], f["zn_t"], f["zn_n"]]
        print(" | ".join(f"{str(x)[:7]:>7}" for x in row))
