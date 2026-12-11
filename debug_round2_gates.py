"""Debug why round-2 gates H (dead-zone) and I (CRT rate-flow) didn't fire."""
import warnings; warnings.filterwarnings('ignore')
import os; os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
import sys; sys.stdout.reconfigure(encoding='utf-8')
import polars as pl
import pandas as pd

df = pl.read_csv("cache/sep9_15m.csv", separator=";").to_pandas()
df.columns = [c.lower() for c in df.columns]
df['datetime'] = pd.to_datetime(df['datetime'])
df = df.sort_values('datetime').reset_index(drop=True)

# Replicate the parity filter: last 3 days up to end of Sep 9
TARGET = pd.Timestamp('2026-09-09')
end = TARGET + pd.Timedelta(days=1)
start = TARGET - pd.Timedelta(days=3)
sub = df[(df['datetime'] >= start) & (df['datetime'] < end)].reset_index(drop=True)
print(f"bars={len(sub)} range {sub['datetime'].iloc[0]} -> {sub['datetime'].iloc[-1]}")

# The loss bars are indices into the PARITY df (384 bars). Find them by bar number.
# Loss #303, #369, #375 (AV), #347 (CRT) — bar indices 303, 369, 375, 347 in parity df.
# Parity df = 384 bars; sub here should match if same filter. Verify with prices:
for b, px in [(303, 4377.15), (347, 4412.58), (369, 4395.10), (375, 4402.13)]:
    row = sub.iloc[b]
    print(f"bar {b}: close={row['close']:.2f} (entry was {px}) o={row['open']:.2f} h={row['high']:.2f} l={row['low']:.2f}")

def h_gate(bar, direction):
    """Replicate gate H from av_sweep._sep9_gates."""
    c = float(sub['close'].iloc[bar])
    o = float(sub['open'].iloc[bar])
    h_ = float(sub['high'].iloc[bar]); l = float(sub['low'].iloc[bar])
    rng = h_ - l
    prev = [(float(sub['high'].iloc[j]) - float(sub['low'].iloc[j])) for j in range(bar-3, bar)]
    avg3 = sum(prev)/3.0 if prev else 0.0
    dz = avg3 > 0 and rng <= 0.35*avg3
    phi = max(float(sub['high'].iloc[j]) for j in range(bar-3, bar))
    plo = min(float(sub['low'].iloc[j]) for j in range(bar-3, bar))
    inside = plo <= c <= phi
    print(f"  H@{bar} {direction}: rng={rng:.2f} avg3={avg3:.2f} thr={0.35*avg3:.2f} dead={dz} close_inside_prior={inside} -> {'KILL' if dz and inside else 'PASS'}")

def g_gate(bar, direction):
    """Replicate gate G: >=4 of last 6 bars ran in trade direction."""
    sgn = 1 if direction == "LONG" else -1
    cnt = 0
    for j in range(bar-6, bar):
        chg = float(sub['close'].iloc[j]) - float(sub['open'].iloc[j])
        if sgn*chg > 0: cnt += 1
    print(f"  G@{bar} {direction}: {cnt}/6 bars in direction -> {'KILL' if cnt >= 4 else 'PASS'}")

print("\n--- AV losses ---")
for b, d in [(303, 'LONG'), (369, 'SHORT'), (375, 'SHORT')]:
    print(f"LOSS bar {b} {d}:")
    h_gate(b, d); g_gate(b, d)
    # show trigger bar + prior bars
    for j in range(b-4, b+1):
        r = sub.iloc[j]
        body = r['close'] - r['open']
        print(f"    bar {j}: o={r['open']:.2f} h={r['high']:.2f} l={r['low']:.2f} c={r['close']:.2f} body={body:+.2f} rng={r['high']-r['low']:.2f}")

print("\n--- CRT loss bar 347 (LONG) — gate I: last two 1H closes ---")
# Build 1H from 15M
sub1 = sub.set_index('datetime')
h1 = sub1['close'].resample('1h').last().dropna()
b347_time = sub['datetime'].iloc[347]
prior = h1[h1.index <= b347_time].tail(3)
print(f"  bar347 time={b347_time}, entry LONG @4412.58")
for t, v in prior.items():
    o = sub1['open'].resample('1h').first()[t]
    print(f"  1H {t}: o={o:.2f} c={v:.2f} {'RED' if v < o else 'GREEN'}")
# session 1H mean reversion band
day = sub1[sub1.index.date == pd.Timestamp(b347_time).date()]
mean_1h = day['close'].resample('1h').mean().mean()
print(f"  session 1H-mean ~{mean_1h:.2f}; price 4412.58 is {'ABOVE' if 4412.58 > mean_1h else 'below'} by {4412.58-mean_1h:.1f}pts")
