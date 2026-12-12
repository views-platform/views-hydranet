# ruff: noqa: E501  (analysis script, not package code)
"""Check 2 of 3 after step 4 (Simon 2026-12-12): what start and continuation rates does the curriculum show the gate?

Re-creates the NB models' training-window sampler from its settings (delivered config of calm_sampler):
window 32x32, 300 lessons x 3 windows, subjects rotating over lr/by x sb/ns/os, threshold = ratio x subject
maximum (ratio 0.665 capped by roof, falling linearly to 0.05 over 75% of steps), sigmoid anchor weights
(steepness 1, eligible >= 5 active months), uniform jitter. Logic copied from curriculum.py and
sampling_strategies.select_anchor_sigmoid / volume_sampler._generate_window (Monte Carlo, 20 draws per step,
not the training run's exact random sequence). Each window spans all training months.
Compares, per target, the start rate in quiet cell-months and the continuation rate in active cell-months,
weighted by how often each cell is in a window, against the whole map (training months 133-456).
Usage: python curriculum_rates.py <out.csv>
"""

import sys

import numpy as np
import pandas as pd

P = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun/calm/calm_sampler/raw/calibration_datafactory_df.parquet"
DIM, LESSONS, WPL, MINR, MAXR, SLOPE, ROOF, MINEV, K = 32, 300, 3, 0.05, 0.95, 0.75, 0.7, 5, 1.0
DRAWS = 20
TRAIN_LAST = 456  # calibration partition: train 121-456 (the real runs may use 121-468, views-hydranet#695)
TG = ("sb", "ns", "os")

df = pd.read_parquet(P, columns=["row", "col"] + [f"lr_{t}_best" for t in TG]).reset_index()
df = df[df.month_id <= TRAIN_LAST]
months = np.sort(df.month_id.unique())
H, W = 360, 720
vol = {}
for t in TG:
    v = np.zeros((len(months), H, W), bool)
    v[df.month_id.to_numpy() - months[0], 360 - df.row.to_numpy(int), df.col.to_numpy(int) - 1] = df[f"lr_{t}_best"].to_numpy() > 0
    vol[t] = v
land = np.zeros((H, W), bool)
land[360 - df.row.to_numpy(int), df.col.to_numpy(int) - 1] = True
act = {t: vol[t].sum(0) for t in TG}
subjects = [t for t in TG] + [t for t in TG]  # lr_*, by_* share activity
maxima = {t: act[t].max() for t in TG}
print("months", months[0], months[-1], "maxima", maxima)

rng = np.random.default_rng(0)
total = LESSONS * WPL
cover = np.zeros((H, W))
for step in range(total):
    ratio = MAXR + (MINR - MAXR) / (total * SLOPE) * step
    ratio = max(min(ratio, MAXR * ROOF), MINR)
    subj = subjects[step % len(subjects)]
    thr = int(ratio * maxima[subj]) or 1
    flat = act[subj].ravel().astype(float)
    wts = np.where(flat >= MINEV, 1 / (1 + np.exp(-np.clip(K * (flat - thr), -500, 500))), 0.0)
    idx = rng.choice(flat.size, size=DRAWS, p=wts / wts.sum())
    for r, c in zip(*np.unravel_index(idx, (H, W))):
        r0 = np.clip(r - rng.integers(0, DIM), 0, H - DIM)
        c0 = np.clip(c - rng.integers(0, DIM), 0, W - DIM)
        cover[r0:r0 + DIM, c0:c0 + DIM] += 1.0 / DRAWS
print(f"land cells ever in a window: {(cover[land] > 0).mean():.3f}; share of window cells that are land: {cover[land].sum() / cover.sum():.3f}")

rows = []
for t in TG:
    v = vol[t]
    cs = np.concatenate([np.zeros((1, H, W), int), np.cumsum(v, 0)])
    acc = {k: np.zeros(4) for k in ("map", "windows")}
    for i in range(12, len(months)):
        a = (cs[i] - cs[i - 12]) > 0
        q = land & ~a
        aa = land & a
        for k, w in (("map", land.astype(float)), ("windows", cover)):
            acc[k] += [(w * (v[i] & q)).sum(), (w * q).sum(), (w * (v[i] & aa)).sum(), (w * aa).sum()]
    for k, (s, nq, c, na) in acc.items():
        rows.append(dict(target=t, where=k, start_per_10k=1e4 * s / nq, cont_rate=c / na, share_active=na / (na + nq), any_pos_rate=(s + c) / (nq + na)))
d = pd.DataFrame(rows)
d.to_csv(sys.argv[1], index=False)
print(d.round(4).to_string(index=False))
