# ruff: noqa: E501  (analysis script, read only)
"""Step 1, five NB test models (E-2): where do the body and the gate each fall short?

Cells are classed, for each of the 13 step-1 months f = 457..469, by their mean deaths in the 12
months before f (known when the forecast is made): the 10 largest, the next 90, every other cell
with any death in those 12 months, and cells with none. Per class, pooled over months and seeds:
recorded deaths, the body's exact NB mean, gate x body, the observed share of cell-months with any
death, and the mean gate. Read only. Run from the repository root.
"""

import numpy as np
import pandas as pd

B = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun"
SEED = {"calm": 42, "keen": 43, "mellow": 44, "nimble": 45, "quiet": 46}
FIRST = list(range(457, 470))
truth = pd.read_parquet(f"{B}/calm/calm_sampler/step1/step1_truth.parquet")
cells = np.sort(truth.priogrid_id.unique())
hist = pd.read_parquet(
    f"{B}/calm/calm_sampler/raw/calibration_datafactory_df.parquet"
).reset_index()
hist = hist[(hist.month_id >= FIRST[0] - 12) & (hist.month_id <= FIRST[-1])]
rows = []
for tg in ("sb", "ns", "os"):
    w = (
        hist.pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best")
        .reindex(columns=cells)
        .fillna(0.0)
    )
    Y = w.loc[FIRST].to_numpy(float)
    cls = np.empty(Y.shape, dtype=int)
    for i, f in enumerate(FIRST):
        prior = w.loc[f - 12 : f - 1].mean().to_numpy(float)
        rank = (-prior).argsort().argsort()
        cls[i] = np.where(prior <= 0, 3, np.where(rank < 10, 0, np.where(rank < 100, 1, 2)))
    for name, seed in SEED.items():
        z = np.load(f"reports/2026-12-06_nb_arm_prereg/scoring/cache/nb_seed{seed}_step1.npz")
        mu, g = z[f"mu_{tg}"], z[f"gate_{tg}"]
        assert mu.shape == Y.shape
        for k, label in enumerate(("largest 10", "next 90", "other active", "quiet")):
            m = cls == k
            rows.append(
                dict(
                    target=tg,
                    seed=seed,
                    cells=label,
                    cell_months=int(m.sum()),
                    recorded=Y[m].sum() / 13,
                    body=mu[m].sum() / 13,
                    gate_x_body=(g * mu)[m].sum() / 13,
                    share_any_death=(Y[m] > 0).mean(),
                    mean_gate=g[m].mean(),
                )
            )
df = pd.DataFrame(rows)
df["body/rec"] = df.body / df.recorded
df["gate_x_body/rec"] = df.gate_x_body / df.recorded
agg = df.groupby(["target", "cells"], sort=False).agg(
    cell_months=("cell_months", "first"),
    recorded=("recorded", "first"),
    body=("body", "median"),
    gate_x_body=("gate_x_body", "median"),
    body_over_rec=("body/rec", "median"),
    gxb_over_rec=("gate_x_body/rec", "median"),
    share_any_death=("share_any_death", "first"),
    mean_gate=("mean_gate", "median"),
)
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}")
print("per month, median over five seeds")
print(agg.to_string())
