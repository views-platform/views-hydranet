# ruff: noqa: E501, E701, E702  (analysis script, read only)
"""Step 1, five fully trained NB test models (E-2, soft gate, months 457-469, 64,818 cells):
world total of recorded deaths against (a) the body's exact NB mean, (b) gate x body, (c) the
mean of the 16 delivered draws. Read only. Run from the repository root."""

import numpy as np
import pandas as pd

B = "/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun"
SEED = {"calm": 42, "keen": 43, "mellow": 44, "nimble": 45, "quiet": 46}
truth = pd.read_parquet(f"{B}/calm/calm_sampler/step1/step1_truth.parquet")
T = {tg: truth[f"lr_{tg}_best"].sum() / 13 for tg in ("sb", "ns", "os")}
print("recorded per month:", {k: round(v) for k, v in T.items()})
rows = []
for name, seed in SEED.items():
    z = np.load(f"reports/2026-12-06_nb_arm_prereg/scoring/cache/nb_seed{seed}_step1.npz")
    p = pd.read_parquet(
        f"{B}/{name}/{name}_sampler/step1/step1_predictions.parquet", columns=["target", "mean"]
    )
    for tg in ("sb", "ns", "os"):
        mu, g = z[f"mu_{tg}"], z[f"gate_{tg}"]
        dm = p.loc[p.target == f"lr_{tg}_best", "mean"].sum() / 13
        rows.append(
            dict(
                seed=seed,
                target=tg,
                recorded=T[tg],
                body_mean=mu.sum() / 13,
                gate_x_body=(g * mu).sum() / 13,
                draw_mean=dm,
                body_over_rec=mu.sum() / 13 / T[tg],
                gate_x_body_over_rec=(g * mu).sum() / 13 / T[tg],
                draws_over_rec=dm / T[tg],
            )
        )
df = pd.DataFrame(rows)
print(df.round(2).to_string(index=False))
print(
    df.groupby("target")[["body_over_rec", "gate_x_body_over_rec", "draws_over_rec"]]
    .agg(["min", "median", "max"])
    .round(2)
    .to_string()
)
