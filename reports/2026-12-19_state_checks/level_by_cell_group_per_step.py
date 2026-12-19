# ruff: noqa: E501  (analysis script, read only)
"""Story #804, third check of views-hydranet#770: the level by cell group at each forecast step,
for the five NB test models of 2026-12-06 (seeds 42 to 46, package 0.1.17, cell state frozen).

Same definitions as `../2026-12-18_forecast_level_check/body_vs_gate_by_cell_class.py`, which read
step 1 only. Here: steps 1, 6, 12, 18, 24 and 36, each kind of violence by itself.

  forecast start months   f = 457 .. 469 (13 forecasts per model)
  cell groups             set per forecast from the mean deaths of the 12 months before f, and kept
                          for all 36 steps of that forecast: the 10 largest, the next 90, other
                          cells with any death in those 12 months, quiet cells (none)
  step k of forecast f    is month f + k - 1
  read                    recorded deaths; the body's exact mean (the saved body-mean files, a mean
                          over the 16 passes of the forecast); gate probability x body mean
  pooled                  over the 13 forecasts, never over steps; median over the five seeds

The body mean of an NB that covers all cells already includes its own zeros; `gate x body` is what
a soft-gate composition would deliver in expectation.

Grid mapping as `pod_deliverables/2026-12-06_nb_realrun/check_body_mean.py` tested it on the gate:
h = 360 - row, w = col - 1.

Usage: python level_by_cell_group_per_step.py <temp dir for unpacking> <out.csv>
"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = Path("/home/simon/Documents/scripts/views_platform/pod_deliverables/2026-12-06_nb_realrun")
SEED = {"calm": 42, "keen": 43, "mellow": 44, "nimble": 45, "quiet": 46}
FIRST = list(range(457, 470))
STEPS = (1, 6, 12, 18, 24, 36)
KINDS = ("sb", "ns", "os")
GROUPS = ("largest 10", "next 90", "other active", "quiet")


def main(tmp, out):
    tmp = Path(tmp)
    frame = pd.read_parquet(
        B / "calm/calm_sampler/raw/calibration_datafactory_df.parquet"
    ).reset_index()
    truth = pd.read_parquet(
        B / "calm/calm_sampler/step1/step1_truth.parquet", columns=["priogrid_id"]
    )
    cells = np.sort(truth.priogrid_id.unique())
    geo = frame.drop_duplicates("priogrid_id").set_index("priogrid_id").loc[cells, ["row", "col"]]
    h, w = 360 - geo.row.to_numpy(int), geo.col.to_numpy(int) - 1
    month_min = int(frame.month_id.min())
    print(f"{len(cells):,} cells; frame months {month_min} to {int(frame.month_id.max())}")
    wide, cls = {}, {}
    for tg in KINDS:
        wide[tg] = (
            frame.pivot(index="month_id", columns="priogrid_id", values=f"lr_{tg}_best")
            .reindex(columns=cells)
            .fillna(0.0)
        )
        cls[tg] = {}
        for f in FIRST:
            prior = wide[tg].loc[f - 12 : f - 1].mean().to_numpy(float)
            rank = (-prior).argsort().argsort()
            cls[tg][f] = np.where(
                prior <= 0, 3, np.where(rank < 10, 0, np.where(rank < 100, 1, 2))
            )
    rows = []
    for name, seed in SEED.items():
        d = tmp / name
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "tar",
                "-I",
                "zstd",
                "-xf",
                str(B / name / f"{name}_sampler" / "body_mean.tar.zst"),
                "-C",
                str(d),
            ],
            check=True,
        )
        files = sorted(d.rglob("*.npz"))
        assert len(files) == 13, (name, len(files))
        for fpath in files:
            z = np.load(fpath)
            origin = int(np.asarray(z["origin"]).ravel()[0])
            f = month_min + origin + 1
            assert f in FIRST, (name, origin, f)
            mu, gate = z["mu"], z["gate"]  # mu [36, 3, H, W], gate [36, H, W, 3]
            assert mu.shape[:2] == (36, 3) and gate.shape[0] == 36 and gate.shape[-1] == 3, (
                mu.shape,
                gate.shape,
            )
            for ti, tg in enumerate(KINDS):
                for k in STEPS:
                    y = wide[tg].loc[f + k - 1].to_numpy(float)
                    m, g = mu[k - 1, ti, h, w].astype(float), gate[k - 1, h, w, ti].astype(float)
                    for gi, label in enumerate(GROUPS):
                        s = cls[tg][f] == gi
                        rows.append(
                            (
                                tg,
                                seed,
                                f,
                                k,
                                label,
                                int(s.sum()),
                                y[s].sum(),
                                m[s].sum(),
                                (g * m)[s].sum(),
                                float((y[s] > 0).mean()),
                                float(g[s].mean()),
                            )
                        )
        shutil.rmtree(d)
        print(name, "done", flush=True)
    df = pd.DataFrame(
        rows,
        columns=[
            "kind",
            "seed",
            "first_month",
            "step",
            "cells",
            "n",
            "recorded",
            "body",
            "gate_x_body",
            "share_any_death",
            "mean_gate",
        ],
    )
    df.to_csv(out, index=False)
    per_seed = (
        df.groupby(["kind", "seed", "step", "cells"], sort=False)[
            ["recorded", "body", "gate_x_body"]
        ]
        .sum()
        .reset_index()
    )
    per_seed["body/recorded"] = per_seed.body / per_seed.recorded
    per_seed["gate_x_body/recorded"] = per_seed.gate_x_body / per_seed.recorded
    agg = (
        per_seed.groupby(["kind", "step", "cells"], sort=False)
        .agg(
            recorded_per_forecast=("recorded", lambda v: v.iloc[0] / 13),
            body=("body/recorded", "median"),
            body_min=("body/recorded", "min"),
            body_max=("body/recorded", "max"),
            gate_x_body=("gate_x_body/recorded", "median"),
        )
        .reset_index()
    )
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}")
    for tg in KINDS:
        print(
            f"\n== {tg}: body mean / recorded deaths, median of five seeds (smallest, largest); gate x body / recorded"
        )
        q = agg[agg.kind == tg]
        for label in GROUPS:
            r = q[q.cells == label].set_index("step")
            print(
                f"   {label:13s} "
                + " | ".join(
                    f"step {k:2d}: {r.body[k]:6.3f} ({r.body_min[k]:.3f}, {r.body_max[k]:.3f}); {r.gate_x_body[k]:6.3f}"
                    for k in STEPS
                )
            )
            print(
                f"   {'':13s} recorded deaths per forecast: "
                + ", ".join(f"step {k}: {r.recorded_per_forecast[k]:,.0f}" for k in STEPS)
            )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
