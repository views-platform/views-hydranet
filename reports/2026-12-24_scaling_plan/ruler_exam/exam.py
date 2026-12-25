"""Exam of the measures: reality is drawn FROM the scaled forecast, so the right answer is known.
Then forecasts with known errors are scored. Which measures notice?"""

import json, sys
import numpy as np, pandas as pd
import scoring as sc
from scale_run import Run, arms
from score_run import TARGETS

R = "../../../views-models/reports/2026-12-24_scaling_runs/run_B_validation/record_validation"
fits = json.load(open("fits_frozen.json"))
L = json.load(open("run_B/levels.json"))
run = Run(R)
rows = []
for o in (383, 389, 395):
    logit, mu, th = run.load(o)
    for k, t in enumerate(TARGETS):
        for h in (0, 17, 35):
            rng = np.random.default_rng([o, k, h])
            z = arms(logit[h, k], mu[:, h, k], th[:, h, k], fits[t], h, rng)["scaled"]
            truth = arms(logit[h, k], mu[:, h, k], th[:, h, k], fits[t], h, rng)["scaled"][
                :, rng.integers(16)
            ]
            keep = rng.random(z.shape)
            F = {
                "right": z,
                "never any deaths": 0 * z,
                "half as often": np.where(keep < 0.5, z, 0),
                "sizes / 3": np.where(z > 0, np.maximum(1, np.round(z / 3)), 0),
                "sizes x 3": z * 3,
            }
            for a, d in F.items():
                for l, v in L[t].items():
                    p = (d >= v).mean(1)
                    r = sc.reliability(p, truth >= v, rng, 50)
                    rows.append(
                        (
                            t[3:5],
                            h + 1,
                            l,
                            a,
                            p.sum() / max((truth >= v).sum(), 1),
                            r["mcb"] * 1e6,
                            r["mcb"] / r["mcb_floor"] if r["mcb_floor"] else np.nan,
                            sc.threshold_crps(d, truth, v).mean() * 1e3,
                            sc.firing_and_size(d, truth)["size_ratio"],
                        )
                    )
d = pd.DataFrame(
    rows,
    columns="type step level forecast count_ratio mcb_e6 mcb_over_noise crps size_ratio".split(),
)
d.to_csv(sys.argv[1], index=False)
pd.set_option("display.width", 200)
print(
    d.groupby(["type", "level", "forecast"], sort=False)[
        ["count_ratio", "mcb_e6", "mcb_over_noise", "crps", "size_ratio"]
    ]
    .median()
    .round(3)
    .to_string()
)
