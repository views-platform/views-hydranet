"""Is the size right, given that there were deaths? A diagnostic of the body alone.

    python size_calibration.py <run> <deaths.parquet> <first month> <fits.json> <out.csv>

For every cell with deaths: the place of the recorded size in the forecast's own distribution of
sizes given deaths, from 0 to 1 (randomised within ties). A body that is right gives places spread
evenly: half above 0.5, a tenth above 0.9 and a tenth below 0.1. The delivered body and the scaled
one. It looks only at cells with deaths, so it diagnoses the body and must not choose a winner
(evaluation report 8.3).
"""

import json
import sys

import numpy as np
import pandas as pd
import scaling
from exact_ap import at_least
from scale_run import Run
from score_run import LEVEL_MONTHS, TARGETS, Recorded


def place(y, log_mu, log_theta, rng) -> np.ndarray:
    """`y` [cell]; `log_mu`, `log_theta` [draw, cell]; the size distribution averages the draws."""
    above, reach = np.zeros((2, len(y)))
    for m, t in zip(log_mu, log_theta):
        any_deaths = at_least(1, m, t)
        tail = [np.array([at_least(v, a, b) for v, a, b in zip(y + e, m, t)]) for e in (0, 1)]
        reach += tail[0] / any_deaths / len(log_mu)
        above += tail[1] / any_deaths / len(log_mu)
    return 1 - above - rng.random(len(y)) * (reach - above)


def main(folder, deaths, first, fits, out):
    run, saved, rows = Run(folder), json.load(open(fits)), []
    recorded = Recorded(deaths, int(first) - LEVEL_MONTHS)
    for origin in run.origins:
        if f"{TARGETS[0]} {origin}" not in saved and TARGETS[0] not in saved:
            continue
        _, mu, theta = run.load(origin)
        last = run.last_known(origin)
        for k, target in enumerate(TARGETS):
            fit = saved.get(f"{target} {origin}") or saved[target]
            y = recorded.get(k, last + 1 + np.arange(mu.shape[1]), run.cells)
            rng = np.random.default_rng([k, origin])
            for h in range(len(y)):
                e = np.flatnonzero(y[h] > 0)
                m, t = (a[:, h, k][:, e].astype(np.float64) for a in (mu, theta))
                b = np.array(fit["body"][h])
                ms, ts = (np.log(v) for v in scaling.scaled_body(m, t, b, fit["centres"][1]))
                for arm, a, c in (("delivered", m, t), ("scaled", ms, ts)):
                    u = place(y[h, e], a, c, rng)
                    rows += [(target, origin, h + 1, arm, s, v) for s, v in zip(y[h, e], u)]
        print("origin", origin, flush=True)
    names = ["target", "origin", "step", "arm", "size", "place"]
    pd.DataFrame(rows, columns=names).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
