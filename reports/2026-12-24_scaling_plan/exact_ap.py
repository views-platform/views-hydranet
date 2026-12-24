"""AP from the exact chances of reaching each level, with no random draws (PLAN.md section 11).

    python exact_ap.py <run> <deaths> <first month> <fits.json> <levels.json> <out.csv> [months]

The same forecasts as scale_run.py, read as if there were endless draws. It separates what a
forecast knows from what 16 draws can show. Every arm is treated alike: the delivered forecast is
each draw's threshold on its own gate times its own body, conflictology the share of the cell's
last 36 months. `ap_16` and `ap_128` rank the cells by the share of that many random draws that
reach the level.
"""

import json
import sys

import numpy as np
import pandas as pd
import scaling
import scoring
from scale_run import DRAWS, Run
from scipy.special import betainc, expit
from score_run import HISTORY, LEVEL_MONTHS, TARGETS, Recorded


def at_least(level: float, log_mu, log_theta) -> np.ndarray:
    """P(Y >= level) of the negative binomial."""
    mu, theta = np.exp(log_mu), np.exp(log_theta)
    if level <= 1:
        return np.exp(scaling.log_positive(mu, theta))
    return betainc(np.ceil(level), theta, mu / (mu + theta))


def main(folder, deaths, first, fits, levels, out, months="1,18,36"):
    run, saved = Run(folder), json.load(open(fits))
    recorded, levels, rows = (
        Recorded(deaths, int(first) - LEVEL_MONTHS),
        json.load(open(levels)),
        [],
    )
    for origin in run.origins:
        if f"{TARGETS[0]} {origin}" not in saved and TARGETS[0] not in saved:
            continue
        logit, mu, theta = run.load(origin)
        rng = np.random.default_rng(origin)
        own = []
        for t in range(DRAWS):
            with np.load(run.folder / f"origin{origin}_t{t}.npz") as f:
                own.append(expit(f["logit_gate"].astype(np.float64)) >= 0.2)
        own, last = np.stack(own), run.last_known(origin)
        for k, target in enumerate(TARGETS):
            fit = saved.get(f"{target} {origin}") or saved[target]
            past = recorded.get(k, np.arange(last - HISTORY + 1, last + 1), run.cells)
            for step in map(int, months.split(",")):
                h, y = step - 1, recorded.get(k, np.array([last + step]), run.cells)[0]
                m, th = mu[:, h, k].astype(np.float64), theta[:, h, k].astype(np.float64)
                ms, ts = (
                    np.log(v)
                    for v in scaling.scaled_body(
                        m, th, np.array(fit["body"][h]), fit["centres"][1]
                    )
                )
                p = expit(logit[h, k])
                q = scaling.scaled_gate(logit[h, k], np.array(fit["gate"][h]), fit["centres"][0])
                any_m, any_s = at_least(1, m, th), at_least(1, ms, ts)
                row = {"target": target, "origin": origin, "step": step}
                for name, level in levels[target].items():
                    raw = at_least(level, m, th)
                    chance = {
                        "delivered": (own[:, h, k] * raw).mean(axis=0),
                        "gate_scaled": q * (raw / any_m).mean(axis=0),
                        "recomposed": p * (raw / any_m).mean(axis=0),
                        "scaled": q * (at_least(level, ms, ts) / any_s).mean(axis=0),
                        "conflictology": (past >= level).mean(axis=0),
                        "mean_12_months": past[-12:].mean(axis=0),
                    }
                    for arm, c in chance.items():
                        scores = {"ap": scoring.ap_star(y >= level, c)}
                        for n in (16, 128) if arm != "mean_12_months" else ():
                            share = rng.binomial(n, np.clip(c, 0, 1))  # c may pass 1 by rounding
                            scores[f"ap_{n}"] = scoring.ap_star(y >= level, share)
                        rows.append(row | {"level": name, "arm": arm} | scores)
        print("origin", origin, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
