"""How low are the numbers, what is the gate's part and what the body's, and does the scaling repair it?

    python levels.py <run> <deaths.parquet> <levels.json> <fits.json> <out.csv>

Everything from the network's stated chances, no random draws. One row per type, start month, forecast
month and arm. Arms: `delivered` (each pass's own 0.20 threshold on the gate times its own body),
`no_threshold` (the gate used as a chance), `gate_scaled`, `both_scaled`, `last_36_months` (the cell's own).
For each level k: expected and recorded number of cells with at least k deaths, and the Brier score.
`total`: expected and recorded deaths. `body_*`: only cells with deaths, only the sizes: expected and
recorded number of them with at least k deaths, and expected and recorded deaths in them."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_plan"))
import scaling  # noqa: E402
from exact_ap import at_least  # noqa: E402
from scale_run import DRAWS, Run  # noqa: E402
from score_run import TARGETS, Recorded  # noqa: E402

STEPS = (1, 6, 12, 18, 24, 36)


def main(folder, deaths, levels, fits, out):
    run = Run(folder)
    levels, fits = json.load(open(levels)), json.load(open(fits))
    recorded = Recorded(deaths, run.last_known(run.origins[0]) - 35)
    rows = []
    for origin in run.origins:
        logit, mu, theta = run.load(origin)
        own = []
        for t in range(DRAWS):
            with np.load(run.folder / f"origin{origin}_t{t}.npz") as f:
                own.append(expit(f["logit_gate"]) >= 0.2)
        own, last = np.stack(own), run.last_known(origin)
        for k, target in enumerate(TARGETS):
            fit = fits[target]
            past = recorded.get(k, np.arange(last - 35, last + 1), run.cells)
            for step in STEPS:
                h = step - 1
                y = recorded.get(k, np.array([last + step]), run.cells)[0]
                m, th = mu[:, h, k].astype(np.float64), theta[:, h, k].astype(np.float64)
                ms, ts = (
                    np.log(v)
                    for v in scaling.scaled_body(
                        m, th, np.array(fit["body"][h]), fit["centres"][1]
                    )
                )
                p = expit(logit[h, k])
                q = scaling.scaled_gate(logit[h, k], np.array(fit["gate"][h]), fit["centres"][0])
                fires, hit = own[:, h, k], y > 0
                any_raw, any_new = at_least(1, m, th), at_least(1, ms, ts)

                def arms(raw, new):
                    return {
                        "delivered": (fires * raw).mean(0),
                        "no_threshold": p * (raw / any_raw).mean(0),
                        "gate_scaled": q * (raw / any_raw).mean(0),
                        "both_scaled": q * (new / any_new).mean(0),
                    }

                row = {
                    a: {}
                    for a in (
                        "delivered",
                        "no_threshold",
                        "gate_scaled",
                        "both_scaled",
                        "last_36_months",
                    )
                }
                for name, level in levels[target].items():
                    raw, new = at_least(level, m, th), at_least(level, ms, ts)
                    said = arms(raw, new) | {"last_36_months": (past >= level).mean(0)}
                    for a, c in said.items():
                        row[a] |= {
                            f"exp_{name}": c.sum(),
                            f"rec_{name}": (y >= level).sum(),
                            f"brier_{name}": ((c - (y >= level)) ** 2).mean(),
                        }
                    for a, c in (("no_threshold", raw / any_raw), ("both_scaled", new / any_new)):
                        row[a] |= {
                            f"body_exp_{name}": c.mean(0)[hit].sum(),
                            f"body_rec_{name}": (y >= level).sum(),
                        }
                for a, c in (
                    arms(np.exp(m), np.exp(ms)) | {"last_36_months": past.mean(0)}
                ).items():
                    row[a] |= {"exp_total": c.sum(), "rec_total": y.sum()}
                for a, c in (
                    ("no_threshold", np.exp(m) / any_raw),
                    ("both_scaled", np.exp(ms) / any_new),
                ):
                    row[a] |= {"body_exp_total": c.mean(0)[hit].sum(), "body_rec_total": y.sum()}
                for a, r in row.items():
                    rows.append(
                        {"type": target[3:5], "origin": origin, "step": step, "arm": a} | r
                    )
        print("origin", origin, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
