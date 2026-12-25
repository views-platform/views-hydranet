"""Can the gate be corrected without any past forecast of the model? Level "any deaths" only.

    python base_rate.py <record> <deaths.parquet> <gate fits of the other run> <out.csv>

`base36` / `base12`: the same shift is added to every cell's log-odds, chosen so that the expected number of cells
with deaths equals the average number recorded per month in the last 36 / 12 known months. Nothing after the last
known month is used. Beside it: raw, pw (odds halved), fit (shift and stretch fitted on the other run), and the
model's own delivered chance. Brier scores from stated chances."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-24_scaling_plan"))
from compose2 import DRAWS, STEPS, Record, scaled_gate  # noqa: E402
from score_run import FIRST_MONTH, TARGETS, Recorded  # noqa: E402


def matched(z, wanted):
    """The shift a with sum(expit(z + a)) = wanted."""
    return brentq(lambda a: expit(z + a).sum() - wanted, -30, 30)


def main(folder, deaths, fits, out):
    record, fits, rows = Record(folder), json.load(open(fits)), []
    for origin in record.origins:
        last = origin + FIRST_MONTH
        recorded = Recorded(deaths, last - 35)
        gate = []
        for t in range(DRAWS):
            with np.load(record.folder / f"origin{origin}_t{t}.npz") as f:
                gate.append(expit(f["logit_gate"][list(np.array(STEPS) - 1)].astype(np.float64)))
        gate = np.stack(gate)  # [trajectory, step, type, cell]
        for k, target in enumerate(TARGETS):
            past = recorded.get(k, np.arange(last - 35, last + 1), record.cells) > 0
            for i, step in enumerate(STEPS):
                y = recorded.get(k, np.array([last + step]), record.cells)[0] > 0
                p = gate[:, i, k].mean(0)
                z = np.log(p) - np.log1p(-p)
                f = fits[target]
                a36, a12 = matched(z, past.sum(1).mean()), matched(z, past[-12:].sum(1).mean())
                said = {
                    "delivered": (gate[:, i, k] >= 0.2).mean(0)
                    * np.nan,  # needs the body; kept empty here
                    "raw": p,
                    "pw": expit(z - np.log(2)),
                    "fit": scaled_gate(z, np.array(f["gate"][step - 1]), f["centres"][0]),
                    "base36": expit(z + a36),
                    "base12": expit(z + a12),
                    "last_36_months": past.mean(0),
                }
                for arm, c in said.items():
                    rows.append({"type": target[3:5], "origin": origin, "step": step, "arm": arm, "exp": c.sum(),
                                 "rec": y.sum(), "brier": ((c - y) ** 2).mean(), "shift36": a36, "shift12": a12})  # fmt: skip
        print("origin", origin, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
