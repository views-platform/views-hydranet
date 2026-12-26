"""The December rule for "any deaths", scored against recorded deaths on a saved run.

    python december_rule.py <record> <deaths.parquet> <out prefix>

The December forecast pools 12 models: NB body, threshold gate, three models at each of the
thresholds 0.02, 0.04, 0.08 and 0.16. Its probability column is the share of pooled draws above 0.
Here one saved model stands in for all twelve: for each trajectory, a draw is above 0 when the
gate's chance is at or above the threshold and the body draws above 0. Arms, all as a stated
chance of any deaths per cell:

    december   mean over the four thresholds of the rule above
    thr_<t>    the rule with one threshold (0.20 is the saved run's own)
    soft       gate's chance x body's chance of a draw above 0
    gate       the gate's chance itself
    base36     the gate with one shift of all log-odds, so that the expected number of cells equals
               the average number recorded per month in the last 36 known months
    last36     the share of the cell's last 36 known months with deaths

Limits: one model; the saved paths were made with threshold 0.20, so the fed-back months are not
those a lower threshold would give. Writes <prefix>_rows.csv (one row per type, start month,
forecast month and arm) and <prefix>_bands.csv (per band of the stated chance).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-25_fao_too_low"))
sys.path.insert(0, str(HERE.parent / "2026-12-24_scaling_plan"))
from compose2 import STEPS, Record, matched  # noqa: E402
from score_run import FIRST_MONTH, TARGETS, Recorded  # noqa: E402

DECEMBER = (0.02, 0.04, 0.08, 0.16)
OWN = 0.20
EDGES = np.array([0, 0.005, 0.02, 0.04, 0.08, 0.16, 0.30, 0.50, 1.0000001])


def threshold_chance(p_t: np.ndarray, q: np.ndarray, thresholds) -> np.ndarray:
    """Share of draws above 0 per cell: mean over thresholds and trajectories of (p >= t) * q.
    `p_t` and `q` are [trajectory, cell]."""
    passed = np.mean([(p_t >= t) for t in thresholds], axis=0)
    return (passed * q).mean(0)


def arms(p_t, q, past):
    gate = p_t.mean(0)
    z = np.log(gate) - np.log1p(-gate)
    out = {"december": threshold_chance(p_t, q, DECEMBER)}
    for t in (*DECEMBER, OWN):
        out[f"thr_{t:.2f}"] = threshold_chance(p_t, q, (t,))
    out["soft"] = (p_t * q).mean(0)
    out["gate"] = gate
    out["base36"] = matched(z, past.sum(1).mean())
    out["last36"] = past.mean(0)
    return out


def main(folder, deaths, prefix):
    record, rows, bands = Record(folder), [], []
    for origin in record.origins:
        last = origin + FIRST_MONTH
        recorded = Recorded(deaths, last - 35)
        saved = record.load(origin)
        for k, target in enumerate(TARGETS):
            past = recorded.get(k, np.arange(last - 35, last + 1), record.cells) > 0
            for step in STEPS:
                h = step - 1
                hit = recorded.get(k, np.array([last + step]), record.cells)[0] > 0
                p_t = expit(saved["logit_gate"][:, h, k].astype(np.float64))
                q = record.body(saved, h, k).reach(1)
                key = {"type": target[3:5], "origin": origin, "step": step}
                for arm, c in arms(p_t, q, past).items():
                    if not np.isfinite(c).all():
                        raise ValueError(f"{key} {arm}: a stated chance is not a number")
                    score = {
                        "exp": c.sum(),
                        "rec": int(hit.sum()),
                        "brier": ((c - hit) ** 2).mean(),
                    }
                    rows.append(key | {"arm": arm} | score)
                    if arm in ("december", "gate", "base36", "thr_0.20"):
                        b = np.digitize(c, EDGES) - 1
                        for i in range(len(EDGES) - 1):
                            m = b == i
                            inside = {
                                "n": int(m.sum()),
                                "stated": c[m].sum(),
                                "rec": int(hit[m].sum()),
                            }
                            bands.append(key | {"arm": arm, "band": i} | inside)
        print("origin", origin, flush=True)
    pd.DataFrame(rows).to_csv(f"{prefix}_rows.csv", index=False)
    pd.DataFrame(bands).to_csv(f"{prefix}_bands.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
