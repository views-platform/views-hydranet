"""Fit the six scalings on a recorded run, and score every arm of PLAN.md section 10.

    python scale_run.py check  <run> <deaths.parquet> <first month> <out>
    python scale_run.py freeze <run> <deaths.parquet> <first month> <fits.json>
    python scale_run.py apply  <run> <deaths.parquet> <first month> <out> <fits.json>

`run` is the record folder of record_forecast.py. `check` corrects each origin with fits that know
only outcomes up to that origin's own last known month. `freeze` fits on all of the run and saves
the numbers. `apply` scores another run with saved fits; it reads no outcome before scoring.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaling  # noqa: E402
import scoring  # noqa: E402
from score_run import FIRST_MONTH, LEVEL_MONTHS, TARGETS, Recorded, score_month  # noqa: E402

DRAWS = 16
FIRST_CHECKED = 3  # the check starts at the origin with three known outcome months


class Run:
    """What the network said, per origin: the gate for every cell, mu and theta where asked."""

    def __init__(self, folder: str):
        self.folder = Path(folder)
        found = {
            int(re.search(r"origin(\d+)_t", f.name).group(1))
            for f in self.folder.glob("origin*_t*.npz")
        }
        self.origins = sorted(found)
        self.cells = np.load(self.folder / "cells.npz")["priogrid_id"]

    def last_known(self, origin: int) -> int:
        return origin + FIRST_MONTH

    def load(self, origin: int):
        """logit of the gate averaged over the draws [month, type, cell]; log mu and log theta
        [draw, month, type, cell]."""
        gate, mu, theta = 0.0, [], []
        for t in range(DRAWS):
            with np.load(self.folder / f"origin{origin}_t{t}.npz") as f:
                gate = gate + expit(f["logit_gate"].astype(np.float64)) / DRAWS
                mu.append(f["log_mu"]), theta.append(f["log_theta"])
        return np.log(gate) - np.log1p(-gate), np.stack(mu), np.stack(theta)


class Pairs:
    """Forecasts of a run next to what was recorded, kept small: the gate of every cell, the body
    only in cells with deaths."""

    def __init__(self, run: Run, recorded: Recorded):
        self.run, self.gate, self.body = run, {}, {}
        for origin in run.origins:
            logit, mu, theta = run.load(origin)
            months = run.last_known(origin) + 1 + np.arange(len(logit))
            for k in range(3):
                y = recorded.get(k, months, run.cells)
                for h in range(len(months)):
                    e = np.flatnonzero(y[h] > 0)
                    self.gate[k, h, origin] = logit[h, k].astype(np.float32), y[h] > 0
                    body = (a[:, h, k][:, e].astype(np.float64) for a in (mu, theta))
                    self.body[k, h, origin] = (y[h, e], *body)
            self.months = len(months)

    def fit(self, k: int, known_to: int) -> dict:
        """The scaling of one type's gate and body from every outcome up to month `known_to`."""
        use = [
            [o for o in self.run.origins if self.run.last_known(o) + 1 + h <= known_to]
            for h in range(self.months)
        ]
        said = [
            (self.gate[k, h, o][0][self.gate[k, h, o][1]], self.body[k, h, o][1].mean(axis=0))
            for h, origins in enumerate(use)
            for o in origins
        ]
        centres = [float(np.concatenate(s).mean()) for s in zip(*said)]
        gates, bodies = [], []
        for h, origins in enumerate(use):
            if not origins:
                gates.append(None), bodies.append(None)
                continue
            z, event = (np.concatenate([self.gate[k, h, o][i] for o in origins]) for i in (0, 1))
            label = np.repeat(origins, len(self.run.cells))
            gates.append(scaling.fit_gate(z.astype(np.float64), event, label, centres[0]))
            y, mu, theta = (
                np.concatenate([self.body[k, h, o][i] for o in origins], -1) for i in range(3)
            )
            label = np.repeat(origins, [len(self.body[k, h, o][0]) for o in origins])
            bodies.append(scaling.fit_body(y, mu, theta, label, centres[1]))
        return {
            "known_to": known_to,
            "centres": centres,
            "gate": scaling.pool(gates).tolist(),
            "body": scaling.pool(bodies).tolist(),
            "own": {
                name: [
                    None if f is None else [f[0].tolist(), np.sqrt(np.diag(f[1])).tolist()]
                    for f in fits
                ]
                for name, fits in (("gate", gates), ("body", bodies))
            },
        }


def arms(logit, mu, theta, fit: dict, h: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The 16 draws of every cell for one month, per arm. `logit` [cell]; `mu`, `theta` (logs)
    [draw, cell]. All arms use the same random numbers."""
    fire, place = rng.random((2, len(logit), DRAWS))
    mu, theta = mu.T.astype(np.float64), theta.T.astype(np.float64)
    gate, body = np.array(fit["gate"][h]), np.array(fit["body"][h])
    out = {}
    for name, g, b in (
        ("recomposed", 0 * gate, 0 * body),
        ("gate_scaled", gate, 0 * body),
        ("scaled", gate, body),
    ):
        hit = fire < scaling.scaled_gate(logit, g, fit["centres"][0])[:, None]
        draws = np.zeros(hit.shape)
        draws[hit] = scaling.sizes_at(
            place[hit], *scaling.scaled_body(mu[hit], theta[hit], b, fit["centres"][1])
        )
        out[name] = draws
    return out


def score(run: Run, recorded: Recorded, first_month: int, fit_for, origins, out: Path) -> None:
    levels = {}
    for k, target in enumerate(TARGETS):
        before = np.arange(first_month - LEVEL_MONTHS, first_month)
        levels[target] = scoring.levels(recorded.get(k, before, run.cells))
    rows = []
    for origin in origins:
        logit, mu, theta = run.load(origin)
        months = run.last_known(origin) + 1 + np.arange(len(logit))
        for k, target in enumerate(TARGETS):
            fit = fit_for(k, origin)
            if fit["known_to"] > run.last_known(origin):
                raise ValueError(f"origin {origin}: the fit knows month {fit['known_to']}")
            y = recorded.get(k, months, run.cells)
            rng = np.random.default_rng([20261224, k, origin])
            for h in range(len(months)):
                made = arms(logit[h, k], mu[:, h, k], theta[:, h, k], fit, h, rng)
                chances = {"gate": np.zeros(2), "gate_after_scaling": np.array(fit["gate"][h])}
                for arm, draws in made.items():
                    row = {"arm": arm, "target": target, "origin": origin, "step": h + 1}
                    rows.append(row | score_month(draws, y[h], levels[target], rng))
                for arm, g in chances.items():
                    p = scaling.scaled_gate(logit[h, k], g, fit["centres"][0])
                    s = scoring.reliability(p, y[h] > 0, rng, repeats=50)
                    row = {"arm": arm, "target": target, "origin": origin, "step": h + 1}
                    row |= {f"{part}_any": s[part] for part in ("mcb", "dsc", "unc", "mcb_floor")}
                    row["activation_ratio"] = s["stated"] / s["recorded"]
                    row |= {
                        f"ap_{n}": scoring.ap_star(y[h] >= v, p) for n, v in levels[target].items()
                    }
                    rows.append(row)
        print(f"scored origin {origin}", flush=True)
        pd.DataFrame(rows).to_csv(out / "scaled_rows.csv", index=False)


def main(mode: str, folder: str, deaths: str, first_month: str, out: str, fits: str = "") -> None:
    first, run = int(first_month), Run(folder)
    recorded = Recorded(deaths, first - LEVEL_MONTHS)
    if mode == "freeze":
        pairs = Pairs(run, recorded)
        last = run.last_known(run.origins[-1]) + pairs.months
        saved = {t: pairs.fit(k, last) for k, t in enumerate(TARGETS)}
        Path(out).write_text(json.dumps(saved, indent=1))
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    if mode == "apply":
        saved = json.loads(Path(fits).read_text())
        score(run, recorded, first, lambda k, o: saved[TARGETS[k]], run.origins, Path(out))
    elif mode == "check":
        pairs, made = Pairs(run, recorded), {}

        def fit_for(k, origin):
            made[f"{TARGETS[k]} {origin}"] = pairs.fit(k, run.last_known(origin))
            (Path(out) / "fits.json").write_text(json.dumps(made))
            return made[f"{TARGETS[k]} {origin}"]

        score(run, recorded, first, fit_for, run.origins[FIRST_CHECKED:], Path(out))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
