"""New draws for one recorded forecast: the chance of deaths from the gate, the deaths from the body.

    python recompose.py <record> <deaths.parquet> <draws folder> <out folder> [base months] [seed]

`<record>` is what record_forecast2.py saved for the run, `<draws folder>` the same run's own draws
(`origin_*/lr_*_best/{identifiers.npz, y_pred.npy}`), `<deaths.parquet>` the recorded deaths the run
downloaded. The output has the layout, the rows and the number of draws of `<draws folder>`; only the
values of `y_pred.npy` are new. Nothing here is fed back into a forecast.

For every start month, violence type and forecast month (z: log-odds of the gate, averaged over the
16 trajectories as a chance; mu, theta: the body of one trajectory, floored as the package floors it):
  p' = sigmoid(z + a), one a for all cells, so that sum(p') is the average number of cells with deaths
       per month in the last `base months` (default 36) months known at the start;
  S  = the body given that it is above zero, its mean rescaled to mu / p' (shape untouched); 1 where mu <= p';
  Y  = B * S with B ~ Bernoulli(p'), one draw per trajectory.
This is the arm `anchored_base36` (or `anchored_base12`) of compose2.py.
`summary.csv` in the output: per start month, type and forecast month the expected and the drawn number of
cells with deaths and deaths, next to the average of the last 12 known months.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bodies import Anchored  # noqa: E402
from compose2 import DRAWS, PARTS, Record, matched  # noqa: E402
from score_run import TARGETS, Recorded  # noqa: E402


def draw_month(logit_gate, body, wanted_cells, rng):
    """One forecast month of one type: (draws [trajectory, cell], p' [cell], mean of a draw [trajectory, cell])."""
    mean_gate = expit(logit_gate).mean(0)
    chance = matched(np.log(mean_gate) - np.log1p(-mean_gate), wanted_cells)
    sizes = Anchored(body, body.mean() / chance)
    fire, place, pick = rng.random((3, *logit_gate.shape))
    return (
        np.where(fire < chance, sizes.sizes(place, pick), 0.0),
        chance,
        chance * sizes.cond_mean(),
    )


def template(folder: Path, cells: np.ndarray):
    """The rows of the run's own draws: (months, row of every [cell, month]); every type must agree."""
    seen = None
    for target in TARGETS:
        ids = np.load(folder / target / "identifiers.npz")
        months = np.unique(ids["time"])
        if len(ids["time"]) != len(cells) * len(months):
            raise ValueError(f"{folder / target}: not one row per cell and month")
        c, m = np.searchsorted(cells, ids["unit"]), np.searchsorted(months, ids["time"])
        if (c >= len(cells)).any() or (cells[c] != ids["unit"]).any():
            raise ValueError(f"{folder / target}: a cell that the record does not have")
        rows = np.full((len(cells), len(months)), -1)
        rows[c, m] = np.arange(len(c))
        if (rows < 0).any():
            raise ValueError(f"{folder / target}: a cell and month is missing or double")
        if (np.diff(months) != 1).any():
            raise ValueError(f"{folder / target}: the months are not consecutive")
        if seen is not None and not (
            np.array_equal(seen[0], months) and np.array_equal(seen[1], rows)
        ):
            raise ValueError(f"{folder}: the types do not have the same rows")
        seen = (months, rows)
    return seen


def main(record_dir, deaths, draws, out, base_months="36", seed="20261225"):
    record, out, base_months = Record(record_dir), Path(out), int(base_months)
    named = Path(record_dir) / "model.json"
    if named.exists():
        record.kind = json.loads(named.read_text())["body"]
    if record.kind not in PARTS:
        raise ValueError(f"unknown body {record.kind!r}")
    if base_months < 12:
        raise ValueError("the base needs at least 12 months")
    if not (np.diff(record.cells) > 0).all():
        raise ValueError("the record's cells are not sorted")
    folders = sorted(Path(draws).glob("origin_*"), key=lambda p: int(p.name.split("_")[1]))
    if len(folders) != len(record.origins) or not folders:
        raise ValueError(
            f"{len(record.origins)} recorded start months, {len(folders)} in the draws"
        )
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    summary = []
    for origin, folder in zip(record.origins, folders):
        months, rows = template(folder, record.cells)
        last = int(months[0]) - 1
        recorded = Recorded(deaths, last - base_months + 1)
        if recorded.months.max() < last:
            raise ValueError(f"the recorded deaths end before month {last}")
        saved = record.load(origin)
        if saved["logit_gate"].shape[1] != len(months):
            raise ValueError(
                f"{len(months)} forecast months in the draws, {saved['logit_gate'].shape[1]} recorded"
            )
        for k, target in enumerate(TARGETS):
            past = recorded.get(k, np.arange(last - base_months + 1, last + 1), record.cells)
            wanted = (past > 0).sum(1).mean()
            old = np.load(folder / target / "y_pred.npy", mmap_mode="r")
            if old.shape != (rows.size, DRAWS):
                raise ValueError(f"{folder / target}: expected {DRAWS} draws per row")
            new = np.empty(old.shape, old.dtype)
            for h in range(len(months)):
                rng = np.random.default_rng([int(seed), origin, k, h])
                y, chance, mean = draw_month(
                    saved["logit_gate"][:, h, k].astype(np.float64),
                    record.body(saved, h, k),
                    wanted,
                    rng,
                )
                if not np.isfinite(y).all() or (y < 0).any() or (y != np.round(y)).any():
                    raise ValueError(f"{target}, month {h + 1}: a draw is not a count")
                if y.max() > np.finfo(old.dtype).max:
                    raise ValueError(
                        f"{target}, month {h + 1}: a draw does not fit the file's number type"
                    )
                new[rows[:, h]] = y.T
                year = past[-12:]
                summary.append(
                    {
                        "origin": origin,
                        "type": target[3:5],
                        "month": h + 1,
                        "month_id": int(months[h]),
                        "cells_expected": chance.sum(),
                        "cells_drawn_p50": np.median((y > 0).sum(1)),
                        "cells_before_p50": np.median((old[rows[:, h]] > 0).sum(0)),
                        "cells_last_12": (year > 0).sum(1).mean(),
                        "deaths_expected": mean.mean(0).sum(),
                        "deaths_drawn_p50": np.median(y.sum(1)),
                        "deaths_drawn_max": y.sum(1).max(),
                        "deaths_before_p50": np.median(old[rows[:, h]].sum(0, dtype=np.float64)),
                        "deaths_last_12": year.sum(1).mean(),
                        "largest_drawn": y.max(),
                        "largest_last_12": year.max(),
                    }
                )
            to = out / folder.name / target
            to.mkdir(parents=True)
            shutil.copyfile(folder / target / "identifiers.npz", to / "identifiers.npz")
            np.save(to / "y_pred.npy", new)
        print("start month", origin, "done", flush=True)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    (out / "recompose.json").write_text(
        json.dumps(
            {
                "record": str(record_dir),
                "draws": str(draws),
                "base_months": base_months,
                "seed": int(seed),
                "body": record.kind,
                "arm": f"anchored_base{base_months}",
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
