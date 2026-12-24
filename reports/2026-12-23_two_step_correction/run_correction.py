"""Apply and score every arm of the two-step correction on one saved run (story T4, #851).

    python run_correction.py check  <run> <truth.parquet> <out_dir>  --trained-to 456
    python run_correction.py freeze <run> <truth.parquet> <fits.json> --trained-to 456 --month 504
    python run_correction.py apply  <run> <truth.parquet> <out_dir>  --fits <fits.json>

`check` corrects each origin with fits from the run's own earlier origins. `freeze` fits once on
every pair known by `--month` and saves the numbers. `apply` corrects another run with saved fits.
`run` is a folder as run_eval.py reads it: `draws/predictions_*_lr.tar.zst` and
`body_mean_*/bodymean_origin<o>.npz`. An origin without a gate file gets no chance arm.

Writes `rows.csv` (one row per arm, type, origin and step), `pairs.csv` (what each fit rests on)
and `not_scored.csv` (what is left out, and why). Plan: PLAN.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "2026-12-22_hurdle_experiment" / "eval")]
import run_eval  # noqa: E402
import sizes as sz  # noqa: E402
from chance import Chance, TooFewPairs, check_pairs, fit_chance, known_origins  # noqa: E402
from hurdle_eval import fair_crps, match_cells, score_origin  # noqa: E402

TARGETS = run_eval.TARGETS
SIZE_ARMS = {f"size_{m}": m for m in sz.METHODS}
CHANCE_ARMS = {"chance": None, **{f"chance_size_{m}": m for m in sz.METHODS}}
CONFLICTOLOGY_MONTHS = 36
SIZE_CLASSES = {"a": sz.Regression, "b": sz.QuantileMap, "c": sz.Recalibration}


@dataclasses.dataclass
class Forecasts:
    """One type of one run. Axis 0 is the origin, axis 1 the step (index 0 is step 1)."""

    target: str
    last_known: np.ndarray  # (O,)
    cells: np.ndarray  # (N,)
    country: np.ndarray  # (N,); below 0 is no country
    draws: np.ndarray  # (O, T, N, S)
    gate: np.ndarray  # (O, T, N); NaN for an origin without a gate file
    y: np.ndarray  # (O, T, N)
    history: np.ndarray  # (O, 36, N), up to and including the last known month

    @property
    def has_gate(self) -> np.ndarray:
        return ~np.isnan(self.gate).any(axis=(1, 2))


def load(run: str, truth_path: str, target: str) -> Forecasts:
    archives = glob.glob(f"{run}/draws/predictions_*_lr.tar.zst")
    if len(archives) != 1:
        raise ValueError(f"expected one draws archive, found {archives}")
    listing = subprocess.run(
        ["tar", "--zstd", "-tf", archives[0]], capture_output=True, check=True, text=True
    ).stdout.split()
    prefix = listing[0].split("/")[0]
    origin_dirs = sorted(
        {n.split("/")[1] for n in listing if "/origin_" in n}, key=lambda s: int(s.split("_")[1])
    )
    gate_files = {
        int(re.search(r"origin(\d+)", f).group(1)): f
        for f in glob.glob(f"{run}/body_mean_*/bodymean_origin*.npz")
    }
    t_months, t_cells, truth, (H, W) = run_eval._truth(truth_path)
    codes = pd.read_parquet(truth_path, columns=["c_id"]).reset_index()
    codes = codes.drop_duplicates("priogrid_id").set_index("priogrid_id")["c_id"]
    parts, cells, draws = [], None, None
    for i, od in enumerate(origin_dirs):
        months, these, cube = run_eval._draws(archives[0], prefix, od, target)
        if cells is not None and not np.array_equal(cells, these):
            raise ValueError(f"{od}: its cells differ from the first origin's")
        cells, M = these, int(months[0]) - 1
        if draws is None:  # filled in place: one type is about 2 GB
            draws = np.empty((len(origin_dirs), *cube.shape), dtype=np.float32)
        draws[i] = cube
        ti = match_cells(cells, t_cells)
        wanted = np.arange(M - CONFLICTOLOGY_MONTHS + 1, M + len(months) + 1)
        at = np.searchsorted(t_months, wanted)
        if at.max() >= len(t_months) or not np.array_equal(t_months[at], wanted):
            raise ValueError(f"{od}: months missing from the truth file")
        recorded = truth[target][at][:, ti]
        if np.isnan(recorded).any():
            raise ValueError(f"{od}: recorded values missing")
        gate = np.full((len(months), len(cells)), np.nan)
        origin = M - run_eval.FIRST_MONTH
        if origin in gate_files:
            dump = np.load(gate_files[origin])
            if int(dump["origin"]) != origin:
                raise ValueError(f"{gate_files[origin]} holds origin {dump['origin']}")
            gate = dump["gate"][:, H[ti], W[ti], TARGETS.index(target)].astype(np.float64)
        history, y = np.split(recorded, [CONFLICTOLOGY_MONTHS])
        parts.append((M, gate, y, history))
    last_known, gate, y, history = (np.stack(p) for p in zip(*parts))
    return Forecasts(
        target, last_known, cells, codes.loc[cells].to_numpy(), draws, gate, y, history
    )


def _rng(target: str, *numbers: int) -> np.random.Generator:
    return np.random.default_rng([20261224, TARGETS.index(target), *map(int, numbers)])


def _index(f: Forecasts, step: int, month: int, trained_to: int) -> np.ndarray:
    """Positions of the origins a fit for `step` may use at `month`. Leaks are refused twice."""
    origins = known_origins(f.last_known, step=step, month=month, trained_to=trained_to)
    check_pairs(origins + step, month=month, trained_to=trained_to)
    return np.flatnonzero(np.isin(f.last_known, origins))


def fit_step(f: Forecasts, step: int, month: int, trained_to: int) -> tuple[dict, dict]:
    """The fits for one step from every pair known by `month`, and what they rest on.

    A fit that has too few pairs is a string that says so.
    """
    use = _index(f, step, month, trained_to)
    gated = use[f.has_gate[use]]
    rng = _rng(f.target, 1, month, step)
    fits: dict = {}
    event = f.y[gated, step - 1] > 0
    try:
        fits["chance"] = fit_chance(f.gate[gated, step - 1].ravel(), event.ravel())
    except TooFewPairs as error:
        fits["chance"] = str(error)
    y = f.y[use, step - 1].ravel()
    draws = f.draws[use, step - 1].reshape(-1, f.draws.shape[-1])
    pairs = (y > 0) & (draws > 0).any(axis=1)
    for name, fit in sz.METHODS.items():
        try:
            fits[name] = fit(draws[pairs].astype(np.float64), y[pairs], rng)
        except TooFewPairs as error:
            fits[name] = str(error)
    a = fits["a"]
    basis = {
        "target": f.target,
        "month": month,
        "step": step,
        "origins_size": len(use),
        "origins_chance": len(gated),
        "event_cells_chance": int(event.sum()),
        "event_cells_size": int(pairs.sum()),
        "one_draw_cells_left_out_of_a": None if isinstance(a, str) else a.cells_left_out,
    }
    return fits, basis


def opened_sizes(f: Forecasts, month: int, trained_to: int) -> np.ndarray:
    """Recorded sizes of cells that had deaths and only zero draws, over all steps known by
    `month`; each cell and month once."""
    found = []
    for step in range(1, f.y.shape[1] + 1):
        for o in _index(f, step, month, trained_to):
            y = f.y[o, step - 1]
            hit = np.flatnonzero((y > 0) & ~(f.draws[o, step - 1] > 0).any(axis=1))
            found.append(np.column_stack([np.full(len(hit), f.last_known[o] + step), hit, y[hit]]))
    if not found:
        return np.array([])
    month_, cell, size = np.concatenate(found).T
    return sz.sizes_once_per_cell_month(month_, cell, size)


def _describe(opened: np.ndarray) -> dict:
    """The list's length and how much one large event weighs in it (PLAN.md section 3)."""
    if len(opened) == 0:
        return {"opened_sizes": 0}
    return {
        "opened_sizes": len(opened),
        "opened_median": float(np.median(opened)),
        "opened_mean": float(opened.mean()),
        "opened_max": float(opened.max()),
        "opened_max_share": float(opened.max() / opened.sum()),
    }


def country_crps(draws: np.ndarray, y: np.ndarray, country: np.ndarray) -> float:
    """Mean over countries of the fair CRPS of the country's total."""
    inside = country >= 0
    codes, index = np.unique(country[inside], return_inverse=True)
    totals = np.zeros((len(codes), draws.shape[1]))
    np.add.at(totals, index, draws[inside])
    return float(fair_crps(totals, np.bincount(index, weights=y[inside])).mean())


def correct(f: Forecasts, o: int, step: int, arm: str, fits: dict, opened: np.ndarray):
    """The corrected draws (cells, S) of one arm, or a string that says why there are none."""
    draws = f.draws[o, step - 1].astype(np.float64)
    method = SIZE_ARMS.get(arm) or CHANCE_ARMS.get(arm)
    fit = None if method is None else fits[method]
    if isinstance(fit, str):
        return f"size fit: {fit}"
    corrected = draws if fit is None else fit.correct(draws)
    if arm in SIZE_ARMS:
        return corrected
    if not f.has_gate[o]:
        return "no gate file for this origin"
    if isinstance(fits["chance"], str):
        return f"chance fit: {fits['chance']}"
    if len(opened) == 0:
        return "no recorded sizes for cells with only zero draws"
    rng = _rng(f.target, 2, f.last_known[o], step)  # every chance arm opens the same draws
    return sz.redraw(corrected, fits["chance"](f.gate[o, step - 1]), opened, rng)


def _references(f: Forecasts, o: int):
    """The three forecasts the arms are compared with, one at a time to save memory."""
    T, N, S = f.draws.shape[1:]
    yield "uncorrected", f.draws[o].astype(np.float64)
    yield "persistence", np.broadcast_to(f.history[o, -1][None, :, None], (T, N, S)).copy()
    pick = _rng(f.target, 3, f.last_known[o]).integers(CONFLICTOLOGY_MONTHS, size=(T, N, S))
    yield "conflictology", f.history[o][pick, np.arange(N)[None, :, None]]


def _score(f: Forecasts, o: int, arm: str, by_step: dict[int, np.ndarray]) -> list[dict]:
    at = np.array(sorted(by_step)) - 1
    rows = score_origin(
        np.stack([by_step[s + 1] for s in at]),
        f.y[o, at],
        f.history[o, -12:],
        origin=int(f.last_known[o]) - run_eval.FIRST_MONTH,
        target=f.target,
        gate_prob=f.gate[o, at] if arm == "uncorrected" and f.has_gate[o] else None,
    )
    for row, s in zip(rows, at):
        row["step"] = int(s) + 1
        row["crps_country"] = country_crps(by_step[s + 1], f.y[o, s], f.country)
        row["arm"] = arm
    return rows


def score_run(f: Forecasts, fits_for) -> tuple[list[dict], list[dict]]:
    """Score every arm. `fits_for(last known month, step)` gives (fits, opened sizes)."""
    rows, skipped = [], []
    steps = range(1, f.y.shape[1] + 1)
    for o, month in enumerate(f.last_known):
        for arm, cube in _references(f, o):
            rows += _score(f, o, arm, dict(zip(steps, cube)))
        for step in steps:
            fits, opened = fits_for(int(month), step)
            for arm in [*SIZE_ARMS, *CHANCE_ARMS]:
                out = correct(f, o, step, arm, fits, opened)
                if isinstance(out, str):
                    skipped.append(
                        {
                            "target": f.target,
                            "origin": int(month) - run_eval.FIRST_MONTH,
                            "step": step,
                            "arm": arm,
                            "reason": out,
                        }
                    )
                else:
                    rows += _score(f, o, arm, {step: out})
        print(f"scored {f.target} origin {month - run_eval.FIRST_MONTH}", flush=True)
    return rows, skipped


def fits_to_json(fits: dict) -> dict:
    return {k: v if isinstance(v, str) else dataclasses.asdict(v) for k, v in fits.items()}


def fits_from_json(saved: dict) -> dict:
    kinds = {"chance": Chance, **SIZE_CLASSES}
    return {
        k: v
        if isinstance(v, str)
        else kinds[k](**{a: tuple(b) if isinstance(b, list) else b for a, b in v.items()})
        for k, v in saved.items()
    }


def _write(out_dir: str, rows: list, basis: list, skipped: list) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    first = ["arm", "target", "origin", "step"]
    frame[first + [c for c in frame if c not in first]].to_csv(out / "rows.csv", index=False)
    pd.DataFrame(basis).to_csv(out / "pairs.csv", index=False)
    pd.DataFrame(skipped).to_csv(out / "not_scored.csv", index=False)


def _check_type(run: str, truth: str, target: str, trained_to: int):
    f, basis = load(run, truth, target), []
    opened = {int(m): opened_sizes(f, int(m), trained_to) for m in f.last_known}

    def fits_for(month, step):
        fits, what = fit_step(f, step, month, trained_to)
        basis.append({**what, **_describe(opened[month])})
        return fits, opened[month]

    rows, skipped = score_run(f, fits_for)
    return rows, basis, skipped


def check(run: str, truth: str, out_dir: str, trained_to: int) -> None:
    done = [_check_type(run, truth, target, trained_to) for target in TARGETS]
    _write(out_dir, *(sum(parts, []) for parts in zip(*done)))


def _freeze_type(run: str, truth: str, target: str, trained_to: int, month: int) -> dict:
    f, steps = load(run, truth, target), {}
    for step in range(1, f.y.shape[1] + 1):
        fits, what = fit_step(f, step, month, trained_to)
        steps[str(step)] = {"fits": fits_to_json(fits), "pairs": what}
    print(f"fitted {target}", flush=True)
    return {"steps": steps, "opened_sizes": opened_sizes(f, month, trained_to).tolist()}


def freeze(run: str, truth: str, path: str, trained_to: int, month: int) -> None:
    types = {t: _freeze_type(run, truth, t, trained_to, month) for t in TARGETS}
    saved = {"month": month, "trained_to": trained_to, "run": Path(run).name, "types": types}
    Path(path).write_text(json.dumps(saved))


def _apply_type(run: str, truth: str, target: str, saved: dict):
    f, of_type = load(run, truth, target), saved["types"][target]
    if (f.last_known < saved["month"]).any():
        raise ValueError(
            f"the fits use outcomes up to month {saved['month']}, later than the forecast "
            f"month of an origin ({f.last_known.min()})"
        )
    opened = np.array(of_type["opened_sizes"])
    fits = {int(s): fits_from_json(v["fits"]) for s, v in of_type["steps"].items()}
    basis = [{**v["pairs"], **_describe(opened)} for v in of_type["steps"].values()]
    rows, skipped = score_run(f, lambda month, step: (fits[step], opened))
    return rows, basis, skipped


def apply(run: str, truth: str, out_dir: str, fits_path: str) -> None:
    saved = json.loads(Path(fits_path).read_text())
    done = [_apply_type(run, truth, target, saved) for target in TARGETS]
    _write(out_dir, *(sum(parts, []) for parts in zip(*done)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("mode", choices=["check", "freeze", "apply"])
    p.add_argument("run")
    p.add_argument("truth")
    p.add_argument("out")
    p.add_argument("--trained-to", type=int)
    p.add_argument("--month", type=int)
    p.add_argument("--fits")
    a = p.parse_args()
    if a.mode == "apply":
        if not a.fits:
            p.error("apply needs --fits")
        apply(a.run, a.truth, a.out, a.fits)
    elif a.trained_to is None or (a.mode == "freeze" and a.month is None):
        p.error("check needs --trained-to; freeze needs --trained-to and --month")
    elif a.mode == "check":
        check(a.run, a.truth, a.out, a.trained_to)
    else:
        freeze(a.run, a.truth, a.out, a.trained_to, a.month)
