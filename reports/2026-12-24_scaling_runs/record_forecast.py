"""Run a model's own evaluation and also save what the network said, for every draw (#847).

A finished run keeps the draws after the gate, and one average of the gate and of the body's mean.
Scaling the gate and the body needs what lies behind each draw. This script saves, per origin and
trajectory (one trajectory gives one of the 16 draws): the gate's probability and the body's mean
`mu` and shape `theta`, for every land cell, month and type. Nothing in the package or the forecast
changes: the script reads the inputs of `HydraNetInference._draw_month` and calls it as it was.

    cd <views-models>/models/<model>        # trained model in artifacts/
    RECORD_OUT=/workspace/record WANDB_MODE=offline <venv>/bin/python \
        <path>/record_forecast.py -r calibration -e -sa
    <venv>/bin/python <path>/record_forecast.py --check /workspace/record <draws folder>

Files: `cells.npz` (priogrid_id, row and column in the grid) and `origin<o>_t<k>.npz` with
`logit_gate`, `log_mu`, `log_theta`, each [month, type, cell], float16. `--check` compares the
record with the run's own draws and must pass before the pod is shut down.
"""

import glob
import os
import re
import runpy
import sys
from pathlib import Path

import numpy as np

TYPES = ("lr_sb_best", "lr_ns_best", "lr_os_best")
GRID_H = 360
WHERE = re.compile(r"^forecast, origin (\d+), pass (\d+), trajectory (\d+), month (\d+)$")


def land_cells(parquet):
    """priogrid_id, grid row and grid column of every cell in the run's own downloaded data."""
    import pandas as pd

    df = pd.read_parquet(parquet, columns=["row", "col"]).reset_index()
    df = df.drop_duplicates("priogrid_id").sort_values("priogrid_id")
    row, col = df["row"].to_numpy().astype(int), df["col"].to_numpy().astype(int)
    return df["priogrid_id"].to_numpy(), GRID_H - row, col - 1  # row 1 is the southernmost


class Recorder:
    def __init__(self, out, h, w, months, trajectories_per_pass):
        self.out, self.h, self.w = Path(out), h, w
        self.months, self.per_pass = months, trajectories_per_pass
        self.now, self.open = None, None

    def add(self, context, reg, gate):
        """`reg` [1, 2 * types, H, W] holds (mu, theta) per type; `gate` [1, types, H, W]."""
        found = WHERE.match(context)
        if found is None:
            raise RuntimeError(f"unknown forecast label: {context!r}")
        origin, pass_, k, month = map(int, found.groups())
        key = (origin, pass_ * self.per_pass + k)
        if month == 1:
            if self.open is not None:
                raise RuntimeError(f"{self.now} ended before month {self.months}")
            shape = (self.months, len(TYPES), len(self.h))
            self.now = key
            self.open = {
                n: np.full(shape, np.nan, np.float16)
                for n in ("logit_gate", "log_mu", "log_theta")
            }
        if key != self.now:
            raise RuntimeError(f"month {month} of {key} arrived inside {self.now}")
        reg = reg[0][:, self.h, self.w].astype(np.float64)
        g = gate[0][: len(TYPES), self.h, self.w].astype(np.float64)
        if reg.shape[0] != 2 * len(TYPES):
            raise RuntimeError(f"expected 2 parameters per type, got {reg.shape[0]} channels")
        with np.errstate(divide="ignore"):  # exactly 0 or 1 is kept as an infinity
            self.open["logit_gate"][month - 1] = np.log(g) - np.log1p(-g)
            self.open["log_mu"][month - 1] = np.log(reg[0::2])
            self.open["log_theta"][month - 1] = np.log(reg[1::2])
        if month == self.months:
            for name, a in self.open.items():
                if np.isnan(a).any():
                    raise RuntimeError(f"{key}: {name} is incomplete")
            self.out.mkdir(parents=True, exist_ok=True)
            part = self.out / f"origin{key[0]}_t{key[1]}.part.npz"
            np.savez_compressed(part, **self.open)
            part.rename(self.out / f"origin{key[0]}_t{key[1]}.npz")
            self.open = None


def check(record, draws, threshold=0.2):
    """Every non-zero draw must stand where that trajectory's gate is at or above the threshold,
    and no cell may be shifted: with the gate of a neighbouring cell this fails at once."""
    cells = np.load(Path(record) / "cells.npz")["priogrid_id"]
    origins = sorted(
        {
            int(re.search(r"origin(\d+)_t", f).group(1))
            for f in glob.glob(f"{record}/origin*_t*.npz")
        }
    )
    folders = sorted(Path(draws).glob("origin_*"), key=lambda p: int(p.name.split("_")[1]))
    if len(origins) != len(folders) or not origins:
        raise SystemExit(f"{len(origins)} recorded origins, {len(folders)} forecast origins")
    for origin, folder in zip(origins, folders):
        for v, target in enumerate(TYPES):
            ids = np.load(folder / target / "identifiers.npz")
            y = np.load(folder / target / "y_pred.npy", mmap_mode="r")
            months, t = np.unique(ids["time"], return_inverse=True)
            c = np.searchsorted(cells, ids["unit"])
            if not np.array_equal(cells[c], ids["unit"]):
                raise SystemExit(f"{folder}: forecast cells missing from the record")
            for k in range(y.shape[1]):
                gate = np.load(Path(record) / f"origin{origin}_t{k}.npz")["logit_gate"][:, v]
                fired = np.asarray(y[:, k]) > 0
                logit = gate[t, c][fired].astype(np.float64)
                below = int((logit < np.log(threshold / (1 - threshold)) - 0.01).sum())
                if below or not fired.any():
                    raise SystemExit(
                        f"FAIL origin {origin} {target} draw {k}: {below} of {fired.sum()}"
                    )
        print(f"origin {origin}: record and draws agree", flush=True)
    print(f"CHECK PASSED: {len(origins)} origins, {len(months)} months, {y.shape[1]} draws")


def install(out, parquet):
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    ids, h, w = land_cells(parquet)
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "cells.npz", priogrid_id=ids, h=h, w=w)
    original, state = HydraNetInference._draw_month, {}

    def draw_month(self, reg, prob, generator, *, context):
        if "recorder" not in state:
            state["recorder"] = Recorder(
                out, h, w, int(self.config["time_steps"]), self._trajectories_per_pass
            )
        state["recorder"].add(context, reg.detach().cpu().numpy(), prob.detach().cpu().numpy())
        return original(self, reg, prob, generator, context=context)

    HydraNetInference._draw_month = draw_month


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        check(sys.argv[2], sys.argv[3])
    else:
        run_type = sys.argv[sys.argv.index("-r") + 1]
        install(os.environ["RECORD_OUT"], f"data/raw/{run_type}_datafactory_df.parquet")
        sys.argv = ["main.py", *sys.argv[1:]]
        runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
