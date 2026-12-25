"""Run a model's own evaluation or forecast and also save what the network said, for every draw.

As `../2026-12-24_scaling_runs/record_forecast.py`, extended to the mixture body and to `soft_gate` models.
Nothing in the package or in the forecast changes: the script reads the inputs of
`HydraNetInference._draw_month` (views-hydranet 0.3.1) and calls it as it was.

    cd <views-models>/models/<model>        # trained model in artifacts/, data downloaded
    RECORD_OUT=/workspace/record WANDB_MODE=offline <venv>/bin/python \
        <path>/record_forecast2.py -r validation -e -sa
    <venv>/bin/python <path>/record_forecast2.py --check /workspace/record <draws folder> <rule>

`<rule>` is the model's `forecast_composition`: `soft_gate`, or `threshold_gate:<threshold>`.

Files: `cells.npz` (priogrid_id, row and column in the grid), `body.txt` (`nb` or `mixture_nb`), and
`origin<o>_t<k>.npz`, one per trajectory, with [month, type, cell] float16 arrays:
  nb          logit_gate, log_mu, log_theta
  mixture_nb  logit_gate, logit_w, log_mu1, log_theta1, log_mu2, log_theta2
`--check` must pass before the pod is shut down.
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
# channel order per type, as views_hydranet's families activate them; True = a share, kept as logit
BODIES = {
    2: ("nb", (("log_mu", False), ("log_theta", False))),
    5: (
        "mixture_nb",
        (
            ("logit_w", True),
            ("log_mu1", False),
            ("log_theta1", False),
            ("log_mu2", False),
            ("log_theta2", False),
        ),
    ),
}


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
        self.now, self.open, self.body = None, None, None

    def add(self, context, reg, gate):
        """`reg` [1, parameters * types, H, W], the parameters of one type after the other;
        `gate` [1, >= types, H, W]."""
        found = WHERE.match(context)
        if found is None:
            raise RuntimeError(f"unknown forecast label: {context!r}")
        origin, pass_, k, month = map(int, found.groups())
        key = (origin, pass_ * self.per_pass + k)
        per_type, rest = divmod(reg.shape[1], len(TYPES))
        if rest or per_type not in BODIES:
            raise RuntimeError(
                f"{reg.shape[1]} body channels for {len(TYPES)} types: unknown body"
            )
        name, parts = BODIES[per_type]
        if self.body not in (None, name):
            raise RuntimeError(f"the body changed from {self.body} to {name}")
        if self.body is None:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "body.txt").write_text(name + "\n")
            self.body = name
        if month == 1:
            if self.open is not None:
                raise RuntimeError(f"{self.now} ended before month {self.months}")
            shape = (self.months, len(TYPES), len(self.h))
            self.now = key
            self.open = {
                n: np.full(shape, np.nan, np.float16)
                for n in ("logit_gate", *(p for p, _ in parts))
            }
        if key != self.now:
            raise RuntimeError(f"month {month} of {key} arrived inside {self.now}")
        reg = reg[0][:, self.h, self.w].astype(np.float64)
        g = gate[0][: len(TYPES), self.h, self.w].astype(np.float64)
        with np.errstate(divide="ignore"):  # exactly 0 or 1 is kept as an infinity
            self.open["logit_gate"][month - 1] = np.log(g) - np.log1p(-g)
            for j, (part, share) in enumerate(parts):
                x = reg[j::per_type]
                self.open[part][month - 1] = np.log(x) - np.log1p(-x) if share else np.log(x)
        if month == self.months:
            for part, a in self.open.items():
                if np.isnan(a).any():
                    raise RuntimeError(f"{key}: {part} is incomplete")
            part = self.out / f"origin{key[0]}_t{key[1]}.part.npz"
            np.savez_compressed(part, **self.open)
            part.rename(self.out / f"origin{key[0]}_t{key[1]}.npz")
            self.open = None


def chance_of_a_draw_above_zero(saved, body, v):
    """P(body draw > 0) [month, cell] of one type, from one trajectory's saved parameters."""

    def positive(log_mu, log_theta):
        theta = np.exp(log_theta.astype(np.float64))
        return -np.expm1(-theta * np.log1p(np.exp(log_mu.astype(np.float64)) / theta))

    if body == "nb":
        return positive(saved["log_mu"][:, v], saved["log_theta"][:, v])
    w = 1 / (1 + np.exp(-saved["logit_w"][:, v].astype(np.float64)))
    return w * positive(saved["log_mu1"][:, v], saved["log_theta1"][:, v]) + (1 - w) * positive(
        saved["log_mu2"][:, v], saved["log_theta2"][:, v]
    )


def body_of(saved, body, v, at):
    """The recorded body of type v in the [month, cell] places `at`, as a bodies.NB or bodies.Mixture."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bodies import NB, Mixture

    def part(name):
        return saved[name][:, v][at].astype(np.float64)

    if body == "nb":
        return NB(part("log_mu"), part("log_theta"))
    return Mixture(
        part("logit_w"),
        NB(part("log_mu1"), part("log_theta1")),
        NB(part("log_mu2"), part("log_theta2")),
    )


def sizes_fit(saved, body, v, fired, y, t, c, rng):
    """Do the non-zero draws follow the recorded body given that it is above zero?

    Returns (p, lead). `p`: each draw's place in its own recorded distribution is even between 0 and 1 if
    they do; the p-value of a Kolmogorov-Smirnov test of that. `lead`: the log-likelihood of the sizes
    under the record with two of its parameters exchanged, minus that under the record as it is, for the
    exchange that does best. Parameters saved in the wrong order make `lead` large and positive."""
    from itertools import combinations

    from scipy.stats import kstest

    value = np.zeros(fired.shape)
    value[t, c] = y
    x = value[fired]

    def places(record):
        b = body_of(record, body, v, fired)
        return 1 - b.given(x), 1 - b.given(x + 1)  # P(size < x), P(size <= x), given deaths

    def likelihood(record):
        lower, upper = places(record)
        with np.errstate(divide="ignore", invalid="ignore"):
            total = np.log(upper - lower).sum()
        return total if np.isfinite(total) else -np.inf

    lower, upper = places(saved)
    names = [n for n in saved if n != "logit_gate"]
    others = [likelihood(saved | {a: saved[b], b: saved[a]}) for a, b in combinations(names, 2)]
    p = kstest(lower + rng.random(len(x)) * (upper - lower), "uniform").pvalue
    return p, max(others) - likelihood(saved)


def check(record, draws, rule):
    """The record must belong to the draws, trajectory by trajectory and cell by cell.

    A cell has deaths with chance gate * P(body > 0) under soft_gate, and P(body > 0) where the gate is at
    or above the threshold under threshold_gate. The number of cells with deaths must be within 6 standard
    deviations of what the record expects, and the record must explain the cells with deaths better than the
    same record moved by one cell or by one month. The sizes of the non-zero draws must follow the recorded
    body (`sizes_fit`). Under threshold_gate, also: no non-zero draw below the threshold."""
    kind, _, value = rule.partition(":")
    if kind not in ("soft_gate", "threshold_gate") or (kind == "threshold_gate") != bool(value):
        raise SystemExit(f"rule must be soft_gate or threshold_gate:<threshold>, got {rule!r}")
    record = Path(record)
    cells, body = (
        np.load(record / "cells.npz")["priogrid_id"],
        (record / "body.txt").read_text().strip(),
    )
    origins = sorted(
        {
            int(re.search(r"origin(\d+)_t", f).group(1))
            for f in glob.glob(f"{record}/origin*_t*.npz")
        }
    )
    folders = sorted(Path(draws).glob("origin_*"), key=lambda p: int(p.name.split("_")[1]))
    if len(origins) != len(folders) or not origins:
        raise SystemExit(f"{len(origins)} recorded origins, {len(folders)} forecast origins")
    rng = np.random.default_rng(0)
    for origin, folder in zip(origins, folders):
        for v, target in enumerate(TYPES):
            ids = np.load(folder / target / "identifiers.npz")
            y = np.load(folder / target / "y_pred.npy", mmap_mode="r")
            months, t = np.unique(ids["time"], return_inverse=True)
            c = np.searchsorted(cells, ids["unit"])
            if not np.array_equal(cells[c], ids["unit"]):
                raise SystemExit(f"{folder}: forecast cells missing from the record")
            for k in range(y.shape[1]):
                with np.load(record / f"origin{origin}_t{k}.npz") as f:
                    saved = {n: f[n] for n in f.files}
                fired = np.zeros((len(months), len(cells)), bool)
                fired[t, c] = np.asarray(y[:, k]) > 0
                where = f"origin {origin} {target} draw {k}"
                if not fired.any():
                    raise SystemExit(f"FAIL {where}: no cell with deaths")
                gate = saved["logit_gate"][:, v].astype(np.float64)
                above = chance_of_a_draw_above_zero(saved, body, v)
                near = 0
                if kind == "threshold_gate":
                    cut = np.log(float(value) / (1 - float(value)))
                    below = int((gate[fired] < cut - 0.01).sum())
                    if below:
                        raise SystemExit(
                            f"FAIL {where}: {below} of {fired.sum()} below the threshold"
                        )
                    r = (gate >= cut) * above
                    near = int(
                        (np.abs(gate - cut) <= 0.01).sum()
                    )  # float16 may put these on the wrong side
                else:
                    r = above / (1 + np.exp(-gate))
                spread = np.sqrt((r * (1 - r)).sum())
                if abs(fired.sum() - r.sum()) > 6 * spread + 1 + near:
                    raise SystemExit(
                        f"FAIL {where}: {fired.sum()} cells with deaths, record expects {r.sum():.0f}"
                    )

                def fit(q):
                    q = np.clip(q, 1e-12, 1 - 1e-12)
                    return np.log(q[fired]).sum() + np.log1p(-q[~fired]).sum()

                if not fit(r) > max(fit(np.roll(r, 1, axis=1)), fit(np.roll(r, 1, axis=0))):
                    raise SystemExit(f"FAIL {where}: a moved record explains the draws as well")
                p_value, lead = sizes_fit(saved, body, v, fired, np.asarray(y[:, k]), t, c, rng)
                if p_value < 1e-6 or lead > 10:
                    raise SystemExit(
                        f"FAIL {where}: the sizes do not follow the recorded body "
                        f"(p = {p_value:.1e}; exchanged parameters lead by {lead:.0f})"
                    )
        print(f"origin {origin}: record and draws agree", flush=True)
    print(
        f"CHECK PASSED: {body}, {rule}, {len(origins)} origins, {len(months)} months, {y.shape[1]} draws"
    )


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
        check(*sys.argv[2:5])
    else:
        run_type = sys.argv[sys.argv.index("-r") + 1]
        install(os.environ["RECORD_OUT"], f"data/raw/{run_type}_datafactory_df.parquet")
        sys.argv = ["main.py", *sys.argv[1:]]
        runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
