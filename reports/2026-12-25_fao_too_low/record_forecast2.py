"""Run a model's own evaluation or forecast and also save what the network said, for every draw.

As `../2026-12-24_scaling_runs/record_forecast.py`, extended to the mixture body and to `soft_gate` models.
Nothing in the package or in the forecast changes: the script reads the inputs of
`HydraNetInference._draw_month` (views-hydranet 0.3.1) and calls it as it was.

    cd <views-models>/models/<model>        # trained model in artifacts/, data downloaded
    RECORD_OUT=/workspace/record WANDB_MODE=offline <venv>/bin/python \
        <path>/record_forecast2.py -r validation -e -sa
    <venv>/bin/python <path>/record_forecast2.py --check /workspace/record <draws folder>

Files: `cells.npz` (priogrid_id, row and column in the grid), `model.json` (the body, the rule that combines
gate and body, its threshold, the gate loss's weight on events: read from the running model, not typed), and
`origin<o>_t<k>.npz`, one per trajectory, with [month, type, cell] float16 arrays:
  nb          logit_gate, log_mu, log_theta
  mixture_nb  logit_gate, logit_w, log_mu1, log_theta1, log_mu2, log_theta2
`--check` must pass before the pod is shut down. `<draws folder>` holds `origin_*/lr_*_best/` and
`origin_*/by_*_best/`, each with identifiers.npz and y_pred.npy.
"""

import glob
import json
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
    "nb": (("log_mu", False), ("log_theta", False)),
    "mixture_nb": (
        ("logit_w", True),
        ("log_mu1", False),
        ("log_theta1", False),
        ("log_mu2", False),
        ("log_theta2", False),
    ),
}
RULES = ("soft_gate", "threshold_gate")
# a family whose activated parameters are another family's: recorded and checked as that one (#860)
SAME_PARAMETERS = {"exp_nb": "nb"}


def land_cells(parquet):
    """priogrid_id, grid row and grid column of every cell in the run's own downloaded data."""
    import pandas as pd

    df = pd.read_parquet(parquet, columns=["row", "col"]).reset_index()
    df = df.drop_duplicates("priogrid_id").sort_values("priogrid_id")
    row, col = df["row"].to_numpy().astype(int), df["col"].to_numpy().astype(int)
    return df["priogrid_id"].to_numpy(), GRID_H - row, col - 1  # row 1 is the southernmost


class Recorder:
    def __init__(self, out, h, w, months, trajectories_per_pass, model: dict):
        """`model`: body, composition, gate_threshold and whatever else should be kept with the record."""
        if model.get("body") not in BODIES:
            raise RuntimeError(
                f"body {model.get('body')!r}: only {sorted(BODIES)} can be recorded"
            )
        if model.get("composition") not in RULES:
            raise RuntimeError(
                f"composition {model.get('composition')!r}: only {RULES} can be recorded"
            )
        if (model["composition"] == "threshold_gate") != (model.get("gate_threshold") is not None):
            raise RuntimeError("a threshold goes with threshold_gate, and only with it")
        self.out, self.h, self.w = Path(out), h, w
        self.months, self.per_pass = months, trajectories_per_pass
        self.parts = BODIES[model["body"]]
        self.now, self.open = None, None
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "model.json").write_text(json.dumps(model, indent=1))

    def add(self, context, reg, gate):
        """`reg` [1, parameters * types, H, W], the parameters of one type after the other;
        `gate` [1, >= types, H, W], gate j belongs to type j."""
        found = WHERE.match(context)
        if found is None:
            raise RuntimeError(f"unknown forecast label: {context!r}")
        origin, pass_, k, month = map(int, found.groups())
        key = (origin, pass_ * self.per_pass + k)
        per_type = len(self.parts)
        if reg.shape[1] != per_type * len(TYPES):
            raise RuntimeError(
                f"{reg.shape[1]} body channels, expected {per_type} for each of {len(TYPES)} types"
            )
        if month == 1:
            if self.open is not None:
                raise RuntimeError(f"{self.now} ended before month {self.months}")
            shape = (self.months, len(TYPES), len(self.h))
            self.now = key
            self.open = {
                n: np.full(shape, np.nan, np.float16)
                for n in ("logit_gate", *(p for p, _ in self.parts))
            }
        if key != self.now:
            raise RuntimeError(f"month {month} of {key} arrived inside {self.now}")
        reg = reg[0][:, self.h, self.w].astype(np.float64)
        g = gate[0][: len(TYPES), self.h, self.w].astype(np.float64)
        with np.errstate(divide="ignore"):  # exactly 0 or 1 is kept as an infinity
            self.open["logit_gate"][month - 1] = np.log(g) - np.log1p(-g)
            for j, (part, share) in enumerate(self.parts):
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
        floor = np.log(1e-6)  # the package raises both to this before it draws (nb_core._clamp)
        theta = np.exp(np.maximum(log_theta.astype(np.float64), floor))
        return -np.expm1(
            -theta * np.log1p(np.exp(np.maximum(log_mu.astype(np.float64), floor)) / theta)
        )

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
        return NB.as_drawn(part("log_mu"), part("log_theta"))
    return Mixture(
        part("logit_w"),
        NB.as_drawn(part("log_mu1"), part("log_theta1")),
        NB.as_drawn(part("log_mu2"), part("log_theta2")),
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


def same_gate(saved_logit, delivered):
    """Number of places where the recorded gate is not the gate the forecast itself wrote out.

    The record keeps the log-odds in float16, so they agree to about one part in a thousand."""
    with np.errstate(divide="ignore"):
        want = np.log(delivered) - np.log1p(-delivered)
    far = np.abs(saved_logit - want) > 0.02 + 0.002 * np.abs(want)
    return int(
        (far & np.isfinite(want)).sum() + (~np.isfinite(want) & (np.abs(saved_logit) < 12)).sum()
    )


def check(record, draws, rule=None):
    """The record must belong to the draws, trajectory by trajectory, type by type and cell by cell.

    1. The recorded gate equals the gate the forecast wrote out itself (`by_*`), everywhere.
    2. A cell has deaths with chance gate * P(body > 0) under soft_gate, and P(body > 0) where the gate is at or
       above the threshold under threshold_gate. The number of cells with deaths must be within 6 standard
       deviations of what the record expects, and the record must explain the cells with deaths better than the
       same record moved by one cell or by one month.
    3. The sizes of the non-zero draws must follow the recorded body (`sizes_fit`).
    4. Under threshold_gate: no non-zero draw below the threshold.
    `rule` is only for a record without model.json: `soft_gate` or `threshold_gate:<threshold>`."""
    record = Path(record)
    if (record / "model.json").exists():
        model = json.loads((record / "model.json").read_text())
        body, kind, limit = model["body"], model["composition"], model.get("gate_threshold")
        if rule is not None:
            raise SystemExit("this record names its own rule; do not give one")
    else:
        kind, _, value = (rule or "").partition(":")
        named = record / "body.txt"
        body = named.read_text().strip() if named.exists() else "nb"
        limit = float(value) if value else None
    if (
        kind not in RULES
        or (kind == "threshold_gate") != (limit is not None)
        or body not in BODIES
    ):
        raise SystemExit(f"unknown body or rule: {body!r}, {kind!r}, threshold {limit!r}")
    if limit is not None and not 0 < limit < 1:
        raise SystemExit(f"threshold {limit!r} is not between 0 and 1")
    cells = np.load(record / "cells.npz")["priogrid_id"]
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
            by = folder / target.replace("lr_", "by_")
            own = np.load(by / "y_pred.npy", mmap_mode="r")
            other = np.load(by / "identifiers.npz")
            if not (
                np.array_equal(other["time"], ids["time"])
                and np.array_equal(other["unit"], ids["unit"])
            ):
                raise SystemExit(
                    f"{folder}: {target} and its gate output are not in the same order"
                )
            months, t = np.unique(ids["time"], return_inverse=True)
            if not np.isin(ids["unit"], cells).all():
                raise SystemExit(f"{folder}: forecast cells missing from the record")
            c = np.searchsorted(cells, ids["unit"])
            if len(list(record.glob(f"origin{origin}_t*.npz"))) != y.shape[1]:
                raise SystemExit(
                    f"origin {origin}: the record and the forecast differ in the number of draws"
                )
            for k in range(y.shape[1]):
                with np.load(record / f"origin{origin}_t{k}.npz") as f:
                    saved = {n: f[n] for n in f.files}
                where = f"origin {origin} {target} draw {k}"
                if saved["logit_gate"].shape[0] != len(months):
                    raise SystemExit(
                        f"FAIL {where}: {saved['logit_gate'].shape[0]} recorded months, {len(months)} forecast"
                    )
                gate = saved["logit_gate"][:, v].astype(np.float64)
                wrong = same_gate(gate[t, c], np.asarray(own[:, k], np.float64))
                if wrong:
                    raise SystemExit(
                        f"FAIL {where}: the recorded gate differs from the forecast's own in {wrong} places"
                    )
                fired = np.zeros((len(months), len(cells)), bool)
                fired[t, c] = np.asarray(y[:, k]) > 0
                if not fired.any():
                    raise SystemExit(f"FAIL {where}: no cell with deaths")
                above = chance_of_a_draw_above_zero(saved, body, v)
                near = 0
                if kind == "threshold_gate":
                    cut = np.log(limit / (1 - limit))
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
    said = kind if limit is None else f"{kind} {limit}"
    print(
        f"CHECK PASSED: {body}, {said}, {len(origins)} origins, {len(months)} months, {y.shape[1]} draws"
    )


def model_of(inference) -> dict:
    """What the running model is, read from the object that draws the forecast (views-hydranet 0.3.1)."""
    config, family = inference.config, inference._emit_distribution
    return {
        "body": SAME_PARAMETERS.get(family, family),
        "family": family,
        "trained_body": inference.output_distribution,
        "composition": inference._composition,
        "gate_threshold": config.get("gate_threshold"),
        "pos_weight": config.get("loss_class_pos_weight"),
        "trajectories_per_pass": inference._trajectories_per_pass,
        "months": int(config["time_steps"]),
        "name": config.get("name"),
    }


def install(out, parquet):
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    ids, h, w = land_cells(parquet)
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "cells.npz", priogrid_id=ids, h=h, w=w)
    original, state = HydraNetInference._draw_month, {}

    def draw_month(self, reg, prob, generator, *, context):
        if "recorder" not in state:
            model = model_of(self)
            state["recorder"] = Recorder(
                out, h, w, model["months"], model["trajectories_per_pass"], model
            )
        state["recorder"].add(context, reg.detach().cpu().numpy(), prob.detach().cpu().numpy())
        return original(self, reg, prob, generator, context=context)

    HydraNetInference._draw_month = draw_month


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        check(*sys.argv[2:5])  # record, draws, and a rule only for a record without model.json
    else:
        run_type = sys.argv[sys.argv.index("-r") + 1]
        install(os.environ["RECORD_OUT"], f"data/raw/{run_type}_datafactory_df.parquet")
        sys.argv = ["main.py", *sys.argv[1:]]
        runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
