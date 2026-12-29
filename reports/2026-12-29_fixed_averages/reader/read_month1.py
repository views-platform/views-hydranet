"""Read forecast month 1 of a trained HydraNet model, for many start months, without the other 35.

Forecast month 1 is what the network says right after it has read the history: nothing has been
fed back yet. This script takes it from the package's own forecast code, with the package's own
dropout passes, and saves it per start month.

A start month is named by its LAST KNOWN MONTH (the package's "origin"): forecast month 1 is the
month after it. In file names and in `model.json` an origin is its place in the data, as in the
record of `record_forecast2.py`: month id minus the first month id of the data.

    cd <views-models>/models/<model>        # trained model in artifacts/, data downloaded
    MONTH1_OUT=/workspace/month1 MONTH1_MONTHS=partition,432-492 WANDB_MODE=offline \
        <venv>/bin/python <path>/read_month1.py -r validation -e -sa
    <venv>/bin/python <path>/read_month1.py --check /workspace/month1

`MONTH1_MONTHS` is a list with commas: `partition` (the start months the evaluation of this run
type has itself, 13 for a 36-month forecast in a 48-month test range), one month id (`504`), or a
range of month ids with both ends (`432-492`). Without it: `partition`. A month id is always the
last known month.

How it works. The arguments after the script name go to the model's own `main.py`, which starts
the pipeline's evaluation as always: it loads the model, the data and the largest training
values, runs every check it has, and builds the object that forecasts
(`HydraNetInference`, views-hydranet 0.3.1). The script waits for the first call of that
object's `generate_posterior_samples`. Then, for every start month asked for, it calls that same
function itself, with these three differences on the object, all put back afterwards:

  1. its config is a copy with `steps` = [1], so one month is forecast instead of 36. The
     function reads the number of months from `len(config["steps"])` and from nowhere else;
  2. its picture-maker is one that is switched off (it would draw one picture per start month,
     and it reads the months after the start month to do so);
  3. the body-mean dump is off (`dump_body_mean` would write one-month files that look like a
     run's).

The history is read once and not once per start month and pass (`HistoryOnce`, added 29 December
after the first pod runs, where reading it again took 53 seconds per start month). The numbers
are bit for bit those of the package's own reading: the tests compare them.

The dropout mask of each pass (named by seed, origin and pass, so the same as in a
full forecast from that origin) and the forward pass are the package's. For a distribution body
the script listens to `_draw_month`, as the recorder does, and calls it unchanged. The package
still makes its month-1 draws and checks them against its size limit (ADR-082): if it refuses a
draw of month 1, this script stops there and says so. Nothing is bounded.

When all start months are saved and checked the script ends the run by raising `ReadingDone`.
The pipeline's evaluation gets no forecast and saves none. It turns every `Exception` into a
failed evaluation (views-pipeline-core 3.7.0), and `ReadingDone` is not an `Exception`, so it
passes through and this script catches it. Whether the pipeline's evaluation would get through
a one-month forecast was not tried: it is never handed one. With WANDB_MODE=offline the pipeline
leaves one offline run folder, marked as stopped.

Cost. Every start month and every pass reads the history again from the first month of the data,
because a pass's dropout mask is named by its start month. The month-1 draw of every trajectory
is made as well. The script prints one line per start month, so the rate shows early.

Files, per model:
  cells.npz     priogrid_id, h, w (row and column in the grid), sorted by priogrid_id
  model.json    what the running model is, the seeds, the start months, the number of passes
  month1_origin<o>.npz   float32 arrays [pass, type, cell]:
      logit_gate              always: log(p) - log(1 - p) of the gate's probability p as the
                              forecast used it (float32), so p = 1 exactly is kept as +infinity
      log_mu, log_theta       a negative binomial body (`nll_softplus_nb`, `nll_exp_nb`);
                              a mean of exactly 0 is kept as -infinity
      z                       a point body (`mse_identity_point`, `mse_softplus_point`): the
                              model's output in its own space, the estimate of log(1 + deaths)
    A file is written under `<name>.part.npz` and renamed when it is complete.

What must be true on the pod:
  * the environment imports the views-hydranet the model was trained with (0.3.1 or the
    experiment branch on it). The script needs `HydraNetInference.generate_posterior_samples`,
    `_draw_month`, `_trajectories_per_pass`, `_emit_distribution`, `_composition`, and
    `InferenceOrchestrator.generate_prediction_frames[_streaming]`;
  * the working folder is the model's folder, with `main.py`, a trained model for the run type in
    `artifacts/` and the data in `data/raw/` (use `-sa`);
  * the arguments ask for an evaluation (`-e`) and not for training;
  * every month asked for is in the data the evaluation loads (first month to last test month);
  * `MONTH1_OUT` does not exist or is empty;
  * `regression_targets` and `classification_targets` name the same types in the same order.
`--check` must pass before the pod is shut down.
"""

import json
import os
import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

WHERE = re.compile(r"^forecast, origin (\d+), pass (\d+), trajectory (\d+), month (\d+)$")
NB_FAMILIES = ("nb", "exp_nb")  # their activated parameters are a mean and a shape, in that order
POINT_BODIES = ("mse_identity_point", "mse_softplus_point")  # one estimate of log(1 + deaths)
ARRAYS = {"nb": ("logit_gate", "log_mu", "log_theta"), "point": ("logit_gate", "z")}


class ReadingDone(BaseException):
    """Every start month is saved and checked. Not an `Exception`, so that the pipeline's
    evaluation does not report it as a failed evaluation and continue."""


def parse_months(text):
    """`partition,504,432-492` -> ["partition", 504, 432, ..., 492]."""
    wanted = []
    for item in (part.strip() for part in text.split(",")):
        if item == "partition":
            wanted.append(item)
        elif re.fullmatch(r"\d+", item):
            wanted.append(int(item))
        elif re.fullmatch(r"\d+-\d+", item):
            first, last = map(int, item.split("-"))
            if first > last:
                raise ValueError(f"the range {item!r} runs backwards")
            wanted.extend(range(first, last + 1))
        else:
            raise ValueError(f"{item!r} is not 'partition', a month id or a range like 432-492")
    return wanted


def cells_of(handler):
    """priogrid_id, grid row and grid column of every cell, read from the data the model reads.

    The data carries the cell's id in a channel of its own, 0 where the grid has no cell. A cell
    without rows in some month is 0 there, so every month is read."""
    if tuple(handler.axes) != ("T", "H", "W", "C"):
        raise RuntimeError(f"the data's axes are {handler.axes}, expected T, H, W, C")
    data = handler.data
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    ids = np.asarray(data[..., list(handler.channel_map).index(handler.id_col)])
    known = np.zeros(ids.shape[1:], ids.dtype)
    for month in ids:
        if ((month != 0) & (known != 0) & (month != known)).any():
            raise RuntimeError("a place in the grid holds two different cell ids")
        known = np.maximum(known, month)
    if not np.array_equal(known, np.rint(known)) or (known < 0).any():
        raise RuntimeError("a cell id is not a whole number from 1")
    h, w = np.nonzero(known)
    found = known[h, w].astype(np.int64)
    if len(found) == 0 or len(np.unique(found)) != len(found):
        raise RuntimeError(f"{len(found)} cells, {len(np.unique(found))} different ids")
    order = np.argsort(found)
    return found[order], h[order], w[order]


def kind_of(inference):
    """Which numbers this model gives for a month: "nb" or "point". Any other body is refused."""
    if inference._family is None:
        body = inference.config.get("body")
        if body not in POINT_BODIES:
            raise RuntimeError(f"body {body!r}: of the point bodies only {POINT_BODIES} are read")
        return "point"
    if inference._emit_distribution not in NB_FAMILIES:
        raise RuntimeError(
            f"the model draws from {inference._emit_distribution!r}: of the distributions only "
            f"{NB_FAMILIES} are read"
        )
    return "nb"


def types_of(config):
    """The violence types, from the regression targets. Gate j must belong to type j."""
    types = list(config["regression_targets"])
    gates = list(config["classification_targets"])
    if gates != ["by_" + name.removeprefix("lr_") for name in types]:
        raise RuntimeError(f"the gates {gates} are not those of the types {types}, in order")
    return types


def normalisation_of(inference):
    """What the network's normalisation layers are, from the running model."""
    built, stated = (
        getattr(inference.model, "normalisation", None),
        inference.config.get("normalisation"),
    )
    if built is not None and stated is not None and built != stated:
        raise RuntimeError(f"the model was built with {built!r}, the config says {stated!r}")
    return built if built is not None else stated


def model_of(inference, kind, months_held, origins, types, cells):
    """What is kept with the numbers. The first nine keys are the recorder's (`months` is the
    number of forecast months in a file, here 1)."""
    from importlib.metadata import PackageNotFoundError, version

    config, family = inference.config, inference._emit_distribution
    try:
        package = version("views-hydranet")
    except PackageNotFoundError:
        package = None
    trained = getattr(inference.model, "train_months", None)
    return {
        "body": kind,
        "family": family,
        "trained_body": inference.output_distribution,
        "composition": inference._composition,
        "gate_threshold": config.get("gate_threshold"),
        "pos_weight": config.get("loss_class_pos_weight"),
        "trajectories_per_pass": inference._trajectories_per_pass,
        "months": 1,
        "name": config.get("name"),
        "body_setting": config.get("body"),
        "normalisation": normalisation_of(inference),
        "torch_seed": config["torch_seed"],
        "np_seed": config.get("np_seed"),
        "passes": config["n_posterior_samples"],
        "origins": [int(o) for o in origins],
        "last_known_months": [int(months_held[o]) for o in origins],
        "first_month": int(months_held[0]),
        "last_month_of_the_data": int(months_held[-1]),
        "trained_months": None if trained is None else [int(m) for m in trained],
        "months_of_a_full_forecast": len(config["steps"]),
        "run_type": config.get("run_type"),
        "types": types,
        "arrays": list(ARRAYS[kind]),
        "cells": int(len(cells)),
        "views_hydranet": package,
    }


def one_start_month(inference, handler, origin, kind, n_types, h, w, forecast):
    """Forecast month 1 from `origin`, as arrays [pass, type, cell].

    `inference` must already forecast one month. `forecast` is the package's
    `generate_posterior_samples`."""
    passes, per_pass = inference.config["n_posterior_samples"], inference._trajectories_per_pass
    said, own_draw = {}, inference._draw_month

    def listen(reg, prob, generator, *, context):
        found = WHERE.match(context)
        if found is None:
            raise RuntimeError(f"unknown forecast label: {context!r}")
        at, pass_, k, month = map(int, found.groups())
        if at != origin or month != 1 or (k == 0) != (pass_ not in said):
            raise RuntimeError(f"unexpected draw while reading origin {origin}: {context!r}")
        now = (reg.detach().cpu().numpy().copy(), prob.detach().cpu().numpy().copy())
        if k == 0:
            said[pass_] = now
        elif not all(np.array_equal(a, b) for a, b in zip(said[pass_], now)):
            raise RuntimeError(f"{context!r}: month 1 differs between trajectories of one pass")
        return own_draw(reg, prob, generator, context=context)

    inference._draw_month = listen  # on this object only; the class is not touched
    try:
        values, gate = forecast(inference, handler, origin=origin)
    finally:
        del inference._draw_month
    if values.shape[0] != 1 or gate.shape[0] != 1:
        raise RuntimeError(f"{values.shape[0]} months were forecast, expected 1")
    if values.shape[-1] != passes * per_pass or gate.shape[-1] != passes * per_pass:
        raise RuntimeError(f"{values.shape[-1]} trajectories, expected {passes} x {per_pass}")

    # gate [1, H, W, gate, trajectory] -> [cell, type, pass, trajectory of the pass]
    p = gate[0][h, w][:, :n_types].reshape(len(h), n_types, passes, per_pass)
    if not (p == p[..., :1]).all():
        raise RuntimeError(f"origin {origin}: the gate of month 1 differs within a pass")
    p = p[..., 0].transpose(2, 1, 0).astype(np.float64)
    with np.errstate(divide="ignore"):  # exactly 0 or 1 is kept as an infinity
        out = {"logit_gate": np.log(p) - np.log1p(-p)}
        if kind == "point":
            if said:
                raise RuntimeError("a point body made a draw")
            out["z"] = values[0][h, w][:, :n_types].transpose(2, 1, 0)
        else:
            if sorted(said) != list(range(passes)):
                raise RuntimeError(f"origin {origin}: draws of passes {sorted(said)}")
            out["log_mu"] = np.empty(p.shape)
            out["log_theta"] = np.empty(p.shape)
            for pass_, (reg, prob) in said.items():
                if reg.shape[1] != 2 * n_types:
                    raise RuntimeError(f"{reg.shape[1]} body channels, expected 2 per type")
                if not np.array_equal(prob[0, :n_types][:, h, w], p[pass_].astype(np.float32)):
                    raise RuntimeError(
                        f"origin {origin}: the gate that was drawn with is not "
                        "the gate that was delivered"
                    )
                body = reg[0][:, h, w].astype(np.float64)  # mean, shape of one type, then the next
                out["log_mu"][pass_] = np.log(body[0::2])
                out["log_theta"][pass_] = np.log(body[1::2])
    out = {name: np.ascontiguousarray(a, dtype=np.float32) for name, a in out.items()}
    for name, a in out.items():
        if a.shape != (passes, n_types, len(h)) or np.isnan(a).any():
            raise RuntimeError(f"origin {origin}: {name} is incomplete ({a.shape})")
    return out


class HistoryOnce:
    """The history read once for all start months and passes, instead of once for each.

    The network's memory (`h_next`) is made by its LSTM layers from the month's input and the
    memory before it. They come first in the forward pass and hold no dropout and no
    normalisation, so the memory after month t is the same in every pass and for every start
    month after t. The package reads the history again each time; here the network reads it once,
    the memory before every wanted start month is kept, and the package's reading of the months
    before the start month is answered from there. The start month itself, which gives forecast
    month 1, goes through the network as always, with the pass's own dropout mask: a mask is
    drawn at the first forward of a pass from the pass's own stream, whichever month that is.

    While it is in place the model object has its own `forward` and `init_hTtime`; `undo` takes
    them away again."""

    def __init__(self, inference, handler, origins):
        model, self.model = inference.model, inference.model
        x = handler.to_pytorch(inference.device, include_identities=False).to(inference.device)
        names = [n for n in handler.channel_map if n in handler.feature_cols]
        used = list(inference.config.get("features", []))
        used += list(inference.config.get("static_channels") or [])
        self.x = x[:, :, [names.index(n) for n in used]]
        self.kept, self.origin, self.t = {}, None, None
        self.own_forward, self.own_start = model.forward, model.init_hTtime
        state = model.init_hTtime(
            hidden_channels=model.base, H=self.x.shape[-2], W=self.x.shape[-1]
        )
        state = state.float().to(inference.device)
        with torch.no_grad():
            for t in range(max(origins) + 1):
                if t in origins:
                    self.kept[t] = state.cpu()
                if t < max(origins):
                    state = model(self.x[:, t], state).h_next
        model.forward, model.init_hTtime = self.forward, self.start

    def start(self, *args, **kwargs):
        """The package begins to read the history."""
        self.t = 0
        return self.own_start(*args, **kwargs)

    def forward(self, x, h):
        if self.t is None or self.origin is None:
            raise RuntimeError("a forward pass that is not part of reading a start month")
        t, self.t = self.t, self.t + 1
        if not torch.equal(x, self.x[:, t]):
            raise RuntimeError(f"month {t} of the history is not the input that was read")
        if t == self.origin:
            return self.own_forward(x, h)
        if t > self.origin:
            raise RuntimeError("a month after the start month was read")
        # only the last of these is used: the memory before the start month
        state = self.kept[self.origin].to(h.device) if t == self.origin - 1 else h
        return SimpleNamespace(h_next=state)

    def undo(self):
        del self.model.forward, self.model.init_hTtime


def read(inference, handler, wanted, out, partition=None, forecast=None):
    """Save forecast month 1 for the start months `wanted` (see `parse_months`) into `out`.

    `partition`: the origins that "partition" stands for. `forecast`: the package's
    `generate_posterior_samples`, if the class's own has been replaced."""
    from views_hydranet.utils.visual_diagnostics import VisualDiagnostics

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} is not empty: every model gets a folder of its own")
    forecast = forecast or type(inference).generate_posterior_samples
    kind, types = kind_of(inference), types_of(inference.config)
    held = handler.month_ids()
    months = []
    for item in wanted:
        if item == "partition":
            if not partition:
                raise RuntimeError("'partition' was asked for, but the run has no start months")
            months.extend(int(held[o]) for o in partition)
        else:
            months.append(int(item))
    months = sorted(set(months))
    if not months:
        raise RuntimeError("no start months were asked for")
    outside = [m for m in months if not held[0] <= m <= held[-1]]
    if outside:
        raise RuntimeError(
            f"start months {outside} are not in the data ({int(held[0])} to {int(held[-1])})"
        )
    origins = [m - int(held[0]) for m in months]
    if [int(held[o]) for o in origins] != months:
        raise RuntimeError("the data's months are not one after the other")
    cells, h, w = cells_of(handler)

    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "cells.part.npz", priogrid_id=cells, h=h, w=w)
    (out / "cells.part.npz").rename(out / "cells.npz")
    model = model_of(inference, kind, held, origins, types, cells)
    (out / "model.part.json").write_text(json.dumps(model, indent=1))
    (out / "model.part.json").rename(out / "model.json")

    as_it_was = (inference.config, inference.viz, inference.body_mean_dump_dir)
    inference.config = {**inference.config, "steps": [1]}  # a copy: the run's config stays
    inference.viz = VisualDiagnostics({"diagnostic_visualizations": False})
    inference.body_mean_dump_dir = None
    history = HistoryOnce(inference, handler, set(origins))
    try:
        for origin, month in zip(origins, months):
            history.origin = origin
            arrays = one_start_month(inference, handler, origin, kind, len(types), h, w, forecast)
            part = out / f"month1_origin{origin}.part.npz"
            np.savez_compressed(part, origin=origin, last_known_month=month, **arrays)
            part.rename(out / f"month1_origin{origin}.npz")
            print(f"month 1 read: last known month {month} (origin {origin})", flush=True)
    finally:
        history.undo()
        inference.config, inference.viz, inference.body_mean_dump_dir = as_it_was
    check(out)


def check(out):
    """A finished folder must hold every start month, every pass and no missing value."""
    out = Path(out)
    for name in ("model.json", "cells.npz"):
        if not (out / name).exists():
            raise SystemExit(f"FAIL: {out / name} is missing")
    model = json.loads((out / "model.json").read_text())
    with np.load(out / "cells.npz") as f:
        cells = {name: f[name] for name in ("priogrid_id", "h", "w")}
    n = len(cells["priogrid_id"])
    if n != model["cells"] or n == 0 or (np.diff(cells["priogrid_id"]) <= 0).any():
        raise SystemExit(f"FAIL: cells.npz holds {n} cells, model.json says {model['cells']}")
    if len(cells["h"]) != n or len(cells["w"]) != n:
        raise SystemExit("FAIL: cells.npz has rows or columns for another number of cells")
    unfinished = sorted(p.name for p in out.glob("*.part.*"))
    if unfinished:
        raise SystemExit(f"FAIL: unfinished files: {unfinished}")
    origins, months = model["origins"], model["last_known_months"]
    if not origins or len(origins) != len(months) or len(set(origins)) != len(origins):
        raise SystemExit("FAIL: model.json does not list its start months once each")
    found = sorted(
        int(p.stem.removeprefix("month1_origin")) for p in out.glob("month1_origin*.npz")
    )
    if found != sorted(origins):
        missing, extra = sorted(set(origins) - set(found)), sorted(set(found) - set(origins))
        raise SystemExit(f"FAIL: start months missing: {missing}; not asked for: {extra}")
    shape = (model["passes"], len(model["types"]), n)
    wanted, infinite = set(model["arrays"]) | {"origin", "last_known_month"}, 0
    for origin, month in zip(origins, months):
        with np.load(out / f"month1_origin{origin}.npz") as f:
            if set(f.files) != wanted:
                raise SystemExit(f"FAIL origin {origin}: arrays {sorted(f.files)}")
            if int(f["origin"]) != origin or int(f["last_known_month"]) != month:
                raise SystemExit(f"FAIL origin {origin}: the file is of another start month")
            for name in model["arrays"]:
                a = f[name]
                if a.shape != shape or a.dtype != np.float32:
                    raise SystemExit(
                        f"FAIL origin {origin}: {name} is {a.shape} {a.dtype}, expected "
                        f"{shape} float32 (pass, type, cell)"
                    )
                if np.isnan(a).any():
                    raise SystemExit(
                        f"FAIL origin {origin}: {name} has {int(np.isnan(a).sum())} missing values"
                    )
                infinite += int(np.isinf(a).sum())
    if infinite:
        print(f"note: {infinite} values are infinite (a gate of exactly 0 or 1, or a mean of 0)")
    print(
        f"CHECK PASSED: {model['body_setting']}, {len(origins)} start months (last known months "
        f"{min(months)} to {max(months)}), {shape[0]} passes, {shape[1]} types, {n} cells"
    )


def install(out, wanted):
    """Take over at the first forecast of the run. Returns a function that undoes it."""
    from views_hydranet.utils.hydranet_inference import HydraNetInference
    from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator

    own_forecast, seen = HydraNetInference.generate_posterior_samples, {}
    loops = ("generate_prediction_frames", "generate_prediction_frames_streaming")
    own_loops = {name: getattr(InferenceOrchestrator, name) for name in loops}

    def listening(own):
        def run(self, handler, scaler, origins, all_targets, *args, **kwargs):
            seen["origins"] = [int(o) for o in origins]  # the run's own start months
            return own(self, handler, scaler, origins, all_targets, *args, **kwargs)

        return run

    def first_forecast(self, handler, origin=None, window_info=""):
        if not seen.get("origins") or origin != seen["origins"][0]:
            raise RuntimeError(
                f"the first forecast is from origin {origin!r}, the run's start months are "
                f"{seen.get('origins')}"
            )
        read(self, handler, wanted, out, partition=seen["origins"], forecast=own_forecast)
        raise ReadingDone(str(out))

    def undo():
        HydraNetInference.generate_posterior_samples = own_forecast
        for name, own in own_loops.items():
            setattr(InferenceOrchestrator, name, own)

    for name, own in own_loops.items():
        setattr(InferenceOrchestrator, name, listening(own))
    HydraNetInference.generate_posterior_samples = first_forecast
    return undo


def main(argv, environ):
    if argv[:1] == ["--check"]:
        if len(argv) != 2:
            raise SystemExit("usage: read_month1.py --check <folder>")
        return check(argv[1])
    if not environ.get("MONTH1_OUT"):
        raise SystemExit("MONTH1_OUT is not set: the folder the numbers go to")
    out, wanted = (
        Path(environ["MONTH1_OUT"]),
        parse_months(environ.get("MONTH1_MONTHS", "partition")),
    )
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: every model gets a folder of its own")
    refused = {"-t", "--train", "-s", "--sweep"} & set(argv)
    if refused or not {"-e", "--evaluate"} & set(argv):
        raise SystemExit("give the arguments of an evaluation (-r <run type> -e -sa), no training")
    install(out, wanted)
    sys.argv = ["main.py", *argv]
    try:
        runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
    except ReadingDone:
        return check(out)  # a second time, now from the files alone
    raise SystemExit("FAIL: the run ended without a forecast, so nothing was read")


if __name__ == "__main__":
    main(sys.argv[1:], os.environ)
