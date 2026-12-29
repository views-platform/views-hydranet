"""Arm B' of the battery: forecast month 1 of a trained batch-normalised model whose saved averages
were computed again on other windows. No weight changes and nothing is trained.

    cd <views-models>/models/<model>        # as for ../reader/read_month1.py
    AVERAGES=late,map,first TRAIN_LAST=504 MONTH1_OUT=/workspace/averages \
        MONTH1_MONTHS=partition,432-492 WANDB_MODE=offline WANDB_SILENT=true \
        <venv>/bin/python <path>/recompute_averages.py -r validation -e -sa

HydraNet computes the saved averages of its batch normalisations after training, on 30 windows
drawn as in the first lessons, which are the busiest windows. `AVERAGES` names the variants:

  late   the package's own routine (`_recalibrate_bn`) with the lesson numbers of the last 30
         training windows instead of the first 30. Nothing else differs.
  map    the averages over the whole map as a forecast reads it: the history is read month by month
         in forecast mode; in each of the last 36 training months, and for each dropout pass of the
         forecast, every layer's average and spread over the whole grid are added, equal weights.
         As in the package's routine, a layer is normalised by the statistics of that month while
         they are being collected.
  first  the package's own routine unchanged, but with a sampler and dropout draws that start
         afresh (after training they had moved on). It shows how much the averages move by the
         draw of windows alone, so `late` can be told from that.

The script waits for the pipeline's first forecast as the reader does, cuts the data at the last
training month (`TRAIN_LAST`, a month id), computes the averages in memory, and lets the reader
save forecast month 1 into `<MONTH1_OUT>/<variant>/`, a normal reader folder. `averages.json` in it
says what was done; `averages.npz` holds the old and new numbers. The model's file is not touched,
and the script stops if a weight changed. The run ends as the reader's does (`ReadingDone`).
"""

import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reader"))
import read_month1 as reader  # noqa: E402

MAP_MONTHS = 36
VARIANTS = ("late", "map", "first")


class Shifted:
    """The training planner, `by` steps later."""

    def __init__(self, planner, by):
        self.planner, self.by = planner, by

    def get_lesson(self, step):
        return self.planner.get_lesson(step + self.by)

    def get_intensity_ratio(self, step):
        return self.planner.get_intensity_ratio(step + self.by)


def layers(model):
    kind = torch.nn.BatchNorm2d
    return {n: m for n, m in model.named_modules() if isinstance(m, kind)}


def averages(model):
    return {
        f"{n}.{what}": getattr(m, what).detach().cpu().clone()
        for n, m in layers(model).items()
        for what in ("running_mean", "running_var", "num_batches_tracked")
    }


def on_windows(inference, training, last):
    """The package's routine after training, on the first or the last windows of the training."""
    from views_hydranet.train import training_engine as engine
    from views_hydranet.utils.curriculum import CurriculumLearner
    from views_hydranet.utils.volume_sampler import VolumeSampler

    config, model = inference.config, inference.model
    n = config.get("bn_recal_windows") or config["windows_per_lesson"] * 10
    planner = CurriculumLearner(config, training)
    by = planner.total_steps - n if last else 0
    if by < 0:
        raise RuntimeError(f"the training had {planner.total_steps} windows, fewer than {n}")
    # `make` builds the losses as training does, and a second network that is not used
    _, criterion, optimizer, scheduler = engine.make(config, inference.device)
    context = engine.TrainingContext(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion_reg=criterion[0],
        criterion_class=criterion[1],
        multitaskloss_instance=criterion[2],
        config=config,
        device=inference.device,
    )
    model.set_locked_dropout(False)  # training draws a new mask at every step
    try:
        done = engine._recalibrate_bn(
            context, VolumeSampler(training, config), Shifted(planner, by), config
        )
    finally:
        model.eval()
        model.set_locked_dropout(True)  # as the forecast had it
    return done | {"lesson_steps": [by, by + n - 1]}


def on_map(inference, training):
    from views_hydranet.train.training_engine import _reset_bn_stats
    from views_hydranet.utils.random_streams import stream

    config, model = inference.config, inference.model
    x = training.to_pytorch(inference.device, include_identities=False).to(inference.device)
    names = [n for n in training.channel_map if n in training.feature_cols]
    wanted = list(config["features"]) + list(config.get("static_channels") or [])
    x = x[:, :, [names.index(n) for n in wanted]]
    months, passes = x.shape[1], config["n_posterior_samples"]
    first, norms = months - MAP_MONTHS, list(layers(model).values())
    if first < 0:
        raise RuntimeError(f"{months} training months, fewer than {MAP_MONTHS}")
    _reset_bn_stats(model)
    with torch.no_grad():
        for d in range(passes):
            model.reset_locked_dropout(
                stream(
                    inference._seed,
                    origin=months - 1,
                    pass_index=d,
                    trajectory=0,
                    month=0,
                    purpose="dropout",
                )
            )
            state = model.init_hTtime(hidden_channels=model.base, H=x.shape[-2], W=x.shape[-1])
            state = state.float().to(inference.device)
            for t in range(months):
                for m in norms:
                    m.train(t >= first)
                state = model(x[:, t], state).h_next
            for m in norms:
                m.eval()
    return {"status": "done", "map_months": MAP_MONTHS, "passes": passes}


def variants(inference, handler, names, train_last, wanted, out, partition, forecast):
    model, said = inference.model, inference.config.get("normalisation", "batch")
    if said != "batch" or not layers(model):
        raise SystemExit(f"normalisation is {said!r}: only a batch-normalised model has averages")
    held = [int(m) for m in handler.month_ids()]
    if train_last not in held:
        raise SystemExit(f"TRAIN_LAST={train_last} is not in the data ({held[0]} to {held[-1]})")
    training = handler.slice_time(0, held.index(train_last) + 1)
    before = {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}
    old = averages(model)
    for name in names:
        model.load_state_dict(before)
        if name == "map":
            done = on_map(inference, training)
        else:
            done = on_windows(inference, training, last=name == "late")
        new = averages(model)
        for n, t in model.state_dict().items():
            if n not in new and not torch.equal(t.cpu(), before[n]):
                raise RuntimeError(f"{name}: the weight {n} changed")
        if not all(torch.isfinite(t).all() for t in new.values()):
            raise RuntimeError(f"{name}: an average is not a number")
        if any(m.training for m in layers(model).values()):
            raise RuntimeError(f"{name}: a batch normalisation is still in training mode")
        reader.read(inference, handler, wanted, out / name, partition=partition, forecast=forecast)
        done |= {"variant": name, "train_last": train_last}
        (out / name / "averages.json").write_text(json.dumps(done, indent=1))
        np.savez(
            out / name / "averages.npz",
            **{f"old.{n}": t.numpy() for n, t in old.items()},
            **{f"new.{n}": t.numpy() for n, t in new.items()},
        )
        print(f"averages {name}: {done}", flush=True)
    model.load_state_dict(before)


def main(argv, environ):
    names = [n for n in environ.get("AVERAGES", "").split(",") if n]
    if not names or set(names) - set(VARIANTS) or len(set(names)) != len(names):
        raise SystemExit(f"AVERAGES: name some of {VARIANTS}, once each")
    if not environ.get("MONTH1_OUT") or not environ.get("TRAIN_LAST"):
        raise SystemExit("MONTH1_OUT and TRAIN_LAST must be set")
    if {"-t", "--train", "-s", "--sweep"} & set(argv) or not {"-e", "--evaluate"} & set(argv):
        raise SystemExit("give the arguments of an evaluation (-r <run type> -e -sa), no training")
    out, last = Path(environ["MONTH1_OUT"]), int(environ["TRAIN_LAST"])
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    wanted = reader.parse_months(environ.get("MONTH1_MONTHS", "partition"))

    def instead(inference, handler, wanted, out, partition=None, forecast=None):
        reader.read = own_read
        variants(inference, handler, names, last, wanted, out, partition, forecast)

    own_read, reader.read = reader.read, instead
    undo = reader.install(out, wanted)
    sys.argv = ["main.py", *argv]
    try:
        runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
    except reader.ReadingDone:
        for name in names:
            reader.check(out / name)
        return
    finally:
        undo()
        reader.read = own_read
    raise SystemExit("FAIL: the run ended without a forecast, so nothing was read")


if __name__ == "__main__":
    main(sys.argv[1:], os.environ)
