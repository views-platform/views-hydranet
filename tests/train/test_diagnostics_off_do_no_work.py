"""Story #781 (epic #780, issue #757): with diagnostics off, training does no diagnostic work.

Before this story every training window ran the whole sequence a second time in evaluation mode
(the midpoint biopsy) and recorded every step's outputs (the forensic recorder), and threw both
away. Cause: `if viz and stage_label:` is always true, because the diagnostics object is always
created and has no truth value of its own; its off switch is `viz.active`.

🟥 Red by the ADR-005 taxonomy. Each test has a twin with diagnostics ON, so it cannot pass by
the work never happening at all.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

import views_hydranet.train.training_engine as te  # noqa: E402
from views_hydranet.train.training_engine import make, training_loop  # noqa: E402
from views_hydranet.utils.training_forensics import TrainingForensics  # noqa: E402

from .conftest import loop_config, loop_handler  # noqa: E402

CPU = torch.device("cpu")


def _run(monkeypatch, *, diagnostics_on: bool):
    """One real `training_loop`. Returns (eval-mode forwards, recorder calls, trained weights)."""
    cfg = loop_config(time_steps=2, steps=[1, 2], diagnostic_visualizations=False)
    torch.manual_seed(cfg["torch_seed"])
    model, criterion, optimizer, scheduler = make(cfg, CPU)

    if diagnostics_on:
        # A diagnostics object that is on and writes no file.
        monkeypatch.setattr(te, "VisualDiagnostics", lambda *a, **k: MagicMock())

    counts = {"eval_forwards": 0, "records": 0}
    real_forward = type(model).forward
    real_record = TrainingForensics.record

    def counting_forward(self, *a, **k):
        # The midpoint biopsy is the only forward in evaluation mode: training and the measuring
        # of the normalisation both run with the model in training mode.
        if not self.training:
            counts["eval_forwards"] += 1
        return real_forward(self, *a, **k)

    def counting_record(self, *a, **k):
        counts["records"] += 1
        return real_record(self, *a, **k)

    monkeypatch.setattr(type(model), "forward", counting_forward)
    monkeypatch.setattr(TrainingForensics, "record", counting_record)
    training_loop(cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), CPU)
    weights = {name: p.detach().clone() for name, p in model.state_dict().items()}
    return counts["eval_forwards"], counts["records"], weights


def test_no_second_pass_when_diagnostics_are_off(monkeypatch):
    eval_forwards, _, _ = _run(monkeypatch, diagnostics_on=False)
    assert eval_forwards == 0, (
        f"{eval_forwards} forward passes ran in evaluation mode during training although "
        "diagnostic_visualizations is False: the midpoint biopsy still runs and is thrown away"
    )


def test_the_second_pass_runs_when_diagnostics_are_on(monkeypatch):
    eval_forwards, _, _ = _run(monkeypatch, diagnostics_on=True)
    assert eval_forwards > 0, "the midpoint biopsy never ran with diagnostics on"


def test_nothing_is_recorded_when_diagnostics_are_off(monkeypatch):
    _, records, _ = _run(monkeypatch, diagnostics_on=False)
    assert records == 0, (
        f"the forensic recorder was called {records} times although diagnostic_visualizations "
        "is False: its only reader is a plot that is not made"
    )


def test_the_recorder_runs_when_diagnostics_are_on(monkeypatch):
    _, records, _ = _run(monkeypatch, diagnostics_on=True)
    assert records > 0, "the forensic recorder never ran with diagnostics on"


def test_the_trained_model_is_the_same_with_and_without_the_diagnostics(monkeypatch):
    """The reason the work may be skipped: it never changed a weight.

    Two runs from the same seed, one with the biopsy and the recorder running and one without.
    Every tensor of the saved state must be equal, the normalisation's numbers included.
    """
    with monkeypatch.context() as m:
        _, _, with_diagnostics = _run(m, diagnostics_on=True)
    with monkeypatch.context() as m:
        _, _, without = _run(m, diagnostics_on=False)
    assert with_diagnostics.keys() == without.keys()
    different = [k for k in without if not torch.equal(with_diagnostics[k], without[k])]
    assert not different, f"these tensors differ between the two runs: {different[:5]}"


def test_an_empty_stage_label_means_forward_only_even_with_diagnostics_on():
    """The measuring of the normalisation calls `train()` with `stage_label=""` so that no biopsy
    runs. That must hold when diagnostics are on too."""
    from views_hydranet.train.training_engine import TrainingContext, train
    from views_hydranet.utils.volume_sampler import VolumeSampler

    cfg = loop_config(time_steps=2, steps=[1, 2])
    torch.manual_seed(cfg["torch_seed"])
    model, criterion, optimizer, scheduler = make(cfg, CPU)
    window = VolumeSampler(loop_handler(cfg), cfg).get_batch(
        cfg["regression_targets"][0], 1, batch_size=1
    )[0][0]
    ctx = TrainingContext(
        model, optimizer, scheduler, *criterion, cfg, CPU, viz=MagicMock(), forensics=None
    )

    eval_forwards = {"n": 0}
    real_forward = type(model).forward

    def counting_forward(self, *a, **k):
        if not self.training:
            eval_forwards["n"] += 1
        return real_forward(self, *a, **k)

    type(model).forward = counting_forward
    try:
        train(ctx, window, None, stage_label="")
        assert eval_forwards["n"] == 0, "a biopsy ran although stage_label is empty"
        train(ctx, window, None, stage_label="Stage 5: probe")
        assert eval_forwards["n"] > 0, "no biopsy ran with a stage label and diagnostics on"
    finally:
        type(model).forward = real_forward


# --- With diagnostics ON, everything downstream still happens --------------------------------
# Added after an independent audit planted 12 bugs in this change: three survived, all in "the
# diagnostics still work when they are on". One test per survivor.


def test_the_lesson_dossier_is_made_when_diagnostics_are_on(monkeypatch):
    """Survivor: the end-of-lesson block could be skipped entirely and nothing noticed."""
    cfg = loop_config(time_steps=2, steps=[1, 2], diagnostic_visualizations=False)
    torch.manual_seed(cfg["torch_seed"])
    model, criterion, optimizer, scheduler = make(cfg, CPU)
    viz = MagicMock()
    monkeypatch.setattr(te, "VisualDiagnostics", lambda *a, **k: viz)
    finalized = {"n": 0}
    real_finalize = TrainingForensics.finalize_lesson

    def counting_finalize(self):
        finalized["n"] += 1
        return real_finalize(self)

    monkeypatch.setattr(TrainingForensics, "finalize_lesson", counting_finalize)
    training_loop(cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), CPU)

    assert finalized["n"] == cfg["total_lessons"], (
        f"the recorder was finalized {finalized['n']} times in {cfg['total_lessons']} lessons"
    )
    assert viz.biopsy_feature_dossier.called, "no dossier plot was requested"


def _direct_context(viz):
    from views_hydranet.train.training_engine import TrainingContext
    from views_hydranet.utils.volume_sampler import VolumeSampler

    cfg = loop_config(time_steps=2, steps=[1, 2])
    torch.manual_seed(cfg["torch_seed"])
    model, criterion, optimizer, scheduler = make(cfg, CPU)
    window = VolumeSampler(loop_handler(cfg), cfg).get_batch(
        cfg["regression_targets"][0], 1, batch_size=1
    )[0][0]
    ctx = TrainingContext(
        model, optimizer, scheduler, *criterion, cfg, CPU, viz=viz, forensics=None
    )
    return ctx, window


def test_the_biopsy_plot_gets_its_month_labels(monkeypatch):
    """Survivor: the lookup of the time column could be skipped: a plot without months."""
    from views_hydranet.train.training_engine import train

    ctx, window = _direct_context(MagicMock())
    train(ctx, window, None, stage_label="Stage 5: probe")

    assert ctx.viz.biopsy_training_performance.called, "the biopsy plot was not requested"
    months = ctx.viz.biopsy_training_performance.call_args.kwargs["time_indices"]
    assert len(months) > 0, "the biopsy plot was requested without any month label"


def test_no_diagnostics_object_at_all_means_no_diagnostics(monkeypatch):
    """Survivor: `viz=None` is the default of the training context. With a stage label it must
    train normally and run no biopsy."""
    from views_hydranet.train.training_engine import train

    ctx, window = _direct_context(None)
    eval_forwards = {"n": 0}
    real_forward = type(ctx.model).forward

    def counting_forward(self, *a, **k):
        if not self.training:
            eval_forwards["n"] += 1
        return real_forward(self, *a, **k)

    monkeypatch.setattr(type(ctx.model), "forward", counting_forward)
    result = train(ctx, window, None, stage_label="Stage 5: probe")

    assert torch.isfinite(result["total"])
    assert eval_forwards["n"] == 0
