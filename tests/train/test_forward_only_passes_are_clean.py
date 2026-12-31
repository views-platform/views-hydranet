"""A pass that measures the network must see clean data: no training-only augmentation (C-328).

Passes that train nothing (the dry lessons, the fixed-window check, the measuring of the
normalisation, ADR-084) run the same `train()` as training does, with
`training_augmentation=False`. These tests hold what that flag means inside `train()`; that the
measuring of the normalisation passes it is held in `test_fixed_normalisation.py`.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import views_hydranet.train.training_engine as te  # noqa: E402
from views_hydranet.train.training_engine import make, train, training_loop  # noqa: E402

from .conftest import loop_config, loop_handler  # noqa: E402


def test_the_flag_defaults_to_augmenting():
    """`training_augmentation` must default **True** — the value that leaves training alone.

    Every call site in the repo passes it explicitly, so this default is only reached by a
    caller added later. That is exactly the caller C-328 is about: *adding a path through the
    training input transform without asking what it does*. Defaulting False would silently
    disable both augmentations for any such caller, and no other test in the suite would fail
    — a mutation that survived the audit until this test existed.
    """
    import inspect

    default = inspect.signature(train).parameters["training_augmentation"].default
    assert default is True, f"training_augmentation defaults to {default!r}, not True"


def test_train_itself_zeroes_epsilon_when_augmentation_is_off(monkeypatch):
    """`training_augmentation=False` must mean what it says INSIDE `train()`.

    A comment saying the flag "gates EVERY
    training-only augmentation" was, for scheduled sampling, true only of that one call site: hand
    `train()` a live epsilon with the flag off and `_process_sequence` received it unchanged
    (C-303 shape, found by `/code-review max` on #372). Now it is gated where it is consumed.
    """
    received: list[float] = []
    real_ps = te._process_sequence

    def _rec_ps(*a, **kw):
        received.append(float(kw.get("ss_epsilon", 0.0)))
        return real_ps(*a, **kw)

    monkeypatch.setattr(te, "_process_sequence", _rec_ps)

    device = torch.device("cpu")
    cfg = loop_config(random_flips=True)
    model, criterion, optimizer, scheduler = make(cfg, device)
    criterion_reg, criterion_class, multitask = criterion  # the tuple `make` returns
    ctx = te.TrainingContext(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion_reg=criterion_reg,
        criterion_class=criterion_class,
        multitaskloss_instance=multitask,
        config=cfg,
        device=device,
        viz=None,
        forensics=None,
    )
    handler = loop_handler(cfg)
    sampler = te.VolumeSampler(handler, cfg)
    target, threshold = te.CurriculumLearner(cfg, handler).get_lesson(0)
    batch, _ = sampler.get_batch(target, threshold, batch_size=1)

    train(ctx, batch[0], None, stage_label="", training_augmentation=False, ss_epsilon=1.0)
    assert received == [0.0], (
        f"train(training_augmentation=False, ss_epsilon=1.0) passed {received} on to "
        "_process_sequence — the flag does not gate scheduled sampling inside train()"
    )

    # Anti-vacuity: with augmentation ON the epsilon must pass through. This fixture's features
    # are not SS-shaped (features != regression_targets, C-260), so the forward is stopped right
    # after the kwarg is observed rather than run.
    class _Observed(Exception):
        pass

    def _rec_then_stop(*a, **kw):
        received.append(float(kw.get("ss_epsilon", 0.0)))
        raise _Observed

    monkeypatch.setattr(te, "_process_sequence", _rec_then_stop)
    received.clear()
    with pytest.raises(_Observed):
        train(ctx, batch[0], None, stage_label="", training_augmentation=True, ss_epsilon=1.0)
    assert received == [1.0], "with augmentation ON the epsilon must reach _process_sequence"


def test_an_ordinary_lesson_still_aborts_on_a_non_finite_loss(monkeypatch):
    """An ordinary training lesson whose loss goes non-finite must abort.

    Honest scope: what fires first here is the per-window `isfinite(w_loss)` check, not
    `IntegrityGuardian.monitor` — replacing the monitor call with `if False:` leaves this test
    green (measured on #372). This pins "an ordinary lesson aborts", not "the monitor fires".
    """
    device = torch.device("cpu")
    cfg = loop_config(random_flips=False)
    model, criterion, optimizer, scheduler = make(cfg, device)

    real_train = te.train

    def _nan(ctx, *a, **kw):
        out = dict(real_train(ctx, *a, **kw))
        out["total"] = torch.tensor(float("nan"))
        return out

    monkeypatch.setattr(te, "train", _nan)

    with pytest.raises(RuntimeError):
        training_loop(cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), device)
