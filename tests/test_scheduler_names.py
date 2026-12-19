"""Story #785 (epic #780, issue #729): the scheduler's name is checked, and the real rate is said.

`choose_scheduler` knew two names and treated every other string as "no scheduler". So a misspelt
`WarmupDecay` trained at the constant `learning_rate` without a word, and `plateau` built a
scheduler that crashes at the end of the first lesson (its `step()` needs a value this code never
passes). Now `WarmupDecay` and `none` are the only names, in the config and in the factory.

The second half is about telling the truth. Under `WarmupDecay` the rate of the network's weights
does not come from `learning_rate` at all: it is `d**-0.5 * min(k**-0.5, k * warmup_steps**-1.5)`
in lesson k, with `d = window_dim**2 * input_channels`. `learning_rate` then sets only the rate of
the loss balancer's own parameters, when those are trained. Decided by the owner on 2026-12-18:
the rate stays as it is, and the config and the log say what it is.

🟥 Red by the ADR-005 taxonomy.
"""

from __future__ import annotations

import logging
import re

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.train.training_engine import make, training_loop  # noqa: E402
from views_hydranet.utils.config_initializer import HydraNetConfig  # noqa: E402

from .train.conftest import loop_config, loop_handler  # noqa: E402

CPU = torch.device("cpu")
REFUSED = ["plateau", "warmupdecay", "Warmup_Decay", "cosine", "None", "NONE", "", " none"]
#: What all 37 model configs of views-models set (read 2026-12-19).
IN_USE = {"window_dim": 32, "input_channels": 3, "warmup_steps": 100}


def expected_rate(
    lesson: int, *, window_dim: int, input_channels: int, warmup_steps: int
) -> float:
    d = window_dim * window_dim * input_channels
    return d**-0.5 * min(lesson**-0.5, lesson * warmup_steps**-1.5)


# --- The names ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name", REFUSED)
def test_the_config_refuses_an_unknown_scheduler_name(valid_config_dict, name):
    with pytest.raises(ValueError, match="scheduler") as err:
        HydraNetConfig(**dict(valid_config_dict, scheduler=name))
    assert "WarmupDecay" in str(err.value) and "'none'" in str(err.value)


@pytest.mark.parametrize("name", ["WarmupDecay", "none"])
def test_the_config_accepts_the_two_names(valid_config_dict, name):
    assert HydraNetConfig(**dict(valid_config_dict, scheduler=name)).scheduler == name


@pytest.mark.parametrize("name", REFUSED)
def test_the_factory_refuses_an_unknown_name_from_a_plain_dict(name, caplog):
    """A pod driver and many tests hand `make()` a plain dict, which no config check has seen."""
    cfg = loop_config(scheduler=name)
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError, match="scheduler"):
        make(cfg, CPU)
    assert any("scheduler" in r.message for r in caplog.records if r.levelname == "ERROR")


def test_the_name_none_gives_no_scheduler_and_the_configured_rate():
    cfg = loop_config(scheduler="none", learning_rate=3e-4)
    _, _, optimizer, scheduler = make(cfg, CPU)
    assert scheduler is None
    assert all(g["lr"] == 3e-4 for g in optimizer.param_groups)


# --- The rate ----------------------------------------------------------------------------------


def _rates(cfg: dict, lessons: int) -> list[list[float]]:
    """The rate of every parameter group during each lesson, stepping as `training_loop` does."""
    _, _, optimizer, scheduler = make(cfg, CPU)
    out = []
    for _ in range(lessons):
        out.append([g["lr"] for g in optimizer.param_groups])
        optimizer.step()
        scheduler.step()
    return out


def test_the_rate_of_the_configs_in_use_is_what_it_was():
    """Lessons 1, 100 and 300 of the settings every model config uses. Numbers written out, so a
    change of the formula is seen here and not only against itself."""
    cfg = loop_config(scheduler="WarmupDecay", freeze_multitask_balancer=True, **IN_USE)
    rates = _rates(cfg, 300)
    assert all(len(r) == 1 for r in rates)
    assert rates[0][0] == pytest.approx(1.8042195912175806e-05, rel=1e-12)
    assert rates[99][0] == pytest.approx(1.8042195912175805e-03, rel=1e-12)
    assert rates[299][0] == pytest.approx(1.0416666666666667e-03, rel=1e-12)
    assert max(r[0] for r in rates) == rates[99][0], "the peak is not at lesson 100"
    for lesson in (1, 50, 100, 101, 300):
        assert rates[lesson - 1][0] == pytest.approx(expected_rate(lesson, **IN_USE), rel=1e-12)


def test_under_warmup_decay_learning_rate_sets_only_the_balancers_rate():
    """The statement the field text makes, checked: two values of `learning_rate` give the same
    rate for the network's weights, and each gives its own value to the balancer's parameters."""
    by_setting = {
        lr: _rates(loop_config(scheduler="WarmupDecay", learning_rate=lr, **IN_USE), 5)
        for lr in (1e-3, 7e-2)
    }
    for lr, rates in by_setting.items():
        assert all(len(r) == 2 for r in rates), "expected the weights' group and the balancer's"
        assert [r[1] for r in rates] == [lr] * 5
    assert [r[0] for r in by_setting[1e-3]] == [r[0] for r in by_setting[7e-2]]


def test_the_scheduler_gives_one_rate_per_parameter_group():
    """torch 2.16 pairs the scheduler's rates with the optimizer's groups strictly and raises when
    one is missing; torch 2.6 silently skipped the group. `make()` adds the balancer's group after
    the scheduler is built, so the scheduler has to account for it by itself. Found by the
    automatic checks of #785, which run a newer torch than the development machine."""
    cfg = loop_config(scheduler="WarmupDecay", learning_rate=7e-2, **IN_USE)
    _, _, optimizer, scheduler = make(cfg, CPU)
    assert len(optimizer.param_groups) == 2
    for _ in range(3):
        rates = scheduler.get_lr()
        assert len(rates) == len(optimizer.param_groups)
        assert rates[1] == 7e-2
        optimizer.step()
        scheduler.step()


def test_the_field_text_says_what_sets_the_rate():
    fields = HydraNetConfig.model_fields
    scheduler, rate = fields["scheduler"].description, fields["learning_rate"].description
    assert scheduler and "WarmupDecay" in scheduler and "none" in scheduler
    assert "window_dim" in scheduler and "warmup_steps" in scheduler
    assert rate and "WarmupDecay" in rate and "balancer" in rate


# --- The log -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["WarmupDecay", "none"])
def test_the_training_log_states_the_real_rate_once_per_lesson(name, caplog):
    cfg = loop_config(scheduler=name, total_lessons=3, warmup_steps=2, learning_rate=4e-4)
    model, criterion, optimizer, scheduler = make(cfg, CPU)
    with caplog.at_level(logging.INFO):
        training_loop(cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), CPU)
    lines = [
        r.message for r in caplog.records if "learning rate of the network's weights" in r.message
    ]
    assert len(lines) == 3, f"expected one line per lesson, found {len(lines)}"
    for lesson, line in enumerate(lines, start=1):
        assert f"Lesson {lesson}/3" in line
        said = float(re.search(r"weights: ([0-9.e+-]+)", line).group(1))
        want = (
            expected_rate(
                lesson,
                window_dim=cfg["window_dim"],
                input_channels=cfg["input_channels"],
                warmup_steps=2,
            )
            if name == "WarmupDecay"
            else 4e-4
        )
        assert said == pytest.approx(want, rel=1e-5), line
        by = "WarmupDecayLearningRateScheduler" if name == "WarmupDecay" else "learning_rate"
        assert f"(set by {by})" in line, line


def test_a_pass_that_updates_no_weight_states_no_rate(tmp_path, caplog):
    """A `bn_recal_from` pass runs the lessons forward only. A line that gives "the learning rate
    of the network's weights" would read as if training happened (found by the audit of #785)."""
    cfg = loop_config(scheduler="none", total_lessons=2)
    model, criterion, optimizer, scheduler = make(cfg, CPU)
    saved = tmp_path / "weights.pt"
    torch.save(model.state_dict(), saved)
    cfg = {**cfg, "bn_recal_from": str(saved)}
    model, criterion, optimizer, scheduler = make(cfg, CPU)
    with caplog.at_level(logging.INFO):
        training_loop(cfg, model, criterion, optimizer, scheduler, loop_handler(cfg), CPU)
    assert not [r for r in caplog.records if "learning rate of the network's weights" in r.message]
