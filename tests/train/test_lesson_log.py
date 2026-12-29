"""What the trajectory file says about every lesson, per violence type (#863).

An experiment compares runs lesson by lesson and must be able to tell a run that did not train
from one that did. For that the file of `trajectory_log_path` gets, beside the body's loss per
target (`loss/body/<target>`) and the gradient's norm before clipping (`raw_grad_norm`), which it
had:

* `best_constant/body/<target>`: the loss the best single number for that window would have had,
  on the scale of `loss/body/<target>`. For a squared error that number is the target's average
  over the window's cells and months, and its loss is the target's variance there, times the
  number of months (the body's loss is summed over a window's months);
* `grad_clipped`: 1 if the gradient clipping changed the lesson's gradient, else 0.
"""

from __future__ import annotations

import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from views_hydranet.body.bodies import build_body  # noqa: E402
from views_hydranet.train import training_engine  # noqa: E402
from views_hydranet.utils.utils import choose_loss  # noqa: E402
from views_hydranet.utils.volume_handler import VolumeHandler  # noqa: E402

from .conftest import loop_config, loop_handler  # noqa: E402

CPU = torch.device("cpu")
TARGETS = ["lr_f1", "lr_f2", "lr_f3"]
BEST = [f"best_constant/body/{t}" for t in TARGETS]
LOSS = [f"loss/body/{t}" for t in TARGETS]
LESSONS, WINDOWS = 3, 2


def _varied_handler(cfg):
    """A grid wider than the window; about half of the cell-months empty, the rest all
    different, so every window has its own average and variance."""
    rng = np.random.default_rng(2)
    data = rng.random((5, 12, 12, 4)) * 3 * (rng.random((5, 12, 12, 4)) < 0.5)
    data[..., 0] = np.arange(101, 106).reshape(-1, 1, 1)
    return VolumeHandler(
        data=data,
        axes=("T", "H", "W", "C"),
        channel_map=["t", *TARGETS],
        time_col="t",
        id_col="i",
        spatial_cols=["y", "x"],
        identity_cols=["t", "i"],
        feature_cols=TARGETS,
        config=cfg,
    )


def _run(tmp_path, monkeypatch=None, handler=_varied_handler, **overrides):
    """A real tiny `training_loop` with the trajectory file on. Returns the rows as dicts and,
    when ``monkeypatch`` is given, the target part of every window that was trained on."""
    path = tmp_path / "trajectory.csv"
    cfg = loop_config(
        trajectory_log_path=str(path),
        total_lessons=LESSONS,
        windows_per_lesson=WINDOWS,
        output_channels=1,
        **overrides,
    )
    windows = []
    if monkeypatch is not None:
        real = training_engine._process_sequence

        def spy(train_tensor, model, h, criterion_reg, criterion_class, mtl, idx, *args, **kwargs):
            if torch.is_grad_enabled():  # the windows trained on, not a measuring pass
                windows.append(train_tensor[0, 1:, idx.reg].double().numpy())
            return real(
                train_tensor, model, h, criterion_reg, criterion_class, mtl, idx, *args, **kwargs
            )

        monkeypatch.setattr(training_engine, "_process_sequence", spy)
    training_engine.training_loop(cfg, *training_engine.make(cfg, CPU), handler(cfg), CPU)
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    for row in rows[1:]:
        assert len(row) == len(rows[0]), "a row as wide as the header"
    return [dict(zip(rows[0], row)) for row in rows[1:]], windows, rows[0]


@pytest.mark.parametrize("body", ["mse_identity_point", "mse_softplus_point"])
def test_one_row_per_lesson_with_the_columns_by_name(tmp_path, body):
    rows, _, header = _run(tmp_path, body=body)
    assert len(rows) == LESSONS
    assert [row["lesson"] for row in rows] == ["0", "1", "2"]
    assert header == [
        "lesson",
        "raw_grad_norm",
        "loss_reg",
        "loss_cls",
        "gate_logit_mean",
        "fed_grad_max",
        "loss/body/lr_f1",
        "loss/body/lr_f2",
        "loss/body/lr_f3",
        "loss/gate/by_f1",
        "loss/gate/by_f2",
        "loss/gate/by_f3",
        "best_constant/body/lr_f1",
        "best_constant/body/lr_f2",
        "best_constant/body/lr_f3",
        "grad_clipped",
    ]
    for row in rows:
        for column in LOSS + BEST + ["raw_grad_norm"]:
            assert np.isfinite(float(row[column])) and float(row[column]) > 0, column
        assert row["grad_clipped"] in ("0", "1")


def test_the_best_single_number_loss_is_the_targets_variance_times_the_months(
    tmp_path, monkeypatch
):
    """By hand, from the windows the run trained on: the variance of each target over a window's
    cells and months, times the months the loss is summed over, averaged over the lesson's
    windows as `loss/body/<target>` is."""
    rows, windows, _ = _run(tmp_path, monkeypatch, body="mse_identity_point")
    assert len(windows) == LESSONS * WINDOWS
    months = windows[0].shape[0]
    assert months == 4
    for lesson, row in enumerate(rows):
        of_lesson = windows[lesson * WINDOWS : (lesson + 1) * WINDOWS]
        for j, column in enumerate(BEST):
            by_hand = np.mean([months * window[:, j].var() for window in of_lesson])
            assert float(row[column]) == pytest.approx(by_hand, rel=1e-5)
    values = {row[column] for row in rows for column in BEST}
    assert len(values) == LESSONS * len(BEST), "every lesson and target has its own number"


def test_a_target_weight_set_in_the_config_reaches_both_columns_of_that_target(
    tmp_path, monkeypatch
):
    """A whole run with `target_weights`: the body's loss of the weighted target is the weight
    times what it is without, and so is the best single number's loss, by hand from the windows
    trained on. The two columns of a target must stay on one scale, or their ratio (the sign of
    a run that did not train) is off by the weight."""
    weights = {"lr_f1": 2.0, "lr_f2": 1.0, "lr_f3": 1.0}
    plain, _, _ = _run(tmp_path / "plain", body="mse_identity_point")
    rows, windows, _ = _run(
        tmp_path / "weighted", monkeypatch, body="mse_identity_point", target_weights=weights
    )
    months = windows[0].shape[0]
    for lesson, row in enumerate(rows):
        of_lesson = windows[lesson * WINDOWS : (lesson + 1) * WINDOWS]
        for j, target in enumerate(TARGETS):
            by_hand = weights[target] * np.mean([months * w[:, j].var() for w in of_lesson])
            assert float(row[f"best_constant/body/{target}"]) == pytest.approx(by_hand, rel=1e-5)
    # The first lesson is scored before any weight has moved, so the two runs differ there in
    # the target's weight and in nothing else.
    for column in ("loss/body/lr_f1", "best_constant/body/lr_f1"):
        assert float(rows[0][column]) == pytest.approx(2.0 * float(plain[0][column]), rel=1e-5)
    for column in ("loss/body/lr_f2", "best_constant/body/lr_f2"):
        assert float(rows[0][column]) == pytest.approx(float(plain[0][column]), rel=1e-5)


def test_for_a_constant_target_the_best_single_number_loss_is_zero(tmp_path):
    """`loop_handler` holds 1.0 in every cell and month of every target."""
    rows, _, _ = _run(tmp_path, handler=loop_handler, body="mse_identity_point")
    assert len(rows) == LESSONS
    for row in rows:
        for column in BEST:
            assert float(row[column]) == 0.0
        for column in LOSS:
            assert float(row[column]) > 0.0, "the body itself is not yet at the constant"


@pytest.mark.parametrize("body", ["mse_identity_point", "mse_softplus_point"])
def test_no_constant_output_has_a_smaller_body_loss_than_the_best_single_number(body):
    """The number is on the scale of the body's own loss column: the body's loss, summed over
    the window's months, of an output that is the same number everywhere is never below it, and
    equals it at the target's average."""
    cfg = loop_config(body=body, output_channels=1)
    the_body = build_body(cfg, choose_loss(cfg, CPU)[0])
    torch.manual_seed(4)
    targets = torch.rand(1, 5, 3, 8, 8) * (torch.rand(1, 5, 3, 8, 8) < 0.5)  # [1, months, 3, 8, 8]
    best = training_engine._best_single_number_loss(the_body, targets, None, TARGETS)
    assert best.shape == (3,)

    def summed_loss(constant, j):
        raw = torch.full((1, 3, 8, 8), float(constant), dtype=torch.float64)
        if body == "mse_softplus_point":  # the raw value whose softplus is the constant
            raw = torch.log(torch.expm1(raw))
        return sum(
            float(the_body.loss(raw, targets[:, month, j].double(), j)) for month in range(5)
        )

    for j in range(3):
        average = float(targets[:, :, j].mean())
        assert float(best[j]) == pytest.approx(summed_loss(average, j), rel=1e-5)
        for other in (average - 0.05, average + 0.05):
            assert summed_loss(other, j) > float(best[j])


def test_the_optional_probe_and_fixed_window_columns_stay_the_last_ones(tmp_path):
    rows, _, header = _run(
        tmp_path,
        body="mse_identity_point",
        trajectory_shared_grad_probe=True,
        trajectory_fixed_windows=2,
    )
    assert header[12:16] == [*BEST, "grad_clipped"]
    assert [name.split("/")[0] for name in header[16:]] == ["shared_grad"] * 6 + ["fixed"] * 6
    for row in rows:
        assert float(row["shared_grad/body/lr_f1"]) > 0 and float(row["fixed/body/lr_f1"]) > 0
        assert float(row["best_constant/body/lr_f1"]) > 0


def test_a_target_weight_multiplies_the_number_as_it_multiplies_the_loss():
    cfg = loop_config(body="mse_identity_point", output_channels=1)
    body = build_body(cfg, choose_loss(cfg, CPU)[0])
    torch.manual_seed(4)
    targets = torch.rand(1, 5, 3, 8, 8)
    plain = training_engine._best_single_number_loss(body, targets, None, TARGETS)
    weights = {"lr_f1": 1.0, "lr_f2": 2.0, "lr_f3": 0.5}
    weighted = training_engine._best_single_number_loss(body, targets, weights, TARGETS)
    assert torch.allclose(weighted, plain * torch.tensor([1.0, 2.0, 0.5]))


def test_a_body_whose_best_single_number_has_no_formula_leaves_the_cells_empty(tmp_path):
    """A negative binomial's best constant is a pair of numbers found by a search, which is not
    built. An empty cell reads as "not measured"; a number there would be read as a loss."""
    rows, _, _ = _run(
        tmp_path,
        body="nll_softplus_nb",
        transformations={"log1p": TARGETS},
        loss_class="weighted_bce",
    )
    assert len(rows) == LESSONS
    for row in rows:
        assert [row[column] for column in BEST] == ["", "", ""]
        assert row["grad_clipped"] in ("0", "1")


def test_under_a_supervision_window_the_cells_are_empty(tmp_path):
    """With `body_supervision='active'` the body's loss is over some cells only, and the best
    single number over those cells is not built."""
    rows, _, _ = _run(tmp_path, body="mse_identity_point", body_supervision="active")
    for row in rows:
        assert [row[column] for column in BEST] == ["", "", ""]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"clip_grad_norm": True, "clip_grad_max_norm": 1e-9}, "1"),
        ({"clip_grad_norm": True, "clip_grad_max_norm": 1e9}, "0"),
        ({"clip_grad_norm": False}, "0"),
    ],
)
def test_the_file_says_whether_the_clipping_acted(tmp_path, overrides, expected):
    rows, _, _ = _run(tmp_path, body="mse_identity_point", **overrides)
    assert [row["grad_clipped"] for row in rows] == [expected] * LESSONS
    for row in rows:
        assert float(row["raw_grad_norm"]) > 1e-9, "the norm is the one before clipping"


def test_the_flag_follows_the_norm_before_clipping_lesson_by_lesson(tmp_path):
    """A limit between the smallest and the largest norm of a first run: in a second, identical
    run with that limit, the first lesson is flagged by its own norm."""
    first, _, _ = _run(tmp_path / "a", body="mse_identity_point", clip_grad_norm=False)
    norm = float(first[0]["raw_grad_norm"])
    for limit, expected in ((norm * 1.01, "0"), (norm * 0.99, "1")):
        rows, _, _ = _run(
            tmp_path / expected,
            body="mse_identity_point",
            clip_grad_norm=True,
            clip_grad_max_norm=limit,
        )
        assert float(rows[0]["raw_grad_norm"]) == pytest.approx(norm, rel=1e-6)
        assert rows[0]["grad_clipped"] == expected
