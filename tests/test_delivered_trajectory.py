"""The forecast delivers the trajectory it fed back (story #787; issues #723, #728, #730, #748).

Until 2026-12-19 a forecast of a distribution body was made in two steps. A value was drawn each
month and fed back, and thrown away afterwards; the delivered values were drawn a second time from
each month's numbers. A delivered column was therefore not one draw of the 36 months together.

Now one value per month is drawn, checked, stored in deaths and fed back. Nothing is drawn twice.
The network here is a stand-in with hand-set outputs that records every input it is given, so the
tests compare what was delivered with what was really fed back.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import (  # noqa: E402
    HydraBNUNet06_LSTM4,
    ModelOutput,
)
from views_hydranet.architectures.locked_dropout import LockedDropout  # noqa: E402
from views_hydranet.utils.hydranet_inference import HydraNetInference  # noqa: E402

_TARGETS = ["lr_sb", "lr_ns", "lr_os"]
_GATES = ["by_sb", "by_ns", "by_os"]
_CHANNELS = _TARGETS + _GATES
_LARGEST = {target: 1000.0 for target in _TARGETS}
_H, _W = 6, 5


class _HandSet(torch.nn.Module):
    """A stand-in network. Its outputs are simple functions of its input, and it keeps every
    input. ``family`` "nb" gives the two numbers of a negative binomial per target (mean, shape);
    "standard" gives one number per target."""

    def __init__(self, family: str = "nb", mean_at_zero: float = 6.0):
        super().__init__()
        self.output_distribution = family
        self.base = 1
        self.mean_at_zero = mean_at_zero
        self.inputs: list[torch.Tensor] = []
        self.dropout_generators: list = []

    def init_hTtime(self, hidden_channels, H, W):
        return torch.zeros(1, 1, H, W)

    def reset_locked_dropout(self, generator=None):
        self.dropout_generators.append(generator)

    def forward(self, x, h):
        self.inputs.append(x.detach().cpu().clone())
        dyn = x[:, : len(_TARGETS)]
        if self.output_distribution == "standard":
            reg = 0.5 * dyn + 0.1
        else:
            mean = self.mean_at_zero + 2.0 * dyn
            shape = torch.full_like(mean, 3.0)
            reg = torch.stack([mean, shape], dim=2).reshape(x.shape[0], -1, *x.shape[2:])
        return ModelOutput(reg=reg, cls=1.5 - dyn, h_next=h + 1.0, reg_latent=None)


def _config(*, months=5, passes=2, per_pass=2, seed=1234, composition="soft_gate", **extra):
    config = {
        "steps": list(range(1, months + 1)),
        "time_steps": months,
        "regression_targets": list(_TARGETS),
        "classification_targets": list(_GATES),
        "features": list(_TARGETS),
        "static_channels": [],
        "n_posterior_samples": passes,
        "n_head_samples": per_pass,
        "forecast_composition": composition,
        "gate_threshold": 0.5 if composition == "threshold_gate" else None,
        "max_forecast_to_training_ratio": 1000.0,
        "np_seed": 42,
        "torch_seed": seed,
    }
    config.update(extra)
    return config


def _forecaster(model=None, largest=_LARGEST, **config_kwargs):
    model = model if model is not None else _HandSet()
    inference = HydraNetInference(
        model, _config(**config_kwargs), device="cpu", largest_training_values=largest
    )
    return inference, model


def _history(months=4, constant=False, seed=0):
    generator = torch.Generator().manual_seed(seed)
    tensor = torch.rand(1, months, len(_CHANNELS), _H, _W, generator=generator)
    if constant:
        tensor = tensor[:, :1].expand(1, months, len(_CHANNELS), _H, _W).clone()
    return SimpleNamespace(
        to_pytorch=lambda device, include_identities=False: tensor.to(device),
        channel_map=list(_CHANNELS),
        feature_cols=list(_CHANNELS),
        time_col="month_id",
        data=None,
    )


def _fed_back_inputs(model, *, origin, passes, per_pass, months):
    """The recorded inputs of the forecast months, as ``[pass][trajectory][month - 1]``.

    One pass reads ``origin`` months of history, then the origin month, then for each trajectory
    ``months - 1`` further months: month 36 is never fed back."""
    per_pass_calls = origin + 1 + per_pass * (months - 1)
    assert len(model.inputs) == passes * per_pass_calls
    out = []
    for d in range(passes):
        start = d * per_pass_calls + origin + 1
        out.append(
            [
                model.inputs[start + k * (months - 1) : start + (k + 1) * (months - 1)]
                for k in range(per_pass)
            ]
        )
    return out


# --- the value that is delivered is the value that was fed back ---------------------------------


@pytest.mark.parametrize("composition", ["soft_gate", "threshold_gate", "self_zeroed"])
def test_every_fed_back_value_is_the_delivered_value(composition):
    passes, per_pass, months, origin = 2, 3, 5, 2
    inference, model = _forecaster(
        passes=passes, per_pass=per_pass, months=months, composition=composition
    )
    deaths, _ = inference.generate_posterior_samples(_history(), origin=origin)

    assert deaths.shape == (months, _H, _W, len(_TARGETS), passes * per_pass)
    fed = _fed_back_inputs(model, origin=origin, passes=passes, per_pass=per_pass, months=months)
    compared = nonzero = 0
    for d in range(passes):
        for k in range(per_pass):
            column = torch.from_numpy(deaths[..., d * per_pass + k])  # [month, H, W, target]
            for month in range(1, months):  # the value of month `month` is the next input
                delivered = column[month - 1].permute(2, 0, 1)  # [target, H, W]
                assert torch.equal(fed[d][k][month - 1][0], torch.log1p(delivered)), (
                    f"pass {d}, trajectory {k}, month {month}: the next input is not log1p of "
                    "the delivered value"
                )
                compared += delivered.numel()
                nonzero += int((delivered > 0).sum())
    assert compared == passes * per_pass * (months - 1) * _H * _W * len(_TARGETS)
    # Without this the test would pass on a cube of zeros.
    assert nonzero > 0.3 * compared


def test_the_last_month_is_delivered_and_never_fed_back():
    passes, per_pass, months, origin = 2, 2, 4, 3
    inference, model = _forecaster(passes=passes, per_pass=per_pass, months=months)
    deaths, _ = inference.generate_posterior_samples(_history(), origin=origin)
    assert len(model.inputs) == passes * (origin + 1 + per_pass * (months - 1))
    assert (deaths[-1] > 0).any()


def test_a_point_body_feeds_back_what_it_delivers_in_the_models_own_space():
    """A point body has no distribution: one pass is one trajectory, and no log1p is taken."""
    passes, months, origin = 2, 4, 2
    inference, model = _forecaster(
        _HandSet("standard"), passes=passes, per_pass=1, months=months, largest=None
    )
    values, _ = inference.generate_posterior_samples(_history(), origin=origin)
    assert values.shape[-1] == passes
    fed = _fed_back_inputs(model, origin=origin, passes=passes, per_pass=1, months=months)
    for d in range(passes):
        for month in range(1, months):
            delivered = torch.from_numpy(values[month - 1, ..., d]).permute(2, 0, 1)
            assert torch.equal(fed[d][0][month - 1][0], delivered)


# --- deaths, not log1p of deaths (#730) ----------------------------------------------------------


def test_delivered_values_of_a_count_body_are_whole_numbers_of_deaths():
    inference, _ = _forecaster()
    deaths, _ = inference.generate_posterior_samples(_history(), origin=2)
    assert deaths.dtype == np.float32
    assert np.array_equal(deaths, np.round(deaths))
    assert deaths.max() >= 5  # log1p of a count this small would not reach 5


def test_a_drawn_25_is_delivered_as_25():
    inference, _ = _forecaster(composition="self_zeroed")
    real = inference._family

    class _Always25:
        n_params = real.n_params
        mean = staticmethod(real.mean)

        @staticmethod
        def sample(params, k, generator=None):
            return torch.full((*params.shape[:-1], k), 25.0)

    inference._family = _Always25()
    deaths, _ = inference.generate_posterior_samples(_history(), origin=2)
    assert np.all(deaths == np.float32(25.0))


# --- how many trajectories: the two config settings, and nothing else ----------------------------


@pytest.mark.parametrize("passes, per_pass", [(1, 1), (2, 2), (3, 5), (4, 4), (2, 16)])
def test_a_run_gives_passes_times_trajectories_per_pass(passes, per_pass):
    inference, _ = _forecaster(passes=passes, per_pass=per_pass, months=3)
    deaths, gate = inference.generate_posterior_samples(_history(), origin=2)
    assert deaths.shape[-1] == gate.shape[-1] == passes * per_pass
    columns = [deaths[..., s] for s in range(passes * per_pass)]
    for a in range(len(columns)):
        for b in range(a + 1, len(columns)):
            assert not np.array_equal(columns[a], columns[b]), f"columns {a} and {b} are equal"


def test_a_distribution_body_must_be_told_the_trajectories_per_pass():
    config = _config()
    del config["n_head_samples"]
    with pytest.raises(ValueError, match="n_head_samples"):
        HydraNetInference(_HandSet(), config, device="cpu", largest_training_values=_LARGEST)


def test_a_point_body_cannot_have_several_trajectories_per_pass():
    with pytest.raises(ValueError, match="n_head_samples"):
        _forecaster(_HandSet("standard"), per_pass=3, largest=None)


def test_a_distribution_body_must_be_told_how_the_gate_is_applied():
    """#748: the forecast code used to fall back to 'self_zeroed', the body without its gate."""
    config = _config()
    del config["forecast_composition"]
    with pytest.raises(ValueError, match="forecast_composition"):
        HydraNetInference(_HandSet(), config, device="cpu", largest_training_values=_LARGEST)


# --- each trajectory has its own gate from month 2 on --------------------------------------------


def test_the_gate_of_month_1_is_shared_by_a_pass_and_later_months_are_not():
    inference, _ = _forecaster(passes=2, per_pass=3, months=4)
    _, gate = inference.generate_posterior_samples(_history(), origin=2)
    assert gate.shape == (4, _H, _W, len(_GATES), 6)
    for d in range(2):
        first, second = gate[..., 3 * d], gate[..., 3 * d + 1]
        assert np.array_equal(first[0], second[0])
        assert not np.array_equal(first[1], second[1])


# --- random streams (#728) -----------------------------------------------------------------------


def test_the_same_seed_gives_the_same_forecast_and_another_seed_another():
    def run(seed):
        return _forecaster(seed=seed)[0].generate_posterior_samples(_history(), origin=2)[0]

    assert np.array_equal(run(42), run(42))
    assert not np.array_equal(run(42), run(43))


def test_no_trajectory_of_seed_42_is_a_trajectory_of_seed_43():
    """Under ``torch_seed + pass`` the second pass of seed 42 fed back the draws of the first
    pass of seed 43. The stand-in has no dropout, so the two then agree in every month."""

    def run(seed):
        return _forecaster(seed=seed, passes=2, per_pass=2)[0].generate_posterior_samples(
            _history(), origin=2
        )[0]

    a, b = run(42), run(43)
    for i in range(4):
        for j in range(4):
            assert not np.array_equal(a[..., i], b[..., j]), f"42 column {i} == 43 column {j}"


def test_two_origins_do_not_share_their_random_numbers():
    """The history is the same month repeated, so the stand-in gives both origins the same
    numbers for month 1. Only the origin in the stream's name tells them apart."""
    history = _history(months=6, constant=True)
    at_2 = _forecaster()[0].generate_posterior_samples(history, origin=2)[0]
    at_3 = _forecaster()[0].generate_posterior_samples(history, origin=3)[0]
    assert not np.array_equal(at_2[0], at_3[0])


def test_month_1_does_not_depend_on_how_many_months_follow():
    """ADR-070: a draw depends on nothing that comes after it."""
    short = _forecaster(months=2)[0].generate_posterior_samples(_history(), origin=2)[0]
    long = _forecaster(months=6)[0].generate_posterior_samples(_history(), origin=2)[0]
    assert np.array_equal(short[0], long[0])
    assert np.array_equal(short[1], long[1])


# --- the dropout mask: one per pass, from a stream of its own ------------------------------------


def test_each_pass_gets_one_dropout_stream_of_its_own():
    inference, model = _forecaster(passes=3, per_pass=2)
    inference.generate_posterior_samples(_history(), origin=2)
    generators = model.dropout_generators
    assert len(generators) == 3
    assert all(isinstance(g, torch.Generator) for g in generators)
    assert len({g.initial_seed() for g in generators}) == 3

    again, model_again = _forecaster(passes=3, per_pass=2)
    again.generate_posterior_samples(_history(), origin=2)
    assert [g.initial_seed() for g in model_again.dropout_generators] == [
        g.initial_seed() for g in generators
    ]


def test_a_locked_mask_comes_from_the_stream_it_is_given():
    x = torch.ones(1, 4, 6, 5)

    def mask(stream_seed, global_seed):
        layer = LockedDropout(0.5)
        layer.locked = True
        layer.train()
        layer.reset(torch.Generator().manual_seed(stream_seed))
        torch.manual_seed(global_seed)
        first = layer(x)
        assert torch.equal(first, layer(x))  # held until the next reset
        return first

    assert torch.equal(mask(1, 0), mask(1, 99))  # the global generator plays no part
    assert not torch.equal(mask(1, 0), mask(2, 0))
    assert set(mask(1, 0).unique().tolist()) == {0.0, 2.0}


def test_a_real_network_with_dropout_forecasts_the_same_whatever_the_global_generator():
    def run(global_seed):
        torch.manual_seed(0)
        model = HydraBNUNet06_LSTM4(3, 8, 1, 0.3, output_distribution="nb").float().eval()
        inference = HydraNetInference(
            model,
            _config(months=3, passes=2),
            device="cpu",
            largest_training_values={t: 1e30 for t in _TARGETS},
        )
        torch.manual_seed(global_seed)
        history = _history()
        return inference.generate_posterior_samples(history, origin=2)

    deaths_a, gate_a = run(1)
    deaths_b, gate_b = run(2)
    assert np.array_equal(gate_a, gate_b) and np.array_equal(deaths_a, deaths_b)
    # The masks are at work: the two passes differ already in month 1's gate.
    assert not np.array_equal(gate_a[0, ..., 0], gate_a[0, ..., 2])
    # Two trajectories of one pass share the mask: the same gate in month 1.
    assert np.array_equal(gate_a[0, ..., 0], gate_a[0, ..., 1])


# --- the size limit looks at every draw before it is fed back (ADR-082) --------------------------


def test_a_distribution_body_needs_the_largest_training_values():
    with pytest.raises(ValueError, match="largest training value"):
        _forecaster(largest=None)
    with pytest.raises(ValueError, match="largest training value"):
        _forecaster(largest={"lr_sb": 10.0})
    with pytest.raises(ValueError, match="max_forecast_to_training_ratio"):
        HydraNetInference(
            _HandSet(),
            _config(max_forecast_to_training_ratio=None),
            device="cpu",
            largest_training_values=_LARGEST,
        )


def test_a_draw_above_the_limit_stops_the_run_before_it_is_fed_back(caplog):
    origin = 2
    # Means near 6 and a limit of 1000 x 0.001 = 1 death: the first month already breaks it.
    inference, model = _forecaster(largest={t: 0.001 for t in _TARGETS}, composition="self_zeroed")
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError) as raised:
        inference.generate_posterior_samples(_history(), origin=origin)
    message = str(raised.value)
    for part in ("origin 2", "pass 0", "trajectory 0", "month 1", "row", "column", "ADR-082"):
        assert part in message, f"{part!r} is missing from: {message}"
    assert message in caplog.text  # logged before it is raised (ADR-008)
    assert len(model.inputs) == origin + 1  # nothing was fed back


def test_a_draw_at_the_limit_is_not_refused():
    inference, _ = _forecaster(composition="self_zeroed", largest={t: 0.025 for t in _TARGETS})
    real = inference._family

    class _Always25:
        n_params = real.n_params
        mean = staticmethod(real.mean)

        @staticmethod
        def sample(params, k, generator=None):
            return torch.full((*params.shape[:-1], k), 25.0)

    inference._family = _Always25()
    deaths, _ = inference.generate_posterior_samples(_history(), origin=2)  # 1000 x 0.025 = 25
    assert np.all(deaths == 25.0)


# --- what is no longer computed, and what a diagnostic mode delivers -----------------------------


def test_the_mean_is_not_computed_when_a_draw_is_fed_back():
    inference, _ = _forecaster()
    real = inference._family

    class _NoMean:
        n_params = real.n_params
        sample = staticmethod(real.sample)

        @staticmethod
        def mean(params):
            raise AssertionError("the mean of the distribution was computed")

    inference._family = _NoMean()
    inference.generate_posterior_samples(_history(), origin=2)


def test_feeding_back_the_mean_is_a_diagnostic_and_the_log_says_what_is_delivered(caplog):
    """Below the config (which refuses it for a distribution body) the mean can still be fed
    back. Delivered is then the model's own draw of each month, not what was fed back."""
    with caplog.at_level(logging.WARNING):
        inference, model = _forecaster(rollout_feedback="mean", passes=1, per_pass=2, months=3)
    assert "not the trajectory that was fed back" in caplog.text
    deaths, _ = inference.generate_posterior_samples(_history(), origin=2)
    assert np.array_equal(deaths, np.round(deaths))
    fed = _fed_back_inputs(model, origin=2, passes=1, per_pass=2, months=3)
    delivered = torch.from_numpy(deaths[0, ..., 0]).permute(2, 0, 1)
    assert not torch.equal(fed[0][0][0][0], torch.log1p(delivered))


def test_no_diagnostic_line_in_an_ordinary_forecast(caplog):
    with caplog.at_level(logging.WARNING):
        _forecaster()
    assert "not the trajectory that was fed back" not in caplog.text


def test_one_pass_of_a_distribution_body_is_not_asked_for_through_predict():
    inference, _ = _forecaster()
    tensor = _history().to_pytorch("cpu")
    with pytest.raises(ValueError, match="generate_posterior_samples"):
        inference.predict(tensor, 2, 0, feature_names=list(_CHANNELS))
