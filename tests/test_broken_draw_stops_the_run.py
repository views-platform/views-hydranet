"""Story #782 (epic #780; issues #751, #769): a broken draw stops the run.

`torch.poisson` returns about -9.22e18 for any rate above about 9.2e18. Before this story that
value was turned into an ordinary one without a word: the zero-truncated NB delivered exactly 1
death (`clamp_min(1.0)`), and the feedback fed back exactly 0 (`draws.clamp(min=0.0)`). The
owner's rule: a model that produces such a value is broken, and the run stops; nothing is bounded
or replaced (ADR-082).

🟥 Red by the ADR-005 taxonomy.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.distributions import resolve_family  # noqa: E402
from views_hydranet.distributions.nb_core import NBCore  # noqa: E402
from views_hydranet.train.training_engine import _family_feedback_log1p  # noqa: E402
from views_hydranet.utils.config_initializer import HydraNetConfig  # noqa: E402

#: A rate at which the Poisson draw overflows (checked: 9.3e18 and above returns -9.22e18).
RUNAWAY = 1e20


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _params(name: str, mean: float) -> torch.Tensor:
    """Activated parameters `[2, 2, n_params]` of one family, with the given mean."""
    if name == "mixture_nb":  # (w, mu1, theta1, mu2, theta2)
        one = [0.5, mean, 5.0, 2.0 * mean, 5.0]
    else:  # (mu, theta)
        one = [mean, 5.0]
    return torch.tensor(one, dtype=torch.float32).expand(2, 2, len(one)).clone()


# --- At the source: the count draw -------------------------------------------------------------


def test_the_poisson_draw_really_overflows_to_a_negative_number():
    """The fact this story rests on. If a later torch fixes it, this test says so."""
    out = torch.poisson(torch.tensor([RUNAWAY]), generator=_gen())
    assert out.item() < 0


def test_a_runaway_rate_stops_the_nb_draw(caplog):
    mu, theta = torch.tensor([[RUNAWAY]]), torch.tensor([[5.0]])
    with pytest.raises(RuntimeError, match="draw"):
        NBCore.sample(mu, theta, 4, _gen())
    assert any("draw" in r.message for r in caplog.records if r.levelname == "ERROR"), (
        "the refusal was raised without being logged first (ADR-008)"
    )


@pytest.mark.parametrize("name", ["nb", "truncated_nb", "mixture_nb"])
def test_a_runaway_rate_stops_every_family(name):
    """The truncated NB turned the overflow into exactly 1; the mixture draws both components."""
    with pytest.raises(RuntimeError, match="draw"):
        resolve_family(name).sample(_params(name, RUNAWAY), 4, _gen())


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_a_rate_that_is_not_a_finite_number_stops_the_draw(bad):
    with pytest.raises(RuntimeError, match="draw"):
        NBCore.sample(torch.tensor([[bad]]), torch.tensor([[5.0]]), 4, _gen())


@pytest.mark.parametrize("name", ["nb", "truncated_nb", "mixture_nb"])
def test_a_healthy_draw_is_not_changed_by_the_check(name):
    """Same seed, same draws, all whole numbers >= 0: the check reads the draw and nothing else."""
    fam = resolve_family(name)
    a = fam.sample(_params(name, 50.0), 64, _gen(7))
    b = fam.sample(_params(name, 50.0), 64, _gen(7))
    assert torch.equal(a, b)
    assert (a >= 0).all() and torch.equal(a, a.round())
    assert a.max() > 1, "the rig draws nothing but zeros and ones, so it shows nothing"


@pytest.mark.parametrize("name", ["nb", "truncated_nb"])
def test_a_runaway_rate_stops_the_delivered_draws(name, caplog):
    """Through `_draw_month`, the one draw of a forecast month: what is delivered is what is fed
    back, so there is one path to stop (story #787)."""
    inf = _inference("soft_gate")
    inf._family = resolve_family(name)
    params = torch.zeros(1, 6, 2, 2)  # [batch, n_reg*n_params, H, W], three targets
    params[:, 0::2], params[:, 1::2] = RUNAWAY, 5.0
    gate = torch.ones(1, 3, 2, 2)
    with pytest.raises(RuntimeError, match="draw"):
        inf._draw_month(params, gate, _gen(), context="forecast month 7")
    assert "forecast month 7" in caplog.text  # the log says where in the forecast


# --- The feedback: nothing is set to zero silently ----------------------------------------------


class _FamilyThatDraws:
    """A stand-in family whose draw is fixed, to put a broken value on the feedback path."""

    n_params = 2

    def __init__(self, value: float) -> None:
        self.value = value

    def sample(self, params, k, generator=None):
        out = torch.full((*params.shape[:-1], k), 3.0)
        out[0, 1, 2, 0] = self.value  # batch 0, row 1, column 2
        return out


def _reg_and_gate():
    return torch.ones(1, 6, 4, 4), torch.ones(1, 3, 4, 4)  # 3 targets x 2 parameters


@pytest.mark.parametrize("bad", [-1.0, -9.2e18, float("nan"), float("inf")])
def test_training_feedback_refuses_a_broken_draw(bad, caplog):
    reg, gate = _reg_and_gate()
    with pytest.raises(RuntimeError, match="fed back") as err:
        _family_feedback_log1p(
            reg, _FamilyThatDraws(bad), "sample", gate, "self_zeroed", None, context="lesson 3"
        )
    assert "lesson 3" in str(err.value), "the message does not say where it happened"
    assert "row 1, column 2" in str(err.value), "the message does not name the cell"
    assert any(r.levelname == "ERROR" for r in caplog.records)


def test_training_feedback_of_a_healthy_draw_is_its_log1p():
    reg, gate = _reg_and_gate()
    fed = _family_feedback_log1p(reg, _FamilyThatDraws(3.0), "sample", gate, "self_zeroed", None)
    assert torch.equal(fed, torch.log1p(torch.full((1, 3, 4, 4), 3.0)))


def _inference(composition: str = "self_zeroed"):
    from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import HydraBNUNet06_LSTM4
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    torch.manual_seed(0)
    model = HydraBNUNet06_LSTM4(3, 16, 1, 0.0, output_distribution="nb").float()
    config = {
        "steps": [1],
        "time_steps": 1,
        "regression_targets": ["lr_sb", "lr_ns", "lr_os"],
        "classification_targets": ["by_sb", "by_ns", "by_os"],
        "features": ["lr_sb", "lr_ns", "lr_os"],
        "static_channels": [],
        "n_posterior_samples": 1,
        "n_head_samples": 1,
        "np_seed": 42,
        "torch_seed": 1234,
        "forecast_composition": composition,
        "gate_threshold": None,
        "rollout_feedback": "sample",
        "max_forecast_to_training_ratio": 1000.0,
    }
    return HydraNetInference(
        model,
        config,
        device="cpu",
        largest_training_values={"lr_sb": 1e9, "lr_ns": 1e9, "lr_os": 1e9},
    )


@pytest.mark.parametrize("bad", [-1.0, -9.2e18, float("nan"), float("inf")])
def test_forecast_feedback_refuses_a_broken_draw(bad):
    inf = _inference()
    inf._family = _FamilyThatDraws(bad)
    reg, gate = _reg_and_gate()
    with pytest.raises(RuntimeError, match="fed back") as err:
        inf._draw_month(reg, gate, _gen(), context="forecast month 5")
    assert "forecast month 5" in str(err.value)
    assert "row 1, column 2" in str(err.value)


def test_forecast_feedback_of_a_healthy_draw_is_its_log1p():
    inf = _inference()
    inf._family = _FamilyThatDraws(3.0)
    reg, gate = _reg_and_gate()
    delivered, fed = inf._draw_month(reg, gate, _gen(), context="test")
    assert torch.equal(delivered, torch.full((1, 3, 4, 4), 3.0))
    assert torch.equal(fed, torch.log1p(torch.full((1, 3, 4, 4), 3.0)))


# --- The optional cap on fed-back values is gone ------------------------------------------------


def test_the_cap_on_fed_back_values_is_refused_by_name(valid_config_dict):
    cfg = dict(valid_config_dict, feedback_clamp_log1p=[12.0, 12.0, 12.0])
    with pytest.raises(ValueError, match="feedback_clamp_log1p") as err:
        HydraNetConfig(**cfg)
    assert "removed" in str(err.value)


def test_the_forecast_has_no_cap_left():
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    assert not hasattr(HydraNetInference, "_clamp_feedback")
    assert not hasattr(HydraNetInference, "_parse_feedback_clamp")
    assert "feedback_clamp_log1p" not in HydraNetConfig.model_fields


# --- Added after the independent audit (16 planted bugs, 3 survived; one gap found by reading) --


def test_one_runaway_cell_among_healthy_cells_stops_the_draw():
    """Survivor: a check that reads only the first cell."""
    mu, theta = torch.tensor([[50.0, RUNAWAY]]), torch.full((1, 2), 5.0)
    with pytest.raises(RuntimeError, match="draw"):
        NBCore.sample(mu, theta, 4, _gen())


def test_a_rate_torch_cannot_draw_is_refused_on_the_cpu_too():
    """The gap the audit found. On a GPU `torch.poisson` returns exactly 4294967296 for any rate
    above about 4.29e9: no negative number, no error. So the rule is on the RATE, and it is the
    same on every device: a rate above 2**31 is refused, although the CPU could still draw it."""
    mu, theta = torch.tensor([[1e10]]), torch.tensor([[1e6]])  # large theta: the rate is ~mu
    with pytest.raises(RuntimeError, match="draw"):
        NBCore.sample(mu, theta, 4, _gen())


def test_a_large_rate_below_the_limit_is_drawn_as_it_is():
    mu, theta = torch.tensor([[1e9]]), torch.tensor([[1e6]])
    out = NBCore.sample(mu, theta, 64, _gen())
    assert ((out > 0.98e9) & (out < 1.02e9)).all(), "a draw at a rate of 1e9 is not near 1e9"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU; CI has none")
def test_a_runaway_rate_stops_the_draw_on_a_gpu():
    mu = torch.tensor([[RUNAWAY]], device="cuda")
    theta = torch.tensor([[5.0]], device="cuda")
    with pytest.raises(RuntimeError, match="draw"):
        NBCore.sample(mu, theta, 4, torch.Generator(device="cuda").manual_seed(0))


def test_a_large_healthy_draw_is_fed_back_as_it_is():
    """Survivor: a helper that caps a large draw before the logarithm."""
    from views_hydranet.distributions.sampling import log1p_of_fed_back_draws

    draws = torch.full((1, 1, 1, 1), 1e15)
    assert torch.equal(log1p_of_fed_back_draws(draws), torch.log1p(draws))


@pytest.mark.parametrize(
    "path, function, callers",
    [
        ("train/training_engine.py", "_family_feedback_log1p", 2),
        ("utils/hydranet_inference.py", "_draw_month", 1),
    ],
)
def test_every_production_caller_says_where_the_draw_was_made(path, function, callers):
    """Survivor: a caller that passes no `context`, so the refusal could not say where it
    happened. Read from the source, because a behavioural test would need a broken draw inside a
    real training step and a real forecast."""
    import ast
    import pathlib

    import views_hydranet

    source = (pathlib.Path(views_hydranet.__file__).parent / path).read_text()
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == function
    ]
    assert len(calls) == callers, f"{function} in {path}: {len(calls)} callers, not {callers}"
    assert all(any(k.arg == "context" for k in call.keywords) for call in calls)
