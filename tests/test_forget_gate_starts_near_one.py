"""Story #784 (epic #780, issue #774): the forget gate of the network's memory starts near 1.

Jozefowicz, Zaremba and Sutskever 2015, "An Empirical Exploration of Recurrent Network
Architectures", section 2.2: with small random starting weights the forget gate starts at about
0.5, which "introduces a vanishing gradient with a factor of 0.5 per timestep"; the remedy is to
start the forget gate's bias at 1 or 2. Read from three saved 300-lesson models on 2026-12-18:
after training their forget-gate biases still summed to between -0.09 and 0.48.

Each of the four memory units computes its forget gate as
`sigmoid(Wxf_k(input) + Whf_k(hidden))`, so it has two bias vectors. They are set so that their
sum is 1. Decided by the owner on 2026-12-18: for every model from now on, fixed in the code.

🟥 Red by the ADR-005 taxonomy.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.train.training_engine import make  # noqa: E402

from .train.conftest import loop_config  # noqa: E402

CPU = torch.device("cpu")
UNITS = (1, 2, 3, 4)
ARCHITECTURES = ["HydraBNUNet06_LSTM4", "UpsampleConv2"]  # the base, and the one every model uses


def _model(architecture: str):
    """A model as training builds it: constructed, then passed through the weight initialiser."""
    cfg = loop_config(model=architecture)
    torch.manual_seed(cfg["torch_seed"])
    model, _, _, _ = make(cfg, CPU)
    return model


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_the_two_forget_biases_of_every_unit_sum_to_one(architecture):
    model = _model(architecture)
    for k in UNITS:
        total = getattr(model, f"Wxf_{k}").bias + getattr(model, f"Whf_{k}").bias
        assert torch.equal(total, torch.ones_like(total)), (
            f"{architecture}, unit {k}: the forget-gate biases sum to {total.tolist()}, not 1"
        )


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_with_no_input_and_no_memory_the_forget_gate_is_at_sigmoid_of_one(architecture):
    """What the bias means: the resting value of the gate is 0.731, not about one half."""
    model = _model(architecture)
    for k in UNITS:
        wx, wh = getattr(model, f"Wxf_{k}"), getattr(model, f"Whf_{k}")
        x = torch.zeros(1, wx.in_channels, 6, 6)
        h = torch.zeros(1, wh.in_channels, 6, 6)
        gate = torch.sigmoid(wx(x) + wh(h))
        assert torch.allclose(gate, torch.full_like(gate, 0.7310586), atol=1e-6)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_only_the_forget_gate_is_changed(architecture):
    """The input gate, the output gate and the candidate keep the library's random start."""
    model = _model(architecture)
    for k in UNITS:
        for gate in ("i", "o", "c"):
            total = getattr(model, f"Wx{gate}_{k}").bias + getattr(model, f"Wh{gate}_{k}").bias
            assert total.abs().max() < 0.9, f"unit {k}, gate {gate}: bias sum {total.tolist()}"
            assert total.unique().numel() > 1, f"unit {k}, gate {gate}: a constant bias"


def test_a_saved_model_keeps_the_forget_biases_it_was_saved_with():
    """The start value concerns new models. Loading saved weights must not be touched by it."""
    saved = _model("UpsampleConv2")
    with torch.no_grad():
        for k in UNITS:
            getattr(saved, f"Wxf_{k}").bias.fill_(0.2)
            getattr(saved, f"Whf_{k}").bias.fill_(-0.1)
    loaded = _model("UpsampleConv2")
    loaded.load_state_dict(saved.state_dict())
    for k in UNITS:
        assert torch.equal(getattr(loaded, f"Wxf_{k}").bias, getattr(saved, f"Wxf_{k}").bias)
        assert torch.equal(getattr(loaded, f"Whf_{k}").bias, getattr(saved, f"Whf_{k}").bias)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_setting_the_forget_biases_moves_no_other_starting_value(architecture, monkeypatch):
    """Constants draw nothing from the random generator: with the same seed every other
    parameter starts exactly as it did before this story."""
    from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import HydraBNUNet06_LSTM4

    with_it = _model(architecture).state_dict()
    monkeypatch.setattr(HydraBNUNet06_LSTM4, "_start_the_forget_gates_near_one", lambda self: None)
    without = _model(architecture).state_dict()
    forget = {f"W{side}f_{k}.bias" for side in "xh" for k in UNITS}
    assert set(with_it) == set(without)
    differ = {name for name in with_it if not torch.equal(with_it[name], without[name])}
    assert differ == forget, f"other parameters moved: {sorted(differ ^ forget)}"


def test_the_cell_state_grows_by_at_most_one_per_month():
    """ADR-028 section 2 says a forget gate near 1 makes the cell state compound. It cannot: the
    gate is at most 1 and what is added each month is at most 1 in size. Checked here on a model
    whose forget gates are forced fully open and whose input is large."""
    model = _model("UpsampleConv2")
    model.eval()
    with torch.no_grad():
        for k in UNITS:
            getattr(model, f"Wxf_{k}").bias.fill_(50.0)  # forget gate = 1.0 everywhere
    cfg = loop_config(model="UpsampleConv2")
    h = model.init_hTtime(cfg["total_hidden_channels"], 16, 16)
    months = 30
    with torch.no_grad():
        for _ in range(months):
            x = torch.rand(1, model.Wxf_1.in_channels, 16, 16) * 12.0
            h = model(x, h).h_next
    assert torch.isfinite(h).all()
    assert h.abs().max() <= months, (
        f"largest state value {h.abs().max():.2f} after {months} months"
    )
