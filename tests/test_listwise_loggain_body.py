"""The ranking body with each rating level weighted by its level number (owner, 2026-12-03).

`body='listwise_loggain_softplus_point'` is the listwise ranking loss of
`body='listwise_softplus_point'` with one change: rating level r is weighted r (about
log2(1 + deaths)) instead of 2^r - 1 (about the deaths), so a cell with ~200,000 deaths weighs
about 18 times a single death instead of about 262,000 times (views-models#729).

What these tests pin:
* the loss itself, against a hand computation of Zhu & Klabjan's Eq. 2 for both weightings;
* the default weighting is unchanged, bit for bit;
* the body value builds the right loss and the ranking body, and a mismatched loss is refused;
* every check that applies to the ranking body applies to this one;
* the saved model's sidecar says which weighting trained it.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from tests.train.test_sidecar_records_the_loss import _save  # noqa: E402
from views_hydranet.body.bodies import RankingBody, build_body  # noqa: E402
from views_hydranet.utils.listwise_level_loss import (  # noqa: E402
    ListwiseLevelLoss,
    gain_weight,
)
from views_hydranet.utils.utils import choose_loss  # noqa: E402

CPU = torch.device("cpu")
BODY = "listwise_loggain_softplus_point"


def _hand(scores: list[float], weights: dict[int, float]) -> float:
    """Eq. 2 for three cells with counts 0, 1, 3 (levels 0, 1, 2) and y_max 3 (|R| - 1 = 2).

    Step 2: level 2 against levels {0, 1}; step 1: level 1 against level {0}.
    """
    s0, s1, s2 = scores

    def lse(*xs):
        m = max(xs)
        return m + math.log(sum(math.exp(x - m) for x in xs))

    step2 = weights[2] * (s2 - lse(s2, lse(s0, s1)))
    step1 = weights[1] * (s1 - lse(s1, s0))
    return -(step2 + step1) / 2


SCORES = [0.3, -1.2, 2.1]
TARGET = torch.log1p(torch.tensor([0.0, 1.0, 3.0]))


@pytest.mark.parametrize(
    ("gain", "weights"), [("exponential", {1: 1.0, 2: 3.0}), ("log", {1: 1.0, 2: 2.0})]
)
def test_the_loss_matches_a_hand_computation(gain, weights):
    loss = ListwiseLevelLoss(y_max=3.0, gain=gain)
    got = loss(torch.tensor(SCORES, dtype=torch.float64), TARGET.to(torch.float64))
    assert float(got) == pytest.approx(_hand(SCORES, weights), rel=1e-12)


def test_the_two_weightings_give_different_losses():
    score, target = torch.tensor(SCORES, dtype=torch.float64), TARGET.to(torch.float64)
    a = ListwiseLevelLoss(y_max=3.0, gain="exponential")(score, target)
    b = ListwiseLevelLoss(y_max=3.0, gain="log")(score, target)
    assert float(a) != float(b)


def test_the_default_weighting_is_unchanged_bit_for_bit():
    torch.manual_seed(0)
    score = torch.randn(64)
    target = torch.log1p(torch.randint(0, 3000, (64,)).float())
    default = ListwiseLevelLoss(y_max=262143.0)(score, target)
    explicit = ListwiseLevelLoss(y_max=262143.0, gain="exponential")(score, target)
    assert default.item() == explicit.item()


def test_the_level_weights():
    assert [gain_weight(r, "exponential") for r in range(5)] == [0, 1, 3, 7, 15]
    assert [gain_weight(r, "log") for r in range(5)] == [0, 1, 2, 3, 4]
    # The top level on the global grid (y_max 262,143 => level 18).
    assert gain_weight(18, "exponential") == 262143 and gain_weight(18, "log") == 18
    with pytest.raises(ValueError):
        gain_weight(1, "linear")
    with pytest.raises(ValueError):
        ListwiseLevelLoss(y_max=3.0, gain="linear")


def _cfg(valid_config_dict, **overrides):
    cfg = {**valid_config_dict, "loss_reg_y_max": 10000.0, "body": BODY}
    cfg.update(overrides)
    return cfg


def test_the_body_builds_the_log_weighted_loss_and_the_ranking_body(valid_config_dict):
    cfg = _cfg(valid_config_dict)
    criterion_reg, _, _ = choose_loss(cfg, CPU)
    assert type(criterion_reg) is ListwiseLevelLoss and criterion_reg.gain == "log"
    assert type(build_body(cfg, criterion_reg)) is RankingBody


def test_the_original_ranking_body_still_builds_the_exponential_loss(valid_config_dict):
    cfg = _cfg(valid_config_dict, body="listwise_softplus_point")
    criterion_reg, _, _ = choose_loss(cfg, CPU)
    assert criterion_reg.gain == "exponential"
    assert type(build_body(cfg, criterion_reg)) is RankingBody


@pytest.mark.parametrize(
    ("body", "wrong_gain"),
    [(BODY, "exponential"), ("listwise_softplus_point", "log")],
)
def test_a_loss_built_for_the_other_ranking_body_is_refused(valid_config_dict, body, wrong_gain):
    cfg = _cfg(valid_config_dict, body=body)
    with pytest.raises(ValueError, match="No body for"):
        build_body(cfg, ListwiseLevelLoss(y_max=10000.0, gain=wrong_gain))


def test_the_body_needs_the_level_set(valid_config_dict):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    cfg = {**valid_config_dict, "body": BODY}
    cfg.pop("loss_reg_y_max", None)
    with pytest.raises((ValidationError, ValueError)):
        HydraNetConfig(**cfg)


def test_the_body_needs_log1p_targets(valid_config_dict):
    from pydantic import ValidationError

    from views_hydranet.utils.config_initializer import HydraNetConfig

    cfg = _cfg(valid_config_dict)
    targets = cfg["regression_targets"]
    moved = {k: [c for c in v if c not in targets] for k, v in cfg["transformations"].items()}
    moved["identity"] = moved.get("identity", []) + list(targets)
    cfg["transformations"] = moved
    with pytest.raises(ValidationError, match="not log1p-transformed"):
        HydraNetConfig(**cfg)


def test_the_body_needs_one_channel_per_target(valid_config_dict):
    """Reuses the two-channel config that validates with mean squared error, from the original
    ranking body's own test of this check."""
    from pydantic import ValidationError

    from tests.test_listwise_level_loss import _two_channel_cfg
    from views_hydranet.utils.config_initializer import HydraNetConfig

    base = _two_channel_cfg(valid_config_dict)
    assert HydraNetConfig(**base).output_channels == 2, "the fixture must be valid on its own"
    with pytest.raises(ValidationError, match="ONE regression channel"):
        HydraNetConfig(**{**base, "body": BODY, "loss_reg_y_max": 10000.0})


def test_the_body_with_its_level_set_is_accepted(valid_config_dict):
    from views_hydranet.utils.config_initializer import HydraNetConfig

    assert HydraNetConfig(**_cfg(valid_config_dict)).body == BODY


def test_the_sidecar_records_which_weighting_trained_the_model(tmp_path):
    a, _ = _save(tmp_path / "a", body="listwise_softplus_point", loss_reg_y_max=1e4)
    b, _ = _save(tmp_path / "b", body=BODY, loss_reg_y_max=1e4)
    assert a["loss_reg_listwise_gain"] == "exponential"
    assert b["loss_reg_listwise_gain"] == "log"
    assert b["body"] == BODY
