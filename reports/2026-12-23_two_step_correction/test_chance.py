"""Known-answer tests for pair selection and the chance step (story T2, #849).

Run: conda run --no-capture-output -n views-hydranet-env python -m pytest -q \
     reports/2026-12-23_two_step_correction/test_chance.py
"""

from types import SimpleNamespace

import chance
import numpy as np
import pytest
from chance import TooFewPairs, check_pairs, fit_chance, known_origins

ORIGINS = np.arange(456, 469)  # last known month of each calibration origin


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _made_up(a, b, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    g = _sigmoid(rng.normal(-3, 1.5, n))
    y = rng.uniform(size=n) < _sigmoid(a + b * np.log(g / (1 - g)))
    return g, y


def test_only_origins_whose_outcome_is_known_by_the_forecast_month():
    assert known_origins(ORIGINS, step=1, month=457, trained_to=456).tolist() == [456]
    assert known_origins(ORIGINS, step=12, month=468, trained_to=456).tolist() == [456]
    assert known_origins(ORIGINS, step=1, month=468, trained_to=456).tolist() == list(
        range(456, 468)
    )
    assert known_origins(ORIGINS, step=13, month=468, trained_to=456).size == 0
    # validation: every calibration outcome is known by month 504
    assert known_origins(ORIGINS, step=36, month=504, trained_to=456).size == 13


def test_an_origin_inside_the_training_months_is_never_used():
    assert known_origins(ORIGINS, step=1, month=504, trained_to=460).tolist() == list(
        range(460, 469)
    )


def test_a_pair_from_after_the_forecast_month_is_refused():
    check_pairs(np.array([457, 460]), month=460, trained_to=456)
    with pytest.raises(ValueError, match="after the forecast month"):
        check_pairs(np.array([457, 461]), month=460, trained_to=456)


def test_a_pair_from_a_training_month_is_refused():
    with pytest.raises(ValueError, match="trained on"):
        check_pairs(np.array([456, 458]), month=460, trained_to=456)


@pytest.mark.parametrize(("a", "b"), [(0.0, 1.0), (-1.0, 1.0), (0.7, 0.5), (-0.5, 1.6)])
def test_the_known_distortion_is_found(a, b):
    fit = fit_chance(*_made_up(a, b))
    assert fit.a == pytest.approx(a, abs=0.1)
    assert fit.b == pytest.approx(b, abs=0.06)


def test_the_corrected_chances_add_up_to_the_recorded_number_of_cells_with_deaths():
    g, y = _made_up(-1.0, 0.8)
    assert fit_chance(g, y)(g).sum() == pytest.approx(y.sum(), rel=1e-4)


def test_a_higher_gate_never_gives_a_lower_chance():
    g, y = _made_up(-1.0, 0.8)
    p = fit_chance(g, y)(np.sort(g))
    assert (np.diff(p) >= 0).all() and p.min() > 0 and p.max() < 1


def test_too_few_cells_with_deaths_is_refused():
    g, _ = _made_up(0, 1, n=5000)
    y = np.zeros(5000, bool)
    y[:99] = True
    with pytest.raises(TooFewPairs):
        fit_chance(g, y)
    y[99] = True
    fit_chance(g, y)


def test_a_gate_of_exactly_zero_or_one_is_refused():
    g, y = _made_up(0, 1, n=5000)
    for bad in (0.0, 1.0, np.nan):
        h = g.copy()
        h[3] = bad
        with pytest.raises(ValueError, match="strictly between"):
            fit_chance(h, y)


def test_a_gate_that_ranks_cells_the_wrong_way_round_is_refused():
    with pytest.raises(RuntimeError, match="reverses"):
        fit_chance(*_made_up(0.0, -1.0))


def test_a_fit_that_has_not_converged_is_refused(monkeypatch):
    stopped = SimpleNamespace(x=np.array([0.0, 1.0]), jac=np.array([2e-4, 0.0]), message="stopped")
    monkeypatch.setattr(chance, "minimize", lambda *args, **kwargs: stopped)
    with pytest.raises(RuntimeError, match="converge"):
        fit_chance(*_made_up(0.0, 1.0, n=5000))
