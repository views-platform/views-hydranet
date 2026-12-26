import numpy as np
from december_rule import DECEMBER, arms, threshold_chance


def test_a_cell_below_every_threshold_gets_zero_and_one_above_all_gets_the_body_s_chance():
    p = np.array([[0.01, 0.5], [0.019, 0.9]])
    q = np.array([[0.7, 0.4], [0.7, 0.6]])
    c = threshold_chance(p, q, DECEMBER)
    assert c[0] == 0
    assert np.isclose(c[1], 0.5)


def test_between_thresholds_the_share_of_passed_thresholds_counts():
    p = np.array([[0.05]])  # passes 0.02 and 0.04, not 0.08 and 0.16
    q = np.array([[0.8]])
    assert np.isclose(threshold_chance(p, q, DECEMBER)[0], 0.5 * 0.8)


def test_each_trajectory_is_judged_by_its_own_chance():
    p = np.array([[0.30], [0.01]])  # mean 0.155, but only the first passes anything
    q = np.array([[1.0], [1.0]])
    assert np.isclose(threshold_chance(p, q, (0.16,))[0], 0.5)


def test_arms_gate_is_the_mean_chance_and_base36_matches_the_recorded_number():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.001, 0.6, (4, 50))
    q = rng.uniform(0.1, 0.9, (4, 50))
    past = rng.random((36, 50)) < 0.1
    a = arms(p, q, past)
    assert np.allclose(a["gate"], p.mean(0))
    assert np.isclose(a["base36"].sum(), past.sum(1).mean())
    assert np.allclose(a["soft"], (p * q).mean(0))
    assert (a["thr_0.02"] >= a["thr_0.16"]).all()
