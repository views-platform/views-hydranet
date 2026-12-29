import numpy as np
import pandas as pd
import pytest
from read_log import BEST, LOSS, read


def table(end, start=1.0, best=1.0, n=40):
    """The loss is `start` until the last 10 lessons and `end` in them."""
    loss = np.r_[np.full(n - 10, start), np.full(10, end)]
    return pd.DataFrame({"lesson": range(n), LOSS: loss, BEST: best, "loss/gate/by_sb_best": 0.1})


def test_a_run_better_than_the_constant_and_near_b_shows_no_sign():
    signs, _ = read({"B42": table(0.5), "F42": table(0.7), "X42": table(0.4)}, 10)
    assert signs == {"B42": [], "F42": [], "X42": []}


def test_a_loss_that_is_not_a_number_is_sign_1_in_any_column():
    x = table(0.5)
    x.loc[7, "loss/gate/by_sb_best"] = np.nan
    assert read({"X42": x}, 10)[0]["X42"] == ["sign 1 (lesson 7)"]
    stopped = x.head(8)  # fewer lessons than are read at the end
    assert read({"B42": table(0.5), "X42": stopped}, 10)[0]["X42"] == ["sign 1 (lesson 7)"]


def test_no_better_than_the_constant_is_sign_2():
    signs, _ = read({"B42": table(0.7), "X42": table(0.9)}, 10)
    assert signs["X42"] == ["sign 2 (0.90 of the best single number)"] and not signs["B42"]


def test_far_above_the_partner_is_sign_3_and_the_partner_has_the_same_seed():
    runs = {"B42": table(0.2), "B43": table(0.5), "X42": table(0.31), "X43": table(0.6)}
    signs, _ = read(runs, 10)
    assert signs["X42"] == ["sign 3 (1.55 times B42)"] and not signs["X43"]
    signs, _ = read({"B42": table(0.1), "T42": table(0.5), "Tx42": table(0.7)}, 10)
    assert not signs["Tx42"]  # T is its partner, not B
    assert not signs["T42"]  # T has none


def test_sign_2_in_arm_b_drops_the_sign_for_all_and_says_so():
    signs, said = read({"B42": table(0.95), "X42": table(0.96)}, 10)
    assert signs == {"B42": [], "X42": []} and any("dropped for every arm" in s for s in said)


def test_only_the_last_lessons_are_read():
    assert not read({"B42": table(0.5, start=50), "X42": table(0.5, start=90)}, 10)[0]["X42"]
    with pytest.raises(SystemExit, match="fewer"):
        read({"B42": table(0.5, n=12)}, 20)


def test_runs_on_other_windows_are_refused():
    with pytest.raises(SystemExit, match="same windows"):
        read({"B42": table(0.5), "X42": table(0.5, best=1.1)}, 10)
