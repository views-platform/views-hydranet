"""Checks for harrell_c_step1.py: a hand example, a brute-force reference, and the file path."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from harrell_c_step1 import harrell_c, main  # noqa: E402


def _brute(s, y):
    num = den = 0.0
    for i, j in itertools.combinations(range(len(y)), 2):
        if y[i] == y[j]:
            continue
        den += 1
        hi, lo = (i, j) if y[i] > y[j] else (j, i)
        num += 1.0 if s[hi] > s[lo] else 0.5 if s[hi] == s[lo] else 0.0
    return num / den


def test_hand_example():
    # y: 1, 3, 3, 10 -> comparable pairs: (1,3)x2, (1,10), (3,10)x2 = 5. Scores 0.1, 0.5, 0.2, 0.5:
    # (1,3a) conc, (1,3b) conc, (1,10) conc, (3a,10) tie 0.5, (3b,10) conc -> 4.5 / 5.
    assert harrell_c(np.array([0.1, 0.5, 0.2, 0.5]), np.array([1, 3, 3, 10])) == pytest.approx(0.9)


def test_perfect_reverse_and_constant():
    y = np.array([1, 2, 5, 9])
    assert harrell_c(y * 2.0, y) == 1.0
    assert harrell_c(-y * 1.0, y) == 0.0
    assert harrell_c(np.ones(4), y) == 0.5


@pytest.mark.parametrize("seed", range(5))
def test_matches_brute_force_with_ties_and_chunking(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(1, 30, 300).astype(float)
    s = np.round(rng.normal(size=300) + 0.05 * y, 1)  # many score ties
    assert harrell_c(s, y, chunk=37) == pytest.approx(_brute(s, y), abs=1e-12)


def test_refuses_infinity():
    with pytest.raises(ValueError):
        harrell_c(np.array([1.0, np.inf]), np.array([1.0, 2.0]))


def test_file_path_end_to_end(tmp_path, capsys):
    rng = np.random.default_rng(0)
    cells, months = np.arange(1, 201), [457, 458]
    truth = pd.DataFrame(
        [(m, c, *rng.integers(0, 5, 3) * (rng.random(3) < 0.3)) for m in months for c in cells],
        columns=["month_id", "priogrid_id", "lr_sb_best", "lr_ns_best", "lr_os_best"],
    )
    rows = []
    for o, m in enumerate(months):
        for t in ("sb", "ns", "os"):
            y = truth.loc[truth.month_id == m, f"lr_{t}_best"].to_numpy()
            for col, score in ((f"lr_{t}_best", y + 0.0), (f"by_{t}_best", -y + 0.0)):
                d = np.repeat(score[:, None], 16, axis=1).astype(np.float32)
                r = pd.DataFrame(d, columns=[f"draw_{k:02d}" for k in range(16)])
                r.insert(0, "target", col)
                r.insert(0, "priogrid_id", cells)
                r.insert(0, "month_id", m)
                r.insert(0, "origin_index", o)
                r["mean"] = d.mean(axis=1).astype(np.float64)
                rows.append(r)
    pd.concat(rows).to_parquet(tmp_path / "step1_predictions.parquet")
    truth.to_parquet(tmp_path / "step1_truth.parquet")
    assert main([str(tmp_path), "--out", str(tmp_path / "r.csv")]) == 0
    r = pd.read_csv(tmp_path / "r.csv")
    assert len(r) == 2 * 3 * 2
    assert (r.loc[r.column == "body", "C"] == 1.0).all()  # score = truth
    assert (r.loc[r.column == "gate", "C"] == 0.0).all()  # score = -truth
