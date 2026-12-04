"""Tests for compare_arms.py: month mean, Welch interval by hand, pairing, missing seeds."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from compare_arms import main, seed_means, table, welch_interval  # noqa: E402


def _write(d: Path, arm: str, seed: int, c_by_month: dict[tuple[str, str], list[float]]):
    rows = [
        {"target": t, "column": col, "month_id": 457 + i, "C": c}
        for (t, col), cs in c_by_month.items()
        for i, c in enumerate(cs)
    ]
    pd.DataFrame(rows).to_csv(d / f"{arm}_seed{seed}.csv", index=False)


def test_the_seed_value_is_the_unweighted_month_mean(tmp_path):
    _write(tmp_path, "ranker", 42, {("sb", "body"): [0.5, 0.7, 0.9]})
    sm = seed_means(tmp_path)
    assert sm["C"].item() == pytest.approx(0.7) and sm["months"].item() == 3


def test_welch_interval_matches_the_textbook_formula():
    a = np.array([0.60, 0.62, 0.61, 0.65, 0.59])
    b = np.array([0.68, 0.66, 0.70, 0.71, 0.64])
    d, lo, hi = welch_interval(a, b)
    va, vb = a.var(ddof=1) / 5, b.var(ddof=1) / 5
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / 4 + vb**2 / 4)
    q = stats.t.ppf(0.975, df)
    assert d == pytest.approx(b.mean() - a.mean())
    assert lo == pytest.approx(d - q * se, rel=1e-10) and hi == pytest.approx(
        d + q * se, rel=1e-10
    )


def test_the_difference_is_ranker_minus_counter_and_paired_by_seed(tmp_path):
    for s, (c, r) in zip([42, 43, 44], [(0.60, 0.70), (0.62, 0.61), (0.64, 0.74)]):
        _write(tmp_path, "counter", s, {("sb", "body"): [c], ("sb", "gate"): [0.5]})
        _write(tmp_path, "ranker", s, {("sb", "body"): [r], ("sb", "gate"): [0.5]})
    tab, paired, missing = table(seed_means(tmp_path), [42, 43, 44])
    assert tab["diff"].item() == pytest.approx(
        np.mean([0.70, 0.61, 0.74]) - np.mean([0.60, 0.62, 0.64])
    )
    assert paired.set_index("seed")["ranker_minus_counter"].to_dict() == pytest.approx(
        {42: 0.10, 43: -0.01, 44: 0.10}
    )
    assert missing == []
    assert tab["counter_gate_mean"].item() == pytest.approx(0.5)


def test_a_failed_seed_is_named_and_left_out_of_the_pairing(tmp_path):
    for s in (42, 43, 44):
        _write(tmp_path, "counter", s, {("sb", "body"): [0.6 + s / 1000]})
    for s in (42, 44):
        _write(tmp_path, "ranker", s, {("sb", "body"): [0.7]})
    tab, paired, missing = table(seed_means(tmp_path), [42, 43, 44])
    assert missing == ["ranker seed 43"]
    assert sorted(paired["seed"]) == [42, 44]
    assert tab["ranker_body_n"].item() == 2 and tab["counter_body_n"].item() == 3


def test_files_with_other_names_are_ignored_and_main_runs(tmp_path, capsys):
    (tmp_path / "notes.csv").write_text("x\n1\n")
    for s in (42, 43):
        _write(tmp_path, "counter", s, {("sb", "body"): [0.6, 0.62]})
        _write(tmp_path, "ranker", s, {("sb", "body"): [0.7, 0.66]})
    assert main([str(tmp_path), "--seeds", "42", "43"]) == 0
    assert "failed or missing: none" in capsys.readouterr().out
