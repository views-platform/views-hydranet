"""Known answers for the exam of PREREGISTRATION_1.md: errors, reality, measures, decision."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "2026-12-24_scaling_plan")]
import decide  # noqa: E402
import forecasts as fc  # noqa: E402
import measures as ms  # noqa: E402
import scoring  # noqa: E402  the plain versions used on 2026-12-24

N_ROWS, N_COLS = 40, 50
GRID = np.array(
    [r * 720 + c + 1 for r in range(100, 100 + N_ROWS) for c in range(300, 300 + N_COLS)]
)
N = len(GRID)


def nb_forecast(seed=0):
    rng = np.random.default_rng(seed)
    p = np.clip(rng.beta(0.15, 3, N), 1e-6, 0.95)
    sizes = fc.NegativeBinomialSizes(np.exp(rng.normal(1, 1, N)), np.exp(rng.normal(-1, 1, N)))
    return fc.Forecast(p, sizes, np.arange(N))


def history_forecast(seed=0):
    rng = np.random.default_rng(seed)
    rate = np.where(rng.random(N) < 0.2, rng.beta(0.5, 1, N), 0)
    history = (rng.random((36, N)) < rate) * rng.integers(1, 40, (36, N))
    history[:, 7] = 5  # one cell with deaths in every month
    return fc.Forecast(
        (history > 0).mean(axis=0), fc.RecordedSizes(history), np.arange(N)
    ), history


BOTH = [nb_forecast(), history_forecast()[0]]


@pytest.mark.parametrize("f", BOTH, ids=["model", "history"])
@pytest.mark.parametrize("k", [1, 0.33, 0.67, 1.5, 3])
def test_draws_and_reality_follow_the_exact_chances(f, k):
    f = fc.with_error(f, "too large", k, GRID, None) if k != 1 else f
    rng = np.random.default_rng(1)
    s = 4000
    cell, size = f.draws(s, rng)
    real = [fc.reality([f], fc.blocks(GRID), 0.3, rng)[0] for _ in range(1500)]
    for level in (1, 2, 5, 20):
        exact = f.chance(level).sum()
        assert (size >= level).sum() / s == pytest.approx(exact, rel=0.02)
        per = np.array([(y >= level).sum() for _, y in real])
        assert abs(per.mean() - exact) <= 4 * per.std() / np.sqrt(len(per)) + 1e-9
    some = f.chance(5)
    drawn = np.bincount(cell[size >= 5], minlength=N) / s
    assert np.abs(drawn - some).max() < 5 * np.sqrt(0.25 / s)


def test_sizes_far_out_in_the_tail_and_with_tiny_spread():
    f = fc.NegativeBinomialSizes([3.0, 50.0], [1e-4, 0.5])
    rng, cell = np.random.default_rng(0), np.repeat([0, 1], 200_000)
    size = f.draw(cell, rng)
    for c, x in ((0, 10_000), (1, 200)):
        assert (size[cell == c] >= x).mean() == pytest.approx(
            f.at_least(x, np.array([c]))[0], rel=0.05
        )
    assert f.at_least(10_000, np.array([0]))[0] == pytest.approx(
        0.08, abs=0.01
    )  # known, 22 December


def test_recorded_sizes_are_the_cells_own_months():
    f, history = history_forecast()
    own = np.array([(history[:, c] >= 12).mean() for c in range(N)])
    np.testing.assert_allclose(f.chance(12), own, atol=1e-12)


@pytest.mark.parametrize("f", BOTH, ids=["model", "history"])
def test_each_error_does_what_its_name_says_and_nothing_else(f):
    rng, total = np.random.default_rng(0), f.p.sum()
    make = lambda e, s: fc.with_error(f, e, s, GRID, rng)  # noqa: E731
    for error in ("too rare", "too often"):
        for k in fc.ERRORS[error]:
            g = make(error, k)
            assert g.p.sum() == pytest.approx(k * total, rel=1e-6)
            assert (np.diff(g.p[np.argsort(f.p, kind="stable")]) >= -1e-12).all()  # same order
            assert g.take is f.take and g.k == 1
    for error in ("too small", "too large"):
        g = make(error, fc.ERRORS[error][1])
        assert g.p is f.p and g.k == fc.ERRORS[error][1]
    for share in fc.ERRORS["wrong cells"]:
        g = make("wrong cells", share)
        np.testing.assert_array_equal(np.sort(g.p), np.sort(f.p))
        np.testing.assert_array_equal(g.p, f.p[g.take])  # chance and sizes move together
        assert (g.take != np.arange(N)).mean() == pytest.approx(share, abs=0.001)
    for share in fc.ERRORS["wrong sizes"]:
        g = make("wrong sizes", share)
        can = f.p > 0
        assert g.p is f.p and (g.take[can] != np.flatnonzero(can)).mean() == pytest.approx(
            share, abs=0.01
        )
        assert can[g.take[can]].all()
    for b in fc.ERRORS["too flat"]:
        g = make("too flat", b)
        assert g.p.sum() == pytest.approx(total, rel=1e-6)
        free = (f.p > 0) & (f.p < 1)
        x, z = (np.log(q[free] / (1 - q[free])) for q in (f.p, g.p))
        np.testing.assert_allclose(np.polyfit(x, z, 1)[0], b, rtol=1e-6)
    assert make("no deaths", None).p.sum() == 0


def test_wrong_place_moves_east_and_keeps_the_total():
    f = nb_forecast()
    for n in (1, 3):
        g = fc.with_error(f, "wrong place", n, GRID, None)
        column = (GRID - 1) % 720
        inside = column >= 300 + n
        np.testing.assert_array_equal(g.take[inside], np.arange(N)[inside] - n)
        np.testing.assert_array_equal(g.take[~inside], np.arange(N)[~inside])
        assert g.p.sum() == pytest.approx(f.p.sum(), rel=1e-6)


def test_no_move_across_the_edge_of_the_map():
    grid = np.array(
        [719, 720, 721, 722]
    )  # the last two cells of one row, the first two of the next
    f = fc.Forecast(
        np.full(4, 0.5), fc.NegativeBinomialSizes(np.ones(4), np.ones(4)), np.arange(4)
    )
    g = fc.with_error(f, "wrong place", 1, grid, None)
    np.testing.assert_array_equal(g.take, [0, 0, 2, 2])


def test_shared_luck_is_within_blocks_and_months():
    f, block = nb_forecast(), fc.blocks(GRID)
    assert block.max() + 1 == 20
    f = fc.Forecast(np.full(N, 0.2), f.sizes, f.take)

    def spread(rho):
        rng, sums = np.random.default_rng(0), []
        for _ in range(200):
            real = fc.reality([f, f], block, rho, rng)
            sums.append([np.bincount(block[c], minlength=20) for c, _ in real])
        sums = np.array(sums) - 20.0  # 100 cells x 0.2
        return sums.var() / 16, (sums[:, 0] * sums[:, 1]).mean() / 16

    alone, shared = spread(0.0), spread(0.3)
    assert alone[0] == pytest.approx(1, abs=0.1) and abs(alone[1]) < 0.1
    assert shared[0] > 5 and shared[1] > 4


@pytest.mark.parametrize("f", BOTH, ids=["model", "history"])
@pytest.mark.parametrize("s", [16, 128])
def test_measures_equal_the_plain_versions(f, s):
    rng, active = np.random.default_rng(3), np.random.default_rng(4).random(N) < 0.3
    hit, y = fc.reality([f], fc.blocks(GRID), 0.1, rng)[0]
    full = np.zeros(N)
    full[hit] = y
    d = ms.Draws(*f.draws(s, rng), s, N, active)
    cube = np.zeros((N, s))
    for c in np.unique(d.cell):
        x = d.size[d.cell == c]
        cube[c, : len(x)] = x
    np.testing.assert_allclose(d.mean, cube.mean(axis=1))
    for level in (1, 3, 10):
        now = hit[y >= level]
        for chance, made in (
            ((cube >= level).mean(axis=1), d.chances(level)),
            (f.chance(level), ms.Chances(f.chance(level), active)),
        ):
            event = full >= level
            assert made.ap(now) == pytest.approx(scoring.ap_star(event, chance), rel=1e-9)
            plain = scoring.reliability(chance, event, rng, repeats=1)
            assert made.brier(now) == pytest.approx(plain["brier"], rel=1e-9)
            assert made.mcb(now) == pytest.approx(plain["mcb"], rel=1e-7, abs=1e-12)
            np.testing.assert_allclose(
                made.expected, [chance.sum(), chance[active].sum(), chance[~active].sum()]
            )
        plain = scoring.threshold_crps(cube, full, level).mean()
        assert d.crps(hit, y, level) == pytest.approx(plain, rel=1e-9)
    q = np.quantile(cube, 0.99, axis=1)
    gap = full - q
    assert d.qs99(hit, y) == pytest.approx(
        np.where(gap >= 0, 0.99 * gap, -0.01 * gap).mean(), rel=1e-9
    )
    assert ms.Pairs(y).resolution(d.mean[hit]) == scoring.resolution(full, cube.mean(axis=1))[2]


def test_places_are_even_when_right_and_shift_when_sizes_are_wrong():
    f, rng = nb_forecast(), np.random.default_rng(0)
    real = [fc.reality([f], fc.blocks(GRID), 0.0, rng)[0] for _ in range(60)]
    hit, y = (np.concatenate(x) for x in zip(*real))
    right = ms.places(f, hit, y, rng)
    assert right.mean() == pytest.approx(0.5, abs=0.01) and ms.uneven(right) < 0.02
    large = ms.places(fc.with_error(f, "too large", 3.0, GRID, None), hit, y, rng)
    small = ms.places(fc.with_error(f, "too small", 0.33, GRID, None), hit, y, rng)
    assert large.mean() < 0.4 and small.mean() > 0.6


def test_no_deaths_at_all_can_be_scored():
    d = ms.Draws(np.array([], int), np.array([]), 16, N, np.zeros(N, bool))
    hit, y = np.array([3, 9]), np.array([2.0, 50.0])
    assert d.crps(hit, y, 1) == pytest.approx(50 / N)
    assert d.chances(1).brier(hit) == pytest.approx(2 / N)
    assert d.chances(1).ap(hit) == pytest.approx(0, abs=1e-9)
    assert d.qs99(hit, y) == pytest.approx(0.99 * 52 / N)


# ---- the decision rule of section 8 ----


def table(share):
    """A result table in which `share(measure, error, source, step)` gives the win share."""
    rows = [
        ("sb", "any", "clustered", source, step, m, e, s, share(m, e, source, step))
        for source in ("S1", "S2")
        for step in decide.STEPS
        for m in ("AP|exact", "CRPS|16", "COUNT|exact", "MCB|16", "PLACE|exact")
        for e in decide.ALL_ERRORS
        for s in (("strong",) if e == "no deaths" else ("weak", "strong"))
    ]
    names = ["type", "level", "reality", "source", "step", "measure", "error", "strength", "share"]
    return pd.DataFrame(rows, columns=names)


def test_words_for_win_shares():
    got = [decide.word(x) for x in (1, 0.95, 0.945, 0.655, 0.65, 0.5, 0.355, 0.35, 0)]
    assert got == ["sees it"] * 2 + ["sees it sometimes"] * 2 + ["blind"] * 3 + ["misleading"] * 2


def test_the_smallest_covering_set_is_found():
    sees = {
        "AP|exact": {"wrong place", "wrong cells", "too flat", "no deaths"},
        "COUNT|exact": {"too rare", "too often"},
        "CRPS|16": {"no deaths"},
    }
    got = decide.judge(table(lambda m, e, *_: 1.0 if e in sees.get(m, ()) else 0.5), "sb", "any")
    assert got["judgeable"] and set(got["set"]) == {"AP|exact", "COUNT|exact"}


def test_misleading_anywhere_removes_a_measure():
    def share(m, e, source, step):
        if m == "CRPS|16":  # sees everything, but is once misleading
            return 0.2 if (e, source, step) == ("too rare", "S2", 36) else 1.0
        return 0.5

    got = decide.judge(table(share), "sb", "any")
    assert "CRPS|16" in got["out"] and not got["judgeable"]
    assert set(got["uncovered"]) == set(decide.required("any"))


def test_misleading_on_a_weak_error_or_on_place_for_a_count_does_not_remove():
    def share(m, e, source, step):
        return 0.1 if m == "COUNT|exact" and e == "wrong place" else 0.5

    assert "COUNT|exact" not in decide.judge(table(share), "sb", "any")["out"]
    assert (
        "AP|exact"
        in decide.judge(
            table(lambda m, e, *_: 0.1 if (m, e) == ("AP|exact", "wrong place") else 0.5),
            "sb",
            "any",
        )["out"]
    )


def test_seen_in_four_of_six_months_is_not_covered():
    def share(m, e, source, step):
        return 1.0 if m == "CRPS|16" and not (source == "S1" and step in (1, 6)) else 0.5

    got = decide.judge(table(share), "sb", "any")
    assert not got["judgeable"] and "too rare" in got["uncovered"]
    five = decide.judge(
        table(lambda m, e, s, t: 1.0 if m == "CRPS|16" and (s, t) != ("S1", 1) else 0.5),
        "sb",
        "any",
    )
    assert five["judgeable"] and five["set"] == ["CRPS|16"]


def test_diagnostics_never_enter_a_set_and_a_count_alone_cannot_pick():
    only = lambda name: table(lambda m, e, *_: 1.0 if m == name else 0.5)  # noqa: E731
    assert not decide.judge(only("PLACE|exact"), "sb", "any")["judgeable"]
    assert not decide.judge(only("COUNT|exact"), "sb", "any")["judgeable"]


def test_size_errors_are_required_only_above_any_deaths():
    assert "too small" not in decide.required("any") and "too small" in decide.required("p50")
    assert len(decide.required("p50")) == 9 and len(decide.required("any")) == 6


def test_a_gap_in_the_table_is_an_error():
    full = table(lambda *_: 0.5)
    strong = full.index[full.strength == "strong"]
    for lost in (strong[:1], full.index[full.error == "too flat"]):
        with pytest.raises(ValueError):
            decide.judge(full.drop(lost), "sb", "any")


def test_a_size_error_can_remove_a_measure_at_any_deaths():
    got = decide.judge(
        table(lambda m, e, *_: 0.1 if (m, e) == ("CRPS|16", "too small") else 0.5), "sb", "any"
    )
    assert "CRPS|16" in got["out"]


# ---- the runner ----


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """One whole unit on a small grid with 30 realities and 3 start months, through the real code."""
    import json

    import exam

    work = tmp_path_factory.mktemp("work")
    f, history = history_forecast()
    model = nb_forecast()
    shape = (3, 6, 3, N)
    np.save(work / "p.npy", np.broadcast_to(model.p, shape).astype(np.float32))
    np.save(work / "log_mu.npy", np.broadcast_to(np.log(model.sizes.mu), shape).astype(np.float32))
    theta = np.broadcast_to(np.log(model.sizes.theta), shape).astype(np.float32)
    np.save(work / "log_theta.npy", theta)
    np.save(work / "history.npy", np.broadcast_to(history, (3, 3, 36, N)))
    np.save(work / "grid.npy", GRID)
    levels = {t: {"any": 1, "p50": 3, "p80": 9, "p95": 30} for t in exam.TYPES}
    (work / "levels.json").write_text(json.dumps(levels))
    (work / "strength.json").write_text(json.dumps({t: {"rho": 0.1} for t in exam.TYPES}))
    old = exam.REPEATS, exam.STARTS
    exam.REPEATS, exam.STARTS = 30, 3
    for source in ("S1", "S2"):
        exam._unit((str(work), source, "clustered", 0, 0))
    yield exam, work
    exam.REPEATS, exam.STARTS = old


@pytest.mark.parametrize("source", ["S1", "S2"])
def test_a_whole_unit_gives_the_known_answers(tiny, source):
    exam, work = tiny
    with np.load(work / "scores" / f"{source}_clustered_sb_1.npz") as f:
        scores, recorded, expects = f["scores"], f["recorded"], f["expects"]
    columns = exam.measure_names()

    def share(m, how, level, name):
        c = columns.index((m, how, level))
        pair = scores[:, 0, c], scores[:, exam.NAMES.index(name), c]
        return exam.win_share(*pair, m == "AP")

    for name in ("too rare|strong", "too often|strong", "too small|strong", "too large|strong"):
        assert share("AP", "exact", "any", name) == 0.5  # the order of cells is untouched
    assert share("COUNT", "exact", "any", "too rare|strong") == 1
    total = expects.sum(axis=1)[:, 0]
    assert total[2 + exam.WRONG.index(("wrong cells", "strong"))] == pytest.approx(
        total[0], rel=1e-4
    )
    assert share("AP", "exact", "any", "wrong cells|strong") == 1
    assert share("CRPS", "128", "any", "no deaths|strong") == 1
    assert share("BRIER", "exact", "any", "no deaths|strong") == 1
    failed = [b for b in exam._controls(scores, recorded, expects, columns) if b[:2] != "C2"]
    assert not failed  # C2 needs all 200 realities


def test_controls_notice_what_they_guard(tiny):
    exam, work = tiny
    with np.load(work / "scores" / "S1_clustered_sb_1.npz") as f:
        good = {k: f[k] for k in ("scores", "recorded", "expects")}
    columns = exam.measure_names()

    def failures(change):
        now = {k: v.copy() for k, v in good.items()}
        change(now)
        return {b[:2] for b in exam._controls(**now, columns=columns)} - {"C2"}

    crps, exact = columns.index(("CRPS", "16", "any")), columns.index(("AP", "exact", "any"))
    assert failures(lambda d: d["scores"].__setitem__((3, 2, crps), 9.0)) == {"C1"}
    assert failures(lambda d: d["expects"].__setitem__((3, 0, 0), 0.0)) == {"C3"}
    assert failures(lambda d: d.__setitem__("recorded", d["recorded"] * 1.5)) == {"C4"}
    now = good["scores"].copy()
    now[0, 1, exact] += 0.1
    said = exam._controls(now, good["recorded"], good["expects"], columns)
    assert any(b.startswith("C2") and "AP|exact any" in b for b in said)


def test_a_missing_value_is_a_loss_and_a_tie_is_half():
    import exam

    nan = np.nan
    assert exam.win_share(np.array([1, 2, nan, 3]), np.array([2, 2, 1, nan]), False) == 0.375
    assert exam.win_share(np.array([1.0]), np.array([2.0]), True) == 0
    assert exam.win_share(np.array([np.inf]), np.array([np.inf]), False) == 0.5
    assert exam.win_share(np.array([0.3]), np.array([0.1 + 0.2]), False) == 0.5  # rounding only
