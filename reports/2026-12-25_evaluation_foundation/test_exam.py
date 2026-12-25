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
        plain = scoring.threshold_crps(cube, full, level - 1).mean()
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
    assert d.crps(hit, y, 1) == pytest.approx(52 / N)
    assert d.crps(np.array([3]), np.array([1.0]), 1) == pytest.approx(1 / N)  # one death counts
    assert d.crps(np.array([3]), np.array([1.0]), 2) == 0
    assert d.chances(1).brier(hit) == pytest.approx(2 / N)
    assert d.chances(1).ap(hit) == pytest.approx(0, abs=1e-9)
    assert d.qs99(hit, y) == pytest.approx(0.99 * 52 / N)


# ---- the decision rule of section 8 ----


def table(share, measures=("AP|exact", "CRPS|16", "COUNT|exact", "COUNT-A|exact", "MCB|16")):
    """A result table in which `share(measure, error, source, step, strength)` is the win share."""
    rows = [
        ("sb", "any", "clustered", source, step, m, e, s, share(m, e, source, step, s))
        for source in ("S1", "S2")
        for step in decide.STEPS
        for m in measures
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


def test_misleading_anywhere_removes_a_measure_also_on_a_weak_error():
    for strength in ("weak", "strong"):

        def share(m, e, source, step, s, strength=strength):
            if m == "CRPS|16":  # sees everything, but is once misleading
                return 0.35 if (e, source, step, s) == ("too rare", "S2", 36, strength) else 1.0
            return 0.5

        got = decide.judge(table(share), "sb", "any")
        assert got["out"] == {"CRPS|16": [f"too rare|{strength}"]} and not got["judgeable"]
        assert set(got["uncovered"]) == set(decide.required("any"))


def test_a_total_is_neither_judged_on_nor_able_to_cover_which_cells_are_right():
    low = lambda name: table(lambda m, e, *_: 0.1 if (m, e) == (name, "wrong place") else 0.5)  # noqa: E731
    assert "COUNT|exact" not in decide.judge(low("COUNT|exact"), "sb", "any")["out"]
    for name in ("AP|exact", "COUNT-A|exact", "MCB|16"):
        assert name in decide.judge(low(name), "sb", "any")["out"]
    all_seen = table(lambda m, e, *_: 1.0 if m == "COUNT|exact" else 0.5)
    got = decide.judge(all_seen.assign(level="p80"), "sb", "p80")["covers"]["COUNT|exact"]
    assert set(got) == {"too rare", "too often", "too small", "too large", "no deaths"}


def test_between_equal_sets_the_fao_measure_then_the_fewest_draws_then_the_highest_share():
    names = ("AP|16", "BRIER|128", "CRPS|16", "CRPS|128")
    full = table(lambda *_: 1.0, names)
    assert decide.judge(full, "sb", "any")["set"] == ["CRPS|16"]
    assert decide.judge(full[full.measure != "CRPS|16"], "sb", "any")["set"][0].endswith("|128")
    two = full[full.measure.isin(["BRIER|128", "CRPS|128"])].copy()
    two.loc[two.measure == "BRIER|128", "share"] = 0.97
    assert decide.judge(two, "sb", "any")["set"] == ["CRPS|128"]


def test_a_measure_without_a_level_never_makes_a_level_judgeable():
    one = table(lambda *_: 1.0, ("CRPS|16",)).assign(level="none", measure="BRIER|16")
    both = pd.concat([one, table(lambda *_: 0.5)])
    assert not decide.judge(both, "sb", "any")["judgeable"]


def test_nothing_is_decided_when_a_control_failed(tmp_path):
    table(lambda *_: 1.0).to_csv(tmp_path / "win_shares.csv", index=False)
    (tmp_path / "controls.txt").write_text("C1: something\n")
    with pytest.raises(SystemExit, match="VOID"):
        decide.main(str(tmp_path / "win_shares.csv"), str(tmp_path / "out.json"))
    assert not (tmp_path / "out.json").exists()


def test_seen_in_four_of_six_months_is_not_covered():
    def share(m, e, source, step, _):
        return 1.0 if m == "CRPS|16" and not (source == "S1" and step in (1, 6)) else 0.5

    got = decide.judge(table(share), "sb", "any")
    assert not got["judgeable"] and "too rare" in got["uncovered"]
    five = decide.judge(
        table(lambda m, e, s, t, _: 1.0 if m == "CRPS|16" and (s, t) != ("S1", 1) else 0.5),
        "sb",
        "any",
    )
    assert five["judgeable"] and five["set"] == ["CRPS|16"]


def test_a_measure_of_honest_numbers_alone_cannot_pick():
    only = table(lambda m, e, *_: 1.0 if m == "MCB|16" else 0.5)
    got = decide.judge(only, "sb", "any")
    assert not got["judgeable"] and not got["uncovered"]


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
    """One whole unit on a small grid with 30 realities and 3 start months, in the real code."""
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
    exam.REPEATS, exam.STARTS = old
    return exam, work


@pytest.mark.parametrize("source", ["S1", "S2"])
def test_a_whole_unit_gives_the_known_answers(tiny, source):
    exam, work = tiny
    with np.load(work / "scores" / f"{source}_clustered_sb_1.npz") as f:
        scores, recorded, expects = f["scores"], f["recorded"], f["expects"]
        shares_luck = f["rho"]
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
    assert shares_luck == pytest.approx(0.1)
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

    crps = columns.index(("CRPS", "16", "any"))
    assert failures(lambda d: d["scores"].__setitem__((3, 2, crps), 9.0)) == {"C1"}
    assert failures(lambda d: d["expects"].__setitem__((3, 0, 0), 0.0)) == {"C3"}
    assert failures(lambda d: d.__setitem__("recorded", d["recorded"] * 1.5)) == {"C4"}


def test_a_missing_value_is_a_loss_and_a_tie_is_half():
    import exam

    nan = np.nan
    assert exam.win_share(np.array([1, 2, nan, 3]), np.array([2, 2, 1, nan]), False) == 0.375
    assert exam.win_share(np.array([1.0]), np.array([2.0]), True) == 0
    assert exam.win_share(np.array([np.inf]), np.array([np.inf]), False) == 0.5
    assert exam.win_share(np.array([0.3]), np.array([0.1 + 0.2]), False) == 0.5  # rounding only


def test_the_weakest_strength_that_is_enough_is_chosen():
    import exam

    made = {0.0: 1.0, 0.01: 2.5, 0.02: 4.0, 0.05: 9.0}
    assert exam.strong_enough(made, 3.4) == 0.02 and exam.strong_enough(made, 0.5) == 0.0
    with pytest.raises(ValueError):
        exam.strong_enough(made, 9.5)


def certain(cells, size, n):
    """A forecast that says for sure `size` deaths in `cells` and none elsewhere."""
    history = np.zeros((1, n))
    history[0, cells] = size
    return fc.Forecast((history > 0).mean(axis=0), fc.RecordedSizes(history), np.arange(n))


def test_the_scores_of_two_start_months_worked_out_by_hand():
    import exam

    n, levels = 10, [1.0, 3.0, 5.0, 50.0]
    # cells 0-4 had deaths in the last 12 months in the first start month, cells 0-1 in the second
    active = [np.arange(n) < 5, np.arange(n) < 2]
    real = [(np.array([0, 1, 7]), np.array([4.0, 4, 4])), (np.array([2]), np.array([60.0]))]
    months = [certain([0, 1, 2, 8, 9], 4, n), certain([2, 3], 20, n)]
    hits = [[c[y >= v] for v in levels] for c, y in real]
    exact = [[ms.Chances(f.chance(v), a) for v in levels] for f, a in zip(months, active)]
    pairs, rng = [ms.Pairs(y) for _, y in real], np.random.default_rng(0)
    row = exam._score("given", months, exact, real, hits, pairs, active, levels, rng)
    got = dict(zip(exam.measure_names(), row))
    for how in ("16", "128", "exact"):
        # any deaths: 5 + 2 cells expected, 3 + 1 recorded; busy cells 3 + 0 against 2 + 0
        assert got["COUNT", how, "any"] == pytest.approx(np.log(7 / 4))
        assert got["COUNT-A", how, "any"] == pytest.approx(np.log(3 / 2))
        assert got["COUNT-Q", how, "any"] == pytest.approx(np.log(4 / 2))
        assert got["BRIER", how, "any"] == pytest.approx((4 / 10 + 1 / 10) / 2)
        # 50 deaths: only the second month has an event, and nobody expects one
        assert got["COUNT", how, "p95"] == np.inf and np.isnan(got["COUNT-A", how, "p95"])
        assert got["AP", how, "p95"] == pytest.approx(0, abs=1e-9)
        # 5 deaths: the first month has no event and is left out of AP, not counted as 0
        second = exact[1][2].ap(hits[1][2])
        assert second > 0.3 and got["AP", how, "p80"] == pytest.approx(second)
    for how in ("16", "128"):
        # month 1 misses by 4 in three cells and by 4 in cell 7; month 2 by 40 and by 20
        assert got["CRPS", how, "any"] == pytest.approx((4 * 4 / 10 + 60 / 10) / 2)
        assert got["MCR", how, "none"] == pytest.approx(1 - 60 / 72)
        assert got["QS99", how, "none"] == pytest.approx(
            ((3 * 0.04 + 0.99 * 4) / 10 + (0.99 * 40 + 0.2) / 10) / 2
        )


def test_the_known_forecasts_are_read_from_the_right_month_and_type(tmp_path):
    import exam

    n, shape = 6, (3, 6, exam.STARTS, 6)
    number = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    np.save(tmp_path / "p.npy", number / 1e5)
    np.save(tmp_path / "log_mu.npy", number / 1e4)
    np.save(tmp_path / "log_theta.npy", -number / 1e4)
    history = np.zeros((3, exam.STARTS, 36, n), np.float32)
    history[1, 4, 23, 0] = 7  # 13 months ago: not among the last 12
    history[1, 4, 24, 1] = 9  # 12 months ago
    np.save(tmp_path / "history.npy", history)
    model, active = exam.right_forecasts(tmp_path, "S1", 1, 5)
    np.testing.assert_allclose(model[4].p, number[1, 5, 4] / 1e5, rtol=1e-5)
    np.testing.assert_allclose(np.log(model[4].sizes.mu), number[1, 5, 4] / 1e4, rtol=1e-5)
    np.testing.assert_allclose(np.log(model[4].sizes.theta), -number[1, 5, 4] / 1e4, rtol=1e-5)
    assert active[4].tolist() == [False, True] + [False] * 4 and not active[3].any()
    past, _ = exam.right_forecasts(tmp_path, "S2", 1, 5)
    np.testing.assert_allclose(past[4].p, [1 / 36, 1 / 36, 0, 0, 0, 0])
    assert past[4].chance(8)[:2].tolist() == [0, pytest.approx(1 / 36)]


def test_prepare_saves_the_scaled_forecast_of_each_month(tmp_path):
    import json

    import exam
    import scaling

    rng, cells, origins = np.random.default_rng(0), np.array([5, 6, 9]), range(335, 348)
    record = tmp_path / "record"
    record.mkdir()
    np.savez(record / "cells.npz", priogrid_id=cells)
    kept = {}
    for o in origins:
        for t in range(16):
            kept[o, t] = {
                k: rng.normal(m, 0.3, (36, 3, 3)).astype(np.float32)
                for k, m in (("logit_gate", -3), ("log_mu", 1), ("log_theta", -2))
            }
            np.savez(record / f"origin{o}_t{t}.npz", **kept[o, t])
    months = np.arange(400, 505)
    frame = pd.DataFrame(
        [(m, c) for m in months for c in cells], columns=["month_id", "priogrid_id"]
    )
    for k, name in enumerate(exam.SAVED.values()):
        frame[name] = frame.month_id * 10.0 + frame.priogrid_id + 1000 * k
    frame.to_parquet(tmp_path / "deaths.parquet")
    exam.prepare(str(record), str(tmp_path / "deaths.parquet"), str(tmp_path / "work"))
    saved = {k: np.load(tmp_path / "work" / f"{k}.npy") for k in ("p", "log_mu", "log_theta")}
    fits = json.loads((HERE.parent / "2026-12-24_scaling_plan" / "fits_frozen.json").read_text())[
        "lr_ns_best"
    ]
    k, h, i = 1, 3, 5  # ns, forecast month 18, origin 340
    of = lambda name: np.stack([kept[340, t][name][17, k] for t in range(16)]).astype(float)  # noqa: E731
    gate = (1 / (1 + np.exp(-of("logit_gate")))).mean(axis=0)
    want = scaling.scaled_gate(
        np.log(gate / (1 - gate)), np.array(fits["gate"][17]), fits["centres"][0]
    )
    np.testing.assert_allclose(saved["p"][k, h, i], want, rtol=1e-5)
    a, b, c = fits["body"][17]
    mu = of("log_mu").mean(axis=0)
    np.testing.assert_allclose(
        saved["log_mu"][k, h, i], mu + a + b * (mu - fits["centres"][1]), rtol=1e-4
    )
    np.testing.assert_allclose(
        saved["log_theta"][k, h, i], of("log_theta").mean(axis=0) + c, rtol=1e-4
    )
    history = np.load(tmp_path / "work" / "history.npy")  # origin 340: last known month 461
    assert history[k, i, -1].tolist() == [5615, 5616, 5619]
    assert history[k, i, 0].tolist() == [5265, 5266, 5269]
    assert np.load(tmp_path / "work" / "first.npy")[k, i].tolist() == [5625, 5626, 5629]


def test_strength_finds_the_shared_luck_that_was_planted(tmp_path):
    import json

    import exam

    f, shape = nb_forecast(), (3, 6, exam.STARTS, N)
    for name, v in (
        ("p", f.p),
        ("log_mu", np.log(f.sizes.mu)),
        ("log_theta", np.log(f.sizes.theta)),
    ):
        np.save(tmp_path / f"{name}.npy", np.broadcast_to(v, shape).astype(np.float32))
    np.save(tmp_path / "history.npy", np.zeros((3, exam.STARTS, 36, N), np.float32))
    np.save(tmp_path / "grid.npy", GRID)
    first = np.zeros((3, exam.STARTS, N))
    for k, rho in enumerate((0.0, 0.05, 0.2)):
        real = fc.reality([f] * exam.STARTS, fc.blocks(GRID), rho, np.random.default_rng(k))
        for i, (c, y) in enumerate(real):
            first[k, i, c] = y
    np.save(tmp_path / "first.npy", first)
    exam.strength(str(tmp_path))
    got = [v["rho"] for v in json.loads((tmp_path / "strength.json").read_text()).values()]
    assert got[0] <= 0.02 and 0.03 <= got[1] <= 0.1 and got[2] >= 0.1


def fake_scores(exam, work, change=None):
    """Score files in which the right forecast wins everything against every error."""
    columns, folder = exam.measure_names(), work / "scores"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    expects = np.ones((len(exam.NAMES) - 1, 13, 4))
    for i, (e, s) in enumerate(exam.WRONG):
        expects[2 + i] *= (
            0
            if e == "no deaths"
            else fc.ERRORS[e][s == "strong"]
            if e in ("too rare", "too often")
            else 1
        )
    for source in ("S1", "S2"):
        for kind in ("clustered", "independent"):
            for t in exam.TYPES:
                for step in exam.STEPS:
                    scores = np.full((200, len(exam.NAMES), len(columns)), 2.0)
                    scores[:, :2] = 1 + rng.random((200, 2, len(columns))) / 10
                    scores[:, 2] = 0
                    for c, (m, _, _) in enumerate(columns):
                        scores[:, :, c] *= -1 if m == "AP" else 1
                    recorded = rng.poisson(13, (200, 4)).astype(float)
                    unit = dict(scores=scores, recorded=recorded, expects=expects.copy())
                    if change:
                        change(unit, (source, kind, t, step), columns)
                    np.savez(folder / f"{source}_{kind}_{t}_{step}.npz", **unit)


def test_the_report_puts_every_share_in_its_own_row(tmp_path):
    import exam

    def change(unit, key, columns):
        if key == ("S2", "clustered", "ns", 18):  # a wrong forecast wins 60 of 200 here only
            unit["scores"][
                :60, exam.NAMES.index("too flat|weak"), columns.index(("MCB", "128", "p80"))
            ] = 0

    fake_scores(exam, tmp_path, change)
    exam.report(str(tmp_path), str(tmp_path / "out"))
    t = pd.read_csv(tmp_path / "out" / "win_shares.csv")
    assert (tmp_path / "out" / "controls.txt").read_text() == "C1 to C4 passed\n"
    with_level = 4 * (7 * 2 + 6)  # measures from 16 and 128 draws, and exact without CRPS
    assert len(t) == 72 * ((with_level + 4) * 17 + 2 * 16)  # 17 errors; two have no 'no deaths'
    odd = t[t.share != 1]
    assert len(odd) == 1 and odd.share.item() == 0.7
    assert odd.iloc[0][
        ["type", "level", "reality", "source", "step", "measure", "error", "strength"]
    ].tolist() == [
        "ns",
        "p80",
        "clustered",
        "S2",
        18,
        "MCB|128",
        "too flat",
        "weak",
    ]


@pytest.mark.parametrize("control", ["C1", "C2", "C3", "C4"])
def test_no_table_is_written_when_a_control_fails(tmp_path, control):
    import exam

    def change(unit, key, columns):
        if key != ("S1", "independent", "os", 36):
            return
        if control == "C1":
            unit["scores"][5, 2, columns.index(("CRPS", "16", "p50"))] = 9
        if control == "C2":
            unit["scores"][:, 1, columns.index(("COUNT", "16", "any"))] = 1.5
        if control == "C3":
            unit["expects"][4] *= 1.01
        if control == "C4":
            unit["recorded"] += 3

    fake_scores(exam, tmp_path, change)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "win_shares.csv").write_text("from before")
    with pytest.raises(SystemExit, match="VOID"):
        exam.report(str(tmp_path), str(tmp_path / "out"))
    assert not (tmp_path / "out" / "win_shares.csv").exists()
    said = (tmp_path / "out" / "controls.txt").read_text().splitlines()
    assert said and all(x.startswith(f"S1_independent_os_36: {control}") for x in said)


def test_scores_from_other_code_are_refused(tmp_path):
    import exam

    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "code.txt").write_text("another version")
    with pytest.raises(SystemExit, match="other code"):
        exam.run(str(tmp_path), "1")
