"""One function gives every random stream of a forecast (story #787, issue #728).

Until 2026-12-19 the stream that drew the fed-back value was seeded ``torch_seed + pass``, so
seed 42's second pass and seed 43's first pass drew the same numbers. A stream is now named by
the seed, the origin, the pass, the trajectory, the month and what it is for.
"""

from __future__ import annotations

import itertools

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.utils.random_streams import PURPOSES, stream, stream_seed  # noqa: E402

_KEY = dict(origin=7, pass_index=1, trajectory=2, month=3, purpose="draw")


def _first_numbers(generator, n=8):
    return torch.rand(n, generator=generator, dtype=torch.float64).tolist()


def test_the_same_name_gives_the_same_stream():
    assert _first_numbers(stream(42, **_KEY)) == _first_numbers(stream(42, **_KEY))


@pytest.mark.parametrize("field", ["origin", "pass_index", "trajectory", "month"])
def test_changing_one_part_of_the_name_gives_another_stream(field):
    other = dict(_KEY)
    other[field] += 1
    assert _first_numbers(stream(42, **_KEY)) != _first_numbers(stream(42, **other))


def test_another_seed_gives_another_stream():
    assert _first_numbers(stream(42, **_KEY)) != _first_numbers(stream(43, **_KEY))


def test_another_purpose_gives_another_stream():
    seeds = {stream_seed(42, **{**_KEY, "purpose": purpose}) for purpose in PURPOSES}
    assert len(seeds) == len(PURPOSES)


def test_seed_42_pass_1_is_not_seed_43_pass_0():
    """The case of issue #728: ``42 + 1 == 43 + 0`` under the old formula."""
    a = stream_seed(42, origin=7, pass_index=1, trajectory=0, month=1, purpose="draw")
    b = stream_seed(43, origin=7, pass_index=0, trajectory=0, month=1, purpose="draw")
    assert a != b


def test_no_stream_of_one_seed_is_a_stream_of_another_seed():
    """Seeds 42 to 46, 4 passes, 4 trajectories, 36 months, every purpose, two origins."""
    names = list(
        itertools.product(range(42, 47), (455, 456), range(4), range(4), range(37), PURPOSES)
    )
    seeds = {
        stream_seed(seed, origin=o, pass_index=d, trajectory=k, month=m, purpose=p)
        for seed, o, d, k, m, p in names
    }
    assert len(names) == 5 * 2 * 4 * 4 * 37 * len(PURPOSES)
    assert len(seeds) == len(names)


def test_the_number_given_to_torch_fits_what_torch_reads():
    """torch's CPU generator reads the low 32 bits of a seed (measured, torch 2.6.0), so the
    number handed over must not need more: two numbers that differ above bit 32 would otherwise
    name one stream."""
    assert 0 <= stream_seed(2**40 + 1, **_KEY) < 2**32
    assert stream_seed(2**40 + 1, **_KEY) != stream_seed(1, **_KEY)


def test_a_large_part_does_not_slide_into_its_neighbour():
    """Every part of the name has its own place, so (seed=2**32, origin=0) is not (seed=0,
    origin=1) and a part above 32 bits is not read as two parts."""
    rest = dict(pass_index=0, trajectory=0, month=0, purpose="draw")
    assert stream_seed(2**32, origin=0, **rest) != stream_seed(0, origin=1, **rest)
    assert stream_seed(2**32, origin=0, **rest) != stream_seed(0, origin=0, **rest)


@pytest.mark.parametrize("bad", [-1, 2**64, 1.5, "42", None, True])
def test_a_part_that_is_not_a_whole_number_from_zero_is_refused(bad):
    with pytest.raises(ValueError, match="random stream"):
        stream_seed(bad, **_KEY)
    with pytest.raises(ValueError, match="random stream"):
        stream_seed(42, **{**_KEY, "month": bad})


def test_an_unknown_purpose_is_refused():
    with pytest.raises(ValueError, match="purpose"):
        stream_seed(42, **{**_KEY, "purpose": "something else"})
