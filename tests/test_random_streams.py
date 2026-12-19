"""One function gives every random stream of a forecast (story #787, issue #728).

Until 2026-12-19 the stream that drew the fed-back value was seeded ``torch_seed + pass``, so
seed 42's second pass and seed 43's first pass drew the same numbers. A stream is now named by
the seed, the origin, the pass, the trajectory, the month and what it is for.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from views_hydranet.utils import random_streams  # noqa: E402
from views_hydranet.utils.random_streams import PURPOSES, stream, stream_state  # noqa: E402

_KEY = dict(origin=7, pass_index=1, trajectory=2, month=3, purpose="draw")


def _first_numbers(generator, n=8):
    return torch.rand(n, generator=generator, dtype=torch.float64).tolist()


def _start(*args, **kwargs):
    """The first 128 bits of a stream's state: enough to tell two streams apart."""
    return tuple(int(word) for word in stream_state(*args, **kwargs)[1:5])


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
    starts = {_start(42, **{**_KEY, "purpose": purpose}) for purpose in PURPOSES}
    assert len(starts) == len(PURPOSES)


def test_seed_42_pass_1_is_not_seed_43_pass_0():
    """The case of issue #728: ``42 + 1 == 43 + 0`` under the old formula."""
    a = stream(42, origin=7, pass_index=1, trajectory=0, month=1, purpose="draw")
    b = stream(43, origin=7, pass_index=0, trajectory=0, month=1, purpose="draw")
    assert _first_numbers(a) != _first_numbers(b)


def test_no_stream_of_one_seed_is_a_stream_of_another_seed():
    """Seeds 42 to 46, 13 origins, 4 passes, 4 trajectories, 36 months and the mask, for the
    draw and for the mask: 192,400 names. With one 32-bit number per stream, as torch's
    ``manual_seed`` reads it, about 4 pairs of them would be one stream."""
    names = itertools.product(
        range(42, 47), range(444, 457), range(4), range(4), range(37), ("draw", "dropout")
    )
    starts = {
        _start(seed, origin=o, pass_index=d, trajectory=k, month=m, purpose=p)
        for seed, o, d, k, m, p in names
    }
    assert len(starts) == 5 * 13 * 4 * 4 * 37 * 2


def test_a_stream_is_not_cut_down_to_32_bits():
    """Two names whose seeds differ only above bit 32 are two streams. ``manual_seed`` would
    make them one."""
    assert _first_numbers(stream(2**40 + 1, **_KEY)) != _first_numbers(stream(1, **_KEY))
    assert _first_numbers(stream(2**32, **_KEY)) != _first_numbers(stream(0, **_KEY))


def test_a_large_part_does_not_slide_into_its_neighbour():
    """Every part of the name has its own place, so (seed=2**32, origin=0) is not (seed=0,
    origin=1)."""
    rest = dict(pass_index=0, trajectory=0, month=0, purpose="draw")
    assert _start(2**32, origin=0, **rest) != _start(0, origin=1, **rest)
    assert _start(2**32, origin=0, **rest) != _start(0, origin=0, **rest)


def test_the_generator_really_starts_from_the_words_it_is_given():
    """The proof the module runs once per process, repeated here for other seeds: a generator
    started from the words that ``manual_seed(s)`` writes draws what ``manual_seed(s)`` draws."""
    for seed in (0, 1, 42, 2**31, 2**32 - 1):
        rebuilt = random_streams._generator_from_words(
            random_streams._words_torch_writes_for(seed)
        )
        seeded = torch.Generator(device="cpu").manual_seed(seed)
        assert _first_numbers(rebuilt, 1500) == _first_numbers(seeded, 1500)
        assert torch.equal(torch.randn(9, generator=rebuilt), torch.randn(9, generator=seeded))


def test_a_stream_starts_at_its_start_every_time():
    """Nothing is left over from the generator the state was copied from, or from earlier use."""
    first = stream(42, **_KEY)
    torch.randn(5, generator=first)
    assert _first_numbers(stream(42, **_KEY)) == _first_numbers(stream(42, **_KEY))
    a, b = stream(42, **_KEY), stream(42, **_KEY)
    assert torch.equal(torch.randn(5, generator=a), torch.randn(5, generator=b))


def test_an_unknown_state_layout_stops_the_run(monkeypatch, caplog):
    """If torch ever keeps its state differently, the module says so and draws nothing."""
    random_streams._where_the_words_are.cache_clear()
    monkeypatch.setattr(
        random_streams, "_words_torch_writes_for", lambda seed: np.arange(624, dtype=np.uint32)
    )
    try:
        with pytest.raises(RuntimeError, match="does not know"):
            stream(42, **_KEY)
        assert "does not know" in caplog.text
    finally:
        monkeypatch.undo()
        random_streams._where_the_words_are.cache_clear()
    assert _first_numbers(stream(42, **_KEY)) == _first_numbers(stream(42, **_KEY))


@pytest.mark.parametrize("bad", [-1, 2**64, 1.5, "42", None, True])
def test_a_part_that_is_not_a_whole_number_from_zero_is_refused(bad):
    with pytest.raises(ValueError, match="random stream"):
        stream_state(bad, **_KEY)
    with pytest.raises(ValueError, match="random stream"):
        stream_state(42, **{**_KEY, "month": bad})


def test_an_unknown_purpose_is_refused():
    with pytest.raises(ValueError, match="purpose"):
        stream_state(42, **{**_KEY, "purpose": "something else"})


# --- Added after the independent audit (story #787) ---------------------------------------------


def test_a_route_that_does_not_reproduce_a_known_seed_stops_the_run(monkeypatch, caplog):
    """Survivor: the proof inside the module could be removed. Here the state is 'written' by a
    function that ignores the words; the module must notice and draw nothing."""
    random_streams._where_the_words_are.cache_clear()
    monkeypatch.setattr(
        random_streams,
        "_write_words",
        lambda template, position, width, words: torch.Generator(device="cpu").manual_seed(0),
    )
    try:
        with pytest.raises(RuntimeError, match="does not draw the numbers"):
            stream(42, **_KEY)
        assert "does not draw the numbers" in caplog.text
    finally:
        monkeypatch.undo()
        random_streams._where_the_words_are.cache_clear()
    assert _first_numbers(stream(42, **_KEY)) == _first_numbers(stream(42, **_KEY))


def test_the_name_passes_through_128_bits():
    """What "different names, different streams" rests on: numpy mixes a name into a pool of
    four 32-bit words. If that ever shrank, names would collide far more often."""
    assert np.random.SeedSequence([1, 2, 3]).pool_size * 32 == 128
