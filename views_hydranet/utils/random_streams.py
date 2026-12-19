"""Every random stream of a forecast, named in one place (ADR-070, views-hydranet#728).

A stream is named by six whole numbers: the model's ``torch_seed``, the origin, the pass (one
dropout mask), the trajectory within the pass, the month, and what the stream is for. Two streams
with different names are different streams, as surely as two random 128-bit numbers differ (see
below). Until 2026-12-19 the stream that drew the fed-back
value was seeded ``torch_seed + pass``, so the second pass of seed 42 drew the same numbers as
the first pass of seed 43, and every origin of an evaluation drew the same numbers.

How a name becomes a stream. numpy's ``SeedSequence`` mixes the name into 128 bits and expands
them to the 624 words of state that the generator (a Mersenne Twister) has, which is how numpy
itself starts that generator. The words are then written into a torch generator on the CPU.
Because the name passes through 128 bits, "different names, different streams" is not true by
construction: it fails when two names mix to the same 128 bits, which is about as likely as two
random 128-bit numbers being equal.

Why not ``torch.Generator.manual_seed``. It reads only the low 32 bits of the seed it is given
(measured on torch 2.6.0: the seeds ``1``, ``1 + 2**32`` and ``1 + 2**40`` give the same
numbers). A forecast of 13 origins, 16 trajectories and 36 months has 7,540 streams, and 15 such
models have 113,100. Among that many streams picked from 2**32, about 1.5 pairs are expected to
be one and the same stream. Picked from 2**128, the expected number of such pairs is below 1e-28.

torch documents ``get_state`` and ``set_state`` but not what the state looks like inside. This
module therefore never assumes where the 624 words are: it finds them, by looking for the words
torch itself wrote for a known seed, and then proves the route by rebuilding a second known seed
and comparing the numbers drawn. If either step fails, it raises. It cannot give a wrong stream
without saying so.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import torch

logger = logging.getLogger(__name__)

#: What a stream is for. The numbers are part of every stream's name: never renumber one, and
#: give a new purpose a new number.
PURPOSES: dict[str, int] = {
    "dropout": 1,  # the mask of one pass (month 0, trajectory 0)
    "draw": 2,  # the value of one month of one trajectory, and its gate
    "feedback_transform": 3,  # diagnostic: what a feedback arm does to the fed-back field
    "correlated_gate": 4,  # diagnostic: the spatially correlated gate that is fed back
    "gate_probe": 5,  # diagnostic: the observer of the gate's structure
    "feedback_arm": 6,  # diagnostic: what is fixed for a whole arm (a permutation, a month order)
}

_PART_NAMES = ("seed", "origin", "pass_index", "trajectory", "month")
_N_WORDS = 624  # the state of a Mersenne Twister (MT19937)
_KNOWN_SEED, _PROOF_SEED = 5489, 12345


def stream_state(
    seed: int, *, origin: int, pass_index: int, trajectory: int, month: int, purpose: str
) -> np.ndarray:
    """The 624 state words (uint32) of the stream with this name.

    Raises:
        ValueError: a part of the name is not a whole number from 0 to 2**64 - 1, or the purpose
            is not one of ``PURPOSES``.
    """
    if purpose not in PURPOSES:
        err_msg = (
            f"A random stream cannot be named: purpose {purpose!r} is not one of {list(PURPOSES)}."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    parts = (seed, origin, pass_index, trajectory, month)
    name: list[int] = []
    for part_name, part in zip(_PART_NAMES, parts):
        whole = isinstance(part, (int, np.integer)) and not isinstance(part, bool)
        if not whole or not 0 <= int(part) < 2**64:
            err_msg = (
                f"A random stream cannot be named: {part_name}={part!r} is not a whole number "
                "from 0 to 2**64 - 1."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # Two 32-bit words per part, always: every part keeps its own place whatever its size.
        name += [int(part) & 0xFFFF_FFFF, int(part) >> 32]
    name.append(PURPOSES[purpose])
    words = np.random.SeedSequence(name).generate_state(_N_WORDS, dtype=np.uint32)
    # A Mersenne Twister must not start from all zeros; numpy sets this bit for the same reason.
    words[0] = 0x8000_0000
    return words


def stream(
    seed: int, *, origin: int, pass_index: int, trajectory: int, month: int, purpose: str
) -> torch.Generator:
    """The stream with this name: a torch generator on the CPU, at its start."""
    return _generator_from_words(
        stream_state(
            seed,
            origin=origin,
            pass_index=pass_index,
            trajectory=trajectory,
            month=month,
            purpose=purpose,
        )
    )


def _words_torch_writes_for(seed: int) -> np.ndarray:
    """The 624 words a Mersenne Twister starts from when seeded with one 32-bit number (the
    standard initialisation; torch's ``manual_seed`` uses it)."""
    words = [seed & 0xFFFF_FFFF]
    for i in range(1, _N_WORDS):
        previous = words[-1]
        words.append((1812433253 * (previous ^ (previous >> 30)) + i) & 0xFFFF_FFFF)
    return np.array(words, dtype=np.uint32)


def _as_stored(words: np.ndarray, width: str) -> bytes:
    return words.astype(width).tobytes()


@lru_cache(maxsize=1)
def _where_the_words_are() -> tuple[bytes, int, str]:
    """Find the 624 words inside torch's generator state, and prove that writing them works.

    Returns the state of a freshly seeded generator, the position of the words in it and how
    wide each word is stored. Done once per process.
    """
    template = torch.Generator(device="cpu").manual_seed(_KNOWN_SEED).get_state().numpy().tobytes()
    known = _words_torch_writes_for(_KNOWN_SEED)
    found = [
        (template.find(_as_stored(known, width)), width)
        for width in ("<u8", "<u4")
        if template.count(_as_stored(known, width)) == 1
    ]
    if len(found) != 1:
        err_msg = (
            f"torch {torch.__version__} keeps the state of its CPU generator in a form this "
            "code does not know, so a random stream cannot be started from its full state "
            "(views_hydranet.utils.random_streams). Nothing is drawn."
        )
        logger.error(err_msg)
        raise RuntimeError(err_msg)
    position, width = found[0]

    rebuilt = _write_words(template, position, width, _words_torch_writes_for(_PROOF_SEED))
    seeded = torch.Generator(device="cpu").manual_seed(_PROOF_SEED)
    same = all(
        torch.equal(draw(generator=rebuilt), draw(generator=seeded))
        for draw in (
            lambda generator: torch.rand(700, generator=generator, dtype=torch.float64),
            lambda generator: torch.randn(7, generator=generator),
            lambda generator: torch.bernoulli(torch.full((7,), 0.5), generator=generator),
        )
    )
    if not same:
        err_msg = (
            f"torch {torch.__version__}: a CPU generator started from the state words of seed "
            f"{_PROOF_SEED} does not draw the numbers of manual_seed({_PROOF_SEED}), so this "
            "code cannot start a random stream from its full state "
            "(views_hydranet.utils.random_streams). Nothing is drawn."
        )
        logger.error(err_msg)
        raise RuntimeError(err_msg)
    return template, position, width


def _write_words(template: bytes, position: int, width: str, words: np.ndarray) -> torch.Generator:
    stored = _as_stored(words, width)
    state = np.frombuffer(
        template[:position] + stored + template[position + len(stored) :], dtype=np.uint8
    ).copy()
    generator = torch.Generator(device="cpu")
    generator.set_state(torch.from_numpy(state))
    return generator


def _generator_from_words(words: np.ndarray) -> torch.Generator:
    template, position, width = _where_the_words_are()
    return _write_words(template, position, width, words)
