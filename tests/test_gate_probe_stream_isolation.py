"""S7/#360: the gate-structure probe must not draw from the stream it observes.

The forecast keeps deliberately separate random streams so an intervention can never be drawn
from the stream it perturbs (the C-113 shared-generator coupling). Since story #787 every stream
is named in `utils/random_streams.py`, and what a stream is for is part of its name.

The probe once had no stream of its own. It drew from `_fb_transform_gen`, the generator `thin`,
`inject`, `magnitude_perturb` and both splices consume, and the two interleave within a single
rollout step. So switching the observer on changed the treatment it was observing, and — because
the length-scale sweep runs on posterior sample 0 only — by a *different* amount on sample 0 than
on the rest.

The decisive test is byte identity, not a distributional check: a distributional check passes on a
broken fix.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from views_hydranet.utils.hydranet_inference import HydraNetInference  # noqa: E402
from views_hydranet.utils.random_streams import stream  # noqa: E402


def _stream(purpose, sample_idx, seed=None):
    """The stream the forecast gives one trajectory for one diagnostic purpose."""
    return stream(
        SEED if seed is None else seed,
        origin=0,
        pass_index=sample_idx,
        trajectory=0,
        month=0,
        purpose=purpose,
    )


SEED = 4242
N_STEPS = 3


class _Rollout:
    """The interleave the real rollout performs: transform the fed field, then record the probe.

    Both methods are the production ones, unbound — a reimplementation here would test this file
    rather than the model.
    """

    _month_shuffle: dict[int, int] = {}
    _scramble_perm = None

    def __init__(self, *, arm, record_probe: bool, sample_idx: int):
        self._feedback_arm = arm
        self._record_gate_probe = record_probe
        self.config = {"regression_targets": ["sb", "ns"], "torch_seed": SEED}
        self.gate_structure_stats: list[dict] = []
        self.diagnostic_stats_dropped: dict[str, int] = {}
        self.sample_idx = sample_idx
        # Seeded by the PRODUCTION function, not by hand: a guard audit on #372 found the previous
        # hand-rolled copies here made this file blind to the production seeding — putting the
        # probe back on the transform stream there passed 36/36.
        self._fb_transform_gen = _stream("feedback_transform", sample_idx)
        self._fb_gate_probe_gen = _stream("gate_probe", sample_idx) if record_probe else None

    def _real_dynamic(self, full_tensor, model_in_indices, n_dyn, step):
        return HydraNetInference._real_dynamic(self, full_tensor, model_in_indices, n_dyn, step)

    def _refuse_if_diagnostic_buffer_full(self, buffer, *, label):
        return HydraNetInference._refuse_if_diagnostic_buffer_full(self, buffer, label=label)

    def _append_diagnostic_stat(self, buffer, record, *, label):
        return HydraNetInference._append_diagnostic_stat(self, buffer, record, label=label)

    def run(self, full, idx, t0, gate):
        """Returns the transformed field at every step — the thing an arm actually feeds back."""
        fed = []
        for step in range(1, N_STEPS + 1):
            # `if self._feedback_arm:` mirrors the rollout's own guard at hydranet_inference:1218 —
            # a probe-only run (no arm) transforms nothing.
            if self._feedback_arm:
                fed.append(
                    HydraNetInference._apply_feedback_transform(
                        self, t0, full, idx, 1, step=step, origin=0
                    ).clone()
                )
            if self._record_gate_probe:
                HydraNetInference._record_gate_structure(
                    self, gate, origin=0, sample_idx=self.sample_idx, step=step
                )
        return fed


def _fixture():
    """A SPARSE field, because the real one is ~99.94% exactly zero.

    A dense fixture silently disarms half these arms: `inject` only touches cells that are zero, so
    on a dense field it is the identity and its parametrisation proves nothing. The first draft of
    this file made exactly that mistake.
    """
    torch.manual_seed(0)
    B, M, C, H, W = 1, 8, 3, 12, 12
    full = torch.rand(B, M, C, H, W) * 4.0
    full[torch.rand_like(full) > 0.08] = 0.0
    idx = [0, 1]
    t0 = torch.rand(B, 3, H, W)
    t0[torch.rand_like(t0) > 0.08] = 0.0
    gate = torch.rand(B, 2, H, W)
    return full, idx, t0, gate


def test_the_fixture_is_sparse_enough_for_inject_to_do_anything():
    """Guards the parametrisation above: `inject` activates zero cells, so if the fixture has none
    the `inject` arm is a decorative test case that cannot fail."""
    full, idx, t0, _ = _fixture()
    real = torch.expm1(full[:, 1, :2]).clamp(min=0.0)
    assert (real == 0).any(), "no zero cells: the inject arm would be the identity"
    assert (real > 0).any(), "no active cells: inject has no pool to draw values from"


class TestTheDiagnosticStreamsAreDistinct:
    """Each diagnostic that draws has a stream of its own, per pass and per seed."""

    PURPOSES = ("draw", "feedback_transform", "correlated_gate", "gate_probe")

    @staticmethod
    def _first_draws(purpose, sample_idx=0, seed=None, n=8):
        return torch.rand(n, generator=_stream(purpose, sample_idx, seed)).tolist()

    def test_no_two_purposes_share_a_stream(self):
        draws = [self._first_draws(purpose) for purpose in self.PURPOSES]
        for i in range(len(draws)):
            for j in range(i + 1, len(draws)):
                assert draws[i] != draws[j], f"{self.PURPOSES[i]} shares with {self.PURPOSES[j]}"

    def test_the_probe_generator_is_not_the_transform_generator(self):
        r = _Rollout(arm=("thin", 0.25), record_probe=True, sample_idx=0)
        assert r._fb_gate_probe_gen is not r._fb_transform_gen
        assert torch.rand(8, generator=r._fb_gate_probe_gen).tolist() != (
            torch.rand(8, generator=r._fb_transform_gen).tolist()
        )

    def test_different_passes_give_different_streams(self):
        assert self._first_draws("gate_probe", 0) != self._first_draws("gate_probe", 1)

    def test_different_torch_seeds_give_different_streams(self):
        assert self._first_draws("gate_probe", 0) != self._first_draws("gate_probe", 0, SEED + 1)

    def test_seed_and_pass_do_not_add_up(self):
        """Under the old formula `torch_seed + namespace + pass`, seed 4242 pass 1 was seed 4243
        pass 0 (views-hydranet#728)."""
        assert self._first_draws("gate_probe", 1) != self._first_draws("gate_probe", 0, SEED + 1)

    def test_the_same_name_gives_the_same_stream_and_a_fresh_generator(self):
        g1, g2 = _stream("gate_probe", 0), _stream("gate_probe", 0)
        assert g1 is not g2
        assert torch.rand(8, generator=g1).tolist() == torch.rand(8, generator=g2).tolist()


@pytest.mark.parametrize("sample_idx", [0, 1])
@pytest.mark.parametrize(
    "arm",
    [("thin", 0.25), ("inject", 0.05), ("magnitude_perturb", 0.5)],
    ids=lambda a: a[0],
)
class TestTheObserverDoesNotPerturbTheTreatment:
    """`sample_idx` is parametrised because the length-scale sweep runs on sample 0 only, so the
    two desynchronise the shared stream by different amounts."""

    def test_the_fed_field_is_byte_identical_with_the_probe_on_and_off(self, arm, sample_idx):
        full, idx, t0, gate = _fixture()
        off = _Rollout(arm=arm, record_probe=False, sample_idx=sample_idx).run(full, idx, t0, gate)
        on = _Rollout(arm=arm, record_probe=True, sample_idx=sample_idx).run(full, idx, t0, gate)
        for step, (a, b) in enumerate(zip(off, on), start=1):
            assert torch.equal(a, b), (
                f"arm={arm[0]} sample_idx={sample_idx} step={step}: enabling the gate probe "
                f"changed the field the arm feeds back "
                f"({int((a != b).sum())} of {a.numel()} values differ). The probe is drawing from "
                "the stream it observes (S7/#360)."
            )

    def test_the_probe_recorded_something_to_be_worth_testing(self, arm, sample_idx):
        """Guards the test above against passing because the probe never ran."""
        full, idx, t0, gate = _fixture()
        r = _Rollout(arm=arm, record_probe=True, sample_idx=sample_idx)
        r.run(full, idx, t0, gate)
        assert len(r.gate_structure_stats) == N_STEPS * 2, (
            f"expected {N_STEPS * 2} probe records (steps x targets), got "
            f"{len(r.gate_structure_stats)}"
        )


class TestTheProbeIsReproducibleIndependentlyOfTheArm:
    """The probe's own numbers must not depend on which treatment is running beside it."""

    @pytest.mark.parametrize("sample_idx", [0, 1])
    def test_the_same_seed_gives_the_same_probe_under_different_arms(self, sample_idx):
        full, idx, t0, gate = _fixture()
        records = {}
        for arm in [("thin", 0.25), ("inject", 0.05), None]:
            r = _Rollout(arm=arm, record_probe=True, sample_idx=sample_idx)
            r.run(full, idx, t0, gate)
            records[arm] = r.gate_structure_stats
        reference = records[("thin", 0.25)]
        for arm, recs in records.items():
            assert recs == reference, (
                f"the probe's output changed when the arm changed to {arm} — it is still coupled "
                "to the treatment stream (S7/#360)"
            )
