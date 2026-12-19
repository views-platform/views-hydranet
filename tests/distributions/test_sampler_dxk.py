"""The width of a forecast: passes times trajectories per pass (ADR-067; story #787).

`generate_posterior_samples` runs D = `n_posterior_samples` passes (one dropout mask each) and
each pass gives K = `n_head_samples` trajectories, filling the `[T,H,W,C,S]` cube with S = D×K.
A RAM preflight (`assert_cube_fits`) rejects an oversize cube before allocation. A point body
gives one trajectory per pass.

Until 2026-12-19 this file tested `to_cube_samples`, the second draw that produced the delivered
values after the fed-back draws had been thrown away (views-hydranet#723). That function is
gone. What it was tested for — the same seed gives the same values, each pass and each month has
its own random numbers, a month's draw depends on no other month — is tested on the forecast
itself in `tests/test_delivered_trajectory.py` and `tests/test_random_streams.py`.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from views_hydranet.distributions import resolve_family  # noqa: E402

# ── helpers ──────────────────────────────────────────────────────────────


def _activated_params(fam, t, h, w, n_reg, *, seed=0):
    """Build an activated param stack [t, n_reg*n_params, h, w] for a family."""
    g = torch.Generator().manual_seed(seed)
    npar = fam.n_params
    per_target = []
    for _ in range(n_reg):
        raw = torch.randn(t, h, w, npar, generator=g)
        act = fam.activate(raw)  # [t,h,w,npar]
        per_target.append(act.permute(0, 3, 1, 2))  # [t,npar,h,w]
    return torch.cat(per_target, dim=1)  # [t, n_reg*npar, h, w]


def _make_inference(output_distribution, *, n_posterior_samples=2, n_head_samples=1):
    """Build a HydraNetInference around a tiny real model for the given distribution."""
    from views_hydranet.architectures.HydraBNrecurrentUnet_06_LSTM4 import HydraBNUNet06_LSTM4
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    torch.manual_seed(0)
    model = HydraBNUNet06_LSTM4(3, 16, 1, 0.0, output_distribution=output_distribution).float()
    config = {
        "steps": [1],
        "time_steps": 1,
        "regression_targets": ["lr_sb", "lr_ns", "lr_os"],
        "classification_targets": ["by_sb", "by_ns", "by_os"],
        "features": ["lr_sb", "lr_ns", "lr_os"],
        "static_channels": [],
        "n_posterior_samples": n_posterior_samples,
        "n_head_samples": n_head_samples,
        "forecast_composition": "self_zeroed",
        "max_forecast_to_training_ratio": 1000.0,
        "np_seed": 42,
        "torch_seed": 1234,
    }
    return HydraNetInference(
        model,
        config,
        device="cpu",
        largest_training_values={"lr_sb": 1e9, "lr_ns": 1e9, "lr_os": 1e9},
    )


def _mock_handler(feature_names, *, seq_len=2, h=8, w=8):
    """A minimal handler exposing exactly what generate_posterior_samples reads."""
    b, c = 1, len(feature_names)
    tensor = torch.rand(b, seq_len, c, h, w).abs()

    def to_pytorch(device, include_identities=False):
        return tensor.to(device)

    return SimpleNamespace(
        to_pytorch=to_pytorch,
        channel_map=list(feature_names),
        feature_cols=list(feature_names),
        time_col="month_id",
        data=None,
    )


_FEATURES = ["lr_sb", "lr_ns", "lr_os", "by_sb", "by_ns", "by_os"]


# ── RAM preflight ────────────────────────────────────────────────────────


def test_assert_cube_fits_raises_over_ram(monkeypatch):
    from views_hydranet.utils import disk_guard

    monkeypatch.setattr(disk_guard, "_available_ram_bytes", lambda: 1_000_000)  # 1 MB
    with pytest.raises(RuntimeError, match="RAM|memory|cube"):
        disk_guard.assert_cube_fits((100, 100, 100, 3, 100), dtype=np.float32)


def test_assert_cube_fits_raises_over_budget(monkeypatch):
    from views_hydranet.utils import disk_guard

    monkeypatch.setattr(disk_guard, "_available_ram_bytes", lambda: 10**12)  # plenty
    # ~0.48 GB cube vs a 0.1 GB budget -> raise
    with pytest.raises(RuntimeError, match="budget|cube"):
        disk_guard.assert_cube_fits((100, 100, 100, 3, 40), dtype=np.float32, budget_gb=0.1)


def test_assert_cube_fits_passes_small(monkeypatch):
    from views_hydranet.utils import disk_guard

    monkeypatch.setattr(disk_guard, "_available_ram_bytes", lambda: 10**12)
    disk_guard.assert_cube_fits((2, 8, 8, 3, 6), dtype=np.float32)  # no raise
    disk_guard.assert_cube_fits((2, 8, 8, 3, 6), dtype=np.float32, budget_gb=1.0)


# ── family emit (byte-identical legacy) ──────────────────────────────────


def test_emit_magnitude_family_returns_log1p_mean():
    inf = _make_inference("nb")
    fam = resolve_family("nb")
    b, h, w, n_reg = 1, 8, 8, 3
    params = _activated_params(fam, b, h, w, n_reg)  # [b, n_reg*npar, h, w]
    prob = torch.rand(b, n_reg, h, w)
    emitted = inf._emit_magnitude(params, prob)
    assert emitted.shape == (b, n_reg, h, w)
    # reconstruct expected log1p(mean) target-by-target
    npar = fam.n_params
    for j in range(n_reg):
        pj = params[:, j * npar : (j + 1) * npar].permute(0, 2, 3, 1)
        expected = torch.log1p(fam.mean(pj))
        assert torch.allclose(emitted[:, j], expected, atol=1e-6)


def test_emit_magnitude_legacy_stub_unchanged():
    # a SimpleNamespace with no _family (mirrors the A-S2 parity stub) -> legacy identity path
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    stub = SimpleNamespace(output_distribution="standard")
    reg = torch.randn(1, 3, 8, 8)
    out = HydraNetInference._emit_magnitude(stub, reg, torch.rand(1, 3, 8, 8))
    assert torch.equal(out, reg)  # standard = identity


# ── AR forensic finalize (C-214: was DEAD for the families) ───────────────


def test_a_family_forecast_still_renders_the_ar_forensic():
    """C-214: the eval autoregressive forensic must render for a distribution body. It was once
    skipped for the families by an early return. It is rendered once per run, from the first
    trajectory of the first pass."""
    from unittest.mock import MagicMock

    inf = _make_inference("mixture_nb", n_posterior_samples=2, n_head_samples=2)
    inf.viz = MagicMock()
    inf.viz.active = True
    inf.generate_posterior_samples(_mock_handler(_FEATURES), origin=0)

    inf.viz.biopsy_autoregressive.assert_called_once()
    _, kwargs = inf.viz.biopsy_autoregressive.call_args
    # honest per-target labels (one channel per target, not per-param)
    assert kwargs["channel_names"] == inf.config["regression_targets"]


# ── predict() is the point body's pass ───────────────────────────────────


def test_predict_gives_a_point_bodys_one_trajectory():
    inf = _make_inference("standard")
    full = torch.rand(1, 2, 6, 8, 8).abs()
    mag, prob = inf.predict(full, origin=1, sample_idx=0, feature_names=_FEATURES)
    assert mag.shape == (1, 3, 8, 8) and prob.shape == (1, 3, 8, 8)


def test_predict_refuses_a_distribution_body():
    inf = _make_inference("nb")
    full = torch.rand(1, 2, 6, 8, 8).abs()
    with pytest.raises(ValueError, match="generate_posterior_samples"):
        inf.predict(full, origin=1, sample_idx=0, feature_names=_FEATURES)


# ── D×K sampler + determinism + legacy ───────────────────────────────────


@pytest.mark.parametrize("fam_name", ["nb", "mixture_nb", "truncated_nb"])
def test_generate_posterior_samples_dxk_fill(fam_name):
    d, k = 2, 3
    inf = _make_inference(fam_name, n_posterior_samples=d, n_head_samples=k)
    handler = _mock_handler(_FEATURES)
    mag, prob = inf.generate_posterior_samples(handler, origin=1)
    # cube [T, H, W, n_reg, S] with S = D*K
    assert mag.shape == (1, 8, 8, 3, d * k)
    assert prob.shape == (1, 8, 8, 3, d * k)
    assert np.isfinite(mag).all()


def test_generate_posterior_samples_family_deterministic():
    inf = _make_inference("nb", n_posterior_samples=2, n_head_samples=3)
    handler = _mock_handler(_FEATURES)  # SAME input both runs: determinism = fixed seed + input
    mag1, _ = inf.generate_posterior_samples(handler, origin=1)
    mag2, _ = inf.generate_posterior_samples(handler, origin=1)
    np.testing.assert_array_equal(mag1, mag2)


def test_generate_posterior_samples_legacy_width_unchanged():
    # standard head, K=1 -> S == n_posterior_samples (byte-identical width, Path B)
    inf = _make_inference("standard", n_posterior_samples=4, n_head_samples=1)
    handler = _mock_handler(_FEATURES)
    mag, _ = inf.generate_posterior_samples(handler, origin=1)
    assert mag.shape == (1, 8, 8, 3, 4)
