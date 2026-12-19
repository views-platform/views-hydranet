"""S2 (#185, Epic #183) — characterization net: byte-exact snapshot of the CURRENT emit path.

This pins the behaviour of the two seams the forecast-composition refactor (S4, #187) touched —
``_emit_magnitude`` (the mean) and the draw (until 2026-12-19 ``to_cube_samples``, a second draw
for the delivered cube; since story #787 ``_draw_month``, the one draw that is delivered and fed
back). Goldens fall into two categories:

* **PARITY-LOCKED** — the legacy head (standard)
  path. S4's composer is a *passthrough* for these, so they MUST stay byte-identical. These tests
  are the parity anchor S4/S6 assert against.
* **nb PASSTHROUGH** — the ungated ``nb`` mean and ``nb`` draw under the ``self_zeroed``
  composition. The composer passes these through unchanged (nb only gates when the config says
  soft/threshold); the *gated* nb behaviour is pinned separately in
  ``tests/test_composition_wiring.py``.

Seeded and deterministic (the S2 #121 generator gate).
"""

import math

import torch
import torch.nn as nn

from views_hydranet.distributions import resolve_family
from views_hydranet.utils.hydranet_inference import HydraNetInference

ATOL = 1e-5  # float32 emit vs float64 reference


# ── fixtures: the minimal model + inference stand-in ──
class _MockModel(nn.Module):
    def __init__(self, output_distribution="standard"):
        super().__init__()
        self.output_distribution = output_distribution

    def forward(self, x, h):  # pragma: no cover - not exercised
        raise NotImplementedError


def _inf(output_distribution="standard", targets=("lr_ged_sb",)):
    model = _MockModel(output_distribution)
    config = {
        "regression_targets": list(targets),
        "torch_seed": 0,
        "n_head_samples": 1,
        "forecast_composition": "self_zeroed",  # stated: the forecast code has no fallback (#748)
        "max_forecast_to_training_ratio": 1000.0,
    }
    return HydraNetInference(
        model, config, device="cpu", largest_training_values={t: 1e9 for t in targets}
    )


def _activated_params(fam, t, h, w, n_reg, seed=0):
    """Activated param stack ``[t, n_reg*n_params, h, w]`` (target-major) — the sampler's input."""
    g = torch.Generator().manual_seed(seed)
    per = []
    for _ in range(n_reg):
        raw = torch.randn(t, h, w, fam.n_params, generator=g)
        per.append(fam.activate(raw).permute(0, 3, 1, 2))  # [t, npar, h, w]
    return torch.cat(per, dim=1)


# ══════════════════════════════════════════════════════════════════════════════════════════════
# PARITY-LOCKED — S4's passthrough composer MUST keep these byte-identical
# ══════════════════════════════════════════════════════════════════════════════════════════════
def test_emit_standard_identity_LOCKED():
    reg = torch.tensor([[[[2.0]]]])
    out = _inf("standard")._emit_magnitude(reg, torch.tensor([[[[0.5]]]]))
    assert torch.equal(out, reg)  # standard = identity (log1p-space point already)


def test_draw_generator_deterministic_LOCKED():
    targets = ("a", "b", "c")
    fam = resolve_family("nb")
    params = _activated_params(fam, 2, 3, 3, 3, seed=1)
    gate = torch.ones(2, 3, 3, 3)
    inf = _inf("nb", targets)
    a, _ = inf._draw_month(params, gate, torch.Generator().manual_seed(5), context="test")
    b, _ = inf._draw_month(params, gate, torch.Generator().manual_seed(5), context="test")
    assert torch.equal(a, b)  # same stream -> byte-identical (S2 #121 gate)


# ══════════════════════════════════════════════════════════════════════════════════════════════
# nb WITH self_zeroed (passthrough) — ungated. Post-S4 the composer defaults to self_zeroed
# passthrough, so nb stays ungated UNLESS the config opts into soft_gate/threshold_gate. The gated
# behaviour is pinned in tests/test_composition_wiring.py; these anchor the passthrough path.
# ══════════════════════════════════════════════════════════════════════════════════════════════
def test_emit_nb_ungated_passthrough():
    # nb + self_zeroed (the _inf default) emits the UNGATED mean log1p(mu). Gated nb is in
    # test_composition_wiring; here we anchor that passthrough leaves the body ungated.
    nb_reg = torch.tensor([2.0, 1.0]).reshape(1, 2, 1, 1)  # activated [mu=2, theta=1]
    out = _inf("nb")._emit_magnitude(nb_reg, torch.tensor([[[[0.5]]]]))
    assert torch.allclose(out, torch.tensor([[[[math.log1p(2.0)]]]]), atol=ATOL)


def test_draw_nb_ungated_passthrough():
    # nb draw under self_zeroed = the UNGATED body (passthrough): exactly what the family draws
    # from the same stream, whatever the gate says. Gated draws are covered by the composer
    # suites; here we anchor passthrough.
    fam = resolve_family("nb")
    params = _activated_params(fam, 1, 2, 2, 1, seed=0)  # [1, n_params, 2, 2]
    gate = torch.zeros(1, 1, 2, 2)  # a gate of zero changes nothing under self_zeroed
    delivered, fed_back = _inf("nb")._draw_month(
        params, gate, torch.Generator().manual_seed(7), context="test"
    )
    body = fam.sample(params.permute(0, 2, 3, 1), 1, torch.Generator().manual_seed(7)).squeeze(-1)
    assert torch.equal(delivered[:, 0], body)
    assert (delivered > 0).any(), "the fixture drew only zeros, so it shows nothing"
    assert torch.equal(fed_back, torch.log1p(delivered))
