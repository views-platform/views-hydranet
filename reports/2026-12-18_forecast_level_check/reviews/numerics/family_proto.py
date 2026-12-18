# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test rig: the corrected section-5 pseudocode written out as a class with the signatures of
views_hydranet/distributions/base.py (origin/development). NOT the implementation."""

import math
import torch
import lnproto as L


def inverse_softplus(y):
    return y + math.log1p(-math.exp(-y))


class LognormalSizeProto:
    def __init__(self, form="A", body_nll_denominator="positives", mean_terms=100):
        assert form in ("A", "B") and body_nll_denominator in ("positives", "all_cells")
        self.form, self.body_nll_denominator, self.mean_terms = (
            form,
            body_nll_denominator,
            mean_terms,
        )

    @property
    def n_params(self):
        return 2

    def activate(self, raw):
        if raw.shape[-1] != 2:
            raise ValueError("activate expects 2 channels in the last dim")
        return torch.stack([raw[..., 0], torch.nn.functional.softplus(raw[..., 1])], dim=-1)

    def log_pmf(self, m, s, y):
        return L.stable_logpmf_A(m, s, y) if self.form == "A" else L.stable_logpmf_B(m, s, y)

    def nll(self, params, target, *, weight=None):
        with torch.autocast(device_type=params.device.type, enabled=False):
            y = torch.round(torch.expm1(target.double()))
            if y.shape != params.shape[:-1]:
                raise ValueError("target shape must match the per-cell parameter shape")
            pos = y >= 1
            w = (
                pos.double()
                if weight is None
                else pos.double() * torch.broadcast_to(weight.double(), pos.shape)
            )
            p = params[pos].double()  # the formula only ever sees cells with y >= 1
            num = (-self.log_pmf(p[:, 0], p[:, 1], y[pos]) * w[pos]).sum()
            if self.body_nll_denominator == "positives":
                den = w.sum()
            else:
                den = (
                    torch.tensor(float(pos.numel()))
                    if weight is None
                    else torch.broadcast_to(weight.double(), pos.shape).sum()
                )
            zero = (
                params.sum() * 0.0
            )  # keeps the result attached to the graph when there is no cell with y >= 1
            return (num / den if float(den) > 0 else zero.double()).to(params.dtype) + zero

    def sample(self, params, k, generator=None, whole=True):
        m, s = params[..., 0], params[..., 1]
        if self.form == "A":
            z = L.stable_sample_A(m, s, k, generator)
            out = torch.floor(z) if whole else z
        else:
            z = L.stable_sample_B(m, s, k, generator)
            out = 1.0 + torch.floor(z) if whole else z
        return out.to(params.dtype)

    def mean(self, params):
        m, s = params[..., 0].double().unsqueeze(-1), params[..., 1].double().unsqueeze(-1)
        K0 = self.mean_terms
        k = torch.arange(1, K0 + 1, dtype=torch.float64)
        logS = L.log_sf((torch.log(k) - m) / s)  # [..., K0]
        m, s = m.squeeze(-1), s.squeeze(-1)
        K = float(K0 + 1)
        uK = (math.log(K) - m) / s
        norm = L.log_sf(-m / s) if self.form == "A" else torch.zeros_like(m)
        head = torch.exp(logS - norm.unsqueeze(-1)).sum(-1)
        # sum_{k > K0} S(k) = E[(Z - K)+] + S(K)/2 + phi(u_K)/(12 s K)
        rem = (
            torch.exp(m + 0.5 * s * s + L.log_sf(uK - s) - norm)
            - K * torch.exp(L.log_sf(uK) - norm)
            + 0.5 * torch.exp(L.log_sf(uK) - norm)
            + torch.exp(-0.5 * uK * uK - L.LOG_SQRT_2PI - norm) / (12.0 * s * K)
        )
        out = head + rem + (1.0 if self.form == "B" else 0.0)
        return out.to(params.dtype)

    def prob_positive(self, params):
        return torch.ones_like(params[..., 0])

    def initial_raw_bias(self, *, priors=None):
        priors = priors or {}
        m0 = float(priors.get("m", -2.7 if self.form == "A" else 0.9))
        s0 = float(priors.get("s", 2.9 if self.form == "A" else 1.9))
        return torch.tensor([m0, inverse_softplus(s0)], dtype=torch.float32)
