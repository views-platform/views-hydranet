# ruff: noqa
"""Why did tidal_lantern's forecast stop, and how close is copper_kettle? (views-models#828)

Runs the model's own calibration evaluation (`main.py -r calibration -e -sa`) with read-only taps
and records what the model said in ONE forecast month of origin 335, pass 0, trajectory 0 (month
`DIAG_MONTH`, default 1; the 300-lesson tidal_lantern run stopped in month 6), for a body with
two parameters per cell and target, `(mu, theta)`: the negative binomial (`nb`, copper_kettle) or
the zero-truncated negative binomial (`truncated_nb`, tidal_lantern). Nothing in the package is
changed: the taps wrap `HydraNetInference._draw_month` and add a forward pre-hook.

Recorded per target:
* `mu` and `theta` per cell, the gate, the body's draw and the delivered draw, the ADR-082 limit;
* for each cell, in how many months before the inspected month it had a death (input months, plus
  for `DIAG_MONTH` > 1 the forecast months before it, whose inputs are the model's own fed-back draws);
* the cells above the limit with `mu`, `theta`, `mu/theta`, gate and history;
* quantiles of `theta`, `mu` and `mu/theta` over all cells, cells the gate lets through, and cells
  with a death in the origin month; how many cells have `theta` at the package's floor (1e-6);
* the EXPECTED number of cells above the limit, from the model's own `(mu, theta)`:
  P(Y > L) = P(lambda > L) with lambda ~ Gamma(theta, rate theta/mu) (the Poisson around lambda is
  negligible at L ~ 1e6), divided by P(Y > 0) for the truncated body. If the observed count is far
  above this, the SAMPLER is wrong; if it matches, the model's parameters are the cause.
* a sampler check: in the 20 cells with the largest P(Y > L), N_CHECK fresh draws from the
  package's own `family.sample`, the share above L against P(Y > L), and the draws' mean against
  the family's mean.

Settings: `DIAG_MODE` = `as_forecast` (default) | `bn_batch` (BatchNorm uses the month's own
statistics) | `no_dropout` (MC dropout off); `DIAG_MONTH=N` inspects forecast month N (default 1);
`DIAG_EXIT_AFTER=1` ends the process after the files are written. Output in $DIAG_OUT:
`month_<N>.npz`, `summary.json`; the summary is also printed
between `=== DIAG SUMMARY ===` and `=== END DIAG SUMMARY ===`.

    cd <views-models>/models/<model>
    DIAG_OUT=/workspace/diag DIAG_MONTH=6 DIAG_EXIT_AFTER=1 WANDB_MODE=offline <venv>/bin/python \
        <path>/diagnose_nb_first_month.py -r calibration -e -sa
"""

import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(os.environ.get("DIAG_OUT", "diag_out"))
QUANTILES = [0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0]
N_CHECK = int(os.environ.get("DIAG_N_CHECK", "20000"))
THETA_FLOOR = 1e-6  # nb_core._EPS in 0.3.1

DIAG_MONTH = int(os.environ.get("DIAG_MONTH", "1"))
if DIAG_MONTH < 1:
    raise SystemExit(f"DIAG_MONTH must be 1 or more; got {DIAG_MONTH}")

MODE = os.environ.get("DIAG_MODE", "as_forecast")
if MODE not in ("as_forecast", "bn_batch", "no_dropout"):
    raise SystemExit(f"DIAG_MODE must be as_forecast, bn_batch or no_dropout; got {MODE!r}")

_state = {"done": False, "ever": None, "last": None, "months_seen": 0, "hooked": set()}


def tail_probability(mu, theta, limit, truncated):
    """P(Y > limit) for NB(mu, theta), or for NB | Y > 0 when `truncated`. float64 tensors.

    Uses P(Y > L) ~= P(lambda > L), lambda ~ Gamma(theta, rate theta/mu): exact up to the Poisson
    noise around lambda, which is ~sqrt(L) and negligible against L ~ 1e6. Checked against the
    exact NB survival (scipy) to 0.2% for L >= 1e4; at L = 50 it is off by half, so it refuses
    small limits. The real limits are 1000 x the largest training value (1.669e6 for ns).
    """
    if limit < 1e4:
        raise ValueError(f"tail_probability is only accurate for limits >= 1e4, got {limit}")
    mu = mu.double().clamp_min(THETA_FLOOR)
    theta = theta.double().clamp_min(THETA_FLOOR)
    p = torch.special.gammaincc(theta, limit * theta / mu)
    if truncated:
        log_p0 = theta * (torch.log(theta) - torch.log(theta + mu))
        p_pos = (-torch.expm1(log_p0)).clamp_min(1e-300)
        p = (p / p_pos).clamp_max(1.0)
    return p


def _q(values):
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), **{f"q{q}": float(np.quantile(v, q)) for q in QUANTILES}}


def _pre_hook(module, args):
    if MODE == "bn_batch":
        for layer in module.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.train()
    if _state["done"]:
        return
    x = args[0].detach()
    _state["last"] = (x[0] > 0).cpu()
    pos = (x[0] > 0).to(torch.int32).cpu()
    _state["ever"] = pos if _state["ever"] is None else _state["ever"] + pos
    _state["months_seen"] += 1


def _hook_model(self):
    if id(self.model) not in _state["hooked"]:
        self.model.register_forward_pre_hook(_pre_hook)
        _state["hooked"].add(id(self.model))
    if MODE == "no_dropout":
        for layer in self.model.modules():
            if type(layer).__name__ == "LockedDropout":
                layer.locked = False
                layer.eval()


def summarise(family, family_name, reg, prob, body, delivered, limits, targets, tau,
              ever=None, last=None, context="", generator_seed=0):
    """Pure summary of one month: arrays in, (summary dict, arrays dict) out. Tested on CPU."""
    if family.n_params != 2:
        raise SystemExit(f"this script reads (mu, theta); family {family_name} has {family.n_params}")
    truncated = family_name == "truncated_nb"
    reg_t = reg.detach().cpu().double()[0]
    gate = prob.detach().cpu().double().numpy()[0]
    body = body.detach().cpu().double().numpy()[0]
    delivered = delivered.detach().cpu().double().numpy()[0]
    out = {"context": context, "mode": MODE, "family": family_name, "gate_threshold": tau,
           "months_fed_before_forecast_counted": _state["months_seen"], "targets": {}}
    arrays = {"gate": gate.astype(np.float32), "draw_body": body.astype(np.float32),
              "draw_delivered": delivered.astype(np.float32)}
    if ever is not None:
        arrays["months_with_death_in_input"] = ever.astype(np.int32)
    gen = torch.Generator().manual_seed(generator_seed)
    for j, t in enumerate(targets):
        mu_t, th_t = reg_t[2 * j], reg_t[2 * j + 1]
        mu, th = mu_t.numpy(), th_t.numpy()
        ratio = mu / np.maximum(th, THETA_FLOOR)
        L = float(limits[j])
        p_over = tail_probability(mu_t, th_t, L, truncated).numpy()
        g = gate[j]
        open_ = g >= tau
        over = delivered[j] > L
        hist = ever[j] if ever is not None and ever.shape[0] > j else None
        arrays[f"mu_{t}"] = mu.astype(np.float32)
        arrays[f"theta_{t}"] = th.astype(np.float32)
        arrays[f"p_over_{t}"] = p_over.astype(np.float32)
        rows, cols = np.nonzero(over)
        cells = [{"row": int(r), "col": int(c), "mu": float(mu[r, c]), "theta": float(th[r, c]),
                  "mu_over_theta": float(ratio[r, c]), "gate": float(g[r, c]),
                  "draw": float(delivered[j][r, c]), "p_over": float(p_over[r, c]),
                  "months_with_death_in_input": int(hist[r, c]) if hist is not None else None}
                 for r, c in zip(rows, cols)]
        tgt = {
            "limit": L, "cells_open": int(open_.sum()), "cells_above_limit": int(over.sum()),
            "above_limit_cells": cells,
            # one draw per cell: expected count above L among cells the gate lets through
            "expected_cells_above_limit_open": float(p_over[open_].sum()),
            "expected_cells_above_limit_if_all_open": float(p_over.sum()),
            "theta_all": _q(th), "theta_open": _q(th[open_]),
            "mu_all": _q(mu), "mu_open": _q(mu[open_]),
            "mu_over_theta_open": _q(ratio[open_]),
            "cells_theta_at_floor": int((th <= THETA_FLOOR * 1.01).sum()),
            "open_cells_theta_below": {str(k): int((th[open_] < k).sum()) for k in (1e-4, 1e-3, 1e-2, 1e-1)},
        }
        if last is not None:
            lm = last[j]
            tgt["cells_death_in_origin_month"] = int(lm.sum())
            tgt["theta_death_in_origin_month"] = _q(th[lm])
            tgt["mu_death_in_origin_month"] = _q(mu[lm])
        if hist is not None:
            tgt["cells_open_never_death_in_input"] = int((open_ & (hist == 0)).sum())
            tgt["expected_above_limit_open_never_death_in_input"] = float(p_over[open_ & (hist == 0)].sum())
        # Sampler check in the cells with the largest P(Y > L).
        flat = np.argsort(p_over, axis=None)[::-1][:20]
        rr, cc = np.unravel_index(flat, p_over.shape)
        pm = torch.stack([mu_t[rr, cc], th_t[rr, cc]], dim=-1).to(reg.dtype)
        draws = family.sample(pm, N_CHECK, gen).double()  # [20, N_CHECK]
        fam_mean = family.mean(pm).double()
        tgt["sampler_check"] = [
            {"row": int(r), "col": int(c), "mu": float(mu[r, c]), "theta": float(th[r, c]),
             "p_over_formula": float(p_over[r, c]),
             "share_over_in_draws": float((draws[i] > L).double().mean()),
             "mean_formula": float(fam_mean[i]), "mean_draws": float(draws[i].mean()),
             "median_draws": float(draws[i].median())}
            for i, (r, c) in enumerate(zip(rr, cc))
        ]
        out["targets"][t] = tgt
    return out, arrays


def is_inspected_month(context, month):
    """True for the month the forecast labels `... origin <o>, pass 0, trajectory 0, month <month>`."""
    return context.startswith("forecast, origin ") and context.endswith(
        f", pass 0, trajectory 0, month {month}")


def _write(out, arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"month_{DIAG_MONTH}.npz", **arrays)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print("=== DIAG SUMMARY ===", flush=True)
    print(json.dumps(out, indent=1), flush=True)
    print("=== END DIAG SUMMARY ===", flush=True)


def install():
    from views_hydranet.utils.hydranet_inference import HydraNetInference

    original_draw = HydraNetInference._draw_month
    original_init = HydraNetInference.__init__

    def _init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        _hook_model(self)

    def _draw(self, reg, prob, generator, *, context):
        if _state["done"] or not is_inspected_month(context, DIAG_MONTH):
            return original_draw(self, reg, prob, generator, context=context)
        _state["done"] = True
        from views_hydranet.distributions.sampling import apply_gate_to_draws, draw_per_target

        g2 = torch.Generator(device="cpu")
        g2.set_state(generator.get_state())
        body = draw_per_target(reg.detach().to("cpu"), self._family, g2)
        delivered = apply_gate_to_draws(
            body, prob.detach().to("cpu"), self._composition, self.config.get("gate_threshold"), g2
        ).to(torch.float32)
        ever = _state["ever"].numpy() if _state["ever"] is not None else None
        last = _state["last"].numpy() if _state["last"] is not None else None
        out, arrays = summarise(
            self._family, self._emit_distribution, reg.detach().to("cpu"), prob, body, delivered,
            list(self._largest_allowed), list(self.config["regression_targets"]),
            self.config.get("gate_threshold"), ever=ever, last=last, context=context)
        _write(out, arrays)
        if os.environ.get("DIAG_EXIT_AFTER") == "1":
            print(f"=== DIAG EXIT AFTER MONTH {DIAG_MONTH} ===", flush=True)
            os._exit(0)
        return original_draw(self, reg, prob, generator, context=context)

    HydraNetInference.__init__ = _init
    HydraNetInference._draw_month = _draw


if __name__ == "__main__":
    install()
    sys.argv = ["main.py"] + sys.argv[1:]
    runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
