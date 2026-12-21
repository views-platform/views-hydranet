# ruff: noqa
"""Why did calm_lognormal's forecast stop in month 1? (views-hydranet#829, #810)

Runs the model's own calibration evaluation (`main.py -r calibration -e -sa`) with two read-only
taps, and records what the model said in the first forecast month, the month that stopped:

* the lognormal's two numbers per cell and target: `m` (log of the median) and `s` (the spread);
* the gate's probability per cell and target, and whether it lets the draw through
  (`threshold_gate`: gate >= gate_threshold);
* the drawn deaths, and the size limit of ADR-082 per target;
* for every cell, in how many of the months fed to the model before the forecast it had a death
  (a proxy for "the body's loss ever read this cell": the loss reads only cells with deaths).

Two settings (added 2026-12-22, to test whether the forecast's network mode widens the spread):

* `DIAG_MODE`: `as_forecast` (default, the forecast exactly as the package runs it), `bn_batch`
  (every BatchNorm layer uses the statistics of the month it is given instead of the saved ones),
  or `no_dropout` (the locked MC-dropout of ADR-057 switched off);
* `DIAG_EXIT_AFTER=1`: end the process as soon as the files are written, so that a mode in which
  the draw does not stop does not run the whole evaluation.

Nothing in the package is changed: the taps wrap `HydraNetInference._draw_month` and add a
forward pre-hook on the model. The original draw then runs as it always does; it is expected to
stop the run on the size limit, as in the rehearsal. The taps write their files BEFORE that.

Usage, on a pod that has run `pod_run_model.sh` for calm_lognormal (so the venv with
views-hydranet 0.3.0 and the data exist), with the rehearsal's artefact (.pt and .pt.config.json)
in models/calm_lognormal/artifacts/:

    cd <views-models>/models/calm_lognormal
    DIAG_OUT=/workspace/diag WANDB_MODE=offline <venv>/bin/python \
        <path>/diagnose_first_month.py -r calibration -e -sa

Arguments after the script name are passed to main.py unchanged. Output in $DIAG_OUT:
`first_month.npz` (arrays) and `summary.json` (numbers); the summary is also printed to the log
between lines `=== DIAG SUMMARY ===` and `=== END DIAG SUMMARY ===`.
"""

import json
import math
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

from views_hydranet.utils.hydranet_inference import HydraNetInference

OUT = Path(os.environ.get("DIAG_OUT", "diag_out"))
QUANTILES = [0.5, 0.9, 0.99, 0.999, 1.0]

MODE = os.environ.get("DIAG_MODE", "as_forecast")
if MODE not in ("as_forecast", "bn_batch", "no_dropout"):
    raise SystemExit(f"DIAG_MODE must be as_forecast, bn_batch or no_dropout; got {MODE!r}")

_state = {"done": False, "ever": None, "last": None, "months_seen": 0, "hooked": set()}


def _pre_hook(module, args):
    """Count, per cell and input channel, the months with a death among the inputs fed so far."""
    if MODE == "bn_batch":
        for layer in module.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.train()
    if _state["done"]:
        return
    x = args[0].detach()
    _state["last"] = (x[0] > 0).cpu()
    pos = (x[0] > 0).to(torch.int32).cpu()  # [C, H, W]; inputs are log1p(deaths), so 0 stays 0
    _state["ever"] = pos if _state["ever"] is None else _state["ever"] + pos
    _state["months_seen"] += 1


def _hook_model(self):
    if id(self.model) not in _state["hooked"]:
        self.model.register_forward_pre_hook(_pre_hook)
        _state["hooked"].add(id(self.model))
    if MODE == "no_dropout":
        # `set_locked_dropout(False)` alone would leave each dropout layer in train mode, unlocked:
        # ordinary dropout with a fresh mask at every forward. Evaluation mode switches it off.
        for layer in self.model.modules():
            if type(layer).__name__ == "LockedDropout":
                layer.locked = False
                layer.eval()


def _q(values):
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), **{f"q{q}": float(np.quantile(v, q)) for q in QUANTILES}}


def _summarise(self, reg, prob, body, delivered, context):
    cfg = self.config
    targets = list(cfg["regression_targets"])
    tau = cfg.get("gate_threshold")
    npar = self._family.n_params
    reg = reg.detach().cpu().double().numpy()[0]  # [n_reg*2, H, W]
    gate = prob.detach().cpu().double().numpy()[0]  # [n_cls, H, W]
    body = body.detach().cpu().double().numpy()[0]  # [n_reg, H, W]
    delivered = delivered.detach().cpu().double().numpy()[0]
    ever = _state["ever"].numpy() if _state["ever"] is not None else None
    limits = list(self._largest_allowed)
    out = {
        "context": context,
        "mode": MODE,
        "batch_size_seen": int(prob.shape[0]),
        "gate_threshold": tau,
        "months_fed_before_forecast_counted": _state["months_seen"],
        "targets": {},
    }
    arrays = {"gate": gate.astype(np.float32), "draw_body": body.astype(np.float32),
              "draw_delivered": delivered.astype(np.float32)}
    if ever is not None:
        arrays["months_with_death_in_input"] = ever.astype(np.int32)
    for j, t in enumerate(targets):
        m = reg[j * npar]
        s = reg[j * npar + 1]
        arrays[f"m_{t}"] = m.astype(np.float32)
        arrays[f"s_{t}"] = s.astype(np.float32)
        g = gate[j]
        open_ = g >= tau
        L = limits[j]
        # Chance that one draw in a cell is above the limit: P(ln Z > ln L) = 1 - Phi((ln L - m)/s).
        z = (math.log(L) - m) / s
        p_over = 0.5 * np.vectorize(math.erfc)(z / math.sqrt(2.0))
        trained = (ever[j] > 0) if ever is not None and ever.shape[0] > j else None
        last = _state["last"].numpy()[j] if _state["last"] is not None else None
        over = delivered[j] > L
        rows, cols = np.nonzero(over)
        cells = [
            {
                "row": int(r), "col": int(c), "m": float(m[r, c]), "s": float(s[r, c]),
                "median_deaths": float(math.exp(m[r, c])), "gate": float(g[r, c]),
                "draw": float(delivered[j][r, c]),
                "months_with_death_in_input": int(ever[j][r, c]) if trained is not None else None,
            }
            for r, c in zip(rows, cols)
        ]
        tgt = {
            "limit": L,
            "cells_open": int(open_.sum()),
            "cells_above_limit": int(over.sum()),
            "above_limit_cells": cells,
            "expected_cells_above_limit_per_month_open": float(p_over[open_].sum()),
            "m_all": _q(m), "s_all": _q(s), "m_open": _q(m[open_]), "s_open": _q(s[open_]),
            "cells_with_s_above": {str(k): int((s > k).sum()) for k in (3, 5, 10, 20)},
            "open_cells_with_s_above": {str(k): int((s[open_] > k).sum()) for k in (3, 5, 10, 20)},
        }
        if last is not None:
            # The same cells in every mode: a death in the origin month's input.
            tgt["cells_death_in_origin_month"] = int(last.sum())
            tgt["s_death_in_origin_month"] = _q(s[last])
            tgt["m_death_in_origin_month"] = _q(m[last])
        if trained is not None:
            for name, mask in (("open_with_death_in_input", open_ & trained),
                               ("open_never_death_in_input", open_ & ~trained)):
                tgt[f"cells_{name}"] = int(mask.sum())
                tgt[f"s_{name}"] = _q(s[mask])
                tgt[f"expected_above_limit_{name}"] = float(p_over[mask].sum())
        out["targets"][t] = tgt
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "first_month.npz", **arrays)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print("=== DIAG SUMMARY ===", flush=True)
    print(json.dumps(out, indent=1), flush=True)
    print("=== END DIAG SUMMARY ===", flush=True)


_original_draw = HydraNetInference._draw_month
_original_init = HydraNetInference.__init__


def _init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    _hook_model(self)


def _draw(self, reg, prob, generator, *, context):
    if _state["done"]:
        return _original_draw(self, reg, prob, generator, context=context)
    _state["done"] = True
    # The same draw the package makes, from a copy of the same stream, so the original call below
    # is untouched and reproduces the rehearsal's stop.
    from views_hydranet.distributions.sampling import apply_gate_to_draws, draw_per_target

    g2 = torch.Generator(device="cpu")
    g2.set_state(generator.get_state())
    body = draw_per_target(reg.detach().to("cpu"), self._family, g2)
    delivered = apply_gate_to_draws(
        body, prob.detach().to("cpu"), self._composition, self.config.get("gate_threshold"), g2
    ).to(torch.float32)
    _summarise(self, reg, prob, body, delivered, context)
    if os.environ.get("DIAG_EXIT_AFTER") == "1":
        print("=== DIAG EXIT AFTER FIRST MONTH ===", flush=True)
        os._exit(0)
    return _original_draw(self, reg, prob, generator, context=context)


HydraNetInference.__init__ = _init
HydraNetInference._draw_month = _draw

if __name__ == "__main__":
    sys.argv = ["main.py"] + sys.argv[1:]
    # The full path: ModelPathManager reads the model name from main.py's __file__ (found on the pod).
    runpy.run_path(str(Path("main.py").resolve()), run_name="__main__")
