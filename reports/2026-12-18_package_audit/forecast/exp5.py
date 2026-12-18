# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import sys, logging

sys.path.insert(0, sys.argv[1] + "/tests")
import numpy as np, torch
from collections import namedtuple
from conftest import config_3target
from views_hydranet.utils.config_initializer import ConfigInitializer
from views_hydranet.utils.hydranet_inference import HydraNetInference
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator

logging.disable(logging.CRITICAL)
Out = namedtuple("Out", "reg cls h_next")


class Rec(torch.nn.Module):
    """Point head. Output channel j (target j) is a constant 10*(j+1). Records every input it gets."""

    def __init__(self, dist="standard", npar=1):
        super().__init__()
        self.output_distribution = dist
        self.base = 8
        self.seen = []
        self.npar = npar
        self.w = torch.nn.Parameter(torch.zeros(1))

    def init_hTtime(self, hidden_channels, H, W):
        return torch.zeros((1, hidden_channels, H, W))

    def forward(self, x, h):
        self.seen.append([round(float(x[0, c].mean()), 3) for c in range(x.shape[1])])
        reg = torch.cat(
            [torch.full((1, self.npar, 4, 4), 10.0 * (j + 1)) for j in range(3)], dim=1
        )
        return Out(reg, torch.zeros(1, 3, 4, 4), h)


print(
    "== A. features in another order than regression_targets (accepted by the schema, see exp4) =="
)
cfg = ConfigInitializer(
    config_3target(features=["lr_ns", "lr_sb", "lr_os"], n_posterior_samples=1)
).get_config()
m = Rec()
inf = HydraNetInference(m, cfg, device="cpu")
# volume channel order sb, ns, os with values 1, 2, 3
full = (
    torch.stack([torch.full((4, 4), v) for v in (1.0, 2.0, 3.0)])
    .unsqueeze(0)
    .unsqueeze(0)
    .repeat(1, 3, 1, 1, 1)
)
with torch.no_grad():
    inf.predict(full, origin=1, sample_idx=0, feature_names=["lr_sb", "lr_ns", "lr_os"])
print("model input order the config declares (features):", cfg["features"])
print("input at the last real month (sb=1, ns=2, os=3):   ", m.seen[1])
print("input at the first fed-back month (outputs sb=10, ns=20, os=30):", m.seen[2])

print("== B. retired setting freeze_h ==")
for v in ("none", "hl", "all", "banana"):
    try:
        c = ConfigInitializer(config_3target(freeze_h=v)).get_config()
        print("  freeze_h=%r ACCEPTED; value kept in config: %r" % (v, c.get("freeze_h")))
    except Exception as e:
        print("  freeze_h=%r REFUSED: %s" % (v, str(e)[:150]))

print("== C. model built as one body, run config names another ==")
for model_dist, npar, body, ltv in [
    ("nb", 2, "listwise_softplus_point", None),
    ("standard", 1, "nll_softplus_nb", {"lr_sb": 1.0, "lr_ns": 1.0, "lr_os": 1.0}),
]:
    ov = dict(body=body, n_posterior_samples=1)
    if body.startswith("listwise"):
        ov.update(loss_reg_y_max=100.0, max_forecast_to_training_ratio=None)
    else:
        ov.update(forecast_composition="soft_gate", evaluation_mode="stochastic")
    try:
        c = ConfigInitializer(config_3target(**ov)).get_config()
        o = InferenceOrchestrator(
            c, Rec(model_dist, npar), torch.device("cpu"), largest_training_values=ltv
        )
        i = HydraNetInference(o.model, c, device="cpu")
        print(
            f"  model body distribution={model_dist!r}, config body={body!r}: built with no error; "
            f"inference draws from family={type(i._family).__name__ if i._family else None}, feedback={i.rollout_feedback!r}"
        )
    except Exception as e:
        print(
            f"  model={model_dist!r}, config body={body!r}: REFUSED {type(e).__name__}: {str(e)[:300]}"
        )
