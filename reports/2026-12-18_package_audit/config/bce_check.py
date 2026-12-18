# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import torch, warnings

warnings.filterwarnings("ignore")
from views_hydranet.utils.utils import choose_loss
from views_hydranet.utils.config_initializer import HydraNetConfig

base = dict(
    body="mse_softplus_point",
    regression_targets=["a", "b", "c"],
    classification_targets=["x", "y", "z"],
    max_forecast_to_training_ratio=1000,
)
for lc, extra in (
    ("bce", {}),
    ("focal", dict(loss_class_alpha=0.75, loss_class_gamma=1.5)),
    ("weighted_bce", dict(loss_class_pos_weight=2.0, loss_class_alpha=0.75, loss_class_gamma=1.5)),
):
    cfg = dict(base, loss_class=lc, **extra)
    _, crit, _ = choose_loss(cfg, torch.device("cpu"))
    logits = torch.tensor([[-7.0, 0.3, 4.0]])
    y = torch.tensor([[0.0, 0.0, 1.0]])
    try:
        print(lc, type(crit).__name__, "on raw logits ->", float(crit(logits, y)))
    except Exception as e:
        print(lc, type(crit).__name__, "on raw logits -> RAISES", type(e).__name__, str(e)[:90])
# logits already inside [0,1] (the case that does not raise)
crit = torch.nn.BCELoss()
print(
    "BCELoss on logits in [0,1]:",
    float(crit(torch.tensor([0.2, 0.9]), torch.tensor([0.0, 1.0]))),
    "(treated as probabilities, no error)",
)
