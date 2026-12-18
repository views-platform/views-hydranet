# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import logging, warnings, torch

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from basecfg import base
from views_hydranet.utils.config_initializer import ConfigInitializer
from views_hydranet.train.training_engine import make

c = base()
c.update(total_hidden_channels=8, require_cuda=False, loss_class="bce")
c.pop("loss_class_pos_weight")
cfg = ConfigInitializer(c).get_config()  # accepted by the schema
model, criterion, opt, sch = make(cfg, torch.device("cpu"))
x = torch.rand(1, 3, 32, 32) * 3
h = model.init_hTtime(hidden_channels=model.base, H=32, W=32).float()
out = model(x, h)
cls = out.cls if hasattr(out, "cls") else out[1]
print(
    "classification head output range (onset_bias_init=-7):",
    float(cls.min()),
    "to",
    float(cls.max()),
)
try:
    print("loss:", float(criterion[1](cls[:, 0], torch.zeros_like(cls[:, 0]))))
except Exception as e:
    print("loss_class='bce' on the real head RAISES:", type(e).__name__, str(e)[:80])
