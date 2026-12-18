# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import logging, warnings, io

warnings.filterwarnings("ignore")
from basecfg import base
from views_hydranet.utils.config_initializer import ConfigInitializer

buf = io.StringIO()
h = logging.StreamHandler(buf)
h.setLevel(logging.WARNING)
logging.getLogger("views_hydranet").addHandler(h)
logging.getLogger("views_hydranet").propagate = False


def try_(label, **kw):
    buf.truncate(0)
    buf.seek(0)
    c = base()
    c.update(kw)
    try:
        out = ConfigInitializer(c).get_config()
        w = [l for l in buf.getvalue().splitlines() if "features" in l]
        print(
            f"ACCEPTED {label}\n   features={out['features']}\n   regression_targets={out['regression_targets']}\n   warning about features/targets: {w[0][:150] if w else 'NONE'}"
        )
    except Exception as e:
        print(f"REFUSED  {label}: {' '.join(str(e).split(chr(10))[1:3])[:200]}")


try_(
    "same names, different order, scheduled sampling off",
    features=["lr_ns_best", "lr_sb_best", "lr_os_best"],
)
try_(
    "same names, different order, scheduled sampling ON (eps 0.5)",
    features=["lr_ns_best", "lr_sb_best", "lr_os_best"],
    ss_schedule="linear",
    ss_warmup_lessons=10,
    ss_epsilon_max=0.5,
    ss_feedback="sample",
)
try_(
    "a feature that is not a target (same count), scheduled sampling off",
    features=["lr_sb_best", "lr_ns_best", "ln_pop"],
    transformations={
        "log1p": ["lr_sb_best", "lr_ns_best", "lr_os_best"],
        "asinh": [],
        "identity": ["ln_pop"],
    },
)
