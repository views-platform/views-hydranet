# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import sys, logging

sys.path.insert(0, sys.argv[1] + "/tests")
logging.disable(logging.CRITICAL)
from conftest import config_3target
from views_hydranet.utils.config_initializer import ConfigInitializer, HydraNetConfig


def try_cfg(label, **ov):
    try:
        c = ConfigInitializer(config_3target(**ov)).get_config()
        print(
            f"ACCEPTED  {label}: features={c['features']} regression_targets={c['regression_targets']} "
            f"classification_targets={c['classification_targets']} rollout_feedback={c.get('rollout_feedback')!r} "
            f"aggregate_method={c.get('aggregate_method')!r} comp={c.get('forecast_composition')!r}"
        )
        return c
    except Exception as e:
        print(f"REFUSED   {label}: {type(e).__name__}: {str(e)[:200]}")


try_cfg("baseline")
try_cfg("features in another order than regression_targets", features=["lr_ns", "lr_sb", "lr_os"])
try_cfg(
    "classification_targets in another order", classification_targets=["by_ns", "by_sb", "by_os"]
)
nb = dict(body="nll_softplus_nb", forecast_composition="soft_gate", evaluation_mode="stochastic")
c = try_cfg("nb + soft_gate, rollout_feedback unset", **nb)
try_cfg("nb + soft_gate, rollout_feedback='mean'", rollout_feedback="mean", **nb)
try_cfg("nb, composition left out", **{k: v for k, v in nb.items() if k != "forecast_composition"})
try_cfg("aggregate_method='max_aposteriori'", aggregate_method="max_aposteriori")
try_cfg("aggregate_method='geometric_mean' (point mode)", aggregate_method="geometric_mean")
try_cfg("ranking body", body="listwise_softplus_point", loss_reg_y_max=10.0)
