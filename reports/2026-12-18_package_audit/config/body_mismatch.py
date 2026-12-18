# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
# Is a saved model's body compared with the run config's body anywhere before a forecast?
import logging, warnings, torch

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from basecfg import base
from views_hydranet.utils.config_initializer import ConfigInitializer
from views_hydranet.utils.utils import choose_model
from views_hydranet.utils.inference_orchestrator import InferenceOrchestrator
from views_hydranet.utils.hydranet_inference import HydraNetInference
from views_hydranet.body.vocabulary import body_name

dev = torch.device("cpu")


def cfg_for(body, **kw):
    c = base()
    c.update(total_hidden_channels=8, body=body, require_cuda=False, **kw)
    return ConfigInitializer(c).get_config()


point = dict(forecast_composition="self_zeroed", n_head_samples=1, rollout_feedback="mean")
cases = [
    (
        "model saved as nll_softplus_truncated_nb",
        cfg_for("nll_softplus_truncated_nb"),
        "run config says nll_softplus_nb",
        cfg_for("nll_softplus_nb"),
        {"lr_sb_best": 1.0, "lr_ns_best": 1.0, "lr_os_best": 1.0},
    ),
    (
        "model saved as mse_softplus_point (output = log1p of a count)",
        cfg_for("mse_softplus_point", **point),
        "run config says listwise_loggain_softplus_point (output = a score, not inverted)",
        cfg_for(
            "listwise_loggain_softplus_point",
            loss_reg_y_max=262143.0,
            max_forecast_to_training_ratio=None,
            **point,
        ),
        None,
    ),
    (
        "model saved as listwise_loggain_softplus_point (output = a score)",
        cfg_for(
            "listwise_loggain_softplus_point",
            loss_reg_y_max=262143.0,
            max_forecast_to_training_ratio=None,
            **point,
        ),
        "run config says mse_softplus_point (output is run through expm1)",
        cfg_for("mse_softplus_point", **point),
        {"lr_sb_best": 1.0, "lr_ns_best": 1.0, "lr_os_best": 1.0},
    ),
]
for saved_label, saved_cfg, run_label, run_cfg, ltv in cases:
    model = choose_model(saved_cfg, dev)  # what ModelArtifactFetcher builds from the sidecar
    try:
        orch = InferenceOrchestrator(run_cfg, model, dev, largest_training_values=ltv)
        inf = HydraNetInference(
            model,
            run_cfg,
            device="cpu",
            freeze_recurrent=orch.freeze_recurrent,
            freeze_recurrent_weight=orch.freeze_recurrent_weight,
        )
        print(
            f"NO ERROR | {saved_label} | {run_label}\n         -> draws/emits from: {inf._emit_distribution!r}; inverse transform + ADR-082 rule applied: {body_name(run_cfg).output_estimates_target}"
        )
    except Exception as e:
        print(f"REFUSED  | {saved_label} | {run_label}: {type(e).__name__} {str(e)[:120]}")
