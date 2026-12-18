# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import logging, warnings

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from basecfg import base
from views_hydranet.utils.config_initializer import ConfigInitializer
import pydantic

print("pydantic", pydantic.VERSION)


def try_(label, **kw):
    cfg = base()
    for k, v in kw.items():
        if v == "__DEL__":
            cfg.pop(k, None)
        else:
            cfg[k] = v
    try:
        out = ConfigInitializer(cfg).get_config()
        shown = {k: out.get(k, "<<absent from validated config>>") for k in kw}
        print(f"ACCEPTED  {label}: {shown}")
        return out
    except Exception as e:
        msg = str(e).split("\n")
        print(f"REFUSED   {label}: {' '.join(msg[1:3])[:170]}")


print("--- undeclared keys the package reads: do they survive validation?")
try_(
    "undeclared keys",
    static_top_skip=False,
    decay_gate_weight=0.5,
    cls_valid_mask=True,
    bn_recal_windows=5,
    regression_metrics=["mse"],
)
try_("typo of undeclared key (static_topskip)", static_topskip=False)
try_("typo of undeclared key (decay_gate_wieght)", decay_gate_wieght=0.5)
print("--- accepted and then ignored")
try_("focal params beside weighted_bce", loss_class_alpha=0.75, loss_class_gamma=1.5)
try_("qs99 on a distribution body, supervision 'all'", qs99_weight=0.5, qs99_tau=0.99)
try_("onset_lead/cessation_lag with body_supervision='all'", onset_lead=6, cessation_lag=6)
try_(
    "SS params without ss_schedule",
    ss_epsilon_max=0.5,
    ss_feedback="mean",
    ss_warmup_lessons=10,
    ss_k=5.0,
    ss_reverse=True,
)
try_(
    "ss_schedule='linear' + ss_epsilon_max=0.0 (SS off) + ss_reverse",
    ss_schedule="linear",
    ss_warmup_lessons=15,
    ss_epsilon_max=0.0,
    ss_feedback="mean",
    ss_reverse=True,
)
try_(
    "ss_k beside linear schedule",
    ss_schedule="linear",
    ss_warmup_lessons=15,
    ss_epsilon_max=0.0,
    ss_k=5.0,
)
try_("pushforward_detach_state without pushforward", pushforward_detach_state=True)
try_("sampling_alpha beside 'threshold' strategy", sampling_alpha=2.0, sampling_temperature=10.0)
try_("learning_rate=123.0 beside WarmupDecay", learning_rate=123.0)
try_("scheduler='cosine' (not implemented)", scheduler="cosine")
try_("scheduler='plateau'", scheduler="plateau")
try_("weight_init='he_normal' (not implemented)", weight_init="he_normal")
try_("loss_class='bce'", loss_class="bce", loss_class_pos_weight="__DEL__")
try_(
    "loss_class='focal' + loss_class_pos_weight",
    loss_class="focal",
    loss_class_alpha=0.75,
    loss_class_gamma=1.5,
)
try_(
    "clip_grad_max_norm beside clip_grad_norm=False", clip_grad_norm=False, clip_grad_max_norm=5.0
)
try_(
    "freeze_recurrent_weight beside freeze_recurrent=None",
    freeze_recurrent=None,
    freeze_recurrent_weight=0.3,
)
try_(
    "evaluation_mode='point' + geometric_mean",
    evaluation_mode="point",
    aggregate_method="geometric_mean",
)
try_(
    "aggregate_method='max_aposteriori'",
    evaluation_mode="point",
    aggregate_method="max_aposteriori",
)
try_("n_head_samples=1 on a family", n_head_samples=1)
try_("run_type='testing'", run_type="testing")
try_("warmup_steps beside scheduler='none'", scheduler="none", warmup_steps=7)
print("--- forecast-behaviour combinations")
try_("family + rollout_feedback='mean' (the bloom driver per ADR-070)", rollout_feedback="mean")
try_("family, rollout_feedback omitted", rollout_feedback="__DEL__")
try_("family, freeze_recurrent omitted", freeze_recurrent="__DEL__")
try_("freeze_recurrent='all'", freeze_recurrent="all")
try_("threshold_gate tau=0.999", forecast_composition="threshold_gate", gate_threshold=0.999)
try_("feedback_clamp_log1p beside rollout_feedback='sample'", feedback_clamp_log1p=[1.0, 1.0, 1.0])
try_("max_forecast_to_training_ratio=1e30", max_forecast_to_training_ratio=1e30)
try_("n_posterior_samples=1, n_head_samples=1", n_posterior_samples=1, n_head_samples=1)
try_(
    "derivation threshold 25",
    derivations={
        "binary": [
            {"from": a, "to": a.replace("lr_", "by_"), "threshold": 25}
            for a in ["lr_sb_best", "lr_ns_best", "lr_os_best"]
        ]
    },
)
try_(
    "by_ column listed under log1p",
    transformations={
        "log1p": ["lr_sb_best", "lr_ns_best", "lr_os_best", "by_sb_best"],
        "asinh": [],
        "identity": [],
    },
)
try_(
    "column under two transforms (#718)",
    transformations={
        "log1p": ["lr_sb_best", "lr_ns_best", "lr_os_best"],
        "asinh": ["lr_sb_best"],
        "identity": [],
    },
)
try_("emit_horizons on calibration", emit_horizons=[1, 12])
try_("dump_body_mean", dump_body_mean=True)
try_("sweep=True", sweep=True)
try_("model_time_stamp", model_time_stamp="20260101_000000")
