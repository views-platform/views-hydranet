"""
ConfigInitializer: Canonical Entry Point for HydraNet Configuration.
"""

import logging
from collections.abc import Callable
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from views_hydranet.body.vocabulary import (
    BODY_NAMES,
    RANKING_LOSSES,
    check_body,
    refuse_old_body_settings,
)
from views_hydranet.distributions import resolve_family

logger = logging.getLogger(__name__)


# --- TRANSFORMATION REGISTRY ---
TRANSFORMS: dict[str, tuple[Callable, Callable]] = {
    "log1p": (np.log1p, np.expm1),
    "asinh": (np.arcsinh, np.sinh),
    "identity": (lambda x: x, lambda x: x),
}

# --- BODY-SUPERVISION VALUES (ADR-065 amend. 2026-07-28) ---
# The single validated front door for WHERE the POINT body is supervised. Single authority for
# the allowed keywords (reused by the resolver). 'all' = the all-cell foundation.
BODY_SUPERVISION_VALUES: tuple[str, ...] = ("all", "active")

# authority for the LEGACY output_distribution values (ADR-067). The valid set is this tuple
# UNIONED with the registered distribution-family names (`family_names()`); the two must stay
# disjoint (C-197) so a legacy config never silently routes to a new family.
LEGACY_OUTPUT_DISTRIBUTIONS: tuple[str, ...] = ("standard",)

# Removed on 2026-11-17 (views-hydranet issue #628, ADR-079 §4) and kept under the git tag below.
# Named here so a config or a saved model that still uses one is refused with the reason.
REMOVED_BODIES_TAG = "archive/unused-bodies-2026-11-17"
REMOVED_OUTPUT_DISTRIBUTIONS: tuple[str, ...] = (
    "zinb",
    "hurdle_nb",
    "hurdle_lognormal",
    "hurdle_shrinkage",
    "dense_nb",
)
#: Config settings that only the removed bodies read. Refused, not silently ignored (C-324).
REMOVED_BODY_SETTINGS: tuple[str, ...] = (
    "loss_reg_theta_init",
    "learnable_theta",
    "emit_family_core",
    "pi_penalty_weight",
    "pi_penalty_prior_logit",
)


def check_output_distribution(name: str) -> None:
    """Raise ``ValueError`` unless ``name`` is a body this package has.

    The one check, used by the config schema, by ``choose_model`` (every model build, including
    the reload of a saved model from its sidecar) and by ``HydraNetInference`` (which also sees a
    model unpickled without a sidecar). Torch-free.
    """
    from views_hydranet.distributions import family_names

    known = [*LEGACY_OUTPUT_DISTRIBUTIONS, *sorted(family_names())]
    if name in known:
        return
    err_msg = f"output_distribution={name!r} is not a body this package has. Known: {known}."
    if name in REMOVED_OUTPUT_DISTRIBUTIONS:
        err_msg += (
            f" {name!r} was removed on 2026-11-17 and is kept under the git tag "
            f"{REMOVED_BODIES_TAG} (views-hydranet issue #628). A model saved with it cannot be "
            "loaded by this version."
        )
    logger.error(err_msg)
    raise ValueError(err_msg)


#: The activations a `standard` regression head can apply (ADR-079 Rule 1, amended 2026-11-20,
#: issue #632). The setting `reg_activation` stays so that a second activation can be added here
#: later; today softplus is the only one. ReLU was removed: its heads died on rare targets (C-178).
IMPLEMENTED_REG_ACTIVATIONS: tuple[str, ...] = ("softplus",)


def check_reg_activation(name: object) -> None:
    """Raise ``ValueError`` unless ``name`` is an implemented regression-head activation.

    The one check, used by the config schema and by the model (every model build, including the
    reload of a saved model). Torch-free.
    """
    if name in IMPLEMENTED_REG_ACTIVATIONS:
        return
    err_msg = (
        f"reg_activation={name!r} is not implemented. Only {list(IMPLEMENTED_REG_ACTIVATIONS)} "
        "is implemented at present (ADR-079 Rule 1, views-hydranet issue #632)."
    )
    logger.error(err_msg)
    raise ValueError(err_msg)


# The values `rollout_feedback` accepts once resolved (None, the default, resolves to one of them
# at forecast time). 'teacher_forced' fed the real month instead of the forecast; it was removed on
# 2026-11-20 (issue #634), when the owner decided there will be no more teacher forcing. Kept
# under the tag below for comparison only: rebuild it from scratch, never restore it.
ROLLOUT_FEEDBACKS: tuple[str, ...] = ("mean", "sample")
REMOVED_TEACHER_FORCING_TAG = "archive/teacher-forced-2026-11-20"


def check_rollout_feedback(value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is None (resolved later) or in ROLLOUT_FEEDBACKS.

    The one check, used by the config schema and by the forecast code. Torch-free.
    """
    if value is None or value in ROLLOUT_FEEDBACKS:
        return
    err_msg = (
        f"rollout_feedback={value!r} is not accepted. Use None (auto), "
        f"{', '.join(repr(v) for v in ROLLOUT_FEEDBACKS)}."
    )
    if value == "teacher_forced":
        err_msg += (
            " 'teacher_forced' was removed on 2026-11-20 (views-hydranet issue #634): there is no"
            f" teacher forcing. The last code is under the git tag {REMOVED_TEACHER_FORCING_TAG},"
            " for comparison only."
        )
    logger.error(err_msg)
    raise ValueError(err_msg)


# Removed on 2026-11-18 (views-hydranet issue #631): regression losses no config used, and the
# settings only they read. Kept under the git tag below for comparison only: a loss wanted again
# is rebuilt from scratch, not restored. Since #633 a loss is named only through `body`.
# Removed on 2026-12-18 (views-hydranet issue #769, story #782). `feedback_clamp_log1p` capped the
# value fed back in a forecast. A model that needs such a cap is broken, and a cap hides it: the
# run stops on a value out of range (ADR-082). No model config set it.
REMOVED_FEEDBACK_CLAMP_TAG = "archive/feedback-clamp-2026-12-18"
REMOVED_FEEDBACK_SETTINGS: tuple[str, ...] = ("feedback_clamp_log1p",)

REMOVED_LOSSES_TAG = "archive/unused-losses-2026-11-18"
#: Config settings that only the removed losses read. Refused, not silently ignored (C-324).
REMOVED_LOSS_SETTINGS: tuple[str, ...] = (
    "loss_reg_huber_delta",
    "loss_reg_a",
    "loss_reg_c",
    "loss_reg_pareto_alpha",
    "loss_reg_sigma",
    "learnable_sigma",
)


# authority for the forecast-composition axis (ADR-069, Epic #183): how a trained gate + body
# combine into the emitted forecast. self_zeroed = body carries its own zeros (no gate); soft_gate
# = per-draw Bernoulli(gate) × body; threshold_gate = full body where gate ≥ τ else 0 (τ =
# gate_threshold).
FORECAST_COMPOSITIONS: tuple[str, ...] = ("self_zeroed", "soft_gate", "threshold_gate")

#: ADR-073: (trained family, emitted family) pairs whose heads mean the same thing. Stated, not
#: derived from the number of parameters (#802).
EMIT_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {("nb", "truncated_nb"), ("truncated_nb", "nb")}
)
_GATE_COMPOSITIONS: tuple[str, ...] = ("soft_gate", "threshold_gate")  # use an external gate


def validate_body_nll_denominator_pair(
    denominator: "str | None", distribution: str, body_supervision: str
) -> None:
    """The ONE statement of when ``body_nll_denominator`` is meaningful. Raises if it is not.

    Called from two places on purpose, not duplicated into them:

    * ``HydraNetConfig.reject_ignored_body_nll_denominator`` — the pydantic path, which every
      production config takes.
    * ``utils.choose_loss`` — for callers that hand it a plain dict and therefore never ran
      pydantic at all (a raw ``get_hp_config()``, a measurement driver, a pre-schema config).
      Same precedent as ``HydraNetInference.__init__`` re-rejecting the inert clamp.

    An earlier version had the family rule in both places and the supervision rule in only one,
    so a dict caller could still reach the exactly-inert pair the supervision rule exists to
    refuse. One function removes that asymmetry by construction (/review-diff, PR #398).

    ``"all_cells"`` requires:

    * the body's ``distribution == "truncated_nb"`` — every other family already reduces over all
      cells, so the flag would change nothing (**C-324**); and
    * ``body_supervision == "all"`` — under ``"active"`` the supervision mask IS a positive mask
      (``resolve_body_supervision(0, 0, thr)`` returns exactly ``window > event_threshold``), so
      the denominator collapses back to the positive count and the flag is bit-identical to
      ``"positives"`` (**C-331**). With non-zero lead/lag it is attenuated by the dilation
      instead, which is still not the joint hurdle NLL's denominator.
    """
    if denominator is None or denominator == "positives":
        return
    if distribution != "truncated_nb":
        err_msg = (
            f"body_nll_denominator={denominator!r} requires body='nll_softplus_truncated_nb' "
            f"(got a body with distribution {distribution!r}). Every other family already "
            "reduces over all cells, "
            f"so the flag would be inert — see C-324."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    if body_supervision != "all":
        err_msg = (
            f"body_nll_denominator={denominator!r} requires body_supervision='all' (got "
            f"{body_supervision!r}). Under 'active' the supervision mask is itself a positive "
            f"mask, so the denominator collapses to the positive count and the flag is inert "
            f"(bit-identical at lead=lag=0) — see C-331."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)


class HydraNetConfig(BaseModel):
    """
    The Exhaustive 'Minimum Strict Set' for HydraNet operations.
    Matches the pipeline configuration 1-to-1.
    """

    # 1. High-Level Partitioning
    run_type: str = Field(
        ..., description="Partition: calibration, validation, forecasting, or testing"
    )
    steps: list[int] = Field(..., description="List of forecast steps")
    time_steps: int = Field(..., description="Checksum for 'steps'")
    # The model's partition table (config_partitions.py in views-models), one entry per run type,
    # each ``{"train": (first month, last month), "test": (first month, last month)}``.
    # views-pipeline-core puts it into the config, with the forecasting entry already moved to the
    # month the run was asked for. A run reads the entry of its own run type, and only through
    # HydranetManager._partition_months, which refuses a missing or malformed one (#695).
    # ⛔ Declared here, not merely let through by `extra="allow"` (the W-22 trap, C-435). They
    # default to None because a run needs only its own entry.
    calibration: Dict[str, Any] | None = Field(default=None)
    validation: Dict[str, Any] | None = Field(default=None)
    forecasting: Dict[str, Any] | None = Field(default=None)

    # 2. Data Slicing & Scaling (The Physics)
    input_channels: int = Field(..., ge=1, description="Checksum for 'features'")
    output_channels: int = Field(..., ge=1, description="Channels per model head")
    regression_targets: list[str] = Field(
        ..., description="Intensity mission (must start with lr_)"
    )
    classification_targets: list[str] = Field(..., description="Binary mission")
    identity_cols: list[str] = Field(..., description="Columns to be excluded from features")
    features: list[str] = Field(..., description="Exhaustive list of predictive signals")

    # ADR 046 Symmetric Lifecycle (Transformations vs Derivations)
    transformations: Dict[str, List[str]] = Field(
        ..., description="Mapping of scaling method to columns"
    )
    derivations: Dict[str, List[Dict[str, Any]]] = Field(
        default_factory=dict, description="Instructional feature engineering"
    )

    # 3. Spatiotemporal Topology
    height: int = Field(..., ge=1)
    width: int = Field(..., ge=1)
    index_names: list[str] = Field(..., description="Column names used as the DataFrame index")
    time_col: str = Field(...)
    id_col: str = Field(...)
    spatial_cols: list[str] = Field(...)
    row_offset: int = Field(...)
    col_offset: int = Field(...)

    # 4. Training Architecture
    model: str = Field(...)
    window_dim: int = Field(...)
    total_hidden_channels: int = Field(...)
    dropout_rate: float = Field(..., ge=0.0, le=1.0)
    weight_init: str = Field(
        ...,
        description=(
            "'xavier_norm', 'xavier_uni' or 'kaiming_uni': the scheme for every convolution "
            "weight "
            "(Conv2d and ConvTranspose2d) and every Linear weight. Biases keep torch's default "
            "(the forget gates start near 1, #774); BatchNorm keeps weight 1 and bias 0. Until "
            "2026-12-21 the twelve upsampling layers were left at torch's default (#761)."
        ),
    )

    # 5. Optimization
    learning_rate: float = Field(
        ...,
        gt=0.0,
        description=(
            "With scheduler 'none': the learning rate, in every lesson. With scheduler "
            "'WarmupDecay': NOT the learning rate of the network's weights, which the scheduler "
            "sets by itself; it is then only the rate of the loss balancer's own parameters, and "
            "of nothing at all when freeze_multitask_balancer is on."
        ),
    )
    weight_decay: float = Field(..., ge=0.0)
    windows_per_lesson: int = Field(..., ge=1)
    scheduler: str = Field(
        ...,
        description=(
            "What sets the learning rate. 'WarmupDecay': in lesson k the rate of the network's "
            "weights is d**-0.5 * min(k**-0.5, k * warmup_steps**-1.5), with "
            "d = window_dim**2 * input_channels; it rises until lesson warmup_steps and falls "
            "after it, and learning_rate plays no part. 'none': the rate is learning_rate in "
            "every lesson. No other name is accepted."
        ),
    )
    warmup_steps: int = Field(..., ge=1)
    clip_grad_norm: bool = Field(...)
    clip_grad_max_norm: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "C-314: the max_norm passed to clip_grad_norm_ when clip_grad_norm is True. "
            "Was a literal 1.0 in training_engine, so the threshold could not be tuned from a "
            "config at all; 1.0 is the default so every pre-existing config is unchanged. "
            "Covers model.parameters() only — the MultiTaskLoss log_vars are a separate optimizer "
            "param group and remain unclipped (C-314, open)."
        ),
    )

    # 6. Loss Functions
    # The regression body (ADR-081, issue #633): one value from `views_hydranet.body.vocabulary`
    # (`BODY_NAMES`), spelled `<loss>_<activation>_<emit>`. It replaced `loss_reg`,
    # `output_distribution` and `reg_activation`; a config writing any of those is refused.
    # `body_distribution` and `body_loss` below are what the value fixes, not settings.
    body: str = Field(...)
    loss_class: str = Field(...)
    # FocalLoss params (loss_class='focal')
    loss_class_gamma: float | None = Field(default=None)
    loss_class_alpha: float | None = Field(default=None)
    # Classification head bias initialization (C-44)
    onset_bias_init: float | None = Field(default=None)
    # body_supervision (ADR-065 + amend. 2026-07-28): the single validated front door for WHERE the
    # POINT body is supervised in training. 'all' = every cell (default; foundation). 'active' = a
    # supervision WINDOW around conflict activity, with asymmetric temporal radii onset_lead
    # (months before onset) + cessation_lag (months after cessation). Endpoints: active,0,0 =
    # per-step positives (=pos_cells); active,W,W = active-cell timelines (=pos_timelines).
    # Resolved by body_supervision.resolve_body_supervision; validated by validate_body_supervision
    # (values) + validate_body_supervision_latent (C-193). Retires the 3 body_mask keywords.
    body_supervision: str = Field(default="all")
    onset_lead: int = Field(default=0, ge=0)
    cessation_lag: int = Field(default=0, ge=0)
    # The structure penalty (2026-10-21 prereg): an additive term matching the within-block
    # dispersion of the composed field to the truth's, at the k = 2 and 8 fixed in
    # `_STRUCT_BLOCKS`. Default 0.0 = byte-identical no-op, the repo's default-off-flag pattern.
    # ⛔ Declared here, not only read via `config.get`, so a roster config setting it against a
    # PUBLISHED package that lacks the field fails the schema instead of being silently accepted
    # under `extra="allow"` — the W-22 trap, which cost one confounded arm.
    struct_penalty_weight: float = Field(default=0.0, ge=0.0)
    # QS99 tail regularizer (C-48): strict when hurdle active + weight > 0.
    qs99_weight: float | None = Field(default=None, ge=0.0)
    qs99_tau: float | None = Field(default=None, gt=0.0, lt=1.0)
    # Per-target regression loss weights (C-87): None = uniform.
    target_weights: Dict[str, float] | None = Field(default=None)
    # Ranking body (body='listwise_softplus_point'): the grid's truth MAXIMUM in raw counts, which
    # declares the dyadic level set 0..ceil(log2(1+y_max)) and the fixed 1/(|R|-1) normaliser.
    # ⛔ Declared here, not read via config.get, so a roster setting it against a package without
    # the field fails the schema instead of riding on extra="allow" (the W-22 trap).
    loss_reg_y_max: float | None = Field(default=None, ge=1.0)
    # ADR-082: a forecast is refused when any value of a regression target is larger than this
    # many times the largest value of that target in the months the model was trained on.
    # REQUIRED for a body whose output estimates its target (`validate_max_forecast_to_training_
    # ratio` below), and there is no number here to fall back on: each model states its own
    # (owner decision, 2026-12-14). Refused on a ranking body, which the rule does not cover
    # (views-hydranet#711). `None` only means "not stated".
    max_forecast_to_training_ratio: float | None = Field(default=None, ge=1.0, allow_inf_nan=False)
    # Ranking body (body='listwise_softplus_point'): the normalising transformation T of the
    # listwise objective (Bai 2023 Def. 1). Only 'exp', Zhu's softmax form, is implemented; the
    # softplus version was removed on 2026-11-20 (issue #629) and is refused with the tag that
    # keeps it. The setting stays so a second version can be added as a new body (ADR-079 §2).
    # listwise_level_loss.TRANSFORMS is the authority on the set.
    loss_reg_listwise_transform: str = Field(default="exp")
    # Hurdle-NB gate (loss_class='weighted_bce'): positive-class weight; None = plain BCE.
    # scalar (shared across sb/ns/os) OR a list of one per classification target (per-target gate)
    loss_class_pos_weight: float | list[float] | None = Field(default=None)
    # ADR-069 (Epic #183): how gate + body compose into the emitted forecast. Default "self_zeroed"
    # is inert for legacy heads; it forces every family config to declare a gate
    # composition explicitly (soft_gate / threshold_gate). Consumed at emit time (S4).
    forecast_composition: str = Field(default="self_zeroed")
    # ADR-069: threshold τ for forecast_composition="threshold_gate" (keep the full body where the
    # gate ≥ τ, else zero the cell). A float in the OPEN interval (0,1); None otherwise. Fixed
    # a-priori (never fit on scored months — Goodhart).
    gate_threshold: float | None = Field(default=None)
    # The NLL DENOMINATOR of the zero-truncated body (glossary §3b). "positives" divides the
    # per-cell losses by the count of y>0 cells; "all_cells" divides by every supervised cell,
    # which is the denominator the JOINT HURDLE NLL actually has (the body's term is
    # `sum over positives / N`, commensurate with the gate's mean over N). Default "positives"
    # keeps every existing config byte-identical. Meaningful ONLY for truncated_nb — every other
    # family already reduces over all cells — so setting it elsewhere is REJECTED rather than
    # silently ignored (C-324). See reports/2026-10-15_loss_balance_prereg.md.
    body_nll_denominator: str = Field(default="positives")
    # ADR-073: the family the model is EMITTED from, when it differs from the one it was TRAINED
    # on. None (default) = emit as trained, byte-identical to every existing config. The use it
    # exists for is `body='nll_softplus_nb'` + `emit_distribution='truncated_nb'`: the gate then
    # owns occurrence and the body owns only magnitude, which measured -5.94% composed CRPS and an
    # emitted positive fraction of 0.0037 against an observed 0.0034, with NOTHING retrained
    # (reports/2026-10-21_emit_time_split_prereg.md).
    # ⛔ DECLARED here rather than read via config.get alone: `extra="allow"` would otherwise
    # SWALLOW this key on a package that predates it, and the arm would run byte-identical to its
    # control and look like a clean null — the W-22 trap, which cost one confounded run already.
    emit_distribution: str | None = Field(default=None)
    # ADR-078: which HORIZONS the run WRITES. 1-based and positional — 1 is the first
    # forecast month, `time_steps` the last. None (default) = all of them, so every existing
    # config emits exactly what it emits today.
    # ⛔ This selects EMISSION, never COMPUTATION. A rollout cannot skip months (horizon 12
    # exists only because 1..11 were computed), so asking for two horizons does NOT shorten the
    # run — it shortens the OUTPUT. The name says `emit_` for that reason (ADR-078 §2.1): the
    # field beside it, `steps`, already looks like a horizon selector and is not (only its
    # LENGTH is read), and expecting a speed-up is this field's single most likely misuse.
    emit_horizons: list[int] | None = Field(
        default=None,
        description=(
            "ADR-078: 1-based horizons to EMIT; None = all. Selects what is written, not what "
            "is computed — a subset does not shorten the run, only its output."
        ),
    )
    # The per-task loss trajectory sink (#398). READ by `training_engine.py:1661` via
    # `config.get(...)`, and until 2026-10-21 NOT declared here — so it rode on `extra="allow"`
    # like any foreign key. ⛔ That made it unverifiable: a pod pre-flight could not confirm the
    # installed build supports it, and a misspelling more than one edit from the real name was
    # silently ignored, leaving a run with no per-task split and no error. Both delivered runs had
    # it unset, which is why r2/r3 had to be reconstructed from weights. None (default) = no
    # trajectory file, byte-identical to every existing config.
    trajectory_log_path: str | None = Field(default=None)
    # The shared-trunk gradient probe (#729 smoke runs). True writes, once per lesson, the L2
    # norm of each task's weighted term's gradient on the SHARED weights (everything outside the
    # private `*_reg` / `*_class` decoders) into the trajectory CSV. It is the quantity that
    # decides the mix the shared trunk learns from (GradNorm, Chen et al. 2018, Sec. 3.1). Costs
    # one extra gradient pass per task per lesson, and changes no weight (`torch.autograd.grad`
    # does not touch `.grad`). Requires `trajectory_log_path`. False (default) = byte-identical.
    trajectory_shared_grad_probe: bool = Field(default=False)
    # The fixed-window check (#729). An int k chooses k training windows ONCE, spread evenly over
    # the curriculum, and at the start of every lesson writes each task's mean per-step loss on
    # those same windows into the trajectory CSV (columns `fixed/body/<t>`, `fixed/gate/<t>`). A
    # training loss is measured on a different window each lesson, so it cannot show learning;
    # this can. Measured on a copy of the model with seeded dropout and every RNG state
    # restored, so training is unchanged. Requires `trajectory_log_path`. None = off.
    trajectory_fixed_windows: int | None = Field(default=None, ge=1)
    # Loss normalisation (#729): 'none' (default, byte-identical) or 'initial'. 'initial' runs
    # `loss_normalization_lessons` DRY lessons before training (forward only, on a copy of the
    # model, no weight or BatchNorm-statistic changes, RNG states restored), averages each task's
    # per-step loss over them, freezes those six numbers, and from then on divides each task's
    # loss by its own number before the balancer combines them. One divisor per task, so the sb,
    # ns and os bodies and gates are each normalised on their own scale. The recipe is RotoGrad's
    # (Javaloy & Valera, ICLR 2022, App. C.1: "we normalize all losses by their value at the
    # first training iteration"), with the reference a mean over dry lessons, not one step.
    loss_normalization: Literal["none", "initial"] = Field(default="none")
    loss_normalization_lessons: int | None = Field(default=None, ge=1)
    # H-SAMPLE (EXP-2/ADR-070): the autoregressive FEEDBACK copy. None (default) = AUTO: resolve
    # 'sample' for a registered family head, 'mean' for a legacy head (HydraNetInference). 'sample'
    # feeds a seeded composition-aware family draw (C-113 bloom mitigation, T=0-neutral); 'mean'
    # feeds the emit-mean E[y] (historical). Only the fed-back copy changes; the scored cube is
    # unchanged. 'teacher_forced' was removed on 2026-11-20 (#634); see check_rollout_feedback.
    rollout_feedback: str | None = Field(default=None)
    # ⚠️ EXPERIMENTAL (2026-12-06), and it may be removed: added for ONE experiment, the NB arm of
    # views-models#729, and accepted by the owner on that condition. It widens the interface
    # without deepening the code (the writer below already existed), and it means something for
    # only 3 of the 5 body values. Remove it or replace it with a deeper design after #729:
    # views-hydranet#690. No other config should use it until then.
    # Write the exact body mean E[Y|body] of a distribution body to disk during evaluation and
    # forecasting: one npz per origin, averaged over the MC-dropout passes, in
    # `data/generated/body_mean_{run_type}_{timestamp}/` (HydranetManager._setup_evaluation,
    # HydraNetInference._dump_body_mean). False (default) writes nothing. Added 2026-12-06 for the
    # NB arm of views-models#729, which scores the exact NB mean rather than a mean of draws.
    # ⛔ It only READS the head's parameters after each pass. It does not change what is fed back
    # into the recurrent loop: that is `rollout_feedback` above, and for a distribution body it
    # must stay 'sample'. Feeding back the mean is what made the forecast bloom over the horizon
    # (C-113, fixed by ADR-070). tests/distributions/test_body_mean_dump.py pins that the forecast
    # is byte-identical with this on and off.
    dump_body_mean: bool = Field(default=False)

    # 11. Scheduled Sampling (ADR-056): close train/inference gap.
    ss_schedule: str | None = Field(default=None)
    ss_epsilon_max: float = Field(default=1.0, ge=0.0, le=1.0)
    # What training feeds back when it feeds back its own output (scheduled sampling, and the
    # pushforward loss). Unset = follows the body: 'sample' (a draw, composed with the gate as the
    # forecast does) for a distribution body, 'mean' for a point body, whose prediction is fed back
    # as it is. 'mean' is refused for a distribution body: it feeds back a draw, never its mean
    # (ADR-070). Until 2026-12-21 the default was 'mean' for every body (#762, story #815).
    ss_feedback: str | None = Field(default=None)
    ss_warmup_lessons: int | None = Field(default=None, ge=1)
    ss_k: float | None = Field(default=None, gt=0.0)
    # #287 (Teutsch et al. 2022): INCREASING teacher forcing. False (default) is the ADR-056
    # decreasing-TF curriculum and is byte-identical to the pre-flag behaviour; True starts at
    # ss_epsilon_max and decays to 0, so the model begins near free-running and is given
    # progressively more ground truth. An ITF arm sets ss_warmup_lessons to the TOTAL lesson count,
    # because that is the linear ramp length — see the itf-pilot dossier's AMENDMENT 1.
    ss_reverse: bool = Field(default=False)
    # #289 (Brandstetter et al. 2022): pushforward. An AUXILIARY loss — one extra unrolled step
    # from the model's own emitted field, scored against ground truth at t+2. 0.0 (default) is
    # byte-identical to the pre-flag model: the term is never computed. The main training loop
    # stays teacher-forced either way; this does not change the trajectory, only the objective.
    pushforward_weight: float = Field(default=0.0, ge=0.0)
    # The paper's solver is stateless, so cutting the fed-back input cuts every gradient path.
    # Ours is recurrent: `h` carries gradient, so False (default) lets the pushforward loss train
    # the RECURRENCE to produce states that survive one step of self-feeding. True reproduces the
    # stateless reading. Recorded as a fork the paper cannot settle for a recurrent model.
    pushforward_detach_state: bool = Field(default=False)
    ss_backprop_through_feedback: bool = Field(default=False)
    # #308 GRAD-TRAJ follow-up. Max L2 norm of the gradient leaving the scheduled-sampling
    # handoff, applied PER STEP. None (default) is a no-op. `clip_grad_norm` cannot substitute:
    # it runs once at the END of the backward pass, and GRAD-TRAJ measured the intermediate
    # gradient reaching 9.4e9 -- overflowing float32 at lesson 48 -- with it switched on
    # throughout. `gt=0` because a clip of 0 would zero the feedback gradient entirely, which is
    # not "bounded" but "the wire cut again", and would be indistinguishable from the C-324 no-op.
    ss_feedback_grad_clip: float | None = Field(default=None, gt=0.0)

    # 7. Sampling & Reproducibility
    total_lessons: int = Field(..., ge=1)
    n_posterior_samples: int = Field(
        ...,
        ge=1,
        description=(
            "How many passes one forecast makes. Each pass has its own dropout mask and reads "
            "the history once. A forecast gives n_posterior_samples x n_head_samples "
            "trajectories per origin (ADR-067)."
        ),
    )
    # A distribution body must state it (see the model validator); a point body has one
    # trajectory per pass and may leave it out.
    n_head_samples: int = Field(
        default=1,
        ge=1,
        description=(
            "How many trajectories each pass gives, for a distribution body. A trajectory is "
            "one drawn value per month, each month forecast from the drawn value of the month "
            "before; the drawn values are what is delivered. Required for a distribution body. "
            "A point body has no distribution to draw from and gives one trajectory per pass."
        ),
    )
    np_seed: int = Field(...)
    torch_seed: int = Field(
        ...,
        ge=0,
        lt=2**64,
        description=(
            "Names every random stream of training and of a forecast. A whole number from 0: "
            "a forecast's streams are named by it together with the origin, the pass, the "
            "trajectory and the month (utils.random_streams)."
        ),
    )
    # Sampling strategy (ADR-049): must be explicit — no hidden defaults.
    sampling_strategy: str = Field(...)
    sampling_alpha: float | None = Field(default=None)
    sampling_temperature: float | None = Field(default=None)
    sampling_steepness: float | None = Field(default=None)

    # 8. Strategy & Curriculum
    min_events: int = Field(...)
    slope_ratio: float = Field(...)
    roof_ratio: float = Field(...)
    max_ratio: float = Field(...)
    min_ratio: float = Field(...)
    min_free_disk_gb: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "C-154: optional pre-evaluation disk-headroom budget (GiB). When set, the run aborts "
            "(fail loud) before writing predictions if free space is below this — a run writes "
            "~2.5 GB/origin-set and otherwise truncates silently (as the 6-run sweep did to "
            "S3_seed4). None disables (default-off => unchanged behaviour)."
        ),
    )
    max_posterior_cube_gb: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "ADR-067 (A-S8): optional hard per-run ceiling (GiB) on the D×K posterior cube "
            "(S = n_posterior_samples × n_head_samples). When set, generate_posterior_samples "
            "aborts (fail loud) before allocating if the cube exceeds it — a lower cap on top of "
            "the always-on auto RAM guard (assert_cube_fits). None disables the opt-in cap."
        ),
    )
    static_channels: list[str] = Field(
        default_factory=list,
        description=(
            "ADR-060: input-only channels (e.g. coordinates) injected into the model, never "
            "predicted, never in targets, re-injected every autoregressive step. Declared HERE "
            "(not in `features`); derived in static_channels.py over the full grid. "
            "input_channels must be 3*output_channels + len(static_channels). Empty => unchanged."
        ),
    )

    # 9. Runtime Flags
    freeze_multitask_balancer: bool = Field(
        default=False,
        description=(
            "When True, the MultiTaskLoss balancer is frozen: its log_vars are not in the "
            "optimizer and the total loss is the plain sum of the task losses, weight 1 each "
            "(the joint negative log-likelihood, #752). Default False = the learnable "
            "Kendall et al. (2018) balancer (C-111). See reports/preanalysis_balancer_bisect.md."
        ),
    )
    rollout_horizon: int = Field(
        default=1,
        ge=1,
        description=(
            "C-113 / Axis B: number of autoregressive steps to train through "
            "(the rollout-training 'look-ahead'). Default 1 = the current one-step "
            "path (byte-identical parity). >1 is REJECTED by a validator until the B1 "
            "pushforward path is wired — nothing reads this knob yet (C-264). "
            "Candidate K=12. See reports/2026-06-05_rollout_training_dossier/."
        ),
    )
    sweep: bool = Field(default=False)
    # #311 (Sanchez-Gonzalez et al. 2020, adapted): per-step probability that a surviving input
    # event is silenced, accumulating within one deployment horizon and resetting between. NOT the
    # paper's Gaussian: S1 (#313) measured this model's free-running error as near-total SILENCING
    # (FN 0.9959 vs FP 0.000027 at h18), so dense noise would model a failure that does not occur.
    # None (default) is a no-op => every existing config is byte-identical. `gt=0.0` rather than
    # `ge=0.0` because a dropout of 0.0 is a no-op indistinguishable from off, which is exactly the
    # C-324 inert-knob signature that cost 276 min of GPU on #308.
    input_noise_dropout: float | None = Field(default=None, gt=0.0, lt=1.0)
    random_flips: bool = Field(default=True)
    # The C-184 mitigation: recompute BatchNorm running statistics forward-only after training.
    # It has been read as `config.get("bn_recalibrate", True)` — a SHADOW DEFAULT on a production
    # setting that ships inside every artifact, and one no schema validated. All 8 roster configs
    # set it; a typo would have silently reverted to True with nothing raised. Promoted to a field
    # so the schema owns the default and the near-miss guard below can catch a misspelling.
    bn_recalibrate: bool = Field(default=True)
    # How many windows the recalibration reads; unset = 10 x windows_per_lesson. Read by
    # `_recalibrate_bn` and until #817 accepted only through extra="allow".
    bn_recal_windows: int | None = Field(default=None, ge=1)
    # #377 (2026-09-16): a fresh install resolved a torch whose CUDA build the driver could not
    # run, torch fell back to CPU, and a roster model trained for 6 h 46 m under a banner that
    # blamed the hardware. Default False keeps every existing config byte-identical (the banner
    # still fires); True makes a CPU device a hard stop at the top of training, evaluation and
    # forecasting — the roster configs should set it; CPU training is never intended there.
    require_cuda: bool = Field(default=False)
    # ADR-027 §2.1 (2026-09-05): the cell clamp, promoted from a diagnostic constructor argument to
    # a production setting. None (default) evolves the full ConvLSTM state — the §2 behaviour, and
    # byte-identical for every config that omits this key, which is what stops the amendment
    # silently changing every existing model. "cell" is the EVIDENCED production value (M48/M56:
    # +0.0591 AP@h36, 4/4 seeds; M65 re-verified). "hidden" has no consistent effect (M58) and
    # "all" is not evidenced — both remain legal for diagnostics, neither is recommended.
    freeze_recurrent: str | None = Field(default=None)
    # How far to pull the clamped half back to its anchor each step. 1.0 = hard freeze, the value
    # every measurement used; 0.0 = no-op. A field rather than a constant because M41's saturation
    # at w~0.1 was measured on the 40-lesson vehicle and never re-tested at L=300 (C-85: a scale
    # is a config field from day one).
    #
    # The range stays [0, 1] INCLUSIVE on purpose. `gt=0.0` would match the `input_noise_dropout`
    # and `ss_feedback_grad_clip` pattern, but ADR-027 §2.1's Beige Team contract specifies this
    # field as "outside [0, 1] is rejected", and 0.0 is a legitimate DIAGNOSTIC value — it is M41's
    # `w=0` control arm, and `HydraNetInference` accepts it as a constructor argument for exactly
    # that. What is rejected is the COMBINATION that lies; see the validator below.
    freeze_recurrent_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    diagnostic_visualizations: bool = Field(default=False)

    # 10. Outbound Evaluation
    evaluation_mode: str = Field(
        ...,
        description=(
            "Controls whether the posterior sample axis (S) is preserved or collapsed. "
            "'stochastic': all S samples are kept → PredictionFrame.values.shape == (N, S). "
            "'point': collapse_to_point(aggregate_method) folds S to a scalar per cell → "
            "PredictionFrame.values.shape == (N, 1) regardless of n_posterior_samples."
        ),
    )
    aggregate_method: str = Field(
        ...,
        description=(
            "Aggregation function applied when evaluation_mode == 'point'. "
            "Ignored in stochastic mode. "
            "Supported: 'arithmetic_mean' (alias 'mean'), 'median' (alias 'max_aposteriori'). "
            "'geometric_mean' is schema-valid but raises NotImplementedError at runtime."
        ),
    )
    # Metadata
    model_time_stamp: Optional[str] = None

    @property
    def body_distribution(self) -> str:
        """What the body emits: 'standard' (one number per cell) or a distribution family."""
        return BODY_NAMES[self.body].distribution

    @property
    def body_loss(self) -> str | None:
        """The regression loss that trains a point body; None for a distribution (ADR-081)."""
        return BODY_NAMES[self.body].loss_name

    @model_validator(mode="before")
    @classmethod
    def handle_typos_and_missing_guidance(cls, data: Any) -> Any:
        if isinstance(data, dict):
            # ADR-081 (#633): `body` replaced three settings; a config still writing one is
            # refused here, naming the value to write, before anything else is checked.
            refuse_old_body_settings(data)
            # For fields with registry/enum semantics, inject a sentinel so that
            # Pydantic continues validating ALL fields (collecting every error)
            # rather than stopping at the first missing one. The sentinel then
            # hits the field_validator which produces an informative error.
            _SENTINEL_FIELDS = {
                "sampling_strategy": "__MISSING_sampling_strategy__",
                "run_type": "__MISSING_run_type__",
                "body": "__MISSING_body__",
                "loss_class": "__MISSING_loss_class__",
                "evaluation_mode": "__MISSING_evaluation_mode__",
                "aggregate_method": "__MISSING_aggregate_method__",
            }
            for field, sentinel in _SENTINEL_FIELDS.items():
                if field not in data:
                    data[field] = sentinel
        return data

    @model_validator(mode="after")
    def reject_unknown_freeze_recurrent_mode(self) -> "HydraNetConfig":
        """ADR-027 §2.1 Beige Team: an unknown clamp mode must fail loud, not silently no-op.

        A typo like ``freeze_recurent="cell"`` or ``freeze_recurrent="Cell"`` would otherwise leave
        the rollout evolving freely while the config claims it is clamped — an arm that looks
        treated and is not, which is the C-324 inert-knob signature.
        """
        allowed = ("hidden", "cell", "all")
        if self.freeze_recurrent is not None and self.freeze_recurrent not in allowed:
            err_msg = (
                f"freeze_recurrent must be None or one of {allowed}; got "
                f"{self.freeze_recurrent!r}. ADR-027 §2.1 permits 'cell' in production; "
                f"'hidden' and 'all' are diagnostics."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @field_validator("body_nll_denominator")
    @classmethod
    def validate_body_nll_denominator(cls, v: str) -> str:
        """Only the two locked values (glossary §3b): 'positives' or 'all_cells'."""
        valid = ("positives", "all_cells")
        if v not in valid:
            err_msg = (
                f"body_nll_denominator={v!r} is not valid. Expected one of: {', '.join(valid)}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @model_validator(mode="after")
    def check_loss_normalization_settings(self) -> "HydraNetConfig":
        """`loss_normalization_lessons` is required by 'initial' and inert without it (C-324).

        The shared-trunk gradient probe writes into the trajectory CSV, so it needs that file.
        """
        if self.loss_normalization == "initial" and self.loss_normalization_lessons is None:
            err_msg = (
                "loss_normalization='initial' needs loss_normalization_lessons: how many dry "
                "lessons to average each task's loss over before training starts."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.loss_normalization == "none" and self.loss_normalization_lessons is not None:
            err_msg = (
                f"loss_normalization_lessons={self.loss_normalization_lessons} is set but "
                "loss_normalization='none' does not read it. Remove it, or set "
                "loss_normalization='initial'."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.trajectory_fixed_windows is not None and not self.trajectory_log_path:
            err_msg = (
                f"trajectory_fixed_windows={self.trajectory_fixed_windows} writes into the "
                "trajectory CSV, but trajectory_log_path is not set."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.trajectory_shared_grad_probe and not self.trajectory_log_path:
            err_msg = (
                "trajectory_shared_grad_probe=True writes into the trajectory CSV, but "
                "trajectory_log_path is not set."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_inert_struct_penalty(self) -> "HydraNetConfig":
        """A structure penalty needs a distribution family; otherwise it cannot be computed.

        `_structure_penalty` reads `mu` as parameter channel 0 of the family's activated output. A
        legacy (non-family) body emits no such channel, so the term would have nothing to read and
        the engine raises. Rejecting here means the arm dies at config time rather than after the
        pod has been paid for — C-324's lesson, where an inert setting produced a clean-looking
        null.
        """
        if self.struct_penalty_weight > 0 and resolve_family(self.body_distribution) is None:
            err_msg = (
                f"struct_penalty_weight={self.struct_penalty_weight} requires a distribution "
                f"body ({', '.join(v for v, row in BODY_NAMES.items() if row.has_distribution)}); "
                f"got body={self.body!r}, which emits no mu channel"
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_ignored_body_nll_denominator(self) -> "HydraNetConfig":  # noqa: D401
        """`all_cells` is only implemented for truncated_nb — elsewhere it would be a silent no-op.

        Every other family's ``nll`` already reduces over all cells (``weighted_nll_mean`` with
        ``weight=None``), so the flag has nothing to change there. A config that sets it on ``nb``
        is asking for a reduction it already has and would read as an arm that changed a variable
        when it changed nothing — the **C-324** inert-knob signature, which this repository has
        now recorded enough times to gate on. Fail loud instead.
        """
        validate_body_nll_denominator_pair(
            self.body_nll_denominator, self.body_distribution, self.body_supervision
        )
        return self

    @model_validator(mode="after")
    def reject_inert_clamp(self) -> "HydraNetConfig":
        """A config that claims the clamp and sets its weight to zero is claiming nothing.

        `blend_recurrent_state` at `freeze_recurrent_weight=0.0` returns the freely-evolved state
        unchanged — `torch.lerp(new, anchor, 0.0)` is `new`, and the function's own docstring says
        "0.0 is a no-op". So `freeze_recurrent='cell'` with a zero weight validates, logs
        `recurrent state CLAMPED`, and delivers the unclamped control. That is the **C-324**
        inert-knob signature on the one setting ADR-027 §2.1 promoted to production precisely
        because it changes a delivered forecast.

        **C-331** already records this, but only for diagnostic arms — `freeze_anchor_roll`
        guards against a missing clamp and not against a zero weight, so a rolled arm can be
        byte-identical to free-running under the treatment's filename. ADR-027 §2.1 changed the
        blast radius from a research arm to a production setting; this is that escalation.

        Why a cross-field rule rather than `gt=0.0` on the field: ADR-027 §2.1's Beige Team
        contract specifies the field as "outside [0, 1] is rejected", and 0.0 is a real diagnostic
        (M41's `w=0` reference, which `HydraNetInference` still accepts as a constructor argument).
        Narrowing the field would contradict an accepted ADR and delete a measurement point. The
        defect is not the value; it is the pair.

        The honest way to express the unclamped control is `freeze_recurrent=None` — which is the
        ADR-027 §2 behaviour, and is what a config omitting the key already gets.
        """
        if self.freeze_recurrent is not None and self.freeze_recurrent_weight == 0.0:
            err_msg = (
                f"freeze_recurrent={self.freeze_recurrent!r} with freeze_recurrent_weight=0.0 is "
                "inert: a zero weight makes blend_recurrent_state return the freely-evolved state "
                "unchanged, so the run would log 'CLAMPED' and deliver the unclamped control "
                "(C-324/C-331). Use freeze_recurrent=None for the unclamped control, or a weight "
                "> 0 to clamp."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_laws(self) -> "HydraNetConfig":
        """The Checksum and Scaling Laws."""
        # Checksum: input_channels == dynamic features + static channels (ADR-060). Static channels
        # are extra input-only channels carried in the volume (not in `features`).
        if self.input_channels != len(self.features) + len(self.static_channels):
            err_msg = (
                f"Checksum Law Violation: input_channels ({self.input_channels}) != "
                f"features ({len(self.features)}) + static_channels ({len(self.static_channels)})"
            )

            logger.error(err_msg)

            raise ValueError(err_msg)

        # Architectural advisory (C-105): autoregressive feedback requires
        # features == regression_targets (same variables)
        if set(self.features) != set(self.regression_targets):
            logger.warning(
                "features %s != regression_targets %s. During autoregressive "
                "inference, the model's regression output feeds back as input — "
                "a mismatch will cause a shape error at inference time.",
                self.features,
                self.regression_targets,
            )

        # Architectural invariant (C-98, extended by ADR-060/C-153): the 3 regression heads
        # (3 × output_channels) feed back as the DYNAMIC input; static channels (ADR-060) are
        # extra input-only channels. So input_channels == 3*output_channels + len(static_channels).
        n_static = len(self.static_channels)
        if self.input_channels != 3 * self.output_channels + n_static:
            err_msg = (
                f"Architectural invariant violation: input_channels ({self.input_channels}) "
                f"must equal 3*output_channels ({self.output_channels}) + len(static_channels) "
                f"({n_static}) = {3 * self.output_channels + n_static} (3 reg heads feed back as "
                f"the dynamic input; static channels are extra input-only channels, ADR-060)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        # ADR-060 I1: a static channel is input-only — it must NEVER be a prediction target.
        bad_static = set(self.static_channels) & (
            set(self.regression_targets) | set(self.classification_targets)
        )
        if bad_static:
            err_msg = (
                f"ADR-060 I1 violation: static_channels {sorted(bad_static)} also appear in "
                f"regression/classification targets — static channels are input-only and must "
                f"never be predicted (declare them only in `static_channels`)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        # Checksum: time_steps
        if self.time_steps != len(self.steps):
            err_msg = (
                f"Checksum Law Violation: time_steps ({self.time_steps}) != "
                f"steps ({len(self.steps)})"
            )

            logger.error(err_msg)

            raise ValueError(err_msg)

        # Feature Lifecycle Law (ADR 046):
        # All signals must be accounted for (either transformed or derived)
        all_required_cols = (
            set(self.features) | set(self.regression_targets) | set(self.classification_targets)
        )
        accounted_for = set()

        # 1. Check Transformations (Scale)
        for method, cols in self.transformations.items():
            if method not in TRANSFORMS:
                err_msg = f"Feature Lifecycle Violation: Unknown transformation method '{method}'"
                logger.error(err_msg)
                raise ValueError(err_msg)
            for col in cols:
                accounted_for.add(col)

        # 2. Check Derivations (Identity)
        for op, instrs in self.derivations.items():
            for instr in instrs:
                # Add the 'to' column to accounted_for
                if "to" in instr:
                    accounted_for.add(instr["to"])

        missing = all_required_cols - accounted_for
        if missing:
            err_msg = (
                f"Feature Lifecycle Violation: Required columns {missing} are not accounted for. "
                f"They must either be in 'transformations' or produced by 'derivations'."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        return self

    @model_validator(mode="after")
    def warn_aggregate_method_in_stochastic_mode(self) -> "HydraNetConfig":
        if self.evaluation_mode == "stochastic":
            logger.warning(
                "\n"
                "╔══════════════════════════════════════════════════════════════╗\n"
                "║  HydraNetConfig WARNING: aggregate_method is IGNORED         ║\n"
                "║                                                              ║\n"
                "║  evaluation_mode='stochastic' preserves the full posterior.  ║\n"
                "║  The aggregate_method='%s' setting has NO effect.       ║\n"
                "║                                                              ║\n"
                "║  To activate aggregation, set evaluation_mode='point'.       ║\n"
                "╚══════════════════════════════════════════════════════════════╝",
                self.aggregate_method,
            )
        return self

    @field_validator("run_type")
    @classmethod
    def validate_run_type(cls, v: str) -> str:
        valid = ["calibration", "validation", "forecasting", "testing"]
        if v not in valid:
            prefix = "'run_type' is required." if v.startswith("__MISSING_") else f"run_type='{v}'"
            err_msg = f"{prefix} Valid options: {valid}"
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("scheduler")
    @classmethod
    def validate_scheduler(cls, v: str) -> str:
        """Only the two names `choose_scheduler` builds (#729, #785)."""
        from views_hydranet.utils.utils import SCHEDULER_NAMES

        if v not in SCHEDULER_NAMES:
            err_msg = (
                f"scheduler={v!r} is not valid. Expected one of {list(SCHEDULER_NAMES)}: "
                "'WarmupDecay' (the rate "
                "follows window_dim, input_channels and warmup_steps) or 'none' (the rate is "
                "learning_rate throughout)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("evaluation_mode")
    @classmethod
    def validate_eval_mode(cls, v: str) -> str:
        valid = ["point", "stochastic"]
        if v not in valid:
            prefix = (
                "'evaluation_mode' is required."
                if v.startswith("__MISSING_")
                else f"evaluation_mode='{v}' is not valid."
            )
            err_msg = f"{prefix} Expected one of: {valid}."
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("body")
    @classmethod
    def validate_body(cls, v: str) -> str:
        check_body(v)
        return v

    @field_validator("forecast_composition")
    @classmethod
    def validate_forecast_composition_value(cls, v: str) -> str:
        # ADR-069: the composition keyword must be one of the three arms. Cross-field rules
        # (family interaction, τ) are enforced in a model_validator (always runs, incl. default).
        if v not in FORECAST_COMPOSITIONS:
            err_msg = (
                f"forecast_composition='{v}' is not valid. "
                f"Expected one of: {list(FORECAST_COMPOSITIONS)}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("body_supervision")
    @classmethod
    def validate_body_supervision(cls, v: str) -> str:
        # ADR-009/065: the point-body supervision window is a validated boundary contract — fail
        # loud on any value outside the closed set (a typo must never silently degrade; C-194).
        if v not in BODY_SUPERVISION_VALUES:
            err_msg = (
                f"body_supervision='{v}' is not valid. Expected one of: "
                f"{list(BODY_SUPERVISION_VALUES)}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("loss_class_pos_weight")
    @classmethod
    def validate_pos_weight_positive(cls, v):
        if v is None:
            return v
        vals = v if isinstance(v, list) else [v]
        if any(x is None or x <= 0 for x in vals):
            err_msg = f"loss_class_pos_weight values must be > 0; got {v}"
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("loss_reg_listwise_transform")
    @classmethod
    def validate_loss_reg_listwise_transform(cls, v: str) -> str:
        # Imported inside the validator so the schema module keeps no import-time dependency on
        # a loss module, and so the accepted set is declared in exactly one place.
        from views_hydranet.utils.listwise_level_loss import check_transform

        check_transform(v)
        return v

    @field_validator("total_hidden_channels")
    @classmethod
    def validate_hidden_channels_divisibility(cls, v: int) -> int:
        if v % 8 != 0:
            err_msg = (
                f"total_hidden_channels={v} is not divisible by 8. "
                f"The architecture requires 4 LSTM cells x 2 states = 8 partitions."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("loss_class")
    @classmethod
    def validate_loss_class(cls, v: str) -> str:
        from views_hydranet.utils.utils import LOSS_CLASS_REGISTRY

        if v not in LOSS_CLASS_REGISTRY:
            prefix = (
                "'loss_class' is required." if v.startswith("__MISSING_") else f"loss_class='{v}'"
            )
            err_msg = f"{prefix} Available: {list(LOSS_CLASS_REGISTRY.keys())}"
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("sampling_strategy")
    @classmethod
    def validate_sampling_strategy(cls, v: str) -> str:
        from views_hydranet.utils.sampling_strategies import SAMPLING_STRATEGY_REGISTRY

        if v.startswith("__MISSING_"):
            strategies = list(SAMPLING_STRATEGY_REGISTRY.keys())
            params = {
                k: entry["params"]
                for k, entry in SAMPLING_STRATEGY_REGISTRY.items()
                if entry["params"]
            }
            err_msg = (
                f"'sampling_strategy' is required (ADR-049). "
                f"Valid strategies: {strategies}. "
                f"Strategy-specific params (also required): {params}. "
                f"To preserve current behaviour, add: "
                f"sampling_strategy='threshold' (no extra params needed)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if v not in SAMPLING_STRATEGY_REGISTRY:
            err_msg = (
                f"sampling_strategy='{v}' is not registered. "
                f"Available: {list(SAMPLING_STRATEGY_REGISTRY.keys())}"
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("aggregate_method")
    @classmethod
    def validate_agg_method(cls, v: str) -> str:
        valid = ["arithmetic_mean", "geometric_mean", "median"]
        mapper = {"mean": "arithmetic_mean", "median": "median", "max_aposteriori": "median"}
        v = mapper.get(v, v)
        if v not in valid:
            prefix = (
                "'aggregate_method' is required."
                if v.startswith("__MISSING_")
                else f"aggregate_method='{v}' is not valid."
            )
            aliases = "'mean' → 'arithmetic_mean', 'max_aposteriori' → 'median'"
            err_msg = f"{prefix} Expected one of: {valid}. Aliases: {aliases}."
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("slope_ratio")
    @classmethod
    def validate_slope_ratio(cls, v: float) -> float:
        if v <= 0.0:
            err_msg = (
                f"slope_ratio must be > 0.0 (got {v}). Zero causes division-by-zero in curriculum."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("roof_ratio")
    @classmethod
    def validate_roof_ratio(cls, v: float) -> float:
        if v <= 0.0:
            err_msg = f"roof_ratio must be > 0.0 (got {v}). Zero eliminates curriculum variation."
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @field_validator("window_dim")
    @classmethod
    def validate_window_dim(cls, v: int) -> int:
        if v < 2:
            err_msg = (
                f"window_dim must be >= 2 (got {v}). Single-pixel patches have no spatial context."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return v

    @model_validator(mode="after")
    def validate_ratio_ordering(self) -> "HydraNetConfig":
        if self.min_ratio >= self.max_ratio:
            err_msg = (
                f"min_ratio ({self.min_ratio}) must be < max_ratio ({self.max_ratio}). "
                f"Inverted range breaks curriculum sampling."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_dump_body_mean(self) -> "HydraNetConfig":
        # HydraNetInference refuses the same pair, but only when the forecast starts, after the
        # model has trained. Refuse it here instead, when the config is built.
        if self.dump_body_mean and not BODY_NAMES[self.body].has_distribution:
            err_msg = (
                f"dump_body_mean=True writes the mean of a distribution body; body={self.body!r} "
                "has no distribution. Use a distribution body or set dump_body_mean to False. "
                "(dump_body_mean is EXPERIMENTAL and may be removed: views-hydranet#690.)"
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_sampling_params(self) -> "HydraNetConfig":
        from views_hydranet.utils.sampling_strategies import SAMPLING_STRATEGY_REGISTRY

        entry = SAMPLING_STRATEGY_REGISTRY.get(self.sampling_strategy)
        if entry is None:
            return self
        for param in entry["params"]:
            if getattr(self, param) is None:
                err_msg = (
                    f"sampling_strategy='{self.sampling_strategy}' requires '{param}' "
                    f"but it was not provided. Add '{param}' to your config."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_loss_reg_params(self) -> "HydraNetConfig":
        from views_hydranet.utils.utils import LOSS_REG_REGISTRY

        entry = LOSS_REG_REGISTRY.get(self.body_loss)
        if entry is None:
            return self
        for param in entry["params"]:
            if getattr(self, param) is None:
                err_msg = (
                    f"body='{self.body}' requires '{param}' "
                    f"but it was not provided. Add '{param}' to your config."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_unwired_rollout_horizon(self) -> "HydraNetConfig":
        """C-264: `rollout_horizon` has NO runtime consumer yet — the ADR-058 B1 multi-step
        rollout-training path is unwired, so `training_loop`/`_process_sequence` always take the
        one-step path. (Distinct from `pushforward_weight` (#289), which IS wired: that is a
        TWO-step auxiliary loss on a teacher-forced trajectory, not a K-step rollout.)
        A K>1 config would therefore SILENTLY train one-step (the experiment's premise invalid).
        Fail loud until the consumer lands (mirrors the other reject-if-ignored guards)."""
        if self.rollout_horizon != 1:
            err_msg = (
                f"rollout_horizon={self.rollout_horizon} but the multi-step rollout-training "
                "path (ADR-058 B1) is NOT wired — nothing reads this knob, so K>1 would "
                "silently run one-step training. Set rollout_horizon=1 until it lands (C-264)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_input_noise_that_cannot_apply(self):
        """Input noise needs a horizon of at least 2, or it never applies (#311).

        The dropout accumulates within one deployment horizon and resets at each segment start,
        and the segment start is left CLEAN because deployment feeds a real observation at the seed
        step. With `time_steps == 1` every step is a segment start, so the augmentation is a total
        no-op while the config records it as on — the C-324 inert-knob signature, created by the
        fix for the off-by-one that used to noise the seed step.
        """
        if self.input_noise_dropout is not None and self.time_steps < 2:
            err_msg = (
                f"input_noise_dropout={self.input_noise_dropout} with time_steps="
                f"{self.time_steps}: every step would be a segment start, which is left clean, "
                "so the augmentation could never apply."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_feedback_clip_without_the_wire(self):
        """`ss_feedback_grad_clip` does nothing unless the feedback wire is connected (#308).

        `_attach_feedback_grad_clip` is called only inside `if ss_backprop_through_feedback`, so a
        config that sets the clip alone is silently unclipped, `fed_grad_max` logs a constant 0.0
        that reads as a healthy gradient, and the arm is scored as a treatment. Mirrors
        `reject_pushforward_without_a_family`, which exists for exactly this failure mode.
        """
        if self.ss_feedback_grad_clip is not None and not self.ss_backprop_through_feedback:
            err_msg = (
                "ss_feedback_grad_clip is set but ss_backprop_through_feedback is False, so the "
                "clip is never applied and fed_grad_max would log a constant 0.0. Set the flag, "
                "or remove the clip."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_bptt_sa_without_a_family(self) -> "HydraNetConfig":
        """S2/#355: `_attach_feedback_grad_clip` is skipped on a legacy head, and
        said a validator stopped that combination reaching it. No such validator existed.

        The hook is attached only inside `if ss_backprop_through_feedback and family is not None`
        (`training_engine.py`). Its comment justified the `family is not None` half with *"A config
        validator rejects the combination outright, so this branch is defence in depth"* — the
        C-303 shape, prose asserting a guard the code never implements.

        On a legacy point head `fed = t1_pred` and `prev_pred = fed` is left un-detached, so the
        BPTT-SA wire IS connected across the full ~383-step graph while the per-step clip silently
        does nothing and `fed_grad_max` logs a constant 0.0 that reads as a healthy gradient. That
        is the regime GRAD-TRAJ measured blowing to 9.4e9 and overflowing float32 at lesson 48.

        Mirrors `reject_pushforward_without_a_family`, which
        `reject_feedback_clip_without_the_wire`'s own docstring already names as the pattern.
        """
        if self.ss_backprop_through_feedback and resolve_family(self.body_distribution) is None:
            err_msg = (
                f"ss_backprop_through_feedback=True but body='{self.body}' has no "
                "distribution family. On a "
                "legacy head the fed tensor IS the regression loss's input, so the "
                "straight-through estimator does not apply, ss_feedback_grad_clip is skipped, and "
                "fed_grad_max logs a constant 0.0 that reads as a healthy gradient. Use a family "
                "body (e.g. 'nll_softplus_nb'), or set ss_backprop_through_feedback=False (#308)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_inert_listwise_level_settings(self) -> "HydraNetConfig":
        """The ranking body needs one score per cell, and its parameter is read by it alone.

        **1. One channel.** A listwise loss ranks one score per cell; a point head emits
        `output_channels` per target, so with more than one there is no score to rank.

        **2. The parameter is inert elsewhere.** `loss_reg_y_max` beside any other body is read by
        nothing — an arm that reads as changed and is not (**C-324**).

        Until #633 a third case was refused here: the ranking loss beside a distribution, which
        trained the distribution's likelihood instead. A `body` value cannot express that pair.
        """
        if self.body_loss in RANKING_LOSSES and self.output_channels != 1:
            err_msg = (
                f"body='{self.body}' needs ONE regression channel per target, but "
                f"output_channels={self.output_channels}. A listwise loss ranks a single score "
                "per cell; with more than one channel there is no score to rank."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.loss_reg_y_max is not None and self.body_loss not in RANKING_LOSSES:
            err_msg = (
                f"loss_reg_y_max={self.loss_reg_y_max} is set but body='{self.body}' does not "
                "read it — only the ranking bodies do. An inert parameter "
                "reads as an arm that changed a variable when it changed nothing (C-324). "
                "Remove loss_reg_y_max, or use a ranking body."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_max_forecast_to_training_ratio(self) -> "HydraNetConfig":
        """ADR-082: the factor is stated exactly where the rule applies, and nowhere else."""
        estimates_target = BODY_NAMES[self.body].output_estimates_target
        if estimates_target and self.max_forecast_to_training_ratio is None:
            err_msg = (
                f"body='{self.body}' requires 'max_forecast_to_training_ratio' but it was not "
                "provided. A forecast is refused when a value is larger than this many times "
                "the largest value of that target in the model's training months (ADR-082). "
                "There is no default: add 'max_forecast_to_training_ratio' to your config "
                "(ADR-082 decided 1000)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if not estimates_target and self.max_forecast_to_training_ratio is not None:
            err_msg = (
                f"max_forecast_to_training_ratio={self.max_forecast_to_training_ratio} is set "
                f"but does not apply to body='{self.body}': the rule of ADR-082 compares a "
                "forecast with the training data of its target, and a ranking body's scores are "
                "not on the target's scale (views-hydranet#711). A setting that does nothing "
                "reads as protection that is not there (C-324). Remove it."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_bptt_sa_that_cannot_run(self):
        """BPTT-SA needs scheduled sampling to be active, or its whole block never executes (#308).

        The feedback branch sits behind `if ss_epsilon > 0.0`, and `ss_epsilon` is 0 whenever
        `ss_schedule` is None or `ss_epsilon_max` is 0.0 — the state every arm in the #311 fleet
        pins. The config validates, the sidecar records the treatment as ON, and the weights are
        NOT byte-identical (the RNG still advances), so even the weight-hash VOID gate passes. That
        is C-324's signature with the one check that caught it in #308 disabled.
        """
        if self.ss_backprop_through_feedback and (
            self.ss_schedule is None or not self.ss_epsilon_max
        ):
            err_msg = (
                "ss_backprop_through_feedback is True but scheduled sampling is inactive "
                f"(ss_schedule={self.ss_schedule!r}, ss_epsilon_max={self.ss_epsilon_max!r}), so "
                "the feedback branch never runs and the arm would be scored as a treatment it "
                "never received."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_pushforward_without_a_family(self) -> "HydraNetConfig":
        """The #289 pushforward term is only computed when the head resolves to a distribution
        family — `_process_sequence` guards on `family is not None`. A legacy / point
        head with `pushforward_weight > 0` would therefore train with NO pushforward at all and
        report a clean run, leaving the experiment's premise silently invalid. Mirrors
        `reject_unwired_rollout_horizon`, which exists for exactly this failure mode."""
        if self.pushforward_weight > 0.0 and resolve_family(self.body_distribution) is None:
            err_msg = (
                f"pushforward_weight={self.pushforward_weight} but body='{self.body}' has no "
                "distribution family, so the "
                "pushforward term is never computed — the run would look clean and train nothing "
                "extra. Use a distribution body (e.g. 'nll_softplus_nb'), or set "
                "pushforward_weight=0.0 (#289)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_steps_are_contiguous(self) -> "HydraNetConfig":
        """ADR-078 §2.3: `steps` is a COUNT, not a selector, so it must say so.

        Inside this repository only the list's LENGTH is read — by the training-window slice, by
        the checksum below, and by the reproducibility record. The VALUES are read nowhere on the
        inference path, so a sparse list produces that many CONSECUTIVE horizons rather than the
        ones it names.

        ⚠️ The trap is narrower than it looks, and the difference is worth stating rather than
        overclaiming: on an EVALUATION run pipeline-core builds its month-to-step mapping from the
        declared values and raises on any predicted month outside it, so a sparse list fails
        loudly there. On a FORECASTING run that check is not called, so the mismatch stands. ⇒ The
        values are read across the repository boundary even though they are not read here, which
        is why this validator protects a contract that is not ours and the message below is
        careful rather than terse.

        ✅ Latent, not firing: every configuration in views-models declares `1..36` (134 of 134,
        checked rather than assumed), so no past result is affected.
        """
        if not self.steps:
            err_msg = (
                "steps is empty, so the run declares no horizons to forecast. It is the COUNT of "
                "rollout steps (ADR-078 §2.3), and a count of zero has nothing to produce."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        expected = list(range(1, len(self.steps) + 1))
        if self.steps != expected:
            err_msg = (
                f"steps={self.steps} is not contiguous and ascending from 1. Only its LENGTH is "
                f"read here, so a sparse or reordered list produces {len(self.steps)} CONSECUTIVE "
                f"horizons ({expected}) rather than the ones it names — and on a forecasting run "
                f"nothing downstream catches the mismatch. `steps` is a COUNT of rollout steps, "
                f"not a selector (ADR-078 section 2.3).\n"
                f"⇒ To EMIT a sparse set of horizons, declare `steps={expected}` and set "
                f"`emit_horizons` to the horizons you want written — that field selects output "
                f"and is honoured at the write point."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_emit_horizons(self) -> "HydraNetConfig":
        """ADR-078 §2.1: refuse a horizon the run does not produce, at construction.

        The alternative is emitting fewer artifacts than were asked for and discovering it during
        analysis, when the only evidence left is a missing directory — indistinguishable from a
        partial failure. Duplicates and a descending order are refused for the same reason: both
        describe an emission the writer cannot carry out, and silently normalising them would make
        the manifest disagree with the field that produced it (ADR-074).

        ⛔ Range is `1..time_steps`, which the checksum law ties to `len(steps)`. This validator
        says nothing about whether the selection is contiguous — it need not be; that constraint
        belongs to `steps`, which is a count rather than a selector (ADR-078 §2.3).
        """
        if self.emit_horizons is None:
            return self

        # ⛔ Forecasting only. ADR-078 §2.2 says selection applies to output and not to
        # computation, and that is true of the ROLLOUT — but on the PredictionFrame path the
        # emitted frames ARE the metric input: pipeline-core reloads exactly what was written and
        # scores it. The only temporal guard there is subset-tolerant (it raises on months outside
        # the mapping, never on months missing from the frame), so a subset on an evaluation run
        # would compute CRPS, AP and Brier over 2 of 36 horizons, log them to the usual place
        # under the model's usual name, and warn about nothing. ⇒ The claim "selects emission, not
        # computation" holds for the rollout and fails for the evaluation of record, which is the
        # ruler every result in this repository is read against.
        if self.run_type != "forecasting":
            err_msg = (
                f"emit_horizons is set on a {self.run_type!r} run. It is permitted on "
                f"'forecasting' only: on an evaluation run the emitted frames are what gets "
                f"SCORED, so a horizon subset would silently narrow CRPS/AP/Brier to the horizons "
                f"it kept and report them as the run's metrics. Nothing downstream warns. ⇒ Emit "
                f"every horizon when scoring; select horizons only when the output is the "
                f"deliverable (ADR-078 §2.2)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        if not self.emit_horizons:
            err_msg = (
                "emit_horizons is an empty list, which asks for a run that writes nothing. Omit "
                "the field to emit every horizon (ADR-078 §2.1)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        out_of_range = [h for h in self.emit_horizons if h < 1 or h > self.time_steps]
        if out_of_range:
            err_msg = (
                f"emit_horizons={self.emit_horizons} names horizon(s) {out_of_range} that this "
                f"run does not produce: horizons are 1-based and this run rolls out "
                f"{self.time_steps} of them (1..{self.time_steps}). Refusing rather than "
                "emitting fewer artifacts than were requested (ADR-078 §2.1)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        if sorted(set(self.emit_horizons)) != self.emit_horizons:
            err_msg = (
                f"emit_horizons={self.emit_horizons} must be ascending and without duplicates. "
                "Reordering it here would leave the recorded selection disagreeing with the one "
                "that was declared (ADR-074)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_pos_weight_length(self) -> "HydraNetConfig":
        """A per-target pos_weight list needs one entry per classification target (sb/ns/os)."""
        pw = self.loss_class_pos_weight
        if isinstance(pw, list):
            n = len(self.classification_targets or [])
            if len(pw) != n:
                err_msg = (
                    f"loss_class_pos_weight list has {len(pw)} entries but there are "
                    f"{n} classification_targets — provide one pos_weight per target."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_loss_class_params(self) -> "HydraNetConfig":
        from views_hydranet.utils.utils import LOSS_CLASS_REGISTRY

        entry = LOSS_CLASS_REGISTRY.get(self.loss_class)
        if entry is None:
            return self
        for param in entry["params"]:
            if getattr(self, param) is None:
                err_msg = (
                    f"loss_class='{self.loss_class}' requires '{param}' "
                    f"but it was not provided. Add '{param}' to your config."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="before")
    @classmethod
    def reject_retired_or_removed_settings(cls, data):
        # ADR-065 (S5) + amend. 2026-07-28: hurdle_threshold/hurdle_mask_mode AND the body_mask
        # keyword are RETIRED — body_supervision (+ onset_lead/cessation_lag) is the sole front
        # door. A config still setting them would otherwise be SILENTLY ignored (worse than
        # before), so reject loud (ADR-008/009) and name the migration.
        if isinstance(data, dict):
            retired = [
                k for k in ("hurdle_threshold", "hurdle_mask_mode", "body_mask") if k in data
            ]
            if retired:
                err_msg = (
                    f"{retired} is retired (ADR-065 amend. 2026-07-28). Use body_supervision ∈ "
                    "{'all','active'} + onset_lead/cessation_lag: body_mask='none' → "
                    "body_supervision='all'; 'pos_cells' → ('active', onset_lead=0, "
                    "cessation_lag=0); 'pos_timelines' → ('active', onset_lead>=T-1, "
                    "cessation_lag>=T-1). hurdle_threshold/hurdle_mask_mode likewise map to these."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            removed = [k for k in REMOVED_BODY_SETTINGS if k in data]
            if removed:
                err_msg = (
                    f"{removed} only configured bodies removed on 2026-11-17 (views-hydranet "
                    f"issue #628; kept under the git tag {REMOVED_BODIES_TAG}). Nothing reads "
                    "them now. "
                    "Remove them from the config."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            removed = [k for k in REMOVED_FEEDBACK_SETTINGS if k in data]
            if removed:
                err_msg = (
                    f"{removed} was removed on 2026-12-18 (views-hydranet issue #769; last "
                    f"version under the git tag {REMOVED_FEEDBACK_CLAMP_TAG}). It capped the "
                    "value fed back during a forecast. Nothing is bounded now: a value out of "
                    "range stops the run (ADR-082). Remove it from the config."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            removed = [k for k in REMOVED_LOSS_SETTINGS if k in data]
            if removed:
                err_msg = (
                    f"{removed} only configured regression losses removed on 2026-11-18 "
                    f"(views-hydranet issue #631; last version under the git tag "
                    f"{REMOVED_LOSSES_TAG}). Nothing reads them now. Remove them from the config."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return data

    @model_validator(mode="after")
    def validate_qs99_requires_tau(self) -> "HydraNetConfig":
        # The QS99 tail regularizer applies on the supervised positive cells, so it is gated by the
        # supervision window (body_supervision == 'active'), not the retired hurdle_threshold.
        if (
            self.body_supervision == "active"
            and self.qs99_weight is not None
            and self.qs99_weight > 0
        ):
            if self.qs99_tau is None:
                err_msg = (
                    f"body_supervision='active' with qs99_weight={self.qs99_weight} requires "
                    "'qs99_tau' but it was not provided. Add 'qs99_tau' to your config."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_family_legacy_disjoint(self) -> "HydraNetConfig":
        # C-197 (Tier 2): registered distribution-family names MUST be disjoint from the legacy
        # output_distribution values. If they intersect, a legacy config value would silently route
        # to a new family via resolve_family (ADR-067 strangler-fig) — changing a proven, byte-
        # identical model with no error. A model_validator always runs (even for the default),
        # so this fires on every config load regardless of output_distribution.
        from views_hydranet.distributions import family_names

        collisions = family_names() & set(LEGACY_OUTPUT_DISTRIBUTIONS)
        if collisions:
            err_msg = (
                f"distribution-family name(s) {sorted(collisions)} collide with legacy "
                f"output_distribution values — the two sets must be disjoint (C-197)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_family_requires_log1p_targets(self) -> "HydraNetConfig":
        # C-198 (ADR-067): a count family recovers raw counts from the target via the
        # log1p inverse (expm1, `to_raw_counts`). Any other target transform (asinh/identity) would
        # de-transform to the wrong "counts" with no error, so require log1p for the family's
        # regression targets — fail loud at config load. (`family_names()` is torch-free.)
        from views_hydranet.distributions import family_names

        if self.body_distribution in family_names():
            log1p_cols = set(self.transformations.get("log1p", []))
            non_log1p = [t for t in self.regression_targets if t not in log1p_cols]
            if non_log1p:
                err_msg = (
                    f"body='{self.body}' is a count distribution "
                    f"family that recovers raw counts via the log1p inverse, but regression "
                    f"target(s) {non_log1p} are not log1p-transformed (C-198). Use log1p, or "
                    f"select a point body."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_ranking_loss_requires_log1p_targets(self) -> "HydraNetConfig":
        # ADR-079 §5 condition 5 (#621). The ranking loss also recovers raw counts from the
        # target via the log1p inverse (`to_raw_counts`, listwise_level_loss.py), to sort the
        # cells into rating levels. The family check above asks "is this a count distribution?"
        # and so passes the ranking loss without looking. With any other target transform the
        # loss would recover wrong counts, assign wrong levels and train on the wrong ranking,
        # with no error. Not merged with the family check: the two fire for different reasons
        # and name different settings.

        if self.body_loss in RANKING_LOSSES:
            log1p_cols = set(self.transformations.get("log1p", []))
            non_log1p = [t for t in self.regression_targets if t not in log1p_cols]
            if non_log1p:
                err_msg = (
                    f"body='{self.body}' recovers raw counts from the target via the "
                    f"log1p inverse to form its rating levels, but regression target(s) "
                    f"{non_log1p} are not log1p-transformed. Use log1p for them, or another "
                    f"body."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_head_samples_family(self) -> "HydraNetConfig":
        # ADR-067 (D×K): several trajectories per pass (K = n_head_samples > 1) are only meaningful
        # for a SAMPLEABLE distribution family. A legacy point head has no per-cell
        # sampler, so K>1 there would be silently ignored — RAISE. Single authority for "is this
        # sampleable?" is the registry's `family_names()` (torch-free), not a hardcoded list.
        from views_hydranet.distributions import family_names

        if (
            self.body_distribution in family_names()
            and "n_head_samples" not in self.model_fields_set
        ):
            err_msg = (
                f"body='{self.body}' is a distribution body, so the config must state "
                "n_head_samples: the number of trajectories each pass of a forecast gives. A "
                "forecast has n_posterior_samples x n_head_samples trajectories per origin, and "
                "neither number is assumed (views-hydranet#748)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.n_head_samples > 1:
            if self.body_distribution not in family_names():
                err_msg = (
                    f"n_head_samples={self.n_head_samples} (>1) requires a sampleable "
                    f"distribution body, but "
                    f"body='{self.body}' is a point body with no "
                    "per-cell sampler. Use n_head_samples=1 with this head, or select a "
                    "distribution family."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_emit_distribution(self) -> "HydraNetConfig":
        """ADR-073: the emitted family must be able to read the head the TRAINED family wrote.

        Four rules, each raising at config time rather than at emit:

        1. it must be a registered family;
        2. ⛔ it must declare the same ``n_params``. The head's channels were trained to mean the
           trained family's parameters, so emitting from a family with a different layout would
           reinterpret them as something they were never trained to be. This is also what keeps
           ADR-073's surface narrow STRUCTURALLY — measured 2026-10-21, nb 2 / truncated_nb 2 /
           mixture_nb 5. Since #802 a lognormal has 2 as well, so the count alone no longer
           keeps the surface narrow;
        3. ⛔ it must DIFFER from the trained body's distribution. An equal value reads as an
           intervention and is none — C-324's inert-knob signature, the same reason
           ``reject_inert_struct_penalty`` exists;
        4. the pair must be one of ``EMIT_PAIRS`` (``nb`` and ``truncated_nb``), stated (#802).

        Torch-free: reads the registry's mirrors, never instantiating a family (CRP).
        """
        if self.emit_distribution is None:
            return self
        from views_hydranet.distributions import family_names
        from views_hydranet.distributions.registry import FAMILY_N_PARAMS

        if self.emit_distribution not in family_names():
            err_msg = (
                f"emit_distribution={self.emit_distribution!r} is not a registered distribution "
                f"family. Available: {', '.join(sorted(family_names()))}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.emit_distribution == self.body_distribution:
            err_msg = (
                f"emit_distribution={self.emit_distribution!r} equals "
                f"the distribution of body={self.body!r}, so it changes nothing. Remove "
                "it rather than leaving a setting that reads as an intervention and is not "
                "(C-324); None already means 'emit as trained'."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        trained_n = FAMILY_N_PARAMS.get(self.body_distribution)
        if trained_n is None:
            err_msg = (
                f"emit_distribution={self.emit_distribution!r} needs a registered family to be "
                f"trained on; body={self.body!r} has none, so "
                "there is no parameter layout to match."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        emit_n = FAMILY_N_PARAMS[self.emit_distribution]
        if emit_n != trained_n:
            err_msg = (
                f"emit_distribution={self.emit_distribution!r} emits {emit_n} parameters per cell "
                f"but the head was trained as body={self.body!r}, which emits {trained_n}. "
                "The channels mean what "
                "the trained family says they mean, so they cannot be read by a family with a "
                "different layout (ADR-073)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # 4. Then the pairs that may be emitted one from the other, stated rather than derived
        # from the number of parameters: the lognormal (#802) also has two, but its channels are
        # not an NB's (ADR-073).
        if (self.body_distribution, self.emit_distribution) not in EMIT_PAIRS:
            err_msg = (
                f"emit_distribution={self.emit_distribution!r} is not allowed with "
                f"body={self.body!r}. The pairs that may be emitted one from the other are "
                f"{sorted(EMIT_PAIRS)} (ADR-073)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_forecast_composition(self) -> "HydraNetConfig":
        # ADR-069 (Epic #183): cross-field rules for the composition axis. Torch-free — reads only
        # the registry's `family_names()`, never instantiating a family (CRP).
        from views_hydranet.distributions import family_names

        comp = self.forecast_composition
        # ⛔ ADR-073: these rules are about the EMITTED family, not the trained one. Composition is
        # what the gate multiplies at emit time, so "does this body produce its own zeros?" is a
        # question about the family being DRAWN FROM. The two are equal unless `emit_distribution`
        # is set, so this is byte-identical for every configuration that does not set it — which a
        # test asserts rather than assumes, because every roster model depends on it.
        emitted = self.emit_distribution or self.body_distribution
        # Names the family a message is about, and says which role it plays whenever the two differ
        # — a message blaming `body` for a rule applied to the emitted family sends
        # the reader to the wrong line — the C-242 lesson already learned inside this validator.
        emitted_desc = (
            f"emit_distribution='{emitted}'"
            if self.emit_distribution is not None
            else f"body='{self.body}'"
        )
        is_family = emitted in family_names()
        # (1) No registered family makes its own zeros (the only one that did, zinb, was deleted
        # on 2026-11-17, issue #628), so a family MUST declare a gate composition.
        if is_family and comp == "self_zeroed":
            err_msg = (
                f"{emitted_desc} is not self-zeroed, so "
                f"forecast_composition='self_zeroed' has no zero mechanism (ADR-069, glossary "
                f"§2 matrix). Declare a gate composition: {list(_GATE_COMPOSITIONS)}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # (2) composition applies ONLY to families; a gate on a legacy head is inert -> RAISE.
        if not is_family and comp != "self_zeroed":
            err_msg = (
                f"forecast_composition='{comp}' only applies to a distribution family "
                f"(the emitted family must be in {sorted(family_names())}); "
                f"{emitted_desc} is a legacy head — leave it at "
                f"the default 'self_zeroed' (the composer never runs on the legacy path)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # (3) threshold_gate needs τ in the OPEN unit interval; τ is meaningless otherwise.
        if comp == "threshold_gate":
            if self.gate_threshold is None or not (0.0 < self.gate_threshold < 1.0):
                err_msg = (
                    f"forecast_composition='threshold_gate' requires gate_threshold in the open "
                    f"interval (0,1); got {self.gate_threshold!r} (ADR-069)."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        elif self.gate_threshold is not None:
            err_msg = (
                f"gate_threshold={self.gate_threshold!r} is only consumed by "
                f"forecast_composition='threshold_gate', but forecast_composition='{comp}'. "
                f"Remove gate_threshold or select threshold_gate (ADR-069)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_body_supervision_latent(self) -> "HydraNetConfig":
        # C-193 (ADR-008/065): a supervision window on a body that trains on every cell (the
        # ranking body) is a silent no-op — the training step never masks such a body. Requesting
        # body_supervision='active' there is meaningless, so RAISE (not ignore). The body states
        # the fact (`requires_all_cells`); this check asks it, not a list of loss names (#630).
        # A config naming no body in use is refused by other checks.
        if self.body_supervision == "active":
            from views_hydranet.body.bodies import body_class_for

            body_class = body_class_for(self.body_distribution, self.body_loss)
            if body_class is not None and body_class.requires_all_cells:
                err_msg = (
                    f"body_supervision='active' supervises the point body, but body="
                    f"'{self.body}' gives the {body_class.__name__}, which trains on every "
                    f"cell (requires_all_cells) — the window would be silently ignored. Use "
                    f"body_supervision='all' with this loss, or the mean squared error body "
                    f"(body='mse_softplus_point') with a supervision window."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_target_weights(self) -> "HydraNetConfig":
        if self.target_weights is None:
            return self
        for w in self.target_weights.values():
            if w < 0:
                err_msg = f"target_weights values must be >= 0, got {self.target_weights}."
                logger.error(err_msg)
                raise ValueError(err_msg)
        missing = [t for t in self.regression_targets if t not in self.target_weights]
        if missing:
            err_msg = (
                f"target_weights is missing entries for regression targets: "
                f"{missing}. All regression_targets must have a weight."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        extra = [k for k in self.target_weights if k not in self.regression_targets]
        if extra:
            err_msg = (
                f"target_weights contains keys not in regression_targets: "
                f"{extra}. Remove them or check for typos."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def validate_scheduled_sampling_params(self) -> "HydraNetConfig":
        from views_hydranet.distributions import family_names

        draws = self.body_distribution in family_names()
        if self.ss_feedback is None:
            # Stated here, once, so the config says what training will feed back (#815).
            self.ss_feedback = "sample" if draws else "mean"
        if self.ss_feedback not in ("mean", "sample"):
            err_msg = f"ss_feedback must be 'mean' or 'sample'; got {self.ss_feedback!r}."
            logger.error(err_msg)
            raise ValueError(err_msg)
        if draws and self.ss_feedback == "mean":
            err_msg = (
                f"ss_feedback='mean' is not accepted for body={self.body!r}. A distribution body "
                "feeds back a draw from the distribution, in training as in the forecast "
                "(ADR-070): set ss_feedback to 'sample', or leave it unset (it then resolves to "
                "'sample' for this body)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # ADR-070: rollout_feedback None = AUTO (resolved to sample/mean at inference by family).
        check_rollout_feedback(self.rollout_feedback)
        # ADR-079 §5 condition 3 (#623). 'sample' feeds a random draw from the body back in during
        # a multi-month forecast, so it needs a body that can draw samples: a registered
        # distribution family. `HydraNetInference.__init__` already refuses this pair, but only
        # when a forecast starts, after the model has been trained. Refuse it here, when the
        # config is built. Same predicate as the forecast-time refusal, which stays.
        if self.rollout_feedback == "sample":
            from views_hydranet.distributions import family_names

            if self.body_distribution not in family_names():
                err_msg = (
                    "rollout_feedback='sample' feeds back a random draw from the body, which "
                    f"needs a distribution family; body="
                    f"{self.body!r} cannot draw samples. Set rollout_feedback to "
                    "'mean', or leave it unset (it then resolves to 'mean' for this body)."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        if self.ss_schedule is None:
            return self
        valid = ["linear", "inverse_sigmoid", "exponential"]
        if self.ss_schedule not in valid:
            err_msg = f"ss_schedule='{self.ss_schedule}' is not valid. Expected one of: {valid}"
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.ss_schedule == "linear" and self.ss_warmup_lessons is None:
            err_msg = "ss_schedule='linear' requires 'ss_warmup_lessons'."
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.ss_schedule in ("inverse_sigmoid", "exponential") and self.ss_k is None:
            err_msg = f"ss_schedule='{self.ss_schedule}' requires 'ss_k'."
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self.ss_schedule == "exponential" and self.ss_k is not None and self.ss_k >= 1.0:
            err_msg = f"ss_schedule='exponential' requires ss_k < 1.0, got {self.ss_k}."
            logger.error(err_msg)
            raise ValueError(err_msg)
        # Symmetric guard: Bengio 2015 inverse-sigmoid decay requires ss_k >= 1 (k<1 is the wrong
        # schedule shape; k=0 divides by zero in ScheduledSamplingMixer.get_epsilon).
        if self.ss_schedule == "inverse_sigmoid" and self.ss_k is not None and self.ss_k < 1.0:
            err_msg = f"ss_schedule='inverse_sigmoid' requires ss_k >= 1.0, got {self.ss_k}."
            logger.error(err_msg)
            raise ValueError(err_msg)

        # 2026-08-14 (C-259 / C-260 / C-234 cluster): when scheduled sampling is ACTIVE
        # (schedule set AND epsilon_max > 0) the TRAINING feedback must be constructed identically
        # to the INFERENCE feedback, else the model trains on a different exposure than it deploys,
        # silently invalidating any SS verdict (the exact class C-234/C-239 were closed around by
        # dropping ZINBcore + keeping ss_epsilon_max=0). Enforce that identity here, fail-loud.
        if self.ss_epsilon_max > 0:
            from views_hydranet.distributions import family_names

            is_family = self.body_distribution in family_names()
            # inference auto-resolves rollout_feedback None -> 'sample' for a family head,
            # else 'mean' (hydranet_inference.py:100-101). Mirror that to compare like-for-like.
            resolved_rf = self.rollout_feedback or ("sample" if is_family else "mean")
            if self.ss_feedback != resolved_rf:
                err_msg = (
                    f"scheduled sampling is active (ss_schedule={self.ss_schedule!r}, "
                    f"ss_epsilon_max={self.ss_epsilon_max}) but ss_feedback={self.ss_feedback!r} "
                    f"!= resolved rollout_feedback={resolved_rf!r}: training would feed back a "
                    f"different object than inference rolls out on (C-259). Set ss_feedback to "
                    f"match the resolved rollout_feedback ({resolved_rf!r}) — for a gated family "
                    f"head both are 'sample'."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            # 'mean' feedback under a GATED composition is rejected as a DESIGN CHOICE, not
            # because the two paths disagree. They used to: the training 'mean' path fed the
            # ungated body while inference composed the gate — that was C-259's original instance.
            # Since Epic #353 / S2 (#355) `_family_feedback_log1p` composes exactly as
            # `_emit_magnitude` does (both call `compose_mean`), so train == deploy holds for this
            # pair too. The guard stays because a family head's evidenced production feedback is
            # `sample` (ADR-070: it bounds the C-113 bloom 9/9 where `mean` blooms 9/9), and
            # letting `mean` through under SS would open an untested exposure at no benefit.
            # Delete this guard only with a pre-registered arm behind it — it is the thing that
            # keeps S2's "the composed-mean path is unreachable from SS" claim true.
            if self.forecast_composition != "self_zeroed" and self.ss_feedback == "mean":
                err_msg = (
                    "scheduled sampling is active with a GATED forecast_composition "
                    f"({self.forecast_composition!r}) but ss_feedback='mean'. The evidenced "
                    "feedback for a family head under SS is 'sample' (ADR-070); 'mean' is not "
                    "wrong-by-construction any more (both paths compose the gate since #355) but "
                    "it is unevidenced, and this guard keeps it off the SS path (C-259). Use "
                    "ss_feedback='sample' under a gate."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            # The AR substitution feeds the n_reg target forecasts into the feature channels
            # POSITIONALLY (training_engine.py:334-339); features must equal regression_targets in
            # ORDER, not just as sets (validate_laws only set-warns — C-260).
            if list(self.features) != list(self.regression_targets):
                err_msg = (
                    "scheduled sampling is active but features != regression_targets "
                    f"(order-strict): features={self.features} vs "
                    f"regression_targets={self.regression_targets}. The AR substitution replaces "
                    "feature channels with target forecasts positionally, so a reorder/mismatch "
                    "silently mis-feeds channels (C-260)."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        return self

    @model_validator(mode="after")
    def reject_mean_feedback_for_a_distribution_body(self) -> "HydraNetConfig":
        """A distribution body feeds back a draw, never its mean (ADR-070; issue #732).

        Feeding back the mean made the forecast grow over the 36 months in 9 of 9 arms (ADR-070).
        Until 2026-12-18 the field's own comment said the value "must stay 'sample'" while the
        config accepted 'mean'. Placed after `validate_scheduled_sampling_params` on purpose: a
        config with scheduled sampling on is still told about C-259 first.
        """
        from views_hydranet.distributions import family_names

        if self.rollout_feedback == "mean" and self.body_distribution in family_names():
            err_msg = (
                f"rollout_feedback='mean' is not accepted for body={self.body!r}. A distribution "
                "body feeds back a draw from the distribution: set rollout_feedback to 'sample', "
                "or leave it unset (it then resolves to 'sample' for this body). Feeding back "
                "the mean makes the forecast grow over the horizon (ADR-070)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    # --- Dict-compatibility layer (gradual migration from config["key"]) ---

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            err_msg = f"HydraNetConfig: key '{key}' not found."
            logger.error(err_msg)
            raise KeyError(err_msg) from None

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self) -> list[str]:
        return list(self.model_fields.keys()) + list(self.__pydantic_extra__.keys())

    @model_validator(mode="after")
    def reject_near_miss_keys(self) -> "HydraNetConfig":
        """A key that is ALMOST a known field is a typo, and `extra="allow"` would swallow it.

        `extra = "allow"` is load-bearing and must stay: configs legitimately carry keys owned by
        other layers (`skip_predictions_delivery` is read by views-pipeline-core's config sniffer,
        not here). So unknown keys cannot simply be rejected.

        But the same tolerance means `freeze_recurent: "cell"` validates, does nothing, and looks
        enabled — the **C-324 inert-knob signature**, on a setting whose whole point is that it
        changes a delivered forecast. This guard splits the two cases: an unknown key that is
        within one edit of a real field is a typo and fails loud; anything else is another layer's
        business and passes untouched.

        Threshold is distance 1 deliberately. Distance 2 flags `delta` against `theta` and similar
        unrelated short names, which would make the guard a nuisance and get it disabled.

        ⚠️ **Known live near-miss: `rnn_type` vs `run_type`.** `rnn_type` is a real key in this
        platform — `dancing_queen` and `party_princess` carry it — and it is one edit from
        `run_type`. Those two are `BlockRNNModel`, so they never reach this schema, and a sweep of
        every model in views-models confirms **0 of the 8 HydraNet configs** trips this guard
        today. But HydraNet is itself an RNN, so a future HydraNet gaining an `rnn_type` key would
        be rejected with a confusing "did you mean run_type?". If that happens the fix is an
        explicit allowlist of platform-legitimate keys, NOT loosening the distance threshold.
        """
        extras = getattr(self, "__pydantic_extra__", None) or {}
        if not extras:
            return self
        known = set(type(self).model_fields)

        def within_one_edit(a: str, b: str) -> bool:
            if abs(len(a) - len(b)) > 1:
                return False
            if len(a) == len(b):
                return sum(x != y for x, y in zip(a, b)) == 1
            short, long = (a, b) if len(a) < len(b) else (b, a)
            for i in range(len(long)):
                if long[:i] + long[i + 1 :] == short:
                    return True
            return False

        typos = {
            k: sorted(f for f in known if within_one_edit(k, f))
            for k in extras
            if any(within_one_edit(k, f) for f in known)
        }
        if typos:
            detail = "; ".join(f"{k!r} -> did you mean {v}?" for k, v in sorted(typos.items()))
            err_msg = (
                f"config key(s) one edit away from a real field: {detail}. Rename, or if the key "
                "genuinely belongs to another layer, rename it so it is not a near-miss. "
                'extra="allow" would otherwise accept it, and the setting would do nothing.'
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return self

    class Config:
        extra = "allow"  # Tolerant Handshake


class ConfigInitializer:
    """
    Handles the initialization, normalization, and validation of
    HydraNet run-time configurations.
    """

    def __init__(self, raw_config: Dict[str, Any]) -> None:
        """
        Store the raw configuration from the pipeline core.
        """
        self._raw = raw_config

    def get_config(self) -> dict:
        """
        Returns the processed and strictly validated configuration as a dict.
        This is the single 'Handshake' point for the whole pipeline.

        Validation is enforced by the HydraNetConfig Pydantic constructor —
        any missing fields or legacy keys trigger a loud ValidationError.
        The result is returned as a plain dict because the parent class
        (ForecastingModelManager.configs setter) requires isinstance(dict).
        """
        config_obj = HydraNetConfig(**self._raw)
        return config_obj.model_dump()
