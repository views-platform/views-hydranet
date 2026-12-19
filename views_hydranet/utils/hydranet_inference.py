import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import Module
from tqdm import tqdm

from views_hydranet.distributions import resolve_family
from views_hydranet.distributions.composition import compose_mean, compose_samples
from views_hydranet.distributions.sampling import log1p_of_fed_back_draws
from views_hydranet.utils.correlated_bernoulli import correlated_bernoulli
from views_hydranet.utils.disk_guard import assert_cube_fits
from views_hydranet.utils.feedback_field_transforms import (
    inject,
    magnitude_perturb,
    parse_feedback_transform,
    spatial_scramble,
    splice_occurrence_magnitude,
    thin,
)
from views_hydranet.utils.gate_field_structure import gate_structure_stats
from views_hydranet.utils.random_streams import stream, stream_state
from views_hydranet.utils.training_support import largest_allowed_draws, refuse_draw_beyond
from views_hydranet.utils.visual_diagnostics import VisualDiagnostics

if TYPE_CHECKING:
    from views_hydranet.utils.volume_handler import VolumeHandler

logger = logging.getLogger(__name__)

# The ConvLSTM packs its recurrent state into ONE tensor of 8 equal channel groups:
# hs_1..hs_4 (short-term / hidden) then hl_1..hl_4 (long-term / cell) — see
# HydraBNrecurrentUnet_06_LSTM4.forward's `torch.split(h, split_h, dim=1)`. Freezing a memory type
# is therefore a channel slice, and the halves are contiguous.
# Every random stream of a forecast is named in `utils.random_streams`: the draws of a month, the
# dropout mask of a pass, and one stream each for the diagnostics that draw (the feedback
# transform, the correlated gate, the gate probe, and what is fixed for a whole feedback arm).
# None shares with another: an intervention drawn from the stream it perturbs correlates with
# what it measures, and the probe is an OBSERVER — sharing the transform's stream made enabling
# it change the treatment it observes, measured at 71 of 225 active cells flipping under
# `thin(p=0.25)` (S7/#360).

# Ceiling on EACH diagnostic stats buffer. They are plain lists on an engine the orchestrator
# builds ONCE and holds across every origin, and one record is appended per
# (origin x posterior pass x step x batch x channel) — so at D=256 over 13 origins they reach
# hundreds of MB, held for the whole run, on top of the DxK cube. The first gate-probe run was
# SIGKILLed at rc=137 (the OOM killer) and the cause was never bounded. A diagnostic that can kill
# the run it is diagnosing is worse than no diagnostic (S8/#361).
#
# Truncation is LOUD and counted (`diagnostic_stats_dropped`): a silently short buffer would bias
# every column toward the early origins, which is the same silent-control defect class the arms
# themselves are guarded against. If a run truncates, lower `posterior_D` or narrow the origins.
#
# The number is a MEMORY budget, not a record count: measured at ~280 B/record for the feedback
# buffer and ~504 B for the gate buffer, 100k caps them at ~28 MB and ~50 MB, flat thereafter. A
# 13-origin x 35-step x 3-target run spends 1,365 records per posterior pass, so everything up to
# D≈73 is captured whole. It is deliberately NOT raised to fit D=256 (349,440 records, ~100 and
# ~175 MB): a ceiling set to accommodate the configuration that caused the OOM bounds nothing.
DIAGNOSTIC_STATS_MAX_RECORDS = 100_000


_STATE_GROUPS = 8
FREEZE_RECURRENT_MODES = ("hidden", "cell", "all")


def blend_recurrent_state(
    new: torch.Tensor, anchor: torch.Tensor, mode: str, weight: float = 1.0
) -> torch.Tensor:
    """Return the evolved state with the ``mode`` memory type pulled ``weight`` toward ``anchor``.

    **A diagnostic, not a mechanism.** ``freeze_h`` was retired (ADR-027, 2026-06-05) and stays
    retired: this is reachable only from an explicit ``HydraNetInference`` argument, never from a
    model config, so no production run can enable it.

    It exists because the question ``freeze_h``'s ablation answered is not the question now being
    asked. `reports/results_freezeh_ablation.md` (2026-06-04) measured **regression CRPS** on a
    pre-ADR-070 artifact that exploded at ~1e17 in every arm, and concluded freezing was inert
    against the C-113 runaway. It never measured **classification**, and activation-aware metrics
    did not exist until 2026-08. Whether holding the state preserves *gate* skill across the
    horizon is untested, not refuted (C-222).

    Args:
        new: the state the model just produced, ``[B, C, H, W]``.
        anchor: the state to hold, same shape — in the rollout, the state at the end of the seed
            step, i.e. everything learned from real observations.
        mode: ``"hidden"`` (hold the short-term half), ``"cell"`` (hold the long-term half), or
            ``"all"`` (hold both — the full hard prior).
        weight: how far to pull the selected half back toward the anchor at each step, as a convex
            blend ``weight * anchor + (1 - weight) * new``. **1.0 (default) is a hard freeze and is
            byte-identical to the pre-dial behaviour**; 0.0 is a no-op. Values in between apply an
            exponential pull, so the free evolution decays toward the anchor rather than being
            replaced by it — which is the shape the L=300 result argues for: freezing the cell
            recovers 23% of the oracle gap (M38/M39), leaving 77% open, and a hard freeze is the
            most extreme setting of a dial nobody had turned.

    Returns:
        A new tensor. Neither input is mutated.

    Raises:
        ValueError: unknown ``mode``, mismatched shapes, a channel count not divisible by 8 (the
            split would silently mis-assign memory types), or a ``weight`` outside [0, 1] — an
            extrapolating blend is not a decay and would leave the state off the segment entirely.
    """
    if mode not in FREEZE_RECURRENT_MODES:
        err_msg = (
            f"blend_recurrent_state: mode must be one of {FREEZE_RECURRENT_MODES}; got {mode!r}."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    if new.shape != anchor.shape:
        err_msg = (
            f"blend_recurrent_state: shape mismatch, new={tuple(new.shape)} vs "
            f"anchor={tuple(anchor.shape)}. Both must be the same recurrent state tensor."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    channels = new.shape[1]
    if channels % _STATE_GROUPS != 0:
        err_msg = (
            f"blend_recurrent_state: {channels} channels is not divisible by {_STATE_GROUPS}. "
            "The ConvLSTM state is 4 short-term + 4 long-term groups; an uneven split would "
            "silently hold the wrong memory type."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    if not 0.0 <= weight <= 1.0:
        err_msg = (
            f"blend_recurrent_state: weight must be in [0, 1]; got {weight!r}. Outside that range "
            "the result is an extrapolation, not a blend, and the state leaves the segment "
            "between what the model produced and what it learned from real observations."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    # weight == 1.0 takes the original branches verbatim, so the hard-freeze arms already measured
    # (M38/M39) stay byte-identical rather than passing through new float arithmetic.
    if weight == 1.0:
        if mode == "all":
            return anchor.clone()
        half = channels // 2  # hs_1..hs_4 | hl_1..hl_4
        if mode == "hidden":
            return torch.cat([anchor[:, :half], new[:, half:]], dim=1)
        return torch.cat([new[:, :half], anchor[:, half:]], dim=1)

    # `torch.lerp(a, b, w) == a + w * (b - a)`, i.e. the convex blend, as ONE fused kernel and one
    # allocation, on ONLY the half that survives. The first version wrote
    # `weight * anchor + (1 - weight) * new` across the FULL state and then sliced half of it away.
    # Benchmarked at the real state shape: 36.2 ms/call full-blend vs 12.3 ms/call here, against
    # 7.1 ms for the weight==1.0 `cat` above — at ~36 rollout steps that is seconds per origin,
    # not minutes.
    # (The wall-clock investigation behind those numbers is in the state-freeze-l300 dossier, not
    # here.)
    if mode == "all":
        return torch.lerp(new, anchor, weight)
    half = channels // 2
    if mode == "hidden":
        head = torch.lerp(new[:, :half], anchor[:, :half], weight)
        return torch.cat([head, new[:, half:]], dim=1)
    tail = torch.lerp(new[:, half:], anchor[:, half:], weight)
    return torch.cat([new[:, :half], tail], dim=1)


class HydraNetInference:
    """Handles inference with the HydraNet model.

    Includes model loading, inference execution, and posterior sampling using
    Monte Carlo Dropout for uncertainty estimation.
    """

    def __init__(
        self,
        model: Module,
        config: dict,
        device: Optional[str] = None,
        visualizer: Optional["VisualDiagnostics"] = None,
        freeze_recurrent: Optional[str] = None,
        freeze_recurrent_weight: float = 1.0,
        feedback_transform: Optional[str] = None,
        feedback_length_scale: Optional[float] = None,
        record_gate_probe: bool = False,
        body_mean_dump_dir: Optional[str] = None,
        freeze_anchor_roll: Optional[int] = None,
        per_step_roll: Optional[str] = None,
        largest_training_values: Optional[Dict[str, float]] = None,
    ) -> None:
        """Initializes the inference pipeline for HydraNet.

        Args:
            model: The trained PyTorch model for inference.
            config: Configuration settings for inference.
            device: The device to run inference on ('cuda' or 'cpu').
                If not specified, it is automatically detected.
            visualizer: Optional VisualDiagnostics observer.
            freeze_recurrent: **Diagnostic only.** ``None`` (default) evolves the full ConvLSTM
                state — the only production behaviour, byte-identical to before this argument
                existed. ``"hidden"`` / ``"cell"`` / ``"all"`` hold that memory type at its
                end-of-seed-step value for the whole free-running rollout; see
                :func:`blend_recurrent_state`. Deliberately **not** a config key, so no model
                config can enable it and ADR-027's retirement of ``freeze_h`` is untouched.
            feedback_transform: **Diagnostic only.** ``None`` (default) feeds back exactly what
                ``rollout_feedback`` produces — byte-identical to before this argument existed. A
                spec string (e.g. ``"thin:0.25"``, ``"use_real"``, ``"wrong_month:-60"``) replaces
                the fed-back **dynamic** channels; statics are never touched. Also not a config
                key. See :mod:`views_hydranet.utils.feedback_field_transforms`.
            largest_training_values: the largest value of every regression target in the months
                the model was trained on, in the target's own units (ADR-082). Required for a
                distribution body, whose every draw is compared with it before it is fed back.
                A point body does not use it here; its forecast is checked by the orchestrator.

        Raises:
            TypeError: If model or config are of incorrect types.
            ValueError: If ``freeze_recurrent`` is not None or a known mode; if the config has no
                ``torch_seed``; if a distribution body comes without ``n_head_samples``,
                ``forecast_composition``, a largest training value per target or
                ``max_forecast_to_training_ratio``; if a point body asks for several
                trajectories per pass.
        """
        # Step 1: Determine the best available device
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        logger.info(f"Using device: {self.device}")

        # Step 2: Validate inputs
        if not isinstance(model, Module):
            err_msg = "Expected 'model' to be an instance of torch.nn.Module."

            logger.error(err_msg)

            raise TypeError(err_msg)
        if not isinstance(config, dict):
            err_msg = "Expected 'config' to be a dictionary."

            logger.error(err_msg)

            raise TypeError(err_msg)

        self.model: Module = model
        self.config = config
        # The model carries the body it was built for (#100). A model unpickled without a sidecar
        # never passed `choose_model`, so the body is checked here as well (issue #628).
        self.output_distribution = getattr(model, "output_distribution", "standard")
        from views_hydranet.utils.config_initializer import check_output_distribution

        check_output_distribution(self.output_distribution)
        # ADR-067 strangler-fig: a registered family owns emit (family.mean) + sampling
        # (family.sample). resolve_family returns None for every legacy value, so those keep their
        # exact emit/sampler path below (byte-identical). Head emits activated params per cell.
        #
        # ADR-073: the family we EMIT from need not be the one we TRAINED on. `emit_distribution`
        # is None for every existing config, so `_emit_distribution` is `output_distribution` and
        # this is byte-identical — the whole roster depends on that and a test pins it. When set,
        # resolving `_family` here is the ONLY change needed: every other use of `self._family`
        # (`:278` feedback auto-resolve, `:287`/`:418` validation, `_emit_magnitude`, the feedback
        # mean and draw, and the emitted cube) is already emit-side. `self.output_distribution`
        # stays the TRAINED name, because the legacy branches below key on the head's layout.
        self._emit_distribution = config.get("emit_distribution") or self.output_distribution
        self._assert_emit_family_can_read_this_head()
        self._family = resolve_family(self._emit_distribution)
        # H-SAMPLE / ADR-070: the autoregressive FEEDBACK copy — the C-113 bloom mitigation.
        # None (default) = AUTO: resolve to 'sample' for a registered family head (the mitigation;
        # T=0-neutral so the scored T=0 product is byte-unchanged), 'mean' for a legacy head (raw
        # pred — byte-identical to history). Explicit values override: 'sample' (composition-aware
        # family draw), 'mean' (emit-mean E[y]). ('teacher_forced' was removed 2026-11-20, #634.)
        from views_hydranet.utils.config_initializer import check_rollout_feedback

        rf = config.get("rollout_feedback")
        check_rollout_feedback(rf)
        if rf is None:
            rf = "sample" if self._family is not None else "mean"
        self.rollout_feedback = rf
        if self.rollout_feedback == "sample" and self._family is None:
            err_msg = (
                "rollout_feedback='sample' needs a registered distribution family "
                f"(output_distribution={self.output_distribution!r} has none)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # #732: `rollout_feedback: None` is resolved from the model, so neither the config nor the
        # run's files say which mode a forecast used. This line does.
        logger.info(
            "🔁 What is fed back each forecast month: "
            + ("a draw" if self.rollout_feedback == "sample" else "the mean")
            + f" (rollout_feedback={self.rollout_feedback!r}); drawn from: "
            + (self._emit_distribution if self._family is not None else "no distribution")
            + "."
        )
        # Every random stream of a forecast is named from this number (utils.random_streams).
        if config.get("torch_seed") is None:
            err_msg = "The config has no 'torch_seed': a forecast cannot name its random streams."
            logger.error(err_msg)
            raise ValueError(err_msg)
        self._seed = config["torch_seed"]
        # Refused here and not at the first pass: a seed that cannot name a stream (a fraction,
        # a negative number, 2**64 or more).
        stream_state(self._seed, origin=0, pass_index=0, trajectory=0, month=0, purpose="draw")
        # How many trajectories one pass gives, how the gate is applied to a draw, and the
        # largest value a draw may have. All three are read and never assumed: the forecast code
        # used to fall back to one draw and to 'self_zeroed', the body without its gate (#748).
        self._composition: Optional[str] = None
        self._largest_allowed: Optional[List[float]] = None
        if self._family is not None:
            missing = [
                key
                for key in ("n_head_samples", "forecast_composition")
                if config.get(key) is None
            ]
            if missing:
                err_msg = (
                    f"A distribution body ({self._emit_distribution!r}) needs {missing} in its "
                    "config: n_head_samples is the number of trajectories each pass gives, and "
                    "forecast_composition says how the gate is applied to a draw (ADR-069). "
                    "Neither has a fallback here (views-hydranet#748)."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            per_pass = config["n_head_samples"]
            if not isinstance(per_pass, int) or isinstance(per_pass, bool) or per_pass < 1:
                err_msg = f"n_head_samples must be a whole number from 1, got {per_pass!r}."
                logger.error(err_msg)
                raise ValueError(err_msg)
            self._trajectories_per_pass = per_pass
            self._composition = config["forecast_composition"]
            self._largest_allowed = largest_allowed_draws(
                largest_training_values,
                ratio=config.get("max_forecast_to_training_ratio"),
                targets=config["regression_targets"],
            )
        else:
            if config.get("n_head_samples", 1) != 1:
                err_msg = (
                    f"n_head_samples={config['n_head_samples']!r}, but this is a point body: it "
                    "has no distribution to draw from, so one pass gives one trajectory. Write 1."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            self._trajectories_per_pass = 1
        # Diagnostic recurrent-state freeze (see blend_recurrent_state). Validated here rather
        # than at the call site so a typo fails loud instead of silently running the control arm —
        # a silent no-op would make an experiment report "no effect" when it never ran.
        if freeze_recurrent is not None and freeze_recurrent not in FREEZE_RECURRENT_MODES:
            err_msg = (
                f"freeze_recurrent must be None or one of {FREEZE_RECURRENT_MODES}; "
                f"got {freeze_recurrent!r}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if not 0.0 <= freeze_recurrent_weight <= 1.0:
            err_msg = (
                f"freeze_recurrent_weight must be in [0, 1]; got {freeze_recurrent_weight!r}."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # The inert pair, rejected HERE as well as in HydraNetConfig.reject_inert_clamp: research
        # drivers set these two attributes on the orchestrator after construction and never pass
        # through pydantic, so a config-level check alone left `cell@0.0` reachable — and the
        # effective-verdict log below would then print CLAMPED over a blend that is the identity
        # (`torch.lerp(new, anchor, 0.0) is new`). That is the C-331 lie on the line meant to close
        # it (#372 review). A weight of 0 with a mode set is not a weak clamp; it is the control
        # under the treatment's name. Say `freeze_recurrent=None` for the control.
        if freeze_recurrent is not None and freeze_recurrent_weight == 0.0:
            err_msg = (
                f"freeze_recurrent={freeze_recurrent!r} with freeze_recurrent_weight=0.0 is "
                "inert: blend_recurrent_state returns the freely-evolved state unchanged, so this "
                "would "
                "log CLAMPED and run the unclamped control (C-324/C-331). Use "
                "freeze_recurrent=None for the control, or a weight > 0 to clamp."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        self.freeze_recurrent = freeze_recurrent
        self.freeze_recurrent_weight = freeze_recurrent_weight
        # S5/#358: the EFFECTIVE clamp verdict, emitted here because this is the last point at
        # which `freeze_recurrent` can change — the orchestrator logs what config asked for, and a
        # research driver may override the attribute between the two. ADR-027 §2.1 put the clamp in
        # production, the artifact sidecar does not record it, and nothing else prints it, so
        # without this line a delivered forecast carries no evidence of whether it was clamped.
        if self.freeze_recurrent is not None:
            logger.info(
                "🧊 HydraNetInference: recurrent state CLAMPED — freeze_recurrent=%r, weight=%s "
                "(ADR-027 §2.1).",
                self.freeze_recurrent,
                self.freeze_recurrent_weight,
            )
        else:
            logger.info(
                "HydraNetInference: recurrent state evolves freely (freeze_recurrent unset — "
                "ADR-027 §2 behaviour)."
            )

        # DIAGNOSTIC (silence-vs-fade EXP-3): spatially roll the anchor before holding it. The
        # clamp pins the state to its last real-observation value, which tangles two things — the
        # state's SCALE and its MAP of which cells are hot. A roll is a permutation: it preserves
        # every scalar property of the anchor exactly (norm, mean, variance, per-channel
        # distribution, internal spatial smoothness) and destroys only its correspondence to the
        # geography. So the arm clamps just as hard, to a state just as well-behaved, that is
        # simply about the wrong places — which is what separates "the clamp preserves placement"
        # from "the clamp steadies the state's scale".
        if freeze_anchor_roll is not None:
            if not isinstance(freeze_anchor_roll, int) or isinstance(freeze_anchor_roll, bool):
                err_msg = f"freeze_anchor_roll must be an int or None; got {freeze_anchor_roll!r}."
                logger.error(err_msg)
                raise ValueError(err_msg)
            if freeze_anchor_roll == 0:
                # A zero roll is the plain clamp wearing a rolled arm's label — it would write a
                # duplicate of the control into a file named for the treatment.
                err_msg = (
                    "freeze_anchor_roll=0 is the identity and reproduces the plain clamp arm; "
                    "run freeze_recurrent alone for that control instead."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            if freeze_recurrent is None:
                # Rolling an anchor nobody holds changes nothing. A silent no-op here would make
                # the arm report "no effect" when it never ran.
                err_msg = (
                    "freeze_anchor_roll needs freeze_recurrent set — the anchor is only read when "
                    "a memory half is held, so rolling it without a clamp is a no-op."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        self.freeze_anchor_roll = freeze_anchor_roll

        # DIAGNOSTIC (Wave 2 attribution): spatially roll exactly ONE driver at EVERY step, then
        # measure how far the emitted field follows it. Which driver drags the forecast is the
        # attribution. A roll is a permutation, so the driver keeps its scale, distribution and
        # internal structure and loses only its correspondence to the geography -- the same
        # operation EXP-3b validated for the anchor, applied per step to a live driver.
        # Spec is "<driver>:<shift>", e.g. "cell:90".
        self.per_step_roll = None
        if per_step_roll is not None:
            try:
                which, raw = str(per_step_roll).split(":")
                shift = int(raw)
            except ValueError:
                err_msg = f"per_step_roll must look like 'cell:90'; got {per_step_roll!r}."
                logger.error(err_msg)
                raise ValueError(err_msg)
            if which not in ("input", "hidden", "cell"):
                err_msg = f"per_step_roll driver must be input|hidden|cell; got {which!r}."
                logger.error(err_msg)
                raise ValueError(err_msg)
            if shift == 0:
                # A zero roll is the control arm wearing the treatment's label.
                err_msg = "per_step_roll shift 0 is the identity; run the plain arm instead."
                logger.error(err_msg)
                raise ValueError(err_msg)
            self.per_step_roll = (which, shift)

        # Diagnostic body-mean dump (silence-vs-fade dossier, 2026-09-02). Same contract as
        # freeze_recurrent: explicit argument, no config key, default None = byte-identical
        # production path. When set, writes the family's count-space body mean E[Y|body] and the
        # gate P(y>0) as raw fields, averaged over ALL D MC-dropout passes — matching what the
        # scorer ranks on. (It wrote pass 0 only until 2026-09-03; the `n_passes` key in the npz is
        # what tells the two apart, and this comment said "pass 0" until S8/#361. C-320.) It reads
        # tensors the family
        # path already computes and adds NO forward pass and NO train()-mode work, so it cannot
        # perturb the run it measures (the BatchNorm scar: an extra train()-mode forward silently
        # wrote running stats). Every statistic is derived OFFLINE from these fields, so no
        # analysis logic sits in the inference path.
        self.body_mean_dump_dir = body_mean_dump_dir
        if body_mean_dump_dir is not None and self._family is None:
            err_msg = (
                "body_mean_dump_dir needs a registered distribution family "
                f"(output_distribution={self.output_distribution!r} has none)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

        # Diagnostic feedback-field transform (#258/#262 — measuring `the feedback realism gap`).
        # Same contract as freeze_recurrent: explicit argument, no config key, default None =
        # byte-identical production path. Parsed here so an unknown arm raises before any GPU time.
        self.feedback_transform = feedback_transform
        self._feedback_arm = (
            parse_feedback_transform(feedback_transform) if feedback_transform else None
        )
        if self._feedback_arm:
            # The transforms convert with expm1/log1p, which is the round-trip ONLY if every
            # dynamic feature is log1p-transformed. `validate_family_requires_log1p_targets` covers
            # family heads' regression_targets and nothing else, so an asinh/identity feature would
            # run every arm on mis-scaled counts and emit plausible, wrong dose-response numbers —
            # the one failure the transforms module declares must be impossible.
            log1p_cols = set((config.get("transformations") or {}).get("log1p", []))
            not_log1p = [f for f in config.get("features", []) if f not in log1p_cols]
            if not_log1p:
                err_msg = (
                    f"feedback_transform={feedback_transform!r} needs every dynamic feature in "
                    f"log1p space (the transforms round-trip with expm1/log1p), but {not_log1p} "
                    "are not in transformations['log1p']. Every arm would be run on mis-scaled "
                    "counts and would look plausible."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        # Every arm self-reports the field it actually fed, per (sample, step). This is not
        # instrumentation for one experiment — it is how we check on REAL data that a transform did
        # what its fixture tests say it does. A `thin` arm whose active fraction did not fall is a
        # silent no-op, and would otherwise be published as "this axis does not matter".
        self.feedback_field_stats: List[dict] = []
        # Records the two buffers refused, per buffer. Non-empty means a column read off them is a
        # PREFIX of the run, not the run — see DIAGNOSTIC_STATS_MAX_RECORDS.
        self.diagnostic_stats_dropped: Dict[str, int] = {}
        # Does the GATE still carry the spatial structure that `compose_samples`' independent
        # Bernoulli then discards? Two fixes with nothing in common hang on the answer — a
        # correlated sampler (no retraining) vs training-side work. See
        # views_hydranet/utils/gate_field_structure.py.
        #
        # OPT-IN, not implied by an arm. Each record runs a randperm over the grid, a topk, and (on
        # sample 0) five correlated draws whose kernels reach 49x49 at the calibration length
        # scales — per origin x step x target, on every arm including ones with nothing to do with
        # the gate. The first probe run was SIGKILLed (rc=137, `gateprobe_manifest.txt`) — the OOM
        # killer, and the instrumentation was the resource problem, not the model. The compute cost
        # above is why the probe is opt-in; the MEMORY cost was unbounded until S8/#361 capped both
        # buffers at DIAGNOSTIC_STATS_MAX_RECORDS.
        self.record_gate_probe = bool(record_gate_probe)
        self._record_gate_probe = self.record_gate_probe
        self.gate_structure_stats: List[dict] = []
        # The probe's OWN stream (utils.random_streams, purpose "gate_probe"). Set per trajectory;
        # None until then, and None whenever the probe is off.
        self._fb_gate_probe_gen = None
        # DIAGNOSTIC: correlation length for the fed-back gate draw. None = production's
        # independent Bernoulli. Applies to the FEEDBACK path only; the scored cube is untouched.
        if feedback_length_scale is not None and feedback_length_scale <= 0:
            err_msg = f"feedback_length_scale must be > 0 or None, got {feedback_length_scale}."
            logger.error(err_msg)
            raise ValueError(err_msg)
        if feedback_length_scale is not None:
            # The copula is reachable only from _draw_month, and only on the soft_gate branch.
            # Under any other configuration a run launched with a correlation length executes the
            # CONTROL end to end and reports "correlated sampling is NULL" — a null manufactured by
            # the harness rather than measured. Fail here, as freeze_recurrent and
            # parse_feedback_transform already do, so a diagnostic can never silently no-op.
            comp = self._composition
            if self.rollout_feedback != "sample" or comp != "soft_gate":
                err_msg = (
                    "feedback_length_scale needs rollout_feedback='sample' and "
                    f"forecast_composition='soft_gate' to have any effect; got "
                    f"rollout_feedback={self.rollout_feedback!r}, forecast_composition={comp!r}. "
                    "Under this configuration the correlated sampler is never reached and the run "
                    "would silently produce the independent-Bernoulli control."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
        self._feedback_length_scale = feedback_length_scale
        # Set per trajectory in `_run_pass`; declared here so the attribute always exists.
        self._fb_correlated_gen: torch.Generator | None = None

        # A mode that feeds back something other than the delivered value is a diagnostic. Say
        # so once, where the run's log is read (story #787).
        other_feedback = []
        if self._family is not None and self.rollout_feedback == "mean":
            other_feedback.append("rollout_feedback='mean'")
        if self._feedback_arm and self._feedback_arm[0] != "identity":
            other_feedback.append(f"feedback_transform={feedback_transform!r}")
        if feedback_length_scale is not None:
            other_feedback.append(f"feedback_length_scale={feedback_length_scale!r}")
        if self.per_step_roll is not None:
            other_feedback.append(f"per_step_roll={per_step_roll!r}")
        if other_feedback:
            logger.warning(
                f"⚠️ Diagnostic mode ({', '.join(other_feedback)}): what is fed back each month "
                "is not the delivered value, so the delivered values are not the trajectory that "
                "was fed back. Delivered is the model's own value of each month."
            )

        self.viz = visualizer or VisualDiagnostics({"diagnostic_visualizations": False})

        # Step 3: Move model to device and configure for inference.
        self.model.to(self.device)
        self.model.eval()
        # ADR-057: enable MC-Dropout with a *locked* (consistent) mask. The model
        # owns its stochastic-dropout state; inference just asks for it. The mask
        # is then refreshed once per pass by reset_locked_dropout() at the
        # top of _run_pass(), so it is held fixed across the pass's history and
        # every 36-step trajectory of the pass — preventing per-step dropout noise from
        # compounding into runaway predictions (C-113). hasattr-guarded so bare
        # mock models (used in tests) skip cleanly.
        if hasattr(self.model, "set_locked_dropout"):
            self.model.set_locked_dropout(True)

        logger.info("HydraNetInference initialized successfully.")

    @property
    def values_in_target_units(self) -> bool:
        """Whether ``generate_posterior_samples`` returns its values in the targets' own units
        (deaths). True for a distribution body, whose values are draws kept as drawn; False for
        a point body, whose values are in the model's space. The orchestrator compares this with
        what the config's ``body`` declares before it decides whether to invert."""
        return self._family is not None

    def _assert_emit_family_can_read_this_head(self) -> None:
        """ADR-073's parameter-layout rule, re-checked for callers that never ran the schema.

        ⛔ `HydraNetConfig` already enforces this, and that is not enough. This class is routinely
        constructed from a RAW DICT — `get_hp_config()` returns one, and every measurement driver
        in `reports/` builds one — and such a caller never ran `validate_emit_distribution`. With
        `extra="allow"` upstream, an unchecked `emit_distribution` would be neither rejected nor
        honoured on that path: **silently ignored**, which is the precise failure this axis exists
        to avoid. The repo already re-checks twice for exactly this reason (`choose_loss` for
        `body_nll_denominator`, and the inert clamp in this same `__init__`).

        No-op when the emitted family is the trained one, which is every existing config.
        """
        if self._emit_distribution == self.output_distribution:
            return
        from views_hydranet.distributions.registry import FAMILY_N_PARAMS

        emit_n = FAMILY_N_PARAMS.get(self._emit_distribution)
        trained_n = FAMILY_N_PARAMS.get(self.output_distribution)
        if emit_n is None or trained_n is None:
            err_msg = (
                f"emit_distribution={self._emit_distribution!r} requires both it and "
                f"output_distribution={self.output_distribution!r} to be registered distribution "
                f"families; got {', '.join(sorted(FAMILY_N_PARAMS))} as the registered set."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if emit_n != trained_n:
            err_msg = (
                f"emit_distribution={self._emit_distribution!r} emits {emit_n} parameters per "
                f"cell but this head was trained as {self.output_distribution!r}, which emits "
                f"{trained_n}. The channels mean what the trained family says they mean "
                f"(ADR-073)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

    def _real_dynamic(self, full_tensor, model_in_indices, n_dyn: int, step: int):
        """The REAL dynamic channels at ``step``, log1p space: month ``step`` of the input,
        sliced to the dynamic prefix (the same slice ``use_real`` feeds in full).

        An off-by-one here would compare the wrong month and every arm built on it would be
        confidently wrong while looking healthy; `tests/test_feedback_transform_seam.py` (F1)
        checks the month against the input volume.
        """
        n_months = full_tensor.shape[1]
        if not 0 <= step < n_months:
            err_msg = (
                f"feedback transform asked for month index {step}, outside the loaded window "
                f"[0, {n_months - 1}]. Refusing to clamp — a silently substituted month would "
                "make the arm uninterpretable."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return full_tensor[:, step, model_in_indices, :, :][:, :n_dyn]

    def _apply_feedback_transform(
        self, t0_autoreg, full_tensor, model_in_indices, n_static: int, step: int, origin: int
    ):
        """Replace the fed-back DYNAMIC channels per the diagnostic arm. Statics are untouched.

        All field manipulation happens in **count space** (``expm1`` in, ``log1p`` out) because
        the model's dynamic inputs are ``log1p(counts)`` with no standardisation. See
        :mod:`views_hydranet.utils.feedback_field_transforms`.
        """
        name, param = self._feedback_arm
        n_dyn = t0_autoreg.shape[1] - n_static
        model_log1p = t0_autoreg[:, :n_dyn]

        # --- step remappings: choose WHICH month's real field, change nothing about it ---------
        if name == "identity":
            return t0_autoreg
        if name in ("use_real", "wrong_month", "shuffle_months", "hold_last_real"):
            src = {
                "use_real": step,
                "wrong_month": step + int(param or 0),
                "shuffle_months": self._month_shuffle.get(step, step),
                # #324 PROBE-A: always the origin's own month, so the fed field never evolves and
                # nothing the model emitted is ever fed back.
                "hold_last_real": origin,
            }[name]
            if name == "use_real":
                # The FULL slice of month `t` — including its statics from month `t`. The
                # feedback branch attaches statics from month `origin` instead, so reusing those
                # would make F1's byte-identity depend on the statics being time-invariant, which
                # nothing here asserts.
                return full_tensor[:, src, model_in_indices, :, :]
            real = self._real_dynamic(full_tensor, model_in_indices, n_dyn, src)
            return torch.cat([real, t0_autoreg[:, n_dyn:]], dim=1)

        # --- field transforms: degrade the REAL field (E2) or splice the two (E4) -------------
        real_counts = torch.expm1(
            self._real_dynamic(full_tensor, model_in_indices, n_dyn, step)
        ).clamp(min=0.0)
        model_counts = torch.expm1(model_log1p).clamp(min=0.0)
        g = self._fb_transform_gen

        if name == "thin":
            out = thin(real_counts, p=float(param), generator=g)
        elif name == "inject":
            out = inject(real_counts, q=float(param), generator=g)
        elif name == "magnitude_perturb":
            out = magnitude_perturb(real_counts, sigma=float(param), generator=g)
        elif name == "spatial_scramble":
            out = spatial_scramble(real_counts, permutation=self._scramble_perm)
        elif name == "occurrence_real_magnitude_model":
            out = splice_occurrence_magnitude(
                real_counts, model_counts, generator=g, on_empty_donor="zeros"
            )
        elif name == "occurrence_model_magnitude_real":
            out = splice_occurrence_magnitude(
                model_counts, real_counts, generator=g, on_empty_donor="zeros"
            )
        else:  # pragma: no cover - parse_feedback_transform already rejects unknown names
            err_msg = f"unhandled feedback transform {name!r}"
            logger.error(err_msg)
            raise ValueError(err_msg)

        return torch.cat([torch.log1p(out), t0_autoreg[:, n_dyn:]], dim=1)

    def _record_feedback_stats(
        self, field_log1p, *, origin: int, sample_idx: int, step: int, prev_active
    ):
        """Summarise the field fed at this step, PER TARGET; return its mask for the next call.

        Recorded for EVERY arm, not just the observer one: a `thin` arm whose active fraction did
        not fall, or a `shuffle_months` arm whose persistence did not drop, is a silent no-op that
        would otherwise be published as "this axis does not matter".

        **Per target, not pooled.** An earlier version divided a channel-0 neighbour count by an
        active count summed over batch *and* all three targets — off by 1/(B*C) on the very
        statistic that verifies `spatial_scramble` destroyed clustering — and pooled sb/ns/os into
        one active fraction, hiding a per-target collapse. Both are computed per (batch, channel)
        now.
        """
        counts = torch.expm1(field_log1p).clamp(min=0.0)
        active = counts > 0
        for b in range(active.shape[0]):
            for c in range(active.shape[1]):
                a = active[b, c]
                n_active = int(a.sum())
                af = a.float()
                pairs = float((af[:, :-1] * af[:, 1:]).sum() + (af[:-1, :] * af[1:, :]).sum())
                if prev_active is None:
                    persistence, prev_n = -1.0, 0
                else:
                    prev = prev_active[b, c]
                    prev_n = int(prev.sum())
                    persistence = (float((a & prev).sum()) / prev_n) if prev_n else -1.0
                self._append_diagnostic_stat(
                    self.feedback_field_stats,
                    {
                        "origin": origin,
                        "sample_idx": sample_idx,
                        "step": step,
                        "target_idx": c,
                        "n_cells": int(a.numel()),
                        "n_active": n_active,
                        "active_fraction": n_active / a.numel(),
                        # -1 = UNDEFINED (no active cells), matching `persistence` below rather
                        # than colliding with a real measurement. 0.0 would be indistinguishable
                        # from "the field was scattered", and averaging the column would then mix
                        # empty fields with scattered ones — biasing the clustering statistic
                        # downward exactly in the collapse regime this study is about.
                        "mean_magnitude_on_active": (
                            float(counts[b, c][a].mean()) if n_active else -1.0
                        ),
                        # P(on | on at the previous step). -1 = no previous step.
                        "persistence": persistence,
                        "neighbour_pairs_per_active": (pairs / n_active) if n_active else -1.0,
                    },
                    label="feedback_field_stats",
                )
        return active

    def _refuse_if_diagnostic_buffer_full(self, buffer: List[dict], *, label: str) -> bool:
        """True — and one refusal counted, and warned once — when a buffer is at its ceiling.

        Named for the side effect, not as a query: calling it IS refusing a record.

        See ``DIAGNOSTIC_STATS_MAX_RECORDS``. Ask BEFORE computing the record: the gate probe's
        record costs a randperm, a topk, a Bernoulli and (on sample 0) five 49x49 correlated
        draws, all of which were being spent on records that were then refused (#372 review).

        The refusal is counted rather than silent because a truncated buffer is a PREFIX of the
        run — early origins only — and averaging a column over it is a biased readout that looks
        exactly like a complete one. The count is for the DRIVER to act on: nothing in this class
        can know whether a partial record is acceptable to whoever asked for it.
        """
        if len(buffer) < DIAGNOSTIC_STATS_MAX_RECORDS:
            return False
        dropped = self.diagnostic_stats_dropped.get(label, 0) + 1
        self.diagnostic_stats_dropped[label] = dropped
        if dropped == 1:
            logger.warning(
                "%s reached its %d-record ceiling and is now DROPPING records. Anything read "
                "off it covers only the origins processed so far, so treat it as a prefix, "
                "not as the run. Lower n_posterior_samples or narrow the origin list to capture "
                "it whole (S8/#361).",
                label,
                DIAGNOSTIC_STATS_MAX_RECORDS,
            )
        return True

    def _append_diagnostic_stat(self, buffer: List[dict], record: dict, *, label: str) -> None:
        """Append to a diagnostic buffer, or refuse and count the refusal."""
        if not self._refuse_if_diagnostic_buffer_full(buffer, label=label):
            buffer.append(record)

    def _record_gate_structure(self, gate, *, origin: int, sample_idx: int, step: int):
        """Record, per (origin, sample, step, target), what a coherent sampler COULD do with this
        gate versus what the independent Bernoulli in ``compose_samples`` actually does."""
        # Slice to n_reg, mirroring _draw_month's defensive `prob[..., :n_reg]`. The cls head
        # is not guaranteed to carry exactly n_reg channels; an extra one would be written as
        # target_idx=3 and silently corrupt any per-target aggregate over the column.
        n_reg = len(self.config.get("regression_targets", []) or [])
        g = gate.detach().cpu()
        if n_reg:
            g = g[:, :n_reg]
        for b in range(g.shape[0]):
            for c in range(g.shape[1]):
                if self._refuse_if_diagnostic_buffer_full(
                    self.gate_structure_stats, label="gate_structure_stats"
                ):
                    continue  # refused BEFORE the draws it would have cost
                rec = gate_structure_stats(
                    g[b, c],
                    # NOT _fb_transform_gen. The probe has a stream of its own: it used to
                    # draw from the stream the feedback transforms consume, so an arm run with the
                    # probe on was not the same arm (S7/#360).
                    generator=self._fb_gate_probe_gen,
                    # The sweep is ~5 extra correlated draws per record; restricting it to the
                    # first posterior sample keeps the cost off every arm while still giving
                    # 13 origins x 35 steps of calibration data.
                    sweep_length_scales=(sample_idx == 0),
                )
                rec.update(origin=origin, sample_idx=sample_idx, step=step, target_idx=c)
                self.gate_structure_stats.append(rec)

    def _roll_anchor(self, anchor: torch.Tensor) -> torch.Tensor:
        """Spatially roll the clamp anchor — the EXP-3 dissociation arm.

        The clamp's benefit could come from the anchor's SCALE (holding the state's magnitudes
        steady) or from its MAP (which cells are hot). Rolling separates them: ``torch.roll`` is a
        permutation, so the returned anchor is byte-identical to the original as a multiset — same
        norm, same mean, same variance, same per-channel distribution, same internal spatial
        structure — and differs only in where that structure sits relative to the geography.

        Raises:
            ValueError: if the shift is a whole number of grid widths, which rolls the tensor back
                onto itself and would silently run the control arm under the treatment's label.
        """
        shift = self.freeze_anchor_roll
        h, w = anchor.shape[-2], anchor.shape[-1]
        if shift % h == 0 and shift % w == 0:
            err_msg = (
                f"freeze_anchor_roll={shift} is a whole number of grid periods for a {h}x{w} "
                f"field, so torch.roll returns the anchor unchanged — this would run the plain "
                f"clamp under a rolled arm's label. Choose a shift that is not a multiple of both."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        return torch.roll(anchor, shifts=(shift, shift), dims=(-2, -1))

    def _body_mean_field(self, params_zstack) -> np.ndarray:
        """Count-space ``E[Y|body]`` per target, one MC pass — ``[T, n_reg, H, W]``.

        Split out from the writer so the caller can average it across MC-dropout passes. That
        matters: the scorer ranks on the gate averaged over all D x K posterior columns, and a
        SINGLE pass reproduces its AP only to ~11% (measured, seed 42) because one dropout pass is
        a noisier ranker. Analysis read off a one-pass dump would therefore not be comparable to
        the headline scores.
        """
        fam = self._family
        npar = fam.n_params
        params = torch.as_tensor(np.asarray(params_zstack), dtype=torch.float32)
        n_reg = params.shape[1] // npar
        mean_fn = fam.mean
        mu = torch.stack(
            [
                mean_fn(params[:, j * npar : (j + 1) * npar].permute(0, 2, 3, 1))
                for j in range(n_reg)
            ],
            dim=1,
        )  # [T, n_reg, H, W] count-space E[Y|body], NOT composed with the gate
        return mu.detach().cpu().numpy().astype(np.float64)

    def _roll_driver(self, inp: torch.Tensor, state: torch.Tensor):
        """Roll exactly one of {input, hidden, cell} spatially — the Wave 2 attribution arm.

        Returns ``(input, state)`` with one of them displaced and the other untouched, so the
        comparison across arms varies only *which* driver was moved. The state's channel layout is
        ``hs_1..hs_4 | hl_1..hl_4`` (see ``blend_recurrent_state``), so the split is at the
        midpoint.

        Raises:
            ValueError: if the shift is a whole number of grid periods, which rolls the tensor back
                onto itself and would run the control under the treatment's label.
        """
        which, shift = self.per_step_roll
        h, w = inp.shape[-2], inp.shape[-1]
        if shift % h == 0 and shift % w == 0:
            err_msg = (
                f"per_step_roll shift {shift} is a whole number of grid periods for {h}x{w}, so "
                f"torch.roll returns the tensor unchanged."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if which == "input":
            return torch.roll(inp, shifts=(shift, shift), dims=(-2, -1)), state
        half = state.shape[1] // 2
        hid, cell = state[:, :half], state[:, half:]
        if which == "hidden":
            hid = torch.roll(hid, shifts=(shift, shift), dims=(-2, -1))
        else:
            cell = torch.roll(cell, shifts=(shift, shift), dims=(-2, -1))
        return inp, torch.cat([hid, cell], dim=1)

    def _dump_body_mean(
        self, mu_mean, gate_mean, origin: int, n_passes: int, n_trajectories_per_pass: int
    ) -> None:
        """Write the POSTERIOR-MEAN body and gate fields for one origin (diagnostic).

        The silence-vs-fade question -- does the free-running field lose CELLS or lose SIZE --
        needs
        the body mean **un-composed**, because every composed readout conflates the two. The cube
        cannot supply it: ``compose_samples`` applies a per-draw ``Bernoulli(gate)`` mask to family
        DRAWS, so ``cube / gate`` (the cube is in deaths) is unbiased for ``mu`` but its variance
        is inflated by ``1/gate`` -- unusable exactly in the collapsed-gate regime the question
        is about.

        Both fields are averaged over every trajectory of every pass. From month 2 on a
        trajectory has its own numbers, because they depend on what it fed back, so the mean over
        the trajectories of a run is an estimate of the forecast mean and not an exact value.
        No forward pass is added and no ``train()``-mode work is done -- these are tensors the
        forecast already computed.

        Note ``mean(gate) * mean(mu) != mean(gate * mu)``: these are the posterior means of the
        two factors, not the posterior mean of the composed forecast, which is not stored.

        ⚠️ **The two arrays do not share an axis order, and they do not have the same number of
        channels.** ``mu`` is target-SECOND ``[T, n_reg, H, W]`` (``_body_mean_field`` stacks on
        ``dim=1``); ``gate`` is target-LAST ``[T, H, W, n_cls]`` (the cube path transposes it that
        way and the dump stores it unchanged). Writing ``mu[:, j] * gate[:, j]`` therefore
        broadcasts a ``(H, W)`` field against an ``(W, n_cls)`` slice — an error on most grids,
        and a silently WRONG per-target field on any grid where ``W == n_cls``.

        The npz is self-describing so a consumer never has to know that from the source: it carries
        ``mu_layout``, ``gate_layout``, ``n_reg`` (mu's axis 1) and ``n_cls`` (gate's axis 3). The
        arrays are stored in their native layouts rather than reconciled, because dumps written
        before S8/#361 are on disk in these layouts and re-orienting here would make old and new
        files indistinguishable (S8/#361).
        """
        out_dir = Path(self.body_mean_dump_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        mu = np.asarray(mu_mean, dtype=np.float32)
        gate = np.asarray(gate_mean, dtype=np.float32)
        np.savez_compressed(
            out_dir / f"bodymean_origin{origin}.npz",
            mu=mu,
            gate=gate,
            origin=np.int64(origin),
            n_reg=np.int64(mu.shape[1]),
            n_cls=np.int64(gate.shape[3]),
            mu_layout="T,n_reg,H,W",
            gate_layout="T,H,W,n_cls",
            n_passes=np.int64(n_passes),
            n_trajectories_per_pass=np.int64(n_trajectories_per_pass),
        )

    def _emit_magnitude(self, reg: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        """The mean of the month's forecast in the model's input space (log1p of deaths).

        A point body: the network's output as it is. A distribution body: log1p of the
        distribution's mean with the gate applied (ADR-069).

        A forecast of a distribution body does not call this: it feeds back a draw and computes
        no mean. The one caller in the forecast is the diagnostic ``rollout_feedback='mean'``,
        which the config refuses for a distribution body because the forecast then blooms over
        the horizon (C-113; ADR-070). Training's mean feedback mirrors this function.
        """
        fam = getattr(self, "_family", None)
        if fam is not None:
            npar = fam.n_params
            n_reg = reg.shape[1] // npar
            mean_fn = fam.mean
            means = torch.stack(
                [
                    mean_fn(reg[:, j * npar : (j + 1) * npar].permute(0, 2, 3, 1))
                    for j in range(n_reg)
                ],
                dim=1,
            )  # [B, n_reg, H, W] count-space E[Y|body]
            # ADR-069 (#183): compose with the cls gate at emit time so the fed-back point forecast
            # is the composed arm. self_zeroed => passthrough.
            comp = self._composition
            if comp != "self_zeroed":
                means = compose_mean(
                    means, prob[:, :n_reg], comp, self.config.get("gate_threshold")
                )
            return torch.log1p(means)  # [B, n_reg, H, W]

        return reg  # standard: identity (reg is already the log1p-space point prediction)

    def _draw_month(
        self,
        reg: torch.Tensor,
        prob: torch.Tensor,
        generator: "torch.Generator",
        *,
        context: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One month of one trajectory of a distribution body: draw, apply the gate, check.

        Returns ``(delivered, fed_back)``. ``delivered`` is the month's value in deaths,
        ``[batch, target, row, column]`` float32 on the CPU: the body's draw with the gate applied
        as ``forecast_composition`` says (ADR-069). ``fed_back`` is ``log1p`` of that same tensor,
        on the model's device: the next month's input. One value, delivered and fed back; nothing
        is drawn a second time (views-hydranet#723).

        The draw is checked before anything is done with it. A value that is negative or not
        finite stops the run (#769), and so does a value above the size limit of ADR-082.

        ``self._family`` is the EMITTED family (ADR-073), so under ``emit_distribution`` both
        the delivered and the fed-back value follow what the model emits. Issue #433 asks
        whether that is the right choice for a body trained on another family.

        One diagnostic mode feeds back something else: with ``feedback_length_scale`` the gate
        of the FED-BACK value is drawn with a spatial correlation (same cell-wise probabilities,
        a Gaussian copula), from a stream of its own. The delivered value keeps the independent
        gate.
        """
        fam = self._family
        npar = fam.n_params
        n_reg = reg.shape[1] // npar
        reg_cpu = reg.detach().to("cpu")
        try:
            body = torch.stack(
                [
                    fam.sample(
                        reg_cpu[:, j * npar : (j + 1) * npar].permute(0, 2, 3, 1), 1, generator
                    ).squeeze(-1)
                    for j in range(n_reg)
                ],
                dim=1,
            )  # [B, n_reg, H, W] deaths, the body alone
        except RuntimeError:
            # The distribution refused its numbers and said why. It does not know where in the
            # forecast it was asked; this line does.
            logger.error(f"The draw above failed in: {context}.")
            raise
        own, other = body, None
        if self._composition != "self_zeroed":
            cube = body.permute(0, 2, 3, 1).unsqueeze(-1)  # [B,H,W,n_reg,1]
            gate = prob.detach().to("cpu")[:, :n_reg].permute(0, 2, 3, 1)  # [B,H,W,n_reg]
            own = (
                compose_samples(
                    cube, gate, self._composition, self.config.get("gate_threshold"), generator
                )
                .squeeze(-1)
                .permute(0, 3, 1, 2)
            )
            if self._feedback_length_scale is not None:
                mask = correlated_bernoulli(
                    gate.permute(0, 3, 1, 2),  # [B,n_reg,H,W] for the (H,W) tail
                    length_scale=self._feedback_length_scale,
                    generator=self._fb_correlated_gen,
                )
                other = body * mask
        # The cube's number type, taken once: this tensor is what is delivered and what is fed
        # back (#730: a drawn 25 is delivered as 25).
        delivered = own.to(torch.float32)
        fed_back = log1p_of_fed_back_draws(delivered, context=context)
        refuse_draw_beyond(
            delivered,
            largest_allowed=self._largest_allowed,
            targets=self.config["regression_targets"],
            context=context,
        )
        if other is not None:
            other = other.to(torch.float32)
            fed_back = log1p_of_fed_back_draws(other, context=context + ", correlated gate")
            refuse_draw_beyond(
                other,
                largest_allowed=self._largest_allowed,
                targets=self.config["regression_targets"],
                context=context + ", correlated gate",
            )
        return delivered, fed_back.to(reg.device)

    def _finalize_ar_forensic(
        self,
        truth_accumulator: list,
        pred_accumulator: list,
        stage_label: str,
        time_indices: Optional[List[float]],
    ) -> None:
        """Render the Stage-5 autoregressive forensic from the rollout accumulators.

        Called once per run, for the first trajectory of the first pass (and only when the
        visualizer is active). The accumulators hold, per target, log1p of the trajectory's
        values against the truth.
        """
        if not truth_accumulator:
            logger.warning(f"🧬 Stage 5: no forensic-biopsy data in {stage_label}")
            return
        logger.info(
            f"Stage 5: Finalizing Autoregressive Forensic for {stage_label} "
            f"({len(truth_accumulator)} steps captured)"
        )
        # Ensure we have exactly 6 frames (padding if the model exploded early).
        while len(truth_accumulator) < 6:
            truth_accumulator.append(np.zeros_like(truth_accumulator[0]))
            pred_accumulator.append(np.zeros_like(pred_accumulator[0]))
        self.viz.biopsy_autoregressive(
            truth_accumulator,
            pred_accumulator,
            stage_label,
            channel_names=self.config["regression_targets"],
            time_indices=time_indices if time_indices else [],
        )

    def _prepare_feedback_arm(self, full_tensor: torch.Tensor, origin: int, time_steps: int):
        """Diagnostic feedback arm: build what is fixed for the whole arm, and refuse an arm that
        cannot run. Called once per pass, before any month is read.

        The permutation and the month order are seeded from ``torch_seed`` ALONE (not the origin,
        the pass or the trajectory) because "which permutation" and "which month order" are
        properties of the experimental ARM, not of a draw: every trajectory must see the same
        scrambling or the arm is not one intervention.
        """
        H, W = full_tensor.shape[-2:]
        arm_gen = stream(
            self._seed, origin=0, pass_index=0, trajectory=0, month=0, purpose="feedback_arm"
        )
        self._scramble_perm = torch.randperm(H * W, generator=arm_gen)
        name, param = self._feedback_arm
        # Only `shuffle_months` reads `_month_shuffle`; it used to be built for EVERY arm, which
        # made a short rollout fatal to arms that never touch it — no derangement of a single
        # element exists, so the loop below exhausted and raised for `identity`, `thin`,
        # `use_real` and the rest alike (S8/#361). Drawn AFTER `_scramble_perm`.
        self._month_shuffle = {}
        steps = list(range(origin + 1, origin + time_steps))
        if name == "shuffle_months":
            # Fail loud rather than run as the control. At time_steps == 2 there is one step to
            # permute and no derangement of one element; at time_steps == 1 there are none, and
            # `_month_shuffle == {}` makes `.get(step, step)` feed the TRUE month at every step
            # — a treatment arm silently delivering the control (C-331).
            if len(steps) < 2:
                err_msg = (
                    f"shuffle_months needs at least two steps to permute, so time_steps must "
                    f"be >= 3; got time_steps={time_steps} (steps to shuffle: {steps}). With "
                    "fewer, no derangement exists and the arm would feed the true month at "
                    "every step — the control, wearing the treatment's name (C-331)."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)
            # A plain randperm leaves fixed points (~1 expected over 35 steps): those steps
            # would feed the TRUE month while being scored as "persistence destroyed" — a
            # silent control inside the treatment arm. Resample until deranged.
            for _ in range(1000):
                order = torch.randperm(len(steps), generator=arm_gen).tolist()
                if all(i != j for i, j in enumerate(order)):
                    break
            else:  # pragma: no cover - P(no derangement in 1000 draws) < 1e-400 for len >= 2
                err_msg = "could not draw a derangement for shuffle_months"
                logger.error(err_msg)
                raise RuntimeError(err_msg)
            self._month_shuffle = dict(zip(steps, [steps[i] for i in order]))
        # Pre-flight the month range this arm will need. The per-step check would otherwise
        # fire ~30 autoregressive steps into the first origin, wasting GPU on an arm that was
        # mis-specified before it started.
        if name in (
            "use_real",
            "wrong_month",
            "shuffle_months",
            "hold_last_real",
        ) or name not in ("identity",):
            offset = int(param) if name == "wrong_month" else 0
            needed = [s + offset for s in steps] + [origin + offset]
            oob = [m for m in needed if not 0 <= m < full_tensor.shape[1]]
            if oob:
                err_msg = (
                    f"feedback arm {self.feedback_transform!r} needs month indices "
                    f"{min(needed)}..{max(needed)}, outside the loaded window "
                    f"[0, {full_tensor.shape[1] - 1}] (e.g. {oob[:3]}). Refusing to start."
                )
                logger.error(err_msg)
                raise ValueError(err_msg)

    def _run_pass(
        self,
        full_tensor: torch.Tensor,
        origin: int,
        pass_idx: int,
        feature_names: List[str],
        values: np.ndarray,
        gate: np.ndarray,
        *,
        pbar: Optional[tqdm] = None,
        stage_label: str = "Stage 5",
        time_indices: Optional[List[float]] = None,
        body_mean: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        """One pass of a forecast: one dropout mask, the history read once, then every
        trajectory of the pass, one after the other.

        A trajectory is one value per month, each month forecast from the value of the month
        before. For a distribution body that value is a draw (``_draw_month``): it is checked,
        written to ``values`` in deaths and fed back as ``log1p`` of itself. Nothing is drawn a
        second time (views-hydranet#723). A pass gives ``n_head_samples`` such trajectories,
        each starting from a copy of the state the history left behind, so all of them share the
        pass's dropout mask and its reading of the history. A point body has no distribution:
        one trajectory, whose value is the network's output, fed back as it is.

        The trajectories run one after the other and not as a batch. Measured for the design
        (story #786): a batch costs as much time per trajectory and one GiB of GPU memory each.

        Args:
            full_tensor: the input ``[1, months, channels, H, W]``.
            origin: index of the last month of history. Part of every random stream's name.
            pass_idx: which pass (which dropout mask).
            feature_names: the names of the channels of ``full_tensor``.
            values: where the delivered values go, ``[month, H, W, target, trajectory]``. Its
                first axis is the number of months that are forecast.
            gate: where the gate's probabilities go, ``[month, H, W, gate, trajectory]``. Each
                trajectory has its own from month 2 on.
            body_mean: only for the body-mean dump (EXPERIMENTAL, #690): two arrays to which the
                distribution's mean ``[month, target, H, W]`` and the gate
                ``[month, H, W, gate]`` of every trajectory are added.
        """
        if full_tensor.shape[0] != 1:
            err_msg = (
                f"A forecast pass takes one series, got a batch of {full_tensor.shape[0]} "
                f"(input shape {tuple(full_tensor.shape)})."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        # ADR-057: one dropout mask per pass, held over the history and every trajectory of the
        # pass, drawn from a stream of its own (#728). A model without locked dropout skips this.
        if hasattr(self.model, "reset_locked_dropout"):
            self.model.reset_locked_dropout(
                stream(
                    self._seed,
                    origin=origin,
                    pass_index=pass_idx,
                    trajectory=0,
                    month=0,
                    purpose="dropout",
                )
            )

        H, W = full_tensor.shape[-2:]

        # ADR 046: Identify input features by name
        input_features = self.config.get("features", [])
        feat_indices = [feature_names.index(f) for f in input_features]
        # ADR-060: static (input-only) channels — appended after the dynamic features in the
        # model input [dynamic ⧺ static], re-attached unchanged to the AR feedback (I3).
        static_indices = [feature_names.index(s) for s in self.config.get("static_channels", [])]
        model_in_indices = feat_indices + static_indices
        reg_indices = [feature_names.index(t) for t in self.config.get("regression_targets", [])]

        # The number of months is the length of the array this pass fills, and nothing else: a
        # second number read from the config could disagree with it, and months would then be
        # left unwritten without an error.
        time_steps = values.shape[0]
        trajectories = self._trajectories_per_pass
        if values.shape[-1] != trajectories or gate.shape[-1] != trajectories:
            err_msg = (
                f"This pass gives {trajectories} trajectories, but the arrays it was handed "
                f"have room for {values.shape[-1]} values and {gate.shape[-1]} gates per cell."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        if self._feedback_arm:
            self._prepare_feedback_arm(full_tensor, origin, time_steps)

        # 1. THE HISTORY (ADR 015): months 0 .. origin - 1 only update the state.
        state = (
            self.model.init_hTtime(hidden_channels=self.model.base, H=H, W=W)
            .float()
            .to(self.device)
        )
        for t in range(origin):
            state = self.model(full_tensor[:, t, model_in_indices, :, :], state).h_next
            if pbar:
                pbar.update(1)

        # 2. THE ORIGIN MONTH gives the numbers of forecast month 1, the same for every
        # trajectory of the pass.
        output = self.model(full_tensor[:, origin, model_in_indices, :, :], state)
        first_reg, first_prob, state = output.reg, torch.sigmoid(output.cls), output.h_next
        # Diagnostic state freeze: the state at the END of the origin month — everything digested
        # from REAL observations. Held for the later months only, so month 1 is untouched by
        # construction and must come out byte-identical across every mode.
        state_anchor = None
        if self.freeze_recurrent:
            state_anchor = state.clone()  # the last state built from real observations
            if self.freeze_anchor_roll is not None:
                state_anchor = self._roll_anchor(state_anchor)

        truth_accumulator: list = []
        pred_accumulator: list = []
        watch = pass_idx == 0 and self.viz.active

        # 3. THE TRAJECTORIES.
        for k in range(trajectories):
            reg, prob = first_reg, first_prob
            h_tt = state.clone() if trajectories > 1 else state
            column = pass_idx * trajectories + k  # this trajectory's column in the run's cube
            names = dict(origin=origin, pass_index=pass_idx, trajectory=k)
            # Diagnostic streams, one per trajectory and purpose. None of them shares with the
            # stream of the draws: an intervention drawn from the stream it perturbs correlates
            # with what it measures (the C-113 generator coupling), and an observer that draws
            # from its subject's stream is not an observer (S7/#360).
            if self._feedback_length_scale is not None:
                self._fb_correlated_gen = stream(
                    self._seed, month=0, purpose="correlated_gate", **names
                )
            if self._record_gate_probe:
                self._fb_gate_probe_gen = stream(
                    self._seed, month=0, purpose="gate_probe", **names
                )
            if self._feedback_arm:
                self._fb_transform_gen = stream(
                    self._seed, month=0, purpose="feedback_transform", **names
                )
            fb_prev_active = None

            for month in range(1, time_steps + 1):
                where = (
                    f"forecast, origin {origin}, pass {pass_idx}, trajectory {k}, month {month}"
                )
                # The gate's probability is used (a draw is kept or dropped by it) and delivered.
                # One that is not a probability would drop a cell without a word under
                # 'threshold_gate' (NaN >= threshold is False), so it stops the run here.
                not_a_probability = ~((prob >= 0) & (prob <= 1))
                if bool(not_a_probability.any()):
                    _, channel, row, col = not_a_probability.nonzero()[0].tolist()
                    err_msg = (
                        f"{where}: the gate's probability is not a number from 0 to 1 in "
                        f"{int(not_a_probability.sum())} of {not_a_probability.numel()} cells. "
                        f"First one: {prob[0, channel, row, col].item()!r} at gate channel "
                        f"{channel}, row {row}, column {col} of the grid. Nothing is bounded or "
                        "replaced."
                    )
                    logger.error(err_msg)
                    raise RuntimeError(err_msg)
                if self._family is not None:
                    delivered, fed_back = self._draw_month(
                        reg,
                        prob,
                        stream(self._seed, month=month, purpose="draw", **names),
                        context=where,
                    )
                    if self.rollout_feedback == "mean":
                        # Diagnostic, refused by the config for a distribution body: the mean
                        # is fed back and the forecast blooms (C-113; ADR-070).
                        fed_back = self._emit_magnitude(reg, prob)
                        if not bool(torch.isfinite(fed_back).all()):
                            err_msg = (
                                f"{where}: the mean that the diagnostic rollout_feedback='mean' "
                                "feeds back is not finite. Nothing is bounded or replaced."
                            )
                            logger.error(err_msg)
                            raise RuntimeError(err_msg)
                    if body_mean is not None:
                        body_mean[0][month - 1] += self._body_mean_field(reg.detach().cpu())[0]
                        body_mean[1][month - 1] += (
                            prob[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.float64)
                        )
                else:
                    # A point body: the network's output is the value, in the model's own space.
                    # It is checked before it is fed back, as a draw is.
                    if not bool(torch.isfinite(reg).all()):
                        err_msg = (
                            f"Model produced non-finite predictions during pass {pass_idx} "
                            f"({where}). Aborting inference (ADR-003: Fail Loud)."
                        )
                        logger.error(err_msg)
                        raise RuntimeError(err_msg)
                    delivered = fed_back = reg
                    # C-20: these two lines only report. Nothing stops the forecast here; a
                    # forecast is refused after the inversion to counts if a value is not finite
                    # (InferenceOrchestrator._run_inference_pipeline, #707).
                    max_pred = reg.abs().max().item() if month > 1 else 0.0
                    if max_pred > 500.0:
                        logger.error(
                            f"Autoregressive drift SEVERE: month {month}, max |pred| = "
                            f"{max_pred:.1f}. Predictions are almost certainly diverging. The "
                            "forecast is refused after the inversion to counts if a value is not "
                            "finite."
                        )
                    elif max_pred > 100.0:
                        logger.warning(
                            f"Autoregressive drift: month {month}, max |pred| = {max_pred:.1f}. "
                            "Predictions may be diverging."
                        )
                values[month - 1, :, :, :, k] = (
                    delivered[0].permute(1, 2, 0).detach().cpu().numpy()
                )
                gate[month - 1, :, :, :, k] = prob[0].permute(1, 2, 0).detach().cpu().numpy()

                if watch and k == 0 and len(truth_accumulator) < 6:
                    if month == 1:  # the origin month itself opens the picture
                        y_seed = (
                            full_tensor[0, origin, reg_indices, :, :]
                            .permute(1, 2, 0)
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        truth_accumulator.append(y_seed)
                        pred_accumulator.append(y_seed)
                    try:
                        y_truth = (
                            full_tensor[0, origin + month, reg_indices, :, :]
                            .permute(1, 2, 0)
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        truth_accumulator.append(y_truth)
                    except IndexError:
                        truth_accumulator.append(np.zeros_like(truth_accumulator[0]))
                    # The picture is in log1p of deaths for every body.
                    shown = torch.log1p(delivered) if self._family is not None else reg
                    pred_accumulator.append(shown[0].permute(1, 2, 0).detach().cpu().numpy())

                if pbar:
                    pbar.update(1)
                if month == time_steps:
                    break  # the last month is delivered and never fed back

                # THE NEXT MONTH'S INPUT: the value just stored.
                t = origin + month  # the month index of the input that is being replaced
                t0_autoreg = fed_back.detach()
                # ADR-060 I3: re-attach the geometry-constant static channels to the feedback,
                # matching the [dynamic ⧺ static] model-input order. Empty => unchanged.
                if static_indices:
                    t0_autoreg = torch.cat(
                        [t0_autoreg, full_tensor[:, origin, static_indices, :, :]], dim=1
                    )
                # Diagnostic feedback transform (#258/#262). Applied AFTER the feedback is built,
                # and it replaces only the dynamic prefix — statics stay exactly as attached.
                if self._feedback_arm:
                    t0_autoreg = self._apply_feedback_transform(
                        t0_autoreg, full_tensor, model_in_indices, len(static_indices), t, origin
                    )
                    fb_prev_active = self._record_feedback_stats(
                        t0_autoreg[:, : t0_autoreg.shape[1] - len(static_indices)],
                        origin=origin,
                        sample_idx=column,
                        step=month,
                        prev_active=fb_prev_active,
                    )
                # freeze_h retired (2026-06-05): production always evolves the full ConvLSTM
                # state. `freeze_recurrent` below does NOT reinstate it: it is an explicit
                # diagnostic argument with no config key, default None (C-222, #258/#262).
                if self.per_step_roll is not None:
                    t0_autoreg, h_tt = self._roll_driver(t0_autoreg, h_tt)
                output = self.model(t0_autoreg, h_tt)
                reg, h_tt = output.reg, output.h_next
                if self.freeze_recurrent:
                    h_tt = blend_recurrent_state(
                        h_tt, state_anchor, self.freeze_recurrent, self.freeze_recurrent_weight
                    )
                prob = torch.sigmoid(output.cls)
                if self._record_gate_probe:
                    self._record_gate_structure(prob, origin=origin, sample_idx=column, step=month)

        if watch:
            self._finalize_ar_forensic(
                truth_accumulator, pred_accumulator, stage_label, time_indices
            )

    def predict(
        self,
        full_tensor: torch.Tensor,
        origin: int,
        sample_idx: int,
        feature_names: List[str],
        pbar: Optional[tqdm] = None,
        stage_label: str = "Stage 5",
        time_indices: Optional[List[float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """One pass of a POINT body: its one trajectory and the gate's probabilities.

        Args:
            full_tensor: Input tensor (1, time, channels, H, W).
            origin: index of the last month of history.
            sample_idx: which pass (which dropout mask).
            feature_names: Names of channels in full_tensor.
            pbar: Optional progress bar to update.
            stage_label: Label for visual diagnostics.

        Returns:
            ``(values, gate)``, each ``[month, channel, H, W]``; the values are in the model's
            own space.

        Raises:
            ValueError: the body is a distribution. One pass of it gives ``n_head_samples``
                trajectories in deaths; ``generate_posterior_samples`` returns them.
        """
        if self._family is not None:
            err_msg = (
                f"predict() is for a point body. This model draws from "
                f"{self._emit_distribution!r}: one pass gives {self._trajectories_per_pass} "
                "trajectories in deaths. Call generate_posterior_samples."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
        H, W = full_tensor.shape[-2:]
        time_steps = len(self.config["steps"])  # as generate_posterior_samples reads it
        values = np.zeros(
            (time_steps, H, W, len(self.config["regression_targets"]), 1), dtype=np.float32
        )
        gate = np.zeros(
            (time_steps, H, W, len(self.config["classification_targets"]), 1), dtype=np.float32
        )
        self._run_pass(
            full_tensor,
            origin,
            sample_idx,
            feature_names,
            values,
            gate,
            pbar=pbar,
            stage_label=stage_label,
            time_indices=time_indices,
        )
        return values[..., 0].transpose(0, 3, 1, 2), gate[..., 0].transpose(0, 3, 1, 2)

    def generate_posterior_samples(
        self,
        handler: "VolumeHandler",
        origin: Optional[int] = None,
        window_info: str = "",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        The forecast from one origin: every trajectory of every pass.

        The number of trajectories is ``n_posterior_samples`` (passes, one dropout mask each)
        times ``n_head_samples`` (trajectories per pass). Both are config settings and nothing
        here fixes either. A point body gives one trajectory per pass.

        Args:
            handler: VolumeHandler carrier [Months, H, W, Channels].
            origin: index of the last month of history; all of the history if None.
            window_info: Text for progress reporting.

        Returns:
            ``(values, gate)``: ``[month, H, W, target, trajectory]`` and
            ``[month, H, W, gate, trajectory]``, float32. For a distribution body the values are
            deaths: each column is one trajectory, the very values that were fed back
            (views-hydranet#723). For a point body they are in the model's own space.
        """

        # 1. Model Entry Gate: Standardized PyTorch Layout
        # We strip identity channels here for the model input
        # HARDENING: Move to GPU ONCE before the loop
        full_tensor = handler.to_pytorch(self.device, include_identities=False).to(self.device)
        _, seq_len, _, H, W = full_tensor.shape

        # ADR 046: Map channel names for consistent indexing in the pass
        feature_names = [n for n in handler.channel_map if n in handler.feature_cols]

        # 2. Extract Time Indices for Forensic Biopsy (Stage 5)
        # month_id is in the channel_map.
        time_indices = None
        if self.viz.active:
            try:
                t_idx = handler.channel_map.index(handler.time_col)
                # handler.data is [T, H, W, C]
                time_indices = handler.data[:, 0, 0, t_idx].tolist()
            except Exception:
                logger.error(
                    "HydraNetInference: Failed to extract time indices "
                    "for diagnostic biopsy — skipping.",
                    exc_info=True,
                )

        # Resolve Origin
        if origin is None:
            # Default to using all available history
            origin = seq_len - 1

        time_steps = len(self.config["steps"])
        n_reg = len(self.config["regression_targets"])
        n_cls = len(self.config["classification_targets"])

        # ADR-067: the width of the cube is S = D x K. D = n_posterior_samples (passes, one
        # dropout mask each); K = trajectories per pass (n_head_samples; 1 for a point body).
        posterior_D = self.config["n_posterior_samples"]
        posterior_K = self._trajectories_per_pass
        posterior_S = posterior_D * posterior_K

        # RAM preflight: reject an oversize D×K cube BEFORE allocation (auto RAM guard + optional
        # max_posterior_cube_gb cap) — the 37GB-cache-scar class must fail loud, not OOM-kill.
        mag_shape = (time_steps, H, W, n_reg, posterior_S)
        prob_shape = (time_steps, H, W, n_cls, posterior_S)
        assert_cube_fits(
            mag_shape,
            prob_shape,
            dtype=np.float32,
            budget_gb=self.config.get("max_posterior_cube_gb"),
        )

        # Pre-allocate memory
        posterior_magnitudes_zstack = np.zeros(mag_shape, dtype=np.float32)
        posterior_probabilities_zstack = np.zeros(prob_shape, dtype=np.float32)

        # The body-mean dump (EXPERIMENTAL, #690) reads each trajectory's numbers as they are
        # made and writes a file after the last pass. It changes nothing that is drawn.
        body_mean = None
        if self.body_mean_dump_dir is not None:
            body_mean = (
                np.zeros((time_steps, n_reg, H, W), dtype=np.float64),
                np.zeros((time_steps, H, W, n_cls), dtype=np.float64),
            )

        # One step per month of history, and one per month of every trajectory.
        steps_per_pass = origin + posterior_K * time_steps
        desc_prefix = f"[{window_info}] " if window_info else ""

        with tqdm(
            total=posterior_D * steps_per_pass,
            desc=f"{desc_prefix}🎲 Drawing Posterior Samples",
            unit="step",
            leave=False,  # Don't clutter the terminal, the manager has the main bar
        ) as pbar:
            # HARDENING: Explicitly wrap the whole loop in no_grad
            with torch.no_grad():
                for d in range(posterior_D):
                    cols = slice(d * posterior_K, (d + 1) * posterior_K)
                    # Basic slices are views: the pass writes straight into the run's cube.
                    self._run_pass(
                        full_tensor,
                        origin,
                        d,
                        feature_names,
                        posterior_magnitudes_zstack[:, :, :, :, cols],
                        posterior_probabilities_zstack[:, :, :, :, cols],
                        pbar=pbar,
                        stage_label=window_info,
                        time_indices=time_indices,
                        body_mean=body_mean,
                    )
                if body_mean is not None:
                    self._dump_body_mean(
                        body_mean[0] / posterior_S,
                        body_mean[1] / posterior_S,
                        origin,
                        posterior_D,
                        posterior_K,
                    )
                    del body_mean

            # Explicit release of the input tensor before returning.
            # del + gc.collect() ensures the PyTorch allocator pool receives the
            # memory BEFORE the next origin allocates its own full_tensor.
            del full_tensor
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            else:
                gc.collect()  # on CPU, prompt PyTorch allocator to coalesce its pool

        return posterior_magnitudes_zstack, posterior_probabilities_zstack
