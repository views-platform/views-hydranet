"""
Model Artifact Wiring: Framework-layer entry point for training.

This module handles framework concerns (ModelPathManager, artifact I/O,
file system operations). Pure training logic lives in training_engine.py.

Backward-compatible re-exports: make, train, training_loop, _SequenceIndices,
_process_sequence are available from this module for existing callers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from views_pipeline_core.managers.model import ModelPathManager

from views_hydranet.train.training_engine import (  # noqa: F401 — backward compat re-exports
    _process_sequence,
    _SequenceIndices,
    make,
    train,
    training_loop,
)
from views_hydranet.utils.listwise_level_loss import ListwiseLevelLoss
from views_hydranet.utils.utils import LOSS_REG_REGISTRY
from views_hydranet.utils.volume_handler import VolumeHandler

logger = logging.getLogger(__name__)


def package_version() -> str:
    """The version of the views-hydranet code that is running, for a saved model's record (#595).

    The installed distribution's version is the answer only when the running code IS the
    installed copy. Run from a checkout (``PYTHONPATH``, an editable install), the installed
    metadata can be any older version, so the record says that instead of naming a version that
    did not train the model. It never raises: it is called after a finished training run.
    """
    import views_hydranet

    running_from = Path(views_hydranet.__file__).resolve().parent
    try:
        installed = distribution("views-hydranet")
    except PackageNotFoundError:
        return "source tree, not an installed package (no installed distribution)"
    if Path(str(installed.locate_file("views_hydranet"))).resolve() == running_from:
        return installed.version
    return f"source tree, not the installed package (installed: {installed.version})"


def train_model_artifact(
    model_path: ModelPathManager,
    config: dict,
    device: torch.device,
    handler: VolumeHandler,
    run_timestamp: str | None = None,
    save_artifact: bool = True,
) -> tuple[nn.Module, dict]:
    """Creates, trains, and saves a model artifact."""

    # Create the model, criterion, optimizer and scheduler
    model, criterion, optimizer, scheduler = make(config, device)

    # Train the model
    summary = training_loop(
        config,
        model,
        criterion,
        optimizer,
        scheduler,
        handler,
        device,
        run_timestamp=run_timestamp,
    )
    logger.info("Done training")

    if save_artifact:
        # just in case the artifacts folder does not exist
        os.makedirs(model_path.artifacts, exist_ok=True)

        # Define the path for the artifacts with a timestamp and a run type
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = f"{config['run_type']}_model_{timestamp}.pt"
        artifact_path = Path(model_path.artifacts / model_filename)
        torch.save(model.state_dict(), artifact_path)

        arch_keys = [
            "model",
            "input_channels",
            "total_hidden_channels",
            "output_channels",
            "dropout_rate",
        ]
        missing = [k for k in arch_keys if k not in config]
        if missing:
            raise ValueError(f"Config sidecar requires keys {arch_keys}, missing: {missing}")
        config_snapshot = {k: config[k] for k in arch_keys}
        # ADR-061 / C-159: persist the static channels — choose_model sizes the top-skip decoder
        # convs by len(static_channels); omitting it rebuilds at n_static=0 → state_dict width
        # mismatch on reload of a coord-trained model. No statics ⇒ [] ⇒ reload byte-identical.
        config_snapshot["static_channels"] = config.get("static_channels", [])
        # C-228: persist the top-skip flag too — choose_model sizes the dec_conv1 heads by
        # static_top_skip (base*2 when False vs base*2+n_static when True); omitting it reloads at
        # the default True → state_dict width mismatch on an encoder-only-trained model.
        config_snapshot["static_top_skip"] = config.get("static_top_skip", True)
        # S5 / Epic #193 (C-112): persist the training seed(s) so the artifact is SELF-IDENTIFYING
        # — closes the seed-murk that confounded EXP-4 (a cross-model rollout A/B couldn't tell
        # which seed produced which artifact). Provenance only; reload does not consume these.
        config_snapshot["torch_seed"] = config.get("torch_seed")
        config_snapshot["np_seed"] = config.get("np_seed")
        # #695: the first and last month the model was trained on. `training_loop` measured them
        # on the data and put them on the model; they are NOT taken from the config, which says
        # what should have been trained on. Evaluation and forecasting refuse a model without
        # them. None only after a `bn_recal_from` pass, which trains nothing.
        train_months = getattr(model, "train_months", None)
        config_snapshot["train_months"] = None if train_months is None else list(train_months)
        # #595: the version of this package that trained and saved the model.
        config_snapshot["package_version"] = package_version()
        # ADR-081 (#633): persist the body; reload builds the head from it. A record written before
        # #633 states the three old settings instead and is read by `model_artifact_fetcher`.
        from views_hydranet.body.vocabulary import body_name

        named = body_name(config)
        config_snapshot["body"] = named.value
        criterion_reg = criterion[0]
        if not named.has_distribution:
            # ADR-079 / #620: every parameter the point body's loss requires, from the registry,
            # so that two models trained with different values of one do not write the same
            # sidecar. Provenance only; reload does not consume these keys.
            for _param in LOSS_REG_REGISTRY[named.loss_name]["params"]:
                config_snapshot[_param] = config.get(_param)
            if isinstance(criterion_reg, ListwiseLevelLoss):
                # Read off the criterion, not the config: the ranking loss's own function has a
                # default, and the sidecar must say what was used, not what was written.
                config_snapshot["loss_reg_listwise_transform"] = criterion_reg.transform
                # How each rating level is weighted (2026-12-03): two ranking bodies differ only in
                # this, so the sidecar must say which one trained.
                config_snapshot["loss_reg_listwise_gain"] = criterion_reg.gain
        else:
            # C-206: K (n_head_samples) changes the sampled D×K cube at inference (A-S8), so it
            # must ride in the manifest — else two runs with different K share a snapshot and
            # silently defeat reproducibility.
            config_snapshot["n_head_samples"] = config.get("n_head_samples", 1)
        # #863: what the 15 normalisation layers are; `choose_model` rebuilds them from this. A
        # record without the key was written before the setting existed and means 'batch'.
        config_snapshot["normalisation"] = config.get("normalisation", "batch")
        # 'fixed' only: the windows and passes its numbers were measured on, and per layer the
        # smallest and largest spread and the channels at the floor. Provenance only; reload
        # does not consume it (the numbers themselves are in the weights file).
        if summary.get("normalisation_measurement") is not None:
            config_snapshot["normalisation_measurement"] = summary["normalisation_measurement"]
        # #817: whether the BatchNorm statistics saved in the model were recalibrated after
        # training (`status` done, off, failed, or not applicable for a network without batch
        # normalisation, #863). The loader refuses a model whose recalibration failed.
        if summary.get("bn_recalibration") is not None:
            config_snapshot["bn_recalibration"] = summary["bn_recalibration"]
        artifact_path.with_suffix(".pt.config.json").write_text(
            json.dumps(config_snapshot, indent=2)
        )

        if artifact_path.exists():
            sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            artifact_path.with_suffix(".pt.sha256").write_text(sha256)
            logger.info(f"Model saved as: {artifact_path} (sha256: {sha256[:16]}…)")

    else:
        logger.info("Skipping artifact save (sweep/dry-run active).")

    # #817 (C-378): a failed BatchNorm recalibration stops the run, after the weights and the
    # record are saved, so a finished training run is not lost and cannot be used unnoticed.
    recal = summary.get("bn_recalibration") or {}
    if recal.get("status") == "failed":
        where = f" The weights are saved as {artifact_path.name}." if save_artifact else ""
        err_msg = (
            "The BatchNorm recalibration after training failed: "
            f"{recal.get('error')}.{where} Its record says so, and the loader refuses it. "
            "Nothing was bounded or replaced (#817)."
        )
        logger.error(err_msg)
        raise RuntimeError(err_msg)

    return model, summary
