"Shared Utilities for the HydraNet Pipeline."

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from views_hydranet.architectures.registry import get_architecture
from views_hydranet.utils.focal_loss import FocalLoss
from views_hydranet.utils.listwise_level_loss import ListwiseLevelLoss
from views_hydranet.utils.mtloss import MultiTaskLoss
from views_hydranet.utils.warmup_decay_lr_scheduler import WarmupDecayLearningRateScheduler
from views_hydranet.utils.weighted_bce_loss import WeightedBCEWithLogitsLoss

logger = logging.getLogger(__name__)


def choose_model(config: dict, device: torch.device) -> nn.Module:
    """Factory for model instantiation."""
    # ADR-061 top-skip / C-228 encoder-only / Exp B emit activation are all
    # passed to EVERY architecture, so the registry stays a name lookup rather than a per-model
    # argument table. get_architecture raises on an unknown name, naming what is registered.
    model_cls = get_architecture(config["model"])
    # Every model build passes here: training, and the reload of a saved model from its sidecar.
    # A body the package does not know stops here; otherwise the head would fall back to one
    # channel and a saved model would fail obscurely or forecast wrong numbers (issue #628).
    from views_hydranet.body.vocabulary import body_name

    named = body_name(config)
    distribution = named.distribution
    # #863: a config or a saved record from before the setting existed states none, and means
    # batch normalisation.
    normalisation = config.get("normalisation", "batch")
    model = model_cls(
        config["input_channels"],
        config["total_hidden_channels"],
        config["output_channels"],
        config["dropout_rate"],
        output_distribution=distribution,
        n_static_channels=len(config.get("static_channels", [])),  # ADR-061 top-skip
        static_top_skip=config.get("static_top_skip", True),  # C-228: False=encoder-only
        # The body names the activation of a point head: softplus (ADR-079 Rule 1, #632), or
        # none at all for 'mse_identity_point' (#863). None for a distribution, which brings its
        # own. A saved ReLU model is refused before this, by the reload.
        reg_activation=named.activation,
        normalisation=normalisation,
    ).to(device)
    if normalisation != "batch":
        # An architecture that adds batch normalisation layers of its own (DualStream) would
        # still normalise those with the window's own statistics, under a setting that says no
        # layer does.
        left = [
            name
            for name, module in model.named_modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
        ]
        if left:
            err_msg = (
                f"normalisation={normalisation!r} with model={config['model']!r}: the layers "
                f"{left} are still batch normalisation. Only the 15 layers of the base network "
                "are replaced (#863)."
            )
            logger.error(err_msg)
            raise ValueError(err_msg)
    return model


# Loss registries: add new losses here, not in choose_loss().
# "params" lists are declared for future ReproducibilityGate genome audit (C-43).
LOSS_REG_REGISTRY: dict[str, Any] = {
    "mse": {
        "cls": nn.MSELoss,
        "params": [],
        "factory": lambda config, device: nn.MSELoss().to(device),
    },
    # Ranking body (#578, 2026-11-10_ranking_head_dossier 04 phase 1): the FIRST listwise entry
    # here — its value depends on the relative order of the 1,024-cell patch-month, not on any
    # cell alone. Level-indexed (Zhu & Klabjan 2020 Eq. 2) on dyadic rating levels
    # r = ceil(log2(1+y)); `loss_reg_y_max` declares the level set a priori (C-423).
    # ⛔ Nothing has been trained with it. Reachable only through body='listwise_softplus_point'.
    "listwise_level": {
        "cls": ListwiseLevelLoss,
        # Required parameters only. `loss_reg_listwise_transform` has a default and is read with
        # `.get` below, so it is not listed: every reader of this list treats it as "must be set".
        "params": ["loss_reg_y_max"],
        "factory": lambda config, device: ListwiseLevelLoss(
            y_max=config["loss_reg_y_max"],
            # .get with the schema's own default, unlike y_max above: this field HAS a default, so
            # a pre-schema raw dict that omits it must get the shipped objective, not a KeyError.
            transform=config.get("loss_reg_listwise_transform", "exp"),
        ).to(device),
    },
    # The same loss with each rating level weighted by its level number r instead of 2^r - 1
    # (owner, 2026-12-03, views-models#729). Reachable only through
    # body='listwise_loggain_softplus_point'.
    "listwise_level_loggain": {
        "cls": ListwiseLevelLoss,
        "params": ["loss_reg_y_max"],
        "factory": lambda config, device: ListwiseLevelLoss(
            y_max=config["loss_reg_y_max"],
            transform=config.get("loss_reg_listwise_transform", "exp"),
            gain="log",
        ).to(device),
    },
}

LOSS_CLASS_REGISTRY: dict[str, Any] = {
    "bce": {
        "cls": nn.BCELoss,
        "params": [],
        "factory": lambda config, device: nn.BCELoss().to(device),
    },
    "focal": {
        "cls": FocalLoss,
        "params": ["loss_class_alpha", "loss_class_gamma"],
        "factory": lambda config, device: FocalLoss(
            alpha=config["loss_class_alpha"],
            gamma=config["loss_class_gamma"],
        ).to(device),
    },
    # Hurdle-NB gate (D2, #99): proper class-weighted BCE on logits (replaces focal; C-147).
    "weighted_bce": {
        "cls": WeightedBCEWithLogitsLoss,
        "params": [],
        "factory": lambda config, device: WeightedBCEWithLogitsLoss(
            pos_weight=config.get("loss_class_pos_weight"),
        ).to(device),
    },
}


def choose_loss(
    config: dict[str, Any], device: torch.device
) -> tuple[nn.Module, nn.Module, "MultiTaskLoss"]:
    """Factory for loss function instances.

    Loss functions are selected by name via the LOSS_REG_REGISTRY and
    LOSS_CLASS_REGISTRY dictionaries. Adding a new loss requires only
    adding an entry to the appropriate registry — no modification of
    this function (OCP).
    """
    # ADR-081 (#633): `body` names the regression body. A distribution body trains on the
    # family's likelihood (FamilyLoss over family.nll); a point body trains on the registry loss
    # its value names. A single shared instance (the parameters are head-emitted).
    from views_hydranet.body.vocabulary import body_name
    from views_hydranet.distributions import resolve_family
    from views_hydranet.distributions.family_loss import FamilyLoss

    _body = body_name(config)
    _dist = _body.distribution
    _family = resolve_family(_dist)
    if _family is not None:
        criterion_reg = FamilyLoss(_family).to(device)
    else:
        criterion_reg = LOSS_REG_REGISTRY[_body.loss_name]["factory"](config, device)
    _pw = config.get("loss_class_pos_weight")
    if config["loss_class"] == "weighted_bce" and isinstance(_pw, (list, tuple)):
        # per-target gate: one WeightedBCEWithLogitsLoss per classification target (sb/ns/os), each
        # with
        # its own pos_weight. Applied per-target in the training loop.
        criterion_class = [WeightedBCEWithLogitsLoss(pos_weight=float(p)).to(device) for p in _pw]
    else:
        try:
            criterion_class = LOSS_CLASS_REGISTRY[config["loss_class"]]["factory"](config, device)
        except KeyError:
            err_msg = (
                f"Unknown classification loss: '{config['loss_class']}'. "
                f"Available: {list(LOSS_CLASS_REGISTRY.keys())}"
            )
            logger.error(err_msg)
            raise ValueError(err_msg)

    logger.info(f"Regression loss: {criterion_reg}\n classification loss: {criterion_class}")

    # Dynamic Loss Mask (ADR 020 Multi-Task)
    # We construct the boolean mask based on the configured targets
    n_reg = len(config.get("regression_targets", []))
    n_cls = len(config.get("classification_targets", []))

    # Mask: True for Regression, False for Classification
    mask_list = [True] * n_reg + [False] * n_cls
    is_regression = torch.Tensor(mask_list)

    multitaskloss_instance = MultiTaskLoss(
        is_regression,
        reduction="sum",
        frozen=bool(config.get("freeze_multitask_balancer", False)),
    )
    return (criterion_reg, criterion_class, multitaskloss_instance)


#: The names `scheduler` accepts (#729, #785). Anything else is refused, here and in the config.
SCHEDULER_NAMES = ("WarmupDecay", "none")


def choose_scheduler(config: dict[str, Any], unet: nn.Module) -> tuple[torch.optim.Optimizer, Any]:
    """Build the optimizer and what sets its learning rate.

    ``WarmupDecay``: the rate of the network's weights in lesson k is
    ``d**-0.5 * min(k**-0.5, k * warmup_steps**-1.5)`` with
    ``d = window_dim**2 * input_channels``. ``learning_rate`` plays no part in it; it is only the
    rate of the loss balancer's own parameters, which ``make()`` adds to the optimizer afterwards
    when they are trained.

    ``none``: no scheduler; every lesson runs at ``learning_rate``.

    Any other name raises. Until #785 an unknown name meant "no scheduler", so a misspelt
    ``WarmupDecay`` trained at a constant ``learning_rate`` without a word, and ``plateau`` built
    a scheduler that crashed at the end of the first lesson.
    """
    name = config["scheduler"]
    if name not in SCHEDULER_NAMES:
        err_msg = (
            f"scheduler={name!r} is not a scheduler of this package. Expected one of "
            f"{list(SCHEDULER_NAMES)}: 'WarmupDecay' (the rate follows window_dim, "
            "input_channels and warmup_steps) or 'none' (the rate is learning_rate throughout)."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)

    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=config["learning_rate"],
        betas=(0.9, 0.999),
        weight_decay=config["weight_decay"],
    )

    scheduler = None
    if name == "WarmupDecay":
        d = config["window_dim"] * config["window_dim"] * config["input_channels"]
        scheduler = WarmupDecayLearningRateScheduler(
            optimizer, d=d, warmup_steps=config["warmup_steps"]
        )

    return (optimizer, scheduler)


def init_weights(m: nn.Module, config: dict[str, Any]) -> None:
    """Initialise the weights of one module by ``config["weight_init"]``; called through
    ``model.apply``.

    Every convolution weight (``nn.Conv2d``, ``nn.ConvTranspose2d``) and every ``nn.Linear`` weight
    follows the named scheme. Biases are not touched: they keep torch's default, and the forget
    gates' start near 1 (#774) is set in a bias at construction. BatchNorm keeps torch's weight 1
    and bias 0. Until 2026-12-21 ``nn.ConvTranspose2d`` was left out, which left the twelve
    upsampling layers, about 27% of the weights, at torch's default (#761).
    """
    scheme = config["weight_init"]
    init = {
        "xavier_uni": nn.init.xavier_uniform_,
        "kaiming_uni": nn.init.kaiming_uniform_,
        "xavier_norm": nn.init.xavier_normal_,
    }.get(scheme)
    if init is None:
        err_msg = (
            f"Unknown weight_init scheme: '{scheme}'. "
            "Valid: 'xavier_uni', 'xavier_norm', 'kaiming_uni'."
        )
        logger.error(err_msg)
        raise ValueError(err_msg)
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        init(m.weight)


def train_log(
    avg_loss_list: list[float],
    avg_loss_reg_list: list[float],
    avg_loss_class_list: list[float],
) -> None:
    """Metric logging gate for W&B."""
    import wandb

    if wandb.run is not None:
        wandb.log(
            {
                "avg_loss": np.mean(avg_loss_list),
                "avg_loss_reg": np.mean(avg_loss_reg_list),
                "avg_loss_class": np.mean(avg_loss_class_list),
            }
        )
