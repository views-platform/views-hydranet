# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import math, warnings, time, logging
import numpy as np, torch

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from views_hydranet.utils.volume_handler import VolumeHandler
from views_hydranet.train import training_engine as te
from views_hydranet.train.training_engine import (
    make,
    training_loop,
    _process_sequence,
    _SequenceIndices,
)
from views_hydranet.body.bodies import build_body
from views_hydranet.distributions import resolve_family

T, H, W = 12, 8, 8
REG = ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
CLS = ["by_sb", "by_ns", "by_os"]
IDENTITY = ["month_id", "priogrid_gid"]
CM = IDENTITY + REG + CLS


def cfg(**kw):
    c = {
        "model": "HydraBNUNet06_LSTM4",
        "input_channels": 3,
        "output_channels": 1,
        "regression_targets": REG,
        "classification_targets": CLS,
        "features": REG,
        "steps": [1, 2],
        "total_lessons": 3,
        "windows_per_lesson": 2,
        "window_dim": 8,
        "np_seed": 42,
        "torch_seed": 42,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
        "scheduler": "none",
        "body": "nll_softplus_nb",
        "loss_class": "weighted_bce",
        "loss_class_pos_weight": 2.0,
        "clip_grad_norm": True,
        "random_flips": False,
        "diagnostic_visualizations": False,
        "total_hidden_channels": 8,
        "dropout_rate": 0.1,
        "weight_init": "xavier_uni",
        "min_events": 1,
        "sampling_strategy": "threshold",
        "min_ratio": 0.05,
        "max_ratio": 0.95,
        "slope_ratio": 0.75,
        "roof_ratio": 0.7,
        "identity_cols": IDENTITY,
        "spatial_cols": ["row", "col"],
        "time_col": "month_id",
        "id_col": "priogrid_gid",
        "transformations": {"log1p": REG},
        "derivations": {},
        "time_steps": 3,
        "freeze_multitask_balancer": True,
        "bn_recalibrate": True,
    }
    c.update(kw)
    return c


def handler():
    rng = np.random.RandomState(1)
    counts = rng.poisson(0.3, size=(T, H, W, 3)).astype(np.float32) * rng.randint(
        1, 30, size=(T, H, W, 3)
    )
    data = np.zeros((T, H, W, len(CM)), dtype=np.float32)
    for t in range(T):
        data[t, :, :, 0] = 500 + t
    for r in range(H):
        for c in range(W):
            data[:, r, c, 1] = 1 + r * W + c
    data[..., 2:5] = np.log1p(counts)
    data[..., 5:8] = counts > 0
    return VolumeHandler(
        data=data,
        axes=("T", "H", "W", "C"),
        channel_map=CM,
        time_col="month_id",
        id_col="priogrid_gid",
        spatial_cols=("row", "col"),
        identity_cols=tuple(IDENTITY),
        feature_cols=tuple(REG + CLS),
    )


dev = torch.device("cpu")

# V8: forward calls per window with diagnostics OFF
c = cfg()
h = handler()
model, crit, opt, sch = make(c, dev)
calls = {"train": 0, "eval": 0}
model.register_forward_hook(
    lambda m, i, o: calls.__setitem__(
        "train" if m.training else "eval", calls["train" if m.training else "eval"] + 1
    )
)
recs = {"n": 0}
orig_record = te.TrainingForensics.record


def rec(self, *a, **k):
    recs["n"] += 1
    return orig_record(self, *a, **k)


te.TrainingForensics.record = rec
orig_recal = te._recalibrate_bn
seen = {}


def recal(ctx, sampler, planner, config):
    seen["before"] = dict(calls)
    thr = [
        planner.get_lesson(w)
        for w in range(config.get("bn_recal_windows", config["windows_per_lesson"] * 10))
    ]
    seen["recal_lessons"] = thr
    seen["last_training_lesson"] = planner.get_lesson(
        config["total_lessons"] * config["windows_per_lesson"] - 1
    )
    return orig_recal(ctx, sampler, planner, config)


te._recalibrate_bn = recal
t0 = time.time()
training_loop(c, model, crit, opt, sch, h, dev)
print(
    "V8 diagnostic_visualizations=False; windows trained:",
    c["total_lessons"] * c["windows_per_lesson"],
    "steps/window:",
    T - 1,
)
print(
    "   model forwards before BN recal: train-mode",
    seen["before"]["train"],
    "eval-mode",
    seen["before"]["eval"],
    "| forensics.record calls",
    recs["n"],
)
print(
    "V6 (tiny rig) BN-recal (target, threshold) for first 6 of",
    len(seen["recal_lessons"]),
    ":",
    seen["recal_lessons"][:6],
    " last training window:",
    seen["last_training_lesson"],
)
te._recalibrate_bn = orig_recal
te.TrainingForensics.record = orig_record

# V6: curriculum ratio under the roster numbers
from views_hydranet.utils.curriculum import CurriculumLearner


class P(CurriculumLearner):
    def __init__(self):
        self.total_steps = 300 * 3
        self.min_ratio = 0.05
        self.max_ratio = 0.95
        self.slope_ratio = 0.75
        self.roof_ratio = 0.7


p = P()
print(
    "V6 roster numbers: intensity ratio at BN-recal steps 0..29:",
    sorted({round(p.get_intensity_ratio(w), 4) for w in range(30)}),
    "| at training steps 0, 213, 300, 600, 675, 899:",
    [round(p.get_intensity_ratio(w), 4) for w in (0, 213, 300, 600, 675, 899)],
)


# V12 + V7 on one window through _process_sequence with the real model
def one(c, tw=None, qs=None, scale=None, seed=0):
    torch.manual_seed(7)
    model, crit, opt, sch = make(c, dev)
    hd = handler()
    tt = hd.to_pytorch(dev, include_identities=False)[None] if False else None
    from views_hydranet.utils.volume_sampler import VolumeSampler

    b, _ = VolumeSampler(hd, c).get_batch(REG[0], 1, batch_size=1)
    tens = b[0].to_pytorch(dev, include_identities=False)
    names = [n for n in b[0].channel_map if n in b[0].tensor_cols]
    idx = _SequenceIndices(names, c)
    torch.manual_seed(seed)
    model.train()
    res = _process_sequence(
        tens,
        model,
        model.init_hTtime(model.base, 8, 8),
        crit[0],
        crit[1],
        crit[2],
        idx,
        dev,
        qs99_weight=qs,
        qs99_tau=0.99 if qs else None,
        target_weights=tw,
        family=resolve_family("nb"),
        loss_scale=scale,
        body=build_body(c, crit[0]),
    )
    return res


a = one(cfg())
b = one(cfg(), qs=5.0)
print(
    "V12 nb body, qs99_weight=None total %.6f | qs99_weight=5.0 total %.6f | identical: %s"
    % (a["total"].item(), b["total"].item(), torch.equal(a["total"], b["total"]))
)
cm = cfg(body="mse_softplus_point")
cm.pop("loss_class_pos_weight")
tw1 = {REG[0]: 1.0, REG[1]: 1.0, REG[2]: 1.0}
tw2 = {REG[0]: 10.0, REG[1]: 1.0, REG[2]: 0.1}
r1 = one(cfg(), tw=tw1)
r2 = one(cfg(), tw=tw2)
n = 11
s1 = r1["per_task"] / n
s2 = r2["per_task"] / n  # what _measure_loss_scale computes (per-task mean per step), same window
n1 = one(cfg(), tw=tw1, scale=s1)
n2 = one(cfg(), tw=tw2, scale=s2)
print(
    "V7 no normalisation: total with weights (1,1,1) %.5f, with (10,1,0.1) %.5f"
    % (r1["total"].item(), r2["total"].item())
)
print(
    "V7 loss_normalization-style divisor measured on the same weights: total (1,1,1) %.5f, (10,1,0.1) %.5f"
    % (n1["total"].item(), n2["total"].item())
)

# hidden state facts
c = cfg()
model, crit, opt, sch = make(c, dev)
h0 = model.init_hTtime(model.base, 8, 8)
print("H init: shape", tuple(h0.shape), "all zero", bool((h0 == 0).all()), "dtype", h0.dtype)
r = one(cfg())
print(
    "H returned by _process_sequence after 11 steps: requires_grad",
    r["h"].requires_grad,
    "grad_fn",
    type(r["h"].grad_fn).__name__,
    "| short half abs max %.3f, long half abs max %.3f"
    % (r["h"][:, :4].abs().max(), r["h"][:, 4:].abs().max()),
)
# does train/eval mode change the state trajectory for the same inputs?
model.train()
x = torch.rand(1, 3, 8, 8)
h = model.init_hTtime(model.base, 8, 8)
ht = model(x, h).h_next
model.eval()
he = model(x, h).h_next
print("H next state identical in train and eval mode for same input:", torch.equal(ht, he))
