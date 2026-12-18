# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import warnings, time, logging, copy
import numpy as np, torch

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from views_hydranet.utils.volume_handler import VolumeHandler
from views_hydranet.train import training_engine as te
from views_hydranet.train.training_engine import make, TrainingContext
from views_hydranet.utils.visual_diagnostics import VisualDiagnostics
from views_hydranet.utils.training_forensics import TrainingForensics
from views_hydranet.utils.volume_sampler import VolumeSampler
import wandb

T, H, W = 60, 40, 40
REG = ["lr_ged_sb", "lr_ged_ns", "lr_ged_os"]
CLS = ["by_sb", "by_ns", "by_os"]
IDENTITY = ["month_id", "priogrid_gid"]
CM = IDENTITY + REG + CLS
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
    "window_dim": 32,
    "np_seed": 42,
    "torch_seed": 42,
    "learning_rate": 1e-3,
    "weight_decay": 0.1,
    "scheduler": "WarmupDecay",
    "warmup_steps": 100,
    "body": "nll_softplus_truncated_nb",
    "forecast_composition": "soft_gate",
    "loss_class": "weighted_bce",
    "loss_class_pos_weight": 2.0,
    "clip_grad_norm": True,
    "random_flips": True,
    "diagnostic_visualizations": False,
    "total_hidden_channels": 32,
    "dropout_rate": 0.15,
    "weight_init": "xavier_norm",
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
    "time_steps": 36,
    "freeze_multitask_balancer": True,
    "onset_bias_init": -7.0,
}
rng = np.random.RandomState(1)
counts = rng.poisson(0.05, size=(T, H, W, 3)).astype(np.float32) * rng.randint(
    1, 30, size=(T, H, W, 3)
)
data = np.zeros((T, H, W, len(CM)), dtype=np.float32)
for t in range(T):
    data[t, :, :, 0] = 500 + t
for r in range(H):
    for cc in range(W):
        data[:, r, cc, 1] = 1 + r * W + cc
data[..., 2:5] = np.log1p(counts)
data[..., 5:8] = counts > 0
hd = VolumeHandler(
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
torch.set_num_threads(4)
model, crit, opt, sch = make(c, dev)
win = VolumeSampler(hd, c).get_batch(REG[0], 1, batch_size=1)[0][0]


def run(viz, forensics, label, n=3):
    ctx = TrainingContext(
        model, opt, sch, crit[0], crit[1], crit[2], c, dev, viz=viz, forensics=forensics
    )
    ts = []
    for _ in range(n):
        opt.zero_grad()
        t0 = time.time()
        out = te.train(ctx, win, None, stage_label="Stage 5: x")
        out["total"].backward()
        ts.append(time.time() - t0)
    print(
        f"{label}: {min(ts):.2f} s per window (forward+backward, {T - 1} steps, 32x32, hidden 32, CPU)"
    )
    return min(ts)


a = run(None, None, "no viz object, no forensics            ")
b = run(VisualDiagnostics(c), None, "inactive viz object (as training_loop)  ")
d = run(VisualDiagnostics(c), TrainingForensics(c), "inactive viz + forensics (as training_loop)")
print(
    "extra cost of the discarded eval pass: %.0f%%; with forensics recording: %.0f%%"
    % (100 * (b - a) / a, 100 * (d - a) / a)
)

# BCE on logits
torch.manual_seed(0)
try:
    v = torch.nn.BCELoss()(torch.full((1, 4, 4), -7.0), torch.zeros(1, 4, 4))
    print("nn.BCELoss on logits -7:", v)
except Exception as e:
    print("nn.BCELoss on logit -7 raises:", type(e).__name__, str(e)[:90])
v = torch.nn.BCELoss()(torch.full((1, 4, 4), 0.3), torch.zeros(1, 4, 4))
print(
    "nn.BCELoss on a 'logit' of 0.3 (in [0,1]) silently returns",
    v.item(),
    "(treats 0.3 as a probability)",
)
