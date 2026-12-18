# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import math, warnings
import numpy as np, torch, torch.nn as nn

warnings.filterwarnings("ignore")
torch.manual_seed(0)
print("torch", torch.__version__)

# V1 balancer
from views_hydranet.utils.mtloss import MultiTaskLoss

m = MultiTaskLoss(torch.Tensor([True] * 3 + [False] * 3), reduction="sum")
L = torch.ones(6)
print("V1 terms at log_vars=0, all losses 1:", m.terms(L).tolist(), "sum", m(L).item())
L2 = torch.tensor([10.0, 10.0, 10.0, 0.1, 0.1, 0.1], requires_grad=True)
m(L2).backward()
print("V1 dTotal/dL_i:", L2.grad.tolist())

# V2 scheduler
from views_hydranet.utils.utils import choose_scheduler

net = nn.Conv2d(3, 3, 1)
for lr in (1e-3, 5.0):
    cfg = dict(
        learning_rate=lr,
        weight_decay=0.0,
        scheduler="WarmupDecay",
        window_dim=32,
        input_channels=3,
        warmup_steps=100,
    )
    opt, sch = choose_scheduler(cfg, net)
    mt = MultiTaskLoss(torch.Tensor([True] * 3 + [False] * 3), reduction="sum")
    opt.add_param_group({"params": list(mt.parameters()), "weight_decay": 0.0})
    lrs = []
    for step in range(300):
        if step in (0, 1, 50, 99, 100, 299):
            lrs.append((step, [g["lr"] for g in opt.param_groups]))
        opt.step()
        sch.step()
    print(f"V2 config learning_rate={lr}: (lesson, [model lr, log_vars lr])", lrs)
cfg = dict(
    learning_rate=1e-3,
    weight_decay=0.0,
    scheduler="warmupdecay",
    window_dim=32,
    input_channels=3,
    warmup_steps=100,
)
print("V2 misspelled scheduler ->", choose_scheduler(cfg, net)[1])
cfg["scheduler"] = "plateau"
opt, sch = choose_scheduler(cfg, net)
try:
    opt.step()
    sch.step()
    print("V2 plateau step ok")
except Exception as e:
    print("V2 plateau scheduler.step() raises:", type(e).__name__, str(e)[:100])

# V3 init weights vs ConvTranspose2d
from views_hydranet.utils.utils import choose_model, init_weights
import functools

mc = dict(
    model="HydraBNUNet06_LSTM4",
    input_channels=3,
    total_hidden_channels=8,
    output_channels=1,
    dropout_rate=0.1,
    body="nll_softplus_nb",
    weight_init="xavier_uni",
)
model = choose_model(mc, torch.device("cpu"))
before = {n: p.clone() for n, p in model.named_parameters()}
model.apply(functools.partial(init_weights, config=mc))
changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
unch_w = [n for n in before if n.endswith("weight") and n not in changed]
print(
    "V3 weight tensors NOT touched by init_weights:",
    len(unch_w),
    "of",
    sum(n.endswith("weight") for n in before),
)
print(
    "   kinds:",
    sorted({type(dict(model.named_modules())[n.rsplit(".", 1)[0]]).__name__ for n in unch_w}),
)
print("   bias tensors touched:", sum(1 for n in changed if n.endswith("bias")))
# forget-gate bias at init
fb = [
    p for n, p in model.named_parameters() if n.startswith(("Wxf_", "Whf_")) and n.endswith("bias")
]
print(
    "V3 forget-gate conv biases: mean %.4f min %.4f max %.4f"
    % (
        torch.cat([b.flatten() for b in fb]).mean(),
        min(b.min() for b in fb),
        max(b.max() for b in fb),
    )
)
print(
    "V3 reg head bias (raw mu, raw theta):",
    model.dec_conv4_head1_reg.bias.tolist(),
    "class head bias:",
    model.dec_conv4_head1_class.bias.tolist(),
)

# V4 clamp dead gradient
from views_hydranet.distributions.negative_binomial import NegativeBinomialFamily
from views_hydranet.distributions.truncated_negative_binomial import TruncatedNBFamily

fam = NegativeBinomialFamily()
for rm in (-10.0, -13.0, -14.0, -20.0):
    raw = torch.tensor([[rm, 0.5]], requires_grad=True)
    p = fam.activate(raw)
    loss = fam.nll(p, torch.log1p(torch.tensor([5.0])))
    loss.backward()
    print(
        f"V4 nb nll, raw_mu={rm}: mu={p[0, 0].item():.3e} nll={loss.item():.3f} dNLL/draw_mu={raw.grad[0, 0].item():.3e} (truth y=5)"
    )

# V5 round trip
y = torch.arange(0, 200001, dtype=torch.float64)
t32 = torch.log1p(y).to(torch.float32)
from views_hydranet.utils.count_target_bridge import to_raw_counts

back = to_raw_counts(t32).double()
err = (back - y).abs()
print(
    "V5 float32 expm1(log1p(y)), y=0..200000: exact integers: %.1f%%, max abs err %.4f at y=%d, max rel err %.2e"
    % (100 * (err == 0).float().mean(), err.max(), int(err.argmax()), (err[1:] / y[1:]).max())
)
print("   y=1 ->", back[1].item(), " y=2 ->", back[2].item(), " y=3 ->", back[3].item())
t32b = torch.log1p(y.float())
back2 = to_raw_counts(t32b).double()
err2 = (back2 - y).abs()
print(
    "   (log1p computed in float32): exact %.1f%%, max abs err %.4f"
    % (100 * (err2 == 0).float().mean(), err2.max())
)
# effect on NB nll
mu = torch.tensor(3.0)
th = torch.tensor(0.5)
from views_hydranet.distributions.nb_core import NBCore

yy = torch.tensor([1.0, 3.0, 7.0, 100.0, 1000.0, 178459.0])
a = NBCore.log_prob(mu, th, yy)
b = NBCore.log_prob(mu, th, to_raw_counts(torch.log1p(yy.double()).float()))
print("   NB log_prob exact-int vs round-tripped: max abs diff", (a - b).abs().max().item())

# V16 masks and gradients
tf = TruncatedNBFamily()
raw = torch.randn(1, 4, 4, 2, requires_grad=True)
tgt = torch.zeros(1, 4, 4)
tgt[0, 0, 0] = math.log1p(4.0)
tgt[0, 1, 1] = math.log1p(1.0)
loss = tf.nll(tf.activate(raw), tgt)
loss.backward()
g = raw.grad.abs().sum(-1)[0]
print(
    "V16 truncated nll: cells with nonzero gradient:",
    int((g > 0).sum()),
    "(positives = 2); loss",
    loss.item(),
)
raw = torch.randn(1, 4, 4, 2, requires_grad=True)
loss = tf.nll(tf.activate(raw), torch.zeros(1, 4, 4))
print("    no positive cells -> loss", loss.item(), "requires_grad", loss.requires_grad)
raw = torch.randn(1, 4, 4, 2, requires_grad=True)
w = torch.zeros(1, 4, 4)
w[0, 0, 0] = 1
w[0, 2, 2] = 1
loss = fam.nll(fam.activate(raw), tgt, weight=w)
loss.backward()
g = raw.grad.abs().sum(-1)[0]
print("V16 nb nll with 0/1 weight (2 cells on): cells with nonzero gradient:", int((g > 0).sum()))
