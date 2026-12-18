# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Made-up-data simulation of sample feedback for a gate + lognormal size part.

Review script. Nothing here touches the package. Forms:
  A  : y = floor(Z) | Z >= 1          (whole numbers >= 1)
  Ac : y = Z | Z >= 1                 (same fitted model as A, draw not rounded down)
  B  : y = 1 + floor(Z)               (whole numbers >= 1)
  C  : y = Z, ln y ~ N(m, s^2)        (continuous, can fall in (0,1)); fitted on y >= 1
with ln Z ~ N(m, s^2).
"""

import sys, json, time
import numpy as np
import torch
from scipy.special import log_ndtr, ndtr, ndtri_exp, expit

STEPS = 36
REPORT = [1, 6, 12, 18, 24, 36]
ALPHA = 0.03  # long-memory rate of the model's exponentially weighted features
THR = [10, 100, 1000]


# ------------------------------------------------------------------ distributions
def sample(form, m, s, rng):
    if form in ("A", "Ac"):
        U = 1.0 - rng.random(m.shape)  # (0, 1]: never 0
        logS1 = log_ndtr(m / s)
        logV = np.log(U) + logS1
        z = np.exp(m - s * ndtri_exp(logV))
        if form == "Ac":
            return z
        y = np.floor(z)
        # exact discrete inverse y = max{k >= 1 : S(k) >= V}; repairs floating point at the edges
        up = log_ndtr(-(np.log(y + 1.0) - m) / s) >= logV
        y = np.where(up, y + 1.0, y)
        with np.errstate(divide="ignore"):
            down = (y >= 2) & (log_ndtr(-(np.log(np.maximum(y, 1.0)) - m) / s) < logV)
        y = np.where(down, y - 1.0, y)
        return y
    e = rng.standard_normal(m.shape)
    z = np.exp(m + s * e)
    if form == "B":
        return 1.0 + np.floor(z)
    return z  # C


def _floor_sum(m, s, K0=48):
    """sum_{k>=1} P(Z >= k) = E[floor(Z)]."""
    lk = np.log(np.arange(1, K0 + 1))
    tot = np.zeros_like(m)
    for v in lk:
        tot += ndtr(-(v - m) / s)
    a = K0 + 0.5
    rem = np.exp(m + s * s / 2) * ndtr((m + s * s - np.log(a)) / s) - a * ndtr((m - np.log(a)) / s)
    return tot + rem


def mean_of(form, m, s):
    if form == "A":
        return _floor_sum(m, s) / ndtr(m / s)
    if form == "Ac":
        return np.exp(m + s * s / 2 + log_ndtr(m / s + s) - log_ndtr(m / s))
    if form == "B":
        return 1.0 + _floor_sum(m, s)
    return np.exp(m + s * s / 2)


def p_above(form, m, s, t):
    """P(y > t) for a whole number t >= 1."""
    if form == "A":
        return np.exp(log_ndtr(-(np.log(t + 1.0) - m) / s) - log_ndtr(m / s))
    if form == "Ac":
        return np.exp(log_ndtr(-(np.log(t) - m) / s) - log_ndtr(m / s))
    return ndtr(-(np.log(t) - m) / s)  # B: P(1+floor(Z) > t) = P(Z >= t); C


def mean_log1p(form, m, s, J=400):
    q = (np.arange(J) + 0.5) / J
    out = np.zeros_like(m)
    for u in q:
        if form in ("A", "Ac"):
            z = np.exp(m - s * ndtri_exp(np.log(u) + log_ndtr(m / s)))
            y = np.maximum(np.floor(z), 1.0) if form == "A" else z
        else:
            z = np.exp(m + s * (-ndtri_exp(np.log(u))))
            y = 1.0 + np.floor(z) if form == "B" else z
        out += np.log1p(y)
    return out / J


# ------------------------------------------------------------------ state and features
class State:
    def __init__(self, shape):
        self.W = np.zeros(shape + (12,))  # W[..., 0] = last month, log1p
        self.ex = np.zeros(shape)
        self.ep = np.zeros(shape)
        self.en = np.zeros(shape)

    def copy_tiled(self, D):
        st = State((D,) + self.ex.shape)
        st.W[:] = self.W
        st.ex[:] = self.ex
        st.ep[:] = self.ep
        st.en[:] = self.en
        return st

    def push(self, x):
        self.W = np.concatenate([x[..., None], self.W[..., :-1]], axis=-1)
        pos = (x > 0).astype(float)
        self.ex = (1 - ALPHA) * self.ex + ALPHA * x
        self.ep = (1 - ALPHA) * self.ep + ALPHA * pos
        self.en = (1 - ALPHA) * self.en + ALPHA * x * pos

    def features(self, memory="long"):
        W = self.W
        pos = W > 0
        n12 = pos.sum(-1)
        if memory == "short":  # the last 6 months only
            n6 = pos[..., :6].sum(-1)
            f = [
                W[..., 0],
                W[..., 1],
                W[..., 2],
                W[..., :6].mean(-1),
                pos[..., :3].mean(-1),
                pos[..., :6].mean(-1),
                W[..., :6].sum(-1) / np.maximum(n6, 1),
                W[..., :6].max(-1),
            ]
            return np.stack(f, -1)
        f = [
            W[..., 0],
            W[..., 1],
            W[..., 2],
            W[..., :6].mean(-1),
            W.mean(-1),
            pos[..., :3].mean(-1),
            pos[..., :6].mean(-1),
            pos.mean(-1),
            W.sum(-1) / np.maximum(n12, 1),
            W.max(-1),
            self.ex,
            self.ep,
            self.en / (self.ep + 1e-6),
        ]
        return np.stack(f, -1)


# ------------------------------------------------------------------ world
class World:
    def __init__(
        self, form, seed, n_act=1000, n_quiet=5000, beta=0.5, delta=2.5, s0=2.0, expo=8.0
    ):
        rng = np.random.default_rng(seed)
        self.form, self.beta, self.delta = form, beta, delta
        U = rng.random(n_act)
        c_act = -1.0 + 8.0 * U**expo
        g_act = -3.0 + (c_act + 1.0) + rng.normal(0, 0.5, n_act)
        c = np.concatenate([c_act, np.full(n_quiet, -1.5)])
        g = np.concatenate([g_act, -6.5 + rng.normal(0, 0.5, n_quiet)])
        self.c, self.g = c, g
        self.s = s0 - 0.12 * (c + 1.5)
        self.pi = expit(g)
        self.xi = self.pi * mean_log1p(form, c, self.s)
        self.N = c.size

    def params(self, W):
        x3 = W[..., :3].mean(-1)
        f6 = (W[..., :6] > 0).mean(-1)
        p = expit(self.g + self.delta * (f6 - self.pi))
        m = self.c + self.beta * (x3 - self.xi)
        return p, m, np.broadcast_to(self.s, m.shape)

    def history(self, T, burn, rng):
        st = State((self.N,))
        feats, feats_s, ys = [], [], []
        for t in range(burn + T):
            p, m, s = self.params(st.W)
            y = (rng.random(self.N) < p) * sample(self.form, m, s, rng)
            if t >= burn:
                feats.append(st.features().astype(np.float32))
                feats_s.append(st.features("short").astype(np.float32))
                ys.append(y)
            st.push(np.log1p(y))
        return {"long": np.stack(feats), "short": np.stack(feats_s)}, np.stack(ys), st


# ------------------------------------------------------------------ model
class Net(torch.nn.Module):
    def __init__(self, nf, mu, sd, b_gate, b_m, b_s):
        super().__init__()
        self.mu = torch.tensor(mu, dtype=torch.float32)
        self.sd = torch.tensor(sd, dtype=torch.float32)
        self.body = torch.nn.Sequential(
            torch.nn.Linear(nf, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU()
        )
        self.head = torch.nn.Linear(64, 3)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([b_gate, b_m, b_s], dtype=torch.float32))
            self.head.weight.mul_(0.1)

    def forward(self, f):
        o = self.head(self.body((f - self.mu) / self.sd)).double()
        return o[:, 0], o[:, 1], torch.nn.functional.softplus(o[:, 2]) + 1e-3


def size_nll(form, m, s, y):
    """Negative log-likelihood per positive cell-month, float64. y >= 1 whole numbers."""
    L = torch.special.log_ndtr
    ly = torch.log(y)
    if form == "A":
        a = L(-(ly - m) / s)
        b = L(-(torch.log(y + 1) - m) / s)
        c = L(m / s)
        return -(a + torch.log1p(-torch.exp(b - a)) - c)
    if form == "B":
        one = y <= 1.5
        lym1 = torch.log(torch.where(one, torch.ones_like(y), y - 1))  # safe input where y == 1
        a = torch.where(one, torch.zeros_like(m), L(-(lym1 - m) / s))
        b = L(-(ly - m) / s)
        return -(a + torch.log1p(-torch.exp(b - a)))
    # C: continuous lognormal density
    return ly + torch.log(s) + 0.5 * np.log(2 * np.pi) + 0.5 * ((ly - m) / s) ** 2


SHORT_IDX = None


def train(form, feats, ys, seed, memory="long", epochs=24, bs=16384, lr=3e-3, log=None):
    torch.manual_seed(seed)
    X = torch.tensor(feats.reshape(-1, feats.shape[-1]))
    Y = torch.tensor(ys.reshape(-1), dtype=torch.float64)
    pos = Y >= 1
    mu = X.mean(0).numpy()
    sd = X.std(0).numpy() + 1e-6
    rate = float(pos.double().mean())
    net = Net(X.shape[1], mu, sd, np.log(rate / (1 - rate)), float(torch.log(Y[pos]).mean()), 0.5)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = X.shape[0]
    nb = n // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * nb)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tg = ts = 0.0
        for b in range(nb):
            i = perm[b * bs : (b + 1) * bs]
            lg, m, s = net(X[i])
            y = Y[i]
            p = y >= 1
            l_gate = torch.nn.functional.binary_cross_entropy_with_logits(lg, p.double())
            per = size_nll(form, m[p], s[p], y[p])
            l_size = per.sum() / p.sum()  # denominator: positives in the batch
            (l_gate + l_size).backward()
            opt.step()
            opt.zero_grad()
            sched.step()
            tg += float(l_gate)
            ts += float(l_size)
        if log is not None and (ep % 6 == 5 or ep == 0):
            log(f"    epoch {ep + 1:2d}  gate {tg / nb:.5f}  size {ts / nb:.4f}")
    net.eval()

    def pred(st):
        F = st.features(memory)
        sh = F.shape[:-1]
        with torch.no_grad():
            lg, m, s = net(torch.tensor(F.reshape(-1, F.shape[-1]), dtype=torch.float32))
        return expit(lg.numpy()).reshape(sh), m.numpy().reshape(sh), s.numpy().reshape(sh)

    return pred


# ------------------------------------------------------------------ rollout
def rollout(pred, form, st0, D, rng, groups, limit, gate="thr", fb="sample", tau=0.5):
    """gate: 'thr' (1[p>=tau]) or 'soft' (Bernoulli(p)). fb: 'sample' or 'mean' (diagnostic)."""
    st = st0.copy_tiled(D)
    G = len(groups)
    out = dict(
        level=np.zeros((STEPS, G)),
        exc=np.zeros((STEPS, G, len(THR))),
        open=np.zeros((STEPS, G)),
        fedpos=np.zeros((STEPS, G)),
        path_level=np.zeros((STEPS, D, G)),
        lam=np.zeros((STEPS, G)),
        fed_over=np.zeros(D, bool),
        max_fed=np.zeros(STEPS),
        med_m=np.zeros((STEPS, G)),
        med_s=np.zeros((STEPS, G)),
    )
    for h in range(STEPS):
        p, m, s = pred(st)
        mu = mean_of(form, m, s)
        occ = (p >= tau).astype(float) if gate == "thr" else p  # expected occurrence
        lvl = occ * mu
        draw = sample(form, m, s, rng)
        if gate == "thr":
            mask = (p >= tau).astype(float)
        else:
            mask = (rng.random(p.shape) < p).astype(float)
        fed = mask * draw if fb == "sample" else lvl
        pl = p_above(form, m, s, limit)
        for gi, idx in enumerate(groups):
            out["level"][h, gi] = lvl[:, idx].sum(1).mean()
            out["path_level"][h, :, gi] = lvl[:, idx].sum(1)
            out["open"][h, gi] = occ[:, idx].sum(1).mean()
            out["fedpos"][h, gi] = (fed[:, idx] > 0).sum(1).mean()
            out["lam"][h, gi] = (occ[:, idx] * pl[:, idx]).sum(1).mean()
            for ti, t in enumerate(THR):
                out["exc"][h, gi, ti] = (
                    (occ[:, idx] * p_above(form, m[:, idx], s[:, idx], t)).sum(1).mean()
                )
            sel = occ[:, idx] > (0.5 if gate == "thr" else 0.0)
            out["med_m"][h, gi] = np.median(m[:, idx][sel]) if sel.any() else np.nan
            out["med_s"][h, gi] = np.median(s[:, idx][sel]) if sel.any() else np.nan
        out["fed_over"] |= (fed > limit).any(1)
        out["max_fed"][h] = fed.max()
        st.push(np.log1p(fed))
    return out


def table(name, res, truth, gnames, log):
    log(f"\n  [{name}]")
    log(
        "    step | group        | level ratio (fc/true) | median-path ratio | cells >10 fc/true | >100 fc/true | >1000 fc/true | cells fed >0, fc/true | med m | med s"
    )
    for h in REPORT:
        for gi, gn in enumerate(gnames):
            tl = truth["level"][h - 1, gi]
            r = res["level"][h - 1, gi] / tl if tl > 0 else np.nan
            rm = (
                np.median(res["path_level"][h - 1, :, gi])
                / np.median(truth["path_level"][h - 1, :, gi])
                if np.median(truth["path_level"][h - 1, :, gi]) > 0
                else np.nan
            )
            e = res["exc"][h - 1, gi]
            te = truth["exc"][h - 1, gi]
            log(
                f"    {h:4d} | {gn:12s} | {r:21.3f} | {rm:17.3f} | {e[0]:7.2f}/{te[0]:7.2f} | {e[1]:6.2f}/{te[1]:6.2f} | "
                f"{e[2]:6.3f}/{te[2]:6.3f} | {res['fedpos'][h - 1, gi]:8.1f}/{truth['open'][h - 1, gi]:8.1f} | {res['med_m'][h - 1, gi]:5.2f} | {res['med_s'][h - 1, gi]:5.2f}"
            )


def gains(pred, st_end, groups, gnames, log):
    """How far the model's centre follows its own input: add d to every positive month it remembers."""
    base = pred(st_end)
    d = 0.5
    one = State(st_end.ex.shape)
    one.W = st_end.W.copy()
    one.ex = st_end.ex.copy()
    one.ep = st_end.ep.copy()
    one.en = st_end.en.copy()
    one.W[..., 0] = np.where(one.W[..., 0] > 0, one.W[..., 0] + d, 0.0)
    allm = State(st_end.ex.shape)
    allm.W = np.where(st_end.W > 0, st_end.W + d, 0.0)
    allm.ep = st_end.ep.copy()
    allm.ex = st_end.ex + d * st_end.ep
    allm.en = st_end.en + d * st_end.ep
    p1 = pred(one)
    pa = pred(allm)
    for gi in (0, 1):
        idx = groups[gi]
        idx = idx[st_end.W[idx, 0] > 0]
        log(
            f"    gain of the centre m, {gnames[gi]}: last month only {np.median((p1[1][idx] - base[1][idx]) / d):.3f}; "
            f"every remembered month {np.median((pa[1][idx] - base[1][idx]) / d):.3f}"
        )


def run_world(wform, seed, beta, s0, outdir, quick=False):
    lines = []

    def log(sx):
        print(sx, flush=True)
        lines.append(sx)

    t0 = time.time()
    rng = np.random.default_rng(seed)
    world = World(wform, seed, beta=beta, s0=s0)
    T = 250
    feats, ys, st_end = world.history(T, 150, rng)
    N = world.N
    last60 = ys[-60:].sum(0)
    order = np.argsort(-last60)
    act = last60 > 0
    groups = [
        order[:10],
        order[10:100],
        np.setdiff1d(np.where(act)[0], order[:100]),
        np.where(~act)[0],
    ]
    gnames = ["10 largest", "next 90", "other active", "quiet"]
    Mtrain = ys.max()
    limit = 1000.0 * Mtrain
    log(
        f"\n===== WORLD form {wform}  beta={beta}  s0={s0}  seed={seed}  cells={N}  train months={T} ====="
    )
    log(
        f"  positive rate {np.mean(ys > 0):.4f}; cell-months with deaths: {int((ys > 0).sum())}; largest training value {Mtrain:.0f}; size limit {limit:.3g}"
    )
    log(f"  groups: " + ", ".join(f"{g}={len(i)}" for g, i in zip(gnames, groups)))
    log(
        f"  history, per month: cells >10: {np.mean((ys > 10).sum(1)):.1f}, >100: {np.mean((ys > 100).sum(1)):.1f}, >1000: {np.mean((ys > 1000).sum(1)):.2f}"
    )
    for gi, gn in enumerate(gnames):
        log(
            f"    {gn:12s}: true gate prob (base) median {np.median(world.pi[groups[gi]]):.3f}, true centre c median {np.median(world.c[groups[gi]]):.2f}, s median {np.median(world.s[groups[gi]]):.2f}, mean deaths/month last 60: {last60[groups[gi]].sum() / 60:.1f}"
        )

    def oracle(st):
        return world.params(st.W)

    R = 60 if quick else 150
    D = 20 if quick else 40
    truth = rollout(
        oracle,
        wform,
        st_end,
        R,
        np.random.default_rng(seed + 1),
        groups,
        limit,
        gate="soft",
        fb="sample",
    )
    log(f"  true continuation ({R} replicates), level per month by group at steps {REPORT}:")
    for gi, gn in enumerate(gnames):
        log(f"    {gn:12s}: " + "  ".join(f"{truth['level'][h - 1, gi]:10.1f}" for h in REPORT))
    results = {}

    def do(name, pred, form, **kw):
        r = rollout(pred, form, st_end, D, np.random.default_rng(seed + 7), groups, limit, **kw)
        table(name, r, truth, gnames, log)
        lam = r["lam"].sum()
        log(
            f"    size limit: expected emitted values above limit per (one draw per cell, 36 steps) = {lam:.3e}; "
            f"by group {['%.2e' % v for v in r['lam'].sum(0)]}; by step(1,6,12,18,24,36) {['%.1e' % r['lam'][h - 1].sum() for h in REPORT]}"
        )
        log(
            f"    P(run refused) with S draws per cell-step: S=1: {1 - np.exp(-lam):.3g}  S=100: {1 - np.exp(-100 * lam):.3g}  S=1000: {1 - np.exp(-1000 * lam):.3g};"
            f"  fed-back paths with a value above the limit: {int(r['fed_over'].sum())}/{D};  largest fed-back value / largest training value: {r['max_fed'].max() / Mtrain:.3g}"
        )
        results[name] = {k: v.tolist() for k, v in r.items() if k not in ("path_level",)}
        return r

    do(
        f"CHECK oracle {wform}, Bernoulli gate, sample fed back (must be ~1)",
        oracle,
        wform,
        gate="soft",
    )
    do(f"ORACLE {wform} (true parameters), threshold gate 0.5, sample fed back", oracle, wform)
    do(
        f"ORACLE {wform} (true parameters), threshold gate 0.5, MEAN fed back (diagnostic)",
        oracle,
        wform,
        fb="mean",
    )
    model_forms = ["A", "C"] if wform == "A" else ["B", "C"]
    for memory in ("long", "short"):
        for mf in model_forms:
            tag = f"{mf}/{memory}-memory"
            log(
                f"\n  -- training model form {mf}, {memory} memory, on world {wform} ({time.time() - t0:.0f}s)"
            )
            pred = train(
                mf, feats[memory], ys, seed, memory=memory, epochs=6 if quick else 16, log=log
            )
            gains(pred, st_end, groups, gnames, log)
            do(f"MODEL {tag}: threshold gate 0.5, SAMPLE fed back   <-- the arm", pred, mf)
            if mf == "A":
                do(
                    f"MODEL {tag} fitted, draw NOT rounded down (Ac): threshold gate 0.5, sample fed back",
                    pred,
                    "Ac",
                )
            do(f"MODEL {tag}: threshold gate 0.25, sample fed back", pred, mf, tau=0.25)
            do(f"DIAGNOSTIC {tag}: Bernoulli gate, sample fed back", pred, mf, gate="soft")
            do(f"DIAGNOSTIC {tag}: threshold gate 0.5, MEAN fed back", pred, mf, fb="mean")
    stem = f"world{wform}_beta{beta}_s{s0}_seed{seed}"
    with open(f"{outdir}/result_{stem}.json", "w") as fh:
        json.dump(
            dict(
                truth={k: v.tolist() for k, v in truth.items() if k != "path_level"},
                results=results,
            ),
            fh,
        )
    with open(f"{outdir}/log_{stem}.txt", "w") as fh:
        fh.write("\n".join(lines))
    log(f"  done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import os

    torch.set_num_threads(3)
    wform = sys.argv[1]
    seed = int(sys.argv[2])
    beta = float(sys.argv[3])
    s0 = float(sys.argv[4])
    quick = len(sys.argv) > 5 and sys.argv[5] == "quick"
    run_world(wform, seed, beta, s0, os.path.dirname(os.path.abspath(__file__)), quick=quick)
