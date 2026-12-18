# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Mechanism checks on the Form A world (seed 11, s0 = 2.0), using sim_rollout.py unchanged.
1. In the recorded (made-up) history: size of a month with deaths, by how many of the six months before had deaths.
2. What the fitted model does to its centre m when the only change is that every remembered month has deaths
   (zero months filled with the cell's own typical positive value): the input a threshold gate produces.
3. Rollout with the long-memory inputs held at their value at the forecast origin (not overwritten by fed-back samples).
"""

import numpy as np, torch, sys
import sim_rollout as S

torch.set_num_threads(4)
seed = 11
rng = np.random.default_rng(seed)
world = S.World("A", seed, beta=0.5, s0=2.0)
feats, ys, st_end = world.history(250, 150, rng)
last60 = ys[-60:].sum(0)
order = np.argsort(-last60)
act = last60 > 0
groups = [
    order[:10],
    order[10:100],
    np.setdiff1d(np.where(act)[0], order[:100]),
    np.where(~act)[0],
]
gn = ["10 largest", "next 90", "other active", "quiet"]
limit = 1000.0 * ys.max()

# 1 -------------------------------------------------------------
f6 = feats["short"][..., 5]  # share of the six months before with deaths
pos = ys > 0
print(
    "1. recorded history: months with deaths, by number of the six months before that had deaths"
)
for k in range(7):
    sel = pos & (np.abs(f6 * 6 - k) < 0.1)
    allk = np.abs(f6 * 6 - k) < 0.1
    print(
        f"   {k} of 6: cell-months {int(allk.sum()):8d}, share with deaths {pos[allk].mean():.3f}, "
        f"mean ln(deaths) when deaths {np.log(ys[sel]).mean():.2f}, median deaths {np.median(ys[sel]):.0f}"
    )


def oracle(st):
    return world.params(st.W)


truth = S.rollout(
    oracle, "A", st_end, 150, np.random.default_rng(seed + 1), groups, limit, gate="soft"
)


class Frozen(S.State):
    def copy_tiled(self, D):
        st = Frozen((D,) + self.ex.shape)
        st.W[:] = self.W
        st.ex[:] = self.ex
        st.ep[:] = self.ep
        st.en[:] = self.en
        return st

    def push(self, x):
        self.W = np.concatenate(
            [x[..., None], self.W[..., :-1]], axis=-1
        )  # long-memory inputs not updated


for memory in ("short", "long"):
    pred = S.train("A", feats[memory], ys, seed, memory=memory, epochs=16)
    p0, m0, s0 = pred(st_end)
    # 2 ---------------------------------------------------------
    W = st_end.W
    n = (W > 0).sum(-1)
    typ = W.sum(-1) / np.maximum(n, 1)
    filled = S.State(st_end.ex.shape)
    filled.W = np.where(W > 0, W, typ[:, None])
    filled.ep = np.ones_like(st_end.ep)
    lvl = st_end.en / (st_end.ep + 1e-6)
    filled.ex = lvl.copy()
    filled.en = lvl.copy()
    p1, m1, s1 = pred(filled)
    print(
        f"\n2. model A/{memory}: cells with gate >= 0.5 at the origin; change when every remembered month has deaths at the cell's own typical size"
    )
    for gi in range(3):
        idx = groups[gi]
        idx = idx[(p0[idx] >= 0.5) & (n[idx] > 0)]
        if idx.size == 0:
            continue
        print(
            f"   {gn[gi]:12s}: cells {idx.size:3d}; months with deaths of last 12, median {np.median(n[idx]):.0f}; "
            f"centre m before {np.median(m0[idx]):.2f} -> after {np.median(m1[idx]):.2f} (median change {np.median(m1[idx] - m0[idx]):+.2f}); "
            f"gate before {np.median(p0[idx]):.2f} -> after {np.median(p1[idx]):.2f}"
        )
    # 3 ---------------------------------------------------------
    if memory == "long":
        fz = Frozen(st_end.ex.shape)
        fz.W = st_end.W.copy()
        fz.ex = st_end.ex.copy()
        fz.ep = st_end.ep.copy()
        fz.en = st_end.en.copy()
        for gate in ("thr", "soft"):
            for st0, lab in (
                (st_end, "long-memory inputs updated by fed-back samples"),
                (fz, "long-memory inputs HELD at the origin"),
            ):
                r = S.rollout(
                    pred, "A", st0, 40, np.random.default_rng(seed + 7), groups, limit, gate=gate
                )
                print(
                    f"\n3. model A/long, gate {'threshold 0.5' if gate == 'thr' else 'Bernoulli (diagnostic)'}, sample fed back, {lab}"
                )
                for gi in range(4):
                    print(
                        f"   {gn[gi]:12s} level fc/true "
                        + " ".join(
                            f"{r['level'][h - 1, gi] / truth['level'][h - 1, gi]:5.2f}"
                            for h in S.REPORT
                        )
                        + " | >1000 fc/true "
                        + " ".join(
                            f"{r['exc'][h - 1, gi, 2]:.3g}/{truth['exc'][h - 1, gi, 2]:.3g}"
                            for h in S.REPORT
                        )
                        + " | med m "
                        + " ".join(f"{r['med_m'][h - 1, gi]:.2f}" for h in S.REPORT)
                    )
