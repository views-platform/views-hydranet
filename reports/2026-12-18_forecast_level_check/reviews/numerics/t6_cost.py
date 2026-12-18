# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Test 6: cost on a 360 x 720 grid with 3 kinds of violence (777,600 cells), CPU."""

import time, sys
import torch
import lnproto as L

H, W, C = 360, 720, 3
torch.manual_seed(0)
raw32 = torch.stack(
    [torch.empty(1, H, W, C).uniform_(-20, 3), torch.empty(1, H, W, C).uniform_(0.2, 4.0)], dim=-1
)  # [1,H,W,C,2]
y = torch.zeros(1, H, W, C)
npos = 2600  # about 1 in 300 cells has y >= 1
idx = torch.randperm(H * W * C)[:npos]
y.view(-1)[idx] = torch.floor(torch.exp(torch.empty(npos).uniform_(0, 9)))
target = torch.log1p(y)


def best(fn, reps=7):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts) * 1e3


def logpmf_all(fn, dt):
    p = L.activate(raw32.to(dt))
    m, s = p[..., 0], p[..., 1]
    ys = torch.where(y >= 1, y, torch.ones_like(y)).to(dt)
    return lambda: fn(m, s, ys)


def nll_page_like(fn, dt, grad):
    def run():
        raw = raw32.to(dt).clone().requires_grad_(grad)
        p = L.activate(raw)
        m, s = p[..., 0], p[..., 1]
        yy = torch.round(torch.expm1(target.to(dt)))
        pos = yy >= 1
        ys = torch.where(pos, yy, torch.ones_like(yy))
        loss = torch.where(pos, -fn(m, s, ys), torch.zeros_like(m)).sum() / pos.sum()
        if grad:
            loss.backward()

    return run


def nll_gathered(fn, dt, grad):
    def run():
        raw = raw32.to(dt).clone().requires_grad_(grad)
        p = L.activate(raw)
        yy = torch.round(torch.expm1(target.double()))
        pos = yy >= 1
        pp = p[pos].double()
        loss = (-fn(pp[:, 0], pp[:, 1], yy[pos])).sum() / pos.sum()
        if grad:
            loss.backward()

    return run


for threads in (torch.get_num_threads(), 1):
    torch.set_num_threads(threads)
    print(
        f"=== {threads} CPU thread(s); grid {H} x {W} x {C} = {H * W * C} cells; {npos} cells with y >= 1; milliseconds, best of 7"
    )
    for form, pf, sf in (
        ("A", L.page_logpmf_A, L.stable_logpmf_A),
        ("B", L.page_logpmf_B, L.stable_logpmf_B),
    ):
        for name, fn in (("page", pf), ("stable", sf)):
            for dt in (torch.float32, torch.float64):
                with torch.no_grad():
                    t_all = best(logpmf_all(fn, dt))
                t_fb = best(nll_page_like(fn, dt, True))
                print(
                    f"  form {form} {name:6s} {str(dt).split('.')[1]}: log_pmf on every cell {t_all:7.1f} ms | nll + backward, formula on every cell then masked {t_fb:7.1f} ms"
                )
        t_g = best(nll_gathered(sf, torch.float32, True))
        print(
            f"  form {form} stable, float32 head -> float64 only on the {npos} cells with y >= 1: nll + backward {t_g:7.2f} ms"
        )
    with torch.no_grad():
        for dt in (torch.float32, torch.float64):
            p = L.activate(raw32.to(dt))
            m, s = p[..., 0], p[..., 1]
            c = L.logpdf_C(m, s, torch.where(y >= 1, y, torch.ones_like(y)).to(dt))
            print(
                f"  form C density {str(dt).split('.')[1]}: every cell {best(lambda: L.logpdf_C(m, s, torch.where(y >= 1, y, torch.ones_like(y)).to(dt))):7.1f} ms"
                f" | continuous A density: {best(lambda: L.stable_logpdf_Acont(m, s, torch.where(y >= 1, y, torch.ones_like(y)).to(dt))):7.1f} ms"
            )
        p32 = L.activate(raw32)
        m32, s32 = p32[..., 0], p32[..., 1]
        g = torch.Generator().manual_seed(1)
        print(
            f"  sample, 1 draw per cell: page A float32 {best(lambda: torch.floor(L.page_sample_A(m32, s32, 1, g))):7.1f} ms | page A float64 {best(lambda: torch.floor(L.page_sample_A(m32.double(), s32.double(), 1, g))):7.1f} ms"
            f" | stable A (float64 inside) {best(lambda: torch.floor(L.stable_sample_A(m32, s32, 1, g))):7.1f} ms"
            f" | B float32 {best(lambda: 1 + torch.floor(L.page_sample_B(m32, s32, 1, g))):7.1f} ms | B float64 {best(lambda: 1 + torch.floor(L.stable_sample_B(m32, s32, 1, g))):7.1f} ms"
        )
        zz = L.stable_sample_A(m32, s32, 1, g)
        print(
            f"  stable A draw on this grid: shape {tuple(zz.shape)}, all finite {bool(torch.isfinite(zz).all())}, smallest {float(zz.min())}, cells with m/s < -30: {int(((m32 / s32) < -30).sum())}"
        )
