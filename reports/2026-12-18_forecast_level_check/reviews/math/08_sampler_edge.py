# ruff: noqa  (reviewer script, kept as run; see ../../LOGNORMAL_SIZE_PART_math.md)
"""Form A sampler: how often does z land below 1 (so floor gives 0), in float32 and float64; and a form that cannot."""

import torch


def run(dtype, m, s, n=20_000_000, reps=10):
    g = torch.Generator().manual_seed(1)
    m_ = torch.tensor(m, dtype=dtype)
    s_ = torch.tensor(s, dtype=dtype)
    below = infs = below2 = infs2 = 0
    for _ in range(reps):
        U = torch.rand(n, generator=g, dtype=dtype)
        logS1 = torch.special.log_ndtr(m_ / s_)
        V = torch.exp(torch.log(U) + logS1)
        z = torch.exp(m_ - s_ * torch.special.ndtri(V))  # page pseudocode
        below += int((z < 1).sum())
        infs += int(torch.isinf(z).sum())
        # same draw written as a difference: t = s*(w(V) - w(S1)), w = -ndtri ; z = exp(t)
        t = s_ * (torch.special.ndtri(torch.exp(logS1)) - torch.special.ndtri(V))
        z2 = torch.exp(t)
        below2 += int((z2 < 1).sum())
        infs2 += int(torch.isinf(z2).sum())
    N = n * reps
    print(
        f"  {str(dtype):14s} m={m:7.2f} s={s:5.2f}: page form: z<1 in {below} of {N:.0e} draws ({below / N:.1e} per draw), infinite {infs} ({infs / N:.1e}) | difference form: z<1 {below2}, infinite {infs2}"
    )


for dt in (torch.float32, torch.float64):
    for m, s in ((-2.67, 2.86), (-18.05, 4.89), (3.0, 1.0)):
        run(dt, m, s)
