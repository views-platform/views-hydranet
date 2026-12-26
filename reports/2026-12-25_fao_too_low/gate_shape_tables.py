"""The numbers of GATE_AS_P.md sections 3 to 5, computed, not simulated.

    python gate_shape_tables.py

For a negative binomial with mean m and shape r: the gate's value g = P(deaths) and its logit z,
how the mean reacts to z and to r when the pair (z, r) is what a network gives, and how much one
observation says about z as a count and as "deaths or none". The information matrices are exact
sums over the counts (autograd for the scores), in (log mean, r) and in (z, r).
"""

import numpy as np
import torch
from gate_shape_simulation import log_likelihood, x_of_gate, x_of_mean


def information(form, a, r, top):
    """2 x 2 Fisher information of one observation in (a, r); a is log mean or the logit z."""
    y = torch.arange(0, top, dtype=torch.float64)
    a = torch.full_like(y, a, requires_grad=True)
    r = torch.full_like(y, r, requires_grad=True)
    x = x_of_mean(torch.exp(a), r) if form == "mean" else x_of_gate(a, r)
    ll = log_likelihood(x, r, y)
    da, dr = torch.autograd.grad(ll.sum(), (a, r))
    w = torch.exp(ll.detach())
    if abs(float(w.sum()) - 1) > 1e-9:
        raise ValueError("the sum over the counts does not reach 1")
    return np.array([[float((w * u * v).sum()) for v in (da, dr)] for u in (da, dr)])


def main():
    print("mean of the negative binomial for a chance of deaths g and a shape r")
    for r in (0.25, 0.5, 1.0, 2.0, 5.0):
        row = [r * np.expm1(-np.log1p(-g) / r) for g in (0.5, 0.9, 0.99, 0.999)]
        print(
            f"  r {r:>4}: "
            + "  ".join(f"g {g}: {v:,.4g}" for g, v in zip((0.5, 0.9, 0.99, 0.999), row))
        )
    print("\nper cell with mean m and shape r")
    print("  m, r | g | z | d log m / d z | d log m / d log r | information on z: count / yes-no")
    print("  | corr of the errors in (z, r) | in (log m, r)")
    for r in (0.5, 2.0):
        for m in (0.1, 1.0, 10.0, 100.0, 1000.0):
            p = r / (r + m)
            x, none = -np.log(p), p**r
            g = 1 - none
            z = np.log(g) - r * np.log(p)
            dz, dr = g / (r * (1 - p)), 1 - x / (1 - p)
            ratio = g / (r * (1 - p) * none)
            top = int(60 * (m + 1) * max(1, 1 / r)) + 200
            iz = information("gate", z, r, top)
            im = information("mean", np.log(m), r, top)
            cz = -iz[0, 1] / np.sqrt(iz[0, 0] * iz[1, 1])
            cm = -im[0, 1] / np.sqrt(im[0, 0] * im[1, 1])
            check = iz[0, 0] / (g * g / (r * (1 - p)))
            print(f"  {m:>6}, {r} | {g:.6f} | {z:6.2f} | {dz:5.2f} | {dr:6.2f} | {ratio:10,.1f} "
                  f"| {cz:+.3f} | {cm:+.3f} | closed form / sum {check:.6f}")  # fmt: skip


if __name__ == "__main__":
    main()
