# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import torch, math
from views_hydranet.distributions.nb_core import NBCore


def ref(mu, th, y):  # float64 closed form
    mu, th, y = (torch.tensor(v, dtype=torch.float64) for v in (mu, th, y))
    return (
        torch.lgamma(y + th)
        - torch.lgamma(th)
        - torch.lgamma(y + 1)
        + th * torch.log(th / (th + mu))
        + y * torch.log(mu / (th + mu))
    ).item()


print(
    "float32 NBCore.log_prob against a float64 closed form; d/dmu and d/dtheta from float32 autograd against float64 autograd"
)
print(
    f"{'mu':>8} {'theta':>8} {'y':>6} | {'lp32':>12} {'lp64':>12} | {'dmu32':>11} {'dmu64':>11} | {'dth32':>11} {'dth64':>11} | probs32"
)
for th in (1.0, 1e-2, 1e-4, 3.6e-6, 1e-6):
    for mu in (1e-3, 1.0, 30.0, 300.0):
        for y in (0.0, 50.0):
            m = torch.tensor(mu, requires_grad=True)
            t = torch.tensor(th, requires_grad=True)
            lp = NBCore.log_prob(m, t, torch.tensor(y))
            lp.backward()
            m64 = torch.tensor(mu, dtype=torch.float64, requires_grad=True)
            t64 = torch.tensor(th, dtype=torch.float64, requires_grad=True)
            y64 = torch.tensor(y, dtype=torch.float64)
            l64 = (
                torch.lgamma(y64 + t64)
                - torch.lgamma(t64)
                - torch.lgamma(y64 + 1)
                + t64 * torch.log(t64 / (t64 + m64))
                + y64 * torch.log(m64 / (t64 + m64))
            )
            l64.backward()
            p32 = (torch.tensor(mu) / (torch.tensor(mu) + torch.tensor(th))).item()
            flag = (
                " <-- differs"
                if abs(lp.item() - l64.item()) > 0.01 * max(1e-3, abs(l64.item()))
                or abs(m.grad.item() - m64.grad.item()) > 0.05 * max(1e-12, abs(m64.grad.item()))
                else ""
            )
            print(
                f"{mu:8.3g} {th:8.3g} {y:6.0f} | {lp.item():12.5g} {l64.item():12.5g} | {m.grad.item():11.3e} {m64.grad.item():11.3e} | {t.grad.item():11.3e} {t64.grad.item():11.3e} | {p32:.9f}{flag}"
            )
print("torch float32 eps used by clamp_probs:", torch.finfo(torch.float32).eps)
