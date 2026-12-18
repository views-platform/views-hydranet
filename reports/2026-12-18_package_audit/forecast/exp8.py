# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import numpy as np, torch

n = torch.arange(0, 100001, dtype=torch.float32)
back = np.expm1(torch.log1p(n).numpy())
nn = n.numpy()
below = np.flatnonzero(back < nn)
above = np.flatnonzero(back > nn)
print(
    "whole numbers 0..100000: delivered BELOW the drawn value:",
    below.size,
    "| above:",
    above.size,
    "| exact:",
    int((back == nn).sum()),
)
print("first 25 drawn values delivered below themselves:", below[:25].tolist())
for thr in (1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 5000, 10000):
    print(
        f"  drawn {thr}: delivered {back[thr]!r}  -> (delivered >= {thr}) is {bool(back[thr] >= thr)}; int(delivered) = {int(back[thr])}"
    )
print(
    "share of 1..1000 where int(delivered) != drawn:",
    float(np.mean(back[1:1001].astype(np.int64) != nn[1:1001].astype(np.int64))),
)
print("0 stays 0:", back[0] == 0.0)
