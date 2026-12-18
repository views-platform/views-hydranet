# ruff: noqa  (auditor script, kept as run; findings are in the GitHub issues of 2026-12-18)
import numpy as np

bad = {}
ids = np.arange(1, 259201, dtype=np.float32)
for S in (1, 3, 5, 6, 7, 10, 12, 16, 20, 24, 32, 48, 50, 64, 100, 128, 200, 256, 500, 1000):
    a = np.repeat(ids[:, None], S, axis=1)  # [cells, S] like the watermark [T,H,W,1,S]
    m = np.mean(a, axis=-1)
    md = np.median(a, axis=-1)
    bad[S] = (
        int((m != ids).sum()),
        int((m.astype(np.int32) != ids.astype(np.int32)).sum()),
        int((md != ids).sum()),
    )
print("S: (cells where mean != id, cells where int(mean) != id, cells where median != id)")
print(bad)
# mean over draws of counts in float32: overflow / precision
x = np.array([[3e38, 3e38, 0, 0]], dtype=np.float32)
with np.errstate(over="ignore"):
    print("float32 mean of two 3e38 draws and two zeros:", np.mean(x, axis=-1))
# 5D layout as in the cube: [T,H,W,C,S] contiguous over S
a = np.full((2, 4, 4, 3, 100), 259199, dtype=np.float32)
print(
    "5D mean over S exact:",
    bool((np.mean(a, axis=-1) == 259199).all()),
    float(np.mean(a, axis=-1).flat[0]),
)
