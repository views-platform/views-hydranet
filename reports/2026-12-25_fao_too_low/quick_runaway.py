"""How often does one cell run away under the log link, by pull-back b and spread theta?

One cell, 36 months, the draw is fed back:  mean_t = exp(d) * (1 + y_{t-1})**b,
y_t ~ negative binomial(mean_t, theta).  d is set so that a draw of 1000 gives a mean of 1000.
Start: 2000 deaths. "Stopped" = any draw above 17.5 million (the limit that stopped pod B).
"""

import numpy as np
from scipy.stats import gamma

PATHS, MONTHS, START, LEVEL, LIMIT = 200_000, 36, 2000.0, 1000.0, 1.7515e7
rng = np.random.default_rng(20261226)
print("chance that one draw is 10 times its mean or more (large mean), by theta:")
for theta in (0.1, 0.3, 1.0, 3.0):
    print(f"  theta {theta}: {gamma.sf(10, theta, scale=1 / theta):.5f}")
print(f"\n{PATHS} paths per row; start {START:.0f}; share of paths stopped within 36 months;")
print("median and 99th percentile of the draw at month 36 among paths not stopped")
for theta in (0.1, 0.3, 1.0, 3.0):
    for b in (0.5, 0.65, 0.8, 0.9, 1.0, 1.1):
        d = np.log(LEVEL) - b * np.log(1 + LEVEL)
        y = np.full(PATHS, START)
        alive = np.ones(PATHS, bool)
        for _ in range(MONTHS):
            mean = np.exp(d + b * np.log1p(y[alive]))
            y[alive] = rng.poisson(rng.gamma(theta, mean / theta))
            alive &= y <= LIMIT
        left = y[alive]
        stopped, top = 100 * (1 - alive.mean()), np.quantile(left, 0.99)
        print(f"  theta {theta:<4} b {b:<4}: stopped {stopped:7.3f}% | ", end="")
        print(f"month 36 median {np.median(left):9.0f}, 99th percentile {top:12.0f}")
