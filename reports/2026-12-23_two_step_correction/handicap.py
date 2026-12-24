"""What each arm costs on a forecast that is already right, so nothing should change (PLAN.md 10).

    python handicap.py

Prints the change in fair CRPS in percent, mean and standard error over 4 made-up forecasts, for
several true chances of deaths. Above 0 is a cost of the method itself.
"""

import numpy as np
from sizes import METHODS, fair_crps_of_sizes, redraw

S, CELLS, REPEATS = 16, 150_000, 4


def costs(low: float, high: float, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    chance = rng.uniform(low, high, CELLS)
    size = np.exp(rng.normal(1.5, 0.8, CELLS))[:, None]
    shape = (CELLS, S + 1)
    x = np.where(rng.random(shape) < chance[:, None], np.ceil(size * rng.exponential(1, shape)), 0)
    draws, y = x[:, :S], x[:, S]  # the recorded value is one more draw: the forecast is right

    def crps(d):
        return fair_crps_of_sizes(np.sort(d, axis=1), np.full(CELLS, S), y).mean()

    has_own = (draws > 0).any(axis=1)
    pairs, opened = (y > 0) & has_own, y[(y > 0) & ~has_own]
    made = {"chance": redraw(draws, chance, opened, rng)}
    for name, fit in METHODS.items():
        made[f"size_{name}"] = fit(draws[pairs], y[pairs], rng).correct(draws)
        made[f"chance_size_{name}"] = redraw(made[f"size_{name}"], chance, opened, rng)
    return {arm: 100 * (crps(d) / crps(draws) - 1) for arm, d in made.items()}


if __name__ == "__main__":
    for low, high in ((0.05, 0.05), (0.1, 0.1), (0.25, 0.25), (0.2, 0.7)):
        runs = [costs(low, high, seed) for seed in range(REPEATS)]
        print(f"chance {low} to {high}")
        for arm in runs[0]:
            values = np.array([r[arm] for r in runs])
            print(f"  {arm:14s} {values.mean():+.1f} +- {values.std(ddof=1) / REPEATS**0.5:.1f}")
