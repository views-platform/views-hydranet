# Reader for all 36 forecast months

`read_36.py` compares the saved forecasts of one evaluation run with the recorded deaths. It does
this for each violence type, each of the 36 forecast months and each start month separately.
Nothing is pooled in `rows.csv`.

## How to run it

From the root of the repository, in the project's Python environment:

```
python reports/2027-01-02_counts_trial/reader/read_36.py <predictions folder> <recorded parquet> <out dir>
python -m pytest reports/2027-01-02_counts_trial/reader -q
```

It needs no graphics card. On a saved run with 13 start months, 64,742 cells and 16 columns per
row it took about 80 seconds and 1.0 GB of memory. If the predictions are in a tar archive, unpack
them first (that run is 13 GB unpacked).

## What it reads

**Predictions folder:** `predictions_<run type>_<timestamp>/`, with one folder per start month and,
inside it, one folder per saved quantity:

```
origin_<i>/lr_sb_best/   the forecast of deaths (also lr_ns_best, lr_os_best)
origin_<i>/by_sb_best/   the chance of deaths, from 0 to 1 (also by_ns_best, by_os_best)
    identifiers.npz      `time` (month) and `unit` (cell id), one entry per row
    y_pred.npy           rows x columns, float32; one row per cell and month
```

For a body that gives a point estimate, each column is one dropout pass
(`n_posterior_samples: 4` gives 4 columns). The estimate is the mean over the columns. The chance
of deaths is also the mean over its columns. If the run was set to save one value only
(`evaluation_mode: point`), there is one column and the single passes cannot be seen.

**The saved values are read as deaths.** The reader undoes no logarithm. The package writes
deaths for every body that estimates deaths. For a ranking body the values are scores, and this
reader must not be used.

For a point body the saved estimate is the body's own output. It is not multiplied by the chance
of deaths and it is not cut off at zero.

**Recorded parquet:** the run's own data file, with `month_id`, `priogrid_id` and the three `lr_`
columns.

Cells are matched by month and cell id, never by position. The reader stops with an error if:

- a forecast cell has no recorded value, in the forecast month or in the last known month;
- a saved value is not a finite number, or a chance is outside 0 to 1;
- a cell does not appear exactly once per month, or there are not 36 consecutive months;
- the chance of deaths is saved for some folders and not for others.

It does not know how many start months there should be. `SUMMARY.md` lists the ones it found.

## What it writes

`rows.csv`: `violence_type`, `forecast_month` (1 to 36), `start_month` (the month id of forecast
month 1), `source`, `statistic`, `value`, `note`. An empty `value` always has a `note`.

`SUMMARY.md`: per violence type, the forecast months as rows, with the median and the smallest and
largest value over the start months.

The three sources:

- `forecast`: the run.
- `copy_last_month`: the recorded deaths of the last known month, the same for all 36 months. The
  last known month is the month before forecast month 1.
- `zero`: zero deaths everywhere.

## The statistics

**In two classes of cells:** 100 to 999 deaths (`_100_999`), and 1,000 or more (`_1000_plus`). The
class is set by the deaths in the **last known month**. The comparison is with the deaths recorded
in the **forecast month**.

- `cells_…`: the number of cells in the class.
- `typical_share_…`: exp of the mean of log(1 + estimate) - log(1 + recorded). 1 means that the
  typical cell gets the recorded level. Every cell counts equally.
- `below_zero_…`: the number of estimates below zero in the class.
- `summed_share_…`: the sum of the estimates divided by the sum of the recorded deaths. The largest
  cells weigh most.

Shares are fractions in `rows.csv` and percentages in `SUMMARY.md`. A class without cells has the
note `no cells` and no value. If no deaths were recorded in the class in the forecast month, the
summed share has the note `recorded sum is zero`.

**Over all cells:**

- `smallest_estimate`, `largest_estimate`: of the estimates (the mean over the columns).
- `smallest_raw_value`, `largest_raw_value`: of the single saved values, before the mean.
- `sum_estimates`, `sum_negative_part`, `estimates_below_zero`: the sum, the sum of only the
  estimates below zero, and how many there are.
- `recorded_sum`, `recorded_largest`: of the recorded deaths in the forecast month.

**If the chance of deaths is saved** (source `forecast` only):

- `brier_chance_of_deaths`: the mean of (chance - event) squared. The event is 1 if any deaths were
  recorded. It uses the saved chance itself, not a share of draws. Lower is better.
- `brier_base_rate`: the same score if every cell gets one constant chance: the share of cells with
  deaths in that same forecast month. That share is known only afterwards, so this is the best
  score that any constant can get.

## The rule for estimates below zero

This rule was written before any run. In the typical share, an estimate below zero counts as zero
deaths, because the logarithm needs it. The number of such estimates is printed beside the share.
Every other statistic uses the estimates as they are, so an estimate below zero lowers the summed
share.
