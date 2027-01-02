# The evaluation sheet

One picture of what a run forecast against what was recorded, for one violence type and one start
month. It is drawn after a run, from the files the run saved. The run itself does not draw it.

```
python -m views_hydranet.evaluation_sheet <predictions folder> <recorded parquet> <out dir> \
    --what body|forecast [--origin i]
```

- `<predictions folder>` is the `predictions_<run type>_<time>` folder of a run.
- `<recorded parquet>` is the file of recorded deaths the run was given.
- `--origin i` picks the start month; 0 is the first.
- It writes `sheet_<what>_origin<i>_<target>.png`, one per violence type.
- It needs the `viz` extra: `pip install views-hydranet[viz]` (matplotlib and pyarrow).

## Say what the saved values are

`--what` is required. The saved `lr_*` values are the **body** alone when the run has
`forecast_composition: self_zeroed`, and the **full forecast** otherwise. The files do not say
which, so the person who draws the sheet states it, and it is written into the title, the labels
and the file name.

There is no sheet for the **gate** yet (issue #880). The gate is a chance of deaths, not a number
of deaths, so it needs its own form. `--what gate` is refused, so that no picture of `lr_*` values
is ever titled "gate".

## Samples

A run can save one value per cell and month, or many samples. The sheet draws **the mean over the
samples** of each cell and month, whatever their number, and the title says so ("mean of 128
samples", or "one sample"). This was agreed with the owner on 2 January 2027.

A mean over many samples is smoother than any single sample: it has fewer cells that are zero and
fewer very large cells. So the zero column and the histogram describe the mean, not the spread of
the samples.

## How to read it

Each row is one forecast month: 1, 12, 24 and 36. A run that is shorter than 36 months gets the
rows it reaches. In every panel
**grey is the recorded and black is the saved value**.

**The two maps.** Recorded deaths at the left, the saved values at the right, on one colour scale
for the whole sheet. Zero is white, above zero red, below zero blue. A value that is not finite is
black. Grey is outside the land cells of the run. A value below zero is drawn as it is; nothing is
clipped or removed. Every cell has exactly its own colour: neighbouring cells are not blended, so
one large cell alone is as dark as the colour bar says. The line over each map gives the sum, the
largest and the smallest value.

**Cells that are zero.** How many cells are zero: the recorded as a grey bar, the saved value as a
black outline on top of it. The two numbers are in the legend. "Zero" means less than half a death
either side of zero, here and in the two panels to its right, so that a body that says 0.03 counts
as zero.

**Cells that are not zero, by size.** How many cells there are at each size: the recorded as the
grey area, the saved value as the black line. It answers: does the run give the right number of
cells of each size? It cannot say whether they are the right cells.

**Where the cells of each column went.** Every cell is counted once, by two things: its recorded
deaths (across) and its saved value (up), each in a size group: 0, 1-2, 3-9, 10-99, 100+. A value
goes to the group of its nearest whole number. A row "below 0" appears only when a value is at or
below minus half a death.

- The number in a square is the number of cells.
- The shade is the share of the column: of all cells with that many recorded deaths, the share
  whose saved value is in this square. The share is printed under the number. It says "100%" only
  when every cell of the column is there; 64,469 of 64,519 is printed as ">99%". In the same way
  "<1%" is some cells, and "0%" is none.
- Under each column is its number of cells: what the framed square would hold if every one of them
  had the right size.
- The framed squares are "right size group". If every cell is in the right group, the framed
  squares are dark at 100% and all others are white.
- The bottom row is deaths recorded where the value is zero. The left column is a value where
  nothing was recorded.

Three limits of the table:

- "Right" means the right group, not the right number: 10 for a cell with 99 is in a framed square.
- In the left column the shade hardly shows, because it has some 64,000 cells. Read the numbers.
- Cells whose value is not finite are left out; the line over the map counts them.

## What stops the drawing

- A folder of saved values that is missing or empty, or whose rows do not match its identifiers.
- A month that is missing between the first and the last saved month.
- A cell that is saved twice in one month.
- A forecast cell with no recorded value, a missing one, or more than one. It is never counted as
  zero.
- A recorded value that is below zero or not finite.

One thing the files cannot show: if a run did not save its first forecast month, the second is
taken for the first.

## The code

`views_hydranet/evaluation_sheet/`, in the order the data passes through it: `saved_run.py` reads
the files into arrays, `measures.py` computes the numbers from arrays, `drawing.py` draws them.
Arrays only: the parquet file is read with pyarrow into numpy. There is no pandas and no geopandas
in it, and a test draws the sheets with both blocked.
