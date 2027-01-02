# Pictures for the counts trial (#871)

The package's own pictures assume that the death counts were logged. These two scripts draw
truthful pictures from the files a run saves. They do not change the package.

## How the colours work (both scripts)

- The colour follows sign(x) * log(1 + |x|) of the number of deaths. The colour bar is labelled
  in deaths.
- Zero is white. Above zero is red. Below zero is blue. A value below zero is not removed.
- Black means the value is not a finite number.
- Read the text above each panel: sum, largest and smallest value in deaths. A map that looks
  almost white can still hold thousands of deaths.

## Forecast maps

    PYTHONPATH=. conda run --no-capture-output -n views-hydranet-env python \
        reports/2027-01-02_counts_trial/pictures/draw_forecast.py \
        <predictions folder> <recorded parquet> <out dir> [--origin i]

- `<predictions folder>` is `data/generated/predictions_<run type>_<time>` of the model (unpack it
  first if it is an archive). `--origin 0`, the default, is the first start month.
- One picture per violence type: recorded on the left, forecast on the right, at forecast months
  1, 12, 24 and 36. All panels of a picture share one colour scale.
- The forecast is the mean over the passes saved in `y_pred.npy`.
- Grey is outside the cells that were forecast.
- The script stops if a forecast cell has no recorded value. It never counts it as zero.
- A single cell is very small on a world map. Open the picture at full size and zoom in.

## Training pictures

    PYTHONPATH=. conda run --no-capture-output -n views-hydranet-env python \
        reports/2027-01-02_counts_trial/pictures/draw_training.py \
        <biopsy npz file or folder> <out dir> --scale counts|log1p

- `--scale` must say what the run fed in. The note saved inside the arrays says "log1p counts"
  in every run, so the script ignores it.
- One picture per saved file and violence type. Channels 0, 1, 2 are taken to be state-based,
  non-state and one-sided violence, the order in the config.
- Rows: recorded deaths, the body's estimate, the package's "forecast" row, then the recorded
  yes/no and the gate's probability (both on a linear scale).
- For a point body, the package's "forecast" row is the gate times the body. A run's forecast is
  the body alone. Read the body row.
- The arrays are small crops of the map and carry no land outline, so nothing is grey.

## Tests

    PYTHONPATH=. conda run --no-capture-output -n views-hydranet-env python -m pytest \
        reports/2027-01-02_counts_trial/pictures/test_pictures.py

## The histogram column

The forecast picture has a third column. For each forecast month it shows how many cells there are
at each size, for the cells that are NOT exactly zero: recorded as the grey area, forecast as the
black line. Both use the same bins, the size axis is the same as the colour scale of the maps
(ticks in deaths), and the number of cells is on a logarithmic axis. The legend gives how many
cells are not zero in each.

`--what body|gate|forecast` is required and is written into the title, so a picture always says
which of the three it shows.

## The cell-by-cell column

The histogram says whether the sizes are right. It cannot say whether they are in the right cells.
The fourth column does that: one dot is one cell. Across is what was recorded in the cell, up is
the saved value for the same cell. A dot on the diagonal has the right size. A dot below it is too
low. Cells with no recorded deaths are in the grey strip at the left; a dot high in that strip is a
value in a cell where nothing was recorded. A cell with none recorded and a value of exactly zero
gets no dot. Both axes are the size axis of the maps, with ticks in deaths.
