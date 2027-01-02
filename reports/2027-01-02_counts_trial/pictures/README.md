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

## The zero column and the histogram column

In both, grey is the recorded and black is the saved value, and the height is a number of cells.
"Zero" means less than half a death either side of zero, so that a body that says 0.03 counts as
zero.

- The zero column: how many cells are zero. The recorded is a grey bar, the saved value a black
  outline on top of it. The legend gives both numbers.
- The histogram column: how many cells there are at each size, for the cells that are NOT zero:
  recorded as the grey area, the saved value as the black line. Both use the same bins, the size
  axis is the same as the colour scale of the maps (ticks in deaths), and the number of cells is on
  a logarithmic axis. The legend gives how many cells are not zero in each.

`--what body|gate|forecast` is required and is written into the title, so a picture always says
which of the three it shows.

## The size table

The histogram says whether the sizes are right. It cannot say whether they are in the right cells.
The last column does that. Every cell is counted once, by two things: its recorded deaths (across)
and its saved value (up), each put in a size group: 0, 1-2, 3-9, 10-99, 100+. "0" means less than
half a death either side of zero; a value goes to the group of its nearest whole number. A row
"below 0" appears only when a value is at or below minus half a death.

- The number in a square is the number of cells.
- The shade is the share of the column: of all cells with that many recorded deaths, the share
  whose saved value is in this square. The share is printed under the number.
- Under each column is its number of cells: what the framed square would hold if every one of
  them had the right size.
- The framed squares are "right size group". If every cell is in the right group, the framed
  squares are dark at 100% and all others are white.
- The bottom row is deaths recorded where the value is zero. The left column is a value where
  nothing was recorded. In the left column the shade hardly shows, because it has some 64,000
  cells; read the numbers there.

"Right" means the right group, not the right number: 10 for a cell with 99 is in the framed
square. Cells whose value is not finite are left out of the table; the map title counts them.
