"""The evaluation sheet: one picture of what a run forecast against what was recorded.

    python -m views_hydranet.evaluation_sheet <predictions folder> <recorded parquet> <out dir> \
        --what body|forecast [--origin i]

One picture per violence type and start month. Each row is a forecast month and holds a map of the
recorded deaths, a map of the saved values, the number of cells that are zero, a histogram of the
cells that are not zero, and a table of cells by recorded size and the value's size. How to read
it: `docs/guides/evaluation-sheet.md`.

The three parts, in the order the data passes through them:

- `saved_run`  what enters: the files a run saved, and the recorded deaths for the same cells.
- `measures`   what is computed: plain numbers from arrays. No files, no plotting.
- `drawing`    what is produced: the picture. The only part that needs matplotlib.

Nothing is imported here, so importing this package does not import matplotlib.
"""
