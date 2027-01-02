# Laptop check of the counts trial, on made-up data (issue #869)

**Acceptance lines 1 to 3 pass: the stop rule is not triggered.** The package at 0d23bf2 trains
and forecasts 36 months with counts in and counts out. Two warnings come with that. The chance of
deaths gets almost none of the training signal. About a third to a half of the memory's gate values
are saturated, before and after training.

"Run" means a script here printed it. "Read in the code" means it was not run.
A tiny made-up model shows the mechanism, not the size on the real map.

## What was used

- Made-up data: 32 x 32 cells, 72 months, the first 36 for training. Mostly zeros, some cells
  1-50, a few in the hundreds and thousands, one cell-month of 200,000 in the third column
  (`lr_ged_os`, one-sided violence). The largest other values are about 16,700 (`lr_ged_sb`),
  1,600 (`lr_ged_ns`) and 3,000 (`lr_ged_os`).
- The network `HydraBNUNet06_LSTM4` with 32 memory channels, windows of 16 x 16 cells, 4 lessons of
  3 windows, random start 42, CPU.
- Three settings are ours and may differ from the pod's: a constant learning rate of 0.001
  (`scheduler: none`, so that four lessons change something), `weighted_bce` with weight 1 for the
  chance of deaths, and no special start for the gate's bias.
- How to run: `LAPTOP_CHECK_OUT=<folder outside the repository> ./run.sh <script> <argument>`.

## Acceptance lines

| # | Line | Counts | `log1p` control | Script |
|---|---|---|---|---|
| 1 | Scaler there and back | PASS, exactly equal | PASS, within rounding (0.016 at most in the float32 volume) | `01_end_to_end.py` |
| 2 | Loss finite, weights change, fixed averages finite | PASS | PASS | `01_end_to_end.py` |
| 3 | 36-month forecast in counts, raw output fed back, values below zero arrive | PASS | PASS (delivers expm1 of the raw output) | `01_end_to_end.py` |
| 4 | The same under `log1p` | | PASS | `01_end_to_end.py log1p` |
| 5 | Training signal per task | measured, below | measured, below | `03_training_signal.py` |
| 6 | Saturated gate values | measured, below | measured, below | `03_training_signal.py` |
| 7 | Example of every saved array file | PASS: one kind exists, copied and listed outside the repository | | `02_copy_example_arrays.py` |

### Line 2: training (run)

- Counts: loss per lesson 6.4e6, 1.63e8, 1.63e8, 1.62e8. It goes up because the later lessons contain
  the cell of 200,000. Largest gradient length before the cut: 15,456. All 145 weight tensors changed.
- `log1p`: loss 780, 604, 431, 378. Largest gradient length 3,081. All 145 changed.
- Smallest and largest measured spread per layer. No value is infinite or not a number, and no
  channel is at the floor.

| Layer | Counts | `log1p` |
|---|---|---|
| `bn_enc_conv0` | 124.7 to 301.5 | 0.258 to 0.419 |
| `bn_enc_conv1` | 0.647 to 1.72 | 0.562 to 0.990 |
| `bn_bottleneck_conv` | 0.491 to 1.51 | 0.521 to 0.947 |
| `bn_dec_conv0_head1_reg` | 0.474 to 0.863 | 0.538 to 0.646 |
| `bn_dec_conv0_head1_class` | 0.499 to 1.16 | 0.522 to 0.670 |
| `bn_dec_conv0_head2_reg` | 0.506 to 1.19 | 0.535 to 0.676 |
| `bn_dec_conv0_head2_class` | 0.462 to 0.926 | 0.546 to 0.692 |
| `bn_dec_conv0_head3_reg` | 0.469 to 0.979 | 0.526 to 0.697 |
| `bn_dec_conv0_head3_class` | 0.464 to 0.969 | 0.525 to 0.683 |
| `bn_dec_conv1_head1_reg` | 0.513 to 0.865 | 0.552 to 0.675 |
| `bn_dec_conv1_head1_class` | 0.494 to 0.896 | 0.556 to 0.721 |
| `bn_dec_conv1_head2_reg` | 0.552 to 0.890 | 0.564 to 0.685 |
| `bn_dec_conv1_head2_class` | 0.532 to 0.821 | 0.544 to 0.680 |
| `bn_dec_conv1_head3_reg` | 0.531 to 0.903 | 0.539 to 0.675 |
| `bn_dec_conv1_head3_class` | 0.508 to 0.865 | 0.534 to 0.684 |

With counts the first layer divides by 125 to 301.

### Line 3: the forecast (run)

- The weights were saved with the package's own function and loaded with its own loader first.
- **Output in counts.** The delivered values equal the body's raw output bit for bit.
- **What is fed back.** In each of the 35 steps the network's input equals its raw output of the month
  before, bit for bit (`hydranet_inference.py:1363` and `:1418`).
- **Values below zero.** As trained: 2 of 221,184 values, both delivered. Forced (50, 500 and 5,000
  subtracted from the three outputs at every step): all 221,184 below zero, all delivered unchanged
  into the `PredictionFrame`, and unchanged after saving and loading it. With
  `evaluation_mode: point` the result is the plain mean of the passes, also below zero.
- **Size.** After four lessons every estimate in months 2 to 36 lies between 0.41 and 1.16, far below
  the recorded counts. Four lessons say nothing about the size of a trained model's estimates.
- Smallest value, largest value and number below zero, per column and forecast month, are printed by
  the script (1,024 cells x 2 passes a month). Counts, months 1, 2, 12, 24, 36:

| Month | `lr_ged_sb` | `lr_ged_ns` | `lr_ged_os` |
|---|---|---|---|
| 1 | 0.444, 2.088, 0 | -0.390, 1.449, 2 | 0.323, 1.824, 0 |
| 2 | 0.467, 1.156, 0 | 0.418, 0.983, 0 | 0.417, 1.100, 0 |
| 12 | 0.467, 1.158, 0 | 0.418, 0.981, 0 | 0.417, 1.100, 0 |
| 24 | 0.467, 1.158, 0 | 0.418, 0.981, 0 | 0.417, 1.100, 0 |
| 36 | 0.468, 1.159, 0 | 0.418, 0.981, 0 | 0.417, 1.100, 0 |

**What the ADR-082 size check compares.** `refuse_forecast_beyond`, `training_support.py:188-199`
(read in the code, and probed with `04_places.py`): for each column separately, the one largest value
of the delivered forecast over all months, cells and passes, in counts, against 1,000 times the largest
recorded value of that column in the training months. It is called after the inversion to counts and
again after the mean over passes (`inference_orchestrator.py:471` and `:488`), so once the 36 months
are finished, never inside them. Above the limit, or not a number: refused. **The smallest value is
not looked at:** one cell of -1e30 passes (run).

In the `log1p` control 52,633 of 221,184 values are below zero without any forcing, and all arrive
(down to -0.85 deaths). Forcing it with a small push (-0.2, -0.3, -0.4, and before that -1, -2, -3) made
this tiny network diverge over the 36 months. The package refused both forecasts (409 and 7,203 values not
finite after the inversion). So the control has no forced run.

## Line 5: who gets the training signal (run)

Gradient with respect to the shared weights, one window, network before training. "Share" is the
length of one task's gradient divided by the sum of the six lengths. "After the cut" is the length
after the gradient of all weights is cut to 1 (`training_engine.py:2058`).

| Task | Counts, with 200,000: length, share, after | Counts, without: length, share, after | `log1p`, with: length, share, after | `log1p`, without: length, share, after |
|---|---|---|---|---|
| size, `lr_ged_sb` | 5,659, 49.0%, 0.448 | 2,190, 86.8%, 0.543 | 119, 17.9%, 0.126 | 119, 15.5%, 0.111 |
| size, `lr_ged_ns` | 1,686, 14.6%, 0.133 | 101, 4.0%, 0.025 | 156, 23.5%, 0.165 | 198, 25.9%, 0.186 |
| size, `lr_ged_os` | 4,151, 36.0%, 0.328 | 208, 8.3%, 0.052 | 273, 41.3%, 0.290 | 320, 41.8%, 0.299 |
| chance, `by_sb_best` | 16.3, 0.14%, 0.0013 | 7.4, 0.29%, 0.0018 | 44.8, 6.8%, 0.048 | 48.1, 6.3%, 0.045 |
| chance, `by_ns_best` | 12.4, 0.11%, 0.0010 | 7.7, 0.31%, 0.0019 | 26.4, 4.0%, 0.028 | 30.9, 4.0%, 0.029 |
| chance, `by_os_best` | 13.8, 0.12%, 0.0011 | 8.0, 0.32%, 0.0020 | 43.3, 6.5%, 0.046 | 50.0, 6.5%, 0.047 |
| all weights, before the cut | 12,643 | 4,035 | 942 | 1,069 |
| multiplied by | 0.000079 | 0.00025 | 0.0011 | 0.00094 |

After four lessons the shares in counts are about the same: 59%, 14%, 27% and 0.28% for the three chances
together with the giant; 87%, 3.9%, 7.8% and 0.96% without.

**The hypothesis is half right.**

- Right: the chance of deaths gets almost nothing. Its three parts together are 0.4% (with) and 0.9%
  (without) of the summed lengths, against 17% in `log1p`.
- Wrong here: the column with the 200,000 does not take nearly all of the gradient. It has 99.4% of the
  loss and 36% of the summed lengths. The gradient of `lr_ged_sb` also rises in that window,
  from 2,190 to 5,659. A likely reason, not tested: 200,000 is also an input the next month.
- Without the giant, one column does take nearly all of it: `lr_ged_sb`, the column with the largest
  counts in that window, with 87%. `lr_ged_ns` gets 4%.
- A lesson adds up several windows before the cut, so a window with the giant also outweighs the
  other windows of its lesson (read in the code, `training_engine.py:1876-2063`).
- The optimiser is AdamW (read in the code, `utils.py:198`). It rescales each weight's step by that
  weight's recent gradient sizes. So the size after the cut is not the size of the step. The mix of
  tasks inside each shared weight's gradient is not repaired by it.

## Line 6: saturated gate values of the memory (run)

Share of values above 0.99 or below 0.01 (for the candidate, a tanh: above 0.99 in size). First number:
all cells. Second: cells with deaths in that month.

| Gate | Counts, untrained | Counts, after 4 lessons | `log1p`, untrained | `log1p`, after 4 lessons |
|---|---|---|---|---|
| input, window with the giant | 33.7%, 46.6% | 33.7%, 46.6% | 0.02%, 0.08% | 0.02%, 0.09% |
| forget, with | 34.9%, 47.7% | 34.9%, 47.6% | 0.02%, 0.03% | 0.02%, 0.03% |
| output, with | 34.6%, 46.0% | 34.6%, 45.9% | 0.03%, 0.03% | 0.02%, 0.03% |
| candidate, with | 48.3%, 64.5% | 48.3%, 64.6% | 0.40%, 0.84% | 0.39%, 0.81% |
| input, window without | 37.8%, 50.7% | 37.7%, 50.7% | 0.02%, 0.06% | 0.02%, 0.06% |
| forget, without | 39.4%, 51.2% | 39.4%, 51.2% | 0.04%, 0.07% | 0.03%, 0.07% |
| output, without | 38.7%, 50.2% | 38.7%, 50.1% | 0.04%, 0.10% | 0.04%, 0.08% |
| candidate, without | 52.9%, 66.0% | 53.0%, 66.1% | 0.47%, 0.92% | 0.45%, 0.88% |

The giant cell is not the cause: the window without it is as saturated. The gates read the counts
directly (`HydraBNrecurrentUnet_06_LSTM4.py:611-615` and the three like it), with no fixed average before them.
The made-up data has deaths in 5 to 8% of cell-months. The real map has far fewer, so its share over all
cells will differ.

## Places that treat counts wrongly or look at one side only

None changes a trained weight or a delivered value.

1. `visual_diagnostics.py:1345` (run): the text `units` in every saved `.npz` says log1p counts. With
   counts it is false. The picture's row labels say the same (`:692`, `:693`, `:696`; read in the code).
2. `hydranet_inference.py:1367-1375` (run): the drift message fires when a raw output is above 100
   (warning) or 500 (error "SEVERE ... almost certainly diverging"). Those limits are for log1p values. A
   forecast of 600 deaths gives 35 such errors per pass with counts and none with `log1p`. It only logs.
3. `training_support.py:188-199` (run): the size check has no lower side (above). Under `log1p` a delivered
   value cannot go below -1; with counts it can go to any size below zero.
4. `training_forensics.py:333` and `:335` (`:333` run, `:335` read in the code): RMSLE and MSLE take log1p of
   the raw output. An estimate below -1 makes the lesson's value not a number. It happened in all four
   lessons of this run, with counts and also with `log1p`. Only the plots use it.
5. `visual_diagnostics.py:1312` (read in the code): the colour scale starts at 0, so every value below zero
   looks like zero in the training picture. The array keeps it.
6. `training_engine.py:1384` (run), with counts and with `log1p`: the picture's forecast row is gate times body.
   The delivered forecast for this body is the body alone.

## What could not be run

- `HydranetManager` and everything in views-pipeline-core around it: fetching data, the partition table,
  the writing of the prediction folders, the emission manifest, the evaluation. The check calls the same
  package functions in the manager's order, from the standardised table to the `PredictionFrame` and its own
  `save` and `load`. The pipeline's conversion to a data frame was not reached. The package itself builds
  none on this path (read in the code, `inference_orchestrator.py:496-580`).
- A GPU, the real map, the real window of 32 x 32, more than four lessons, the warm-up schedule.
- The pod's own config: it was not available here.

## Limits of these numbers (added after an independent review of the scripts, 2 January 2027)

The review found no wrong number and no wrong PASS or FAIL. It found these statements above that
the committed scripts do not support as written:

1. The window "with" and the window "without" the cell of 200,000 deaths are different places of
   the made-up map, with different other values and a different density of deaths. So the two
   columns differ in more than the giant cell. The sentence that the gradient of `lr_ged_sb` "rises
   from 2,190 to 5,659" because of the giant, and its explanation, are NOT shown.
2. "After the cut" uses the cut of ONE window. Training adds three windows before it cuts. So these
   lengths are not what one lesson's step gets.
3. "409 and 7,203 values not finite" in the two pushed `log1p` runs: the committed scripts no longer
   produce these two runs. The numbers are from an earlier version of the script.
4. "RMSLE not a number in all four lessons": no committed script prints it. The saved arrays hold a
   value below -1 in every lesson, which gives that outcome.
5. "The loss goes up because the later lessons contain the giant": not computed. The loss does go
   up; the reason is not shown.
