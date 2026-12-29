# Step 0a: audit of the code that handles batch normalisation

29 December 2026. Done by an independent helper with a clean context, read-only, on tag v0.3.1
(the version that trained the December models). Everything below is **Read** from its report
unless marked otherwise; file and line numbers are v0.3.1's.

Note on the versions: the branch `research/baseline-scorecard`, where this report lives, carries
package code from before 0.3.1. The measurements of 29 December in `unet-lab` loaded 0.3.1 weights
with that older code. **Checked** by me: the differences in the network files between the two are
in how weights start and how dropout masks are drawn, not in the forward pass, so those
measurements stand. The helper found the batch normalisation logic the same in both.

## No defect found

- Every forward pass with the batch normalisations in training mode either should update the saved
  averages or is guarded (`training_engine.py:776`, `:1557`, `:1077`, `:1367-1449`, `:1580`).
- The saved averages of a finished model are the equal-weight average over the recomputation after
  training: 30 windows of 335 months; `num_batches_tracked` is 10,050 on all 15 layers of the
  saved copper_kettle model.
- A forecast runs in evaluation mode (`hydranet_inference.py:575`); nothing puts a batch
  normalisation back into training mode; one window and one month per call everywhere.
- Loading restores the saved averages exactly.

## Works as designed, and the design plausibly harms the forecast

1. **Trained with the statistics of the window-month at hand, forecast with fixed averages.** The
   weights were never trained under the normalisation the forecast applies. Measured by the
   helper on the saved copper_kettle weights (16 windows of its own, one model): in state-based
   cells with 100-999 deaths the forecast mode gives 17% more than the training mode, and 16% more
   at 1,000+. That agrees with the 0.78 to 0.82 measured in `unet-lab` the same day.
2. **The saved averages never see forecast conditions.** Forecast months 2 to 36 feed back draws on
   the whole map; training and the recomputation always feed recorded data. Effect not measured
   and not measurable on the laptop.
3. **The recomputation uses the first lessons' window thresholds** (`training_engine.py:1559`,
   `curriculum.py:79-113`). With copper_kettle's settings that is a ratio of 0.665: a cell needs
   deaths in 207 (sb) / 71 (ns) / 154 (os) of 336 months, and 9 / 9 / 5 cells in the world
   qualify. Lessons 226 to 300 use a ratio of 0.05: 1,389 / 1,034 / 714 cells. The effect at the
   layers is small: the variance on late-training windows is 0.85 of the saved one at the first
   layer and 0.96 to 1.07 at the others checked.
4. **Most layers normalise over fewer than 1,024 cells.** After the two poolings, 7 layers see 256
   cells and the middle layer 64, of which 28 touch the zero padding. Effect not measured.
5. The plots made during training use averages of roughly the last 20 months of one window. They
   show neither training behaviour nor the finished model. Diagnostics only.

## The helper's own reading

In training mode, state-based cells with 1,000 or more deaths get a body mean of about 15 against
about 1,800 recorded. Switching between the two kinds of statistics moves that by about 16%. So
nothing in how the saved averages are handled explains a factor of 100. What a network trained
without the window's statistics would learn is not something this audit can say; the battery's
training runs are for that.

## What it adds to the battery

- Point 2 is a new suspicion that forecast month 1 cannot test. It belongs to the question of the
  36-month forecast, after the battery.
- Point 4 is a reason more to expect a difference between "batch" and the two replacements.
- Arm B' of step 1 covers point 3.

## An incident during the audit

The helper's calculations used about 7 GB twice (16:20 and 16:22), and the laptop's memory guard
closed two browser tab processes and the helper's own process. No file was changed.
