# Which windows the BatchNorm recalibration reads (story D5, #818; issue #753)

Run 2026-12-21 with the package at `development` 8a5cd4b (read only), on one saved December model (`bold_comet`, mixture NB, threshold gate), on the laptop GPU. A second model (`heavy_freighter`) was started and stopped; the owner's rule since 2026-12-21 is that HydraNet runs on land or land_gaul go to a pod, not the laptop.

## Question

After training, the package recomputes the saved BatchNorm statistics from 30 windows. Today these are the first 30 steps of the curriculum, all at intensity ratio 0.665, while the last 75 lessons train at 0.05. Three options:
- a: the first 30 steps (today);
- b: 30 steps spread evenly over the whole curriculum;
- c: the last 30 steps (ratio 0.05).

## Method (`measure.py`)

- The model's training data: months 121 to 562, the 360 x 720 grid.
- For each option, the package's own planner and sampler draw 30 windows. The statistics are recomputed with the package's `train()` in no-grad mode, as `_recalibrate_bn` does.
- Then a 36-month forecast from the end of the data: 4 passes x 4 trajectories.
- Two more forecasts give the scale against which a difference is judged:
  - the statistics saved in the artifact;
  - option a with another seed, which gives other dropout masks and draws.
- There is no truth for these months. This measures how much the choice matters, not which choice is right.

## Result for bold_comet (`results/bold_comet_summary.csv`)

- **Cell by cell, the choice of windows changes the forecast about as much as another seed does.** Mean over land cells of |cell mean under the option − cell mean under a|:
  - state-based, at every step: 0.043 to 0.059 for b, c and the saved statistics, against 0.044 to 0.057 for another seed;
  - non-state and one-sided: the same picture.
  - The one exception is one-sided at step 18: c gives 0.019 against 0.010 for another seed.
- **Gate probabilities move less with any option than with another seed.** In state-based, the mean |difference| is 0.0005 to 0.0007 for b, 0.0013 to 0.0017 for c, and 0.0013 to 0.0014 for another seed.
- **World totals of state-based deaths, as a ratio to option a, at steps 1, 6, 12, 18, 24, 36:**
  - another seed: 1.03, 1.05, 1.04, 1.04, 1.11, 1.01;
  - b: 1.01, 1.05, 1.06, 1.04, 1.06, 1.05;
  - c: 1.09, 1.14, 1.15, 1.18, 1.19, 1.12;
  - saved statistics: 0.99, 1.11, 1.11, 1.04, 1.05, 1.08.
- Non-state and one-sided world totals vary by up to 41% between two seeds, so they say nothing here.
- The recomputed statistics differ from the saved ones by 2.5% to 3.8% (mean relative difference), and option a, redrawn, differs by as much as b or c. The sampling of the windows matters as much as the choice of option.

## Reading

- b is indistinguishable from today's a, by the decision rule set before the measurement: differences small against another seed.
- c raises the state-based world total by 9% to 19%, more than another seed does.
- One model, 16 trajectories per forecast, one comparison seed. Not shown: which option is right. That needs a scored test with truth, on a pod.

## Decision (2026-12-21)

No change in the package now (D6, #819, stays open and tracked). Reasons:
- b changes nothing measurable;
- whether c is better is not known without a scored test;
- the dangerous half of #753, the silent failure, is repaired by D4 (#817).

The owner set the priority on 2026-12-21 to the lognormal test.
