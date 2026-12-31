# ADR-084: Fixed averages replace batch normalisation

**Status:** Accepted 2026-12-31. Implemented in views-hydranet#865.
**Deciders:** the owner of this repository.
**Builds on:** ADR-057 and ADR-059 (forecasting with dropout on), ADR-081 (a removed setting is refused), ADR-082 (nothing is bounded).
**Ends:** the recalibration of batch normalisation after training (risk register C-184, C-273, C-378; #817).

## Context

Training gives the network one window and one month per call. `nn.BatchNorm2d` in training mode normalises each call with the average and spread of that one window-month. Two things follow:

- A size common to the window is divided away before it reaches the body.
- Forecasting uses saved averages, so it computes something the network was not trained with. The saved averages also needed a repair of their own after every training (C-184).

The experiment of #863 asked whether this keeps the body from the size of the largest cells. Its rules, predictions and refutation were written before the runs. The replacement was `(x - average) / spread` with an average and a spread measured once before training.

**Result** (state-based violence, forecast month 1, 13 test start months, 300 lessons, seeds 42 and 43; cells by deaths in the last known month):

| cells | the estimate with fixed averages, as a multiple of the one with batch normalisation |
|---|---|
| 100 to 999 deaths | 2.0 and 1.9 |
| 1,000 deaths or more | 3.0 and 3.5 |

Batch normalisation was too low on its own training months in both groups, so larger is a step towards the record. Recomputing the saved averages of a trained model did not repair it: the harm is in what the network learns.

## Decision

1. Every normalisation layer of every architecture is `FixedNorm2d`: `(x - mean) / spread * weight + bias` per channel, the same in training and in forecasting. `weight` and `bias` are trained. `mean` and `spread` are saved with the model and never change after they are measured.
2. They are measured once, on the untrained network, before anything reads a loss from it. The windows are 30, spread evenly over the lessons from the first to the last, so from the busiest to the quietest. Augmentations are off. Dropout is on, as in forecasting. Layers are measured in the order a forward pass reaches them, each with the ones before it already fixed.
3. **There is no setting.** `bn_recalibrate`, `bn_recal_windows` and `bn_recal_from` are removed, and a config that names one is refused with the reason.
4. A number that is not finite stops the run before the first lesson. Nothing is bounded or replaced.
5. A model saved with batch normalisation still loads. Its saved statistics become `mean` and `spread`, and it forecasts as it did, because batch normalisation in forecasting computes this same formula.

## What the evidence does not cover

- It was measured on one body: a squared error on the logarithm with no activation on the output. That body is on the branch of the experiment and not in this package. **No body of this package has been trained with fixed averages in a real run.** In short runs on made-up data this code gives bit for bit the weights of the experiment's code, for every body of the package.
- **`mse_softplus_point`, the only squared-error body of this package, is expected to fail under this decision.** With no normalisation it did not train in the same experiment (one seed). In an earlier experiment with the U-Net alone, the same loss and the same softplus with fixed averages died: the raw output went far below 0, where a softplus passes almost no gradient, and the estimate was 0 everywhere (one run of 300 steps). Without the softplus, and nothing else changed, it trained. Batch normalisation hid this. What to do with that body is not decided here.
- A body with a negative binomial and a softplus on its mean trained with fixed averages in that same experiment (one run), and gave the largest cells about 4 times what it gave with batch normalisation, still only 5% of the record.
- Only forecast month 1 was read. Whether forecasts stay stable over 36 months is not known.
- Two seeds. The group of 1,000 or more is 41 pairs of cell and start month, in 20 cells.
- It is not the whole fault. With fixed averages the typical estimate is still 11% and 29% of the record in cells with 1,000 or more, and 27% and 45% in cells with 100 to 999.

So a full training run and a 36-month forecast of a delivered body come before a release that contains this change.

## Alternatives

- **No normalisation at all** (a learned scale and shift). Also larger than batch normalisation, but the gain depended strongly on the seed: 2.5 and 1.2 times in cells with 100 to 999 deaths.
- **Better windows for the recalibration.** No difference in the experiment.
- **A setting that chooses.** Refused: a setting keeps the faulty path alive, and every later change has to serve both.

## Consequences

- New models differ from old ones trained with the same config and seed. Compare models only within one version of the package.
- A config that states `bn_recalibrate` must lose that line when its model moves to this version.
- Measuring costs five passes over 30 windows before training. The pass over 30 windows after training is gone.
- The layers keep their names (`bn_enc_conv0` and so on), and so does the class `HydraBNUNet06_LSTM4`: saved models are read by them.
- An architecture that adds a normalisation layer names it in `NORMALISATION_STAGES`. A layer left out stops training.
- The saved record holds `normalisation_measurement`: the windows, the passes, and per layer the smallest and largest spread and how many channels were nearly constant.
