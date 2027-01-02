"""Probes of single places that treat counts as if they were log1p values, or that look at one
side only. Each probe calls the package's own function."""

import logging
import warnings

from common import COUNTS, GATES, HORIZON, N_TRAIN, config, made_up_data, volume, work_dir

import numpy as np
import torch

import views_hydranet.train.training_engine as engine
from views_hydranet.utils.hydranet_inference import HydraNetInference
from views_hydranet.utils.training_forensics import TrainingForensics
from views_hydranet.utils.training_support import largest_training_values, refuse_forecast_beyond

cfg = config("identity")
_, _, scaler, handler = volume(made_up_data(), cfg)
largest = largest_training_values(handler, scaler, targets=COUNTS, train_months=(400, 400 + N_TRAIN - 1))

print("== 1. the size check of ADR-082")
future = handler.slice_time(N_TRAIN, N_TRAIN + HORIZON)


def size_check(value):
    cube = np.zeros((HORIZON, 32, 32, 6, 1), dtype=np.float32)
    cube[5, 3, 3, 1, 0] = value
    vol = future.wrap_predictions(cube, target_names=COUNTS + GATES)
    try:
        refuse_forecast_beyond(vol, largest_in_training=largest, ratio=1000.0, targets=COUNTS, context="probe")
        return "passes"
    except RuntimeError:
        return "refused"


limit = 1000.0 * largest["lr_ged_ns"]
print(f"   largest training value of {COUNTS[1]}: {largest['lr_ged_ns']:g}; limit {limit:g}")
for v in (limit, limit * 1.001, -limit, -1e30):
    print(f"   one cell of {v:.6g}: {size_check(v)}")

print("== 2. the drift message in the forecast loop (limits 100 and 500 in the model's own numbers)")
for t, level in (("identity", 600.0), ("log1p", float(np.log1p(600.0)))):
    c = config(t, n_posterior_samples=1)
    _, _, sc, h = volume(made_up_data(), c)
    model = engine.make(c, torch.device("cpu"))[0]
    for j in (1, 2, 3):  # a network that forecasts exactly 600 deaths in every cell
        head = getattr(model, f"dec_conv4_head{j}_reg")
        head.weight.data.zero_()
        head.bias.data.fill_(level)
    heard = []
    catch = logging.Handler()
    catch.emit = lambda r: heard.append((r.levelname, r.getMessage()))
    log = logging.getLogger("views_hydranet.utils.hydranet_inference")
    log.addHandler(catch)
    logging.disable(logging.NOTSET)
    HydraNetInference(model, c, device="cpu", largest_training_values=largest).generate_posterior_samples(h, origin=N_TRAIN - 1)
    logging.disable(logging.CRITICAL)
    log.removeHandler(catch)
    drift = [x for x in heard if "drift" in x[1]]
    print(f"   {t}: a forecast of 600 deaths in every cell gives {len(drift)} drift messages in {HORIZON} months", drift[:1])

print("== 3. the RMSLE of the training forensics")
f = TrainingForensics(config("identity", diagnostic_visualizations=True))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    y = np.array([0.0, 3.0, 20.0])
    print("   estimates 0.5, 2, 15:", f._calculate_reg_metric("rmsle", y, np.array([0.5, 2.0, 15.0])))
    print("   the same with one estimate of -1.5:", f._calculate_reg_metric("rmsle", y, np.array([-1.5, 2.0, 15.0])))

print("== 4. the saved arrays and the picture")
for npz in sorted((work_dir("identity") / "reports").rglob("*.npz"))[:1]:
    a = np.load(npz)
    print("   units text:", a["units"].item())
    print("   largest y_reg:", a["y_reg"].max(), " forecast row equals gate x body:",
          np.allclose(a["y_hat_forecast"], a["y_hat_cls"] * a["y_hat_reg"]), " equals body:",
          np.allclose(a["y_hat_forecast"], a["y_hat_reg"]))

print("== 5. precision: log1p and back in float32, and counts in float32")
n = np.arange(0, 220_001, dtype=np.float32)
print("   counts 0..220000 exact in float32:", bool((n.astype(np.int64) == np.arange(220_001)).all()),
      "; largest error of expm1(log1p(n)):", float(np.abs(np.expm1(np.log1p(n)) - n).max()))
