# Powertrain PENN

Predicts the electrical power of the front and rear traction motors and the
motor-coolant outlet temperatures of the two cooling circuits from measured
vehicle signals at 1 Hz.

## Model

**Electric power.** The physical layer converts measured shaft speed and torque
into mechanical power and then electrical power through a bench-calibrated
efficiency map. The PENN adds a bounded correction to the efficiency used by
that calculation:

```
eta = eta_min + (eta_max - eta_min) * sigmoid( logit[(eta_map - eta_min)/(eta_max - eta_min)] + delta )
P_elec = P_mech / eta   (traction)        P_elec = P_mech * eta   (regeneration)
P_pack = P_front + P_rear + P_boundary,     P_boundary = 50 * tanh(.) kW
```

* `delta` comes from a shared MLP (128-64-32, ReLU) with one head per motor.
  The rear head also sees the rear motor speed, torque and mechanical power at
  the previous second, which lets it express transient losses.
* `eta_min = 0.05`, `eta_max = 0.995`, so the correction can never leave the
  physical range, and the output layer starts at zero, so training begins
  exactly at the physical model.
* The pack-boundary term absorbs the small difference between the drive-motor
  power and the pack-terminal power (auxiliaries) instead of forcing it into the
  motor efficiency.

**Coolant temperature.** A two-node lumped model per motor (motor node and
coolant node) driven by the measured loss heat, coolant inlet temperature and
flow. Five constants per motor are calibrated on the training split; the PENN
adds a small MLP that scales the two heat-transfer coefficients and the loss
heat by bounded factors in `[e^-0.7, e^0.7]`.

Both branches are trained with the same open-loop losses used for the reported
comparison. `train.py` reproduces training; `examples/predict.py` runs the
released weights.

## Inputs

Only measured signals are inputs; no measured current or power is used to
predict power. The 29-column schema is defined in `src/config.py`
(`REQUIRED_COLUMNS`); the model reads columns by position, so the order is part
of the interface.

## Sign conventions

* Motor electrical power: positive = consumption (traction).
* Rear history features reuse the training min/span of the rear branch inputs.
* Battery current in the released CSVs is the raw CAN signal; the model's
  SOC bookkeeping uses `current_sign = +1` (discharge positive) as recorded in
  the model card.

## Files

| Path | Content |
|---|---|
| `src/` | Model, physical layer, data loading, metrics |
| `models/rearhist_A_hist_s40/` | Released weights (`*.keras`), normalization (`manuscript_norm.npz`), training card |
| `assets/motor_maps/` | Four efficiency maps (front/rear x drive/brake) |
| `data/` | 5,000 one-second records in 22 segments (see `data/README.md`) |
| `examples/predict.py` | Runs the released model on the sample |
| `train.py` | Training entry point |

## Validation note (coolant-temperature branch)

As recorded in `models/rearhist_A_hist_s40/model_card.json`, the released power
checkpoint (`power_best_rmse.keras`) reduces validation drive-power RMSE over
the uncorrected efficiency-map baseline (`4.48 kW` vs. `5.49 kW` across the full
validation corpus), whereas the standalone one-step LSTM coolant-temperature
branch (`temperature_best.keras`) has higher validation RMSE than a
previous-measurement persistence baseline (`0.59 / 0.62 degC` vs.
`0.36 / 0.44 degC`). Verify temperature predictions on your target conditions
before relying on closed-loop temperature rollouts; the coupled `RL/`
environment uses its own physical two-node coolant model (`RL/thermalvehicle.py`)
together with the exported motor-efficiency PENN (`RL/models/penn/power_penn.npz`).

## Run

From `Powertrain/` (or prefix paths with `Powertrain/` from the repository root):

```bash
python examples/predict.py --split test
python train.py --rear-history --epochs 2 --batch-size 64 --cpu --output-dir outputs/demo
```

Expected `--split test` summary on the bundled 5-segment sample (1,000 rows):

```text
pooled drive-power RMSE: 2.70 kW  (65.5 % of the mean |power|)
```
