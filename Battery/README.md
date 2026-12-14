# Battery PENN

Predicts pack terminal voltage, pack temperature, coolant outlet temperature and
SOC of the high-voltage battery from measured current, coolant inlet
temperature, pump flow, vehicle speed and ambient temperature at 1 Hz.

## Model

The electrical part is a first-order equivalent circuit and the thermal part is
a lumped energy balance. Both are evaluated in the forward pass; the network
only supplies their parameters, once per second:

| Head | Inputs | Outputs |
|---|---|---|
| Electrical 1 | SOC, pack temperature, current | Ohmic resistance, polarization resistance, polarization capacitance |
| Electrical 2 | SOC, pack temperature | Open-circuit-voltage offset |
| Thermal 1 | vehicle speed | Convection coefficients to ambient and to the coolant plate |
| Thermal 2 | pump flow | Battery-to-coolant thermal resistance |

Each head is a two-layer MLP (swish activation, L2 regularization 1e-4,
dropout 0.2). The raw outputs pass through a sigmoid and are mapped onto a
physical range, so every parameter stays positive and bounded. The state is
rolled forward one second at a time, and gradients are propagated through the
whole rollout during training.

Voltage (from the equivalent circuit) feeds the Joule-heating term of the
thermal model, so the electrical and thermal branches are coupled.

## Inputs and outputs

Nine signals per second, in this order (see `src/config.py`):

`PackCurrent, PackVoltage, PackT, PackSOC, PackInlet, PackOutlet, PumpFlow, VehicleSpeed, Tamb`

* `PackCurrent`: positive = charging (the sign is flipped from the raw CAN
  signal when the CSV is read).
* `PackT` and `PackSOC` are the arithmetic means of the measured cell maximum
  and minimum.
* Voltage in V, temperature in degrees Celsius, SOC in percent, flow in L/min.

## Files

| Path | Content |
|---|---|
| `src/` | Model, physical step, simulation, data loading, metrics |
| `models/battery_penn/model.keras` | Released weights |
| `data/` | 5,000 one-second records in 4 segments (see `data/README.md`) |
| `examples/predict.py` | Runs the released model on the sample |
| `train.py` | Training entry point |

## Run

From `Battery/` (or prefix paths with `Battery/` from the repository root):

```bash
python examples/predict.py --split test
python train.py --help
```

Expected `--split test` summary on the bundled sample (`seg004_VEH0004_test.csv`, 999 predicted steps):

```text
pooled voltage RMSE: 2.17 V   pack-temperature RMSE: 0.17 degC
```
