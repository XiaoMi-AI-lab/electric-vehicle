# Vehicle Power Control

[简体中文](README_zh-CN.md)

Vehicle Power Control is a research repository for electric-vehicle thermal
management, battery and powertrain physics-enhanced neural networks (PENNs),
and reinforcement-learning-based energy and thermal control. It contains four
independently runnable modules:

| Module | Directory | Contents |
| --- | --- | --- |
| Thermal management | `Thermal management system/` | MATLAB/Simulink cooling and heating models, validated COP workbooks, and a 1,000-record 1 Hz road-test thermal dataset |
| Battery | `Battery/` | Electrothermal battery PENN, released Keras weights, and a 5,000-record sample |
| Powertrain | `Powertrain/` | Dual-motor power and coolant-temperature PENN, released weights, efficiency maps, and a 5,000-record sample |
| RL | `RL/` | Coupled 1 Hz vehicle simulation environment and six released PENN-DDPG policies for cold and hot scenarios |

This is research software. It is not production vehicle-control software and
must not be deployed on a vehicle or used for safety-critical decisions.

## Repository layout

```text
.
|-- README.md
|-- README_zh-CN.md
|-- LICENSE
|-- DATA_LICENSE.md
|-- CITATION.cff
|-- requirements-python.txt
|-- Thermal management system/
|   |-- README.md
|   |-- data/
|   |   |-- README.md
|   |   `-- thermal_roadtest_1000.csv
|   `-- vehicle_thermal_management/
|       |-- models/
|       |-- scripts/
|       |-- docs/
|       `-- COP_agent_*.xlsx
|-- Battery/
|   |-- README.md
|   |-- src/
|   |-- models/
|   |-- data/
|   |-- examples/
|   `-- train.py
|-- Powertrain/
|   |-- README.md
|   |-- src/
|   |-- models/
|   |-- assets/motor_maps/
|   |-- data/
|   |-- examples/
|   `-- train.py
`-- RL/
    |-- README.md
    |-- env.py
    |-- penn_models.py
    |-- thermalvehicle.py
    |-- inputs/
    |-- models/
    |-- examples/
    `-- train.py
```

## Modules

### Thermal management (`Thermal management system/`)

MATLAB/Simulink reference models for vehicle cooling and heating, validated
with MATLAB R2024b, Simulink, Simscape, and Simscape Fluids. The module includes
`cooling.slx` and `heating.slx`, single-run and batch scripts, a first-run
verification script, a condition-table template, and the final
`COP_agent_cooling.xlsx` / `COP_agent_heating.xlsx` interface workbooks.

`run_vehicle_table.m` evaluates one cooling or heating condition per CSV row and
computes `COP = |Q| / |Power_comp|` over the final averaging window; it can
export candidate COP maps as workbooks. The folder also includes
`data/thermal_roadtest_1000.csv`, a 1,000-second (`146`-column) 1 Hz hot-weather
highway road-test dataset covering refrigerant, coolant, cabin HVAC, and battery
thermal signals. See the [module README](Thermal%20management%20system/README.md)
and [road-test data card](Thermal%20management%20system/data/README.md).

### Battery (`Battery/`)

A physics-embedded neural network that predicts pack terminal voltage,
temperature, coolant outlet temperature, and SOC at 1 Hz. A first-order
equivalent circuit and a lumped thermal balance run in the forward pass; four
small MLP heads supply bounded electrical and thermal parameters. Released
weights are in `Battery/models/battery_penn/model.keras`, and the sample
contains 5,000 one-second records in four segments. See
[Battery/README.md](Battery/README.md).

### Powertrain (`Powertrain/`)

A dual-motor PENN that predicts front and rear motor electrical power and the
two motor-coolant outlet temperatures at 1 Hz. It corrects bench-calibrated
efficiency maps inside a physical layer and adds a two-node lumped coolant
model per motor. Released weights, four efficiency maps, and a 5,000-record,
22-segment sample are included. See [Powertrain/README.md](Powertrain/README.md).

### RL (`RL/`)

A Gymnasium environment (`ThermoDriveEnv`) coupling the battery and powertrain
PENNs, coolant circuits, heat-pump/PTC module, and longitudinal vehicle
dynamics at 1 Hz over the 3,600 s CLTC + WLTC cycle. The DDPG agent controls PTC
power, heat-pump thermal power, coolant-circuit mode, and coolant flow, and a
deterministic safety layer enforces flow, compressor lock, capacity, and
temperature limits. Six released checkpoints cover the cold (`-10 °C`) and hot
(`45 °C`) scenarios with seeds 40, 41, and 42. See [RL/README.md](RL/README.md).

## Requirements

### MATLAB

- MATLAB R2024b or compatible version
- Simulink, Simscape, and Simscape Fluids

Using the Simulink models requires valid MathWorks product licenses.

### Python

Python 3.10 or 3.11 is recommended. Install the dependencies from the
repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-python.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

`Battery/` and `Powertrain/` use TensorFlow 2.15 for training and `.keras`
checkpoints (with automatic Keras 3 archive fallback for inference). `RL/` uses
PyTorch and Stable-Baselines3 (`>=2.6`) and evaluates exported NumPy weights, so
all three Python modules run inside the same virtual environment.

## Quick start

### Validate the MATLAB models

```matlab
cd 'Thermal management system/vehicle_thermal_management'
[projectDir, runtimeDir] = evtm_setup();
results = verify_models(1);
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

### Run the released PENN models

```bash
python Battery/examples/predict.py --split test
python Powertrain/examples/predict.py --split test
python RL/examples/export_penn_weights.py --verify
```

Expected test-split summaries on the bundled 1,000-row test splits:

- `Battery`: `pooled voltage RMSE: 2.17 V   pack-temperature RMSE: 0.17 degC`
- `Powertrain`: `pooled drive-power RMSE: 2.70 kW`
- `export_penn_weights.py --verify`: `max abs diff = 0.00e+00` for both
  `battery_penn.npz` and `power_penn.npz`

### Evaluate the PENN-DDPG controller

```bash
python RL/examples/evaluate_ddpg.py --scenario low
python RL/examples/evaluate_ddpg.py --scenario high
```

`low` is the cold scenario (`-10 °C`) and `high` the hot scenario (`45 °C`).
Each run evaluates the three released seeds against the expert controller and
the expert controller with optimal torque split (`6.79 ± 0.10 kWh` vs.
`8.26 kWh` in cold; `6.71 ± 0.02 kWh` vs. `7.64 kWh` in hot).

## Data and artifacts

- `Thermal management system/data/`: 1,000 one-second hot-weather road-test
  records across 146 thermal, refrigerant, coolant, HVAC, and battery signals.
- `Battery/data/`: 5,000 one-second battery records in four segments.
- `Powertrain/data/`: 5,000 one-second powertrain records in 22 segments.
- `Powertrain/assets/motor_maps/`: front/rear drive/brake efficiency maps.
- `RL/inputs/`: CLTC/WLTC cycle, compressor map, and motor maps.
- `RL/models/`: six PENN-DDPG checkpoints, NumPy PENN weights, and
  `vecnormalize.pkl` statistics.

All bundled sample datasets are anonymised: vehicle identifiers are replaced by
pseudonyms, timestamps are renumbered `1..N`, and calendar dates are shifted by
a per-vehicle offset. The full fleet dataset is proprietary and is not released.

Generated outputs, run directories, caches, and local prediction files are
excluded by `.gitignore`.

## Known limitations

- The public sample supports reproducibility and smoke tests, not
  production-quality accuracy claims.
- In `Powertrain/`, the standalone one-step LSTM coolant-temperature checkpoint
  has higher validation RMSE than a previous-measurement persistence baseline
  (see `Powertrain/models/rearhist_A_hist_s40/model_card.json`); `RL/` uses its
  own physical two-node coolant model instead.
- The reduced-order RL plant is an experimental control environment, not a
  validated digital twin.
- The MATLAB/Simulink models are reference research assets and require valid
  MathWorks product licenses.
- MathWorks-origin or MathWorks-derived Simulink assets retain their original
  third-party licensing constraints and are not relicensed by this repository.

## License

- Source code and documentation: MIT License. See [LICENSE](LICENSE).
- Data files, model weights, efficiency maps, COP workbooks, and benchmark
  artifacts: CC BY-NC 4.0 for non-commercial research use. See
  [DATA_LICENSE.md](DATA_LICENSE.md).
- Third-party and provenance information:
  [Thermal management system/vehicle_thermal_management/docs/NOTICE.md](Thermal%20management%20system/vehicle_thermal_management/docs/NOTICE.md)
  and the module READMEs.

The license files and module-level notices control over this summary.

## Citation

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).
If this repository is used in academic or technical work, please cite it as:

```text
Xiaomi Corporation. Vehicle Power Control: Vehicle Thermal Management,
Battery and Powertrain PENN Models, and RL Energy Management. 2026.
```
