# Vehicle Power Control

[Chinese](README_zh-CN.md)

Vehicle Power Control is a research repository for electric-vehicle thermal
management, powertrain and battery physics-enhanced neural networks (PENNs),
heat-pump performance lookup, and reinforcement-learning-based thermal and
energy control.

The repository combines two release areas:

- `Thermal management system/vehicle_thermal_management/`: MATLAB/Simulink reference models for
  vehicle cooling and heating scenarios.
- `battery/`, `power/`, and `rl/`: the Python research stack, with the battery
  PENN, the powertrain PENN, and the coupled PENN-DDPG energy-management
  environment.

This is research software. It is not production vehicle-control software and
must not be deployed on a vehicle or used for safety-critical decisions.

## Repository Layout

```text
.
|-- README.md
|-- README_zh-CN.md
|-- LICENSE
|-- DATA_LICENSE.md
|-- requirements-python.txt
|-- Thermal management system/
|   `-- vehicle_thermal_management/
|       |-- README.md
|       |-- *.slx
|       |-- *.m
|       `-- results/
|-- battery/
|   |-- README.md
|   |-- data/
|   |-- examples/
|   |-- models/
|   |-- src/
|   `-- train.py
|-- power/
|   |-- README.md
|   |-- assets/
|   |-- data/
|   |-- examples/
|   |-- models/
|   |-- src/
|   `-- train.py
`-- rl/
    |-- README.md
    |-- examples/
    |-- inputs/
    |-- models/
    `-- train.py
```

Module-level documentation:

- [MATLAB thermal-management models](Thermal%20management%20system/README.md)
- [Battery PENN](battery/README.md)
- [Powertrain PENN](power/README.md)
- [RL controller](rl/README.md)

## Requirements

### MATLAB

- MATLAB R2024b Update 6 or compatible version
- Simulink
- Simscape
- Simscape Fluids

Using the Simulink models requires valid licenses for the required MathWorks
products.

### Python

The Python environment is defined by `requirements-python.txt`. The `.keras`
checkpoints in `battery/` and `power/` use TensorFlow 2.15, while the RL
environment runs on PyTorch and Stable-Baselines3.

Install Python dependencies from the repository root:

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

`requirements-python.txt` lists all Python dependencies for the three modules.

## Quick Start

### Validate the MATLAB Models

Open MATLAB, switch to the module directory, and run:

```matlab
cd 'Thermal management system/vehicle_thermal_management'
evtm_setup
verify_models(1)
```

Run short simulations:

```matlab
outCooling = run_cooling(10);
outHeating = run_heating(10);
```

### Run the Released PENN Models

```bash
python power/examples/predict.py --split test
python battery/examples/predict.py --split test
```

### Evaluate the PENN-DDPG Controller

```bash
python rl/examples/evaluate_ddpg.py --scenario low
python rl/examples/evaluate_ddpg.py --scenario high
```

`low` and `high` select the cold and hot ambient scenarios.

## Data and Artifacts

The Python release includes a compact anonymised public dataset under
`battery/data/` and `power/data/`, motor-efficiency maps under `power/assets/`,
and the heat-pump and drive-cycle inputs under `rl/inputs/`.

The MATLAB release includes source Simulink models, MATLAB setup and simulation
scripts, vehicle-speed scenario data, and a compact validation workbook.

Generated training outputs, checkpoints, logs, TensorBoard runs, MATLAB caches,
and local simulation exports are excluded by `.gitignore`.

## Known Limitations

- The public sample dataset is intentionally small and supports reproducibility
  and smoke tests, not production-quality accuracy claims.
- The reduced-order RL plant is an experimental control environment, not a
  validated digital twin.
- The MATLAB/Simulink models are reference research assets and require valid
  MathWorks product licenses.
- MathWorks-origin or MathWorks-derived Simulink assets retain their original
  third-party licensing constraints and are not relicensed by this repository.

## License

- Source code and documentation are licensed under the MIT License. See
  [LICENSE](LICENSE).
- Data files, model artifacts, maps, reports, and validation workbooks are
  released for non-commercial research use under CC BY-NC 4.0. See
  [DATA_LICENSE.md](DATA_LICENSE.md).
- Third-party and provenance information is recorded in
  [Thermal management system/vehicle_thermal_management/NOTICE.md](Thermal%20management%20system/vehicle_thermal_management/NOTICE.md)
  and the module documentation in `battery/README.md`, `power/README.md`, and
  `rl/README.md`.

The license files and module-level notices control over this summary.

## Citation

If this repository is used in academic or technical work, please cite it as:

```text
Xiaomi Corporation. Vehicle Power Control: Vehicle Thermal Management,
Powertrain/Battery PENN Models, Heat-Pump Maps, and RL Thermal Control. 2026.
```
