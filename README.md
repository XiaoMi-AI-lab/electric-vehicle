# Vehicle Power Control

[Chinese](README_zh-CN.md)

Vehicle Power Control is a research repository for electric-vehicle thermal
management, powertrain and battery physics-enhanced neural networks (PENNs),
heat-pump performance lookup, and reinforcement-learning-based thermal and
energy control.

The repository combines two release areas:

- `Thermal management system/vehicle_thermal_management/`: MATLAB/Simulink reference models for
  vehicle cooling and heating scenarios.
- `python/`: a reproducible Python research stack with public sample data,
  powertrain PENN, battery PENN, heat-pump COP lookup, and TD3 control.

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
`-- python/
    |-- README.md
    |-- requirements.txt
    |-- data/
    |-- powertrain_penn/
    |-- battery_penn/
    |-- heat_pump/
    |-- reinforcement_learning/
    |-- scripts/
    `-- tests/
```

Module-level documentation:

- [MATLAB thermal-management models](Thermal%20management%20system/README.md)
- [Python research stack](python/README.md)
- [Powertrain PENN](python/powertrain_penn/README.md)
- [Battery PENN](python/battery_penn/README.md)
- [Heat-pump COP model](python/heat_pump/README.md)
- [RL controller](python/reinforcement_learning/README.md)
- [Dataset card](python/data/README.md)

## Requirements

### MATLAB

- MATLAB R2024b Update 6 or compatible version
- Simulink
- Simscape
- Simscape Fluids

Using the Simulink models requires valid licenses for the required MathWorks
products.

### Python

The PENN reproduction environment is pinned to Python 3.9 and TensorFlow 2.10.
The RL environment can use Python 3.9 or 3.10.

Install Python dependencies from the repository root:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-python.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

`requirements-python.txt` mirrors `python/requirements.txt` for convenient
installation from the repository root.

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

### Validate the Python Release

```bash
cd python
python scripts/validate_repository.py
```

Expected final line:

```text
Repository validation passed.
```

### Query Heat-Pump Performance

From `python/`:

```bash
python heat_pump/run_cop.py --ambient -10 --thermal-power 800
python heat_pump/run_cop.py --ambient 35 --thermal-power -5000
```

Positive thermal power means heating; negative thermal power means cooling.

### Smoke-Train the Powertrain PENN

```bash
cd python/powertrain_penn
python scripts/train_penn.py --epochs 1 --max-train-files 1 --max-val-files 1 --save-prefix smoke_powertrain
```

### Smoke-Train the Battery PENN

```bash
cd python/battery_penn
python scripts/train_penn.py --stage short --epochs 1 --max-train-files 1 --max-steps-per-file 20 --save-prefix smoke_battery
```

### Validate the RL Environment

```bash
cd python
python reinforcement_learning/train_td3.py --check-only --ambient -10
```

## Data and Artifacts

The Python release includes a compact anonymized public dataset under
`python/data/public_dataset_10k/`, plus original motor-efficiency maps and the
CLTC/WLTC drive cycle under `python/data/model_inputs/`.

The MATLAB release includes source Simulink models, MATLAB setup and simulation
scripts, vehicle-speed scenario data, and a compact validation workbook.

Generated training outputs, checkpoints, logs, TensorBoard runs, MATLAB caches,
and local simulation exports are excluded by `.gitignore`.

## Known Limitations

- The public Python dataset is intentionally small and supports reproducibility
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
  and [python/NOTICE.md](python/NOTICE.md).

The license files and module-level notices control over this summary.

## Citation

If this repository is used in academic or technical work, please cite it as:

```text
Xiaomi Corporation. Vehicle Power Control: Vehicle Thermal Management,
Powertrain/Battery PENN Models, Heat-Pump Maps, and RL Thermal Control. 2026.
```
