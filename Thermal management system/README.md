# Thermal Management

[<kbd>简体中文</kbd>](./README_zh-CN.md)

This README covers the MATLAB/Simulink thermal-management delivery and the bundled real-world road-test sample: the cooling and heating models, their run scripts, validation record, final COP interface workbooks, and 1,000 one-second hot-weather road-test telemetry records (`data/thermal_roadtest_1000.csv`). The Simulink package itself does not contain or run battery or electric-drive models.

Validated environment: MATLAB R2024b, Simulink, Simscape, and Simscape Fluids. All paths below are relative to the branch root, and all MATLAB operations start in `Thermal management system/vehicle_thermal_management/`.

## 1. Models and files

| File | When it is used | Purpose |
| --- | --- | --- |
| `Thermal management system/vehicle_thermal_management/evtm_setup.m` | Run first | Checks required products/files, adds `models/` and `scripts/` to the MATLAB path, and redirects generated Simulink files to a temporary ASCII-only path |
| `Thermal management system/vehicle_thermal_management/models/cooling.slx` | Cooling simulation | Cooling Simulink/Simscape model |
| `Thermal management system/vehicle_thermal_management/scripts/run_cooling.m` | Single cooling run | Initializes the package and runs `cooling.slx` without opening it manually |
| `Thermal management system/vehicle_thermal_management/models/heating.slx` | Heating simulation | Heating Simulink/Simscape model |
| `Thermal management system/vehicle_thermal_management/scripts/run_heating.m` | Single heating run | Initializes the package and runs `heating.slx` without opening it manually |
| `Thermal management system/vehicle_thermal_management/models/thermal_params.m` | Loaded by both model workspaces | Model parameters; do not run this file directly |
| `Thermal management system/vehicle_thermal_management/models/vehicle_speed.mat` | Read by both Signal Editor blocks | Built-in `ZeroSpeed` and `DriveCycle` vehicle-speed data |
| `Thermal management system/vehicle_thermal_management/models/thermal_scenario.m` | Called from the opened models | Applies the `drive cycle`, `cool down`, or `cold weather` preset; the batch runner does not call it automatically |
| `Thermal management system/vehicle_thermal_management/scripts/verify_models.m` | First-run check | Runs a short simulation of both models and reports whether each model starts successfully |
| `Thermal management system/vehicle_thermal_management/inputs/vehicle_conditions_template.csv` | Before a multi-condition run | Template for one cooling or heating condition per row |
| `Thermal management system/vehicle_thermal_management/scripts/run_vehicle_table.m` | Multi-condition calculation | Reads the condition CSV, selects the cooling or heating model, runs every row, and calculates COP |
| `Thermal management system/vehicle_thermal_management/scripts/export_cop_maps.m` | Called by `run_vehicle_table.m` | Converts calculated points into candidate cooling/heating COP workbooks; normally do not call it directly |
| `Thermal management system/vehicle_thermal_management/COP_agent_cooling.xlsx` | Final cooling delivery | Validated cooling COP interface table; it is not an SLX input |
| `Thermal management system/vehicle_thermal_management/COP_agent_heating.xlsx` | Final heating delivery | Validated heating COP interface table; it is not an SLX input |
| `Thermal management system/vehicle_thermal_management/docs/TEST_REPORT.md` | After validation | Model-startup, batch-run, and final-workbook validation record |
| `Thermal management system/vehicle_thermal_management/docs/NOTICE.md` | Use or redistribution | Source and license notice for the MathWorks-derived models |
| `Thermal management system/data/thermal_roadtest_1000.csv` | Real-vehicle reference analysis | 1,000 contiguous 1 Hz hot-weather road-test records across 146 refrigerant, coolant, HVAC, and battery thermal signals |
| `Thermal management system/data/README.md` | Before analyzing road-test data | Signal groups, units, and CAN sentinel-value notes for `thermal_roadtest_1000.csv` |

`Thermal management system/vehicle_thermal_management/.gitattributes` protects the binary model/data files, and `Thermal management system/vehicle_thermal_management/.gitignore` excludes generated caches, a user's copied input CSV, and generated results. Neither file is run in MATLAB.

## 2. First run and model validation

1. Open MATLAB and set **Current Folder** to the thermal-management directory, or run this command from the repository root:

   ```matlab
   cd 'Thermal management system/vehicle_thermal_management'
   ```

2. Initialize the package:

   ```matlab
   [projectDir, runtimeDir] = evtm_setup();
   ```

   This checks the five required files under `models/`, the five scripts under `scripts/`, the input template, and both final `COP_agent_*.xlsx` files. It creates only temporary Simulink cache/code-generation folders; it does not generate COP results.

3. Check that both models can start:

   ```matlab
   results = verify_models(1);
   ```

   The check succeeds when both `cooling` and `heating` report `passed`. This 1 s simulation is a startup check, not steady-state COP validation. Existing unmatched Goto/From warnings may appear while the models compile; they were non-blocking in the validated runs. Treat the check as failed when MATLAB throws an error or an expected result is missing.

4. Run each model for a short workflow check:

   ```matlab
   outCooling = run_cooling(10);
   outHeating = run_heating(10);
   ```

   The argument is simulation time in seconds. A 10 s run only checks the workflow. If the argument is omitted, the stop time saved in the SLX file is used.

5. To inspect the models, initialize the package first, then open them:

   ```matlab
   open_system('cooling')
   open_system('heating')
   ```

   Both models load `models/thermal_params.m`; their Signal Editor blocks read `models/vehicle_speed.mat`; and the scenario links inside the models call `models/thermal_scenario.m`.

Completed validation evidence is in [`Thermal management system/vehicle_thermal_management/docs/TEST_REPORT.md`](./vehicle_thermal_management/docs/TEST_REPORT.md).

## 3. Cooling and heating multi-condition calculation

1. Copy `Thermal management system/vehicle_thermal_management/inputs/vehicle_conditions_template.csv` to `Thermal management system/vehicle_thermal_management/inputs/vehicle_conditions.csv`.
2. Open the copied CSV and keep the column names unchanged.

   - Required columns: `mode`, `ambient_temp_degC`.
   - `mode` must be `cooling` or `heating`.
   - Optional columns: `case_id`, `setpoint_degC`, `ac_on`, `recirculation_on`, `occupants`, `stop_time_s`, `settle_window_s`, `useful_heat_signal`.
   - Default useful heat is `Q_Evap` for cooling and `Q_Chiller` for heating. Compressor power is `Power_comp`.
   - Temperature is in °C, heat flow and power are in W, and time is in s.

3. For a quick workflow check only, set `stop_time_s = 10` and `settle_window_s = 5`. Use validated simulation and averaging times when producing candidate delivery data.
4. Close the CSV in Excel, then run in MATLAB from `Thermal management system/vehicle_thermal_management/`:

   ```matlab
   [projectDir, runtimeDir] = evtm_setup();
   inputFile = fullfile(projectDir, 'inputs', 'vehicle_conditions.csv');
   outputDir = fullfile(projectDir, 'results', 'generated');
   [points, outputs] = run_vehicle_table(inputFile, outputDir);
   ```

`run_vehicle_table.m` reads one row at a time, selects `cooling.slx` or `heating.slx`, and calculates `COP = abs(Q) / abs(Power_comp)` over the final averaging window. It then writes the point table and calls `export_cop_maps.m` to create candidate workbooks.

The run succeeds when `points` has the same number of rows as the input CSV and `results/generated/thermal_cop_points.csv` exists. A candidate cooling workbook is created only when cooling rows exist; the heating workbook follows the same rule.

The condition CSV is not a vehicle-speed time series. The batch runner uses the speed scenario saved in each SLX model and `models/vehicle_speed.mat` (currently `ZeroSpeed` by default). The two-row template proves the workflow only. A complete temperature × heat-flow × COP table requires enough validated operating-condition rows; heat flow is a model output, so review candidate-map coverage and blank cells.

## 4. Outputs and final COP delivery

| Generated file | Meaning |
| --- | --- |
| `Thermal management system/vehicle_thermal_management/results/generated/thermal_cop_points.csv` | One row per input condition: mode, temperature, useful heat flow, compressor power, COP, and averaging information |
| `Thermal management system/vehicle_thermal_management/results/generated/COP_candidate_cooling.xlsx` | Candidate cooling map, generated when cooling rows exist |
| `Thermal management system/vehicle_thermal_management/results/generated/COP_candidate_heating.xlsx` | Candidate heating map, generated when heating rows exist |

Candidate-map layout: cell A1 is empty, the first row is signed heat flow (cooling negative, heating positive), the first column is ambient temperature, and the table body is COP.

The released COP interface workbooks are stored in the thermal-management package at [COP_agent_cooling.xlsx](./vehicle_thermal_management/COP_agent_cooling.xlsx) and [COP_agent_heating.xlsx](./vehicle_thermal_management/COP_agent_heating.xlsx). Candidate generation writes separate files under the results directory.

Before replacing a final workbook, check the condition count, finite COP values, temperature and heat-flow coverage, and model validation. See the [validation record](./vehicle_thermal_management/docs/TEST_REPORT.md) and [license notice](./vehicle_thermal_management/docs/NOTICE.md).

## 5. Road-test sample data (`data/thermal_roadtest_1000.csv`)

`Thermal management system/data/thermal_roadtest_1000.csv` provides an anonymised 1,000-row, 146-column 1 Hz road-test segment recorded under hot ambient conditions (`41.4–45.8 °C`, highway cruising at `56.3–122.6 km/h`), covering refrigerant pressures and temperatures, compressor speed and electric power, electronic expansion valves, coolant flows and temperatures, cabin HVAC states, and battery pack electrothermal signals.

Inspect the table in MATLAB from the repository root:

```matlab
roadTest = readtable(fullfile('Thermal management system', 'data', 'thermal_roadtest_1000.csv'));
summary(roadTest(:, {'TmRteOut_AmbTEstimd', 'COMM_VehicleSpd', 'TmRteOut_CmprPwrCnsAct', 'TmRteOut_FrntIncarTRaw'}))
```

Or in Python:

```python
import pandas as pd
df = pd.read_csv("Thermal management system/data/thermal_roadtest_1000.csv")
```

Note that `thermal_roadtest_1000.csv` is measured vehicle telemetry rather than an input table for `run_vehicle_table.m`, and unpopulated CAN channels retain diagnostic sentinel values (`-1000`, `1000`, `-80`). Full column-group notes are in [`data/README.md`](./data/README.md).
