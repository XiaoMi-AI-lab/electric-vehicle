# Data, Model, and Benchmark Artifact License

Unless otherwise noted, data files, model weights, efficiency maps, COP tables,
validation workbooks, and benchmark artifacts in this repository are:

Copyright (c) 2026 Xiaomi Corporation.

They are released for non-commercial research use under the Creative Commons
Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0):

https://creativecommons.org/licenses/by-nc/4.0/

## Scope

This data license applies to artifacts such as:

- files below `Battery/data/`, `Powertrain/data/`, `Powertrain/assets/`, and
  `RL/inputs/`, including public CSV datasets, motor-efficiency maps,
  heat-pump tables, and the CLTC/WLTC drive cycle;
- released model weights and checkpoints below `Battery/models/`,
  `Powertrain/models/`, and `RL/models/`, including `*.keras`, `*.npz`, `*.zip`,
  and `*.pkl` files;
- validation workbooks and compact reference data below
  `Thermal management system/vehicle_thermal_management/`, and the 1,000-record
  road-test thermal dataset below `Thermal management system/data/`;
- `*.csv`, `*.xlsx`, and `*.mat` files unless another notice says otherwise;
- benchmark tables and validation reports.

## Exclusions

This data license does not relicense software source code or documentation,
which are covered by the MIT License unless otherwise noted.

This data license also does not relicense third-party content. In particular,
MathWorks-origin or MathWorks-derived MATLAB/Simulink assets remain subject to
their original license terms and applicable MathWorks product licenses. Use and
redistribution of those assets require compliance with the applicable MathWorks
terms. See `Thermal management system/vehicle_thermal_management/docs/NOTICE.md` and
the module documentation in `Battery/README.md`, `Powertrain/README.md`, and
`RL/README.md`.

## Attribution

When using the data or model artifacts, please attribute:

```text
Xiaomi Corporation. Vehicle Power Control data and model artifacts. 2026.
Licensed under CC BY-NC 4.0.
```

The Creative Commons license text, third-party terms, and module-level notices
control over this summary.
