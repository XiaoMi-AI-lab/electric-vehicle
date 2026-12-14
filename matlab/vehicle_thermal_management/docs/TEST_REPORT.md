# Thermal Management Model Validation Report

Test date: 2026-07-30 (Asia/Shanghai)

## 1. Test Environment

- Windows 11 Pro, Build 26200
- MATLAB R2024b Update 6
- Simulink R2024b
- Simscape R2024b
- Simscape Fluids R2024b

## 2. Model and Multi-Condition Workflow Validation

| Check | Result | Description |
| --- | --- | --- |
| Code Analyzer for 8 MATLAB files | Passed | 0 issues |
| `scripts/verify_models.m` / `models/cooling.slx` | Passed | `verify_models(1)` starts and runs the model successfully |
| `scripts/verify_models.m` / `models/heating.slx` | Passed | `verify_models(1)` starts and runs the model successfully |
| `scripts/run_cooling.m` | Passed | `run_cooling(10)` output contains `Power_comp,Q_Chiller,Q_Evap,Q_OHX` |
| `scripts/run_heating.m` | Passed | `run_heating(10)` output contains `Power_comp,Q_Chiller,Q_Evap` |
| Two-row `scripts/run_vehicle_table.m` | Passed | Generated the point table and two `COP_candidate_*` workbooks |

Two-row 10 s workflow check results:

| Mode | Ambient temperature | Useful heat flow | Compressor power | COP |
| --- | ---: | ---: | ---: | ---: |
| cooling | 55 °C | −7057.92 W | 2147.60 W | 3.28645 |
| heating | −10 °C | 1087.33 W | 421.64 W | 2.57879 |

These values are used only to verify the execution workflow, sign conventions, and table export; they are not steady-state acceptance values.

## 3. Final COP Workbook Validation

| File | Data dimensions | Structure check | Result |
| --- | ---: | --- | --- |
| `COP_agent_cooling.xlsx` | 7 × 16 | A1 is empty; the first row is heat flow, and the first column is ambient temperature | Passed |
| `COP_agent_heating.xlsx` | 6 × 21 | A1 is empty; the first row is heat flow, and the first column is ambient temperature | Passed |

Both workbooks contain no hidden rows or columns, merged cells, formulas, blank COP cells, or error values. Their axes are strictly increasing.

The validation run used local copies of the released workbooks. The copies matched the repository delivery files in size and SHA-256 hash.

- [Cooling workbook](../../../python/data/public_dataset_10k/COP_agent_cooling.xlsx)
- [Heating workbook](../../../python/data/public_dataset_10k/COP_agent_heating.xlsx)

The [module setup instructions](../../README.md#2-first-run-and-model-validation) show how to prepare these local copies on a fresh checkout.

## 4. Conclusion

The cooling model, heating model, single-model short runs, multi-condition batch processing, and final COP workbooks have all passed the current validation. Candidate COP workbooks still require full operating-condition coverage and steady-state physical validation before they can replace the final interface workbooks.
