# Thermal management road-test sample

`thermal_roadtest_1000.csv` contains 1,000 contiguous one-second records (146
columns) captured during a hot-weather highway road test (`41.4–45.8 degC`
ambient temperature, `56.3–122.6 km/h` vehicle speed).

## Summary

| File | Rows | Columns | Sampling rate | Regime |
|---|---:|---:|---|---|
| `thermal_roadtest_1000.csv` | 1,000 | 146 | 1 Hz (contiguous) | Hot-weather highway cooling (`~43.7 degC` mean ambient, `~113 km/h` mean speed) |

## Anonymisation

* `vin` is replaced by a pseudonym (`VEH0001`), and the raw vehicle identifier,
  wall-clock timestamp, vehicle configuration code, and firmware version fields
  are removed.
* `ts` is renumbered `1..1000`, and `date` is shifted by a fixed offset.

## Key signal groups

| Group | Representative columns | Units / notes |
|---|---|---|
| Time & metadata | `vin`, `date`, `ts` | Vehicle pseudonym, shifted calendar date, second index (`1..1000`) |
| Refrigerant circuit & compressor | `TmRteOut_HiSideP`, `TmRteOut_LoSideP`, `TmRteOut_CmprDchaT`, `TmRteOut_CmprSpdReq`, `TmRteOut_CmprPwrCnsAct`, `TmRteOut_InrCondOutlT`, `TmRteOut_OutrCondOutlT`, `TmRteOut_FrntEvaprOutlT`, `TmRteOut_ChllrOutlT` | Pressures in kPa, temperatures in degC, speed in rpm, compressor power in W |
| Electronic expansion valves & modes | `sTmSigIn_X_CexvActPosn`, `sTmSigIn_X_EexvActPosn`, `sTmSigIn_X_BexvActPosn`, `WT_Mode_9Way`, `TM3WayVlvMod`, `HP_Mode_Valve`, `HP_Mode_AC` | Valve opening (%) and discrete thermal circuit / heat-pump mode states |
| Coolant pumps & radiator shutter | `Pump_Heat_ActFlow`, `Pump_Batt_ActFlow`, `sTmSigIn_X_HcwpActSpd`, `sTmSigIn_X_EcwpActSpd`, `sTmSigIn_X_BcwpActSpd`, `Ags_Openness`, `CFan_PWM` | Flow in L/min, pump speed / fan duty / active grille shutter opening (%) |
| Cabin & HVAC | `TmRteOut_AmbTEstimd`, `TmRteOut_FrntIncarTRaw`, `HMI_Temp_FL`, `HMI_Temp_FR`, `HMI_Temp_RL`, `TmRteOut_FrntBlowerPwmReq`, `SEN_Solar_L`, `SEN_Solar_R`, `wind_vol`, `air_temp_before_heat_exchange`, `air_temp_after_heat_exchange` | Temperatures in degC, solar irradiance in W/m^2, air volume flow |
| High-voltage battery & vehicle | `SubCANR_HvBattActCur`, `TmRteIn_HvBattActPackU`, `sTmSigIn_Te_HvBattCellTMax`, `sTmSigIn_Te_HvBattCellTMin`, `TmRteOut_HvBattInletCooltT`, `TmRteOut_HvBattOutletCooltT`, `hvbattcellmaxsoc`, `hvbattcellminsoc`, `COMM_VehicleSpd` | Current in A (discharge positive), voltage in V, temperatures in degC, SOC in %, speed in km/h |

## Sentinel values and usage notes

* Unpopulated or unavailable CAN channels carry raw diagnostic sentinel values
  (`-1000.0`, `1000.0`, or `-80.0`, for example `sTmSigIn_Te_HvBattCellTAvg` and
  rear-zone duct sensors); filter these sentinels before statistical analysis.
* This file is real-world vehicle telemetry for thermal-system analysis and
  benchmarking. It is not the steady-state condition-table input of
  `vehicle_thermal_management/scripts/run_vehicle_table.m` (which reads
  `vehicle_conditions.csv`).
* Because the file includes `ts`, `COMM_VehicleSpd`, and `TmRteOut_AmbTEstimd`,
  it can also be passed directly to `RL/evaluate.py --cycle` as a real-world
  hot-weather driving profile.
