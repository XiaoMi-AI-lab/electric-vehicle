# Battery sample data

5,000 one-second records in 4 segments: 3,000 training / 1,000 validation /
1,000 test. Each CSV is one continuous stretch from one vehicle on one day.

| Split | Segments | Rows |
|---|---|---|
| train | 2 | 3,000 |
| val | 1 | 1,000 |
| test | 1 | 1,000 |

`{split}_files.txt` lists the files of each split. `manifest.json` records the
row count, pseudonym and date shift of every segment.

## Anonymisation

`vin` is replaced by a running pseudonym, `date` is shifted by a fixed
per-vehicle offset, and `ts` is renumbered 1..N (the original column held a Unix
timestamp, which would have revealed the recording date).

## Columns

| Column | Meaning | Unit |
|---|---|---|
| `vin`, `date`, `ts` | vehicle pseudonym, shifted date, second index | - |
| `SubCANR_HvBattActCur` | pack current, discharge positive in the raw signal | A |
| `TmRteIn_HvBattActPackU` | pack terminal voltage | V |
| `sTmSigIn_Te_HvBattCellTMax` / `...TMin` | cell temperature maximum / minimum | degC |
| `TmRteOut_HvBattInletCooltT` / `...OutletCooltT` | coolant inlet / outlet temperature | degC |
| `hvbattcellmaxsoc` / `hvbattcellminsoc` | cell SOC maximum / minimum | % |
| `Pump_Heat_ActFlow` | coolant pump flow | L/min |
| `COMM_VehicleSpd` | vehicle speed | km/h |
| `TmRteOut_AmbTEstimd` | estimated ambient temperature | degC |

The model uses `PackT = (Tmax + Tmin)/2`, `PackSOC = (SOCmax + SOCmin)/2` and
negates the current so that positive means charging.
