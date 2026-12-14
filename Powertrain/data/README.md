# Powertrain sample data

5,000 one-second records in 22 segments: 3,000 training / 1,000 validation /
1,000 test. Each CSV is one continuous stretch of driving from one vehicle on
one day, so segments never share rows.

| Split | Segments | Rows |
|---|---|---|
| train | 13 | 3,000 |
| val | 4 | 1,000 |
| test | 5 | 1,000 |

`{split}_files.txt` lists the files of each split (paths relative to this
directory). `manifest.json` records the row count and vehicle pseudonym of
every segment.

## Anonymisation

* `vin` is replaced by a running pseudonym (`VEH0001`, ...). The same original
  vehicle keeps the same pseudonym across splits, which mirrors the original
  split (the study evaluates generalisation to unseen trips, not unseen
  vehicles).
* `date` is shifted by a fixed per-vehicle number of days (0-30), so gaps
  between days of one vehicle are preserved but absolute dates are not the
  original ones.
* `ts` and `row_num` are both renumbered 1..N within each segment, so the
  original recording index and the original time base are not recoverable.
* The internal vehicle identifier (`vid`) and vehicle configuration code are
  dropped.

## Columns

Vehicle CAN signal names, unchanged:

| Column | Meaning | Unit |
|---|---|---|
| `vin`, `date`, `ts`, `row_num` | vehicle pseudonym, shifted date, second index, row index | - |
| `vehspd` | vehicle speed | km/h |
| `vculgtslopfordisp`, `BrkSysAxRoadSlope` | road grade (the model uses `vculgtslopfordisp`) | % |
| `HvBattActBusU`, `HvBattActCur`, `BattSocRaw` | pack voltage, current, SOC | V, A, % |
| `FrntMotActSpd/Tq/Cur/U` | front motor speed, torque, current, voltage | rpm, N m, A, V |
| `ReMotActSpd/Tq/Cur/U` | rear motor speed, torque, current, voltage | rpm, N m, A, V |
| `FrntMotMotT`, `ReMotMotT` | motor temperatures | degC |
| `HvBattInletCooltT`, `FrntMotCooltT`, `ReMotCooltT`, `hvbattoutletcooltt` | coolant temperatures | degC |
| `FrntMotCooltCircFlowEstimd`, `ReMotCooltCircFlowEstimd` | estimated coolant flow | L/min |
| `AgsaActPosn` | active grille shutter position | % |
| `Bcpmstcylp`, `mstcylpcmp` | brake master-cylinder pressure | bar |
| `prsntloaddata`, `vcudrvmodrgnlvlsts`, `yawrate`, `pinionsteeragl` | auxiliary vehicle signals | - |

Motor electrical power is not stored: it follows from current times voltage
(`P = U I`), and the model card records the convention.

## Segment selection

Segments were taken only from the original training / validation / test split of
the study, so the released sample inherits that split. Within a split, segments
come from different vehicles where the corpus allows it, and no two segments
share a row. Rows with pack voltage below 100 V, non-finite signals, SOC outside
0-100 % or non-contiguous seconds were rejected before release.
