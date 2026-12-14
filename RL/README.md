# PENN-DDPG energy and thermal management (`RL`)

Coupled electric-vehicle simulation environment, rule-based controllers, and
training / evaluation scripts for the PENN-DDPG controller described in the
manuscript (Results: *Influence of model fidelity on DDPG learning and policy
performance* and *Energy-saving performance and electrothermal coordination
under extreme ambient conditions*; Methods Section 4).

## Overview

The simulation environment (`env.py:ThermoDriveEnv`) couples at 1 Hz:

* **Battery electrothermal dynamics** (`penn_models.py:PENNBatteryPack`): the
  four-head battery PENN predicting `Rom, Rp, Cp, ocv_bias, h, hca, Rc` inside
  the first-order equivalent circuit and lumped thermal balance.
* **Dual-motor electric powertrain** (`penn_models.py:PowerPENN`): the
  powertrain PENN correcting the front and rear motor efficiency maps (including
  one-second rear-axle history features).
* **Coolant circuits, heat pump / PTC module, and longitudinal vehicle dynamics**
  (`thermalvehicle.py`, `heat_pump_map.py`): four coolant circuit configurations
  (mode 1: battery only; mode 2: battery + front motor; mode 3: battery + rear
  motor; mode 4: battery + both motors in parallel), 4D compressor capacity and
  electric-power lookup tables, and a proportional driver tracking the 3,600 s
  CLTC + WLTC cycle (`inputs/CLTC_WLTC.csv`).

### Action space, torque allocation and safety layer

The DDPG agent outputs 4 continuous actions in `[-1, 1]` every `control_dt`
seconds (`5 s` in the cold scenario, `10 s` in the hot scenario):

1. PTC heating power (`0` to `5 kW`),
2. Heat-pump water-side thermal power (`-8` to `+8 kW`, negative = cooling),
3. Coolant circuit mode (discretised into 4 equal intervals for modes `1..4`),
4. Coolant flow rate (`0` to `12 L/min`).

The front-to-rear traction and regenerative braking torque split is **chosen by
the environment at every second** (`torque_split="optimal"`): among 11 candidate
front-axle shares (`0, 0.1, ..., 1.0`) that satisfy the motor torque limits, the
environment selects the one with the lowest total motor electric power predicted
by the PENN powertrain model (`--split-efficiency table` switches the allocator
to the uncorrected efficiency maps for the attribution ablation; `--fixed-split
0.40,0.55` fixes the share to the expert rule's values).

Every command passes through a deterministic safety layer before reaching the
plant:

* Minimum coolant flow of `4 L/min` whenever the heat pump or PTC heater is
  active;
* Heat-pump compressor anti-short-cycle lock (`>= 120 s` on, `>= 180 s` off);
* Clipping to the compressor capacity range at the current ambient and coolant
  temperatures (commands below half of the minimum capacity are turned off);
* Proportional scaling of heating/cooling when the module coolant temperature
  would leave `5-50 degC`.

### Observation space (23 dimensions)

Speed tracking error, actual and target vehicle speed, battery SOC, battery and
coolant temperatures, front and rear motor and coolant temperatures, circuit
mode, coolant flow, motor electric powers and torques, heat-pump state and
remaining lock time, ambient temperature, and the reference battery-temperature
deviation `g_ref`. All observations are normalised online with `VecNormalize`.

## Files

| Path | Content |
|---|---|
| `env.py` | Gymnasium environment `ThermoDriveEnv`, reward, safety layer, optimal torque allocator |
| `thermalvehicle.py` | Coolant network, two-node motor thermal model, longitudinal dynamics |
| `penn_models.py` | NumPy inference of the trained powertrain and battery PENN sub-modules |
| `heat_pump_map.py` | 4D heat-pump capacity and compressor power lookup |
| `experts.py` | Rule-based expert controllers (`LowTempExpertFullAligned`, `HighTempExpertFullAligned`, `LowTempHeatPumpFirstRule`) |
| `algos.py`, `bc_init.py` | Policy loader (DDPG, TD3, SAC, PPO) and optional behaviour-cloning warm-up |
| `train.py` | Training entry point (100 parallel environments, periodic validation on 6 fixed conditions) |
| `evaluate.py` | Evaluation on the test condition, ambient temperature sweeps, real driving cycles and torque-allocation ablations |
| `inputs/` | `CLTC_WLTC.csv`, `cop/compressor_map.npz`, `motor_maps/*.csv` |
| `models/penn/` | `power_penn.npz`, `battery_penn.npz` (NumPy weights of the embedded PENNs) |
| `models/ddpg_{low,high}_s{40,41,42}/` | Released PENN-DDPG checkpoints (`ddpg_final.zip`, `vecnormalize.pkl`, `run_config.json`) |
| `examples/evaluate_ddpg.py` | One-command evaluation reproducing the manuscript test-condition results |
| `examples/export_penn_weights.py` | Exports `Battery/` and `Powertrain/` Keras checkpoints to `models/penn/*.npz` and verifies parity |

## Quick start

Evaluate the three released PENN-DDPG seeds against the expert controller and
the expert with optimal torque split:

```bash
python examples/evaluate_ddpg.py --scenario low
python examples/evaluate_ddpg.py --scenario high
```

Expected test-condition energies (mean +/- s.d. across seeds 40, 41, 42):

| Scenario | PENN-DDPG | Expert + optimal split | Expert rule |
|---|---|---|---|
| Cold (`-10 degC`) | `6.79 +/- 0.10 kWh` (`10.52 K`) | `7.52 kWh` (`11.12 K`) | `8.26 kWh` (`11.08 K`) |
| Hot (`45 degC`) | `6.71 +/- 0.02 kWh` (`4.66 K`) | `6.64 kWh` (`4.82 K`) | `7.64 kWh` (`4.82 K`) |

Verify or re-export the embedded NumPy PENN weights from the `Battery/` and
`Powertrain/` Keras checkpoints:

```bash
python examples/export_penn_weights.py --verify
```

Run the torque-allocation attribution ablations (Fig. 7):

```bash
# Allocator using the uncorrected efficiency maps (PHY) instead of PENN:
python evaluate.py --scenario low --run-dir models/ddpg_low_s40 models/ddpg_low_s41 models/ddpg_low_s42 \
    --split-efficiency table --expert --baseline-split both --output outputs/eval_low_map

# Fixed front-axle torque share (0.40 traction, 0.55 braking):
python evaluate.py --scenario low --run-dir models/ddpg_low_s40 models/ddpg_low_s41 models/ddpg_low_s42 \
    --fixed-split 0.40,0.55 --expert --output outputs/eval_low_fixed
```

Train a new PENN-DDPG policy (cold scenario, seed 40, 3,000 episodes across 100
parallel environments):

```bash
python train.py --scenario low  --seed 40 --algo ddpg --episodes 3000 \
    --control-dt 5  --wT 0.25 --lr 3e-4 --utd 2.0 --torque-split optimal \
    --temp-reference expert --output-dir runs/ddpg_low_s40

python train.py --scenario high --seed 40 --algo ddpg --episodes 3000 \
    --control-dt 10 --wT 1.0  --lr 3e-4 --utd 2.0 --torque-split optimal \
    --temp-reference expert --output-dir runs/ddpg_high_s40
```
