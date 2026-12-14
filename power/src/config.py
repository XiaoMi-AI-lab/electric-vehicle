"""Portable powertrain paths, model schema and vehicle parameters."""

from pathlib import Path
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = PACKAGE_ROOT.parent
DATASET_ROOT = PACKAGE_ROOT / "data"
TRAIN_DATA_DIR = DATASET_ROOT / "train"
VAL_DATA_DIR = DATASET_ROOT / "val"
TEST_DATA_DIR = DATASET_ROOT / "test"
MAP_DIR = PACKAGE_ROOT / "assets" / "motor_maps"
OUTPUT_ROOT = PACKAGE_ROOT / "outputs"
SLOPE_RAW_COLUMN = "vculgtslopfordisp"
MAP_NAMES = ("Fmotor_Drveff.csv", "Fmotor_Brkeff.csv", "Rmotor_Drveff.csv", "Rmotor_Brkeff.csv")
LOSS_WEIGHTS = {"loss_p_total": 1.0, "loss_p_f": 1.0, "loss_p_r": 1.0,
                "loss_tout_f": 0.1, "loss_tout_r": 0.1}

# Standard column order shared by training and testing.
# Important: sequence code indexes columns by position, so keep this order stable.
REQUIRED_COLUMNS = [
    "ts",
    "v_tgt",
    "Slope",
    "Ubat",
    "Ibat",
    "SOC",
    "Spd_Fmotor",
    "Trq_Fmotor",
    "Cur_Fmotor",
    "U_Fmotor",
    "P_Fmotor",
    "Spd_Rmotor",
    "Trq_Rmotor",
    "Cur_Rmotor",
    "U_Rmotor",
    "P_Rmotor",
    "P_elec_tot",
    "ags_open",
    "Tin_front",
    "Tout_front",
    "Tin_rear",
    "Tout_rear",
    "T_Fmotor",
    "T_Rmotor",
    "mdot_front",
    "mdot_rear",
    "Tout_Batt",
    "Brk_masterCylinder_pressure",
    "Brk_Cylinder_pressure",
]


# Mapping from raw CAN signal names to the standardized project schema.
RENAME_MAPPING = {
    "ts": "ts",
    "vehspd": "v_tgt",
    "vculgtslopfordisp": "Slope",
    "BrkSysAxRoadSlope": "Slope",
    "prsntloaddata": "Load",
    "HvBattActBusU": "Ubat",
    "HvBattActCur": "Ibat",
    "BattSocRaw": "SOC",
    "FrntMotActSpd": "Spd_Fmotor",
    "FrntMotActTq": "Trq_Fmotor",
    "FrntMotActCur": "Cur_Fmotor",
    "FrntMotActU": "U_Fmotor",
    "ReMotActSpd": "Spd_Rmotor",
    "ReMotActTq": "Trq_Rmotor",
    "ReMotActCur": "Cur_Rmotor",
    "ReMotActU": "U_Rmotor",
    "AgsaActPosn": "ags_open",
    "HvBattInletCooltT": "Tin_front",
    "FrntMotCooltT": "Tout_front",
    "ReMotCooltT": "Tout_rear",
    "FrntMotMotT": "T_Fmotor",
    "ReMotMotT": "T_Rmotor",
    "FrntMotCooltCircFlowEstimd": "mdot_front",
    "ReMotCooltCircFlowEstimd": "mdot_rear",
    "hvbattoutletcooltt": "Tout_Batt",
    "bcpmstcylp": "Brk_masterCylinder_pressure",
    "mstcylpcmp": "Brk_Cylinder_pressure",
}

FEATURE_GROUPS = [
    ["v_tgt", "Slope", "SOC", "P_Fmotor", "Trq_Fmotor", "Spd_Fmotor"],
    ["v_tgt", "Slope", "SOC", "P_Rmotor", "Trq_Rmotor", "Spd_Rmotor"],
    ["v_tgt", "Slope", "SOC", "Trq_Fmotor", "Spd_Fmotor", "Trq_Rmotor", "Spd_Rmotor"],
    ["v_tgt", "SOC", "ags_open", "Tin_front", "Tout_front", "Tin_rear", "Tout_rear"],
    ["v_tgt", "Slope", "Tin_front", "Tout_front", "T_Fmotor", "mdot_front"],
    ["v_tgt", "Slope", "Tin_rear", "Tout_rear", "T_Rmotor", "mdot_rear"],
    ["v_tgt", "Ubat", "Slope", "SOC", "ags_open", "P_elec_tot", "P_Fmotor", "P_Rmotor"],
]


def bundle_path(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(BUNDLE_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def default_vehicle_params(front_drive_map, front_brake_map, rear_drive_map, rear_brake_map):
    """Return vehicle and motor parameters used by the original training run.

    Efficiency maps are injected so importing this module never performs disk I/O.
    """
    return {
        "dt": 1.0,
        "mass": 2483.0,
        "wheel_radius": 0.34,
        "Cd": 0.20,
        "frontal_area": 2.47,
        "Coe_Energy_recovery": 0.3,
        "Crr": 0.010,
        "k_v": 0.6,
        "motors": [
            {
                "name": "Front",
                "i_fd": 9.913,
                "eta_gb": 0.965,
                "T_max": 338.0,
                "T_min": -338.0,
                "eta_map_drive": front_drive_map,
                "eta_map_brake": front_brake_map,
                "share": 0.45,
                "outer": {
                    "w_grid": np.array([0, 300, 650, 800, 1200, 1600, 2000, 2200]),
                    "T_max_pos": np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),
                    "T_max_neg": -np.array([338, 338, 338, 275, 183, 137.5, 110, 100]),
                },
                "P_max_mech": 212e3,
            },
            {
                "name": "Rear",
                "i_fd": 11.146,
                "eta_gb": 0.965,
                "T_max": 528.0,
                "T_min": -528.0,
                "eta_map_drive": rear_drive_map,
                "eta_map_brake": rear_brake_map,
                "share": 0.55,
                "beta_cool": 0.8,
                "outer": {
                    "w_grid": np.array([0, 300, 545, 800, 1200, 1600, 2000, 2304]),
                    "T_max_pos": np.array([528, 528, 528, 360, 240, 180, 144, 125.0]),
                    "T_max_neg": -np.array([528, 528, 528, 360, 240, 180, 144, 125.0]),
                },
                "P_max_mech": 277e3,
            },
        ],
        "cp_cool": 3600.0,
        "cp_front": 3600.0,
        "cp_rear": 3600.0,
        "ags_table": {
            "x": [0, 6, 12, 18, 24, 36, 48, 60, 78, 90],
            "y": [0, 0.001, 0.002, 0.004, 0.006, 0.009, 0.012, 0.017, 0.018, 0.018],
            "is_delta": True,
        },
        "cd_min": 0.05,
        "cd_max": 0.9,
    }
