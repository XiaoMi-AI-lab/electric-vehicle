"""Motor-efficiency map readers."""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def read_eta_map_rpm(file_path: Path) -> Dict[str, np.ndarray]:
    """Read an efficiency map with torque rows and motor-speed columns.

    Returns ``motor_speed`` (rpm), ``motor_torque`` (N m), and an efficiency
    matrix with shape ``(len(torque), len(speed))``.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Efficiency-map file does not exist: {file_path}")

    df = None
    errors = []
    for encoding in ("utf-8-sig", "utf-8", "gbk"):
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(file_path, index_col=0, encoding=encoding, sep=sep)
                break
            except Exception as exc:
                errors.append(f"{encoding}/{sep}: {exc}")
        if df is not None:
            break
    if df is None:
        raise RuntimeError(f"Unable to read efficiency map: {file_path}\n" + "\n".join(errors))

    def to_float_array(values):
        out = []
        for value in values:
            s = str(value).strip().lower().replace("rpm", "").replace("nm", "")
            s = s.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
            out.append(float(s))
        return np.array(out, dtype=np.float32)

    motor_torque = to_float_array(df.index.to_list())
    motor_speed = to_float_array(df.columns.to_list())
    efficiency = df.to_numpy(dtype=np.float32)

    torque_order = np.argsort(motor_torque)
    speed_order = np.argsort(motor_speed)
    motor_torque = motor_torque[torque_order]
    motor_speed = motor_speed[speed_order]
    efficiency = efficiency[np.ix_(torque_order, speed_order)]
    efficiency = np.where(np.isfinite(efficiency), efficiency, 0.01).astype(np.float32)

    return {
        "motor_speed": motor_speed,
        "motor_torque": motor_torque,
        "efficiency": efficiency,
    }


def load_default_maps(map_dir: Path):
    """Load the four motor-efficiency maps required by the model."""
    map_dir = Path(map_dir)
    return (
        read_eta_map_rpm(map_dir / "Fmotor_Drveff.csv"),
        read_eta_map_rpm(map_dir / "Fmotor_Brkeff.csv"),
        read_eta_map_rpm(map_dir / "Rmotor_Drveff.csv"),
        read_eta_map_rpm(map_dir / "Rmotor_Brkeff.csv"),
    )
