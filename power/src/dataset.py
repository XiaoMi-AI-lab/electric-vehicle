"""Structural checks for the released sample split and the efficiency maps.

The public sample carries no checksum manifest: every CSV is validated by
content (schema, one-second sampling, finite signals) instead.
"""

import hashlib
from pathlib import Path

import numpy as np

from .config import DATASET_ROOT, MAP_DIR, MAP_NAMES, REQUIRED_COLUMNS
from .data_io import load_file_list, read_powertrain_data
from .eta_map import read_eta_map_rpm

SPLIT_FOLDERS = {"train": "train", "val": "val", "test": "test"}


def file_sha256(path):
    """Checksum helper kept for run manifests written by ``train.py``."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_maps(map_dir=MAP_DIR):
    report = {}
    for name in MAP_NAMES:
        table = read_eta_map_rpm(Path(map_dir) / name)
        if not np.all(np.diff(table["motor_speed"]) > 0) or not np.all(np.diff(table["motor_torque"]) > 0):
            raise ValueError("Motor map axes must be strictly increasing.")
        efficiency = table["efficiency"]
        if not np.isfinite(efficiency).all() or np.any(efficiency <= 0) or np.any(efficiency > 1):
            raise ValueError("Motor efficiency must be finite and expressed as a 0-to-1 fraction.")
        report[name] = {"shape": list(efficiency.shape)}
    return report


def check_dataset(data_dir=DATASET_ROOT, map_dir=MAP_DIR, splits=("train", "val", "test")):
    """Validate every released CSV in the requested splits."""
    root = Path(data_dir).resolve()
    report = {}
    for split in splits:
        files = load_file_list(root / f"{split}_files.txt", root)
        if not files or len(files) != len(set(files)):
            raise ValueError(f"{split}: file list is empty or contains duplicates.")
        rows, groups = 0, set()
        for path in files:
            if not path.exists():
                raise ValueError(f"{split}: listed file is missing: {path.name}")
            frame = read_powertrain_data(path)
            values = frame.to_numpy(dtype=np.float32)
            if values.shape != (len(frame), len(REQUIRED_COLUMNS)) or len(values) < 2:
                raise ValueError(f"{split}: {path.name} does not yield {len(REQUIRED_COLUMNS)} signals.")
            if not np.isfinite(values).all():
                raise ValueError(f"{split}: {path.name} contains non-finite signals.")
            if not np.equal(np.diff(values[:, 0]), 1).all():
                raise ValueError(f"{split}: {path.name} is not sampled at one-second intervals.")
            groups.add(path.parent.name)
            rows += len(values)
        report[split] = {"files": len(files), "rows": rows}
    return {"splits": report, "maps": check_maps(map_dir), "training_started": False}
