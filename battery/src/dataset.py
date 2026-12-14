"""Structural checks for the released battery sample split.

The public sample carries no checksum manifest: every CSV is validated by
content (schema, one-second sampling, finite signals) instead.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASET_ROOT, RAW_COLUMN_MAPPING
from .data_io import list_csv_files, read_sequence_tensor

SPLIT_FOLDERS = {"train": "train", "val": "val", "test": "test"}


def file_sha256(path):
    """Checksum helper kept for run manifests written by ``train.py``."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_dataset(data_dir=DATASET_ROOT, splits=("train", "val", "test")):
    """Validate every released CSV in the requested splits."""
    root = Path(data_dir).resolve()
    summary = {}
    for split in splits:
        folder = root / SPLIT_FOLDERS[split]
        files = list_csv_files(folder)
        listed = [root / line.strip() for line in
                  (root / f"{split}_files.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        if not files or set(files) != set(listed) or len(listed) != len(set(listed)):
            raise ValueError(f"{split}: CSV folder and file list differ.")
        rows = 0
        for path in files:
            frame = pd.read_csv(path, dtype={"vin": str, "date": str})
            required = list(RAW_COLUMN_MAPPING) + ["vin", "date", "ts"]
            if not set(required).issubset(frame.columns):
                raise ValueError(f"{split}: {path.name} is missing a raw signal or provenance column.")
            values = frame[list(RAW_COLUMN_MAPPING)].to_numpy(dtype=float)
            if len(frame) < 2 or not np.isfinite(values).all():
                raise ValueError(f"{split}: {path.name} is too short or contains non-finite signals.")
            times = frame.ts.to_numpy(dtype=float)
            if not np.equal(np.diff(times), 1).all():
                raise ValueError(f"{split}: {path.name} is not sampled at one-second intervals.")
            if len(frame[["vin", "date"]].drop_duplicates()) != 1:
                raise ValueError(f"{split}: {path.name} mixes vehicles or days.")
            rows += len(read_sequence_tensor(path))
        summary[split] = {"files": len(files), "rows": rows}
    return {"splits": summary, "training_started": False}
