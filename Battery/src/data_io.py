from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, RAW_COLUMN_MAPPING


def list_csv_files(folder: Path, max_files: int | None = None) -> list[Path]:
    """List CSV files in deterministic filename order."""
    files = sorted(Path(folder).glob("*.csv"))
    if max_files is not None:
        files = files[: int(max_files)]
    return files


def read_battery_csv(file_path: Path) -> pd.DataFrame:
    """Read one battery sequence into the nine-column PENN schema.

    The source logs contain minimum/maximum SOC and temperature. As in the
    original implementation:
    - PackSOC = (PackSOCmax + PackSOCmin) / 2
    - PackT = (PackTmax + PackTmin) / 2
    - PackCurrent is negated so positive current denotes charging.
    """
    df = pd.read_csv(file_path, encoding="utf-8", low_memory=False)
    df = df.rename(columns=RAW_COLUMN_MAPPING)

    df["PackSOC"] = (df["PackSOCmax"] + df["PackSOCmin"]) / 2.0
    df["PackT"] = (df["PackTmax"] + df["PackTmin"]) / 2.0
    df["PackCurrent"] = -df["PackCurrent"]

    processed = df[FEATURE_COLUMNS].ffill().bfill()
    if processed.isnull().values.any():
        missing = processed.columns[processed.isnull().any()].tolist()
        raise ValueError(f"{file_path.name} still contains missing fields: {missing}")
    return processed


def read_sequence_tensor(file_path: Path) -> np.ndarray:
    """Return a float32 array with shape ``(T, 9)``."""
    return read_battery_csv(file_path).to_numpy(dtype=np.float32)


def write_file_list(files: Iterable[Path], save_path: Path, base_dir: Path) -> None:
    """Write relative paths for an auditable data split."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [str(Path(f).resolve().relative_to(base_dir.resolve())) for f in files]
    save_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
