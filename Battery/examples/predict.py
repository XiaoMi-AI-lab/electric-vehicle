"""Run the released battery PENN on the bundled sample data.

    python Battery/examples/predict.py --split test

Each segment is rolled out open loop from its first measured state, driven only
by the measured current, coolant inlet temperature, pump flow, vehicle speed and
ambient temperature. Prints the pooled and per-segment error of the pack voltage
and pack temperature and writes every prediction to ``predictions_<split>.csv``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from src.config import DATASET_ROOT                            # noqa: E402
from src.data_io import list_csv_files, read_sequence_tensor  # noqa: E402
from src.battery_constants import get_battery_constants       # noqa: E402
from src.penn_model import load_battery_penn_model            # noqa: E402
from src.simulation import BatchRunner, iter_evaluations      # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--data-dir", type=Path, default=DATASET_ROOT)
    parser.add_argument("--model", type=Path, default=PKG / "models" / "battery_penn" / "model.keras")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model = load_battery_penn_model(args.model)
    runner = BatchRunner(model, get_battery_constants())
    files = list_csv_files(args.data_dir / args.split)
    sequences = {path: read_sequence_tensor(path) for path in files}

    rows, volts, temps = [], [], []
    print(f"{'segment':<34}{'rows':>6}{'voltage RMSE (V)':>18}{'T RMSE (degC)':>15}")
    for path, _, result in iter_evaluations(runner, files, sequences, batch_size=4):
        ev = result["pred"]["PackVoltage"] - result["true"]["PackVoltage"]
        et = result["pred"]["PackT"] - result["true"]["PackT"]
        print(f"{path.name[:33]:<34}{len(ev):>6}"
              f"{np.sqrt(np.mean(ev ** 2)):>18.2f}{np.sqrt(np.mean(et ** 2)):>15.2f}")
        volts.append(ev ** 2)
        temps.append(et ** 2)
        rows.append(pd.DataFrame({"segment": path.name,
                                  "voltage_pred_V": result["pred"]["PackVoltage"],
                                  "voltage_true_V": result["true"]["PackVoltage"],
                                  "packT_pred_C": result["pred"]["PackT"],
                                  "packT_true_C": result["true"]["PackT"]}))
    print(f"\npooled voltage RMSE: {np.sqrt(np.concatenate(volts).mean()):.2f} V   "
          f"pack-temperature RMSE: {np.sqrt(np.concatenate(temps).mean()):.2f} degC")
    target = args.output or Path(f"predictions_{args.split}.csv")
    pd.concat(rows).to_csv(target, index=False)
    print(f"predictions written to {target}")


if __name__ == "__main__":
    main()
