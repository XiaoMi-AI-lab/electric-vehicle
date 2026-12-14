"""Run the released powertrain PENN on the bundled sample data.

    python Powertrain/examples/predict.py --split test

Prints the pooled and per-segment RMSE of the drive power (front + rear motor)
and writes the predictions of every segment to ``predictions_<split>.csv``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
from src.config import DATASET_ROOT                      # noqa: E402
from src.data_io import load_file_list, prepare_sequence  # noqa: E402
from src.inference import TrainedRun                    # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--data-dir", type=Path, default=DATASET_ROOT)
    parser.add_argument("--model-dir", type=Path, default=PKG / "models" / "rearhist_A_hist_s40")
    parser.add_argument("--output", type=Path, default=None, help="CSV with all predictions")
    args = parser.parse_args()

    run = TrainedRun(args.model_dir)
    files = load_file_list(args.data_dir / f"{args.split}_files.txt", args.data_dir)
    rows, squared, measured = [], [], []
    print(f"{'segment':<32}{'rows':>6}{'drive RMSE (kW)':>17}")
    for path in files:
        sequence = prepare_sequence(path)
        out = run.predict_power(sequence)
        truth = sequence[:, 10] + sequence[:, 15]  # measured front + rear motor power
        error = out["drive_kw"] - truth
        print(f"{path.name[:31]:<32}{len(truth):>6}{np.sqrt(np.mean(error ** 2)):>17.2f}")
        rows.append(pd.DataFrame({"segment": path.name, "t_s": out["time_s"],
                                  "drive_kw_pred": out["drive_kw"], "drive_kw_meas": truth,
                                  "front_kw_pred": out["front_kw"], "rear_kw_pred": out["rear_kw"]}))
        squared.append(error ** 2)
        measured.append(truth)
    pooled = np.sqrt(np.concatenate(squared).mean())
    mean_abs = np.concatenate(measured)
    print(f"\npooled drive-power RMSE: {pooled:.2f} kW  "
          f"({100 * pooled / np.mean(np.abs(mean_abs)):.1f} % of the mean |power|)")
    if args.output or len(files):
        target = args.output or Path(f"predictions_{args.split}.csv")
        pd.concat(rows).to_csv(target, index=False)
        print(f"predictions written to {target}")


if __name__ == "__main__":
    main()
