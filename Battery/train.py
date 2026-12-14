"""Train on the train split, select checkpoints on the val split; never open the test split."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
import time

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from src.config import DATASET_ROOT, LOSS_WEIGHTS, OUTPUT_ROOT, bundle_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATASET_ROOT)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--run-name", default=None, help="new output subdirectory; must not already exist")
    parser.add_argument("--output-dir", type=Path, default=None, help="optional complete run directory")
    parser.add_argument("--patience", type=int, default=0, help="validation early stopping; 0 disables it")
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--max-train-files", type=int, default=None)
    parser.add_argument("--max-val-files", type=int, default=None)
    parser.add_argument("--max-steps-per-file", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8, help="independent sequences per optimizer update; 1 preserves per-file update frequency")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--check-data", action="store_true", help="check all three data splits without importing TensorFlow")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--require-gpu", action="store_true", help="fail rather than train on CPU if no GPU is visible")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.patience < 0 or args.min_delta < 0 or args.batch_size < 1 or args.eval_batch_size < 1:
        parser.error("epochs/lr must be positive; patience/min-delta must be nonnegative")
    for name in ("max_train_files", "max_val_files", "max_steps_per_file"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if args.run_name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("run-name must be a simple directory name")
    return args


def main():
    args = parse_args()
    from src.dataset import check_dataset, file_sha256

    if args.check_data:
        print(json.dumps(check_dataset(args.data_dir), ensure_ascii=False, indent=2))
        return

    # Training checks only train/val files. The held-out test CSVs are not opened.
    checked = check_dataset(args.data_dir, splits=("train", "val"))
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit("Install Batterymodel_fast/requirements.txt in a Python 3.10/3.11 environment first.") from exc
    if not tf.__version__.startswith("2.15."):
        raise SystemExit("This bundle targets TensorFlow/Keras 2.15; use the supplied requirements in a separate environment.")
    import numpy as np
    from tqdm import tqdm
    from src.battery_constants import get_battery_constants
    from src.data_io import list_csv_files, read_sequence_tensor, write_file_list
    from src.metrics import LOSS_KEYS, WeightedLosses, losses_from_result
    from src.penn_model import build_battery_penn_model
    from src.run_utils import effective_steps, save_json
    from src.simulation import BatchRunner, pack_sequences, sequence_batches

    devices = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not devices:
        raise SystemExit("No TensorFlow GPU is visible; check the server environment before starting training.")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.run_functions_eagerly(False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    train_files = list_csv_files(args.data_dir / "train", args.max_train_files)
    val_files = list_csv_files(args.data_dir / "val", args.max_val_files)
    if not train_files or not val_files:
        raise ValueError("Both training and validation data are required.")
    sequences = {path: read_sequence_tensor(path) for path in train_files + val_files}
    if args.max_steps_per_file is not None:
        sequences = {path: sequence[:args.max_steps_per_file+1] for path,sequence in sequences.items()}
    run_name = args.run_name or f"battery_fast_seed{args.seed}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    run_dir = args.output_dir.resolve() if args.output_dir else OUTPUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    model_dir, log_dir = run_dir / "models", run_dir / "logs"
    model_dir.mkdir()
    log_dir.mkdir()
    write_file_list(train_files, log_dir / "train_files.txt", args.data_dir)
    write_file_list(val_files, log_dir / "val_files.txt", args.data_dir)
    versions = {name: importlib.metadata.version(name) for name in ("tensorflow", "numpy", "pandas", "h5py", "matplotlib", "tqdm")}
    run_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "platform": platform.platform(), "packages": versions,
        "data_dir": bundle_path(args.data_dir), "run_dir": bundle_path(run_dir),
        "seed": args.seed, "epochs_requested": args.epochs, "learning_rate": args.lr,
        "patience": args.patience, "min_delta": args.min_delta, "loss_weights": LOSS_WEIGHTS,
        "soc_loss_optimized": False, "aggregate": "weighted by predicted transitions (sequence length minus one)",
        "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
        "training_objective": "mean of per-file weighted MSE; one update per batch; states remain autoregressive within each file",
        "execution": "compiled TensorFlow loop; parallel independent sequences; length bucketing and masked padding",
        "selection": "minimum validation total_loss; no test evaluation during training",
        "dataset_check": checked, "gpu_devices": [device.name for device in devices],
        "limits": {name: getattr(args, name) for name in ("max_train_files", "max_val_files", "max_steps_per_file")},
        "source_sha256": {p.relative_to(PACKAGE_ROOT).as_posix(): file_sha256(p)
                          for folder in (PACKAGE_ROOT / "src", PACKAGE_ROOT / "scripts") for p in sorted(folder.glob("*.py"))},
    }
    save_json(log_dir / "run_config.json", run_config)
    (log_dir / "installed_packages.txt").write_text("\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata.get('Name'))) + "\n", encoding="utf-8")

    model = build_battery_penn_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr)
    constants = get_battery_constants()
    runner = BatchRunner(model, constants, optimizer)
    metric_names = list(LOSS_KEYS) + ["rmse_voltage", "rmse_temperature", "rmse_outlet", "rmse_soc"]
    epoch_fields = ["epoch", "seconds", "is_best"] + [f"{split}_{key}" for split in ("train", "val") for key in ["files", "steps"] + metric_names]
    best, best_epoch, stale = float("inf"), 0, 0
    start = time.monotonic()
    with (log_dir / "history_epoch.csv").open("w", newline="", encoding="utf-8") as ef, (log_dir / "history_sequence.csv").open("w", newline="", encoding="utf-8") as sf:
        epoch_writer = csv.DictWriter(ef, fieldnames=epoch_fields)
        sequence_writer = csv.DictWriter(sf, fieldnames=["epoch", "split", "file", "steps"] + list(LOSS_KEYS))
        epoch_writer.writeheader()
        sequence_writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            random.shuffle(train_files)
            summaries = {}
            for split, files in (("train", train_files), ("val", val_files)):
                accumulator = WeightedLosses()
                batch_size = args.batch_size if split == "train" else args.eval_batch_size
                batches = list(sequence_batches(files, sequences, batch_size))
                progress = tqdm(batches, desc=f"Epoch {epoch}/{args.epochs} {split}")
                for paths in progress:
                    packed, lengths = pack_sequences([sequences[path] for path in paths])
                    function = runner.train if split == "train" else runner.evaluate
                    values = {key:value.numpy() for key,value in function(packed, lengths).items()}
                    for index,path in enumerate(paths):
                        losses = {key:float(value[index]) for key,value in values.items()}
                        steps = len(sequences[path])-1
                        accumulator.add(losses, steps)
                        sequence_writer.writerow({"epoch": epoch, "split": split, "file": bundle_path(path), "steps": steps, **losses})
                    progress.set_postfix(loss=f"{float(np.mean(values['total_loss'])):.6g}")
                summaries[split] = accumulator.result()
            improved = summaries["val"]["total_loss"] < best - args.min_delta
            if improved:
                best, best_epoch, stale = summaries["val"]["total_loss"], epoch, 0
                model.save(model_dir / "best.keras")
                save_json(log_dir / "best_validation.json", {"epoch": epoch, "metrics": summaries["val"]})
            else:
                stale += 1
            model.save(model_dir / "latest.keras")
            row = {"epoch": epoch, "seconds": time.monotonic() - start, "is_best": int(improved)}
            for split, values in summaries.items():
                row.update({f"{split}_{key}": value for key, value in values.items()})
            epoch_writer.writerow(row)
            ef.flush()
            sf.flush()
            print(f"Epoch {epoch}: train={summaries['train']['total_loss']:.6g}, val={summaries['val']['total_loss']:.6g}, best_epoch={best_epoch}", flush=True)
            if args.patience and stale >= args.patience:
                break
    model.save(model_dir / "final.keras")
    save_json(log_dir / "completion.json", {"epochs_completed": epoch, "best_epoch": best_epoch,
              "best_validation_loss": best, "seconds": time.monotonic() - start,
              "test_evaluated": False, "optimizer_updates": int(optimizer.iterations.numpy()),
              "best_model": bundle_path(model_dir / "best.keras")})
    print(f"Best model: {model_dir / 'best.keras'}")
    print("Training finished. Use scripts/test_penn.py for the held-out test set.")


if __name__ == "__main__":
    main()
