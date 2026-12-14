"""Train the two Fig. 8g branches using the frozen Power_data split."""
from pathlib import Path
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
import platform
import sys
import time

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from src.config import DATASET_ROOT, MAP_DIR
from src.run_utils import save_json


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATASET_ROOT)
    p.add_argument("--map-dir", type=Path, default=MAP_DIR)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lookback", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--power-lr", type=float, default=3e-4)
    p.add_argument("--temperature-lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=40)
    p.add_argument("--patience", type=int, default=15, help="per-branch early stop, 0 disables")
    p.add_argument("--lr-patience", type=int, default=5)
    p.add_argument("--power-monitor", choices=("drive-rmse", "objective"), default="drive-rmse",
                   help="validation metric for power early stopping/LR decay (default: drive-rmse, kW); both best checkpoints are saved")
    p.add_argument("--capacity-ah", type=float, default=138.0)
    p.add_argument("--current-sign", type=int, choices=(-1, 1), default=1)
    p.add_argument("--soc-target", choices=("current-integral", "reported"), default="current-integral")
    p.add_argument("--energy-weight", type=float, default=1.0)
    p.add_argument("--soc-weight", type=float, default=1.0)
    p.add_argument("--eta-min", type=float, default=0.05)
    p.add_argument("--eta-max", type=float, default=0.995)
    p.add_argument("--boundary-limit-kw", type=float, default=50.0)
    p.add_argument("--rear-history", action="store_true",
                   help="rear branch also sees t-1 speed/torque, their changes and mechanical power (causal; no measured current/power)")
    p.add_argument("--rear-additive-limit-kw", type=float, default=0.0,
                   help="if >0, add a rear electrical-power term bounded to +/- this many kW (zero at start)")
    p.add_argument("--min-pack-voltage", type=float, default=100.0)
    p.add_argument("--stationary-inflow-policy", choices=("report-only", "exclude-files"),
                   default="exclude-files",
                   help="exclude whole files with sustained stationary electrical inflow (default), or report candidates only; not confirmed charging labels")
    p.add_argument("--power-conflict-policy", choices=("split", "off"), default="split",
                   help="split power/energy/SOC into contiguous compatible segments; temperature keeps full files")
    p.add_argument("--power-conflict-threshold-kw", type=float, default=20.0,
                   help="rear label distance from the configured efficiency interval; default 20 kW")
    p.add_argument("--row-continuity-policy", choices=("split", "off"), default="split",
                   help="cut CSV windows where row_num shows spliced, repeated or reordered records (default); "
                        "off keeps whole files as before")
    p.add_argument("--row-gap-limit", type=int, default=10,
                   help="largest forward row_num step still joined; 1 cuts at every skipped record")
    p.add_argument("--max-train-files", type=int)
    p.add_argument("--max-val-files", type=int)
    device = p.add_mutually_exclusive_group()
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--require-gpu", action="store_true")
    args = p.parse_args()
    for name in ("epochs", "lookback", "batch_size", "lr_patience", "power_lr", "temperature_lr",
                 "capacity_ah", "boundary_limit_kw", "min_pack_voltage", "power_conflict_threshold_kw",
                 "row_gap_limit"):
        if not getattr(args, name) > 0:
            p.error(f"{name} must be positive")
    if args.patience < 0 or any(v is not None and v < 1 for v in (args.max_train_files, args.max_val_files)):
        p.error("Invalid patience or file limit")
    if args.rear_additive_limit_kw < 0:
        p.error("rear_additive_limit_kw must be nonnegative")
    return args


def main():
    args = parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import numpy as np
    import tensorflow as tf
    from tqdm import tqdm
    from src.config import default_vehicle_params
    from src.dataset import check_dataset, file_sha256
    from src.eta_map import load_default_maps
    from src.manuscript_data import load_split, fit_normalization, save_normalization, temperature_batches, POWER_COLUMNS, TEMP_COLUMNS
    from src.manuscript_model import build_power_model, build_temperature_model
    from src.manuscript_physics import PhysicsConfig, PowerRunner, TemperatureRunner, base_efficiencies, REAR_HISTORY_FEATURES
    from src.manuscript_evaluation import evaluate_domains
    from src.power_selection import PowerSelection, CHECKPOINTS
    from src.stationary_inflow import StationaryInflowRule
    from src.power_conflict import PowerConflictRule, build_power_sequences, slice_efficiencies
    from src.row_continuity import (RowContinuityRule, read_row_ids, build_row_pieces, describe_power_segments,
                                    save_piece_table, temperature_windows)
    if not tf.__version__.startswith("2.15."):
        raise SystemExit("Use the supplied TensorFlow 2.15 environment")
    devices = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not devices:
        raise SystemExit("No TensorFlow GPU visible")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    physics = PhysicsConfig(args.capacity_ah, args.current_sign, args.soc_target, args.eta_min,
                            args.eta_max, args.energy_weight, args.soc_weight,
                            int(args.rear_history), args.rear_additive_limit_kw)
    conflict_rule = PowerConflictRule(threshold_kw=args.power_conflict_threshold_kw,
                                      eta_min=args.eta_min, eta_max=args.eta_max)
    continuity_rule = RowContinuityRule(max_forward_gap_rows=args.row_gap_limit)
    continuity_on = args.row_continuity_policy == "split"
    # Checks use only train/validation data. Test data is never opened here.
    checked = check_dataset(args.data_dir, args.map_dir, splits=("train", "val"))
    inflow_rule = StationaryInflowRule(min_pack_voltage=args.min_pack_voltage, current_sign=args.current_sign)
    train, train_audit = load_split(args.data_dir, "train", args.max_train_files, args.min_pack_voltage,
                                    args.stationary_inflow_policy, inflow_rule)
    val, val_audit = load_split(args.data_dir, "val", args.max_val_files, args.min_pack_voltage,
                                args.stationary_inflow_policy, inflow_rule)
    # Pieces never cross a row_num splice; power-conflict segments are cut inside pieces.
    train_pieces, train_continuity, train_piece_meta = build_row_pieces(
        train, read_row_ids(train) if continuity_on else None, args.data_dir, args.row_continuity_policy, continuity_rule)
    val_pieces, val_continuity, val_piece_meta = build_row_pieces(
        val, read_row_ids(val) if continuity_on else None, args.data_dir, args.row_continuity_policy, continuity_rule)
    train_power, train_conflict, train_segments = build_power_sequences(
        train_pieces, args.data_dir, args.power_conflict_policy, conflict_rule,
        source_of={key: entry["source_file"] for key, entry in train_piece_meta.items()})
    val_power, val_conflict, val_segments = build_power_sequences(
        val_pieces, args.data_dir, args.power_conflict_policy, conflict_rule,
        source_of={key: entry["source_file"] for key, entry in val_piece_meta.items()})
    train_audit["power_conflict"], val_audit["power_conflict"] = train_conflict, val_conflict
    train_audit["row_continuity"], val_audit["row_continuity"] = train_continuity, val_continuity
    temperature_domain = "row-continuity pieces" if continuity_on else "full pre-conflict files"
    for split, audit, files, pieces in (("train", train_audit, train, train_pieces), ("val", val_audit, val, val_pieces)):
        inflow = audit["stationary_inflow"]
        print(f"{split}: {audit['accepted_files']} accepted files; stationary inflow "
              f"policy={inflow['policy']}, flagged={inflow['flagged_files']}, "
              f"excluded={inflow['excluded_files']} files/{inflow['excluded_rows']} rows", flush=True)
        continuity = audit["row_continuity"]
        print(f"{split}: row continuity policy={continuity['policy']}, gap limit={continuity_rule.max_forward_gap_rows} rows; "
              f"dropped repeated rows={continuity['dropped_repeated_rows']}, cuts backward/repeated/gap="
              f"{continuity['cuts_backward_row_num']}/{continuity['cuts_repeated_row_num_different_signals']}/"
              f"{continuity['cuts_forward_gap']}; pieces={continuity['pieces']} from {continuity['source_files']} files; "
              f"temperature windows={temperature_windows(pieces.values(), args.lookback)}"
              f" (whole files: {temperature_windows(files.values(), args.lookback)})", flush=True)
        conflict = audit["power_conflict"]
        print(f"{split}: power conflict policy={conflict['policy']}, threshold={conflict_rule.threshold_kw:g} kW; "
              f"flagged={conflict['flagged_rows']} rows, power segments={conflict['power_segments']}, "
              f"retained power points={conflict['power_points_retained']}/{conflict['source_power_points']}; "
              f"temperature uses {temperature_domain}", flush=True)
    for name, sequences in (("train", train_pieces), ("val", val_pieces)):
        if not any(len(s) > args.lookback for s in sequences.values()):
            raise ValueError(f"No {name} file or row-continuity piece longer than lookback={args.lookback}")
    norm = fit_normalization(train_power.values(), args.capacity_ah, args.current_sign, args.soc_target,
                              temperature_sequences=train_pieces.values())
    vehicle = default_vehicle_params(*load_default_maps(args.map_dir))
    piece_efficiencies = {p: base_efficiencies(s, vehicle) for p, s in {**train_pieces, **val_pieces}.items()}
    efficiencies = {p: piece_efficiencies[p] if p in piece_efficiencies else base_efficiencies(s, vehicle)
                    for p, s in val.items()}
    power_efficiencies = {**slice_efficiencies(piece_efficiencies, train_segments, args.data_dir),
                          **slice_efficiencies(piece_efficiencies, val_segments, args.data_dir)}
    pieces_by_source = {path: [] for path in train}
    for key, entry in train_piece_meta.items():
        pieces_by_source[args.data_dir / entry["source_file"]].append(key)
    power_by_piece = {key: [] for key in train_pieces}
    for key, entry in train_segments.items():
        power_by_piece[args.data_dir / entry["source_file"]].append(key)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = args.output_dir or PACKAGE / "outputs" / f"manuscript_seed{args.seed}_{stamp}"
    run = run.resolve(); run.mkdir(parents=True, exist_ok=False)
    models, logs = run / "models", run / "logs"
    models.mkdir(); logs.mkdir()
    save_json(logs / "data_quality.json", {"train": train_audit, "val": val_audit})
    for split, segments, piece_meta in (("train", train_segments, train_piece_meta), ("val", val_segments, val_piece_meta)):
        save_json(logs / f"power_segments_{split}.json", {
            path.relative_to(args.data_dir).as_posix(): entry
            for path, entry in describe_power_segments(segments, piece_meta, args.data_dir).items()})
        if continuity_on:
            save_piece_table(logs / f"row_pieces_{split}.csv", piece_meta, args.data_dir)
    save_normalization(models / "manuscript_norm.npz", norm)
    for split, sequences in (("train", train), ("val", val)):
        (logs / f"{split}_files.txt").write_text("\n".join(p.relative_to(args.data_dir).as_posix() for p in sequences)+"\n", encoding="utf-8")
    config = {"format": "power-manuscript-v1", "created_utc": stamp,
              "python": platform.python_version(), "tensorflow": tf.__version__,
              "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "physics": asdict(physics), "lookback": args.lookback, "batch_size": args.batch_size,
              "data_dir": str(args.data_dir.resolve()), "map_dir": str(args.map_dir.resolve()),
              "dataset_check": checked, "data_quality": {"train": train_audit, "val": val_audit},
              "stationary_inflow": {"policy": args.stationary_inflow_policy, "rule": inflow_rule.to_dict(),
                  "meaning": "optional operating-domain exclusion, not confirmed charging status",
                  "scope": "whole files in both branches; identical rule for train/val/test"},
              "power_conflict": {"policy": args.power_conflict_policy, "rule": conflict_rule.to_dict(),
                  "scope": "power/energy/SOC contiguous segments only; temperature retains pre-conflict files",
                  "selection_domain": "filtered-contiguous-segments" if args.power_conflict_policy == "split" else "full-preconflict-files",
                  "full_metrics": "val_full_*; whole files before power-conflict and row-continuity rules; earlier file exclusions remain",
                  "meaning": "experimental label compatibility filter, not confirmed sensor errors"},
              "row_continuity": {"policy": args.row_continuity_policy, "rule": continuity_rule.to_dict(),
                  "scope": "temperature windows and power/energy/SOC segments never cross a cut; val_full_* keeps whole files",
                  "meaning": "ts is renumbered 1..N per CSV; row_num exposes spliced, repeated and reordered records",
                  "time_note": "joined forward gaps keep ts spacing 1 s; true acquisition timing remains unverified"},
              "normalization_sha256": file_sha256(models / "manuscript_norm.npz"),
              "power_feature_indices": POWER_COLUMNS, "temperature_feature_indices": TEMP_COLUMNS,
              "gpu_devices": [d.name for d in devices],
              "soc_adapter": "I_pred=P_pack_pred/U_measured; coulomb counting; not full battery PENN",
              "soc_target_note": "current-integral is a measured-current-derived proxy, not reported BMS SOC",
              "boundary_note": "signed pack-minus-drive residual; not a measured auxiliary component",
              "reproduction_status": "Fig8g structural reconstruction; beta_M/beta_Pa semantics, original weights, metric 0.8329 and exact historical configuration unresolved",
              "temperature_protocol": "past lookback measured CAN rows -> next coolant temperatures; sigmoid output limited by training target range"
                                      + ("; windows stay inside one row-continuity piece" if continuity_on else ""),
              "capacity_source": "138 Ah default inherited from workspace battery_constants.py; confirm vehicle applicability",
              "checkpoint_selection": {"power_monitor": args.power_monitor,
                  "power_best.keras": "minimum validation power_objective",
                  "power_best_rmse.keras": "minimum validation rmse_drive_kw",
                  "temperature_best.keras": "minimum validation temperature_objective",
                  "selection_domain": (f"filtered power segments; {'row-continuity-piece' if continuity_on else 'full-file'} temperature"
                                       if args.power_conflict_policy == "split" or continuity_on else "full-preconflict-files"),
                  "training_loss_changed": args.power_conflict_policy == "split" or continuity_on,
                  "loss_note": "same formulas, power loss/energy/SOC normalization and terminal targets now use each retained segment"},
              "source_sha256": {str(p.relative_to(PACKAGE)).replace('\\', '/'): file_sha256(p)
                                for folder in (PACKAGE / "src", PACKAGE / "scripts") for p in folder.glob("*.py")}}
    save_json(logs / "run_config.json", config)
    power_model = build_power_model(args.boundary_limit_kw, REAR_HISTORY_FEATURES if args.rear_history else 0,
                                    args.rear_additive_limit_kw)
    temp_model = build_temperature_model(args.lookback)
    power_opt = tf.keras.optimizers.Adam(args.power_lr)
    temp_opt = tf.keras.optimizers.Adam(args.temperature_lr)
    power_runner, temp_runner = PowerRunner(power_model, norm, physics, power_opt), TemperatureRunner(temp_model, temp_opt)
    branches = {"power": {"model": power_model, "opt": power_opt, "best": float("inf"), "stale": 0, "best_epoch": 0, "active": True},
                "temperature": {"model": temp_model, "opt": temp_opt, "best": float("inf"), "stale": 0, "best_epoch": 0, "active": True}}
    power_selection = PowerSelection(args.power_monitor, args.patience, args.lr_patience)
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_power_loss, train_temp_loss, temp_count = [], 0.0, 0
        power_trained_this_epoch = branches["power"]["active"]
        paths = list(train); rng.shuffle(paths)
        for path in tqdm(paths, desc=f"Epoch {epoch}/{args.epochs}"):
            for piece in pieces_by_source[path]:
                if branches["power"]["active"]:
                    for segment in power_by_piece[piece]:
                        m = power_runner.train(train_power[segment], power_efficiencies[segment])
                        train_power_loss.append(float(m["loss"].numpy()))
                if branches["temperature"]["active"]:
                    for x, y, _ in temperature_batches(train_pieces[piece], norm, args.lookback, args.batch_size, rng):
                        m = temp_runner.train(x, y)
                        train_temp_loss += len(y)*float(m["loss"].numpy()); temp_count += len(y)
        metrics, full_metrics, _, _ = evaluate_domains(
            power_runner, temp_runner, val, efficiencies, val_power, power_efficiencies,
            norm, args.lookback, args.batch_size, policy=args.power_conflict_policy,
            temperature_sequences=val_pieces if continuity_on else None)
        row = {"epoch": epoch, "elapsed_seconds": time.perf_counter()-started,
               "train_power_objective": float(np.mean(train_power_loss)) if train_power_loss else None,
               "train_temperature_objective": train_temp_loss/temp_count if temp_count else None,
               **{f"val_{k}": v for k, v in metrics.items()},
               **{f"val_full_{k}": v for k, v in full_metrics.items()}}
        for name, branch in branches.items():
            score = metrics[f"{name}_objective"]
            if name == "power":
                if branch["active"]:
                    decision = power_selection.update({**metrics, "full_validation_metrics": full_metrics}, epoch)
                    for criterion in decision["improved"]:
                        branch["model"].save(models / CHECKPOINTS[criterion])
                    if decision["reduce_lr"]:
                        branch["opt"].learning_rate.assign(max(float(branch["opt"].learning_rate.numpy())*.5, 1e-6))
                    branch["active"] = not decision["stop"]
                    # Preserve the old meaning of power_best_epoch/power_best.keras.
                    branch["best_epoch"] = power_selection.best["objective"]["epoch"]
                row.update({
                    "power_best_rmse_epoch": power_selection.best["drive-rmse"]["epoch"],
                    "power_monitor": args.power_monitor,
                    "power_monitor_best_epoch": power_selection.best[args.power_monitor]["epoch"],
                    "power_stale_epochs": power_selection.stale,
                    "power_trained_this_epoch": power_trained_this_epoch,
                    "power_active_next_epoch": branch["active"],
                    "power_last_update_epoch": power_selection.last_update_epoch,
                })
                save_json(logs / "power_selection.json", power_selection.summary())
            elif branch["active"]:
                if score < branch["best"]:
                    branch.update(best=score, stale=0, best_epoch=epoch)
                    branch["model"].save(models / f"{name}_best.keras")
                else:
                    branch["stale"] += 1
                    if branch["stale"] % args.lr_patience == 0:
                        branch["opt"].learning_rate.assign(max(float(branch["opt"].learning_rate.numpy())*.5, 1e-6))
                if args.patience and branch["stale"] >= args.patience:
                    branch["active"] = False
            row[name + "_lr"] = float(branch["opt"].learning_rate.numpy())
            row[name + "_best_epoch"] = branch["best_epoch"]
            branch["model"].save(models / f"{name}_latest.keras")
        history.append(row)
        with (logs / "history_epoch.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
        print(f"Epoch {epoch}: val drive RMSE (conflict={args.power_conflict_policy}, rows={args.row_continuity_policy})="
              f"{metrics['rmse_drive_kw']:.4f} kW; "
              f"full pre-filter drive RMSE={full_metrics['rmse_drive_kw']:.4f} kW; "
              f"power monitor={args.power_monitor}, stale={power_selection.stale}, "
              f"active={branches['power']['active']}; temperatures="
              f"{metrics['rmse_temperature_front_c']:.4f}/{metrics['rmse_temperature_rear_c']:.4f} C", flush=True)
        if not any(b["active"] for b in branches.values()):
            break
    checkpoint_hashes = {f"{name}_best.keras": file_sha256(models / f"{name}_best.keras") for name in branches}
    checkpoint_hashes["power_best_rmse.keras"] = file_sha256(models / "power_best_rmse.keras")
    save_json(models / "checkpoint_manifest.json", {"format": "power-manuscript-v1", "checkpoints": checkpoint_hashes,
               "power_selection": power_selection.summary(),
               "normalization_sha256": file_sha256(models / "manuscript_norm.npz"),
               "run_config_sha256": file_sha256(logs / "run_config.json")})
    save_json(logs / "completion.json", {"epochs_completed": epoch, "seconds": time.perf_counter()-started,
              "best_epochs": {n: b["best_epoch"] for n, b in branches.items()},
              "optimizer_updates": {"power": int(power_opt.iterations.numpy()), "temperature": int(temp_opt.iterations.numpy())},
              "power_selection": power_selection.summary(),
              "power_conflict": config["power_conflict"], "row_continuity": config["row_continuity"],
              "last_epoch_validation_metrics": metrics, "last_epoch_full_validation_metrics": full_metrics,
              "validation_metrics_note": "last epoch values, not re-evaluation of saved best checkpoints",
              "test_evaluated": False, "full_paper_reproduced": False})
    print(f"Run saved: {run}")


if __name__ == "__main__":
    main()
