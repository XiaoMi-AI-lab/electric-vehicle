"""Causal inputs and training-only normalization for the Fig. 8g reconstruction.

Uses the existing 29-column reader and frozen file manifests. No measured
current or power is an input to the power predictor. Temperature histories
end at t; their targets are at t+1. Windows never cross files.
"""
from pathlib import Path
import numpy as np
from .data_io import load_file_list, prepare_sequence
from .stationary_inflow import POLICIES, StationaryInflowRule, inspect_stationary_inflow

POWER_COLUMNS = ((1, 2, 5, 6, 7, 22, 19), (1, 2, 5, 11, 12, 23, 21),
                 (1, 3, 5, 17, 18, 20, 22, 23, 24, 25))
TEMP_COLUMNS = (1, 2, 5, 6, 7, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24, 25)
NORM_KEYS = tuple(f"power_{i}_{part}" for i in range(3) for part in ("min", "span")) + (
    "temp_min", "temp_span", "target_min", "target_span", "power_scale", "energy_scale", "soc_scale")


def validate_sequence(sequence, min_voltage=100.0):
    s = np.asarray(sequence)
    if s.ndim != 2 or s.shape[1] != 29 or len(s) < 2 or not np.isfinite(s).all():
        raise ValueError("Expected at least two finite 29-column rows")
    if not np.all(np.diff(s[:, 0]) == 1):
        raise ValueError("Expected continuous one-second samples")
    if np.any(s[:, 3] < min_voltage):
        raise ValueError(f"Pack voltage below configured {min_voltage:g} V validity threshold")
    if np.any((s[:, 5] < 0) | (s[:, 5] > 100)):
        raise ValueError("Reported SOC outside 0..100 percent")


def load_split(root, split, limit=None, min_voltage=100.0,
               stationary_inflow_policy="report-only", stationary_inflow_rule=None):
    if stationary_inflow_policy not in POLICIES:
        raise ValueError("Unknown stationary-inflow policy")
    rule = stationary_inflow_rule or StationaryInflowRule(min_pack_voltage=min_voltage)
    root = Path(root)
    files = load_file_list(Path(root) / f"{split}_files.txt", Path(root))
    if limit is not None:
        files = files[:limit]
    sequences, rejected, inflow_files = {}, [], []
    excluded_rows = candidate_rows = sustained_rows = eligible_files = eligible_rows = 0
    for path in files:
        sequence = prepare_sequence(path)
        try:
            validate_sequence(sequence, min_voltage)
        except ValueError as exc:
            rejected.append({"file": path.relative_to(root).as_posix(), "reason": str(exc)})
            continue
        eligible_files += 1
        eligible_rows += len(sequence)
        _, _, inflow = inspect_stationary_inflow(sequence, rule)
        candidate_rows += inflow["candidate_rows"]
        sustained_rows += inflow["sustained_rows"]
        if inflow["candidate_rows"]:
            inflow_files.append({"file": path.relative_to(root).as_posix(), **inflow})
        if stationary_inflow_policy == "exclude-files" and inflow["sustained_rows"]:
            excluded_rows += len(sequence)
            rejected.append({"file": path.relative_to(root).as_posix(),
                "reason": "suspected_stationary_inflow; whole file excluded; charging status unconfirmed",
                "rows": len(sequence), "sustained_rows": inflow["sustained_rows"]})
            continue
        sequences[path] = sequence
    if not sequences:
        raise ValueError(f"No valid {split} sequences; see voltage, SOC, time and stationary-inflow policy")
    return sequences, {"listed_files": len(files), "accepted_files": len(sequences), "rejected": rejected,
        "accepted_rows": sum(len(s) for s in sequences.values()),
        "stationary_inflow": {
            "policy": stationary_inflow_policy, "rule": rule.to_dict(),
            "eligible_files_before_inflow_filter": eligible_files,
            "eligible_rows_before_inflow_filter": eligible_rows,
            "candidate_rows": candidate_rows, "sustained_rows": sustained_rows,
            "flagged_files": sum(bool(f["sustained_rows"]) for f in inflow_files),
            "excluded_files": eligible_files-len(sequences), "excluded_rows": excluded_rows,
            "files_with_candidates": inflow_files,
            "note": "Counts include overlapping windows. Whole-file exclusion also removes other rows in those files. No confirmed charging labels."},
        "constant_reported_soc_files": sum(bool(np.ptp(s[:, 5]) == 0) for s in sequences.values()),
        "soc_at_100_fraction": float(np.mean(np.concatenate([s[:, 5] for s in sequences.values()]) == 100))}


def fit_normalization(sequences, capacity_ah=138.0, current_sign=1, soc_target="current-integral",
                      temperature_sequences=None):
    sequences = list(sequences)
    temperature_sequences = sequences if temperature_sequences is None else list(temperature_sequences)
    rows = np.concatenate([s[:-1] for s in sequences]).astype(np.float32)
    temperature_rows = np.concatenate([s[:-1] for s in temperature_sequences]).astype(np.float32)
    targets = np.concatenate([s[1:, [19, 21]] for s in temperature_sequences]).astype(np.float32)
    result = {}
    def add(name, values):
        lo, hi = values.min(axis=0), values.max(axis=0)
        result[name + "_min"] = lo
        result[name + "_span"] = np.where(hi - lo > 1e-6, hi - lo, 1.0).astype(np.float32)
    for i, columns in enumerate(POWER_COLUMNS):
        add(f"power_{i}", rows[:, columns])
    add("temp", temperature_rows[:, TEMP_COLUMNS])
    add("target", targets)
    p = np.column_stack((rows[:, 10], rows[:, 15], rows[:, 10] + rows[:, 15],
                         current_sign * rows[:, 3] * rows[:, 4] / 1000))
    result["power_scale"] = np.maximum(np.std(p, axis=0), 1.0).astype(np.float32)
    energy, soc = [], []
    for s in sequences:
        dt = np.diff(s[:, 0]).astype(np.float64)
        energy.append([np.sum((s[:-1, 10] + s[:-1, 15]) * dt) / 3600,
                       np.sum(current_sign * s[:-1, 3] * s[:-1, 4] * dt) / 3.6e6])
        soc.append(s[-1, 5] - s[0, 5] if soc_target == "reported" else
                   -100 * np.sum(current_sign * s[:-1, 4] * dt) / (3600 * capacity_ah))
    result["energy_scale"] = np.maximum(np.std(energy, axis=0), 0.01).astype(np.float32)
    result["soc_scale"] = np.float32(max(float(np.std(soc)), 0.1))
    return result


def save_normalization(path, norm):
    np.savez(path, **norm)


def load_normalization(path):
    with np.load(path, allow_pickle=False) as archive:
        norm = {key: archive[key].astype(np.float32) for key in NORM_KEYS}
    shapes = {**{f"power_{i}_{p}": (len(c),) for i, c in enumerate(POWER_COLUMNS) for p in ("min", "span")},
              "temp_min": (16,), "temp_span": (16,), "target_min": (2,), "target_span": (2,),
              "power_scale": (4,), "energy_scale": (2,), "soc_scale": ()}
    for key, value in norm.items():
        if value.shape != shapes[key] or not np.isfinite(value).all():
            raise ValueError(f"Invalid normalization {key}")
        if (key.endswith("span") or key.endswith("scale")) and np.any(value <= 0):
            raise ValueError(f"Nonpositive normalization {key}")
    return norm


def temperature_batches(sequence, norm, lookback=32, batch_size=256, rng=None):
    # Build only one mini-batch at a time, not an entire million-row window tensor.
    x = (sequence[:, TEMP_COLUMNS] - norm["temp_min"]) / norm["temp_span"]
    targets = np.arange(lookback, len(sequence))
    if rng is not None:
        rng.shuffle(targets)
    for start in range(0, len(targets), batch_size):
        indices = targets[start:start + batch_size]
        windows = np.stack([x[i-lookback:i] for i in indices]).astype(np.float32)
        y = (sequence[indices][:, [19, 21]] - norm["target_min"]) / norm["target_span"]
        yield windows, y.astype(np.float32), indices
