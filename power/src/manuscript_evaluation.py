"""Explicit pooled point metrics and per-sequence terminal energy/SOC metrics."""
import numpy as np
from .manuscript_data import temperature_batches, TEMP_COLUMNS
from .manuscript_physics import power_losses

POWER_NAMES = ("front_kw", "rear_kw", "drive_kw", "pack_kw")


def predict_temperature(runner, sequence, norm, lookback, batch_size, rollout=False):
    source = sequence.copy() if rollout else sequence
    indices, predictions = [], []
    if rollout:
        # Only the initial lookback temperatures are observed. Other CAN inputs
        # stay externally supplied: this is conditional rollout, not a vehicle simulator.
        for i in range(lookback, len(source)):
            x = (source[i-lookback:i, TEMP_COLUMNS]-norm["temp_min"])/norm["temp_span"]
            pred = runner.predict(x[None].astype(np.float32)).numpy()[0]*norm["target_span"]+norm["target_min"]
            source[i, [19, 21]] = pred
            indices.append(i); predictions.append(pred)
    else:
        for x, _, idx in temperature_batches(source, norm, lookback, batch_size):
            pred = runner.predict(x).numpy()*norm["target_span"]+norm["target_min"]
            indices.extend(idx.tolist()); predictions.extend(pred)
    return np.asarray(indices, dtype=int), np.asarray(predictions, dtype=np.float32).reshape(-1, 2)


def _temperature_errors(sequence, indices, predicted):
    """One-step coolant errors and the previous-measurement (persistence) baseline."""
    true = sequence[indices][:, [19, 21]]
    return predicted.astype(float)-true, sequence[indices-1][:, [19, 21]]-true


def _temperature_summary(sse, baseline_sse, norm_sse, steps):
    if not steps:
        return {}
    return {"temperature_objective": norm_sse/(2*steps),
            "rmse_temperature_front_c": float(np.sqrt(sse[0]/steps)),
            "rmse_temperature_rear_c": float(np.sqrt(sse[1]/steps)),
            "persistence_rmse_front_c": float(np.sqrt(baseline_sse[0]/steps)),
            "persistence_rmse_rear_c": float(np.sqrt(baseline_sse[1]/steps))}


def evaluate_temperature(runner, sequences, norm, lookback=32, batch_size=256, rollout=False, on_sequence=None):
    """Pooled temperature metrics over row-continuity pieces; windows stay inside a piece."""
    sse = np.zeros(2); baseline_sse = np.zeros(2); norm_sse = 0.0; steps = pieces = 0
    for path, sequence in sequences.items():
        idx, predicted = predict_temperature(runner, sequence, norm, lookback, batch_size, rollout)
        if not len(idx):
            continue
        error, baseline = _temperature_errors(sequence, idx, predicted)
        sse += (error**2).sum(axis=0); baseline_sse += (baseline**2).sum(axis=0)
        norm_sse += float(np.sum((error/norm["target_span"])**2)); steps += len(idx); pieces += 1
        if on_sequence is not None:
            on_sequence(path, sequence, idx, predicted)
    return {"temperature_steps": steps, "temperature_pieces": pieces,
            "temperature_mode": "conditional-rollout" if rollout else "measured-history-one-step",
            **_temperature_summary(sse, baseline_sse, norm_sse, steps)}


def evaluate(power_runner, temp_runner, sequences, efficiencies, norm, lookback=32, batch_size=256,
             rollout=False, on_sequence=None, include_temperature=True):
    power_sse = np.zeros(4); energy_sse = np.zeros(2); temp_sse = np.zeros(2); baseline_sse = np.zeros(2)
    steps = temp_steps = 0; soc_sse = reported_sse = objective_sum = temp_norm_sse = 0.0
    rows = []
    for path, sequence in sequences.items():
        raw = power_runner.predict(sequence, efficiencies[path])
        result = {key: value.numpy() for key, value in raw.items()}
        if any(not np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError(f"Nonfinite prediction: {path}")
        squared = np.square(result["power"].astype(float)-result["true_power"])
        energy_error = result["energy"][-1].astype(float)-result["true_energy"][-1]
        soc_error = float(result["delta_soc"][-1]-result["true_delta_soc"][-1])
        power_sse += squared.sum(axis=0); steps += len(squared)
        energy_sse += energy_error**2; soc_sse += soc_error**2
        reported_sse += float(result["delta_soc"][-1]-result["reported_delta_soc"][-1])**2
        objective_sum += float(power_losses(raw, norm, power_runner.config)["loss"].numpy())
        idx, predicted_temp = (predict_temperature(temp_runner, sequence, norm, lookback, batch_size, rollout)
                               if include_temperature else (np.array([], dtype=int), np.empty((0, 2))))
        entry = {"file": str(path), "power_steps": len(squared), "temperature_steps": len(idx),
                 **{f"rmse_{n}": float(v) for n, v in zip(POWER_NAMES, np.sqrt(squared.mean(axis=0)))},
                 "drive_energy_error_kwh": float(energy_error[0]), "pack_energy_error_kwh": float(energy_error[1]),
                 "delta_soc_error_pp": soc_error}
        if len(idx):
            error, baseline = _temperature_errors(sequence, idx, predicted_temp)
            temp_sse += (error**2).sum(axis=0); baseline_sse += (baseline**2).sum(axis=0)
            temp_steps += len(idx)
            temp_norm_sse += float(np.sum((error/norm["target_span"])**2))
            entry.update({"rmse_temperature_front_c": float(np.sqrt(np.mean(error[:, 0]**2))),
                          "rmse_temperature_rear_c": float(np.sqrt(np.mean(error[:, 1]**2)))})
        if on_sequence is not None:
            on_sequence(path, sequence, result, idx, predicted_temp)
        rows.append(entry)
    files = len(sequences)
    metrics = {"files": files, "power_steps": steps, "temperature_steps": temp_steps,
               **{f"rmse_{n}": float(v) for n, v in zip(POWER_NAMES, np.sqrt(power_sse/steps))},
               "rmse_terminal_drive_energy_kwh": float(np.sqrt(energy_sse[0]/files)),
               "rmse_terminal_pack_energy_kwh": float(np.sqrt(energy_sse[1]/files)),
               "rmse_terminal_delta_soc_pp": float(np.sqrt(soc_sse/files)),
               "rmse_terminal_reported_soc_pp": float(np.sqrt(reported_sse/files)),
               "power_objective": objective_sum/files,
               "temperature_mode": ("conditional-rollout" if rollout else "measured-history-one-step")
                                   if include_temperature else "not-evaluated",
               "soc_target": power_runner.config.soc_target}
    metrics.update(_temperature_summary(temp_sse, baseline_sse, temp_norm_sse, temp_steps))
    return metrics, rows


def evaluate_domains(power_runner, temp_runner, full_sequences, full_efficiencies,
                     power_sequences, power_efficiencies, norm, lookback=32, batch_size=256,
                     policy="off", rollout=False, on_full_sequence=None, on_power_sequence=None,
                     temperature_sequences=None, on_temperature_sequence=None):
    """Keep full-domain results visible while selecting on the frozen subsets.

    Full means all files accepted before the power-conflict and row-continuity
    rules; previous voltage/SOC/stationary-inflow exclusions still apply.
    Primary power uses the contiguous power segments. Primary temperature uses
    temperature_sequences (row-continuity pieces) when given, otherwise the
    full files. Filtered energy/SOC are per-segment metrics.
    """
    full, full_rows = evaluate(power_runner, temp_runner, full_sequences, full_efficiencies,
                               norm, lookback, batch_size, rollout, on_full_sequence)
    if policy not in ("split", "off"):
        raise ValueError("Unknown power-conflict evaluation policy")
    if policy == "off" and temperature_sequences is None:
        return full, full, full_rows, full_rows
    filtered, power_rows = evaluate(power_runner, None, power_sequences, power_efficiencies,
                                    norm, lookback, batch_size, rollout, on_power_sequence,
                                    include_temperature=False)
    primary = dict(filtered)
    if temperature_sequences is None:
        primary.update({key: value for key, value in full.items()
                        if key.startswith(("temperature_", "rmse_temperature_", "persistence_"))})
        temperature_domain = "full-preconflict-files"
    else:
        primary.update(evaluate_temperature(temp_runner, temperature_sequences, norm, lookback, batch_size,
                                            rollout, on_temperature_sequence))
        temperature_domain = "row-continuity-pieces"
    primary.update(source_files=len(full_sequences), power_segments=len(power_sequences),
                   temperature_files=len(full_sequences), power_metric_domain="filtered-contiguous-segments",
                   temperature_metric_domain=temperature_domain)
    return primary, full, power_rows, full_rows
