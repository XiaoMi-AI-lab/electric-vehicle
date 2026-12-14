"""Pooled powertrain RMSEs, preserving the original per-sequence objective."""

import numpy as np
from .config import LOSS_WEIGHTS

SIGNALS = {"loss_p_total": ("P_total", 16), "loss_p_f": ("P_f", 10),
           "loss_p_r": ("P_r", 15), "loss_tout_f": ("Tout_front", 19),
           "loss_tout_r": ("Tout_rear", 21), "loss_v": ("VehSpeed", 1)}
RMSE_KEYS = tuple(SIGNALS)


def metrics_from_result(result):
    metrics = {}
    for key, (signal, _) in SIGNALS.items():
        pred, true = np.asarray(result["pred"][signal]), np.asarray(result["true"][signal])
        if pred.size == 0 or pred.shape != true.shape or not np.isfinite(pred).all() or not np.isfinite(true).all():
            raise ValueError("Invalid powertrain prediction arrays.")
        metrics[key] = float(np.sqrt(np.mean((pred.astype(float) - true.astype(float)) ** 2)))
    metrics["loss"] = sum(weight * metrics[key] for key, weight in LOSS_WEIGHTS.items())
    return metrics


class PooledRMSE:
    def __init__(self):
        self.steps = 0
        self.files = 0
        self.squared_error = {key: 0.0 for key in RMSE_KEYS}
        self.objective_sum = 0.0

    def add(self, metrics, steps):
        if steps <= 0 or any(not np.isfinite(metrics[key]) for key in (*RMSE_KEYS, "loss")):
            raise ValueError("Invalid metric or number of prediction steps.")
        for key in RMSE_KEYS:
            self.squared_error[key] += float(metrics[key]) ** 2 * steps
        self.objective_sum += float(metrics["loss"]) * steps
        self.steps += steps
        self.files += 1

    def result(self):
        if not self.steps:
            raise ValueError("No predicted steps to aggregate.")
        values = {key: float(np.sqrt(value / self.steps)) for key, value in self.squared_error.items()}
        values["loss"] = sum(weight * values[key] for key, weight in LOSS_WEIGHTS.items())
        return {"files": self.files, "steps": self.steps, **values,
                "mean_sequence_objective": self.objective_sum / self.steps}
