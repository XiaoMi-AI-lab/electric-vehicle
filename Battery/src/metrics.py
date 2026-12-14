"""Shared, transition-weighted metrics for training, validation and testing."""

import numpy as np

from .config import LOSS_WEIGHTS

SIGNALS = {"voltage": "PackVoltage", "temperature": "PackT", "outlet": "PackOutlet", "soc": "PackSOC"}
LOSS_KEYS = ("total_loss", "loss_voltage", "loss_temperature", "loss_outlet", "loss_soc")


def losses_from_result(result):
    losses = {}
    for name, signal in SIGNALS.items():
        pred = np.asarray(result["pred"][signal], dtype=np.float64)
        true = np.asarray(result["true"][signal], dtype=np.float64)
        if pred.shape != true.shape or pred.size == 0 or not np.isfinite(pred).all() or not np.isfinite(true).all():
            raise ValueError("Invalid prediction or target arrays.")
        losses[f"loss_{name}"] = float(np.mean(np.square(pred - true)))
    losses["total_loss"] = sum(weight * losses[key] for key, weight in LOSS_WEIGHTS.items())
    return losses


class WeightedLosses:
    """Weight sequence MSEs by predicted time steps, not by CSV file count."""

    def __init__(self):
        self.steps = 0
        self.files = 0
        self.totals = {key: 0.0 for key in LOSS_KEYS}

    def add(self, losses, steps):
        if steps <= 0 or any(not np.isfinite(losses[key]) for key in LOSS_KEYS):
            raise ValueError("Nonfinite loss or empty sequence.")
        for key in LOSS_KEYS:
            self.totals[key] += float(losses[key]) * steps
        self.steps += steps
        self.files += 1

    def result(self):
        if self.steps == 0:
            raise ValueError("No evaluated transitions.")
        values = {key: value / self.steps for key, value in self.totals.items()}
        values.update({f"rmse_{name}": float(np.sqrt(values[f"loss_{name}"])) for name in SIGNALS})
        return {"files": self.files, "steps": self.steps, **values}
