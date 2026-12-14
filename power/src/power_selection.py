"""Keep both checkpoints; drive-RMSE monitoring never uses the test split."""
from math import isfinite

METRICS = {"objective": "power_objective", "drive-rmse": "rmse_drive_kw"}
CHECKPOINTS = {"objective": "power_best.keras", "drive-rmse": "power_best_rmse.keras"}


class PowerSelection:
    def __init__(self, monitor="drive-rmse", patience=15, lr_patience=5):
        if monitor not in METRICS or patience < 0 or lr_patience < 1:
            raise ValueError("Invalid power checkpoint monitor or patience")
        self.monitor, self.patience, self.lr_patience = monitor, patience, lr_patience
        self.best = {}
        self.stale = 0
        self.stopped = False
        self.stop_epoch = None
        self.last_update_epoch = 0

    def update(self, metrics, epoch):
        scores = {name: float(metrics[key]) for name, key in METRICS.items()}
        if not all(isfinite(v) and v >= 0 for v in scores.values()):
            raise ValueError("Power selection requires finite nonnegative validation metrics")
        if self.stopped or epoch <= self.last_update_epoch:
            raise ValueError("Cannot update a stopped selector or reuse an epoch")
        improved = []
        for name, score in scores.items():
            if name not in self.best or score < self.best[name]["value"]:
                self.best[name] = {"epoch": epoch, "value": score, "metric": METRICS[name],
                                   "checkpoint": CHECKPOINTS[name], "validation_metrics": dict(metrics)}
                improved.append(name)
        self.stale = 0 if self.monitor in improved else self.stale+1
        self.last_update_epoch = epoch
        self.stopped = bool(self.patience and self.stale >= self.patience)
        if self.stopped:
            self.stop_epoch = epoch
        return {"improved": improved,
                "reduce_lr": self.stale > 0 and self.stale % self.lr_patience == 0,
                "stop": self.stopped}

    def summary(self):
        return {"monitor": self.monitor, "metric": METRICS[self.monitor], "best": self.best,
                "stale_epochs": self.stale, "patience": self.patience, "lr_patience": self.lr_patience,
                "last_update_epoch": self.last_update_epoch, "stop_epoch": self.stop_epoch,
                "stop_reason": "validation_monitor_patience" if self.stopped else None}


def choose_power_checkpoint(config, manifest, requested=None):
    # Older runs have only the objective checkpoint; preserve their behavior.
    choice = requested or config.get("arguments", {}).get("power_monitor", "objective")
    if choice not in CHECKPOINTS:
        raise ValueError("Unknown power checkpoint criterion")
    name = CHECKPOINTS[choice]
    if name not in manifest["checkpoints"]:
        raise ValueError(f"Run has no {name}; cannot reconstruct an unsaved historical epoch")
    return choice, name
