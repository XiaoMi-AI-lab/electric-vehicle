"""Inference-only loader for a trained manuscript run (no training data or manifest needed).

A run directory needs models/{manuscript_norm.npz, checkpoint_manifest.json, *.keras}
and either model_card.json or logs/run_config.json (only its physics/lookback/batch_size are read).

Input sequence: array (N, 29) or DataFrame with the REQUIRED_COLUMNS schema, one row per second.
Only the measured signals listed in POWER_INPUT_COLUMNS are used; label columns (currents,
motor/battery power) may be absent or zero. Voltage (Ubat) must be positive.
"""
import json
from pathlib import Path
import numpy as np
from .config import MAP_DIR, REQUIRED_COLUMNS, default_vehicle_params
from .eta_map import load_default_maps
from .manuscript_data import POWER_COLUMNS, TEMP_COLUMNS, load_normalization, temperature_batches
from .manuscript_model import load_model
from .manuscript_physics import PhysicsConfig, PowerRunner, TemperatureRunner, base_efficiencies

POWER_INPUT_COLUMNS = tuple(sorted({0, 3, *(c for group in POWER_COLUMNS for c in group)}))
TEMPERATURE_INPUT_COLUMNS = tuple(sorted({0, *TEMP_COLUMNS}))
POWER_CHECKPOINT = "power_best_rmse.keras"
TEMPERATURE_CHECKPOINT = "temperature_best.keras"


def _as_array(sequence, needed):
    if hasattr(sequence, "columns"):
        missing = [REQUIRED_COLUMNS[i] for i in needed if REQUIRED_COLUMNS[i] not in sequence.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        sequence = sequence.reindex(columns=REQUIRED_COLUMNS, fill_value=0.0).to_numpy(dtype=np.float64)
    array = np.array(sequence, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != len(REQUIRED_COLUMNS):
        raise ValueError(f"Expected (N, {len(REQUIRED_COLUMNS)}) array, got {array.shape}")
    if not np.isfinite(array[:, list(needed)]).all():
        raise ValueError("Nonfinite values in input columns")
    return array


class TrainedRun:
    def __init__(self, run_dir, map_dir=MAP_DIR):
        import tensorflow as tf
        run = Path(run_dir)
        models = run / "models"
        card = run / "model_card.json"
        config = json.loads((card if card.exists() else run / "logs/run_config.json").read_text(encoding="utf-8"))
        manifest = json.loads((models / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        self.config, self.manifest = config, manifest
        self.lookback = int(config["lookback"])
        self.batch_size = int(config.get("batch_size", 256))
        self.norm = load_normalization(models / "manuscript_norm.npz")
        self.physics = PhysicsConfig(**config["physics"])
        self.vehicle = default_vehicle_params(*load_default_maps(map_dir))
        self._power = self._temperature = None
        self._models = models
        self._tf = tf

    @property
    def power(self):
        if self._power is None:
            self._power = PowerRunner(load_model(self._models / POWER_CHECKPOINT), self.norm, self.physics)
        return self._power

    @property
    def temperature(self):
        if self._temperature is None:
            self._temperature = TemperatureRunner(load_model(self._models / TEMPERATURE_CHECKPOINT))
        return self._temperature

    def predict_power(self, sequence, pad_last=True):
        """Electrical power in kW, positive = consumption.

        Prediction at row t uses rows t and t-1 only (rear history); the first row repeats itself.
        The model needs the next timestamp to define dt, so with pad_last=True a copy of the last
        row at ts+1 is appended and the output has N rows. With pad_last=False it has N-1 rows.
        Returns dict: time_s, front_kw, rear_kw, drive_kw (front+rear), pack_kw, eta_front, eta_rear.
        """
        s = _as_array(sequence, POWER_INPUT_COLUMNS)
        if len(s) < 1 or (len(s) < 2 and not pad_last):
            raise ValueError("Need at least one row (two without pad_last)")
        if pad_last:
            tail = s[-1:].copy()
            tail[0, 0] += 1.0
            s = np.concatenate((s, tail))
        if not np.all(np.diff(s[:, 0]) > 0):
            raise ValueError("Timestamps (column ts) must be strictly increasing")
        if np.any(s[:, 3] <= 0):
            raise ValueError("Pack voltage Ubat must be positive")
        out = self.power.predict(s, base_efficiencies(s, self.vehicle))
        power, eta = out["power"].numpy(), out["eta"].numpy()
        return {"time_s": s[:-1, 0], "front_kw": power[:, 0], "rear_kw": power[:, 1],
                "drive_kw": power[:, 2], "pack_kw": power[:, 3],
                "eta_front": eta[:, 0], "eta_rear": eta[:, 1]}

    def predict_temperature(self, sequence):
        """One-step coolant outlet temperatures (deg C) from measured history.

        Row i (i >= lookback) is predicted from rows i-lookback..i-1 including their measured
        temperatures. Returns dict: index (row positions in the input), front_c, rear_c.
        """
        s = _as_array(sequence, TEMPERATURE_INPUT_COLUMNS)
        if len(s) <= self.lookback:
            raise ValueError(f"Need more than lookback={self.lookback} rows")
        index, values = [], []
        for x, _, idx in temperature_batches(s, self.norm, self.lookback, self.batch_size):
            pred = self.temperature.predict(x).numpy() * self.norm["target_span"] + self.norm["target_min"]
            index.extend(idx.tolist()); values.append(pred)
        values = np.concatenate(values)
        return {"index": np.asarray(index, dtype=int), "front_c": values[:, 0], "rear_c": values[:, 1]}
