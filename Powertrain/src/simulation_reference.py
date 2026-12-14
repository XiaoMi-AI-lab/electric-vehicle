"""Sequence simulation, loss, and metric utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

from .data_io import normalize_numpy, normalize_tensor
from .physics import powertrain_step_np, powertrain_step_tf


def build_model_inputs_tf(row, norm_params):
    """Build the seven TensorFlow model inputs from one standardized row."""
    (
        F_min, F_max, R_min, R_max, M_min, M_max, beta_min, beta_max,
        CpF_min, CpF_max, CpR_min, CpR_max, Aux_min, Aux_max,
    ) = norm_params

    v_tgt = row[1]
    slope = row[2]
    ubat = row[3]
    soc = row[5]
    n_f = row[6]
    t_f = row[7]
    p_f = row[10]
    n_r = row[11]
    t_r = row[12]
    p_r = row[15]
    p_total = row[16]
    ags_open = row[17]
    tin_f = row[18]
    tout_f = row[19]
    tin_r = row[20]
    tout_r = row[21]
    temp_f = row[22]
    temp_r = row[23]
    mdot_f = row[24]
    mdot_r = row[25]

    F_in = normalize_tensor(tf.stack([v_tgt, slope, soc, p_f, t_f, n_f])[None, :], F_min, F_max)
    R_in = normalize_tensor(tf.stack([v_tgt, slope, soc, p_r, t_r, n_r])[None, :], R_min, R_max)
    M_in = normalize_tensor(tf.stack([v_tgt, slope, soc, t_f, n_f, t_r, n_r])[None, :], M_min, M_max)
    beta_in = normalize_tensor(tf.stack([v_tgt, soc, ags_open, tin_f, tout_f, tin_r, tout_r])[None, :], beta_min, beta_max)
    CpF_in = normalize_tensor(tf.stack([v_tgt, slope, tin_f, tout_f, temp_f, mdot_f])[None, :], CpF_min, CpF_max)
    CpR_in = normalize_tensor(tf.stack([v_tgt, slope, tin_r, tout_r, temp_r, mdot_r])[None, :], CpR_min, CpR_max)
    Aux_in = normalize_tensor(tf.stack([v_tgt, ubat, slope, soc, ags_open, p_total, p_f, p_r])[None, :], Aux_min, Aux_max)
    return [F_in, R_in, M_in, beta_in, CpF_in, CpR_in, Aux_in]


def build_model_inputs_np(row, norm_params):
    """Build the seven NumPy model inputs from one standardized row."""
    (
        F_min, F_max, R_min, R_max, M_min, M_max, beta_min, beta_max,
        CpF_min, CpF_max, CpR_min, CpR_max, Aux_min, Aux_max,
    ) = norm_params

    F_in = normalize_numpy(np.array([[row[1], row[2], row[5], row[10], row[7], row[6]]], np.float32), F_min, F_max)
    R_in = normalize_numpy(np.array([[row[1], row[2], row[5], row[15], row[12], row[11]]], np.float32), R_min, R_max)
    M_in = normalize_numpy(np.array([[row[1], row[2], row[5], row[7], row[6], row[12], row[11]]], np.float32), M_min, M_max)
    beta_in = normalize_numpy(np.array([[row[1], row[5], row[17], row[18], row[19], row[20], row[21]]], np.float32), beta_min, beta_max)
    CpF_in = normalize_numpy(np.array([[row[1], row[2], row[18], row[19], row[22], row[24]]], np.float32), CpF_min, CpF_max)
    CpR_in = normalize_numpy(np.array([[row[1], row[2], row[20], row[21], row[23], row[25]]], np.float32), CpR_min, CpR_max)
    Aux_in = normalize_numpy(np.array([[row[1], row[3], row[2], row[5], row[17], row[16], row[10], row[15]]], np.float32), Aux_min, Aux_max)
    return [F_in, R_in, M_in, beta_in, CpF_in, CpR_in, Aux_in]


def initial_sim_state(sequence):
    """Initialize the physical state from the first sequence sample."""
    row = sequence[0]
    return (
        row[3], row[1], row[2], row[18], row[20], row[24], row[25], row[17],
        row[16], row[10], row[15], row[19], row[21], row[6], row[7], row[11], row[12],
    )


def drivers_from_row(row, next_row):
    """Build the driver tuple consumed by ``powertrain_step``."""
    return (
        row[3], row[1], row[2], row[18], row[20], row[24], row[25],
        row[17], row[27], row[28], row[7], row[6], row[12], row[11], next_row[1],
    )


@tf.custom_gradient
def finite_sqrt(value):
    """Exact sqrt forward; use zero subgradient at zero to avoid NaN updates."""
    result = tf.sqrt(value)
    def gradient(upstream):
        return tf.math.divide_no_nan(upstream, 2.0 * result)
    return result, gradient


def predict_sequence_tf(model, sequence_tensor, norm_params, vehicle_params, training=False):
    """The single prediction path shared by training, validation and final testing."""
    length = tf.shape(sequence_tensor)[0]
    state = initial_sim_state(sequence_tensor)
    fields = {"P_total": (8, 16, 0.001), "P_f": (9, 10, 0.001),
              "P_r": (10, 15, 0.001), "Tout_front": (11, 19, 1.0),
              "Tout_rear": (12, 21, 1.0), "VehSpeed": (1, 1, 1.0)}
    buffers = {name: tf.TensorArray(tf.float32, size=length - 1) for name in fields}
    parameter_buffer = tf.TensorArray(tf.float32, size=length - 1)
    for t in tf.range(length - 1):
        row, next_row = sequence_tensor[t], sequence_tensor[t + 1]
        corrections = model(build_model_inputs_tf(row, norm_params), training=training)
        state = powertrain_step_tf(state, drivers_from_row(row, next_row), corrections, vehicle_params)
        for name, (state_column, _, scale) in fields.items():
            buffers[name] = buffers[name].write(t, scale * state[state_column])
        parameter_buffer = parameter_buffer.write(t, tf.reshape(corrections, [7]))
    return {"pred": {name: buffer.stack() for name, buffer in buffers.items()},
            "true": {name: sequence_tensor[1:, column] for name, (_, column, _) in fields.items()},
            "params": parameter_buffer.stack()}


def sequence_metrics_tf(result):
    from .config import LOSS_WEIGHTS
    signals = {"loss_p_total": "P_total", "loss_p_f": "P_f", "loss_p_r": "P_r",
               "loss_tout_f": "Tout_front", "loss_tout_r": "Tout_rear", "loss_v": "VehSpeed"}
    metrics = {key: finite_sqrt(tf.reduce_mean(tf.square(result["pred"][signal] - result["true"][signal])))
               for key, signal in signals.items()}
    metrics["loss"] = sum(weight * metrics[key] for key, weight in LOSS_WEIGHTS.items())
    return metrics


def train_or_eval_sequence_tf(model, sequence_tensor, norm_params, vehicle_params, optimizer=None):
    """Preserve the per-sequence RMSE objective; validation never updates weights."""
    if optimizer is None:
        result = predict_sequence_tf(model, sequence_tensor, norm_params, vehicle_params, training=False)
        return sequence_metrics_tf(result)
    with tf.GradientTape() as tape:
        result = predict_sequence_tf(model, sequence_tensor, norm_params, vehicle_params, training=True)
        metrics = sequence_metrics_tf(result)
    if not bool(tf.math.is_finite(metrics["loss"]).numpy()):
        raise FloatingPointError("Nonfinite powertrain training loss; no update performed.")
    gradients = tape.gradient(metrics["loss"], model.trainable_variables)
    pairs = [(gradient, variable) for gradient, variable in zip(gradients, model.trainable_variables) if gradient is not None]
    if not pairs or any(not bool(tf.reduce_all(tf.math.is_finite(gradient)).numpy()) for gradient, _ in pairs):
        raise FloatingPointError("Missing or nonfinite powertrain gradients; no update performed.")
    clipped, _ = tf.clip_by_global_norm([gradient for gradient, _ in pairs], 1.0)
    optimizer.apply_gradients(zip(clipped, [variable for _, variable in pairs]))
    return metrics


def simulate_sequence_np(model, sequence, norm_params, vehicle_params, params_correct_override=None):
    """Simulate a full sequence with the NumPy physical model.

    A non-None ``params_correct_override`` bypasses the neural network and is
    used to compute the physics-only baseline.
    """
    sim_state = initial_sim_state(sequence)
    rows = []
    for t in range(len(sequence) - 1):
        row = sequence[t]
        next_row = sequence[t + 1]
        if params_correct_override is None:
            inputs = [tf.convert_to_tensor(x, dtype=tf.float32) for x in build_model_inputs_np(row, norm_params)]
            params_correct = model(inputs, training=False).numpy().astype(np.float32)
            if not np.all(np.isfinite(params_correct)):
                raise FloatingPointError("Nonfinite learned parameters; refusing a silent physics-only fallback.")
        else:
            params_correct = np.asarray(params_correct_override, dtype=np.float32)
        sim_state = powertrain_step_np(sim_state, drivers_from_row(row, next_row), params_correct, vehicle_params)
        rows.append({
            "P_total": 0.001 * sim_state[8],
            "P_f": 0.001 * sim_state[9],
            "P_r": 0.001 * sim_state[10],
            "Tout_front": sim_state[11],
            "Tout_rear": sim_state[12],
            "VehSpeed": sim_state[1],
        })
    return rows


def rmse(pred, true):
    pred = np.asarray(pred, dtype=np.float32)
    true = np.asarray(true, dtype=np.float32)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def metrics_from_prediction(pred_rows, sequence):
    """Compute RMSE metrics for one operating sequence."""
    true = sequence[1:]
    return {
        "P_total_rmse": rmse([r["P_total"] for r in pred_rows], true[:, 16]),
        "P_f_rmse": rmse([r["P_f"] for r in pred_rows], true[:, 10]),
        "P_r_rmse": rmse([r["P_r"] for r in pred_rows], true[:, 15]),
        "Tout_f_rmse": rmse([r["Tout_front"] for r in pred_rows], true[:, 19]),
        "Tout_r_rmse": rmse([r["Tout_rear"] for r in pred_rows], true[:, 21]),
        "V_rmse": rmse([r["VehSpeed"] for r in pred_rows], true[:, 1]),
    }
