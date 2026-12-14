from __future__ import annotations

import numpy as np
import tensorflow as tf

from .battery_physics import differentiable_battery_step
from .config import LOSS_WEIGHTS


def _initial_state(sequence_tensor):
    """Initialize open-loop physical state from the first measured sample."""
    first = sequence_tensor[0]
    ut0 = first[1]
    tb0 = first[2]
    tout0 = first[5]
    soc0 = first[3]
    up0 = tf.constant(0.0, dtype=tf.float32)
    return ut0, tb0, tout0, soc0, up0


def _model_inputs(current_soc, current_tb, current_i, vehicle_speed, pump_flow):
    """Build inputs for the four PENN heads."""
    elec_input1 = tf.stack([current_soc, current_tb, current_i])[None, ...]
    elec_input2 = tf.stack([current_soc, current_tb])[None, ...]
    therm_input1 = tf.stack([vehicle_speed])[None, ...]
    therm_input2 = tf.stack([pump_flow])[None, ...]
    return [elec_input1, elec_input2, therm_input1, therm_input2]


@tf.function(reduce_retracing=True, input_signature=[tf.TensorSpec(shape=[None, 9], dtype=tf.float32), tf.TensorSpec(shape=[], dtype=tf.int32)])
def _truncate_sequence(sequence_tensor, max_steps):
    if max_steps > 0:
        return sequence_tensor[: max_steps + 1]
    return sequence_tensor


def rollout_sequence(model, sequence_tensor, constants, max_steps: int | None = None, training: bool = False):
    """Perform an open-loop rollout over one operating sequence.

    Predictions, targets, and per-step physical parameters are returned. The
    same path is used for training and evaluation; dropout follows ``training``.
    """
    if max_steps is not None and max_steps > 0:
        sequence_tensor = sequence_tensor[: max_steps + 1]
    sequence_length = tf.shape(sequence_tensor)[0]
    sim_state = _initial_state(sequence_tensor)

    pred_v = tf.TensorArray(tf.float32, size=sequence_length - 1)
    pred_t = tf.TensorArray(tf.float32, size=sequence_length - 1)
    pred_tout = tf.TensorArray(tf.float32, size=sequence_length - 1)
    pred_soc = tf.TensorArray(tf.float32, size=sequence_length - 1)
    params_out = tf.TensorArray(tf.float32, size=sequence_length - 1)

    for t in tf.range(sequence_length - 1):
        _, current_tb, _, current_soc, _ = sim_state
        current_i = sequence_tensor[t, 0]
        future_i = sequence_tensor[t + 1, 0]
        control_tin = sequence_tensor[t, 4]
        control_flow = sequence_tensor[t, 6]
        vehicle_speed = sequence_tensor[t, 7]
        tamb = sequence_tensor[t, 8]

        params = model(_model_inputs(current_soc, current_tb, current_i, vehicle_speed, control_flow), training=training)[0]
        sim_state = differentiable_battery_step(sim_state, (future_i, control_tin, control_flow, tamb), params, constants)

        pred_v = pred_v.write(t, sim_state[0])
        pred_t = pred_t.write(t, sim_state[1])
        pred_tout = pred_tout.write(t, sim_state[2])
        pred_soc = pred_soc.write(t, sim_state[3])
        params_out = params_out.write(t, params)

    return {
        "pred": {
            "PackVoltage": pred_v.stack(),
            "PackT": pred_t.stack(),
            "PackOutlet": pred_tout.stack(),
            "PackSOC": pred_soc.stack(),
        },
        "true": {
            "PackVoltage": sequence_tensor[1:, 1],
            "PackT": sequence_tensor[1:, 2],
            "PackOutlet": sequence_tensor[1:, 5],
            "PackSOC": sequence_tensor[1:, 3],
        },
        "params": params_out.stack(),
    }


def train_on_sequence(model, sequence_np, constants, optimizer, max_steps: int | None = None):
    """Apply one gradient update for a CSV operating sequence."""
    sequence_tensor = tf.convert_to_tensor(sequence_np, dtype=tf.float32)
    with tf.GradientTape() as tape:
        result = rollout_sequence(model, sequence_tensor, constants, max_steps=max_steps, training=True)
        loss_v = tf.reduce_mean(tf.square(result["pred"]["PackVoltage"] - result["true"]["PackVoltage"]))
        loss_t = tf.reduce_mean(tf.square(result["pred"]["PackT"] - result["true"]["PackT"]))
        loss_tout = tf.reduce_mean(tf.square(result["pred"]["PackOutlet"] - result["true"]["PackOutlet"]))
        loss_soc = tf.reduce_mean(tf.square(result["pred"]["PackSOC"] - result["true"]["PackSOC"]))
        total_loss = (LOSS_WEIGHTS["loss_voltage"] * loss_v
                      + LOSS_WEIGHTS["loss_temperature"] * loss_t
                      + LOSS_WEIGHTS["loss_outlet"] * loss_tout)

    gradients = tape.gradient(total_loss, model.trainable_variables)
    gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return {
        "total_loss": float(total_loss.numpy()),
        "loss_voltage": float(loss_v.numpy()),
        "loss_temperature": float(loss_t.numpy()),
        "loss_outlet": float(loss_tout.numpy()),
        "loss_soc": float(loss_soc.numpy()),
    }


def evaluate_sequence(model, sequence_np, constants, max_steps: int | None = None):
    """Evaluate one sequence and return NumPy results."""
    sequence_tensor = tf.convert_to_tensor(sequence_np, dtype=tf.float32)
    result = rollout_sequence(model, sequence_tensor, constants, max_steps=max_steps, training=False)
    return {
        "pred": {k: v.numpy() for k, v in result["pred"].items()},
        "true": {k: v.numpy() for k, v in result["true"].items()},
        "params": result["params"].numpy(),
    }


def rmse(pred, true) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(pred) - np.asarray(true)))))


def mae(pred, true) -> float:
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))
