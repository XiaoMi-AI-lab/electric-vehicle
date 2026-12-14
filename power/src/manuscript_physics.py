"""Same-time electrical power, signed energy, and explicit pack SOC adapter.

SOC reuses the coulomb-counting equation in battery_physics.py, with the
opposite sign convention: this module uses discharge-positive current/power.
Measured voltage is an exogenous input, not a predicted battery voltage.
"""
from dataclasses import dataclass
import numpy as np
import tensorflow as tf
from .efficiency_cache import lookup_efficiencies
from .manuscript_data import POWER_COLUMNS


@dataclass(frozen=True)
class PhysicsConfig:
    capacity_ah: float = 138.0
    current_sign: int = 1
    soc_target: str = "current-integral"
    eta_min: float = 0.05
    eta_max: float = 0.995
    energy_weight: float = 1.0
    soc_weight: float = 1.0
    rear_history: int = 0
    rear_additive_limit_kw: float = 0.0

    def __post_init__(self):
        numbers = (self.capacity_ah, self.eta_min, self.eta_max, self.energy_weight, self.soc_weight,
                   self.rear_additive_limit_kw)
        if not np.isfinite(numbers).all() or self.capacity_ah <= 0 or self.current_sign not in (-1, 1):
            raise ValueError("Invalid capacity or current sign")
        if self.rear_history not in (0, 1) or self.rear_additive_limit_kw < 0:
            raise ValueError("rear_history must be 0 or 1; rear_additive_limit_kw must be nonnegative")
        if not 0 < self.eta_min < self.eta_max < 1 or self.energy_weight < 0 or self.soc_weight < 0:
            raise ValueError("Invalid bounds or loss weights")
        if self.soc_target not in ("reported", "current-integral"):
            raise ValueError("Unknown SOC target")


def base_efficiencies(sequence, vehicle_params):
    rows = sequence[:-1]
    values = []
    for motor, rpm, torque in ((vehicle_params["motors"][0], 6, 7), (vehicle_params["motors"][1], 11, 12)):
        # Reflect reverse rotation into the map's positive-speed coordinates.
        direction = np.where(rows[:, rpm] < 0, -1.0, 1.0)
        values.append(lookup_efficiencies(np.abs(rows[:, rpm]), rows[:, torque] * direction, motor))
    return np.column_stack(values).astype(np.float32)


REAR_HISTORY_FEATURES = 7
MECHANICAL_SCALE_KW = 200.0


def rear_history_features(rows, norm):
    """Rear-motor features from time t and t-1 only; row 0 repeats itself (zero change).

    Speed/torque reuse the training-only min/span of the rear branch inputs, so
    no new normalization keys are needed. Mechanical power uses a fixed scale.
    """
    rpm_i, tq_i = POWER_COLUMNS[1].index(11), POWER_COLUMNS[1].index(12)
    previous = tf.concat((rows[:1], rows[:-1]), axis=0)
    lo, span = norm["power_1_min"], norm["power_1_span"]
    rpm, tq = rows[:, 11], rows[:, 12]
    prev_rpm, prev_tq = previous[:, 11], previous[:, 12]
    kw = 2*np.pi/60000/MECHANICAL_SCALE_KW
    q, prev_q = rpm*tq*kw, prev_rpm*prev_tq*kw
    return tf.stack(((prev_rpm-lo[rpm_i])/span[rpm_i], (prev_tq-lo[tq_i])/span[tq_i],
                     (rpm-prev_rpm)/span[rpm_i], (tq-prev_tq)/span[tq_i], q, prev_q, q-prev_q), axis=1)


def predict_power(model, sequence, base, norm, config, training=False):
    s = tf.convert_to_tensor(sequence, tf.float32)
    tf.debugging.assert_all_finite(s, "Nonfinite sequence")
    rows = s[:-1]
    dt = s[1:, 0] - rows[:, 0]
    tf.debugging.assert_positive(dt)
    tf.debugging.assert_positive(rows[:, 3], "SOC conversion requires positive pack voltage")
    tf.debugging.assert_all_finite(base, "Nonfinite map efficiencies")
    inputs = [(tf.gather(rows, c, axis=1) - norm[f"power_{i}_min"]) / norm[f"power_{i}_span"]
              for i, c in enumerate(POWER_COLUMNS)]
    if config.rear_history:
        inputs[1] = tf.concat((inputs[1], rear_history_features(rows, norm)), axis=1)
    corrections = model(inputs, training=training)
    prior = tf.clip_by_value((base-config.eta_min)/(config.eta_max-config.eta_min), 1e-4, 1-1e-4)
    logits = tf.math.log(prior) - tf.math.log1p(-prior) + corrections[:, :2]
    eta = config.eta_min + (config.eta_max-config.eta_min)*tf.sigmoid(logits)
    mechanical = tf.stack((rows[:, 7]*rows[:, 6], rows[:, 12]*rows[:, 11]), axis=1) * (2*np.pi/60000)
    motor = tf.where(mechanical >= 0, mechanical/eta, mechanical*eta)
    rear_additive = corrections[:, 3] if config.rear_additive_limit_kw > 0 else tf.zeros_like(motor[:, 0])
    motor = motor + tf.stack((tf.zeros_like(rear_additive), rear_additive), axis=1)
    drive = tf.reduce_sum(motor, axis=1)
    pack = drive + corrections[:, 2]
    power = tf.concat((motor, drive[:, None], pack[:, None]), axis=1)
    true_drive = rows[:, 10] + rows[:, 15]
    true_pack = config.current_sign * rows[:, 3] * rows[:, 4] / 1000.0
    true_power = tf.stack((rows[:, 10], rows[:, 15], true_drive, true_pack), axis=1)
    energy = tf.cumsum(power[:, 2:] * dt[:, None] / 3600, axis=0)
    true_energy = tf.cumsum(true_power[:, 2:] * dt[:, None] / 3600, axis=0)
    current = pack * 1000 / rows[:, 3]
    delta_soc = -100 * tf.cumsum(current * dt) / (3600*config.capacity_ah)
    current_soc = -100 * tf.cumsum(config.current_sign*rows[:, 4]*dt) / (3600*config.capacity_ah)
    reported_soc = s[1:, 5] - s[0, 5]
    target_soc = reported_soc if config.soc_target == "reported" else current_soc
    return {"power": power, "true_power": true_power, "energy": energy, "true_energy": true_energy,
            "delta_soc": delta_soc, "true_delta_soc": target_soc, "reported_delta_soc": reported_soc,
            "current_integral_delta_soc": current_soc, "eta": eta, "boundary_kw": corrections[:, 2],
            "rear_additive_kw": rear_additive}


def power_losses(result, norm, config):
    lp = tf.reduce_mean(tf.square((result["power"]-result["true_power"])/norm["power_scale"]))
    le = tf.reduce_mean(tf.square((result["energy"][-1]-result["true_energy"][-1])/norm["energy_scale"]))
    ls = tf.square((result["delta_soc"][-1]-result["true_delta_soc"][-1])/norm["soc_scale"])
    return {"loss": lp+config.energy_weight*le+config.soc_weight*ls, "power_loss": lp, "energy_loss": le, "soc_loss": ls}


def apply_gradients(tape, loss, model, optimizer):
    tf.debugging.assert_all_finite(loss, "Nonfinite training loss")
    grads = tape.gradient(loss, model.trainable_variables)
    if any(g is None for g in grads):
        raise ValueError("A trainable variable is disconnected from the objective")
    checks = [tf.debugging.assert_all_finite(g, "Nonfinite gradient") for g in grads]
    with tf.control_dependencies(checks):
        clipped, norm = tf.clip_by_global_norm(grads, 1.0)
        optimizer.apply_gradients(zip(clipped, model.trainable_variables))
    return norm


class PowerRunner:
    def __init__(self, model, norm, config, optimizer=None):
        self.model, self.norm, self.config, self.optimizer = model, norm, config, optimizer
        signature = [tf.TensorSpec((None, 29), tf.float32), tf.TensorSpec((None, 2), tf.float32)]
        self.predict = tf.function(self._predict, input_signature=signature, autograph=False)
        if optimizer is not None:
            optimizer.build(model.trainable_variables)
            self.train = tf.function(self._train, input_signature=signature, autograph=False)

    def _predict(self, sequence, base):
        return predict_power(self.model, sequence, base, self.norm, self.config)

    def _train(self, sequence, base):
        with tf.GradientTape() as tape:
            result = predict_power(self.model, sequence, base, self.norm, self.config, True)
            metrics = power_losses(result, self.norm, self.config)
            total = metrics["loss"] + tf.add_n(self.model.losses)
        grad_norm = apply_gradients(tape, total, self.model, self.optimizer)
        return {**metrics, "objective_with_regularization": total, "gradient_norm": grad_norm}


class TemperatureRunner:
    def __init__(self, model, optimizer=None):
        self.model, self.optimizer = model, optimizer
        x_spec = tf.TensorSpec((None, *model.input_shape[1:]), tf.float32)
        self.predict = tf.function(lambda x: model(x, training=False), input_signature=[x_spec], autograph=False)
        if optimizer is not None:
            optimizer.build(model.trainable_variables)
            self.train = tf.function(self._train, input_signature=[x_spec, tf.TensorSpec((None, 2), tf.float32)], autograph=False)

    def _train(self, x, y):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(self.model(x, training=True)-y))
        grad_norm = apply_gradients(tape, loss, self.model, self.optimizer)
        return {"loss": loss, "gradient_norm": grad_norm}
