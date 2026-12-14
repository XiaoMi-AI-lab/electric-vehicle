"""Batched network/thermal calculations and compiled per-file optimization."""
from __future__ import annotations
import numpy as np
import tensorflow as tf
from .config import FEATURE_GROUPS, REQUIRED_COLUMNS
from .data_io import normalize_tensor
from .physics_fast import physical_predictions_tf
from .simulation_reference import finite_sqrt, sequence_metrics_tf

FEATURE_INDICES = tuple(tuple(REQUIRED_COLUMNS.index(name) for name in group) for group in FEATURE_GROUPS)


def build_sequence_inputs_tf(rows, norm_params):
    return [normalize_tensor(tf.gather(rows, columns, axis=1), norm_params[2*i], norm_params[2*i+1])
            for i, columns in enumerate(FEATURE_INDICES)]


def predict_sequence_tf(model, sequence_tensor, norm_params, vehicle_params, training=False, base_efficiency=None):
    """Compute a whole file; efficiency lookup is outside the training graph."""
    if base_efficiency is None:
        raise ValueError("Pass precompute_base_efficiencies(sequence, vehicle_params); no Python lookup inside the graph.")
    corrections = model(build_sequence_inputs_tf(sequence_tensor[:-1], norm_params), training=training)
    pred = physical_predictions_tf(sequence_tensor, corrections, base_efficiency, vehicle_params)
    return {"pred": pred,
            "true": {name: sequence_tensor[1:, column] for name, column in
                     (("P_total",16), ("P_f",10), ("P_r",15), ("Tout_front",19), ("Tout_rear",21), ("VehSpeed",1))},
            "params": corrections}


class SequenceRunner:
    """Compile once for variable-length files; retain one Adam update per file."""
    def __init__(self, model, norm_params, vehicle_params, optimizer=None):
        self.model = model
        self.norm = tuple(tf.constant(np.asarray(v, np.float32)) for v in norm_params)
        self.params = vehicle_params
        self.optimizer = optimizer
        signature = [tf.TensorSpec((None,29),tf.float32), tf.TensorSpec((None,2),tf.float32)]
        self.predict = tf.function(self._predict, input_signature=signature, autograph=False)
        self.evaluate = tf.function(self._evaluate, input_signature=signature, autograph=False)
        if optimizer is not None:
            optimizer.build(model.trainable_variables)
            self.train = tf.function(self._train, input_signature=signature, autograph=False)

    def _result(self, sequence, efficiency, training):
        return predict_sequence_tf(self.model, sequence, self.norm, self.params,
                                   training=training, base_efficiency=efficiency)

    def _predict(self, sequence, efficiency):
        return self._result(sequence, efficiency, False)

    def _evaluate(self, sequence, efficiency):
        return sequence_metrics_tf(self._result(sequence, efficiency, False))

    def _train(self, sequence, efficiency):
        with tf.GradientTape() as tape:
            metrics = sequence_metrics_tf(self._result(sequence, efficiency, True))
        gradients = tape.gradient(metrics["loss"], self.model.trainable_variables)
        pairs = [(g,v) for g,v in zip(gradients,self.model.trainable_variables) if g is not None]
        if not pairs:
            raise ValueError("No powertrain gradients.")
        checks = [tf.debugging.assert_all_finite(metrics["loss"],"Nonfinite powertrain loss")]
        checks.extend(tf.debugging.assert_all_finite(g,"Nonfinite powertrain gradient") for g,_ in pairs)
        with tf.control_dependencies(checks):
            clipped, _ = tf.clip_by_global_norm([g for g,_ in pairs],1.0)
            self.optimizer.apply_gradients(zip(clipped,[v for _,v in pairs]))
        return metrics
