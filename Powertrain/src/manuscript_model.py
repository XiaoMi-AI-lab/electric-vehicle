"""Portable networks reusing the workspace's existing building blocks.

LSTM architecture is extracted from Train_NN_model/Motor_T_Train.py:build_rnn.
Importing that script directly would execute training and force CPU, so the
side-effect-free builder is kept here. This is structural reconstruction,
not a claim that the manuscript's undocumented final settings were recovered.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from .penn_model import _dense_head, AuxTanhScale, CUSTOM_OBJECTS
from .manuscript_data import POWER_COLUMNS, TEMP_COLUMNS


def build_temperature_model(lookback=32):
    inp = layers.Input(shape=(lookback, len(TEMP_COLUMNS)), name="temperature_history")
    x = layers.LSTM(128, return_sequences=True, name="temperature_lstm_1")(inp)
    x = layers.LSTM(64, name="temperature_lstm_2")(x)
    x = layers.Dense(128, activation="relu", name="temperature_dense")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(2, activation="sigmoid", name="normalized_temperature")(x)
    return Model(inp, out, name="manuscript_temperature_lstm")


def build_power_model(boundary_limit_kw=50.0, rear_extra_inputs=0, rear_additive_limit_kw=0.0):
    widths = [len(columns) for columns in POWER_COLUMNS]
    widths[1] += rear_extra_inputs
    inputs = [layers.Input((width,), name=f"power_input_{i}") for i, width in enumerate(widths)]
    # Three identifiable quantities: two motor efficiencies, one pack-boundary
    # residual. No unsupported learned gearbox head disconnected from the loss.
    front = _dense_head(inputs[0], "front_eta")
    rear = _dense_head(inputs[1], "rear_eta")
    boundary = _dense_head(inputs[2], "pack_boundary")
    boundary = AuxTanhScale(boundary_limit_kw, name="pack_boundary_kw")(boundary)
    outputs, raw_names = [front, rear, boundary], ["front_eta_raw", "rear_eta_raw", "pack_boundary_raw"]
    if rear_additive_limit_kw > 0:
        # Optional bounded kW term on rear electrical power for transients the
        # efficiency map cannot express; starts at zero.
        additive = _dense_head(inputs[1], "rear_additive")
        outputs.append(AuxTanhScale(rear_additive_limit_kw, name="rear_additive_kw")(additive))
        raw_names.append("rear_additive_raw")
    model = Model(inputs, layers.Concatenate()(outputs), name="manuscript_power_mlp")
    # Start at the calibrated efficiency maps and zero pack residual. Smooth
    # logit corrections in the physics layer do not have the old dead clip zone.
    for name in raw_names:
        layer = model.get_layer(name)
        layer.set_weights([tf.zeros_like(w).numpy() for w in layer.weights])
    return model


def load_model(path):
    return tf.keras.models.load_model(path, compile=False, custom_objects=CUSTOM_OBJECTS)
