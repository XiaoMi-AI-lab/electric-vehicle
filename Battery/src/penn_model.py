from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


class ElecNormalizationLayer1(layers.Layer):
    """Normalize electrical input 1: [SOC, battery temperature, current]."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mean = tf.constant([0.0, 10.0, 0.0], dtype=tf.float32)
        self.std = tf.constant([100.0, 35.0, 200.0], dtype=tf.float32)

    def call(self, inputs):
        return (inputs - self.mean) / self.std

    def get_config(self):
        return super().get_config()


class ElecNormalizationLayer2(layers.Layer):
    """Normalize electrical input 2: [SOC, battery temperature]."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mean = tf.constant([0.0, 10.0], dtype=tf.float32)
        self.std = tf.constant([100.0, 35.0], dtype=tf.float32)

    def call(self, inputs):
        return (inputs - self.mean) / self.std

    def get_config(self):
        return super().get_config()


class ThermNormalizationLayer1(layers.Layer):
    """Normalize thermal input 1: vehicle speed scaled by 150 km/h."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scale = tf.constant(150.0, dtype=tf.float32)

    def call(self, inputs):
        return inputs / self.scale

    def get_config(self):
        return super().get_config()


class ThermNormalizationLayer2(layers.Layer):
    """Normalize thermal input 2: pump flow scaled by 10 L/min."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scale = tf.constant(10.0, dtype=tf.float32)

    def call(self, inputs):
        return inputs / self.scale

    def get_config(self):
        return super().get_config()


def build_battery_penn_model() -> keras.Model:
    """Build the four-head battery PENN parameter network.

    The architecture follows the final ``build_nn4.py`` implementation. It
    predicts physical parameters; voltage and temperature are produced by the
    recurrence in ``simulation.py``.
    """
    elec_in1 = layers.Input(shape=(3,), name="elec_inputs1")
    elec_in2 = layers.Input(shape=(2,), name="elec_inputs2")
    therm_in1 = layers.Input(shape=(1,), name="therm_inputs1")
    therm_in2 = layers.Input(shape=(1,), name="therm_inputs2")

    elec_norm1 = ElecNormalizationLayer1(name="elec_norm1")(elec_in1)
    elec_norm2 = ElecNormalizationLayer2(name="elec_norm2")(elec_in2)
    therm_norm1 = ThermNormalizationLayer1(name="therm_norm1")(therm_in1)
    therm_norm2 = ThermNormalizationLayer2(name="therm_norm2")(therm_in2)

    x1 = layers.Dense(32, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="elec_head1_dense1")(elec_norm1)
    x1 = layers.Dense(32, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="elec_head1_dense2")(x1)
    x1 = layers.Dropout(0.2, name="elec_head1_dropout")(x1)
    raw_elec1 = layers.Dense(3, name="raw_elec1")(x1)

    x2 = layers.Dense(16, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="elec_head2_dense1")(elec_norm2)
    x2 = layers.Dense(8, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="elec_head2_dense2")(x2)
    x2 = layers.Dropout(0.2, name="elec_head2_dropout")(x2)
    raw_elec2 = layers.Dense(1, name="raw_elec2")(x2)

    x3 = layers.Dense(32, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="therm_head1_dense1")(therm_norm1)
    x3 = layers.Dense(16, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="therm_head1_dense2")(x3)
    x3 = layers.Dropout(0.2, name="therm_head1_dropout")(x3)
    raw_therm1 = layers.Dense(2, name="raw_therm1")(x3)

    x4 = layers.Dense(16, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="therm_head2_dense1")(therm_norm2)
    x4 = layers.Dense(8, activation="swish", kernel_regularizer=regularizers.l2(1e-4), name="therm_head2_dense2")(x4)
    x4 = layers.Dropout(0.2, name="therm_head2_dropout")(x4)
    raw_therm2 = layers.Dense(1, name="raw_therm2")(x4)

    s_e1 = tf.keras.activations.sigmoid(raw_elec1)
    s_e2 = tf.keras.activations.sigmoid(raw_elec2)
    s_t1 = tf.keras.activations.sigmoid(raw_therm1)
    s_t2 = tf.keras.activations.sigmoid(raw_therm2)

    rom = 1e-4 + (2.0 - 1e-4) * s_e1[:, 0:1]
    rp = 1e-4 + (2.0 - 1e-4) * s_e1[:, 1:2]
    log_cp_l = tf.math.log(tf.cast(1e-4, raw_elec1.dtype))
    log_cp_u = tf.math.log(tf.cast(1e5, raw_elec1.dtype))
    cp = tf.exp(log_cp_l + (log_cp_u - log_cp_l) * s_e1[:, 2:3])
    ocv_bias = -1.0 + 2.0 * s_e2[:, 0:1]
    h = 0.1 + (100.0 - 0.1) * s_t1[:, 0:1]
    hca = 0.1 + (1000.0 - 0.1) * s_t1[:, 1:2]
    log_rc_l = tf.math.log(tf.cast(1e-4, raw_therm2.dtype))
    log_rc_u = tf.math.log(tf.cast(100.0, raw_therm2.dtype))
    rc = tf.exp(log_rc_l + (log_rc_u - log_rc_l) * s_t2[:, 0:1])

    params = layers.Concatenate(axis=-1, name="params_concat")([rom, rp, cp, ocv_bias, h, hca, rc])
    return keras.Model(
        inputs=[elec_in1, elec_in2, therm_in1, therm_in2],
        outputs=params,
        name="battery_penn_parameter_network",
    )


def custom_objects() -> dict:
    """Return custom layers required when loading a .keras model."""
    return {
        "ElecNormalizationLayer1": ElecNormalizationLayer1,
        "ElecNormalizationLayer2": ElecNormalizationLayer2,
        "ThermNormalizationLayer1": ThermNormalizationLayer1,
        "ThermNormalizationLayer2": ThermNormalizationLayer2,
    }


def load_battery_penn_model(model_path):
    """Load a trained battery PENN parameter network.

    Both native tf.keras files and Keras 3 zip containers are supported. For
    the latter, the network is rebuilt and ``model.weights.h5`` is loaded.
    """
    model_path = Path(model_path)
    try:
        return keras.models.load_model(model_path, custom_objects=custom_objects(), compile=False)
    except (OSError, TypeError, ValueError) as exc:
        # Keras 3 archives saved by Keras 2 reference ``keras.src.*`` modules that the
        # installed Keras cannot deserialize; rebuild the graph and load the weights.
        if not zipfile.is_zipfile(model_path):
            raise exc

    with zipfile.ZipFile(model_path) as zf:
        if "model.weights.h5" not in zf.namelist():
            raise ValueError(f"{model_path} is a zip file without model.weights.h5")
        with tempfile.TemporaryDirectory() as tmp_dir:
            zf.extract("model.weights.h5", tmp_dir)
            weights_path = Path(tmp_dir) / "model.weights.h5"
            model = build_battery_penn_model()
            _load_keras3_zip_weights_by_layer_order(model, weights_path)
            return model


def _load_keras3_zip_weights_by_layer_order(model: keras.Model, weights_path: Path) -> None:
    """Map Keras 3 weight groups to the current tf.keras model.

    The final legacy artifact used automatic names such as ``dense_1``. The
    mapping below follows the semantic layer order in ``build_nn4.py``.
    """
    import h5py

    # Keras 3 weight-group name -> current explicit layer name.
    group_to_layer = {
        "dense": "elec_head1_dense1",
        "dense_2": "elec_head1_dense2",
        "dense_8": "raw_elec1",
        "dense_3": "elec_head2_dense1",
        "dense_6": "elec_head2_dense2",
        "dense_10": "raw_elec2",
        "dense_4": "therm_head1_dense1",
        "dense_7": "therm_head1_dense2",
        "dense_11": "raw_therm1",
        "dense_1": "therm_head2_dense1",
        "dense_5": "therm_head2_dense2",
        "dense_9": "raw_therm2",
    }
    with h5py.File(weights_path, "r") as h5:
        for group_name, layer_name in group_to_layer.items():
            var_group = h5["layers"][group_name]["vars"]
            weights = [var_group[str(i)][()] for i in range(len(var_group.keys()))]
            model.get_layer(layer_name).set_weights(weights)
