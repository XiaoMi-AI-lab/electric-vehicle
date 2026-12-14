"""Seven-head powertrain network and native checkpoints for this server bundle."""
from __future__ import annotations
import os
import random
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers

class AuxTanhScale(layers.Layer):
    """Constrain the auxiliary-power head to ``[-pmax_kW, pmax_kW]``.

    Register this layer in ``custom_objects`` when loading a saved model.
    """

    def __init__(self, pmax_kW=50.0, **kwargs):
        super().__init__(**kwargs)
        self.pmax_kW = float(pmax_kW)

    def call(self, inputs):
        return self.pmax_kW * tf.math.tanh(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"pmax_kW": self.pmax_kW})
        return config


class SigmoidRange(layers.Layer):
    """Map an unconstrained scalar to the physical range [lower, upper]."""

    def __init__(self, lower, upper, **kwargs):
        super().__init__(**kwargs)
        self.lower = float(lower)
        self.upper = float(upper)

    def call(self, inputs):
        return self.lower + (self.upper - self.lower) * tf.math.sigmoid(inputs)

    def get_config(self):
        config = super().get_config()
        config.update({"lower": self.lower, "upper": self.upper})
        return config


CUSTOM_OBJECTS = {
    "AuxTanhScale": AuxTanhScale,
    "SigmoidRange": SigmoidRange,
}


def set_seed(seed: int = 40) -> None:
    """Set random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"


def _dense_head(inputs, name: str):
    """Build the MLP shared structurally by all seven parameter heads."""
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_dense_1")(inputs)
    x = layers.Dropout(0.3, name=f"{name}_drop_1")(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_dense_2")(x)
    x = layers.Dropout(0.3, name=f"{name}_drop_2")(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name=f"{name}_dense_3")(x)
    return layers.Dense(1, activation=None, name=f"{name}_raw")(x)


def build_powertrain_parameter_nn_multihead() -> Model:
    """Build the parameter-correction network for the powertrain PENN.

    The output shape is ``(batch, 7)`` with columns:
    Eff_Correct_F, Eff_Correct_R, Machine_EFF, beta,
    Cp_Correct_F, Cp_Correct_R, and Aux_Pack_extra_kW.
    """
    F_in = layers.Input(shape=(6,), name="FD_in")
    R_in = layers.Input(shape=(6,), name="RD_in")
    Machine_EFF_in = layers.Input(shape=(7,), name="Machine_EFF_in")
    beta_in = layers.Input(shape=(7,), name="beta_in")
    Cp_F_in = layers.Input(shape=(6,), name="Cp_F_in")
    Cp_R_in = layers.Input(shape=(6,), name="Cp_R_in")
    Aux_in = layers.Input(shape=(8,), name="Aux_in")

    raw_F = _dense_head(F_in, "front_eff")
    raw_R = _dense_head(R_in, "rear_eff")
    raw_Machine = _dense_head(Machine_EFF_in, "machine_eff")
    raw_beta = _dense_head(beta_in, "beta")
    raw_Cp_F = _dense_head(Cp_F_in, "cp_front")
    raw_Cp_R = _dense_head(Cp_R_in, "cp_rear")
    raw_Aux = _dense_head(Aux_in, "aux")

    Eff_Correct_F = SigmoidRange(0.01, 1.03, name="Eff_Correct_F")(raw_F)
    Eff_Correct_R = SigmoidRange(0.01, 1.03, name="Eff_Correct_R")(raw_R)
    Machine_EFF = SigmoidRange(0.2, 1.036, name="Machine_EFF")(raw_Machine)
    beta = SigmoidRange(0.1, 0.99, name="beta_correct")(raw_beta)
    Cp_Correct_F = SigmoidRange(0.1, 1.05, name="Cp_Correct_F")(raw_Cp_F)
    Cp_Correct_R = SigmoidRange(0.1, 1.05, name="Cp_Correct_R")(raw_Cp_R)
    Aux_Pack_extra_kW = AuxTanhScale(50.0, name="Aux_Pack_extra_kW")(raw_Aux)

    params = layers.Concatenate(axis=-1, name="params_correct")([
        Eff_Correct_F,
        Eff_Correct_R,
        Machine_EFF,
        beta,
        Cp_Correct_F,
        Cp_Correct_R,
        Aux_Pack_extra_kW,
    ])

    return Model(
        inputs=[F_in, R_in, Machine_EFF_in, beta_in, Cp_F_in, Cp_R_in, Aux_in],
        outputs=params,
        name="powertrain_penn_parameter_model",
    )


def load_penn_model(model_path: Path) -> Model:
    """Load this bundle's saved network with the registered custom layers."""
    return tf.keras.models.load_model(Path(model_path), compile=False, custom_objects=CUSTOM_OBJECTS)
