import numpy as np
import tensorflow as tf


def get_battery_constants(dtype=tf.float32) -> dict:
    """Build physical constants and OCV-SOC-temperature lookup tables.

    SOC is expressed as 0-100 percent, temperature in degrees Celsius, and
    table voltage as cell OCV. ``num_cell=204`` is the series cell count.
    """
    soc_keys = [0, 3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 97, 100]
    temp_keys = [-20, 25, 45]
    ocv_discharge = np.array([
        [3.228, 3.226, 3.136], [3.361, 3.354, 3.306], [3.449, 3.439, 3.419], [3.486, 3.475, 3.468],
        [3.537, 3.519, 3.509], [3.581, 3.562, 3.553], [3.616, 3.593, 3.585], [3.635, 3.625, 3.617],
        [3.652, 3.646, 3.645], [3.672, 3.665, 3.664], [3.698, 3.690, 3.688], [3.735, 3.726, 3.722],
        [3.786, 3.775, 3.769], [3.852, 3.842, 3.833], [3.929, 3.921, 3.910], [3.990, 3.981, 3.980],
        [4.050, 4.043, 4.031], [4.109, 4.104, 4.093], [4.160, 4.157, 4.147], [4.201, 4.200, 4.190],
        [4.255, 4.255, 4.240], [4.296, 4.294, 4.280], [4.357, 4.352, 4.340],
    ], dtype=np.float32)
    ocv_charge = np.array([
        [3.228, 3.226, 3.136], [3.354, 3.363, 3.312], [3.438, 3.454, 3.429], [3.474, 3.489, 3.479],
        [3.520, 3.538, 3.525], [3.563, 3.572, 3.583], [3.595, 3.618, 3.610], [3.625, 3.638, 3.635],
        [3.645, 3.655, 3.653], [3.665, 3.675, 3.673], [3.690, 3.701, 3.698], [3.726, 3.738, 3.733],
        [3.775, 3.788, 3.781], [3.844, 3.852, 3.841], [3.922, 3.930, 3.918], [3.982, 3.990, 3.978],
        [4.044, 4.051, 4.038], [4.105, 4.111, 4.098], [4.157, 4.162, 4.151], [4.199, 4.204, 4.192],
        [4.253, 4.257, 4.236], [4.295, 4.295, 4.278], [4.357, 4.352, 4.340],
    ], dtype=np.float32)
    return {
        "S": tf.constant(2.0, dtype=dtype),
        "mass": tf.constant(500.0, dtype=dtype),
        "Vc": tf.constant(0.02, dtype=dtype),
        "specific_heat": tf.constant(1200.0, dtype=dtype),
        "batt_cap": tf.constant(138.0, dtype=dtype),
        "dt": tf.constant(1.0, dtype=dtype),
        "num_cell": tf.constant(204.0, dtype=dtype),
        "soc_keys": tf.constant(soc_keys, dtype=dtype),
        "temp_discharge_keys": tf.constant(temp_keys, dtype=dtype),
        "temp_charge_keys": tf.constant(temp_keys, dtype=dtype),
        "ocv_discharge": tf.constant(ocv_discharge, dtype=dtype),
        "ocv_charge": tf.constant(ocv_charge, dtype=dtype),
    }
