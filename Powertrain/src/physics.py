"""Physical powertrain model.

The calculation chain is longitudinal resistance, motor-efficiency lookup,
electrical power, loss heat, and coolant outlet temperature.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import tensorflow as tf
from scipy.interpolate import RegularGridInterpolator


ETA_MAX = 0.99
ETA_MIN_DRIVE = 0.85
ETA_MIN_REGEN = 0.60
W_EPS_RPM = 10.0
T_EPS = 1.0


def get_efficiency(n_rpm: float, torque: float, eta_map: Dict[str, np.ndarray]) -> float:
    """Look up efficiency at one motor operating point.

    The original lower bounds are retained in poorly calibrated low-speed and
    low-torque regions: 0.85 for traction and 0.60 for regeneration.
    """
    if eta_map is None:
        return ETA_MIN_DRIVE if torque >= 0 else ETA_MIN_REGEN
    if abs(n_rpm) < W_EPS_RPM or abs(torque) < T_EPS:
        return ETA_MIN_DRIVE if torque >= 0 else ETA_MIN_REGEN

    try:
        if "interp_rpm" not in eta_map:
            eta_map["interp_rpm"] = RegularGridInterpolator(
                (eta_map["motor_torque"], eta_map["motor_speed"]),
                eta_map["efficiency"],
                bounds_error=False,
                fill_value=np.nan,
            )
        eta = float(eta_map["interp_rpm"]([[torque, n_rpm]])[0])
    except Exception:
        eta = np.nan

    if not np.isfinite(eta) or eta <= 0.0:
        try:
            if "interp_rpm_near" not in eta_map:
                eta_map["interp_rpm_near"] = RegularGridInterpolator(
                    (eta_map["motor_torque"], eta_map["motor_speed"]),
                    eta_map["efficiency"],
                    method="nearest",
                    bounds_error=False,
                    fill_value=np.nan,
                )
            eta = float(eta_map["interp_rpm_near"]([[torque, n_rpm]])[0])
        except Exception:
            eta = np.nan

    eta_min = ETA_MIN_DRIVE if torque >= 0 else ETA_MIN_REGEN
    if not np.isfinite(eta) or eta <= 0.0:
        return eta_min
    return float(np.clip(eta, eta_min, ETA_MAX))


def powertrain_step_np(sim_state, drivers, params_correct, params):
    """Advance the NumPy physical model by one sample.

    This implementation supports evaluation and plotting. Training uses the
    differentiable TensorFlow version. See the README for state indices.
    """
    v_prev_kmh = float(sim_state[1])
    v_prev_mps = v_prev_kmh / 3.6

    if len(drivers) >= 15:
        (
            Ubat, v_tgt, Slope, Tin_front, Tin_rear, mdot_front, mdot_rear,
            ags_open, Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
            T_f_meas, N_f_meas, T_r_meas, N_r_meas, v_next_true_kmh,
        ) = drivers
        v_next_true_mps = float(v_next_true_kmh) / 3.6
    else:
        (
            Ubat, v_tgt, Slope, Tin_front, Tin_rear, mdot_front, mdot_rear,
            ags_open, Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
            T_f_meas, N_f_meas, T_r_meas, N_r_meas,
        ) = drivers
        v_next_true_mps = None

    Eff_Correct_F = float(params_correct[0, 0])
    Eff_Correct_R = float(params_correct[0, 1])
    Machine_EFF = float(params_correct[0, 2])
    beta = float(params_correct[0, 3])
    Cp_Correct_F = float(params_correct[0, 4])
    Cp_Correct_R = float(params_correct[0, 5])
    Aux_Pack_extra_kW = float(params_correct[0, 6])

    dt = float(params.get("dt", 1.0))
    m = float(params.get("mass", 2100.0))
    Rw = float(params.get("wheel_radius", 0.33))
    rho = float(params.get("air_density", 1.2))
    Cd0 = float(params.get("Cd", 0.22))
    area = float(params.get("frontal_area", 2.2))
    crr = float(params.get("Crr", 0.010))
    motors = params.get("motors", [])

    cp_front = Cp_Correct_F * float(params.get("cp_front", params.get("cp_cool", 3600.0)))
    cp_rear = Cp_Correct_R * float(params.get("cp_rear", params.get("cp_cool", 3600.0)))

    cd_delta = (-0.00444 * ags_open ** 2 + 0.7467 * ags_open - 0.1) * 0.001
    cd_eff = Cd0 + np.clip(cd_delta, float(params.get("cd_min", 0.05)), float(params.get("cd_max", 0.9)))

    g = 9.81
    f_aero = 0.5 * rho * area * cd_eff * v_prev_mps ** 2
    slope_tan = Slope / 100.0
    f_roll = m * g * (1.0 - slope_tan ** 2 / 2.0) * crr
    f_slope = m * g * slope_tan
    f_res = f_aero + f_roll + f_slope

    def calc_motor(motor, torque, speed_rpm, eff_correct):
        i_fd = float(motor.get("i_fd", 10.0))
        eta_gb = Machine_EFF * float(motor.get("eta_gb", 0.98))
        omega = float(speed_rpm) * 2.0 * np.pi / 60.0
        eta_map = motor.get("eta_map_drive") if torque >= 0 else motor.get("eta_map_brake")
        eta_min = ETA_MIN_DRIVE if torque >= 0 else ETA_MIN_REGEN
        eta_base = np.clip(get_efficiency(speed_rpm, torque, eta_map), eta_min, ETA_MAX)
        eta = float(np.clip(eta_base * eff_correct, eta_min, ETA_MAX))
        p_mech = torque * omega
        p_elec = p_mech / max(eta, 1e-3) if torque >= 0 else p_mech * eta
        p_loss = p_elec - p_mech
        q_cool = max(0.0, beta * p_loss)
        t_wheel = torque * i_fd * eta_gb
        return p_elec, q_cool, t_wheel

    T_f = float(T_f_meas)
    N_f = float(N_f_meas)
    T_r = float(T_r_meas)
    N_r = float(N_r_meas)
    p_elec_f, q_cool_f, t_whl_f = calc_motor(motors[0], T_f, N_f, Eff_Correct_F)
    p_elec_r, q_cool_r, t_whl_r = calc_motor(motors[1], T_r, N_r, Eff_Correct_R)

    if v_next_true_mps is not None:
        a_true = (v_next_true_mps - v_prev_mps) / dt
        f_trac_needed = m * a_true + f_res
        t_whl_needed = f_trac_needed * Rw
        t_mech_whl = min(0.0, t_whl_needed - (t_whl_f + t_whl_r))
        bias = float(params.get("brake_bias_front", 0.5))
        t_mech_front = bias * t_mech_whl
        t_mech_rear = (1.0 - bias) * t_mech_whl
    else:
        p_eff = max(0.0, max(float(Brk_masterCylinder_pressure), float(Brk_Cylinder_pressure)) - float(params.get("brake_pressure_threshold", 0.0)))
        t_mech_front = -max(0.0, float(params.get("brake_k_front", 0.0)) * p_eff)
        t_mech_rear = -max(0.0, float(params.get("brake_k_rear", 0.0)) * p_eff)

    f_trac = (t_whl_f + t_whl_r + t_mech_front + t_mech_rear) / Rw
    a_phy = (f_trac - f_res) / m
    v_new_kmh = max(0.0, v_prev_mps + a_phy * dt) * 3.6

    p_pack_tot_w = p_elec_f + p_elec_r + 1000.0 * Aux_Pack_extra_kW
    mdot_front_eff = max(0.0, float(mdot_front))
    mdot_rear_eff = max(0.0, float(mdot_rear))
    tout_front = Tin_front if mdot_front_eff <= 1e-6 or cp_front <= 1.0 else Tin_front + q_cool_f / (mdot_front_eff * cp_front)
    tout_rear = Tin_rear if mdot_rear_eff <= 1.0 or cp_rear <= 1.0 else Tin_rear + q_cool_r / (mdot_rear_eff * cp_rear)

    return (
        Ubat, v_new_kmh, Slope, Tin_front, Tin_rear, mdot_front, mdot_rear, ags_open,
        p_pack_tot_w, p_elec_f, p_elec_r, tout_front, tout_rear, N_f, T_f, N_r, T_r,
    )


def powertrain_step_tf(sim_state, drivers, params_correct, params):
    """Advance the differentiable TensorFlow model by one sample."""
    v_prev_kmh = tf.cast(sim_state[1], tf.float32)
    v_prev_mps = v_prev_kmh / tf.constant(3.6, tf.float32)

    (
        Ubat, v_tgt, Slope, Tin_front, Tin_rear, mdot_front, mdot_rear,
        ags_open, Brk_masterCylinder_pressure, Brk_Cylinder_pressure,
        T_f_meas, N_f_meas, T_r_meas, N_r_meas, v_next_true_kmh,
    ) = drivers
    v_next_true_mps = tf.cast(v_next_true_kmh, tf.float32) / tf.constant(3.6, tf.float32)

    Eff_Correct_F = params_correct[0, 0]
    Eff_Correct_R = params_correct[0, 1]
    Machine_EFF = params_correct[0, 2]
    beta = params_correct[0, 3]
    Cp_Correct_F = params_correct[0, 4]
    Cp_Correct_R = params_correct[0, 5]
    Aux_Pack_extra_kW = params_correct[0, 6]

    dt = float(params.get("dt", 1.0))
    m = float(params.get("mass", 2100.0))
    Rw = float(params.get("wheel_radius", 0.33))
    rho = float(params.get("air_density", 1.2))
    Cd0 = float(params.get("Cd", 0.22))
    area = float(params.get("frontal_area", 2.2))
    crr = float(params.get("Crr", 0.010))
    motors = params.get("motors", [])

    cp_front = Cp_Correct_F * float(params.get("cp_front", params.get("cp_cool", 3600.0)))
    cp_rear = Cp_Correct_R * float(params.get("cp_rear", params.get("cp_cool", 3600.0)))

    cd_delta = (-0.00444 * ags_open ** 2 + 0.7467 * ags_open - 0.1) * 0.001
    cd_eff = Cd0 + tf.clip_by_value(cd_delta, float(params.get("cd_min", 0.05)), float(params.get("cd_max", 0.9)))

    g = 9.81
    f_aero = 0.5 * rho * area * cd_eff * tf.square(v_prev_mps)
    slope_tan = Slope / 100.0
    f_roll = m * g * (1.0 - slope_tan ** 2 / 2.0) * crr
    f_slope = m * g * slope_tan
    f_res = f_aero + f_roll + f_slope

    def calc_motor_tf(motor, torque, speed_rpm, eff_correct):
        i_fd = tf.constant(float(motor.get("i_fd", 10.0)), tf.float32)
        eta_gb = Machine_EFF * tf.constant(float(motor.get("eta_gb", 0.98)), tf.float32)
        omega = speed_rpm * tf.constant(2.0 * np.pi / 60.0, tf.float32)

        def eff_base_py(n, t):
            t = float(t)
            eta_map = motor.get("eta_map_drive") if t >= 0.0 else motor.get("eta_map_brake")
            return np.float32(get_efficiency(float(n), t, eta_map))

        eta_base = tf.numpy_function(eff_base_py, [speed_rpm, torque], tf.float32)
        eta_min = tf.where(torque >= 0.0, tf.constant(ETA_MIN_DRIVE, tf.float32), tf.constant(ETA_MIN_REGEN, tf.float32))
        eta_base = tf.where(tf.math.is_finite(eta_base), eta_base, eta_min)
        eta = tf.clip_by_value(eta_base * eff_correct, eta_min, tf.constant(ETA_MAX, tf.float32))

        p_mech = torque * omega
        p_elec = tf.where(torque >= 0.0, p_mech / tf.maximum(eta, 1e-3), p_mech * eta)
        p_loss = p_elec - p_mech
        q_cool = tf.maximum(0.0, beta * p_loss)
        t_wheel = torque * i_fd * eta_gb
        return p_elec, q_cool, t_wheel

    T_f = tf.cast(T_f_meas, tf.float32)
    N_f = tf.cast(N_f_meas, tf.float32)
    T_r = tf.cast(T_r_meas, tf.float32)
    N_r = tf.cast(N_r_meas, tf.float32)
    p_elec_f, q_cool_f, t_whl_f = calc_motor_tf(motors[0], T_f, N_f, Eff_Correct_F)
    p_elec_r, q_cool_r, t_whl_r = calc_motor_tf(motors[1], T_r, N_r, Eff_Correct_R)

    a_true = (v_next_true_mps - v_prev_mps) / tf.constant(dt, tf.float32)
    f_trac_needed = m * a_true + tf.cast(f_res, tf.float32)
    t_whl_needed = f_trac_needed * Rw
    t_mech_whl = tf.minimum(0.0, t_whl_needed - (t_whl_f + t_whl_r))
    bias = float(params.get("brake_bias_front", 0.5))
    t_mech_front = bias * t_mech_whl
    t_mech_rear = (1.0 - bias) * t_mech_whl

    f_trac = (t_whl_f + t_whl_r + t_mech_front + t_mech_rear) / Rw
    a_phy = (f_trac - tf.cast(f_res, tf.float32)) / m
    v_new_kmh = tf.maximum(0.0, v_prev_mps + a_phy * tf.constant(dt, tf.float32)) * 3.6

    p_pack_tot_w = p_elec_f + p_elec_r + 1000.0 * Aux_Pack_extra_kW
    mdot_front_eff = tf.maximum(0.0, tf.cast(mdot_front, tf.float32))
    mdot_rear_eff = tf.maximum(0.0, tf.cast(mdot_rear, tf.float32))
    tout_front = tf.where(
        tf.logical_or(mdot_front_eff <= 1e-6, cp_front <= 1.0),
        tf.cast(Tin_front, tf.float32),
        tf.cast(Tin_front, tf.float32) + tf.math.divide_no_nan(q_cool_f, mdot_front_eff * cp_front),
    )
    tout_rear = tf.where(
        tf.logical_or(mdot_rear_eff <= 1.0, cp_rear <= 1.0),
        tf.cast(Tin_rear, tf.float32),
        tf.cast(Tin_rear, tf.float32) + tf.math.divide_no_nan(q_cool_r, mdot_rear_eff * cp_rear),
    )

    return (
        Ubat, v_new_kmh, Slope, Tin_front, Tin_rear, mdot_front, mdot_rear, ags_open,
        p_pack_tot_w, p_elec_f, p_elec_r, tout_front, tout_rear, N_f, T_f, N_r, T_r,
    )
