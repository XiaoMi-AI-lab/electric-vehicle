"""Batch unchanged SciPy interpolation once before TensorFlow optimization."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from .physics import ETA_MIN_DRIVE, ETA_MIN_REGEN, ETA_MAX, W_EPS_RPM, T_EPS


def lookup_efficiencies(rpm,torque,motor):
    rpm,torque = np.asarray(rpm,np.float32),np.asarray(torque,np.float32)
    answer = np.where(torque>=0,ETA_MIN_DRIVE,ETA_MIN_REGEN).astype(np.float32)
    active = (np.abs(rpm)>=W_EPS_RPM)&(np.abs(torque)>=T_EPS)
    for driving in (True,False):
        mask = active&((torque>=0) if driving else (torque<0))
        if not mask.any():
            continue
        table = motor.get("eta_map_drive" if driving else "eta_map_brake")
        if table is None:
            continue
        axes = (table["motor_torque"],table["motor_speed"])
        if "interp_rpm" not in table:
            table["interp_rpm"] = RegularGridInterpolator(axes,table["efficiency"],bounds_error=False,fill_value=np.nan)
        points = np.column_stack((torque[mask],rpm[mask]))
        eta = np.asarray(table["interp_rpm"](points))
        invalid = ~np.isfinite(eta)|(eta<=0)
        if invalid.any():
            if "interp_rpm_near" not in table:
                table["interp_rpm_near"] = RegularGridInterpolator(axes,table["efficiency"],method="nearest",bounds_error=False,fill_value=np.nan)
            eta[invalid] = table["interp_rpm_near"](points[invalid])
        minimum = ETA_MIN_DRIVE if driving else ETA_MIN_REGEN
        eta = np.where(np.isfinite(eta)&(eta>0),np.clip(eta,minimum,ETA_MAX),minimum)
        answer[mask] = eta.astype(np.float32)
    return answer


def precompute_base_efficiencies(sequence,params):
    rows = np.asarray(sequence,np.float32)[:-1]
    return np.column_stack((lookup_efficiencies(rows[:,6],rows[:,7],params["motors"][0]),
                            lookup_efficiencies(rows[:,11],rows[:,12],params["motors"][1]))).astype(np.float32)
