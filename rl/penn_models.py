"""NumPy versions of the trained PENN sub-modules embedded in the RL environment.

PowerPENN
    Motor-efficiency correction of the powertrain PENN (Power/Powermodel_fast, released run
    ``trained/rearhist_A_hist_s40``). For each motor the efficiency is
        eta = eta_min + (eta_max - eta_min) * sigmoid(logit(prior) + NN(inputs)),
    where the prior is the bench efficiency map with the same lookup rules as the powertrain
    code. The rear head also sees the previous step (t-1) of rear speed/torque.
PENNBatteryPack
    Battery PENN (BatteryPENN_RL, ``all_physics_informed_battery_model_sequential12.keras``):
    the network predicts Rom, Rp, Cp, an OCV bias, h, hca and Rc; the equivalent circuit and
    lumped thermal model are the same equations as ``BatteryPENN_RL/tf_battery.py``.

Weights come from models/*.npz (tools/export_penn_weights.py). Both classes reproduce their
TensorFlow originals; see tools/verify_power_penn.py and tools/verify_battery_penn.py.
"""
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

ETA_MAX = 0.99
ETA_MIN_DRIVE = 0.85
ETA_MIN_REGEN = 0.60
W_EPS_RPM = 10.0
T_EPS = 1.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _activation(x, name):
    if name == "relu":
        return np.maximum(x, 0.0)
    if name in ("silu", "swish"):
        return x * _sigmoid(x)
    if name == "linear":
        return x
    raise ValueError(f"Unsupported activation: {name}")


def _load_chain(z, prefix):
    return [(z[f"{prefix}_W{i}"], z[f"{prefix}_b{i}"], str(z[f"{prefix}_act{i}"]))
            for i in range(int(z[f"{prefix}_layers"]))]


def _mlp(x, chain):
    # Some BLAS builds (numpy 2 + Apple Accelerate) set spurious floating-point flags in small
    # matmuls; ignore the flags and check the result explicitly instead.
    with np.errstate(all="ignore"):
        for W, b, act in chain:  # Dropout layers are inactive at inference
            x = _activation(x @ W + b, act)
    if not np.isfinite(x).all():
        raise FloatingPointError("Non-finite PENN network output")
    return x


# ---------------------------------------------------------------- efficiency-map prior
def read_eta_map(path):
    """Torque rows x speed columns, same parsing as Powermodel_fast/src/eta_map.py."""
    df = pd.read_csv(path, index_col=0)

    def numbers(values):
        out = []
        for value in values:
            s = str(value).strip().lower().replace("rpm", "").replace("nm", "")
            out.append(float(s.strip("()[]")))
        return np.array(out, dtype=np.float64)

    torque, speed = numbers(df.index), numbers(df.columns)
    eff = df.to_numpy(dtype=np.float64)
    ti, si = np.argsort(torque), np.argsort(speed)
    eff = eff[np.ix_(ti, si)]
    return torque[ti], speed[si], np.where(np.isfinite(eff), eff, 0.01)


class _Grid2D:
    """Bilinear / nearest lookup on a rectilinear grid, bit-identical to scipy's RegularGridInterpolator (linear / nearest,
    bounds_error=False, fill_value=nan) but without its per-call overhead. Scalar (pure Python floats) and array versions."""

    def __init__(self, rgi):
        gt, gn = rgi.grid
        self.gt, self.gn, self.v = np.asarray(gt, float), np.asarray(gn, float), np.asarray(rgi.values, float)
        self.lt, self.ln, self.vl = self.gt.tolist(), self.gn.tolist(), self.v.tolist()
        self.t0, self.t1, self.n0, self.n1 = self.lt[0], self.lt[-1], self.ln[0], self.ln[-1]
        self.it, self.in_ = len(self.lt) - 2, len(self.ln) - 2

    def inside(self, t, n):
        return self.t0 <= t <= self.t1 and self.n0 <= n <= self.n1

    def cell(self, t, n):
        i = min(max(bisect_right(self.lt, t) - 1, 0), self.it)
        j = min(max(bisect_right(self.ln, n) - 1, 0), self.in_)
        return i, j, (t - self.lt[i]) / (self.lt[i + 1] - self.lt[i]), (n - self.ln[j]) / (self.ln[j + 1] - self.ln[j])

    def linear(self, t, n):
        i, j, y0, y1 = self.cell(t, n)
        r0, r1 = self.vl[i], self.vl[i + 1]
        return r0[j] * (1 - y0) * (1 - y1) + r0[j + 1] * (1 - y0) * y1 + r1[j] * y0 * (1 - y1) + r1[j + 1] * y0 * y1

    def nearest(self, t, n):
        i, j, y0, y1 = self.cell(t, n)
        return self.vl[i if y0 <= .5 else i + 1][j if y1 <= .5 else j + 1]

    def cell_arr(self, t, n):
        i = np.clip(np.searchsorted(self.gt, t, side="right") - 1, 0, self.it)
        j = np.clip(np.searchsorted(self.gn, n, side="right") - 1, 0, self.in_)
        return i, j, (t - self.gt[i]) / (self.gt[i + 1] - self.gt[i]), (n - self.gn[j]) / (self.gn[j + 1] - self.gn[j])

    def linear_arr(self, t, n):
        i, j, y0, y1 = self.cell_arr(t, n)
        v = self.v
        return (v[i, j] * (1 - y0) * (1 - y1) + v[i, j + 1] * (1 - y0) * y1 + v[i + 1, j] * y0 * (1 - y1)
                + v[i + 1, j + 1] * y0 * y1)

    def nearest_arr(self, t, n):
        i, j, y0, y1 = self.cell_arr(t, n)
        return self.v[np.where(y0 <= .5, i, i + 1), np.where(y1 <= .5, j, j + 1)]


class MapPrior:
    """Bench-map efficiency with the powertrain PENN's lookup rules (efficiency_cache.py)."""

    def __init__(self, drive_csv, brake_csv):
        self._grids = {}
        for key, path in (("drive", drive_csv), ("brake", brake_csv)):
            torque, speed, eff = read_eta_map(path)
            self._grids[key] = _Grid2D(RegularGridInterpolator((torque, speed), eff, bounds_error=False, fill_value=np.nan))

    def __call__(self, rpm, torque):
        # Reverse rotation is reflected into the map's positive-speed coordinates.
        if rpm < 0:
            rpm, torque = -rpm, -torque
        driving = torque >= 0
        minimum = ETA_MIN_DRIVE if driving else ETA_MIN_REGEN
        if abs(rpm) < W_EPS_RPM or abs(torque) < T_EPS:
            return minimum
        grid = self._grids["drive" if driving else "brake"]
        if not grid.inside(torque, rpm):  # linear and nearest lookups both give nan outside the grid
            return minimum
        eta = grid.linear(torque, rpm)
        if not eta > 0:
            eta = grid.nearest(torque, rpm)
        if not eta > 0:
            return minimum
        return float(min(max(eta, minimum), ETA_MAX))

    def many(self, rpm, torque):
        """Array version for one speed and several torques (same rules as ``__call__``)."""
        torque = np.asarray(torque, dtype=float)
        if rpm < 0:
            rpm, torque = -rpm, -torque
        driving = torque >= 0
        minimum = np.where(driving, ETA_MIN_DRIVE, ETA_MIN_REGEN)
        out = minimum.copy()
        if abs(rpm) < W_EPS_RPM:
            return out
        rpm_a = np.full_like(torque, rpm)
        for key, sel in (("drive", driving), ("brake", ~driving)):
            sel = sel & (np.abs(torque) >= T_EPS)
            if not sel.any():
                continue
            g, t = self._grids[key], torque[sel]
            ok = (t >= g.t0) & (t <= g.t1) & (rpm >= g.n0) & (rpm <= g.n1)
            eta = np.full(t.shape, np.nan)
            if ok.any():
                eta[ok] = g.linear_arr(t[ok], rpm_a[sel][ok])
                redo = ok & ~(eta > 0)
                if redo.any():
                    eta[redo] = g.nearest_arr(t[redo], rpm_a[sel][redo])
            eta = np.where(eta > 0, np.clip(eta, minimum[sel], ETA_MAX), minimum[sel])
            out[sel] = eta
        return out


# ---------------------------------------------------------------- powertrain PENN
class PowerPENN:
    """Front/rear motor efficiencies; call reset() at the start of every episode."""

    def __init__(self, npz_path, map_dir):
        z = np.load(npz_path)
        self.front, self.rear = _load_chain(z, "front"), _load_chain(z, "rear")
        self.lo0, self.span0 = z["power_0_min"], z["power_0_span"]
        self.lo1, self.span1 = z["power_1_min"], z["power_1_span"]
        self.eta_min, self.eta_max = float(z["eta_min"]), float(z["eta_max"])
        self.mech_scale_kw = float(z["mechanical_scale_kw"])
        map_dir = Path(map_dir)
        self.prior_f = MapPrior(map_dir / "Fmotor_Drveff.csv", map_dir / "Fmotor_Brkeff.csv")
        self.prior_r = MapPrior(map_dir / "Rmotor_Drveff.csv", map_dir / "Rmotor_Brkeff.csv")
        self.prev_rear = None

    def reset(self):
        self.prev_rear = None

    def _eta(self, base, correction):
        prior = np.clip((base - self.eta_min) / (self.eta_max - self.eta_min), 1e-4, 1 - 1e-4)
        logit = np.log(prior) - np.log1p(-prior)
        return self.eta_min + (self.eta_max - self.eta_min) * _sigmoid(logit + correction)

    def rear_history(self, rpm, torque):
        """Seven causal features from t and t-1 (Powermodel_fast rear_history_features)."""
        prev_rpm, prev_tq = self.prev_rear if self.prev_rear is not None else (rpm, torque)
        lo, span = self.lo1, self.span1
        kw = 2 * np.pi / 60000 / self.mech_scale_kw
        q, prev_q = rpm * torque * kw, prev_rpm * prev_tq * kw
        return np.array([(prev_rpm - lo[3]) / span[3], (prev_tq - lo[4]) / span[4],
                         (rpm - prev_rpm) / span[3], (torque - prev_tq) / span[4], q, prev_q, q - prev_q])

    def efficiencies_many(self, v_kmh, soc_pct, n_f, T_f, tm_f, tc_f, n_r, T_r, tm_r, tc_r, slope_pct=0.0):
        """Same as ``efficiencies`` for several torque pairs (arrays T_f, T_r) at one operating point; the rear history of the
        previous step is the one currently stored and is left unchanged. Returns eta_f, eta_r, base_f, base_r (arrays)."""
        T_f, T_r = np.asarray(T_f, dtype=float), np.asarray(T_r, dtype=float)
        m = len(T_f)
        base_f, base_r = self.prior_f.many(n_f, T_f), self.prior_r.many(n_r, T_r)
        const_f = np.array([v_kmh, slope_pct, soc_pct, n_f, 0.0, tm_f, tc_f])
        const_r = np.array([v_kmh, slope_pct, soc_pct, n_r, 0.0, tm_r, tc_r])
        raw_f, raw_r = np.tile(const_f, (m, 1)), np.tile(const_r, (m, 1))
        raw_f[:, 4], raw_r[:, 4] = T_f, T_r
        x_f = (raw_f - self.lo0) / self.span0
        prev_rpm, prev_tq = self.prev_rear if self.prev_rear is not None else (None, None)
        if prev_rpm is None:
            prev_rpm, prev_tq = n_r, T_r
        lo, span = self.lo1, self.span1
        kw = 2 * np.pi / 60000 / self.mech_scale_kw
        q, prev_q = n_r * T_r * kw, prev_rpm * prev_tq * kw
        hist = np.empty((m, 7))
        hist[:, 0], hist[:, 1] = (prev_rpm - lo[3]) / span[3], (prev_tq - lo[4]) / span[4]
        hist[:, 2], hist[:, 3] = (n_r - prev_rpm) / span[3], (T_r - prev_tq) / span[4]
        hist[:, 4], hist[:, 5], hist[:, 6] = q, prev_q, q - prev_q
        x_r = np.concatenate(((raw_r - self.lo1) / self.span1, hist), axis=1)
        eta_f = self._eta(base_f, _mlp(x_f, self.front)[:, 0])
        eta_r = self._eta(base_r, _mlp(x_r, self.rear)[:, 0])
        return eta_f, eta_r, base_f, base_r

    def efficiencies(self, v_kmh, soc_pct, front, rear, slope_pct=0.0):
        """front/rear = (rpm, torque_Nm, motor_temp_C, coolant_out_C). Returns eta_f, eta_r, base_f, base_r."""
        rpm_f, tq_f, tm_f, tc_f = front
        rpm_r, tq_r, tm_r, tc_r = rear
        base_f, base_r = self.prior_f(rpm_f, tq_f), self.prior_r(rpm_r, tq_r)
        x_f = (np.array([v_kmh, slope_pct, soc_pct, rpm_f, tq_f, tm_f, tc_f]) - self.lo0) / self.span0
        x_r = (np.array([v_kmh, slope_pct, soc_pct, rpm_r, tq_r, tm_r, tc_r]) - self.lo1) / self.span1
        x_r = np.concatenate((x_r, self.rear_history(rpm_r, tq_r)))
        self.prev_rear = (rpm_r, tq_r)
        eta_f = self._eta(base_f, _mlp(x_f, self.front)[0])
        eta_r = self._eta(base_r, _mlp(x_r, self.rear)[0])
        return float(eta_f), float(eta_r), base_f, base_r


# ---------------------------------------------------------------- battery PENN
SOC_KEYS = np.array([0, 3, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 97, 100],
                    dtype=np.float64)
TEMP_KEYS = np.array([-20.0, 25.0, 45.0])
OCV_DISCHARGE = np.array([
    [3.228, 3.226, 3.136], [3.361, 3.354, 3.306], [3.449, 3.439, 3.419], [3.486, 3.475, 3.468],
    [3.537, 3.519, 3.509], [3.581, 3.562, 3.553], [3.616, 3.593, 3.585], [3.635, 3.625, 3.617],
    [3.652, 3.646, 3.645], [3.672, 3.665, 3.664], [3.698, 3.690, 3.688], [3.735, 3.726, 3.722],
    [3.786, 3.775, 3.769], [3.852, 3.842, 3.833], [3.929, 3.921, 3.910], [3.990, 3.981, 3.980],
    [4.050, 4.043, 4.031], [4.109, 4.104, 4.093], [4.160, 4.157, 4.147], [4.201, 4.200, 4.190],
    [4.255, 4.255, 4.240], [4.296, 4.294, 4.280], [4.357, 4.352, 4.340]])
OCV_CHARGE = np.array([
    [3.228, 3.226, 3.136], [3.354, 3.363, 3.312], [3.438, 3.454, 3.429], [3.474, 3.489, 3.479],
    [3.520, 3.538, 3.525], [3.563, 3.572, 3.583], [3.595, 3.618, 3.610], [3.625, 3.638, 3.635],
    [3.645, 3.655, 3.653], [3.665, 3.675, 3.673], [3.690, 3.701, 3.698], [3.726, 3.738, 3.733],
    [3.775, 3.788, 3.781], [3.844, 3.852, 3.841], [3.922, 3.930, 3.918], [3.982, 3.990, 3.978],
    [4.044, 4.051, 4.038], [4.105, 4.111, 4.098], [4.157, 4.162, 4.151], [4.199, 4.204, 4.192],
    [4.253, 4.257, 4.236], [4.295, 4.295, 4.278], [4.357, 4.352, 4.340]])
# Pack constants of the trained battery PENN (tf_battery.py / build_nn4.py).
BATTERY_CONSTANTS = dict(S=2.0, mass=500.0, Vc=0.02, specific_heat=1200.0, batt_cap=138.0, num_cell=204.0,
                         cp_coolant=3400.0, rho_coolant=1050.0, kgps_per_lpm=0.01773)


def _bilinear(table, soc, temp):
    """interp2d of tf_battery.py: clip to the table, then bilinear."""
    soc = min(max(soc, SOC_KEYS[0]), SOC_KEYS[-1])
    temp = min(max(temp, TEMP_KEYS[0]), TEMP_KEYS[-1])
    i = min(max(int(np.searchsorted(SOC_KEYS, soc, side="right")), 1), len(SOC_KEYS) - 1)
    j = min(max(int(np.searchsorted(TEMP_KEYS, temp, side="right")), 1), len(TEMP_KEYS) - 1)
    ws = (soc - SOC_KEYS[i - 1]) / (SOC_KEYS[i] - SOC_KEYS[i - 1] + 1e-8)
    wt = (temp - TEMP_KEYS[j - 1]) / (TEMP_KEYS[j] - TEMP_KEYS[j - 1] + 1e-8)
    y1 = table[i - 1, j - 1] * (1 - wt) + table[i - 1, j] * wt
    y2 = table[i, j - 1] * (1 - wt) + table[i, j] * wt
    return y1 * (1 - ws) + y2 * ws


class PENNBatteryPack:
    """Battery PENN with the RL environment's battery interface.

    Current is positive for charging (A). ``x = [SOC (0-1), Tb, Up, Tout]`` as in the
    physics-only BatteryPackModel. The original code clips the coolant outlet temperature to
    0-70 C; in the RL environment the lower bound defaults to -40 C so that sub-zero coolant
    in the cold scenario is not turned into a heat source (pass tout_bounds=(0, 70) to match
    the original exactly).
    """

    def __init__(self, npz_path, dt=1.0, tb_bounds=(-40.0, 70.0), tout_bounds=(-40.0, 70.0), constants=None):
        z = np.load(npz_path)
        self.heads = {name: _load_chain(z, name) for name in ("elec1", "elec2", "therm1", "therm2")}
        self.c = dict(BATTERY_CONSTANTS, **(constants or {}))
        self.dt = float(dt)
        self.tb_bounds, self.tout_bounds = tb_bounds, tout_bounds
        self.x = np.zeros(4)
        self.Tamb = 25.0
        self.last_params = None

    def reset(self, SOC0=0.6, Tb0_degC=25.0, Up0_V=0.0, Tc0_degC=25.0, Tamb_degC=25.0):
        self.x[:] = [float(SOC0), float(Tb0_degC), float(Up0_V), float(Tc0_degC)]
        self.Tamb = float(Tamb_degC)
        self.last_params = None

    def params(self, soc_pct, tb, current, speed_kmh, flow_lpm):
        """Rom, Rp, Cp, ocv_bias, h, hca, Rc (network outputs, clipped like tf_battery.py)."""
        e1 = _sigmoid(_mlp((np.array([soc_pct, tb, current]) - [0.0, 10.0, 0.0]) / [100.0, 35.0, 200.0],
                           self.heads["elec1"]))
        e2 = _sigmoid(_mlp((np.array([soc_pct, tb]) - [0.0, 10.0]) / [100.0, 35.0], self.heads["elec2"]))
        t1 = _sigmoid(_mlp(np.array([speed_kmh / 150.0]), self.heads["therm1"]))
        t2 = _sigmoid(_mlp(np.array([flow_lpm / 10.0]), self.heads["therm2"]))
        rom = 1e-4 + 1.9999 * e1[0]
        rp = 1e-4 + 1.9999 * e1[1]
        cp = np.exp(np.log(1e-4) + (np.log(1e5) - np.log(1e-4)) * e1[2])
        ocv_bias = -1.0 + 2.0 * e2[0]
        h = 0.1 + 99.9 * t1[0]
        hca = 0.1 + 999.9 * t1[1]
        rc = np.exp(np.log(1e-4) + (np.log(100.0) - np.log(1e-4)) * t2[0])
        return (min(max(float(rom), 1e-4), 2.0), min(max(float(rp), 1e-4), 2.0), min(max(float(cp), 1e-3), 1e5),
                min(max(float(ocv_bias), -1.0), 1.0), min(max(float(h), 0.1), 100.0),
                min(max(float(hca), 0.1), 1000.0), min(max(float(rc), 1e-3), 100.0))

    def _ocv(self, soc_pct, tb, current, ocv_bias):
        table = OCV_CHARGE if current >= 0 else OCV_DISCHARGE
        return _bilinear(table, soc_pct, tb) * self.c["num_cell"] + ocv_bias

    def advance(self, current, tin, flow_lpm, tamb, speed_kmh, nn_current=None):
        """One tf_battery.differentiable_battery_step. ``nn_current`` is the current fed to the
        network (the original rollout uses I(t) for the network and I(t+1) for the physics)."""
        c, dt = self.c, self.dt
        soc_frac, tb0, up0, tout0 = self.x
        soc0 = soc_frac * 100.0
        nn_i = current if nn_current is None else nn_current
        rom, rp, cp, ocv_bias, h, hca, rc = self.params(soc0, tb0, nn_i, speed_kmh, flow_lpm)
        mdot = c["kgps_per_lpm"] * flow_lpm
        ocv = self._ocv(soc0, tb0, current, ocv_bias)
        soc = min(max(float(soc0 + current * dt / (3600.0 * c["batt_cap"]) * 100.0), 0.0), 100.0)
        alpha = np.exp(-dt / max(rp * cp, 1e-6))
        up = min(max(float(alpha * up0 + current * rp * (1.0 - alpha)), -100.0), 100.0)
        ut = ocv + up + current * rom
        heat = abs(current * (ocv - ut))
        disheat = h * c["S"] * (tb0 - tamb) + (tb0 - tout0) / rc
        tb = min(max(float(tb0 + (heat - disheat) * dt / (c["mass"] * c["specific_heat"])), self.tb_bounds[0]), self.tb_bounds[1])
        tout = tout0 + (mdot * c["cp_coolant"] * (tin - tout0) + (tb0 - tout0) / rc
                        + 0.27 * hca * (tamb - tout0)) * dt / (c["Vc"] * c["rho_coolant"] * c["cp_coolant"])
        tout = min(max(float(tout), self.tout_bounds[0]), self.tout_bounds[1])
        self.x[:] = [soc / 100.0, tb, up, tout]
        self.last_params = (rom, rp, cp, ocv_bias, h, hca, rc)
        return {"Vt_V": float(ut), "SOC": soc / 100.0, "Tb_degC": tb, "Tout_degC": tout, "Up_V": up,
                "heat_W": float(heat), "params": self.last_params}

    # --- interface used by the RL environment (mdot in kg/s, flow L/min = mdot / RL density factor)
    def step(self, I_A, Tin_degC, mdot_kgps, speed_kmh=0.0, Tamb_degC=None, lpm_per_kgps=60.0 / 1.06):
        tamb = self.Tamb if Tamb_degC is None else float(Tamb_degC)
        return self.advance(float(I_A), float(Tin_degC), max(0.0, float(mdot_kgps)) * lpm_per_kgps, tamb,
                            float(speed_kmh))

    def peek_voltage(self, I_A=0.0, speed_kmh=0.0, flow_lpm=0.0):
        soc_frac, tb, up, _ = self.x
        rom, rp, cp, ocv_bias, *_ = self.params(soc_frac * 100.0, tb, float(I_A), speed_kmh, flow_lpm)
        return float(self._ocv(soc_frac * 100.0, tb, float(I_A), ocv_bias) + up + float(I_A) * rom)
