"""PENN-based thermal-drive RL environment (second-round version).

Manuscript sources: Methods "Vehicle energy optimization strategy based on a reinforcement
learning agent", eq. (9) reward, Supplementary Fig. 5 (observations/actions), Supplementary
Table 1 (gear ratios).

* Decision period ``control_dt`` (default 10 s); the physics still runs at 1 s. One ``step``
  repeats the same action for ``control_dt`` physical sub-steps and returns the summed reward
  (an episode of the 3600 s cycle is 360 steps). ``record_substeps=True`` puts the per-second
  records into ``info["substeps"]``.
* Actions (6, all in [-1, 1]): PTC power 0-5000 W, chiller water-side heat command
  -8000..+8000 W (positive heating, negative cooling), thermal-management mode 1-4, coolant flow
  0-12 L/min, front share of the total torque demand when driving (a[4]) and when braking (a[5]).
* Observations (22): speed error, speed, reference speed, SOC, battery temperature and its
  inlet/outlet coolant, front/rear motor temperature and inlet/outlet coolant, mode, flow,
  front/rear motor electric power and torque (mean over the decision period), heat-pump state
  (-1 cooling / 0 off / +1 heating), remaining fraction of its minimum on/off time, Tamb/50.
* Physical interlocks (``constraints="hard"``, no switch to disable them):
    - heat pump compressor: min. 120 s on / 180 s off, capacity range from the 4D tables;
    - minimum coolant flow ``flow_min_active_lpm`` = 4 L/min whenever the heat pump runs or the PTC is
      above 1 W (applied before the coolant network). Basis: on the real vehicle the pump sits at
      3.9 L/min about 77 % of the time (median flow while cooling/heating the battery: 3.9 L/min), and
      the battery PENN thermal resistance changes steeply between 2 and 5 L/min (0.31 K/W at 3 L/min,
      0.06 K/W at 4 L/min) with almost no training data around 3 L/min;
    - heat-pump/PTC module outlet temperature kept within 5-50 C: before the module step the
      temperature without heating is predicted from its energy balance and the heat pump heat and
      the PTC power are scaled down together so that the bound is not crossed
      (``info["hp_protection_scale"]``, ``info["flow_forced"]``).
  ``constraints="soft"`` (comparison experiment) removes these hard actions and instead charges
  ``lam`` x violation in the reward.
* ``flow_levels`` (default None = continuous 0-12 L/min): discrete pump steps in L/min, e.g. (0, 1, 4, 11).
  The decoded commanded flow is replaced by the nearest level (ties go to the lower level) before the
  minimum-flow interlock, so a level below ``flow_min_active_lpm`` is still raised to it while the heat
  pump or PTC is active. ``info["flow_cmd_Lmin"]`` is the commanded flow after this step (before the
  interlock), ``info["flow_Lmin"]`` the flow actually applied.
* Reward = -(temperature term + motor term + energy term + w_sw [mode changed] + w_start [heat pump
  started] + soft-constraint penalty). Default: one-sided temperature term (low: only below
  5 C, high: only above 35 C), net electric power energy term; ``temp_penalty="symmetric"`` and
  ``energy_penalty="positive"`` restore the first-round definitions. High temperature: motor
  temperature kept below 80 C (one-sided penalty).
* Round 4 options (defaults reproduce round 3 exactly):
    - ``temp_reference`` = none / expert / production / both: the temperature term becomes
      wT x max(0, g(Tb)^2 - g_ref(t)^2), where g is the one-sided deviation and g_ref(t) the deviation of the
      reference baseline(s) in the same episode (both: the smaller of the two, i.e. the baseline that is
      closer to the target at that second). The reference trajectory is generated after every reset by running
      the baseline(s) with control_dt = 1 in a copy of the environment (same initial condition, cycle and
      variant, baseline's own torque split); the RL action never influences it. The observation gets one more
      entry g_ref(t) / 10 (current second only).
    - ``torque_split`` = rl / optimal: ``optimal`` chooses, every 1 s sub-step, the front-axle torque share among
      ``split_levels`` equally spaced values in [0, 1] that minimises the summed electric power of both motors
      (efficiency function of the environment, including the rear-motor history features); only shares that
      deliver the whole demanded torque are eligible (else the one with the largest delivered torque); ties go to
      the smaller front share. All trial evaluations restore the state. The action then has 4 entries.
* Initial state: with probability ``soak_prob`` the episode starts "after parking" (all component
  temperatures = ambient +- 2 K), otherwise the first-round random draw.
* Heat pump: compressor capacity and electric power from the 4D simulation tables
  (heat_pump_map.py, inputs/cop); refrigerant temperature = module coolant -/+ 5 K.
* PENN sub-modules (default): motor efficiencies from the powertrain PENN, battery from the
  battery PENN (penn_models.py). ``physics_only=True`` replaces them with the efficiency-map
  prior and the earlier fixed-table battery model for comparison runs.
"""
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from heat_pump_map import CompressorMap
from penn_models import PENNBatteryPack, PowerPENN
from thermalvehicle import (BatteryPackModel, DiscreteDualMotorLongitudinalModel, HeatPumpPTC2L,
                            MotorCoolantTwoStateThermal, MotorMapSet, SpeedProfile, coolant_network_step,
                            load_eff_map_csv_A1_empty_Acol_torque_Brow_speed, load_speed_profile_time_v)

RL_DIR = Path(__file__).resolve().parent
INPUTS = RL_DIR / "inputs"
MODELS = RL_DIR / "models" / "penn"

P_PTC_MAX_W = 5000.0
# Cooling -8 kW as in the manuscript; heating widened from +1 kW to the heat pump's capacity
# (up to about 8 kW in the heating table; the condition-dependent capacity is applied on top).
Q_HP_MIN_W, Q_HP_MAX_W = -8000.0, 8000.0
FLOW_MAX_LPM = 12.0
RHO_COOLANT = 1060.0  # kg/m3, 50% ethylene glycol

# Hard physical interlocks (see module docstring). Fixed, recorded in run_config.json.
INTERLOCKS = dict(flow_min_active_lpm=4.0, ptc_on_W=1.0, module_T_min_degC=5.0, module_T_max_degC=50.0)
MDOT_MIN_KGPS = RHO_COOLANT * (INTERLOCKS["flow_min_active_lpm"] * 1e-3 / 60.0)

# Heat-pump compressor anti-short-cycle protection (hard limit inside the environment, as a
# real compressor controller does), plus a penalty per start: >= 2 min running (oil return)
# and >= 3 min off (pressure equalisation) before a restart, i.e. at most 12 starts per hour.
# A command below off_fraction x the minimum capacity counts as "off"; above that the heat
# pump runs at no less than its minimum capacity. Refrigerant temperature = coolant in the
# heat-pump module -/+ the approach temperatures (assumption until the simulation boundary
# conditions are available).
HEAT_PUMP_LIMITS = dict(min_on_s=120.0, min_off_s=180.0, w_start=0.8, off_fraction=0.5,
                        evap_approach_K=5.0, cond_approach_K=5.0)

# Values the manuscript states are used as stated; the others (ranges, w_e, w_sw) are the
# ones of the earlier training scripts (train.py / train_high.py / env2.py).
# temp_side: the side of the target that is penalised with the one-sided temperature term.
SCENARIOS = {
    "low": dict(ambient=(-15.0, 0.0), initial_temp=(-10.0, 5.0), soc0=(0.4, 0.9), Tbatt_tar=5.0,
                temp_side="below", motor_limit=None, wE=0.5, wsw=0.8,
                test=dict(Tamb_degC=-10.0, Tb0_degC=-10.0, Tc_b0_degC=-10.0, Tm0_degC=-10.0, Tc_m0_degC=-10.0,
                          Thp0_degC=-10.0, SOC0=0.70)),
    "high": dict(ambient=(35.0, 45.0), initial_temp=(35.0, 45.0), soc0=(0.4, 0.9), Tbatt_tar=35.0,
                 temp_side="above", motor_limit=80.0, wE=1.3, wsw=0.8,
                 test=dict(Tamb_degC=45.0, Tb0_degC=45.0, Tc_b0_degC=45.0, Tm0_degC=45.0, Tc_m0_degC=45.0,
                           Thp0_degC=45.0, SOC0=0.70)),
}

TEMP_KEYS = ("Tb0_degC", "Tc_b0_degC", "Tm0_degC", "Tc_m0_degC", "Thp0_degC")
VIOLATION_KEYS = ("viol_lock", "viol_cap", "viol_flow", "viol_temp")
TEMP_REFERENCES = ("none", "expert", "reference", "production", "both")
TORQUE_SPLITS = ("rl", "optimal")
FULL_ACTION_SPACE = gym.spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)  # what the rule baselines emit


def soaked_condition(Tamb, SOC0=0.70):
    """All component temperatures equal to the ambient temperature (the manuscript test style)."""
    return dict(Tamb_degC=float(Tamb), SOC0=float(SOC0), **{k: float(Tamb) for k in TEMP_KEYS})


def validation_conditions(scenario, n_soak=3, n_random=3, seed=2026):
    """Fixed validation initial conditions (never the test condition): ``n_soak`` parked-and-restarted
    (temperatures = ambient +- 2 K) followed by ``n_random`` first-round random draws."""
    cfg = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    conds = []
    for i in range(n_soak + n_random):
        Tamb = float(rng.uniform(*cfg["ambient"]))
        soak = i < n_soak
        temps = ({k: Tamb + float(rng.uniform(-2.0, 2.0)) for k in TEMP_KEYS} if soak
                 else {k: float(rng.uniform(*cfg["initial_temp"])) for k in TEMP_KEYS})
        conds.append(dict(Tamb_degC=Tamb, SOC0=float(rng.uniform(*cfg["soc0"])), **temps))
    return conds


def load_cycle(path):
    """Real driving segment (CSV with ts, COMM_VehicleSpd [km/h], TmRteOut_AmbTEstimd) -> (1 Hz profile, ambient)."""
    df = pd.read_csv(path)
    df = df.groupby("ts", as_index=False).mean(numeric_only=True).sort_values("ts")
    t = df["ts"].to_numpy(float) - float(df["ts"].iloc[0])
    v = np.nan_to_num(df["COMM_VehicleSpd"].to_numpy(float), nan=0.0)
    grid = np.arange(0.0, np.floor(t[-1]) + 1.0)
    return SpeedProfile(grid, np.interp(grid, t, v)), float(np.nanmedian(df["TmRteOut_AmbTEstimd"]))


def deviation(Tb, scenario):
    """One-sided battery-temperature deviation g(T): low max(0, 5 - T), high max(0, T - 35) (scalar or array)."""
    cfg = SCENARIOS[scenario]
    Tb = np.asarray(Tb, dtype=float)
    out = np.maximum(0.0, cfg["Tbatt_tar"] - Tb) if cfg["temp_side"] == "below" else np.maximum(0.0, Tb - cfg["Tbatt_tar"])
    return out if out.ndim else float(out)


class BaselineReference:
    """Battery-temperature deviation of the reference baseline(s) over one episode.

    ``series(init)`` runs the original expert and/or the production baseline (``which`` = expert / production /
    both) with control_dt = 1 and their own torque split in a copy of the environment (``factory()``: same
    scenario, cycle, physics-only / constraint variant, baseline settings of the evaluation) from the initial
    condition ``init`` (dict with Tamb_degC, SOC0 and all temperatures) and returns g_ref[0..N]: entry j is the
    deviation after j seconds (entry 0: the initial state). ``both`` takes the smaller deviation of the two at every
    second. Results of the last few initial conditions are cached (the validation conditions repeat).
    """

    CACHE = 16

    def __init__(self, factory, scenario, which):
        self.factory, self.scenario, self.which = factory, scenario, which
        self.env, self.policies, self._cache = None, {}, {}

    def _names(self):
        return ("expert", "reference") if self.which == "both" else (self.which,)

    def _setup(self):
        from experts import EXPERTS, REFERENCE_RULES  # lazy: experts imports this module
        self.env = self.factory()
        ref_cls = REFERENCE_RULES.get(self.scenario, EXPERTS[self.scenario])
        table = dict(expert=EXPERTS[self.scenario], reference=ref_cls, production=ref_cls)
        self.policies = {n: table[n](action_space=self.env.action_space) for n in self._names()}

    def temperature(self, name, init):
        """Battery temperature of baseline ``name`` after 0..N seconds (array of N + 1)."""
        if self.env is None:
            self._setup()
        env, policy = self.env, self.policies[name]
        obs, _ = env.reset(options=dict(init))
        if getattr(policy, "stateful", False):
            policy.reset()
        Tb = [float(env.batt.x[1])]
        while True:
            action, _ = policy.predict(np.asarray(obs, dtype=np.float32)[None, :], deterministic=True)
            obs, _, terminated, truncated, info = env.step(np.asarray(action).reshape(-1))
            if "substeps" in info:  # baseline acts every control_dt s: one temperature per second from the sub-steps
                Tb.extend(float(s["Tb_degC"]) for s in info["substeps"])
            else:
                Tb.append(float(info["Tb_degC"]))
            if terminated or truncated:
                return np.array(Tb)

    def series(self, init):
        key = tuple(sorted((k, float(v)) for k, v in init.items()))
        if key not in self._cache:
            g = np.min([deviation(self.temperature(n, init), self.scenario) for n in self._names()], axis=0)
            if len(self._cache) >= self.CACHE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = g
        return self._cache[key]


class ThermoDriveEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, profile, dyn, batt, th_f, th_r, hpptc, cop, scenario="low", dt=1.0, Tamb_degC=None,
                 power_penn=None, use_nn_efficiency=True, gamma_split=0.5, Kp_speed=800.0, hp_limits=None,
                 control_dt=10, record_substeps=False, soak_prob=0.5, temp_penalty="one_sided",
                 energy_penalty="net", constraints="hard", lam=10.0, wE_scale=1.0, flow_levels=None, wT=1.0,
                 temp_reference="none", torque_split="rl", split_levels=11, reference_factory=None,
                 ref_at_control_dt=False, split_efficiency=None):
        super().__init__()
        if split_efficiency not in (None, "table", "penn"):
            raise ValueError("split_efficiency must be None, table or penn")
        self.split_efficiency = split_efficiency  # None: the allocator uses the environment's efficiency
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {sorted(SCENARIOS)}")
        if temp_penalty not in ("one_sided", "symmetric"):
            raise ValueError("temp_penalty must be one_sided or symmetric")
        if energy_penalty not in ("net", "positive"):
            raise ValueError("energy_penalty must be net or positive")
        if constraints not in ("hard", "soft"):
            raise ValueError("constraints must be hard or soft")
        if temp_reference not in TEMP_REFERENCES:
            raise ValueError(f"temp_reference must be one of {TEMP_REFERENCES}")
        if torque_split not in TORQUE_SPLITS:
            raise ValueError(f"torque_split must be one of {TORQUE_SPLITS}")
        if temp_reference != "none" and temp_penalty != "one_sided":
            raise ValueError("temp_reference needs the one-sided temperature term")
        if temp_reference != "none" and reference_factory is None:
            raise ValueError("temp_reference needs a reference_factory (use make_env)")
        self.cfg = SCENARIOS[scenario]
        self.scenario = scenario
        self.profile, self.dyn, self.batt = profile, dyn, batt
        self.th_f, self.th_r, self.hpptc, self.cop = th_f, th_r, hpptc, cop
        self.power_penn = power_penn
        self.use_nn_efficiency = bool(use_nn_efficiency)
        self.dt = float(dt)
        self.n_sub = int(round(float(control_dt) / self.dt))
        if self.n_sub < 1 or abs(self.n_sub * self.dt - float(control_dt)) > 1e-9:
            raise ValueError("control_dt must be a positive multiple of the 1 s physical step")
        self.control_dt = self.n_sub * self.dt
        self.record_substeps = bool(record_substeps)
        self.soak_prob = float(soak_prob)
        self.temp_penalty, self.energy_penalty = temp_penalty, energy_penalty
        self.constraints, self.lam = constraints, float(lam)
        self.lam_vec = None  # per-constraint penalty coefficients (Lagrangian training, see set_lam); None = the scalar ``lam`` for all
        self.flow_levels = None
        if flow_levels is not None:
            levels = sorted({float(x) for x in flow_levels})
            if not levels or levels[0] < 0.0 or levels[-1] > FLOW_MAX_LPM:
                raise ValueError(f"flow_levels must be non-empty and within 0..{FLOW_MAX_LPM:g} L/min")
            self.flow_levels = np.array(levels)
        self.Tamb_fixed = None if Tamb_degC is None else float(Tamb_degC)
        self.Tamb = self.Tamb_fixed if self.Tamb_fixed is not None else 0.0
        self.gamma_split = float(gamma_split)  # mode 4: front/rear coolant split
        self.Kp_speed = float(Kp_speed)
        self.Tbatt_tar = float(self.cfg["Tbatt_tar"])
        self.motor_limit = self.cfg["motor_limit"]
        self.wE, self.wsw = float(self.cfg["wE"]) * float(wE_scale), float(self.cfg["wsw"])
        self.wT = float(wT)  # weight of the one-sided battery-temperature term only (default 1 = second round)
        self.hp = {k: float(v) for k, v in dict(HEAT_PUMP_LIMITS, **(hp_limits or {})).items()}
        self.T_mf_Nm = self.T_mr_Nm = self.Pelec_f_W = self.Pelec_r_W = 0.0
        self.temp_reference, self.torque_split = temp_reference, torque_split
        self.ref_at_control_dt = bool(ref_at_control_dt)  # reference baselines act at the agent's decision period (see make_env)
        self.alpha_levels = np.linspace(0.0, 1.0, int(split_levels))
        self._split_override = None  # test hook: (alpha_drive, alpha_brake) taken from the action instead of the search
        self.reference = BaselineReference(reference_factory, scenario, temp_reference) if temp_reference != "none" else None
        self.g_ref = np.zeros(1)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(6 if torque_split == "rl" else 4,), dtype=np.float32)
        self.obs_dim = 22 if temp_reference == "none" else 23
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self._building = True  # the reference trajectory is not generated for the reset inside the constructor
        self.reset()
        self._building = False

    @property
    def steps_per_episode(self):
        return int(np.ceil(self.profile.t_end / self.control_dt))

    @staticmethod
    def decode_action(a):
        z = (np.clip(np.asarray(a, dtype=float), -1.0, 1.0) + 1.0) / 2.0
        P_ptc = P_PTC_MAX_W * z[0]
        Q_hp = Q_HP_MIN_W + (Q_HP_MAX_W - Q_HP_MIN_W) * z[1]
        mode = int(1 + min(3, np.floor(4.0 * z[2])))
        Vdot_Lmin = FLOW_MAX_LPM * z[3]
        mdot = RHO_COOLANT * (Vdot_Lmin * 1e-3 / 60.0)
        if len(z) < 6:  # torque_split="optimal": no share entries
            return float(P_ptc), float(Q_hp), mode, float(mdot), None, None
        return float(P_ptc), float(Q_hp), mode, float(mdot), float(z[4]), float(z[5])

    def _snap_flow(self, mdot):
        """Nearest pump level (L/min, ties to the lower level) as a mass flow; identity without flow_levels."""
        if self.flow_levels is None:
            return mdot
        lpm = mdot / RHO_COOLANT * 60.0 * 1e3
        level = self.flow_levels[int(np.argmin(np.abs(self.flow_levels - lpm)))]
        return RHO_COOLANT * (float(level) * 1e-3 / 60.0)

    def _get_obs(self):
        v_ref = self.profile.v_ref(self.t)
        v = self.dyn.v * 3.6
        SOC, Tb, _, Tout_batt = self.batt.x  # [SOC (0-1), Tb, Up, Tout]
        mdot_max = RHO_COOLANT * (FLOW_MAX_LPM * 1e-3 / 60.0)
        obs = [
            (v_ref - v) / 30.0, v / 120.0, v_ref / 120.0, SOC,
            Tb / 50.0, self.Tin_batt / 50.0, Tout_batt / 50.0,
            self.Tm_f / 50.0, self.Tin_f / 50.0, self.Tout_f / 50.0,
            self.Tm_r / 50.0, self.Tin_r / 50.0, self.Tout_r / 50.0,
            (self.mode - 1) / 3.0, self.mdot / mdot_max,
            self.Pelec_f_W / 100_000.0, self.Pelec_r_W / 100_000.0,
            self.T_mf_Nm / 300.0, self.T_mr_Nm / 300.0,
            float(self.hp_state), self._hp_lock_remaining(), self.Tamb / 50.0,
        ]
        if self.temp_reference != "none":
            obs.append(float(self.g_ref[min(self.k, len(self.g_ref) - 1)]) / 10.0)
        return np.array(obs, dtype=np.float32)

    def _hp_lock_remaining(self):
        """Fraction of the current minimum on/off time still to run (0 = free to switch)."""
        limit = self.hp["min_on_s"] if self.hp_state != 0 else self.hp["min_off_s"]
        return max(0.0, limit - self.hp_timer) / limit if limit > 0 else 0.0

    def _hp_operating(self, direction):
        """Compressor map, refrigerant temperature and (min, max) capacity for +1 heat / -1 cool."""
        cmap = self.cop["heat" if direction > 0 else "cool"]
        t_ref = (self.hpptc.T + self.hp["cond_approach_K"] if direction > 0
                 else self.hpptc.T - self.hp["evap_approach_K"])
        return cmap, t_ref, cmap.limits(self.Tamb, t_ref)

    def _heat_pump(self, q_cmd):
        """Heat-pump operating point for this 1 s sub-step.

        Returns (signed water-side heat W, compressor power W, started, q_min W, q_max W,
        refrigerant temperature C, flags). ``constraints="hard"``: off command or reversal while
        running keeps the heat pump at minimum capacity until the minimum on time has passed; a
        start command while off is ignored until the minimum off time has passed, so heating <->
        cooling always passes through off; while running |Q| is clipped to the capacity range.
        ``constraints="soft"``: the command is executed as given and the violation of the lock
        and of the capacity range is returned in ``flags`` (as fractions of the limit).
        """
        flags = dict(lock_blocked=0, cap_clipped=0, viol_lock=0.0, viol_cap=0.0)
        want = int(np.sign(q_cmd))
        if want != 0 and abs(q_cmd) < self.hp["off_fraction"] * self._hp_operating(want)[2][0]:
            want = 0
        started = False
        if self.constraints == "hard":
            if self.hp_state == 0:
                if want != 0:
                    if self.hp_timer >= self.hp["min_off_s"]:
                        self.hp_state, self.hp_timer, started = want, 0.0, True
                    else:
                        flags["lock_blocked"] = 1
            elif want != self.hp_state:
                if self.hp_timer >= self.hp["min_on_s"]:
                    self.hp_state, self.hp_timer = 0, 0.0
                else:
                    q_cmd = 0.0  # locked on: minimum capacity in the running direction
                    flags["lock_blocked"] = 1
        else:
            if self.hp_state == 0:
                if want != 0:
                    flags["viol_lock"] = max(0.0, self.hp["min_off_s"] - self.hp_timer) / self.hp["min_off_s"]
                    self.hp_state, self.hp_timer, started = want, 0.0, True
            elif want != self.hp_state:
                shortfall = max(0.0, self.hp["min_on_s"] - self.hp_timer) / self.hp["min_on_s"]
                if want == 0:
                    flags["viol_lock"] = shortfall
                    self.hp_state, self.hp_timer = 0, 0.0
                else:  # reversal without an off period: also violates the minimum off time completely
                    flags["viol_lock"] = shortfall + 1.0
                    self.hp_state, self.hp_timer, started = want, 0.0, True
        self.hp_timer += self.dt
        if self.hp_state == 0:
            return 0.0, 0.0, started, np.nan, np.nan, np.nan, flags
        cmap, t_ref, (q_min, q_max) = self._hp_operating(self.hp_state)
        q_raw = abs(q_cmd) if np.sign(q_cmd) == self.hp_state else 0.0
        if self.constraints == "hard":
            q = float(min(max(q_raw, q_min), q_max))
            flags["cap_clipped"] = int(abs(q - q_raw) > 1e-9)
        else:
            q = float(q_raw)
            flags["viol_cap"] = (max(0.0, q_min - q) / q_min if q < q_min else max(0.0, q - q_max) / q_max)
        return self.hp_state * q, cmap.power(self.Tamb, t_ref, q), started, q_min, q_max, t_ref, flags

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng, options = self.np_random, options or {}
        if "Tamb_degC" in options:
            self.Tamb = float(options["Tamb_degC"])
        elif self.Tamb_fixed is not None:
            self.Tamb = self.Tamb_fixed
        else:
            self.Tamb = float(rng.uniform(*self.cfg["ambient"]))
        lo, hi = self.cfg["initial_temp"]
        soak = bool(options["soak"]) if "soak" in options else bool(rng.random() < self.soak_prob)
        if soak:  # parked and restarted: every component is at the ambient temperature
            draw = {k: float(options.get(k, self.Tamb + rng.uniform(-2.0, 2.0))) for k in TEMP_KEYS}
        else:
            draw = {k: float(options.get(k, rng.uniform(lo, hi))) for k in TEMP_KEYS}
        SOC0 = float(options.get("SOC0", rng.uniform(*self.cfg["soc0"])))
        self.raw_ep_return, self.raw_ep_len = 0.0, 0
        self.t, self.k, self.mode, self.mdot = 0.0, 0, 1, 0.0
        # Heat pump starts the episode off and free to start.
        self.hp_state, self.hp_timer = 0, self.hp["min_off_s"]
        self.dyn.reset(v0_kmh=self.profile.v_ref(0.0))
        self.batt.reset(SOC0=SOC0, Tb0_degC=draw["Tb0_degC"], Tc0_degC=draw["Tc_b0_degC"], Tamb_degC=self.Tamb)
        self.th_f.reset(Tm0_degC=draw["Tm0_degC"], Tc0_degC=draw["Tc_m0_degC"], Tamb_degC=self.Tamb)
        self.th_r.reset(Tm0_degC=draw["Tm0_degC"], Tc0_degC=draw["Tc_m0_degC"], Tamb_degC=self.Tamb)
        self.hpptc.reset(T0_degC=draw["Thp0_degC"], Tamb_degC=self.Tamb)
        if self.power_penn is not None:
            self.power_penn.reset()
        self.Tout_batt = float(self.batt.x[3])
        self.Tout_f, self.Tout_r = float(self.th_f.Tc), float(self.th_r.Tc)
        self.Tin_batt = float(self.hpptc.T)
        self.Tin_f = self.Tin_r = self.Tout_batt
        self.Tm_f, self.Tm_r = float(self.th_f.Tm), float(self.th_r.Tm)
        self.T_mf_Nm = self.T_mr_Nm = self.Pelec_f_W = self.Pelec_r_W = 0.0
        self.V_prev = self.batt.peek_voltage(0.0)
        self._eta = (np.nan,) * 4
        if self.reference is not None and not self._building:
            self.g_ref = self.reference.series(dict(Tamb_degC=self.Tamb, SOC0=SOC0, **draw))
        return self._get_obs(), {}

    def set_lam(self, lam_vec):
        """Per-constraint penalty coefficients {viol_lock, viol_cap, viol_flow, viol_temp: coefficient} (soft constraints only).
        Used by the Lagrangian training of the method comparison; the default (never called) keeps the scalar ``lam``."""
        self.lam_vec = None if lam_vec is None else {k: float(lam_vec[k]) for k in VIOLATION_KEYS}

    def get_state(self):
        """Snapshot of every dynamic quantity of the episode (vehicle speed, battery, motor and coolant temperatures, heat-pump
        module, heat-pump state and on/off timer, loop mode, flow, powertrain-PENN rear history, cumulative return, position in
        the reference trajectory and the trajectory itself, last-step means). ``set_state`` of the same or of another environment
        with the same options continues the episode exactly. Not included: the random generator (used only by ``reset``)."""
        pp, b = self.power_penn, self.batt
        return dict(
            t=self.t, k=self.k, mode=self.mode, mode_prev=getattr(self, "mode_prev", self.mode), mdot=self.mdot,
            hp_state=self.hp_state, hp_timer=self.hp_timer, Tamb=self.Tamb, Tout_batt=self.Tout_batt, Tout_f=self.Tout_f,
            Tout_r=self.Tout_r, Tin_batt=self.Tin_batt, Tin_f=self.Tin_f, Tin_r=self.Tin_r, Tm_f=self.Tm_f, Tm_r=self.Tm_r,
            T_mf_Nm=self.T_mf_Nm, T_mr_Nm=self.T_mr_Nm, Pelec_f_W=self.Pelec_f_W, Pelec_r_W=self.Pelec_r_W, V_prev=self.V_prev,
            eta=tuple(self._eta), raw_ep_return=self.raw_ep_return, raw_ep_len=self.raw_ep_len, v=self.dyn.v,
            batt_x=np.array(b.x, dtype=float), batt_Tamb=b.Tamb, batt_last_params=getattr(b, "last_params", None),
            th_f=(self.th_f.Tm, self.th_f.Tc, self.th_f.Tamb), th_r=(self.th_r.Tm, self.th_r.Tc, self.th_r.Tamb),
            hpptc=(self.hpptc.T, self.hpptc.Tamb),
            prev_rear=None if pp is None or pp.prev_rear is None else tuple(pp.prev_rear), g_ref=self.g_ref)

    def set_state(self, s):
        pp, b = self.power_penn, self.batt
        self.t, self.k, self.mode, self.mode_prev, self.mdot = s["t"], s["k"], s["mode"], s["mode_prev"], s["mdot"]
        self.hp_state, self.hp_timer, self.Tamb = s["hp_state"], s["hp_timer"], s["Tamb"]
        for name in ("Tout_batt", "Tout_f", "Tout_r", "Tin_batt", "Tin_f", "Tin_r", "Tm_f", "Tm_r", "T_mf_Nm", "T_mr_Nm",
                     "Pelec_f_W", "Pelec_r_W", "V_prev", "raw_ep_return", "raw_ep_len"):
            setattr(self, name, s[name])
        self._eta = tuple(s["eta"])
        self.dyn.v = s["v"]
        b.x[:] = s["batt_x"]
        b.Tamb, b.last_params = s["batt_Tamb"], s["batt_last_params"]
        self.th_f.Tm, self.th_f.Tc, self.th_f.Tamb = s["th_f"]
        self.th_r.Tm, self.th_r.Tc, self.th_r.Tamb = s["th_r"]
        self.hpptc.T, self.hpptc.Tamb = s["hpptc"]
        if pp is not None:
            pp.prev_rear = None if s["prev_rear"] is None else tuple(s["prev_rear"])
        self.g_ref = s["g_ref"]

    def _eta_fn(self):
        """Efficiencies of the powertrain PENN (or its map prior) for the current state."""
        if self.power_penn is None:
            return None
        v_kmh, soc_pct = self.dyn.v * 3.6, float(self.batt.x[0]) * 100.0

        def eta_fn(T_mf, n_mf, T_mr, n_mr):
            front = (n_mf, T_mf, self.Tm_f, self.Tout_f)
            rear = (n_mr, T_mr, self.Tm_r, self.Tout_r)
            eta_f, eta_r, base_f, base_r = self.power_penn.efficiencies(v_kmh, soc_pct, front, rear)
            self._eta = (eta_f, eta_r, base_f, base_r)
            return (eta_f, eta_r) if self.use_nn_efficiency else (base_f, base_r)
        return eta_fn

    def step(self, action):
        P_ptc, Q_hp_cmd, mode, mdot_cmd, alpha_drive, alpha_brake = self.decode_action(action)
        if alpha_drive is None and self.torque_split == "rl":
            raise ValueError("torque_split='rl' needs the 6-entry action")
        mdot_cmd = self._snap_flow(mdot_cmd)
        total, mean_keys = 0.0, ("Pelec_f_W", "Pelec_r_W", "T_mf_Nm", "T_mr_Nm")
        means, sums, subs, terminated, n_done = dict.fromkeys(mean_keys, 0.0), {}, [], False, 0
        for _ in range(self.n_sub):
            reward, info = self._substep(P_ptc, Q_hp_cmd, mode, mdot_cmd, alpha_drive, alpha_brake)
            total += reward
            n_done += 1
            for k in mean_keys:
                means[k] += info[k]
            for k in ("hp_started", "flow_forced", "lock_blocked", "cap_clipped", "pen_T", "pen_M", "pen_E",
                      "pen_sw", "pen_hp", "pen_con", "task_reward") + VIOLATION_KEYS:
                sums[k] = sums.get(k, 0.0) + info[k]
            sums["hp_protected"] = sums.get("hp_protected", 0.0) + float(info["hp_protection_scale"] < 1.0 - 1e-9)
            if self.record_substeps:
                subs.append({k: v for k, v in info.items() if np.isscalar(v)})
            terminated = self.t >= self.profile.t_end
            if terminated:
                break
        self.Pelec_f_W, self.Pelec_r_W = means["Pelec_f_W"] / n_done, means["Pelec_r_W"] / n_done
        self.T_mf_Nm, self.T_mr_Nm = means["T_mf_Nm"] / n_done, means["T_mr_Nm"] / n_done
        info.update(sums)
        info["raw_reward"] = float(total)
        info["n_substeps"] = n_done
        if self.record_substeps:
            info["substeps"] = subs
        if terminated:
            info["raw_ep_return"], info["raw_ep_len"] = float(self.raw_ep_return), int(self.raw_ep_len)
        return self._get_obs(), float(total), terminated, False, info

    def _optimal_alpha(self, v_ref, given_drive=None, given_brake=None):
        """Front torque share of this sub-step for torque_split="optimal" (see module docstring). All ``split_levels``
        trials are evaluated in one batch from the current state; nothing is modified (vehicle speed, the rear-motor history
        of the powertrain PENN and the cached efficiencies stay as they are)."""
        pp = self.power_penn
        if pp is None:
            P_tot, cmd, act = self.dyn.trial_powers(v_ref, self.alpha_levels, self.Kp_speed,
                                                    lambda T_mf, n_mf, T_mr, n_mr: (self.dyn.front.eta_many(T_mf, n_mf),
                                                                                    self.dyn.rear.eta_many(T_mr, n_mr)))
        else:
            v_kmh, soc_pct = self.dyn.v * 3.6, float(self.batt.x[0]) * 100.0

            def eta_many(T_mf, n_mf, T_mr, n_mr):
                eta_f, eta_r, base_f, base_r = pp.efficiencies_many(v_kmh, soc_pct, n_mf, T_mf, self.Tm_f, self.Tout_f,
                                                                    n_mr, T_mr, self.Tm_r, self.Tout_r)
                use_nn = self.use_nn_efficiency if self.split_efficiency is None else self.split_efficiency == "penn"
                return (eta_f, eta_r) if use_nn else (base_f, base_r)
            P_tot, cmd, act = self.dyn.trial_powers(v_ref, self.alpha_levels, self.Kp_speed, eta_many)
        if self._split_override is not None:
            return given_brake if cmd < 0.0 else given_drive
        full = np.flatnonzero(np.abs(act - cmd) <= 1e-6)
        if full.size:
            pmin = P_tot[full].min()
            return float(self.alpha_levels[full[np.argmax(P_tot[full] <= pmin + 1e-9)]])
        tmax = np.abs(act).max()
        return float(self.alpha_levels[np.argmax(np.abs(act) >= tmax - 1e-9)])

    def _substep(self, P_ptc_cmd, Q_hp_cmd, mode, mdot_cmd, alpha_drive, alpha_brake):
        """One 1 s physical step with the (held) action. Returns (reward, info)."""
        hard = self.constraints == "hard"
        Q_hp, P_hp, hp_started, Q_hp_min, Q_hp_max, T_refrigerant, flags = self._heat_pump(Q_hp_cmd)
        P_ptc = P_ptc_cmd
        v_ref = self.profile.v_ref(self.t)

        # minimum coolant flow whenever the heat pump runs or the PTC is on (before the coolant network)
        active = self.hp_state != 0 or P_ptc > INTERLOCKS["ptc_on_W"]
        short = active and mdot_cmd < MDOT_MIN_KGPS
        mdot = MDOT_MIN_KGPS if (hard and short) else mdot_cmd
        flow_forced = int(hard and short)
        viol_flow = (MDOT_MIN_KGPS - mdot_cmd) / MDOT_MIN_KGPS if (not hard and short) else 0.0
        self.mode_prev, self.mode, self.mdot = self.mode, mode, mdot

        # 1) longitudinal dynamics + motors (PENN efficiencies)
        if self.torque_split == "optimal":
            alpha_drive = alpha_brake = self._optimal_alpha(v_ref, alpha_drive, alpha_brake)
        out_dyn = self.dyn.step_with_speed_ref(v_ref_kmh=v_ref, alpha_f=alpha_drive, alpha_f_brake=alpha_brake,
                                               Kp=self.Kp_speed, eta_fn=self._eta_fn())
        Pelec_mot = out_dyn["Pelec_f_W"] + out_dyn["Pelec_r_W"]

        # 2) coolant routing for the selected mode
        route = coolant_network_step(mode=self.mode, mdot_total_kgps=self.mdot, gamma_split=self.gamma_split,
                                     Tout_batt_degC=self.Tout_batt, Tout_f_degC=self.Tout_f,
                                     Tout_r_degC=self.Tout_r)
        self.Tin_f, self.Tin_r = float(route["Tin_f_degC"]), float(route["Tin_r_degC"])
        T_return, mdot_batt = float(route["T_return_degC"]), float(route["mdot_batt_kgps"])

        # 3) module temperature protection: predict the module temperature without heating from its
        #    energy balance, then scale heat-pump heat and PTC power so that 5-50 C is not crossed.
        T_free = self.hpptc.free_response(T_return, mdot_batt, self.Tamb)
        H, gain = Q_hp + P_ptc, self.hpptc.heat_gain_K_per_W
        T_pred = T_free + H * gain
        T_lo, T_hi = INTERLOCKS["module_T_min_degC"], INTERLOCKS["module_T_max_degC"]
        scale, viol_temp = 1.0, 0.0
        if H > 0.0 and T_pred > T_hi:
            scale, viol_temp = max(0.0, (T_hi - T_free) / (H * gain)), (T_pred - T_hi) / 10.0
        elif H < 0.0 and T_pred < T_lo:
            scale, viol_temp = max(0.0, (T_free - T_lo) / (-H * gain)), (T_lo - T_pred) / 10.0
        if hard:
            viol_temp = 0.0
            if scale < 1.0:
                Q_hp, P_ptc = Q_hp * scale, P_ptc * scale
                if self.hp_state != 0:
                    P_hp = self.cop["heat" if self.hp_state > 0 else "cool"].power(self.Tamb, T_refrigerant, abs(Q_hp))
        else:
            scale = 1.0

        # 4) return water -> chiller/heat pump + PTC -> battery inlet
        hp = self.hpptc.step(T_return_degC=T_return, mdot_kgps=mdot_batt, Tamb_degC=self.Tamb, Q_hp_cmd_W=Q_hp,
                             P_ptc_elec_W=P_ptc, cop_itp=None, P_hp_elec_W=P_hp)
        self.Tin_batt = float(hp["T_batt_in_degC"])
        Pelec_aux = float(hp["P_hp_elec_W"] + hp["P_ptc_elec_W"])

        # 5) battery (PENN): charge-positive current from the total electric power
        Pelec_total = Pelec_mot + Pelec_aux
        I_batt = -Pelec_total / max(1e-3, self.V_prev)
        y_batt = self.batt.step(I_A=I_batt, Tin_degC=self.Tin_batt, mdot_kgps=mdot_batt,
                                speed_kmh=out_dyn["v_kmh"], Tamb_degC=self.Tamb)
        self.Tout_batt, self.V_prev = float(y_batt["Tout_degC"]), float(y_batt["Vt_V"])
        SOC, Tbatt = float(y_batt["SOC"]), float(y_batt["Tb_degC"])

        # 6) motor thermal states
        y_f = self.th_f.step(out_dyn["Ploss_f_W"], float(route["mdot_f_kgps"]), self.Tin_f, self.Tamb)
        y_r = self.th_r.step(out_dyn["Ploss_r_W"], float(route["mdot_r_kgps"]), self.Tin_r, self.Tamb)
        self.Tm_f, self.Tout_f = float(y_f["Tm_degC"]), float(y_f["Tout_degC"])
        self.Tm_r, self.Tout_r = float(y_r["Tm_degC"]), float(y_r["Tout_degC"])

        # 7) reward, manuscript eq. (9) with the second-round options
        if self.temp_penalty == "symmetric":
            pen_T = (Tbatt - self.Tbatt_tar) ** 2
        elif self.cfg["temp_side"] == "below":
            pen_T = max(0.0, self.Tbatt_tar - Tbatt) ** 2
        else:
            pen_T = max(0.0, Tbatt - self.Tbatt_tar) ** 2
        if self.temp_reference == "none":
            pen_T = self.wT * pen_T
        else:  # only the part of the squared deviation that exceeds the reference baseline's deviation is charged
            g_own, g_ref = float(deviation(Tbatt, self.scenario)), float(self.g_ref[self.k + 1])
            pen_T = self.wT * max(0.0, g_own * g_own - g_ref * g_ref)
        pen_M = 0.0 if self.motor_limit is None else (
            max(0.0, self.Tm_f - self.motor_limit) ** 2 + max(0.0, self.Tm_r - self.motor_limit) ** 2)
        pen_E = self.wE * (Pelec_total if self.energy_penalty == "net" else max(Pelec_total, 0.0)) / 1000.0
        pen_sw = self.wsw * (1.0 if self.mode != self.mode_prev else 0.0)
        pen_hp = self.hp["w_start"] * (1.0 if hp_started else 0.0)
        viol = dict(viol_lock=flags["viol_lock"], viol_cap=flags["viol_cap"], viol_flow=viol_flow,
                    viol_temp=viol_temp)
        if hard:
            pen_con = 0.0
        elif self.lam_vec is None:
            pen_con = self.lam * sum(viol.values())
        else:
            pen_con = float(sum(self.lam_vec[k] * v for k, v in viol.items()))
        # (``viol`` is ordered like VIOLATION_KEYS)
        reward = -(pen_T + pen_M + pen_E + pen_sw + pen_hp + pen_con)
        self.raw_ep_return += float(reward)
        self.raw_ep_len += 1

        self.k += 1
        self.t += self.dt
        eta_f, eta_r, eta_f_map, eta_r_map = self._eta
        info = {
            "t_s": self.t, "v_ref_kmh": v_ref, "v_kmh": out_dyn["v_kmh"],
            "T_mf_Nm": out_dyn["T_mf_Nm"], "T_mr_Nm": out_dyn["T_mr_Nm"],
            "Tw_total_cmd_Nm": out_dyn["Tw_total_cmd_Nm"], "Tw_total_act_Nm": out_dyn["Tw_total_act_Nm"],
            "Tw_f_Nm": out_dyn["T_mf_Nm"] * self.dyn.i_f, "Tw_r_Nm": out_dyn["T_mr_Nm"] * self.dyn.i_r,
            "n_mf_rpm": out_dyn["n_mf_rpm"], "n_mr_rpm": out_dyn["n_mr_rpm"],
            "Pelec_f_W": out_dyn["Pelec_f_W"], "Pelec_r_W": out_dyn["Pelec_r_W"], "alpha_f": out_dyn["alpha_f_used"],
            "eta_f": out_dyn["eta_f"], "eta_r": out_dyn["eta_r"], "eta_f_map": eta_f_map, "eta_r_map": eta_r_map,
            "P_hp_elec_W": hp["P_hp_elec_W"], "P_ptc_elec_W": hp["P_ptc_elec_W"], "P_ptc": P_ptc_cmd, "Q_hp": Q_hp,
            "Q_hp_cmd": Q_hp_cmd, "hp_state": self.hp_state, "hp_started": int(hp_started), "COP": hp["COP"],
            "Q_hp_min": Q_hp_min, "Q_hp_max": Q_hp_max, "T_refrigerant": T_refrigerant,
            "Pelec_total_W": Pelec_total, "Pelec_mot_W": Pelec_mot, "Pelec_aux_W": Pelec_aux,
            "SOC": SOC, "I_batt_A": I_batt, "V_batt_V": self.V_prev, "Tb_degC": Tbatt,
            "Tin_batt": self.Tin_batt, "Tout_batt": self.Tout_batt,
            "Tin_f_degC": self.Tin_f, "Tout_f_degC": self.Tout_f, "Tm_f_degC": self.Tm_f,
            "Tin_r_degC": self.Tin_r, "Tout_r_degC": self.Tout_r, "Tm_r_degC": self.Tm_r,
            "mode": self.mode, "mdot": self.mdot, "flow_Lmin": self.mdot / RHO_COOLANT * 60.0 * 1e3,
            "flow_cmd_Lmin": mdot_cmd / RHO_COOLANT * 60.0 * 1e3,
            "ambient": self.Tamb,
            "flow_forced": flow_forced, "hp_protection_scale": float(scale), "lock_blocked": flags["lock_blocked"],
            "cap_clipped": flags["cap_clipped"], "pen_con": pen_con, **viol,
            "pen_T": pen_T, "pen_M": pen_M, "pen_E": pen_E, "pen_sw": pen_sw, "pen_hp": pen_hp,
            "raw_reward": float(reward), "task_reward": float(reward + pen_con),
        }
        if self.temp_reference != "none":
            info["g_ref"] = float(self.g_ref[self.k])  # deviation of the reference after this second (k already advanced)
        return float(reward), info


def make_env(scenario="low", dt=1.0, Tamb_degC=None, physics_only=False, hp_limits=None, cycle=None, **env_kwargs):
    """Build the environment from RL/inputs and RL/models (paths independent of the cwd).

    ``env_kwargs`` are the ThermoDriveEnv options (control_dt, soak_prob, temp_penalty,
    energy_penalty, constraints, lam, wE_scale, record_substeps); ``cycle`` is the path of a real
    driving segment that replaces the CLTC+WLTC speed profile.
    """
    if cycle is None:
        t_prof, v_prof = load_speed_profile_time_v(INPUTS / "CLTC_WLTC.csv", t_col=0, v_col=1, has_header=True)
        profile = SpeedProfile(t_prof, v_prof)
    else:
        profile, _ = load_cycle(cycle)
    maps = {name: load_eff_map_csv_A1_empty_Acol_torque_Brow_speed(INPUTS / "motor_maps" / f"{name}.csv",
                                                                     fill_eta=0.7)
            for name in ("Fmotor_Drveff", "Fmotor_Brkeff", "Rmotor_Drveff", "Rmotor_Brkeff")}
    dyn = DiscreteDualMotorLongitudinalModel(
        dt=dt, m=2483.0, Rw=0.31, Crr=0.012, rho=1.225, A=2.2, Cd=0.29, theta=0.0, delta=0.05,
        i_f=9.913, i_r=11.146,  # Supplementary Table 1
        front_maps=MotorMapSet(maps["Fmotor_Drveff"], maps["Fmotor_Brkeff"]),
        rear_maps=MotorMapSet(maps["Rmotor_Drveff"], maps["Rmotor_Brkeff"]),
        v0_kmh=profile.v_ref(0.0))
    power_penn = PowerPENN(MODELS / "power_penn.npz", INPUTS / "motor_maps")
    batt = BatteryPackModel(dt=dt) if physics_only else PENNBatteryPack(MODELS / "battery_penn.npz", dt=dt)
    cop = {mode: CompressorMap(INPUTS / "cop" / "compressor_map.npz", mode) for mode in ("heat", "cool")}
    factory = None
    if env_kwargs.get("temp_reference", "none") != "none":
        # reference copy: same variant, decision every second, no reference of its own, baselines' own torque split
        ref_kw = {k: v for k, v in env_kwargs.items()
                  if k not in ("temp_reference", "torque_split", "split_levels", "flow_levels", "control_dt", "wT",
                                                           "record_substeps", "ref_at_control_dt")}
        # default: the baselines act every second (as in their evaluation); ref_at_control_dt: once per decision period of the
        # agent (action computed at the start of the period from the observation, held for control_dt seconds)
        ref_dt = int(env_kwargs.get("control_dt", 10)) if env_kwargs.get("ref_at_control_dt", False) else 1
        ref_kw.update(scenario=scenario, dt=dt, Tamb_degC=Tamb_degC, physics_only=physics_only, hp_limits=hp_limits,
                      cycle=cycle, control_dt=ref_dt, record_substeps=ref_dt > 1)
        factory = lambda: make_env(**ref_kw)  # noqa: E731
    return ThermoDriveEnv(profile=profile, dyn=dyn, batt=batt, th_f=MotorCoolantTwoStateThermal(dt=dt),
                          th_r=MotorCoolantTwoStateThermal(dt=dt), hpptc=HeatPumpPTC2L(dt=dt), cop=cop,
                          scenario=scenario, dt=dt, Tamb_degC=Tamb_degC, power_penn=power_penn,
                          use_nn_efficiency=not physics_only, hp_limits=hp_limits, reference_factory=factory,
                          **env_kwargs)


class FixedConditionEnv(gym.Wrapper):
    """Cycles through fixed initial conditions on every reset (the validation set)."""

    def __init__(self, env, conditions):
        super().__init__(env)
        self.conditions, self.i = list(conditions), 0

    def reset(self, *, seed=None, options=None):
        options = self.conditions[self.i % len(self.conditions)]
        self.i += 1
        return self.env.reset(seed=seed, options=options)


def make_env_fn(rank, seed, env_kwargs, validation=False):
    """Factory for (Subproc)VecEnv workers; defined at module level so it can be pickled.

    ``env_kwargs`` are the make_env arguments (scenario, physics_only, hp_limits, control_dt, ...).
    ``validation=True`` returns the single evaluation env that cycles over the 6 fixed conditions.
    """
    def _init():
        from stable_baselines3.common.monitor import Monitor
        env = make_env(**env_kwargs)
        if validation:
            env = FixedConditionEnv(env, validation_conditions(env_kwargs["scenario"]))
        env = Monitor(env)
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init
