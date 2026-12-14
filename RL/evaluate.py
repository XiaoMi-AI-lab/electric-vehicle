"""Evaluate trained agents, the rule-based expert and simple baselines on the test condition.

Test condition per scenario (env.SCENARIOS[...]["test"]): low = ambient -10 C, all system
temperatures -10 C, SOC 0.70; high = 45 C / 45 C / SOC 0.70; one CLTC+WLTC cycle (3600 s).
The RL agent is evaluated with the decision period it was trained with (read from run_config.json,
including the other env_kwargs); the expert and the baselines always use control_dt=1 (the first-round
behaviour). All returns are sums of the per-second rewards, so they are comparable across control_dt.

Examples (from RL/):
    python evaluate.py --scenario low --run-dir models/ddpg_low_s40 --expert --baselines
    python evaluate.py --scenario low --run-dir models/ddpg_low_s40 models/ddpg_low_s41 models/ddpg_low_s42 \
        --expert --baselines --output outputs/eval_low                               # mean +- std over seeds
    python evaluate.py --scenario high --run-dir models/ddpg_high_s40 --ambient 40   # other ambient temperature
    python evaluate.py --scenario low --run-dir models/ddpg_low_s40 --cycle ../Battery/data/test --expert
Writes <output>/{rl,expert,baseline_*}_timeseries.csv (1 s data) and summary.json (energies in kWh).

Energy saving is reported only when the RL temperature error is not more than 0.5 K above the
expert's AND its return is not lower than the expert's; otherwise only the differences are listed.
Temperature error = RMS of the one-sided battery-temperature violation (the quantity the reward
penalises: below 5 C at low temperature, above 35 C at high temperature).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from algos import load_model, model_files
from env import (FLOW_MAX_LPM, FULL_ACTION_SPACE, P_PTC_MAX_W, Q_HP_MAX_W, Q_HP_MIN_W, SCENARIOS, BaselineReference, deviation,
                 load_cycle, make_env, soaked_condition)

TEMP_ERROR_MARGIN_K = 0.5
# time-share bins of the coolant flow in L/min: exactly 0, (0, 2], (2, 5], (5, 10], (10, 12]
FLOW_BINS = (("0", -1.0, 0.0), ("0_2", 0.0, 2.0), ("2_5", 2.0, 5.0), ("5_10", 5.0, 10.0), ("10_12", 10.0, 12.0))


def flow_distribution(flow_lpm, prefix):
    """Share of time (0-1) in each flow bin (lo, hi]; the first bin is exactly 0. Keys ``{prefix}_{bin}``
    (flat, so mean_std averages them)."""
    f = np.round(np.asarray(flow_lpm, dtype=float), 6)
    return {f"{prefix}_{name}": float(np.mean((f > lo) & (f <= hi))) for name, lo, hi in FLOW_BINS}


def rollout(policy, env, init, normalize=None):
    """One episode on a single env (``env`` may be a DummyVecEnv or a plain env). Returns the 1 s data
    (sub-steps of every decision step are flattened)."""
    e = env.envs[0] if hasattr(env, "envs") else env
    obs, _ = e.reset(options=init)
    if getattr(policy, "stateful", False):
        policy.reset()  # rule baselines with an internal level: back to "off" at every episode start
    rows = []
    while True:
        o = normalize.normalize_obs(obs[None, :]) if normalize is not None else obs[None, :]
        action, _ = policy.predict(o.astype(np.float32), deterministic=True)
        obs, reward, terminated, truncated, info = e.step(np.asarray(action).reshape(-1))
        if "substeps" in info:
            rows.extend(info["substeps"])
        else:
            rows.append({k: v for k, v in info.items() if np.isscalar(v)})
        if terminated or truncated:
            return pd.DataFrame(rows)


def run_lengths(states, value):
    """Durations (steps) of consecutive runs where ``states == value``, excluding cut-off ends."""
    runs, count = [], 0
    for i, s in enumerate(states):
        if s == value:
            count += 1
        elif count:
            runs.append((count, i - count == 0))
            count = 0
    return [n for n, at_start in runs if not at_start]


def temperature_error(Tb, target, side):
    """RMS of the one-sided battery-temperature violation (K)."""
    viol = np.maximum(0.0, target - Tb) if side == "below" else np.maximum(0.0, Tb - target)
    return float(np.sqrt(np.mean(viol ** 2)))


REF_EXCESS_K = 0.1


def reference_metrics(Tb, g_ref, target, side):
    """Seconds with the battery deviation more than 0.1 K above the reference's and the RMS of max(0, g - g_ref).
    ``g_ref`` has N + 1 entries (entry j = after j seconds); entry j + 1 belongs to the j-th row of the episode."""
    g = np.maximum(0.0, target - Tb) if side == "below" else np.maximum(0.0, Tb - target)
    ex = g - np.asarray(g_ref)[1:len(g) + 1]
    return {"seconds_over_ref_0p1K": int((ex > REF_EXCESS_K).sum()),
            "rms_excess_over_ref_K": float(np.sqrt(np.mean(np.maximum(0.0, ex) ** 2)))}


def torque_share_metrics(df):
    """Front-axle torque share while driving (total torque command > 0) and braking (< 0): time average of the share
    and torque-weighted share sum|front| / sum(|front| + |rear|) (wheel torques after the motor limits)."""
    if "Tw_total_cmd_Nm" not in df:
        return {}
    cmd, alpha = df["Tw_total_cmd_Nm"].to_numpy(), df["alpha_f"].to_numpy()
    wf, wr = np.abs(df["Tw_f_Nm"].to_numpy()), np.abs(df["Tw_r_Nm"].to_numpy())
    out = {}
    for name, m in (("drive", cmd > 0), ("brake", cmd < 0)):
        tot = float((wf[m] + wr[m]).sum())
        out[f"front_share_{name}_mean"] = float(alpha[m].mean()) if m.any() else None
        out[f"front_share_{name}_torque_weighted"] = float(wf[m].sum() / tot) if tot > 0 else None
        out[f"{name}_time_fraction"] = float(m.mean())
    return out


def summarize(df, target, motor_limit, side="below", g_ref=None):
    dt_h = 1.0 / 3600.0
    kwh = lambda col: float(df[col].sum() * dt_h / 1000.0)  # noqa: E731
    hp_on = (df["hp_state"] != 0).to_numpy().astype(int)
    on_runs, off_runs = run_lengths(hp_on, 1), run_lengths(hp_on, 0)
    ret = df["task_reward"] if "task_reward" in df else df["raw_reward"]
    out = {
        "total_net_kWh": kwh("Pelec_total_W"),
        "total_consumed_kWh": float(df["Pelec_total_W"].clip(lower=0).sum() * dt_h / 1000.0),
        "motors_net_kWh": kwh("Pelec_mot_W"), "heat_pump_kWh": kwh("P_hp_elec_W"), "ptc_kWh": kwh("P_ptc_elec_W"),
        "final_battery_temp_C": float(df["Tb_degC"].iloc[-1]),
        "battery_mean_C": float(df["Tb_degC"].mean()), "battery_max_C": float(df["Tb_degC"].max()),
        "battery_min_C": float(df["Tb_degC"].min()),
        "battery_temp_error_C": temperature_error(df["Tb_degC"].to_numpy(), target, side),
        "battery_temp_rms_error_C": float(np.sqrt(np.mean((df["Tb_degC"] - target) ** 2))),
        "max_motor_temp_C": float(df[["Tm_f_degC", "Tm_r_degC"]].to_numpy().max()),
        "final_SOC": float(df["SOC"].iloc[-1]), "mode_switches": int((df["mode"].diff().fillna(0) != 0).sum()),
        "heat_pump_starts": int(df["hp_started"].sum()),
        "heat_pump_shortest_on_s": min(on_runs) if on_runs else None,
        "heat_pump_shortest_off_s": min(off_runs) if off_runs else None,
        # seconds in which the applied heat differs from the command (on/off lock or capacity limits)
        "heat_pump_seconds_command_adjusted": int((np.abs(df["Q_hp_cmd"] - df["Q_hp"]) > 1e-6).sum()),
        "heat_pump_mean_COP_when_on": (float(df.loc[df["hp_state"] != 0, "Q_hp"].abs().sum()
                                             / df.loc[df["hp_state"] != 0, "P_hp_elec_W"].sum())
                                       if (df["hp_state"] != 0).any() else None),
        # round 4 perturbation indicators: seconds in which the heat-pump command was rewritten by the on/off lock or by the capacity
        # range (hard environment; 0 in the soft one) and the time share of every coolant-loop mode
        "hp_rewritten_s": int(((df["lock_blocked"] > 0) | (df["cap_clipped"] > 0)).sum()),
        "hp_lock_s": int((df["lock_blocked"] > 0).sum()), "hp_cap_s": int((df["cap_clipped"] > 0).sum()),
        **{f"mode{m}_share": float((df["mode"] == m).mean()) for m in (1, 2, 3, 4)},
        "flow_forced_s": int(df["flow_forced"].sum()),
        "protection_s": int((df["hp_protection_scale"] < 1.0 - 1e-9).sum()),
        "module_temp_max_C": float(df["Tin_batt"].max()), "module_temp_min_C": float(df["Tin_batt"].min()),
        "constraint_violation": float(df[["viol_lock", "viol_cap", "viol_flow", "viol_temp"]].to_numpy().sum()),
        "speed_rmse_kmh": float(np.sqrt(np.mean((df["v_kmh"] - df["v_ref_kmh"]) ** 2))),
        "raw_return": float(ret.sum()), "trained_return": float(df["raw_reward"].sum()), "steps": int(len(df)),
    }
    if motor_limit is not None:
        out["seconds_motor_above_limit"] = int((df[["Tm_f_degC", "Tm_r_degC"]].max(axis=1) > motor_limit).sum())
    out.update(torque_share_metrics(df))
    if g_ref is not None:
        out.update(reference_metrics(df["Tb_degC"].to_numpy(), g_ref, target, side))
    # flow actually applied (after the minimum-flow interlock) and flow commanded by the policy (after level snapping)
    out.update(flow_distribution(df["flow_Lmin"], "flow_share"))
    if "flow_cmd_Lmin" in df:
        out.update(flow_distribution(df["flow_cmd_Lmin"], "flow_cmd_share"))
    return out


def gate(rl, ref, scenario):
    """Round-3 comparability gate against a reference (production baseline or expert): temperature error not more
    than 0.5 K above the reference; high temperature also battery maximum not more than 0.5 K above the reference
    and motor maximum <= 80 C. Returns (ok, reasons)."""
    why = []
    if rl["battery_temp_error_C"] > ref["battery_temp_error_C"] + TEMP_ERROR_MARGIN_K:
        why.append("temperature error")
    if scenario == "high":
        if rl["battery_max_C"] > ref["battery_max_C"] + TEMP_ERROR_MARGIN_K:
            why.append("battery maximum")
        if rl["max_motor_temp_C"] > SCENARIOS["high"]["motor_limit"]:
            why.append("motor above limit")
    return not why, why


def compare(rl, ref, scenario=None):
    """Differences RL - reference. Without ``scenario``: the energy saving is given only if temperature and return
    are not worse (round-2 rule). With ``scenario``: the round-3 gate (see ``gate``); the return is reported only."""
    d = {"energy_kWh": rl["total_net_kWh"] - ref["total_net_kWh"],
         "final_battery_temp_C": rl["final_battery_temp_C"] - ref["final_battery_temp_C"],
         "battery_temp_error_C": rl["battery_temp_error_C"] - ref["battery_temp_error_C"],
         "return": rl["raw_return"] - ref["raw_return"]}
    ok = d["battery_temp_error_C"] <= TEMP_ERROR_MARGIN_K and d["return"] >= 0.0
    if scenario is not None:
        ok, why = gate(rl, ref, scenario)
        d["comparable"], d["not_comparable_because"] = bool(ok), why
        d["battery_max_C"] = rl["battery_max_C"] - ref["battery_max_C"]
    d["temperature_and_return_not_worse"] = bool(ok)
    d["energy_saving_pct"] = (100.0 * (ref["total_net_kWh"] - rl["total_net_kWh"]) / ref["total_net_kWh"]
                              if ok and ref["total_net_kWh"] else None)
    return d


def mean_std(rows):
    """Mean and sample std (ddof=1 for n>1) of every numeric key over a list of summaries."""
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float)) and r.get(k) is not None]
        if len(vals) == len(rows) and vals:
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def baseline_actions(scenario):
    """Constant-action baselines (mode 1 = battery loop only, 12 L/min, expert torque split)."""
    enc_q = lambda q: 2.0 * (q - Q_HP_MIN_W) / (Q_HP_MAX_W - Q_HP_MIN_W) - 1.0  # noqa: E731
    enc_p = lambda p: 2.0 * p / P_PTC_MAX_W - 1.0  # noqa: E731
    enc_alpha = lambda a: 2.0 * a - 1.0  # noqa: E731

    def act(P=0.0, Q=0.0, flow=FLOW_MAX_LPM):
        return np.array([enc_p(P), enc_q(Q), 2.0 * 0.125 - 1.0, 2.0 * flow / FLOW_MAX_LPM - 1.0,
                         enc_alpha(0.40), enc_alpha(0.55)], dtype=np.float32)
    base = {"no_thermal_management": act(flow=0.0)}
    if scenario == "low":
        base.update({f"heat_pump_{q}W": act(Q=float(q)) for q in (1500, 2500, 3000, 4500)})
        base.update({f"ptc_{p}W": act(P=float(p)) for p in (2000, 3000)})
    else:
        base.update({f"cooling_{q}W": act(Q=-float(q)) for q in (3000, 3500, 4000, 5000)})
    return base


class ConstantPolicy:
    def __init__(self, action):
        self.action = action

    def predict(self, obs, deterministic=True):
        return self.action, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    p.add_argument("--run-dir", type=Path, nargs="*", default=[],
                   help="training output(s) with td3_final.zip and vecnormalize.pkl; several = mean +- std")
    p.add_argument("--checkpoint", default="final",
                   help="final / best / a checkpoint step number (checkpoints/td3_<step>_steps.zip)")
    p.add_argument("--expert", action="store_true", help="also evaluate the rule-based expert (control_dt=1)")
    p.add_argument("--baselines", action="store_true", help="also evaluate constant-action baselines")
    p.add_argument("--physics-only", action="store_true", help="evaluate in the environment without PENN")
    p.add_argument("--ambient", type=float, help="soaked test condition at this ambient temperature instead of the standard one")
    p.add_argument("--cycle", type=Path, help="real driving segment CSV, or a folder of them (segments whose ambient "
                   "temperature fits the scenario: low < 10 C, high > 20 C); soaked start at the segment's ambient")
    p.add_argument("--round3", action="store_true", help="energy-objective round: also evaluate the production-rule "
                   "baseline and its two torque-share decompositions (front 0.16 / all rear); savings are given "
                   "against the production baseline and the expert with the round-3 gate (see gate())")
    p.add_argument("--round4", action="store_true", help="round 4: everything of --round3 plus the baselines' thermal "
                   "management with the per-second optimal torque split, the heat-pump-first reference rule (low "
                   "temperature), RL-minus-optimal-baseline differences and the reference-based metrics")
    p.add_argument("--baseline-split", choices=("own", "optimal", "both"), default="own",
                   help="torque split of the rule baselines: their own, the per-second optimal one, or both (--round4: both)")
    p.add_argument("--ref-metric", choices=("none", "expert", "reference", "both"), default="expert",
                   help="reference whose deviation is used for the 'seconds over reference' metrics (default both; none = skip)")
    p.add_argument("--force-constraints", choices=("hard", "soft"), help="evaluate the models (and baselines) in this constraint "
                   "mode instead of the one they were trained with (e.g. soft-constraint models in the hard environment)")
    p.add_argument("--force-penn", action="store_true", help="evaluate in the PENN environment even if a model was trained "
                   "without it (physics-only trained models in the PENN environment)")
    p.add_argument("--fixed-split", type=lambda x: tuple(float(v) for v in x.split(",")), default=None,
                   help="override optimal torque split with fixed (drive, brake) front-axle shares, e.g. 0.40,0.55")
    p.add_argument("--split-efficiency", choices=("table", "penn"), help="efficiency used by the per-second optimal torque-share "
                   "trials: the map table only, or the PENN-corrected one (default: the environment's own); the environment itself "
                   "is unchanged")
    p.add_argument("--no-timeseries", action="store_true", help="do not write the 1 s CSV files")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.round4:
        args.round3, args.expert, args.baseline_split = True, True, "both"
    if not args.run_dir and not args.expert and not args.baselines:
        p.error("give --run-dir and/or --expert/--baselines")
    if args.force_penn and args.physics_only:
        p.error("--force-penn and --physics-only exclude each other")
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    cfg = SCENARIOS[args.scenario]
    if args.output is None:
        args.output = (args.run_dir[0] / f"eval_{args.checkpoint}" if len(args.run_dir) == 1 else
                       Path("runs") / f"eval_{args.scenario}_{args.checkpoint}")
        if args.ambient is not None:
            args.output = args.output.parent / f"{args.output.name}_amb{args.ambient:g}"
        if args.cycle is not None:
            args.output = args.output.parent / f"{args.output.name}_cycle"
    args.output.mkdir(parents=True, exist_ok=True)

    # test cases: (name, init options, cycle path or None)
    if args.cycle is not None:
        files = sorted(args.cycle.glob("*.csv")) if args.cycle.is_dir() else [args.cycle]
        cases = []
        for f in files:
            _, amb = load_cycle(f)
            if (args.scenario == "low" and amb < 10.0) or (args.scenario == "high" and amb > 20.0) or not args.cycle.is_dir():
                cases.append((f.stem[:40], soaked_condition(amb), f))
    elif args.ambient is not None:
        cases = [(f"ambient{args.ambient:g}", soaked_condition(args.ambient), None)]
    else:
        cases = [("test", cfg["test"], None)]

    def build(env_kwargs, cycle):
        kw = dict(env_kwargs, scenario=args.scenario, record_substeps=True, cycle=cycle)
        kw["physics_only"] = False if args.force_penn else (args.physics_only or kw.get("physics_only", False))
        if args.split_efficiency and kw.get("torque_split") == "optimal":
            kw["split_efficiency"] = args.split_efficiency
        env = make_env(**kw)
        if args.fixed_split is not None and env.torque_split == "optimal":
            a_drive, a_brake = args.fixed_split
            _dec = env.decode_action
            env.decode_action = lambda a, _d=_dec, ad=a_drive, ab=a_brake: (*_d(a)[:4], ad, ab)
        return env

    default_kwargs = dict(scenario=args.scenario)
    runs = []
    for rd in args.run_dir:
        rc = rd / "run_config.json"
        runs.append((rd, json.loads(rc.read_text(encoding="utf-8")).get("env_kwargs", default_kwargs) if rc.exists()
                     else default_kwargs))
    if args.force_constraints:
        runs = [(rd, dict(kw, constraints=args.force_constraints)) for rd, kw in runs]
        default_kwargs = dict(default_kwargs, constraints=args.force_constraints)
    ref_kwargs = dict(runs[0][1]) if runs else dict(default_kwargs)
    ref_kwargs["control_dt"] = 1  # expert and baselines: first-round behaviour
    ref_kwargs.pop("flow_levels", None)  # expert/baselines stay the continuous-flow reference of stage 2
    ref_kwargs.update(torque_split="rl", temp_reference="none")  # baselines: their own split, no reference of their own
    ref_kwargs.pop("split_levels", None)
    opt_kwargs = dict(ref_kwargs, torque_split="optimal")

    summary = {"scenario": args.scenario, "checkpoint": args.checkpoint, "physics_only": args.physics_only,
               "force_penn": args.force_penn, "split_efficiency": args.split_efficiency, "temperature_side": cfg["temp_side"], "cases": {}}
    for name, init, cyc in cases:
        case_dir = args.output / name if len(cases) > 1 else args.output
        case_dir.mkdir(parents=True, exist_ok=True)
        res = {"initial_condition": init, "rl": {}, "seeds": {}}
        target, limit, side = cfg["Tbatt_tar"], cfg["motor_limit"], cfg["temp_side"]

        g_ref = None
        if args.ref_metric != "none":
            ref_kw = dict(ref_kwargs, scenario=args.scenario, cycle=cyc, physics_only=False if args.force_penn else (args.physics_only or ref_kwargs.get("physics_only", False)))
            g_ref = BaselineReference(lambda: make_env(**ref_kw), args.scenario, args.ref_metric).series(init)
            res["reference_metric"] = args.ref_metric

        def finish(df, tag):
            if not args.no_timeseries:
                df.to_csv(case_dir / f"{tag}_timeseries.csv", index=False)
            out = summarize(df, target, limit, side, g_ref=g_ref)
            if g_ref is not None and runs:
                # score with the reference-based temperature term of the runs' wT (same scale for every row)
                g = deviation(df["Tb_degC"].to_numpy(), args.scenario)
                pen_T = float(runs[0][1].get("wT", 1.0)) * np.maximum(0.0, g ** 2 - np.asarray(g_ref)[1:len(g) + 1] ** 2)
                out["score_ref"] = -float(pen_T.sum() + df[["pen_M", "pen_E", "pen_sw", "pen_hp"]].to_numpy().sum())
            return out

        for rd, kw in runs:
            env = build(kw, cyc)
            model_path, norm_path = model_files(rd, args.checkpoint)
            vec = DummyVecEnv([lambda e=env: e])
            norm = VecNormalize.load(str(norm_path), vec)
            norm.training, norm.norm_reward = False, False
            model = load_model(rd, model_path)
            s = finish(rollout(model, vec, init, normalize=norm), f"rl_{rd.name}")
            s["model"] = str(model_path)
            res["seeds"][rd.name] = s
        if runs:
            res["rl"] = (next(iter(res["seeds"].values())) if len(runs) == 1 else mean_std(list(res["seeds"].values())))
        env1 = DummyVecEnv([lambda: build(ref_kwargs, cyc)])
        own = args.baseline_split in ("own", "both")
        if args.expert and own:
            from experts import EXPERTS
            res["expert"] = finish(rollout(EXPERTS[args.scenario](action_space=env1.action_space), env1, init), "expert")
        if args.round4 and own:
            from experts import REFERENCE_RULES
            if args.scenario in REFERENCE_RULES:
                res["heatpump_first"] = finish(rollout(REFERENCE_RULES[args.scenario](action_space=env1.action_space), env1, init),
                                               "heatpump_first")
        if args.baseline_split in ("optimal", "both"):
            # same thermal management, per-second optimal torque split (the rule's own split entries are ignored)
            from experts import EXPERTS, REFERENCE_RULES
            env_o = DummyVecEnv([lambda: build(opt_kwargs, cyc)])
            rules = {"expert": EXPERTS[args.scenario]}
            if args.scenario in REFERENCE_RULES:
                rules["heatpump_first"] = REFERENCE_RULES[args.scenario]
            for n, cls in rules.items():
                res[f"{n}_optimal"] = finish(rollout(cls(action_space=FULL_ACTION_SPACE), env_o, init), f"{n}_optimal")
        if args.baselines:
            res["baselines"] = {n: finish(rollout(ConstantPolicy(a), env1, init), f"baseline_{n}")
                                for n, a in baseline_actions(args.scenario).items()}
        r3 = args.round3
        if runs and "expert" in res:
            res["vs_expert"] = {rd.name: compare(res["seeds"][rd.name], res["expert"], args.scenario if r3 else None)
                                for rd, _ in runs}
        if runs and r3 and "production" in res:
            res["vs_production"] = {rd.name: compare(res["seeds"][rd.name], res["production"], args.scenario) for rd, _ in runs}
            if len(runs) > 1:  # mean of the seeds against each reference, same gate
                rl_mean = {k: v["mean"] for k, v in res["rl"].items() if isinstance(v, dict)}
                res["vs_production_mean"] = compare(rl_mean, res["production"], args.scenario)
                res["vs_expert_mean"] = compare(rl_mean, res["expert"], args.scenario) if "expert" in res else None
        if runs and "expert_optimal" in res:
            diff = lambda a, b: {"energy_kWh": a["total_net_kWh"] - b["total_net_kWh"],  # noqa: E731
                                 "battery_temp_error_C": a["battery_temp_error_C"] - b["battery_temp_error_C"]}
            res["vs_optimal_baselines"] = {rd.name: {"expert": diff(res["seeds"][rd.name], res["expert_optimal"])} for rd, _ in runs}
            if len(runs) > 1:
                rl_mean = {k: v["mean"] for k, v in res["rl"].items() if isinstance(v, dict)}
                res["vs_optimal_baselines_mean"] = {"expert": diff(rl_mean, res["expert_optimal"])}
        if runs and "baselines" in res:
            res["vs_no_thermal_management"] = {rd.name: compare(res["seeds"][rd.name], res["baselines"]["no_thermal_management"])
                                               for rd, _ in runs}
        summary["cases"][name] = res
    if len(cases) == 1:
        summary.update(summary["cases"][cases[0][0]])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                              encoding="utf-8")
    print_report(summary, args.scenario)


def format_flow_shares(s):
    """'applied: a | b | ...  commanded: ...' in percent for one summary (or a mean_std entry)."""
    def part(prefix):
        vals = [s.get(f"{prefix}_{n}") for n, _, _ in FLOW_BINS]
        vals = [v["mean"] if isinstance(v, dict) else v for v in vals]
        return " | ".join("-" if v is None else f"{100 * v:.1f}" for v in vals)
    return f"applied {part('flow_share')}   commanded {part('flow_cmd_share')}"


def print_report(summary, scenario):
    cols = ("total_net_kWh", "motors_net_kWh", "heat_pump_kWh", "ptc_kWh", "final_battery_temp_C",
            "battery_temp_error_C", "max_motor_temp_C", "heat_pump_starts", "raw_return", "flow_forced_s", "protection_s")
    print(f"scenario {scenario}; columns: " + " | ".join(cols))
    for name, res in summary["cases"].items():
        print(f"== case {name}")
        rows = [(f"RL {k}", v) for k, v in res["seeds"].items()]
        if "expert" in res:
            rows.append(("expert", res["expert"]))
        rows += [(f"baseline {k}", v) for k, v in res.get("baselines", {}).items()]
        for label, v in rows:
            print(f"{label:34s} " + " | ".join(f"{v[c]:.3f}" if isinstance(v[c], float) else str(v[c]) for c in cols))
        print("flow share of time (applied / commanded) 0 | 0-2 | 2-5 | 5-10 | 10-12 L/min, %")
        for label, v in rows:
            print(f"{label:34s} " + format_flow_shares(v))
        for label, comp in res.get("vs_expert", {}).items():
            print(f"vs expert [{label}]: dE {comp['energy_kWh']:+.3f} kWh, dTb_final {comp['final_battery_temp_C']:+.2f} C, "
                  f"dTerr {comp['battery_temp_error_C']:+.2f} K, dReturn {comp['return']:+.0f}, "
                  f"saving {'%.1f %%' % comp['energy_saving_pct'] if comp['energy_saving_pct'] is not None else 'not reported (temperature or return worse)'}")


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    main()
