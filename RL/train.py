"""Train a TD3 agent in the PENN environment (manuscript Methods, Supplementary Table 2), second round.

Training length, learning start, exploration decay, evaluation and checkpoint intervals are given in
EPISODES of the 3600 s cycle counted over all parallel environments (one episode = 3600 / control_dt
transitions). ``--utd`` is the update-to-data ratio: gradient steps per collected transition
(gradient_steps = utd x n_envs per vectorised step).

Examples (run from rl, Linux server with GPU):
    python train.py --scenario low  --seed 40
    python train.py --scenario high --seed 41 --control-dt 20 --utd 2 --episodes 1000
    # first-round-like settings: --control-dt 1 --soak-prob 0 --temp-penalty symmetric --energy-penalty positive
Method comparison (round 4b): ``--algo ddpg|sac|ppo`` trains the stable-baselines3 implementation of the other algorithm with the
same environment, networks, VecNormalize and training length (see the README section "Method comparison"); the default ``td3`` is
unchanged. Outputs of the other algorithms are named <algo>_final.zip and checkpoints/<algo>_<step>_steps.zip.
Outputs go to runs/<scenario>_seed<seed>/ (or --output-dir): td3_final.zip, vecnormalize.pkl,
best_model/ (best on the 6 fixed validation conditions), checkpoints/, eval_logs/,
metrics/raw_episode_return.csv, tb/, run_config.json (incl. env_kwargs, used by evaluate.py).
"""
import argparse
import inspect
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from env import HEAT_PUMP_LIMITS, INTERLOCKS, RL_DIR, SCENARIOS, VIOLATION_KEYS, make_env_fn, validation_conditions

# Supplementary Table 2 values that do not depend on the decision period (fixed in the second round):
# MLP [512, 512, 256], lr 1e-4, buffer 6e5, gamma 0.99, batch 256, tau 0.005, policy delay 2,
# target noise 0.2 / clip 0.5, exploration noise 0.15 -> 0.
TD3_TABLE2 = dict(net_arch=[512, 512, 256], learning_rate=1e-4, buffer_size=600_000, gamma=0.99,
                  batch_size=256, tau=0.005, policy_delay=2, target_policy_noise=0.2, target_noise_clip=0.5,
                  noise_start=0.15, noise_end=0.0)
LAMBDA_REF = 100.0  # fixed constraint weight used only to score validation runs (see ValidationScore)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    p.add_argument("--seed", type=int, required=True)
    g = p.add_argument_group("training length (episodes counted over all parallel envs)")
    g.add_argument("--episodes", type=int, default=3000)
    g.add_argument("--learning-starts-episodes", type=float, default=83)
    g.add_argument("--noise-anneal-episodes", type=float, default=1000)
    g.add_argument("--eval-every-episodes", type=float, default=100, help="validation interval (6 fixed conditions)")
    g.add_argument("--checkpoint-every-episodes", type=float, default=250, help="0 = no periodic checkpoints")
    g = p.add_argument_group("algorithm (round 4b method comparison; the default td3 is the round-4 behaviour)")
    g.add_argument("--algo", choices=("ddpg", "td3", "sac", "ppo"), default="ddpg")
    g.add_argument("--ppo-rollout-fraction", type=float, default=0.25,
                   help="PPO: part of an episode that every environment collects per update (0.25 -> 180 / 90 steps)")
    g.add_argument("--ppo-batch-fraction", type=float, default=0.25, help="PPO: mini-batch size as a part of the data of one update")
    g.add_argument("--ppo-epochs", type=int, default=10)
    g.add_argument("--curve-every-episodes", type=float, default=0,
                   help="> 0: every this many episodes also log energy, temperature error and score on the 6 validation conditions "
                        "to eval_logs/curve.csv (0 = off)")
    g.add_argument("--lagrangian", action="store_true",
                   help="soft constraints only: dual ascent on one penalty coefficient per constraint (violation budget 0), "
                        "starting from --lam; written to metrics/lagrangian.csv")
    g.add_argument("--lag-lr", type=float, default=30.0, help="dual step: coefficient += lag_lr x mean violation per second of the last window")
    g.add_argument("--lag-every-episodes", type=float, default=100, help="episodes between two dual updates (the 100 environments finish their episodes together: one update per wave of 100 episodes)")
    g.add_argument("--lag-max", type=float, default=1000.0)
    g = p.add_argument_group("TD3")
    g.add_argument("--n-envs", type=int, default=100)
    g.add_argument("--utd", type=float, default=1.0, help="gradient steps per transition (gradient_steps = utd x n_envs)")
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--n-steps", type=int, default=1, help="n-step return")
    g.add_argument("--device", default="auto", help="auto / cuda / cpu")
    g = p.add_argument_group("environment")
    g.add_argument("--control-dt", type=int, default=10, help="decision period in s (1 = first round)")
    g.add_argument("--soak-prob", type=float, default=0.5, help="probability of the parked-and-restarted start (0 = first round)")
    g.add_argument("--temp-penalty", choices=("one_sided", "symmetric"), default="one_sided")
    g.add_argument("--energy-penalty", choices=("net", "positive"), default="net")
    g.add_argument("--wE-scale", type=float, default=1.0, help="multiplier of the energy weight w_e")
    g.add_argument("--wT", type=float, default=1.0, help="weight of the battery-temperature term (energy objective: < 1)")
    g.add_argument("--temp-reference", choices=("none", "expert", "reference", "both"), default="expert",
                   help="round 4: charge the temperature term only where the battery is farther from the target than the "
                        "reference baseline(s) in the same episode (none = round 3)")
    g.add_argument("--torque-split", choices=("rl", "optimal"), default="optimal",
                   help="round 4: optimal = per-second search of the front torque share minimising the motors' electric "
                        "power (the action then has 4 entries); rl = the agent decides (round 3)")
    g.add_argument("--ref-at-control-dt", action="store_true",
                   help="diagnostic: the reference baselines of --temp-reference act once per decision period of the agent "
                        "(held for control_dt s) instead of every second")
    g.add_argument("--split-levels", type=int, default=11, help="number of front-share levels searched by --torque-split optimal")
    g.add_argument("--constraints", choices=("hard", "soft"), default="hard",
                   help="soft: lock, capacity range, minimum flow and temperature protection are penalised instead")
    g.add_argument("--lam", type=float, default=10.0, help="soft-constraint penalty per unit violation")
    g.add_argument("--flow-levels", type=lambda s: [float(x) for x in s.split(",") if x.strip()], default=None,
                   help="discrete pump levels in L/min, e.g. 0,1,4,11: the commanded flow is replaced by the nearest "
                        "level (default: continuous 0-12 L/min)")
    g.add_argument("--physics-only", action="store_true",
                   help="comparison run without PENN sub-modules (map efficiencies, fixed-table battery)")
    g.add_argument("--hp-min-on", type=float, default=HEAT_PUMP_LIMITS["min_on_s"])
    g.add_argument("--hp-min-off", type=float, default=HEAT_PUMP_LIMITS["min_off_s"])
    g.add_argument("--hp-start-penalty", type=float, default=HEAT_PUMP_LIMITS["w_start"])
    g = p.add_argument_group("demonstration initialisation (round 4 diagnostic, see bc_init.py)")
    g.add_argument("--bc-init", action="store_true",
                   help="before TD3: clone the original expert thermal-management rule into the actor (expert acting in the training "
                        "environment with its own random initial conditions, actor only), check the policy on the 6 validation "
                        "conditions against 'expert + the run's torque split' (exit code 3 if the energy differs by more than "
                        "--bc-tolerance), warm up the replay buffer with this policy (+ the usual exploration noise) instead of "
                        "uniform random actions, then train TD3 as usual")
    g.add_argument("--bc-episodes", type=int, default=100, help="expert episodes (each a new random initial condition)")
    g.add_argument("--bc-steps", type=int, default=8000, help="actor gradient steps of the behaviour cloning")
    g.add_argument("--bc-lr", type=float, default=3e-4)
    g.add_argument("--bc-batch", type=int, default=1024)
    g.add_argument("--bc-workers", type=int, default=20, help="processes that collect the expert episodes")
    g.add_argument("--bc-tolerance", type=float, default=0.10, help="allowed relative energy difference to the expert reference")
    g.add_argument("--bc-only", action="store_true", help="stop after the behaviour cloning and its check (debugging)")
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    if args.output_dir is None:
        suffix = "_physics" if args.physics_only else ""
        args.output_dir = RL_DIR / "runs" / f"{args.scenario}_seed{args.seed}{suffix}"
    if args.lagrangian and args.constraints != "soft":
        p.error("--lagrangian needs --constraints soft")
    return args


def env_kwargs_from_args(args):
    hp_limits = dict(HEAT_PUMP_LIMITS, min_on_s=args.hp_min_on, min_off_s=args.hp_min_off,
                     w_start=args.hp_start_penalty)
    kwargs = dict(scenario=args.scenario, control_dt=args.control_dt, soak_prob=args.soak_prob,
                  temp_penalty=args.temp_penalty, energy_penalty=args.energy_penalty, constraints=args.constraints,
                  lam=args.lam, wE_scale=args.wE_scale, wT=args.wT, physics_only=args.physics_only, hp_limits=hp_limits,
                  temp_reference=args.temp_reference, torque_split=args.torque_split)
    if args.torque_split == "optimal":
        kwargs["split_levels"] = args.split_levels
    if args.ref_at_control_dt:
        kwargs["ref_at_control_dt"] = True
    if args.flow_levels is not None:
        kwargs["flow_levels"] = args.flow_levels
    return kwargs


def main():
    args = parse_args()
    import gymnasium
    import stable_baselines3
    import torch
    from stable_baselines3 import DDPG, PPO, SAC, TD3
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize, sync_envs_normalization

    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))

    class NoiseAnneal(BaseCallback):
        """Linear decay of the exploration noise sigma (works with vectorised noise)."""

        def __init__(self, start, end, steps, every):
            super().__init__()
            self.start, self.end, self.steps, self.every, self.last = start, end, steps, every, -every

        def _on_step(self):
            if self.num_timesteps - self.last >= self.every:
                self.last = self.num_timesteps
                sigma = self.start + min(1.0, self.num_timesteps / self.steps) * (self.end - self.start)
                noise = self.model.action_noise
                for n in getattr(noise, "noises", [noise]):
                    n._sigma = np.ones_like(n._sigma) * sigma
                self.logger.record("train/action_noise_sigma", sigma)
            return True

    class EpisodeMetrics(BaseCallback):
        """Per finished training episode: return as trained (raw_return, incl. soft-constraint penalty),
        task return without that penalty, and seconds with an active interlock / violations
        -> metrics/raw_episode_return.csv."""

        COUNTERS = ("task_reward", "flow_forced", "hp_protected", "hp_started", "lock_blocked", "cap_clipped") + VIOLATION_KEYS

        def __init__(self, path, every=100):
            super().__init__()
            self.path, self.every, self.rows = path, every, []

        def _on_training_start(self):
            n = self.training_env.num_envs
            self.running = np.zeros(n)
            self.acc = {k: np.zeros(n) for k in self.COUNTERS}

        def _on_step(self):
            for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
                self.running[i] += info.get("raw_reward", 0.0)
                for k in self.COUNTERS:
                    self.acc[k][i] += info.get(k, 0.0)
                if done:
                    self.rows.append((len(self.rows) + 1, self.running[i], self.num_timesteps,
                                      *[self.acc[k][i] for k in self.COUNTERS]))
                    self.running[i] = 0.0
                    for k in self.COUNTERS:
                        self.acc[k][i] = 0.0
                    if len(self.rows) % self.every == 0:
                        self._save()
            return True

        def _save(self):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                f.write("episode,raw_return,end_timesteps," + ",".join(self.COUNTERS) + "\n")
                f.writelines(f"{r[0]},{r[1]:.6f},{r[2]}," + ",".join(f"{x:.6f}" for x in r[3:]) + "\n"
                             for r in self.rows)

        def _on_training_end(self):
            self._save()

    class SaveVecNormalizeOnBest(BaseCallback):
        """Store the observation statistics together with every new best model."""

        def __init__(self, path):
            super().__init__()
            self.path = path

        def _on_step(self):
            self.model.get_vec_normalize_env().save(str(self.path))
            return True

    class ValidationScore(EvalCallback):
        """Validation on the 6 fixed conditions (EvalCallback with n_eval_episodes=6).

        Per evaluation, eval_logs/validation.csv gets: mean return (as trained, incl. soft-constraint
        penalty), mean task return (without that penalty), mean total violation, and
        score = task return - LAMBDA_REF x violation, a common scale for runs with different soft
        weights (equal to the return when the hard interlocks are used).
        """

        def _init_callback(self):
            super()._init_callback()
            self.val_path = Path(self.log_path).parent / "validation.csv"
            self.val_path.parent.mkdir(parents=True, exist_ok=True)
            self.val_path.write_text("num_timesteps,episode,mean_return,task_return,violation,score,returns\n",
                                     encoding="utf-8")
            self._acc, self._eps = None, []

        def _log_success_callback(self, locals_, globals_):
            super()._log_success_callback(locals_, globals_)
            info = locals_["info"]
            self._acc = self._acc or dict(pen=0.0, viol=0.0)
            self._acc["pen"] += float(info.get("pen_con", 0.0))
            self._acc["viol"] += sum(float(info.get(k, 0.0)) for k in VIOLATION_KEYS)
            if locals_["done"]:
                self._eps.append(self._acc)
                self._acc = None

        def _on_step(self):
            before = len(self.evaluations_results)
            self._eps = [] if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0 else self._eps
            keep_going = super()._on_step()
            if len(self.evaluations_results) > before:
                ret = np.array(self.evaluations_results[-1], dtype=float)
                pen = np.array([e["pen"] for e in self._eps], dtype=float)
                viol = np.array([e["viol"] for e in self._eps], dtype=float)
                task = ret + pen
                with open(self.val_path, "a", encoding="utf-8") as f:
                    f.write(f"{self.num_timesteps},{self.num_timesteps / steps_per_episode:.1f},{ret.mean():.4f},"
                            f"{task.mean():.4f},{viol.mean():.6f},{(task - LAMBDA_REF * viol).mean():.4f},"
                            f"{'|'.join(f'{x:.1f}' for x in ret)}\n")
            return keep_going

    class CurveLog(BaseCallback):
        """Round 4b: energy, temperature error and score of the current deterministic policy on the 6 fixed validation conditions
        (own copy of the environment with per-second records, the observation statistics of the training run) -> eval_logs/curve.csv."""

        def __init__(self, path, every):
            super().__init__()
            self.path, self.every, self.env = path, every, None

        def _on_training_start(self):
            from env import SCENARIOS, make_env
            self.cfg = SCENARIOS[args.scenario]
            self.env = make_env(**dict(env_kwargs, record_substeps=True))
            self.conds = validation_conditions(args.scenario)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("num_timesteps,episode,energy_kWh,temp_error_K,score,battery_max_C,motor_max_C\n", encoding="utf-8")

        def _on_step(self):
            if self.n_calls % self.every:
                return True
            vn = self.model.get_vec_normalize_env()
            E, Te, sc, Tb, Tm = [], [], [], [], []
            for c in self.conds:
                obs, _ = self.env.reset(options=c)
                subs = []
                while True:
                    o = vn.normalize_obs(obs[None, :]).astype(np.float32)
                    a, _ = self.model.predict(o, deterministic=True)
                    obs, _, term, trunc, info = self.env.step(a.reshape(-1))
                    subs.extend(info["substeps"])
                    if term or trunc:
                        break
                P = np.array([x["Pelec_total_W"] for x in subs])
                T = np.array([x["Tb_degC"] for x in subs])
                viol = (np.maximum(0.0, self.cfg["Tbatt_tar"] - T) if self.cfg["temp_side"] == "below" else np.maximum(0.0, T - self.cfg["Tbatt_tar"]))
                E.append(P.sum() / 3.6e6)
                Te.append(float(np.sqrt(np.mean(viol ** 2))))
                sc.append(sum(x["task_reward"] for x in subs))
                Tb.append(T.max())
                Tm.append(max(max(x["Tm_f_degC"], x["Tm_r_degC"]) for x in subs))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"{self.num_timesteps},{self.num_timesteps / steps_per_episode:.1f},{np.mean(E):.5f},{np.mean(Te):.5f},"
                        f"{np.mean(sc):.3f},{np.max(Tb):.3f},{np.max(Tm):.3f}\n")
            return True

    class LagrangianDual(BaseCallback):
        """Dual ascent on one penalty coefficient per soft constraint (budget 0): every ``every`` collected episodes
        lam_i <- clip(lam_i + lag_lr x mean violation per second of the episodes finished since the last update, 0, lag_max),
        broadcast to all environment workers; the coefficients are logged to metrics/lagrangian.csv."""

        def __init__(self, path, lam0, lr, every_episodes, lam_max):
            super().__init__()
            self.path, self.lr, self.lam_max = path, lr, lam_max
            self.every_eps, self.lam = every_episodes, {k: float(lam0) for k in VIOLATION_KEYS}

        def _on_training_start(self):
            n = self.training_env.num_envs
            self.acc = {k: np.zeros(n) for k in VIOLATION_KEYS}
            self.done_eps = {k: [] for k in VIOLATION_KEYS}
            self.next_at = int(round(self.every_eps * steps_per_episode))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("num_timesteps,episode," + ",".join(f"lam_{k}" for k in VIOLATION_KEYS) + ","
                                 + ",".join(f"mean_{k}_per_s" for k in VIOLATION_KEYS) + "\n", encoding="utf-8")
            self.training_env.env_method("set_lam", self.lam)

        def _on_step(self):
            for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
                for k in VIOLATION_KEYS:
                    self.acc[k][i] += info.get(k, 0.0)
                if done:
                    for k in VIOLATION_KEYS:
                        self.done_eps[k].append(self.acc[k][i] / 3600.0)
                        self.acc[k][i] = 0.0
            if self.num_timesteps >= self.next_at and self.done_eps[VIOLATION_KEYS[0]]:
                self.next_at += int(round(self.every_eps * steps_per_episode))
                mean = {k: float(np.mean(v)) for k, v in self.done_eps.items()}
                self.lam = {k: float(min(max(self.lam[k] + self.lr * mean[k], 0.0), self.lam_max)) for k in VIOLATION_KEYS}
                self.done_eps = {k: [] for k in VIOLATION_KEYS}
                self.training_env.env_method("set_lam", self.lam)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(f"{self.num_timesteps},{self.num_timesteps / steps_per_episode:.1f},"
                            + ",".join(f"{self.lam[k]:.4f}" for k in VIOLATION_KEYS) + ","
                            + ",".join(f"{mean[k]:.6f}" for k in VIOLATION_KEYS) + "\n")
            return True

    run = args.output_dir
    if run.exists() and any(run.iterdir()):
        raise SystemExit(f"Output directory {run} is not empty; choose another --output-dir")
    run.mkdir(parents=True, exist_ok=True)
    n = args.n_envs
    env_kwargs = env_kwargs_from_args(args)
    probe = make_env_fn(0, args.seed, dict(env_kwargs))()
    steps_per_episode = probe.unwrapped.steps_per_episode
    probe.close()
    T = lambda episodes: int(round(episodes * steps_per_episode))  # noqa: E731  episodes -> transitions
    calls = lambda episodes: max(1, T(episodes) // n)  # noqa: E731  episodes -> vectorised steps
    total_timesteps = T(args.episodes)
    gradient_steps = max(1, int(round(args.utd * n)))

    td3 = dict(TD3_TABLE2, learning_rate=args.lr, n_steps=args.n_steps, gradient_steps=gradient_steps,
               learning_starts=T(args.learning_starts_episodes), noise_steps=T(args.noise_anneal_episodes),
               total_timesteps=total_timesteps, steps_per_episode=steps_per_episode, n_envs=n)
    config = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "env_kwargs": env_kwargs, "interlocks": INTERLOCKS, "scenario": SCENARIOS[args.scenario], "td3": td3,
              "hp_limits": env_kwargs["hp_limits"], "validation_conditions": validation_conditions(args.scenario),
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
                           "gymnasium": gymnasium.__version__},
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    fns = [make_env_fn(i, args.seed, dict(env_kwargs)) for i in range(n)]
    train_env = SubprocVecEnv(fns) if n > 1 else DummyVecEnv(fns)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
    eval_env = VecNormalize(DummyVecEnv([make_env_fn(10_000, args.seed, dict(env_kwargs), validation=True)]),
                            norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    t = td3
    n_act = int(train_env.action_space.shape[0])
    class BCWarmTD3(TD3):
        """--bc-init: the warm-up (learning_starts) transitions come from the cloned actor plus exploration noise."""

        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            return super()._sample_action(0, action_noise, n_envs)

    net = dict(net_arch=dict(pi=t["net_arch"], qf=t["net_arch"]))
    noise = NormalActionNoise(np.zeros(n_act), t["noise_start"] * np.ones(n_act))
    common = dict(learning_rate=t["learning_rate"], gamma=t["gamma"], tensorboard_log=str(run / "tb"), seed=args.seed,
                  device=args.device, verbose=1)
    offp = dict(buffer_size=t["buffer_size"], learning_starts=t["learning_starts"], batch_size=t["batch_size"], tau=t["tau"],
                train_freq=(1, "step"), gradient_steps=gradient_steps)
    if "n_steps" in inspect.signature(DDPG.__init__).parameters:
        offp["n_steps"] = args.n_steps
    elif args.n_steps != 1:
        raise RuntimeError("--n-steps != 1 requires stable-baselines3 >= 2.6.0")
    if args.algo == "td3":
        model = (BCWarmTD3 if args.bc_init else TD3)("MlpPolicy", train_env, **common, **offp, policy_delay=t["policy_delay"],
                    target_policy_noise=t["target_policy_noise"], target_noise_clip=t["target_noise_clip"],
                    action_noise=noise, policy_kwargs=net)
    elif args.algo == "ddpg":  # TD3 without the twin critic, the delayed actor update and the target-policy smoothing; same noise schedule
        model = DDPG("MlpPolicy", train_env, **common, **offp, action_noise=noise, policy_kwargs=net)
    elif args.algo == "sac":  # automatic entropy coefficient (default target entropy), no external exploration noise
        model = SAC("MlpPolicy", train_env, **common, **offp, ent_coef="auto", policy_kwargs=net)
    else:  # ppo: every environment collects a part of an episode per update; mini-batch = a quarter of the data of one update
        n_roll = max(1, int(round(args.ppo_rollout_fraction * steps_per_episode)))
        batch = max(1, int(round(args.ppo_batch_fraction * n_roll * n)))
        model = PPO("MlpPolicy", train_env, **common, n_steps=n_roll, batch_size=batch, n_epochs=args.ppo_epochs, gae_lambda=0.95,
                    clip_range=0.2, ent_coef=0.0, policy_kwargs=dict(net_arch=dict(pi=t["net_arch"], vf=t["net_arch"])))
        config["ppo"] = dict(n_steps_per_env=n_roll, data_per_update=n_roll * n, batch_size=batch, n_epochs=args.ppo_epochs,
                             updates=int(round(total_timesteps / (n_roll * n))))
    config["algo"] = args.algo
    (run / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print("policy device:", model.policy.device, "| envs:", n, "| scenario:", args.scenario, "| seed:", args.seed,
          "| steps/episode:", steps_per_episode, "| total transitions:", total_timesteps,
          "| gradient steps per vec step:", gradient_steps, flush=True)

    if args.bc_init:
        import bc_init
        t_bc = time.time()
        obs_raw, act_bc, ep_stats = bc_init.collect(env_kwargs, args.scenario, args.bc_episodes, args.seed, args.bc_workers)
        print(f"[bc] {len(obs_raw)} expert samples from {len(ep_stats)} episodes ({time.time() - t_bc:.0f} s)", flush=True)
        train_env.obs_rms.update(obs_raw.astype(np.float64))
        hist = bc_init.fit_actor(model, train_env.normalize_obs(obs_raw), act_bc, args.bc_steps, args.bc_lr, args.bc_batch, args.seed)
        sync_envs_normalization(train_env, eval_env)
        got = bc_init.validation_energy(model, env_kwargs, args.scenario, normalize=train_env)
        ref = bc_init.expert_reference(env_kwargs, args.scenario)
        rel = got["energy_kWh"] / ref["energy_kWh"] - 1.0
        bc_report = dict(samples=int(len(obs_raw)), episodes=len(ep_stats), fit=hist, policy_validation=got, expert_reference=ref,
                         relative_energy_difference=float(rel), tolerance=args.bc_tolerance, passed=bool(abs(rel) <= args.bc_tolerance),
                         seconds=time.time() - t_bc, episode_stats=ep_stats)
        (run / "bc_report.json").write_text(json.dumps(bc_report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[bc] validation energy {got['energy_kWh']:.3f} kWh (T error {got['temp_error_K']:.2f} K) vs expert reference "
              f"{ref['energy_kWh']:.3f} kWh (T error {ref['temp_error_K']:.2f} K): {100 * rel:+.1f} % -> "
              f"{'PASSED' if bc_report['passed'] else 'FAILED'} (tolerance {100 * args.bc_tolerance:.0f} %)", flush=True)
        config["bc_init"] = {k: v for k, v in bc_report.items() if k not in ("episode_stats", "fit")}
        (run / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        if not bc_report["passed"] or args.bc_only:
            train_env.close()
            raise SystemExit(0 if bc_report["passed"] else 3)

    (run / "best_model").mkdir(exist_ok=True)
    callbacks = []
    if args.checkpoint_every_episodes > 0:
        callbacks.append(CheckpointCallback(save_freq=calls(args.checkpoint_every_episodes),
                                            save_path=str(run / "checkpoints"), name_prefix=args.algo,
                                            save_vecnormalize=True))
    callbacks += [
        ValidationScore(eval_env, best_model_save_path=str(run / "best_model"), log_path=str(run / "eval_logs"),
                        eval_freq=calls(args.eval_every_episodes), n_eval_episodes=6, deterministic=True,
                        callback_on_new_best=SaveVecNormalizeOnBest(run / "best_model" / "vecnormalize.pkl")),
        EpisodeMetrics(run / "metrics" / "raw_episode_return.csv"),
    ]
    if args.algo in ("td3", "ddpg"):
        callbacks.append(NoiseAnneal(t["noise_start"], t["noise_end"], t["noise_steps"], every=max(1, steps_per_episode // 10)))
    if args.curve_every_episodes > 0:
        callbacks.append(CurveLog(run / "eval_logs" / "curve.csv", calls(args.curve_every_episodes)))
    if args.lagrangian:
        callbacks.append(LagrangianDual(run / "metrics" / "lagrangian.csv", args.lam, args.lag_lr, args.lag_every_episodes, args.lag_max))
    model.learn(total_timesteps=total_timesteps, callback=callbacks, tb_log_name=args.algo.upper())
    model.save(str(run / f"{args.algo}_final"))
    train_env.save(str(run / "vecnormalize.pkl"))
    config["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (run / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Training finished:", run, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    main()
