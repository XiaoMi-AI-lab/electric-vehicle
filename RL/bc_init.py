"""Demonstration initialisation of the actor (train_td3.py --bc-init), a diagnostic of round 4 (never used for selection).

1. The original expert thermal-management rule acts in the TRAINING environment (same env_kwargs, control_dt, reference and
   torque split as the run, the environment's own random initial condition / ambient temperature / SOC / soak draw) and
   the visited observations are stored together with the expert's action (first 4 entries when torque_split = optimal).
   To cover more than the expert's own narrow trajectories, every episode executes the expert action plus Gaussian noise of a
   per-episode standard deviation (0 / 0.15 / 0.3 / 0.6, round robin); the stored label is always the noise-free expert action.
2. Only the actor is trained (mean squared error on the tanh output, observations normalised with the statistics of these data
   that are handed to VecNormalize), the critic is left untouched; the target actor is synchronised.
3. The policy is evaluated on the 6 fixed validation conditions (deterministic, own control_dt) before TD3 starts and its mean
   energy is compared with "original expert + optimal split" (control_dt = 1) in the same environment variant.
"""
import multiprocessing as mp
import time

import numpy as np

NOISE_LEVELS = (0.0, 0.15, 0.3, 0.6)


def _expert_action(policy, obs, n_act):
    a, _ = policy.predict(np.asarray(obs, dtype=np.float32)[None, :], deterministic=True)
    return np.asarray(a, dtype=np.float32).reshape(-1)[:n_act]


def _collect_worker(job):
    """job = (env_kwargs, scenario, seeds, episode_offset); returns (obs, act, per_episode_stats) of the episodes of ``seeds``."""
    env_kwargs, scenario, seeds, offset = job
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from env import FULL_ACTION_SPACE, make_env
    from experts import EXPERTS
    env = make_env(**env_kwargs)
    policy = EXPERTS[scenario](action_space=FULL_ACTION_SPACE)
    n_act = int(env.action_space.shape[0])
    obs_l, act_l, stats = [], [], []
    for j, seed in enumerate(seeds):
        sigma = NOISE_LEVELS[(offset + j) % len(NOISE_LEVELS)]
        rng = np.random.default_rng(10_000_000 + seed)
        obs, _ = env.reset(seed=int(seed))
        ret, n = 0.0, 0
        while True:
            a = _expert_action(policy, obs, n_act)
            obs_l.append(np.asarray(obs, dtype=np.float32))
            act_l.append(a)
            exec_a = np.clip(a + sigma * rng.standard_normal(n_act), -1.0, 1.0).astype(np.float32) if sigma > 0 else a
            obs, r, terminated, truncated, _ = env.step(exec_a)
            ret += r
            n += 1
            if terminated or truncated:
                break
        stats.append(dict(seed=int(seed), noise=sigma, steps=n, ret=float(ret)))
    return np.array(obs_l), np.array(act_l), stats


def collect(env_kwargs, scenario, n_episodes, seed, workers):
    """Expert demonstrations in the training environment, ``workers`` spawned processes. Returns (obs, act, stats)."""
    seeds = [seed * 100_003 + i for i in range(n_episodes)]
    chunks = [(env_kwargs, scenario, seeds[w::workers], w) for w in range(workers) if seeds[w::workers]]
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(chunks)) as pool:
        res = pool.map(_collect_worker, chunks, chunksize=1)
    return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
            [s for r in res for s in r[2]])


def fit_actor(model, norm_obs, act, steps, lr, batch, seed, log=print):
    """Behaviour cloning of ``model.policy.actor`` (mean squared error of the tanh output); the target actor is synchronised.
    ``norm_obs``: normalised observations (N, obs_dim)."""
    import torch
    dev = model.policy.device
    g = torch.Generator().manual_seed(seed)
    X = torch.as_tensor(norm_obs, dtype=torch.float32)
    Y = torch.as_tensor(act, dtype=torch.float32)
    n = len(X)
    perm = torch.randperm(n, generator=g)
    n_val = max(1, int(0.05 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    Xv, Yv = X[val_idx].to(dev), Y[val_idx].to(dev)
    Xt, Yt = X[tr_idx].to(dev), Y[tr_idx].to(dev)
    actor = model.policy.actor
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.03)
    t0, hist = time.time(), []
    actor.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(Xt), (batch,), generator=g).to(dev)
        loss = torch.mean((actor(Xt[idx]) - Yt[idx]) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % max(1, steps // 10) == 0 or step == steps:
            with torch.no_grad():
                vloss = float(torch.mean((actor(Xv) - Yv) ** 2))
            hist.append(dict(step=step, train_loss=float(loss), val_loss=vloss))
            log(f"[bc] step {step}/{steps} train mse {float(loss):.5f} val mse {vloss:.5f} ({time.time() - t0:.0f} s)")
    model.policy.actor_target.load_state_dict(actor.state_dict())
    actor.set_training_mode(False)
    return hist


def validation_energy(policy_or_model, env_kwargs, scenario, normalize=None):
    """Mean over the 6 validation conditions of the net energy (kWh) and the temperature error (K) of a policy in the
    environment ``env_kwargs`` (own control_dt). ``normalize``: VecNormalize used for the observations (or None)."""
    import evaluate as ev
    from env import SCENARIOS, make_env, validation_conditions
    cfg = SCENARIOS[scenario]
    env = make_env(**dict(env_kwargs, record_substeps=True))
    per = []
    for cond in validation_conditions(scenario):
        df = ev.rollout(policy_or_model, env, cond, normalize=normalize)
        s = ev.summarize(df, cfg["Tbatt_tar"], cfg["motor_limit"], cfg["temp_side"])
        per.append((s["total_net_kWh"], s["battery_temp_error_C"]))
    per = np.array(per)
    return dict(energy_kWh=float(per[:, 0].mean()), temp_error_K=float(per[:, 1].mean()),
                per_condition_energy_kWh=[float(x) for x in per[:, 0]])


def expert_reference(env_kwargs, scenario):
    """'Original expert thermal management + the run's torque split', control_dt = 1, no temperature reference (the settings of
    the baselines' evaluation), 6 validation conditions."""
    from env import FULL_ACTION_SPACE
    from experts import EXPERTS
    kw = {k: v for k, v in env_kwargs.items() if k not in ("flow_levels", "split_levels")}
    kw.update(control_dt=1, temp_reference="none")
    if env_kwargs.get("torque_split") == "optimal":
        kw["split_levels"] = env_kwargs.get("split_levels", 11)
    kw.pop("ref_at_control_dt", None)
    return validation_energy(EXPERTS[scenario](action_space=FULL_ACTION_SPACE), kw, scenario)
