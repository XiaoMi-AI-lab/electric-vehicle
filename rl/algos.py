"""Algorithm-agnostic locations and loading of trained policies (round 4b method comparison). A run directory without ``algo`` in its
run_config.json is a TD3 run of the earlier rounds."""
import json
from pathlib import Path


def algo_of(run_dir):
    f = Path(run_dir) / "run_config.json"
    return json.loads(f.read_text(encoding="utf-8")).get("algo", "td3") if f.exists() else "td3"


def model_files(run_dir, checkpoint="final"):
    """(model zip, VecNormalize pickle) of ``final`` / ``best`` / a checkpoint step number."""
    rd, a = Path(run_dir), algo_of(run_dir)
    if checkpoint == "best":
        return rd / "best_model" / "best_model.zip", rd / "best_model" / "vecnormalize.pkl"
    if checkpoint == "final":
        return rd / f"{a}_final.zip", rd / "vecnormalize.pkl"
    return rd / "checkpoints" / f"{a}_{int(checkpoint)}_steps.zip", rd / "checkpoints" / f"{a}_vecnormalize_{int(checkpoint)}_steps.pkl"


def load_model(run_dir, path, device="cpu"):
    import stable_baselines3 as sb3
    return {"td3": sb3.TD3, "ddpg": sb3.DDPG, "sac": sb3.SAC, "ppo": sb3.PPO}[algo_of(run_dir)].load(str(path), device=device)
