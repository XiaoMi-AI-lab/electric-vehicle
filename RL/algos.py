"""Algorithm-agnostic locations and loading of trained policies (round 4b method comparison). A run directory without ``algo`` in its
run_config.json is a TD3 run of the earlier rounds."""
import json
from pathlib import Path
import sys

import numpy as np


def _enable_numpy2_pickle_compat():
    """Allow NumPy 1.26 (used by TensorFlow 2.15) to unpickle NumPy 2.x checkpoints."""
    if int(np.__version__.split(".")[0]) >= 2:
        return
    import numpy.random._pickle as np_pickle
    if getattr(np_pickle, "_numpy2_compat_installed", False):
        return
    sys.modules.setdefault("numpy._core", np.core)
    for sub in (
        "numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath",
        "shape_base", "arrayprint", "defchararray", "records", "function_base",
        "machar", "getlimits", "numerictypes", "overrides",
    ):
        if hasattr(np.core, sub):
            sys.modules.setdefault(f"numpy._core.{sub}", getattr(np.core, sub))

    base_pcg64 = np.random.PCG64

    class PCG64(base_pcg64):
        def __setstate__(self, state):
            if isinstance(state, tuple) and len(state) == 2 and isinstance(state[0], dict):
                state = state[0]
            super().__setstate__(state)

    orig_bit_ctor = np_pickle.__bit_generator_ctor

    def compat_bit_ctor(bit_generator_name="MT19937"):
        if isinstance(bit_generator_name, np.random.BitGenerator):
            return bit_generator_name
        if isinstance(bit_generator_name, type):
            if bit_generator_name.__name__ == "PCG64":
                return PCG64()
            bit_generator_name = bit_generator_name.__name__
        return orig_bit_ctor(bit_generator_name)

    np_pickle.__bit_generator_ctor = compat_bit_ctor
    np_pickle.__generator_ctor = lambda bit_generator_name="MT19937", bit_generator_ctor=compat_bit_ctor: (
        np.random.Generator(bit_generator_ctor(bit_generator_name))
    )
    np_pickle._numpy2_compat_installed = True


_enable_numpy2_pickle_compat()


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
    _enable_numpy2_pickle_compat()
    import stable_baselines3 as sb3
    return {"td3": sb3.TD3, "ddpg": sb3.DDPG, "sac": sb3.SAC, "ppo": sb3.PPO}[algo_of(run_dir)].load(str(path), device=device)
