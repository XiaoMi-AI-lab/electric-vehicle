"""Export or verify the NumPy PENN weight archives consumed by ``RL/penn_models.py``.

    python RL/examples/export_penn_weights.py --verify
    python RL/examples/export_penn_weights.py --output-dir RL/models/penn_exported
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BATTERY_DIR = REPO_ROOT / "Battery"
POWERTRAIN_DIR = REPO_ROOT / "Powertrain"
RL_DIR = REPO_ROOT / "RL"


def _export_chain(model, layer_specs):
    arrays = {}
    for prefix, specs in layer_specs.items():
        arrays[f"{prefix}_layers"] = np.int64(len(specs))
        for idx, (layer_name, act_name) in enumerate(specs):
            kernel, bias = model.get_layer(layer_name).get_weights()
            arrays[f"{prefix}_W{idx}"] = np.asarray(kernel, dtype=np.float64)
            arrays[f"{prefix}_b{idx}"] = np.asarray(bias, dtype=np.float64)
            arrays[f"{prefix}_act{idx}"] = np.asarray(act_name)
    return arrays


def build_battery_npz(model_path: Path) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(BATTERY_DIR))
    try:
        from src.penn_model import load_battery_penn_model
        model = load_battery_penn_model(model_path)
    finally:
        sys.path.pop(0)
        for mod_name in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            sys.modules.pop(mod_name, None)

    specs = {
        "elec1": [("elec_head1_dense1", "silu"), ("elec_head1_dense2", "silu"), ("raw_elec1", "linear")],
        "elec2": [("elec_head2_dense1", "silu"), ("elec_head2_dense2", "silu"), ("raw_elec2", "linear")],
        "therm1": [("therm_head1_dense1", "silu"), ("therm_head1_dense2", "silu"), ("raw_therm1", "linear")],
        "therm2": [("therm_head2_dense1", "silu"), ("therm_head2_dense2", "silu"), ("raw_therm2", "linear")],
    }
    return _export_chain(model, specs)


def build_power_npz(run_dir: Path) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(POWERTRAIN_DIR))
    try:
        from src.manuscript_model import load_model
        from src.manuscript_physics import MECHANICAL_SCALE_KW
        card_path = run_dir / "model_card.json"
        cfg = json.loads((card_path if card_path.exists() else run_dir / "logs" / "run_config.json").read_text(encoding="utf-8"))
        ckpt_name = cfg.get("checkpoints_used", {}).get("power", "power_best_rmse.keras")
        model = load_model(run_dir / "models" / ckpt_name)
        norm = np.load(run_dir / "models" / "manuscript_norm.npz")
    finally:
        sys.path.pop(0)
        for mod_name in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            sys.modules.pop(mod_name, None)

    specs = {
        "front": [
            ("front_eta_dense_1", "relu"),
            ("front_eta_dense_2", "relu"),
            ("front_eta_dense_3", "relu"),
            ("front_eta_raw", "linear"),
        ],
        "rear": [
            ("rear_eta_dense_1", "relu"),
            ("rear_eta_dense_2", "relu"),
            ("rear_eta_dense_3", "relu"),
            ("rear_eta_raw", "linear"),
        ],
    }
    arrays = _export_chain(model, specs)
    physics = cfg["physics"]
    if not int(physics.get("rear_history", 0)) or arrays["rear_W0"].shape[0] != 14:
        raise ValueError(
            f"RL PowerPENN expects a 14-input rear branch trained with --rear-history "
            f"(got rear_W0 shape {arrays['rear_W0'].shape})."
        )
    for key in ("power_0_min", "power_0_span", "power_1_min", "power_1_span"):
        arrays[key] = np.asarray(norm[key], dtype=np.float64)
    arrays["eta_min"] = np.float64(physics["eta_min"])
    arrays["eta_max"] = np.float64(physics["eta_max"])
    arrays["mechanical_scale_kw"] = np.float64(MECHANICAL_SCALE_KW)
    return arrays


def _verify_archive(name: str, generated: dict[str, np.ndarray], reference_path: Path) -> None:
    ref = np.load(reference_path)
    if set(generated.keys()) != set(ref.files):
        raise AssertionError(f"{name}: key mismatch {set(generated.keys()) ^ set(ref.files)}")
    max_diff = 0.0
    for key in sorted(generated.keys()):
        a, b = generated[key], ref[key]
        if a.dtype.kind in ("U", "S"):
            if str(a) != str(b):
                raise AssertionError(f"{name}[{key}]: {a!r} != {b!r}")
        else:
            diff = float(np.max(np.abs(a - b)))
            max_diff = max(max_diff, diff)
            if not np.allclose(a, b, rtol=0.0, atol=1e-7):
                raise AssertionError(f"{name}[{key}]: max abs diff {diff}")
    print(f"{name}: verified {len(generated)} arrays against {reference_path.relative_to(REPO_ROOT)} (max abs diff = {max_diff:.2e})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battery-model", type=Path, default=BATTERY_DIR / "models" / "battery_penn" / "model.keras")
    parser.add_argument("--powertrain-run", type=Path, default=POWERTRAIN_DIR / "models" / "rearhist_A_hist_s40")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to write battery_penn.npz and power_penn.npz")
    parser.add_argument("--verify", action="store_true", help="Compare exported arrays against RL/models/penn/*.npz")
    args = parser.parse_args()

    if args.output_dir is None and not args.verify:
        args.verify = True

    battery_arrays = build_battery_npz(args.battery_model)
    power_arrays = build_power_npz(args.powertrain_run)

    if args.verify:
        _verify_archive("battery_penn.npz", battery_arrays, RL_DIR / "models" / "penn" / "battery_penn.npz")
        _verify_archive("power_penn.npz", power_arrays, RL_DIR / "models" / "penn" / "power_penn.npz")

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        np.savez(args.output_dir / "battery_penn.npz", **battery_arrays)
        np.savez(args.output_dir / "power_penn.npz", **power_arrays)
        print(f"Wrote battery_penn.npz and power_penn.npz to {args.output_dir}")


if __name__ == "__main__":
    main()
