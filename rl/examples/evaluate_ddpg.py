"""Evaluate the released PENN-DDPG policies (seeds 40, 41, 42) against the expert baseline.

    python rl/examples/evaluate_ddpg.py --scenario low
    python rl/examples/evaluate_ddpg.py --scenario high

Runs the three released DDPG seeds, the expert rule-based controller and the
expert thermal rules combined with the per-second optimal torque split on the
standard test condition (-10 degC cold or 45 degC hot soak, SOC 0.70, 3,600 s
CLTC + WLTC cycle).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_DIR))
import evaluate  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="low", choices=("low", "high"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    runs = [str(RL_DIR / "models" / f"ddpg_{args.scenario}_s{s}") for s in (40, 41, 42)]
    out = args.output or (RL_DIR / "outputs" / f"eval_{args.scenario}")
    sys.argv = [
        "evaluate.py",
        "--scenario", args.scenario,
        "--run-dir", *runs,
        "--expert",
        "--baseline-split", "both",
        "--no-timeseries",
        "--output", str(out),
    ]
    evaluate.main()


if __name__ == "__main__":
    main()
