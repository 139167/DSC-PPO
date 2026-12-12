"""Numerical Opt. baseline: random search for one fixed, open-loop joint configuration.

Each candidate is a static joint target q* for the five arm joints (the gripper command is
left alone). The action provider moves the servo commands toward q* at the rate limit set
by the action scale and ignores the observation, so the baseline is "no feedback, one
configuration for every target". Candidates are evaluated on the validation split and the
one with the lowest mean final error is kept. The search stops when the common training
budget of env steps is used up, i.e. it consumes at most what PPO and the CEM consume.

    python experiments/train_numeric_optimization.py

Legacy note: the handoff version searched constant *actions* instead. Under the integrator
control law a constant nonzero action drifts its joint to a limit, so its candidates were
corners of the joint cube; ``--candidate-type constant_action`` reproduces that behaviour.
"""

import argparse
import platform
import time
from pathlib import Path

import mujoco
import numpy as np

from common import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SEED,
    DEFAULT_VAL_TARGETS,
    ROOT,
    TRAIN_ENV_STEP_BUDGET,
    evaluate_action_provider,
    write_csv,
    write_json,
)

OUTPUT_JSON = ROOT / "results" / "numeric_optimization_config.json"
OUTPUT_CSV = ROOT / "results" / "numeric_optimization_search.csv"
ARM_JOINTS = 5


def joint_target_provider(joint_target: np.ndarray, action_scale: float = 0.08):
    """Move the arm commands toward ``joint_target`` as fast as the action scale allows."""
    joint_target = np.asarray(joint_target, dtype=np.float64)

    def provider(obs):
        command = np.asarray(obs[12:18], dtype=np.float64)[:ARM_JOINTS]
        action = np.zeros(6, dtype=np.float64)
        action[:ARM_JOINTS] = np.clip((joint_target - command) / action_scale, -1.0, 1.0)
        return action

    return provider


def constant_action_provider(action: np.ndarray):
    return lambda _obs: np.asarray(action, dtype=np.float64)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-targets", default=DEFAULT_VAL_TARGETS)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--budget", type=int, default=TRAIN_ENV_STEP_BUDGET, help="env steps allowed for the search")
    parser.add_argument("--candidate-type", choices=["joint_target", "constant_action"], default="joint_target")
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--output", default=str(OUTPUT_JSON))
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.time()
    rng = np.random.default_rng(args.seed)
    model = mujoco.MjModel.from_xml_path(args.model_path)
    low = model.actuator_ctrlrange[:ARM_JOINTS, 0].astype(np.float64)
    high = model.actuator_ctrlrange[:ARM_JOINTS, 1].astype(np.float64)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    def sample_candidate():
        if args.candidate_type == "joint_target":
            return rng.uniform(low, high)
        return rng.uniform(-1.0, 1.0, size=6)

    def make_provider(candidate):
        if args.candidate_type == "joint_target":
            return joint_target_provider(candidate)
        return constant_action_provider(candidate)

    rows = []
    used = 0
    best = None
    # candidate 0 is the unoptimised configuration, i.e. the Original baseline
    candidates = [np.zeros(ARM_JOINTS) if args.candidate_type == "joint_target" else np.zeros(6)]
    while used < args.budget:
        if len(candidates) <= len(rows):
            candidates.append(sample_candidate())
        index = len(rows)
        candidate = candidates[index]
        summary, _ = evaluate_action_provider(
            method=f"numeric_candidate_{index}",
            train_disturbance="none",
            action_provider=make_provider(candidate),
            test_file=args.val_targets,
            model_path=args.model_path,
            seed=args.seed,
            settle_steps=args.settle_steps,
        )
        if used + summary["env_steps"] > args.budget:
            break  # the budget is exhausted; this candidate is not counted
        used += summary["env_steps"]
        rows.append(
            {
                "candidate": index,
                "mean_error_mm": summary["mean_error_mm"],
                "success_rate": summary["success_rate"],
                "max_error_mm": summary["max_error_mm"],
                "env_steps": summary["env_steps"],
                "parameters": candidate.tolist(),
            }
        )
        if best is None or summary["mean_error_mm"] < best["summary"]["mean_error_mm"]:
            best = {"index": index, "summary": summary, "parameters": candidate.tolist()}
        print(f"candidate {index}: mean_error_mm={summary['mean_error_mm']:.3f} success_rate={summary['success_rate']:.3f}")

    write_json(
        output,
        {
            "method": "Numerical Opt. (random search of a fixed open-loop configuration)",
            "candidate_type": args.candidate_type,
            "seed": args.seed,
            "budget_env_steps": args.budget,
            "env_steps_used": used,
            "candidates_evaluated": len(rows),
            "validation_targets": args.val_targets,
            "selection_metric": "validation mean_error_mm (lowest wins)",
            "validation_success_rate": best["summary"]["success_rate"],
            "validation_mean_error_mm": best["summary"]["mean_error_mm"],
            "best": {
                "index": best["index"],
                "score": best["summary"]["mean_error_mm"],
                # kept for the legacy evaluate_all_methods.py, which reads best["action"]
                "action": best["parameters"],
                "parameters": best["parameters"],
                "summary": best["summary"],
            },
            "wall_seconds": time.time() - started,
            "versions": {"python": platform.python_version(), "mujoco": mujoco.__version__, "numpy": np.__version__},
        },
    )
    write_csv(output.with_name("numeric_optimization_search.csv"), rows)
    print(f"wrote {output} and {output.with_name('numeric_optimization_search.csv')}")
    print(f"candidates evaluated: {len(rows)}, env steps used: {used}, best index {best['index']}")


if __name__ == "__main__":
    main()
