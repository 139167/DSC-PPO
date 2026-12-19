"""DEPRECATED legacy no-disturbance evaluation helper.

This script does not pass a disturbance configuration to ``evaluate_action_provider``;
``train_disturbance`` is only a grouping label. Do not use it for the expanded
manuscript's 0x/1.0x comparisons. Use ``evaluate_robustness_suite.py`` instead.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from common import DEFAULT_MODEL_PATH, DEFAULT_SEED, DEFAULT_TEST_TARGETS, DEFAULT_TRAIN_TARGETS, DEFAULT_VAL_TARGETS, ROOT, evaluate_action_provider


SUMMARY_FIELDS = [
    "method",
    "train_disturbance",
    "train_set",
    "val_set",
    "test_set",
    "success_rate",
    "mean_error_mm",
    "median_error_mm",
    "p90_error_mm",
    "max_error_mm",
    "std_error_mm",
    "failure_count",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-targets", default=DEFAULT_TRAIN_TARGETS)
    parser.add_argument("--val-targets", default=DEFAULT_VAL_TARGETS)
    parser.add_argument("--test-targets", default=DEFAULT_TEST_TARGETS)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--numeric-config", default=str(ROOT / "results" / "numeric_optimization_config.json"))
    parser.add_argument("--ppo-no-dist", default=str(ROOT / "results" / "ppo_no_disturbance" / "final_model.zip"))
    parser.add_argument("--ppo-with-dist", default=str(ROOT / "results" / "ppo_with_disturbance" / "final_model.zip"))
    parser.add_argument("--out-summary", default=str(ROOT / "results" / "baseline_ablation_summary.csv"))
    parser.add_argument("--out-per-target", default=str(ROOT / "results" / "per_target_results.csv"))
    return parser.parse_args()


def add_split_paths(row, args):
    row["train_set"] = args.train_targets
    row["val_set"] = args.val_targets
    row["test_set"] = args.test_targets
    return row


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evaluate_ppo(model_path, method, train_disturbance, args):
    model = PPO.load(str(model_path), env=None, device="cpu")
    return evaluate_action_provider(
        method=method,
        train_disturbance=train_disturbance,
        action_provider=lambda obs: model.predict(obs, deterministic=True)[0],
        test_file=args.test_targets,
        model_path=args.model_path,
        seed=args.seed,
        settle_steps=args.settle_steps,
        target_noise_std=0.0,
    )


def main():
    args = parse_args()
    summaries = []
    per_target_rows = []
    skipped = []

    summary, per_target = evaluate_action_provider(
        method="Original",
        train_disturbance="none",
        action_provider=lambda _obs: np.zeros(6, dtype=np.float32),
        test_file=args.test_targets,
        model_path=args.model_path,
        seed=args.seed,
        settle_steps=args.settle_steps,
        target_noise_std=0.0,
    )
    summaries.append(add_split_paths(summary, args))
    per_target_rows.extend(per_target)

    numeric_config = Path(args.numeric_config)
    if numeric_config.exists():
        payload = json.loads(numeric_config.read_text(encoding="utf-8"))
        action = np.asarray(payload["best"]["action"], dtype=np.float32)
        summary, per_target = evaluate_action_provider(
            method="Numerical Opt.",
            train_disturbance="none",
            action_provider=lambda _obs, fixed=action: fixed,
            test_file=args.test_targets,
            model_path=args.model_path,
            seed=args.seed,
            settle_steps=args.settle_steps,
            target_noise_std=0.0,
        )
        summaries.append(add_split_paths(summary, args))
        per_target_rows.extend(per_target)
    else:
        skipped.append(f"Numerical Opt. missing config: {numeric_config}")

    if Path(args.ppo_no_dist).exists():
        summary, per_target = evaluate_ppo(
            args.ppo_no_dist,
            "PPO w/o Dist.",
            "none",
            args,
        )
        summaries.append(add_split_paths(summary, args))
        per_target_rows.extend(per_target)
    else:
        skipped.append(f"PPO w/o Dist. missing model: {args.ppo_no_dist}")

    if Path(args.ppo_with_dist).exists():
        summary, per_target = evaluate_ppo(
            args.ppo_with_dist,
            "PPO w/ Dist.",
            "target_noise=0.005, control_noise=0.01, init_joint_noise=0.03",
            args,
        )
        summaries.append(add_split_paths(summary, args))
        per_target_rows.extend(per_target)
    else:
        skipped.append(f"PPO w/ Dist. missing model: {args.ppo_with_dist}")

    write_csv(args.out_summary, summaries, SUMMARY_FIELDS)
    write_csv(args.out_per_target, per_target_rows)
    if skipped:
        Path("results/evaluation_skipped.txt").write_text("\n".join(skipped) + "\n", encoding="utf-8")
    print(f"wrote {args.out_summary}")
    print(f"wrote {args.out_per_target}")
    if skipped:
        print("skipped:")
        for item in skipped:
            print(f"- {item}")


if __name__ == "__main__":
    main()
