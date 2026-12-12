"""Does training longer than the common budget change the conclusions? (supplementary)

    python experiments/extended_budget_check.py

Two single-seed runs (20260817) of the two PPO variants were trained to 800,000 steps with
the same settings as the main runs and snapshotted every 100,000 steps. This evaluates the
snapshots from 300,000 steps on, on the test split under the clean, 1.0x and 2.0x composite
conditions, and writes results/extended_budget_snapshots.csv. It backs the statement that the
400,000-step budget lies on the plateau; it takes no part in the main tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import EVAL_SEEDS
from evaluation_tasks import RESULTS, run_job
from pure_mujoco_env import DisturbanceConfig, condition

EXTENDED = RESULTS / "extended_budget"
RUNS = {
    "no_disturbance": EXTENDED / "ppo_no_disturbance_seed_20260817",
    "with_disturbance": EXTENDED / "ppo_with_disturbance_seed_20260817",
}
FIRST_SNAPSHOT = 300_000
CONDITIONS = {"clean": DisturbanceConfig(), "composite@1.0": condition("composite", 1.0), "composite@2.0": condition("composite", 2.0)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(RESULTS / "extended_budget_snapshots.csv"))
    args = parser.parse_args()

    rows = []
    for variant, folder in RUNS.items():
        for path in sorted(folder.glob("snapshot_*.zip")):
            step = int(path.stem.split("_")[1])
            if step < FIRST_SNAPSHOT:
                continue
            entry = {"method": "PPO", "family": "ppo", "variant": variant, "seed": 20260817, "checkpoint": path.stem, "kind": "ppo", "path": str(path)}
            for label, spec in CONDITIONS.items():
                for eval_seed in ((EVAL_SEEDS[0],) if spec.scale <= 0.0 else EVAL_SEEDS):
                    rows += run_job({"entry": entry, "spec": spec, "condition": label, "eval_seed": eval_seed})
    episodes = pd.DataFrame(rows)
    summary = (
        episodes.groupby(["variant", "checkpoint", "condition"])
        .agg(train_env_steps=("checkpoint", lambda tags: int(tags.iloc[0].split("_")[1])),
             episodes=("success", "size"), success_rate=("success", "mean"), mean_error_mm=("error_mm", "mean"))
        .reset_index()
        .sort_values(["variant", "condition", "train_env_steps"])
    )
    summary.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(summary)} rows from {len(episodes)} episodes)")
    for (variant, cond), part in summary.groupby(["variant", "condition"]):
        print(f"  {variant:16s} {cond:14s} " + "  ".join(f"{int(r.train_env_steps / 1000)}k={r.success_rate * 100:.1f}%" for r in part.itertuples()))


if __name__ == "__main__":
    main()
