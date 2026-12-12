"""Robustness evaluation suite: experiments A-E of the revision in one command.

    python experiments/evaluate_robustness_suite.py [--workers 12] [--reuse]

Loads every trained model (the selected checkpoint per seed, plus the alternate and final
checkpoints and the training snapshots of PPO), evaluates them on ``test_targets_100.csv``
under the clean condition, the composite 0-2x sweep and the single-source conditions, and
writes to results/:

  suite_per_episode.csv              every episode with its diagnostics
  main_baseline_comparison.csv       A  all methods at 0x and 1.0x (main_baseline_per_seed.csv)
  robustness_curve_summary.csv       B  success rate / error against the disturbance scale
  single_vs_composite_ablation.csv   C  six conditions at 1.0x and 1.5x
  failure_breakdown.csv              D  failure classes at 0x / 1.0x / 1.5x
  region_success.csv                 D  success rate per workspace region
  paired_comparison.csv                 disturbance-trained minus disturbance-free, per seed
  checkpoint_sensitivity.csv            selected / alternate / final checkpoint
  cem_configuration_sensitivity.csv     supplementary: planned CEM vs alternative CEM settings
  training_budget_snapshots.csv      E  PPO snapshots at 100k .. 400k steps
  training_convergence.csv           E  validation and training curves per step
  training_runs.csv                  facts of every training run

The test split is touched here and only here.
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import DISTURBANCE_SCALES, EVAL_SEEDS, ROOT, TRAIN_SEEDS
from evaluation_tasks import (
    RESULTS,
    build_jobs,
    model_entries,
    run_job,
    snapshot_entries,
    suite_conditions,
    supplementary_cem_entries,
)
from suite_reports import (
    ABLATION_CONDITIONS,
    MAIN_FAMILIES,
    cem_configuration_table,
    failure_table,
    mean_std_table,
    order_methods,
    paired_comparison,
    per_seed_table,
    region_table,
    training_budget_table,
    training_convergence,
    run_config_table,
)

SWEEP_CONDITIONS = ["clean"] + [f"composite@{scale:.1f}" for scale in DISTURBANCE_SCALES[1:]]
MAIN_CONDITIONS = ["clean", "composite@1.0"]


def evaluate_all(workers: int) -> pd.DataFrame:
    conditions = suite_conditions()
    main_conditions = {name: conditions[name] for name in MAIN_CONDITIONS}
    snapshot_conditions = {name: conditions[name] for name in ["clean", "composite@1.0", "composite@2.0"]}

    entries = model_entries()
    selected = [entry for entry in entries if entry["checkpoint"] == "best"]
    alternates = [entry for entry in entries if entry["checkpoint"] in ("alternate", "final")]
    missing = [
        f"{family}/{variant}/seed_{seed}"
        for family, prefix in (("cem", "cem_reaching_"), ("ppo", "ppo_"))
        for variant in ("no_disturbance", "with_disturbance")
        for seed in TRAIN_SEEDS
        if not any(entry["family"] == family and entry["variant"] == variant and entry["seed"] == seed for entry in selected)
    ]
    if missing:
        raise SystemExit(f"missing selected checkpoints: {missing}")

    jobs = (
        build_jobs(selected, conditions)
        + build_jobs(alternates, main_conditions)
        + build_jobs(snapshot_entries(), snapshot_conditions)
        + build_jobs(supplementary_cem_entries(), main_conditions)
    )
    print(f"{len(selected)} selected models, {len(alternates)} alternate/final checkpoints, {len(jobs)} jobs on {workers} workers")
    rows = []
    started = time.time()
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        for index, result in enumerate(pool.imap_unordered(run_job, jobs, chunksize=2), start=1):
            rows.extend(result)
            if index % 50 == 0 or index == len(jobs):
                print(f"  {index}/{len(jobs)} jobs, {len(rows)} episodes, {time.time() - started:.0f} s")
    return pd.DataFrame(rows)


def add_reachability(episodes: pd.DataFrame) -> pd.DataFrame:
    audit = RESULTS / "environment_audit_reachability.csv"
    if not audit.exists():
        return episodes
    reachability = pd.read_csv(audit)
    reachability = reachability[reachability["split"] == "test"][["target_id", "reachability", "limit_margin_deg"]]
    return episodes.merge(reachability, on="target_id", how="left")


def write_reports(episodes: pd.DataFrame, results_root: Path = RESULTS) -> None:
    main_episodes = episodes[episodes["family"].isin(MAIN_FAMILIES)]
    per_seed = per_seed_table(main_episodes, "best")

    # A: main table at 0x and 1.0x
    main = mean_std_table(per_seed, ["method", "family", "variant", "condition", "scale"])
    order_methods(main[main["condition"].isin(MAIN_CONDITIONS)]).to_csv(results_root / "main_baseline_comparison.csv", index=False)
    per_seed[per_seed["condition"].isin(MAIN_CONDITIONS)].to_csv(results_root / "main_baseline_per_seed.csv", index=False)

    # B: robustness curves
    order_methods(main[main["condition"].isin(SWEEP_CONDITIONS)]).to_csv(results_root / "robustness_curve_summary.csv", index=False)
    paired_comparison(main_episodes).to_csv(results_root / "paired_comparison.csv", index=False)

    # C: single-source versus composite
    order_methods(main[main["condition"].isin(ABLATION_CONDITIONS + [name.replace("@1.0", "@1.5") for name in ABLATION_CONDITIONS[1:]])]).to_csv(
        results_root / "single_vs_composite_ablation.csv", index=False
    )

    # D: failure classes and workspace regions
    failure_table(main_episodes).to_csv(results_root / "failure_breakdown.csv", index=False)
    regions = region_table(main_episodes)
    region_summary = []
    for (method, family, variant, condition, region), frame in regions.groupby(["method", "family", "variant", "condition", "region"], sort=False, dropna=False):
        region_summary.append(
            {
                "method": method,
                "family": family,
                "variant": variant,
                "condition": condition,
                # "clean" is 0x; every other condition carries its scale in its name
                "scale": float(condition.split("@")[1]) if "@" in condition else 0.0,
                "region": region,
                "n_seeds": int(frame["seed"].nunique()),
                "episodes_per_seed": float(frame["episodes"].mean()),
                "success_rate": float(frame["success_rate"].mean()),
                "success_rate_std": float(frame["success_rate"].std(ddof=1)) if len(frame) > 1 else float("nan"),
                "mean_error_mm": float(frame["mean_error_mm"].mean()),
            }
        )
    order_methods(pd.DataFrame(region_summary)).to_csv(results_root / "region_success.csv", index=False)

    # checkpoint sensitivity: selected vs alternate validation rule vs final policy
    sensitivity = per_seed_table(main_episodes, checkpoint=None)
    sensitivity = sensitivity[sensitivity["condition"].isin(MAIN_CONDITIONS)]
    mean_std_table(sensitivity, ["method", "family", "variant", "checkpoint", "condition"]).to_csv(
        results_root / "checkpoint_sensitivity.csv", index=False
    )

    # CEM: planned configuration against the alternative ones (supplementary)
    cem_configuration_table(episodes, results_root).to_csv(results_root / "cem_configuration_sensitivity.csv", index=False)

    # E: training budget snapshots and convergence curves
    training_budget_table(episodes).to_csv(results_root / "training_budget_snapshots.csv", index=False)
    training_convergence(results_root).to_csv(results_root / "training_convergence.csv", index=False)
    run_config_table(results_root).to_csv(results_root / "training_runs.csv", index=False)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(12, (multiprocessing.cpu_count() or 2) - 2)))
    parser.add_argument("--reuse", action="store_true", help="reuse suite_per_episode.csv, only rebuild the tables")
    parser.add_argument("--results-root", default=str(RESULTS))
    return parser.parse_args()


def main():
    args = parse_args()
    results_root = Path(args.results_root)
    episodes_path = results_root / "suite_per_episode.csv"
    if args.reuse and episodes_path.exists():
        episodes = pd.read_csv(episodes_path, low_memory=False)
    else:
        episodes = add_reachability(evaluate_all(args.workers))
        episodes.to_csv(episodes_path, index=False)
        print(f"wrote {episodes_path} ({len(episodes)} episodes)")
    write_reports(episodes, results_root)
    print(f"wrote report tables to {results_root}")


if __name__ == "__main__":
    main()
