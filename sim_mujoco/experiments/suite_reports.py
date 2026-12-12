"""Aggregation of the suite's per-episode results into the CSV tables of the report.

Statistics convention (used by every table): one value per *training seed*, computed over
that seed's pooled episodes (3 evaluation seeds x 100 targets, or 1 x 100 when the
condition is deterministic), then mean and sample standard deviation over the training
seeds. The two baselines have no training seed, so they are reported as a single pooled
value without a standard deviation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import REGION_ORDER, ROOT, TRAIN_SEEDS

RESULTS = ROOT / "results"
# families that take part in the main tables; "cem_alt" only appears in the CEM table
MAIN_FAMILIES = ("baseline", "cem", "ppo")
GROUP = ["method", "family", "variant", "checkpoint", "seed", "condition", "scale", "sources"]
METRICS = [
    "success_rate",
    "mean_error_mm",
    "mean_success_error_mm",
    "median_error_mm",
    "p90_error_mm",
    "max_error_mm",
]
METHOD_ORDER = [
    "Original",
    "Numerical Opt.",
    "Same-Task CEM w/o Dist.",
    "Same-Task CEM w/ Dist.",
    "PPO w/o Dist.",
    "PPO w/ Dist.",
]
FAILURE_ORDER = [
    "joint_limit_reachability",
    "transient_overshoot_or_oscillation",
    "steady_state_bias",
    "slow_convergence_timeout",
    "divergence",
]
ABLATION_CONDITIONS = ["clean", "visual@1.0", "joint_zero_offset@1.0", "link_length_error@1.0", "exec_noise@1.0", "composite@1.0"]
ABLATION_LABELS = {
    "clean": "Clean",
    "visual@1.0": "Visual noise only",
    "joint_zero_offset@1.0": "Joint zero-offset only",
    "link_length_error@1.0": "Link-length error only",
    "exec_noise@1.0": "Control / initial noise only",
    "composite@1.0": "Composite (all sources)",
}


def order_methods(frame: pd.DataFrame) -> pd.DataFrame:
    rank = {method: index for index, method in enumerate(METHOD_ORDER)}
    keys = ["_rank"] + [column for column in ("scale", "condition") if column in frame.columns]
    return frame.assign(_rank=frame["method"].map(rank)).sort_values(keys).drop(columns="_rank")


def episode_metrics(frame: pd.DataFrame) -> dict:
    error = frame["error_mm"].astype(float)
    ok = frame["success"].astype(bool)
    return {
        "episodes": int(len(frame)),
        "successes": int(ok.sum()),
        "success_rate": float(ok.mean()),
        "mean_error_mm": float(error.mean()),
        "mean_success_error_mm": float(error[ok].mean()) if ok.any() else float("nan"),
        "median_error_mm": float(error.median()),
        "p90_error_mm": float(error.quantile(0.9)),
        "max_error_mm": float(error.max()),
    }


def per_seed_table(episodes: pd.DataFrame, checkpoint: str = "best", families=None) -> pd.DataFrame:
    """One row per (model, checkpoint, training seed, condition) with pooled episode metrics."""
    selected = episodes.copy() if checkpoint is None else episodes[episodes["checkpoint"] == checkpoint].copy()
    if families is not None:
        selected = selected[selected["family"].isin(families)]
    selected["seed"] = selected["train_seed"].astype("object").where(selected["train_seed"].notna(), "single")
    rows = []
    for keys, frame in selected.groupby(GROUP, sort=False, dropna=False):
        rows.append(dict(zip(GROUP, keys)) | episode_metrics(frame))
    return pd.DataFrame(rows)


def mean_std_table(per_seed: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """mean / std over training seeds (learned families) or a single pooled value (baselines)."""
    rows = []
    learned = per_seed[per_seed["family"].isin(["ppo", "cem"])]
    # dropna=False: the baselines have no variant, and must not vanish from the tables
    for keys, frame in learned.groupby(by, sort=False, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["n_seeds"] = int(frame["seed"].nunique())
        for metric in METRICS:
            row[metric] = float(frame[metric].mean())
            row[f"{metric}_std"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else float("nan")
        rows.append(row)
    for keys, frame in per_seed[per_seed["family"] == "baseline"].groupby(by, sort=False, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["n_seeds"] = 1
        for metric in METRICS:
            row[metric] = float(frame[metric].mean())
            row[f"{metric}_std"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def region_table(episodes: pd.DataFrame, checkpoint: str = "best") -> pd.DataFrame:
    """Success rate and mean error per workspace region, model and condition."""
    selected = episodes[episodes["checkpoint"] == checkpoint].copy()
    selected["seed"] = selected["train_seed"].astype("object").where(selected["train_seed"].notna(), "single")
    rows = []
    for (method, family, variant, checkpoint_, seed, condition, region), frame in selected.groupby(
        ["method", "family", "variant", "checkpoint", "seed", "condition", "target_region"], sort=False, dropna=False
    ):
        metrics = episode_metrics(frame)
        rows.append(
            {
                "method": method,
                "family": family,
                "variant": variant,
                "checkpoint": checkpoint_,
                "seed": seed,
                "condition": condition,
                "region": region,
                "episodes": metrics["episodes"],
                "success_rate": metrics["success_rate"],
                "mean_error_mm": metrics["mean_error_mm"],
            }
        )
    return pd.DataFrame(rows)


def failure_table(episodes: pd.DataFrame, scales=(0.0, 1.0, 1.5, 2.0), checkpoint: str = "best") -> pd.DataFrame:
    """Failure counts by class: share of all episodes and share within the failures."""
    selected = episodes[(episodes["checkpoint"] == checkpoint) & episodes["sources"].isin(["none", "visual_noise+joint_zero_offset+link_length_error+exec_noise"])]
    selected = selected[selected["scale"].isin(scales) & selected["family"].isin(["ppo", "cem"])].copy()
    selected["seed"] = selected["train_seed"].astype("object").where(selected["train_seed"].notna(), "single")
    rows = []
    group = ["method", "family", "variant", "seed", "scale"]
    for keys, frame in selected.groupby(group, sort=False, dropna=False):
        failed = frame[~frame["success"].astype(bool)]
        counts = failed["failure_category"].value_counts()
        for category in FAILURE_ORDER:
            count = int(counts.get(category, 0))
            rows.append(
                dict(zip(group, keys))
                | {
                    "failure_category": category,
                    "episodes": int(len(frame)),
                    "failures": int(len(failed)),
                    "count": count,
                    "share_of_episodes": count / len(frame),
                    "share_of_failures": count / len(failed) if len(failed) else float("nan"),
                }
            )
    per_seed = pd.DataFrame(rows)
    summary = []
    for (method, family, variant, scale), frame in per_seed.groupby(["method", "family", "variant", "scale"], sort=False):
        for category, part in frame.groupby("failure_category", sort=False):
            pooled_failures = int(part["failures"].sum())
            summary.append(
                {
                    "method": method,
                    "family": family,
                    "variant": variant,
                    "scale": scale,
                    "failure_category": category,
                    "n_seeds": int(part["seed"].nunique()),
                    "episodes_per_seed": float(part["episodes"].mean()),
                    "failures_per_seed": float(part["failures"].mean()),
                    "count_per_seed": float(part["count"].mean()),
                    "share_of_episodes": float(part["count"].sum() / part["episodes"].sum()),
                    "share_of_failures": float(part["count"].sum() / pooled_failures) if pooled_failures else float("nan"),
                }
            )
    return pd.DataFrame(summary)


def paired_comparison(episodes: pd.DataFrame, checkpoint: str = "best") -> pd.DataFrame:
    """Disturbance-trained minus disturbance-free policy of the same family and seed.

    Episodes are matched on (evaluation seed, target), so b counts the episodes only the
    disturbance-trained policy solved and c those only the disturbance-free one.
    """
    selected = episodes[(episodes["checkpoint"] == checkpoint) & episodes["family"].isin(["ppo", "cem"])]
    keys = ["family", "train_seed", "condition", "scale", "eval_seed", "target_id"]
    without = selected[selected["variant"] == "no_disturbance"][keys + ["success", "error_mm"]]
    with_ = selected[selected["variant"] == "with_disturbance"][keys + ["success", "error_mm"]]
    merged = without.merge(with_, on=keys, suffixes=("_without", "_with"))
    rows = []
    for (family, seed, condition, scale), frame in merged.groupby(["family", "train_seed", "condition", "scale"], sort=False):
        only_with = int((frame["success_with"].astype(bool) & ~frame["success_without"].astype(bool)).sum())
        only_without = int((~frame["success_with"].astype(bool) & frame["success_without"].astype(bool)).sum())
        rows.append(
            {
                "family": family,
                "seed": seed,
                "condition": condition,
                "scale": scale,
                "episodes": int(len(frame)),
                "success_rate_without": float(frame["success_without"].astype(bool).mean()),
                "success_rate_with": float(frame["success_with"].astype(bool).mean()),
                "success_rate_delta": float(frame["success_with"].astype(bool).mean() - frame["success_without"].astype(bool).mean()),
                "mean_error_without_mm": float(frame["error_mm_without"].mean()),
                "mean_error_with_mm": float(frame["error_mm_with"].mean()),
                "mean_error_delta_mm": float(frame["error_mm_with"].mean() - frame["error_mm_without"].mean()),
                "only_with_success": only_with,
                "only_without_success": only_without,
            }
        )
    return pd.DataFrame(rows)


def training_convergence(results_root: str | Path = RESULTS, grid_step: int = 2500, return_bin: int = 5000) -> pd.DataFrame:
    """Validation curves (PPO and CEM) and training returns (PPO) on a common step grid,
    mean and std over training seeds."""
    results_root = Path(results_root)
    long = []  # family, variant, seed, step, metric, value
    for variant in ("no_disturbance", "with_disturbance"):
        for seed in TRAIN_SEEDS:
            ppo = results_root / f"ppo_{variant}" / f"seed_{seed}"
            if (ppo / "val_log.csv").exists():
                val = pd.read_csv(ppo / "val_log.csv")
                for name, frame in val.groupby("condition"):
                    long.append(pd.DataFrame({"family": "ppo", "variant": variant, "seed": seed, "step": frame["timestep"],
                                              "metric": f"val_success_rate_{name}", "value": frame["success_rate"]}))
                    long.append(pd.DataFrame({"family": "ppo", "variant": variant, "seed": seed, "step": frame["timestep"],
                                              "metric": f"val_mean_error_mm_{name}", "value": frame["mean_error_mm"]}))
                episodes = pd.read_csv(ppo / "train_episodes.csv")
                binned = episodes.assign(bin=(episodes["timestep"] // return_bin) * return_bin)
                for step, frame in binned.groupby("bin"):
                    long.append(pd.DataFrame({"family": "ppo", "variant": variant, "seed": seed, "step": [int(step)],
                                              "metric": ["train_return"], "value": [float(frame["reward"].mean())]}))
            cem = results_root / f"cem_reaching_{variant}" / f"seed_{seed}"
            if (cem / "training_log.csv").exists():
                log = pd.read_csv(cem / "training_log.csv")
                for name in ("clean", "composite"):
                    long.append(pd.DataFrame({"family": "cem", "variant": variant, "seed": seed, "step": log["train_env_steps"],
                                              "metric": f"val_success_rate_{name}", "value": log[f"{name}_success_rate"]}))
                    long.append(pd.DataFrame({"family": "cem", "variant": variant, "seed": seed, "step": log["train_env_steps"],
                                              "metric": f"val_mean_error_mm_{name}", "value": log[f"{name}_mean_error_mm"]}))
                long.append(pd.DataFrame({"family": "cem", "variant": variant, "seed": seed, "step": log["train_env_steps"],
                                          "metric": ["population_best_return"] * len(log), "value": log["population_best_return"]}))
    if not long:
        return pd.DataFrame()
    long = pd.concat(long, ignore_index=True)
    max_step = int(long["step"].max())
    grid = np.arange(grid_step, max_step + 1, grid_step)
    rows = []
    for (family, variant, metric), frame in long.groupby(["family", "variant", "metric"], sort=False):
        frame = frame.sort_values("step")
        per_seed = []
        for seed, one in frame.groupby("seed"):
            # hold each logged value until the next one: a step function sampled on the grid
            per_seed.append(np.array([one[one["step"] <= step]["value"].iloc[-1] if (one["step"] <= step).any() else np.nan for step in grid]))
        values = np.vstack(per_seed)
        for index, step in enumerate(grid):
            rows.append(
                {
                    "family": family,
                    "variant": variant,
                    "metric": metric,
                    "step": int(step),
                    "mean": float(np.nanmean(values[:, index])),
                    "std": float(np.nanstd(values[:, index], ddof=1)),
                    "n_seeds": int(np.sum(~np.isnan(values[:, index]))),
                }
            )
    return pd.DataFrame(rows)


def cem_configuration_table(episodes: pd.DataFrame, results_root: str | Path = RESULTS) -> pd.DataFrame:
    """The planned CEM configuration against the alternative ones. Validation figures come
    from each run's own log; test figures are mean / std over the seeds of a configuration
    (the alternatives were trained on one seed)."""
    results_root = Path(results_root)
    selected = episodes[episodes["family"].isin(["cem", "cem_alt"]) & (episodes["checkpoint"] == "best")]
    rows = []
    for (family, variant, configuration), frame in selected.groupby(
        ["family", "variant", "configuration"], sort=False, dropna=False
    ):
        folder = results_root if family == "cem" else results_root / "cem_configurations" / str(configuration)
        runs = []
        for seed_folder in sorted((folder / f"cem_reaching_{variant}").glob("seed_*")):
            run = json.loads((seed_folder / "run_config.json").read_text(encoding="utf-8"))
            chosen = run["model_selection"]["checkpoints"][run["model_selection"]["select_on"]]
            runs.append(
                {
                    "generations": run["generations"],
                    "best_generation": chosen["best_generation"],
                    "val_success_rate": chosen["best_success_rate"],
                    "val_mean_error_mm": chosen["best_mean_error_mm"],
                    **{key: run[key] for key in ("policy_parameter_count", "features", "population_size", "train_batch_size")},
                    "smoothing_old_share": run.get("smoothing_old_share", 0.0),
                }
            )
        runs = pd.DataFrame(runs)
        row = {
            "configuration": "planned: pop 25 x 5 rollouts, plain update, full observation" if family == "cem" else str(configuration),
            "variant": variant,
            "seeds": int(len(runs)),
            "policy_parameters": int(runs["policy_parameter_count"].iloc[0]),
            "features": runs["features"].iloc[0],
            "population_size": int(runs["population_size"].iloc[0]),
            "train_batch_size": int(runs["train_batch_size"].iloc[0]),
            "smoothing_old_share": float(runs["smoothing_old_share"].iloc[0]),
            "generations": f"{int(runs['generations'].min())}-{int(runs['generations'].max())}" if len(runs) > 1 else int(runs["generations"].iloc[0]),
            "best_validation_generation": f"{int(runs['best_generation'].min())}-{int(runs['best_generation'].max())}" if len(runs) > 1 else int(runs["best_generation"].iloc[0]),
            "validation_success_rate": float(runs["val_success_rate"].mean()),
            "validation_success_rate_std": float(runs["val_success_rate"].std(ddof=1)) if len(runs) > 1 else float("nan"),
            "validation_mean_error_mm": float(runs["val_mean_error_mm"].mean()),
        }
        for condition in ("clean", "composite@1.0"):
            part = frame[frame["condition"] == condition]
            per_seed = part.groupby("train_seed").agg(rate=("success", "mean"), error=("error_mm", "mean"))
            row[f"test_{condition}_success_rate"] = float(per_seed["rate"].mean())
            row[f"test_{condition}_success_rate_std"] = float(per_seed["rate"].std(ddof=1)) if len(per_seed) > 1 else float("nan")
            row[f"test_{condition}_mean_error_mm"] = float(per_seed["error"].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["variant", "configuration"])


def training_budget_table(episodes: pd.DataFrame) -> pd.DataFrame:
    """Test metrics of the PPO snapshots, mean and std over training seeds."""
    snapshots = episodes[
        episodes["budget_label"].notna() & episodes["condition"].isin(["clean", "composite@1.0", "composite@2.0"])
    ].copy()
    group = ["method", "family", "variant", "train_seed", "budget_label", "condition"]
    rows = [dict(zip(group, keys)) | episode_metrics(frame) for keys, frame in snapshots.groupby(group, sort=False)]
    if not rows:
        # no snapshot was evaluated (training shorter than the snapshot interval)
        return pd.DataFrame(columns=["method", "variant", "budget_label", "condition", "n_seeds"]
                            + METRICS + [f"{metric}_std" for metric in METRICS])
    per_seed = pd.DataFrame(rows).rename(columns={"train_seed": "seed"})
    return mean_std_table(per_seed, ["method", "variant", "budget_label", "condition"]).sort_values(
        ["variant", "condition", "budget_label"]
    )


def run_config_table(results_root: str | Path = RESULTS) -> pd.DataFrame:
    """One row per training run with the facts the methods table of the report quotes."""
    rows = []
    for family, prefix in (("ppo", "ppo_"), ("cem", "cem_reaching_")):
        for variant in ("no_disturbance", "with_disturbance"):
            for seed in TRAIN_SEEDS:
                path = Path(results_root) / f"{prefix}{variant}" / f"seed_{seed}" / "run_config.json"
                if not path.exists():
                    continue
                config = json.loads(path.read_text(encoding="utf-8"))
                selection = config["model_selection"]
                row = {
                    "family": family,
                    "variant": variant,
                    "seed": seed,
                    "method": config["method"],
                    "train_disturbance": config["train_disturbance"],
                    "train_env_steps": config["train_env_steps"],
                    "validation_env_steps": selection["validation_env_steps"],
                    "select_on": selection["select_on"],
                    "generations": config.get("generations"),
                    "wall_seconds": config.get("wall_seconds"),
                }
                for name, item in selection["checkpoints"].items():
                    row[f"best_{name}_timestep"] = item.get("best_timestep", item.get("best_generation"))
                    row[f"best_{name}_success_rate"] = item.get("best_success_rate")
                    row[f"best_{name}_mean_error_mm"] = item.get("best_mean_error_mm")
                rows.append(row)
    return pd.DataFrame(rows)
