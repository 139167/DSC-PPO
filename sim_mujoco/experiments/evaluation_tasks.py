"""Model registry and single-job runner of the robustness suite (evaluate_robustness_suite.py).

Every learned method is represented by one entry per (variant, training seed, checkpoint).
A job evaluates one entry under one disturbance condition for one evaluation seed on the
whole test split; because an episode's disturbances depend only on (eval seed, target),
all entries face identical episodes and can be compared pairwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import DEFAULT_TEST_TARGETS, EVAL_SEEDS, ROOT, TRAIN_SEEDS, evaluate_action_provider
from pure_mujoco_env import DisturbanceConfig, condition

RESULTS = ROOT / "results"
LEARNED = {
    # family: (results folder prefix, method label)
    "cem": ("cem_reaching_", "Same-Task CEM"),
    "ppo": ("ppo_", "PPO"),
}
VARIANTS = (("no_disturbance", "w/o Dist."), ("with_disturbance", "w/ Dist."))
# other validation condition than the one a variant is selected by
OTHER_CONDITION = {"no_disturbance": "composite", "with_disturbance": "clean"}
# snapshot steps compared in the training-budget table
SNAPSHOT_STEPS = (100_000, 200_000, 300_000, 400_000)


def build_provider(entry: dict):
    """Return action_provider(obs) -> action for a registry entry."""
    kind = entry["kind"]
    if kind == "zero":
        return lambda _obs: np.zeros(6, dtype=np.float32)
    if kind == "numeric":
        from train_numeric_optimization import constant_action_provider, joint_target_provider

        parameters = np.asarray(entry["parameters"], dtype=np.float64)
        if entry["candidate_type"] == "joint_target":
            return joint_target_provider(parameters)
        return constant_action_provider(parameters)
    if kind == "cem":
        from train_cem_reaching import LinearReachPolicy

        policy = LinearReachPolicy.from_dict(json.loads(Path(entry["path"]).read_text(encoding="utf-8"))["policy"])
        return policy.action
    if kind == "ppo":
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        model = PPO.load(entry["path"], device="cpu")
        return lambda obs: model.predict(obs, deterministic=True)[0]
    raise ValueError(kind)


def _entry(method, family, variant, seed, checkpoint, kind, **extra) -> dict:
    return {
        "method": method,
        "family": family,
        "variant": variant,
        "seed": seed,
        "checkpoint": checkpoint,
        "kind": kind,
        **extra,
    }


def model_entries(results_root: str | Path = RESULTS, extra_checkpoints: bool = True) -> list[dict]:
    """All models found under ``results_root``: two baselines plus, for each learned family,
    the selected checkpoint of every (variant, seed) and optionally its alternates."""
    results_root = Path(results_root)
    # the baselines have a single policy, filed under the "best" checkpoint like the others
    entries = [_entry("Original", "baseline", None, None, "best", "zero")]
    numeric = results_root / "numeric_optimization_config.json"
    if numeric.exists():
        config = json.loads(numeric.read_text(encoding="utf-8"))
        entries.append(
            _entry(
                "Numerical Opt.",
                "baseline",
                None,
                None,
                "best",
                "numeric",
                parameters=config["best"]["parameters"],
                candidate_type=config["candidate_type"],
            )
        )
    for family, (prefix, label) in LEARNED.items():
        for variant, suffix in VARIANTS:
            for seed in TRAIN_SEEDS:
                folder = results_root / f"{prefix}{variant}" / f"seed_{seed}"
                if family == "cem":
                    files = {"best": folder / "cem_policy.json", "final": folder / "cem_policy_final.json",
                             "alternate": folder / f"cem_policy_{OTHER_CONDITION[variant]}.json"}
                else:
                    files = {"best": folder / "best_model.zip", "final": folder / "final_model.zip",
                             "alternate": folder / f"best_model_{OTHER_CONDITION[variant]}.zip"}
                if not files["best"].exists():
                    continue
                for checkpoint, path in files.items():
                    if checkpoint != "best" and not extra_checkpoints:
                        continue
                    if path.exists():
                        entries.append(_entry(f"{label} {suffix}", family, variant, seed, checkpoint, family, path=str(path)))
    return entries


def supplementary_cem_entries(results_root: str | Path = RESULTS) -> list[dict]:
    """Alternative CEM configurations (population x rollouts, parameterisation), each trained
    on one seed; they only take part in the configuration-sensitivity table."""
    entries = []
    for folder in sorted((Path(results_root) / "cem_configurations").glob("*")):
        for variant, _ in VARIANTS:
            path = folder / f"cem_reaching_{variant}" / f"seed_{TRAIN_SEEDS[0]}" / "cem_policy.json"
            if path.exists():
                entries.append(
                    _entry(
                        f"CEM [{folder.name}]",
                        "cem_alt",
                        variant,
                        TRAIN_SEEDS[0],
                        "best",
                        "cem",
                        path=str(path),
                        configuration=folder.name,
                    )
                )
    return entries


def snapshot_entries(results_root: str | Path = RESULTS) -> list[dict]:
    """PPO snapshots near SNAPSHOT_STEPS of every (variant, seed): the training-budget table."""
    results_root = Path(results_root)
    entries = []
    for variant, suffix in VARIANTS:
        for seed in TRAIN_SEEDS:
            folder = results_root / f"ppo_{variant}" / f"seed_{seed}"
            snapshots = sorted(folder.glob("snapshot_*.zip")) if folder.exists() else []
            for step in SNAPSHOT_STEPS:
                if snapshots:
                    nearest = min(snapshots, key=lambda path: abs(int(path.stem.split("_")[1]) - step))
                    entries.append(
                        _entry(
                            f"PPO {suffix}",
                            "ppo",
                            variant,
                            seed,
                            f"snapshot_{int(nearest.stem.split('_')[1])}",
                            "ppo",
                            path=str(nearest),
                            budget_label=step,
                        )
                    )
    return entries


def suite_conditions() -> dict[str, DisturbanceConfig]:
    """Clean, the composite sweep and the single-source conditions of the ablation."""
    conditions = {"clean": DisturbanceConfig()}
    for scale in (0.5, 1.0, 1.5, 2.0):
        conditions[f"composite@{scale:.1f}"] = condition("composite", scale)
    for scale in (1.0, 1.5):
        for name in ("visual", "joint_zero_offset", "link_length_error", "exec_noise"):
            conditions[f"{name}@{scale:.1f}"] = condition(name, scale)
    return conditions


def build_jobs(entries: list[dict], conditions: dict[str, DisturbanceConfig], eval_seeds=EVAL_SEEDS) -> list[dict]:
    """One job per (entry, condition, evaluation seed); the clean condition has no
    randomness, so it is run once."""
    jobs = []
    for entry in entries:
        for label, spec in conditions.items():
            seeds = (eval_seeds[0],) if spec.scale <= 0.0 else tuple(eval_seeds)
            for eval_seed in seeds:
                jobs.append({"entry": entry, "condition": label, "spec": spec, "eval_seed": int(eval_seed)})
    return jobs


def run_job(job: dict) -> list[dict]:
    """Evaluate one entry under one condition for one evaluation seed; returns episode rows."""
    entry, spec = job["entry"], job["spec"]
    summary, rows = evaluate_action_provider(
        method=entry["method"],
        train_disturbance=str(entry["variant"]),
        action_provider=build_provider(entry),
        test_file=DEFAULT_TEST_TARGETS,
        seed=job["eval_seed"],
        disturbance_scale=spec.scale,
        use_visual_noise=spec.visual_noise,
        use_joint_zero_offset=spec.joint_zero_offset,
        use_link_length_error=spec.link_length_error,
        use_exec_noise=spec.exec_noise,
    )
    for row in rows:
        row.update(
            {
                "family": entry["family"],
                "variant": entry["variant"],
                "train_seed": entry["seed"],
                "checkpoint": entry["checkpoint"],
                "budget_label": entry.get("budget_label"),
                "configuration": entry.get("configuration"),
                "condition": job["condition"],
                "scale": spec.scale,
                "sources": "+".join(spec.active_sources) or "none",
                "eval_seed": job["eval_seed"],
            }
        )
    return rows
