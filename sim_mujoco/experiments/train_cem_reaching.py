"""Same-task CEM baseline: the cross-entropy method searching a linear reaching policy.

The CEM replaces the legacy grasp-and-lift baseline of ``cem_direct.py``, whose success
criterion (two-sided contact plus a 3 cm lift) was not comparable with the reaching task
PPO was trained on. Here the CEM optimises exactly what PPO optimises: a policy that maps
the same 21-dimensional observation to the same 6-dimensional position increment, scored by
the same reward in the same ``JetArmPureMujocoReachEnv`` with the same success criterion.

Policy: a = clip(W (s * scale) + b, -1, 1) with 21 x 6 + 6 = 132 parameters, searched by a
Gaussian distribution with elite re-estimation and elitism. The fitness of a candidate is
the mean episode return over a few training targets, i.e. the quantity PPO maximises.

Budget: the search stops when exactly TRAIN_ENV_STEP_BUDGET training env steps have been
consumed, counted the way PPO counts its timesteps. Checkpoint selection mirrors PPO's:
after every generation the distribution mean is validated on val_targets.csv and the best
validation checkpoint is kept.

    python experiments/train_cem_reaching.py --variant both --seeds 20260817 20260818 20260819
"""

from __future__ import annotations

import argparse
import os
import platform
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import stable_baselines3
import torch

from common import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SEED,
    DEFAULT_TRAIN_TARGETS,
    DEFAULT_VAL_TARGETS,
    ROOT,
    TRAIN_ENV_STEP_BUDGET,
    make_fixed_env,
    write_csv,
    write_json,
)
from pure_mujoco_env import DisturbanceConfig
from validation import build_validators, selection_key

VARIANTS = {
    "no_disturbance": {
        "method": "Same-Task CEM w/o Dist.",
        "log_name": "cem_reaching_no_disturbance",
        "train": DisturbanceConfig(0.0),
        "select_on": "clean",
    },
    "with_disturbance": {
        "method": "Same-Task CEM w/ Dist.",
        "log_name": "cem_reaching_with_disturbance",
        "train": DisturbanceConfig(1.0),
        "select_on": "composite",
    },
}

# Validation conditions, identical to those logged during PPO training.
VAL_CONDITIONS = {"clean": DisturbanceConfig(), "composite": DisturbanceConfig(1.0)}


class LinearReachPolicy:
    """a = clip(W (s * scale) + b, -1, 1): a linear feedback law on the scaled observation.

    ``feature_indices`` selects the observation entries the policy may use: the whole
    observation ("full", 21 x 6 + 6 = 132 parameters) or only the tracking error
    ("error", the last three entries, 3 x 6 + 6 = 24 parameters)."""

    def __init__(self, weights: np.ndarray, bias: np.ndarray, obs_scale: np.ndarray, feature_indices=None):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)
        self.obs_scale = np.asarray(obs_scale, dtype=np.float64)
        self.feature_indices = np.arange(len(self.obs_scale)) if feature_indices is None else np.asarray(feature_indices)

    @classmethod
    def from_theta(cls, theta, obs_scale, feature_indices=None):
        feature_indices = np.arange(len(obs_scale)) if feature_indices is None else np.asarray(feature_indices)
        theta = np.asarray(theta, dtype=np.float64)
        n_act = theta.size // (len(feature_indices) + 1)
        return cls(theta[: n_act * len(feature_indices)].reshape(n_act, len(feature_indices)), theta[n_act * len(feature_indices) :], obs_scale, feature_indices)

    def theta(self) -> np.ndarray:
        return np.concatenate([self.weights.ravel(), self.bias])

    def action(self, obs):
        features = np.asarray(obs, dtype=np.float64)[self.feature_indices] * self.obs_scale[self.feature_indices]
        return np.clip(self.weights @ features + self.bias, -1.0, 1.0)

    def to_dict(self) -> dict:
        return {
            "weights": self.weights.tolist(),
            "bias": self.bias.tolist(),
            "obs_scale": self.obs_scale.tolist(),
            "feature_indices": self.feature_indices.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict):
        return cls(np.asarray(payload["weights"]), np.asarray(payload["bias"]), np.asarray(payload["obs_scale"]), payload.get("feature_indices"))


# Observation entries a policy may use; the layout is target (3), tcp (3), joint angles (6),
# commands (6), error (3).
FEATURE_SETS = {"full": tuple(range(21)), "error": (18, 19, 20)}


def observation_scale(env) -> np.ndarray:
    """Positions and errors are used in units of 0.1 m, joint angles and commands in units
    of their own control range, so one CEM standard deviation means the same for every weight.
    Observation layout: target (3), tcp (3), joint angles (6), commands (6), error (3)."""
    joint = 1.0 / env.ctrl_high
    return np.concatenate([np.full(6, 10.0), joint, joint, np.full(3, 10.0)])


def select_elites(fitness, thetas, elite_count):
    """The ``elite_count`` candidates with the highest return (fitness is maximised):
    returns (elites, best theta, best fitness)."""
    fitness = np.asarray(fitness, dtype=np.float64)
    thetas = np.asarray(thetas)
    order = np.argsort(fitness)[::-1]
    return thetas[order[:elite_count]], thetas[order[0]].copy(), float(fitness[order[0]])


def update_distribution(mean, std, elites, min_std, smoothing):
    """Move the sampling distribution onto the elites.

    ``smoothing`` is the share of the previous distribution that is kept: 0 is the plain
    elite update of the original CEM (mean and std of the elite set), 0.3 is a common
    damping that slows the collapse of the std. The std never drops below ``min_std``.
    """
    elite_mean = elites.mean(axis=0)
    elite_std = np.maximum(elites.std(axis=0), min_std)
    mean = (1.0 - smoothing) * elite_mean + smoothing * mean
    std = np.maximum((1.0 - smoothing) * elite_std + smoothing * std, min_std)
    return mean, std


def train_cem(
    variant: str,
    seed: int,
    population_size: int = 25,
    elite_frac: float = 0.2,
    train_batch_size: int = 5,
    budget: int = TRAIN_ENV_STEP_BUDGET,
    init_std: float = 0.5,
    min_std: float = 0.03,
    smoothing: float = 0.0,
    features: str = "full",
    settle_steps: int = 20,
    max_steps: int = 80,
    model_path: str = DEFAULT_MODEL_PATH,
    train_targets: str = DEFAULT_TRAIN_TARGETS,
    val_targets: str = DEFAULT_VAL_TARGETS,
    results_root: str | Path | None = None,
) -> Path:
    """``smoothing`` is the share of the previous sampling distribution kept in the elite
    update (0 = plain update of the original CEM configuration, see update_distribution)."""
    spec = VARIANTS[variant]
    train_spec = spec["train"]
    output_dir = Path(results_root or ROOT / "results") / spec["log_name"] / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    env = make_fixed_env(
        target_file=train_targets,
        model_path=model_path,
        seed=0,
        disturbance_scale=train_spec.scale,
        use_visual_noise=train_spec.visual_noise,
        use_joint_zero_offset=train_spec.joint_zero_offset,
        use_link_length_error=train_spec.link_length_error,
        use_exec_noise=train_spec.exec_noise,
        settle_steps=settle_steps,
        max_steps=max_steps,
    )
    obs_scale = observation_scale(env)
    feature_indices = np.asarray(FEATURE_SETS[features])
    n_act = int(env.action_space.shape[0])
    dim = len(feature_indices) * n_act + n_act
    n_train = len(env.targets)
    elite_count = max(1, int(round(population_size * elite_frac)))
    validators = build_validators(
        VAL_CONDITIONS, target_file=val_targets, settle_steps=settle_steps, max_steps=max_steps
    )

    def make_policy(theta):
        return LinearReachPolicy.from_theta(theta, obs_scale, feature_indices)

    rng = np.random.default_rng(seed)
    mean = np.zeros(dim, dtype=np.float64)
    std = np.full(dim, init_std, dtype=np.float64)
    elite_theta = None
    elite_fitness = -np.inf
    used = 0  # training env steps consumed so far
    best = {}
    log_rows = []
    generation = 0
    started = time.time()

    def rollout(theta, target_index, episode_seed):
        """Episode return, or None when the budget ran out before the episode ended."""
        nonlocal used
        policy = make_policy(theta)
        obs, _ = env.reset(seed=int(episode_seed), options={"target_index": int(target_index)})
        done = False
        total = 0.0
        while not done:
            if used >= budget:
                return None
            obs, reward, terminated, truncated, _info = env.step(policy.action(obs))
            used += 1
            total += float(reward)
            done = bool(terminated or truncated)
        return total

    while used < budget:
        # common random numbers: every candidate of a generation sees the same episodes
        batch_indices = rng.choice(n_train, size=min(train_batch_size, n_train), replace=False)
        batch_seeds = rng.integers(0, 2**31 - 1, size=len(batch_indices))
        samples = rng.normal(mean, std, size=(population_size, dim))
        samples[0] = elite_theta if elite_theta is not None else mean
        samples = np.clip(samples, -3.0, 3.0)

        evaluated = []
        exhausted = False
        for theta in samples:
            returns = []
            for target_index, episode_seed in zip(batch_indices, batch_seeds):
                episode_return = rollout(theta, target_index, episode_seed)
                if episode_return is None:
                    exhausted = True
                    break
                returns.append(episode_return)
            if returns:
                evaluated.append((float(np.mean(returns)), theta.copy()))
            if exhausted:
                break
        if len(evaluated) < elite_count:
            break  # the cut generation is too small to update the distribution

        fitness = np.asarray([item[0] for item in evaluated])
        thetas = np.asarray([item[1] for item in evaluated])
        elites, best_theta, best_return = select_elites(fitness, thetas, elite_count)
        mean, std = update_distribution(mean, std, elites, min_std, smoothing)
        if best_return > elite_fitness:
            elite_fitness = best_return
            elite_theta = best_theta
        generation += 1

        # checkpoint selection: validate the distribution mean like a PPO checkpoint
        row = {
            "generation": generation,
            "train_env_steps": used,
            "population_best_return": best_return,
            "population_mean_return": float(np.mean(fitness)),
            "population_std": float(np.std(fitness)),
            "mean_std": float(np.mean(std)),
            "candidates_evaluated": len(evaluated),
        }
        for name, validator in validators.items():
            metrics = validator.run(make_policy(mean).action)
            key = selection_key(metrics)
            is_best = name not in best or key < best[name]["key"]
            if is_best:
                best[name] = {"key": key, "generation": generation}
                write_json(
                    output_dir / f"cem_policy_{name}.json",
                    {
                        "method": spec["method"],
                        "variant": variant,
                        "seed": int(seed),
                        "selected_on": name,
                        "generation": generation,
                        "train_env_steps_at_checkpoint": used,
                        "validation": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                        "policy": make_policy(mean).to_dict(),
                    },
                )
            row[f"{name}_success_rate"] = float(metrics["success_rate"])
            row[f"{name}_mean_error_mm"] = float(metrics["mean_error_mm"])
            row[f"{name}_is_best"] = is_best
        log_rows.append(row)

    env.close()
    for validator in validators.values():
        validator.env.close()
    write_csv(output_dir / "training_log.csv", log_rows)
    write_json(
        output_dir / "cem_policy_final.json",
        {"method": spec["method"], "variant": variant, "seed": int(seed), "generation": generation,
         "policy": make_policy(mean).to_dict()},
    )
    if spec["select_on"] in best:
        # the deployed CEM policy: best validation checkpoint under the training condition
        import shutil

        shutil.copyfile(output_dir / f"cem_policy_{spec['select_on']}.json", output_dir / "cem_policy.json")

    val_summary = {
        name: {
            "select": name == spec["select_on"],
            "best_generation": entry["generation"],
        }
        for name, entry in best.items()
    }
    for name in validators:
        rows = [row for row in log_rows if f"{name}_is_best" in row]
        if rows:
            best_row = [row for row in rows if row[f"{name}_is_best"]][-1]  # the last improvement wins
            val_summary[name].update(
                {
                    "best_success_rate": best_row[f"{name}_success_rate"],
                    "best_mean_error_mm": best_row[f"{name}_mean_error_mm"],
                    "final_success_rate": rows[-1][f"{name}_success_rate"],
                    "final_mean_error_mm": rows[-1][f"{name}_mean_error_mm"],
                }
            )
    write_json(
        output_dir / "run_config.json",
        {
            "method": spec["method"],
            "variant": variant,
            "seed": int(seed),
            "policy": "linear, a = clip(W (s * scale) + b, -1, 1)",
            "features": features,
            "policy_parameter_count": dim,
            "population_size": population_size,
            "elite_frac": elite_frac,
            "elite_count": elite_count,
            "train_batch_size": train_batch_size,
            "init_std": init_std,
            "min_std": min_std,
            "smoothing_old_share": smoothing,
            "fitness": "mean episode return over the batch targets (the PPO reward)",
            "budget_env_steps": int(budget),
            "train_env_steps": used,
            "generations": generation,
            "model_path": model_path,
            "train_targets": train_targets,
            "val_targets": val_targets,
            "train_disturbance": train_spec.label,
            "train_magnitudes": train_spec.magnitudes,
            "model_selection": {
                "rule": "highest validation success rate, lowest mean final error on ties",
                "select_on": spec["select_on"],
                "validation_env_steps": int(sum(validator.env_steps for validator in validators.values())),
                "checkpoints": val_summary,
            },
            "wall_seconds": time.time() - started,
            "versions": {
                "python": platform.python_version(),
                "mujoco": mujoco.__version__,
                "stable_baselines3": stable_baselines3.__version__,
                "gymnasium": gymnasium.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
        },
    )
    return output_dir


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["no_disturbance", "with_disturbance", "both"], default="both")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="single seed")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="several seeds, one run each")
    parser.add_argument("--population-size", type=int, default=25)
    parser.add_argument("--elite-frac", type=float, default=0.2)
    parser.add_argument("--train-batch-size", type=int, default=5)
    parser.add_argument("--budget", type=int, default=TRAIN_ENV_STEP_BUDGET, help="training env steps")
    parser.add_argument("--init-std", type=float, default=0.5)
    parser.add_argument("--min-std", type=float, default=0.03)
    parser.add_argument("--smoothing", type=float, default=0.0, help="share of the previous distribution kept in the elite update (0 = plain)")
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="full")
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(int(os.environ.get("JETARM_TORCH_THREADS", "1")))
    variants = ["no_disturbance", "with_disturbance"] if args.variant == "both" else [args.variant]
    for seed in args.seeds if args.seeds else [args.seed]:
        for variant in variants:
            output_dir = train_cem(
                variant,
                seed,
                population_size=args.population_size,
                elite_frac=args.elite_frac,
                train_batch_size=args.train_batch_size,
                budget=args.budget,
                init_std=args.init_std,
                min_std=args.min_std,
                smoothing=args.smoothing,
                features=args.features,
                settle_steps=args.settle_steps,
                max_steps=args.max_steps,
                model_path=args.model_path,
                results_root=args.results_root,
            )
            print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
