"""Shared PPO training routine of the two variants (without / with disturbance).

Each run trains a 21 -> 6 closed-loop reaching policy with the hyper-parameters of the
original project, validates it on ``val_targets.csv`` every ``eval_freq`` steps under the
clean and under the 1.0x composite condition, and keeps the checkpoint with the best
validation success rate (mean final error as the tie-break) under the condition the variant
was trained for: clean for PPO w/o Dist., 1.0x composite for PPO w/ Dist. The best
checkpoint of the other condition is kept as well (``best_model_<condition>.zip``), so the
sensitivity to that choice can be checked. The test split is never touched here.
"""

from __future__ import annotations

import platform
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from common import (
    DEFAULT_MODEL_PATH,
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

# The two PPO variants. ``train`` is the disturbance the policy is trained under and
# ``select_on`` the validation condition its checkpoint is selected by.
VARIANTS = {
    "no_disturbance": {
        "method": "PPO w/o Dist.",
        "log_name": "ppo_no_disturbance",
        "train": DisturbanceConfig(0.0),
        "select_on": "clean",
    },
    "with_disturbance": {
        "method": "PPO w/ Dist.",
        "log_name": "ppo_with_disturbance",
        "train": DisturbanceConfig(1.0),
        "select_on": "composite",
    },
}

# Validation conditions logged during training; identical for both variants.
VAL_CONDITIONS = {"clean": DisturbanceConfig(), "composite": DisturbanceConfig(1.0)}

PPO_KWARGS = dict(
    n_steps=256,
    batch_size=256,
    n_epochs=8,
    gamma=0.95,
    learning_rate=3e-4,
    clip_range=0.2,
)


class ValModelSelectionCallback(BaseCallback):
    """Periodic validation plus best-checkpoint selection, in the manner of EvalCallback.

    Besides the validation log it records every training episode (return, final error,
    success, failure class), which is what the reward-convergence figure is drawn from.
    """

    def __init__(self, validators: dict, select_on: str, eval_freq: int, output_dir: Path, snapshot_freq: int = 0):
        super().__init__()
        self.validators = validators
        self.select_on = select_on
        self.eval_freq = int(eval_freq)
        self.output_dir = Path(output_dir)
        self.snapshot_freq = int(snapshot_freq)
        self._next_eval = self.eval_freq
        self._next_snapshot = self.snapshot_freq
        self._last_eval_timestep = None
        self.val_rows = []
        self.episode_rows = []
        self.best = {}
        self.snapshots = []

    def _policy(self, obs):
        return self.model.predict(obs, deterministic=True)[0]

    def _on_step(self):
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is not None and infos is not None and dones[0]:
            info = infos[0]
            episode = info.get("episode")
            if episode is not None:
                self.episode_rows.append(
                    {
                        "timestep": int(self.num_timesteps),
                        "reward": float(episode["r"]),
                        "length": int(episode["l"]),
                        "final_error_mm": float(info["final_error_mm"]),
                        "min_error_mm": float(info["min_error_mm"]),
                        "success": bool(info["success"]),
                        "hit_joint_limit": bool(info["hit_joint_limit"]),
                        "target_region": info["target_region"],
                        "failure_category": info["failure_category"],
                        "disturbance": info["disturbance"],
                    }
                )
        if self.num_timesteps >= self._next_eval:
            self._next_eval += self.eval_freq
            self.evaluate()
        if self.snapshot_freq and self.num_timesteps >= self._next_snapshot:
            # periodic snapshots show what a shorter training budget would have produced
            self.model.save(str(self.output_dir / f"snapshot_{int(self.num_timesteps):09d}.zip"))
            self.snapshots.append(int(self.num_timesteps))
            self._next_snapshot += self.snapshot_freq
        return True

    def _on_training_end(self):
        # the last policy must take part in the selection even if it is off the eval grid
        self.evaluate(final=True)
        write_csv(self.output_dir / "val_log.csv", self.val_rows)
        write_csv(self.output_dir / "train_episodes.csv", self.episode_rows)

    def evaluate(self, final: bool = False):
        timestep = int(self.num_timesteps)
        if timestep == self._last_eval_timestep:
            return
        self._last_eval_timestep = timestep
        for name, validator in self.validators.items():
            metrics = validator.run(self._policy)
            row = {
                "timestep": timestep,
                "condition": name,
                "disturbance": validator.disturbance.label,
                "select": name == self.select_on,
                "final": final,
                "episodes": int(metrics["episodes"]),
                "success_rate": float(metrics["success_rate"]),
                "mean_error_mm": float(metrics["mean_error_mm"]),
                "mean_success_error_mm": float(metrics["mean_success_error_mm"]),
                "median_error_mm": float(metrics["median_error_mm"]),
                "p90_error_mm": float(metrics["p90_error_mm"]),
                "max_error_mm": float(metrics["max_error_mm"]),
                "is_best": False,
            }
            key = selection_key(metrics)
            if name not in self.best or key < self.best[name]["key"]:
                self.best[name] = {"key": key, "timestep": timestep}
                self.model.save(str(self.output_dir / f"best_model_{name}.zip"))
                if name == self.select_on:
                    self.model.save(str(self.output_dir / "best_model.zip"))
                row["is_best"] = True
            self.val_rows.append(row)


def ppo_hyperparameters(model) -> dict:
    policy = model.policy

    def schedule(value):
        return float(value(1.0)) if callable(value) else float(value)

    net_arch = getattr(policy, "net_arch", None)
    if isinstance(net_arch, dict):
        net_arch = {key: [int(unit) for unit in value] for key, value in net_arch.items()}
    elif net_arch is not None:
        net_arch = [int(unit) for unit in net_arch]
    return {
        "algorithm": "PPO",
        "policy_class": type(policy).__name__,
        "observation_dim": int(model.observation_space.shape[0]),
        "action_dim": int(model.action_space.shape[0]),
        "n_steps": int(model.n_steps),
        "batch_size": int(model.batch_size),
        "n_epochs": int(model.n_epochs),
        "gamma": float(model.gamma),
        "gae_lambda": float(model.gae_lambda),
        "clip_range": schedule(model.clip_range),
        "learning_rate": schedule(model.learning_rate),
        "ent_coef": float(model.ent_coef),
        "vf_coef": float(model.vf_coef),
        "max_grad_norm": float(model.max_grad_norm),
        "normalize_advantage": bool(model.normalize_advantage),
        "ortho_init": bool(getattr(policy, "ortho_init", True)),
        "log_std_init": float(getattr(policy, "log_std_init", 0.0)),
        "net_arch": net_arch,
        "activation_fn": policy.activation_fn.__name__,
        "share_features_extractor": bool(getattr(policy, "share_features_extractor", False)),
        "policy_parameter_count": int(sum(parameter.numel() for parameter in policy.parameters())),
    }


def train_ppo(
    variant: str,
    seed: int,
    total_timesteps: int = TRAIN_ENV_STEP_BUDGET,
    eval_freq: int = 2500,
    settle_steps: int = 20,
    max_steps: int = 80,
    model_path: str = DEFAULT_MODEL_PATH,
    train_targets: str = DEFAULT_TRAIN_TARGETS,
    val_targets: str = DEFAULT_VAL_TARGETS,
    results_root: str | Path | None = None,
    verbose: int = 0,
    ppo_overrides: dict | None = None,
    snapshot_freq: int = 0,
) -> Path:
    """``ppo_overrides`` replaces individual entries of ``PPO_KWARGS`` (e.g. a different
    ``log_std_init`` or ``ent_coef``); everything is recorded in run_config.json. A
    ``snapshot_freq`` > 0 also saves the policy every that many steps."""
    spec = VARIANTS[variant]
    output_dir = Path(results_root or ROOT / "results") / spec["log_name"] / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    train_spec = spec["train"]

    def factory():
        env = make_fixed_env(
            target_file=train_targets,
            model_path=model_path,
            seed=seed,
            disturbance_scale=train_spec.scale,
            use_visual_noise=train_spec.visual_noise,
            use_joint_zero_offset=train_spec.joint_zero_offset,
            use_link_length_error=train_spec.link_length_error,
            use_exec_noise=train_spec.exec_noise,
            settle_steps=settle_steps,
            max_steps=max_steps,
        )
        return Monitor(env, filename=str(output_dir / "train.monitor.csv"))

    env = DummyVecEnv([factory])
    ppo_kwargs = {**PPO_KWARGS, **(ppo_overrides or {})}
    policy_keys = ("log_std_init", "net_arch", "ortho_init", "activation_fn", "share_features_extractor")
    policy_kwargs = {key: ppo_kwargs.pop(key) for key in list(ppo_kwargs) if key in policy_keys}
    model = PPO(
        "MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, policy_kwargs=policy_kwargs or None, **ppo_kwargs
    )
    validators = build_validators(VAL_CONDITIONS, target_file=val_targets, settle_steps=settle_steps, max_steps=max_steps)
    callback = ValModelSelectionCallback(
        validators, spec["select_on"], eval_freq, output_dir, snapshot_freq=snapshot_freq
    )

    started = time.time()
    model.learn(total_timesteps=int(total_timesteps), callback=callback)
    wall_seconds = time.time() - started
    model.save(str(output_dir / "final_model.zip"))
    env.close()
    for validator in validators.values():
        validator.env.close()

    val_summary = {}
    for name in validators:
        rows = [row for row in callback.val_rows if row["condition"] == name]
        best_row = [row for row in rows if row["is_best"]][-1]  # the last improvement wins
        val_summary[name] = {
            "select": name == spec["select_on"],
            "best_timestep": best_row["timestep"],
            "best_success_rate": best_row["success_rate"],
            "best_mean_error_mm": best_row["mean_error_mm"],
            "final_timestep": rows[-1]["timestep"],
            "final_success_rate": rows[-1]["success_rate"],
            "final_mean_error_mm": rows[-1]["mean_error_mm"],
        }
    episodes = callback.episode_rows
    write_json(
        output_dir / "run_config.json",
        {
            "method": spec["method"],
            "variant": variant,
            "seed": int(seed),
            "model_path": model_path,
            "train_targets": train_targets,
            "val_targets": val_targets,
            "train_disturbance": train_spec.label,
            "train_magnitudes": train_spec.magnitudes,
            "train_env": {
                "settle_steps": settle_steps,
                "max_steps": max_steps,
                "action_scale": 0.08,
                "success_threshold_m": 0.025,
            },
            "hyperparameters": ppo_hyperparameters(model),
            "ppo_constructor_kwargs": {**ppo_kwargs, "policy_kwargs": policy_kwargs},
            "requested_timesteps": int(total_timesteps),
            "train_env_steps": int(model.num_timesteps),
            "snapshots": callback.snapshots,
            "train_episodes": len(episodes),
            "train_return_mean_last_1000_episodes": float(
                np.mean([row["reward"] for row in episodes[-1000:]])
            )
            if episodes
            else float("nan"),
            "model_selection": {
                "rule": "highest validation success rate, lowest mean final error on ties",
                "select_on": spec["select_on"],
                "eval_freq": eval_freq,
                "val_seeds": [500, 600],
                "validation_env_steps": int(sum(validator.env_steps for validator in validators.values())),
                "checkpoints": val_summary,
            },
            "wall_seconds": wall_seconds,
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
