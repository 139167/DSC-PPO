"""Damped Safety-Constrained PPO (DSC-PPO) training script.

Trains a 21 -> 64 -> 64 -> 6 (11,597-parameter) closed-loop reaching and steady-holding
policy in MuJoCo using the identical PPO hyperparameters and 400,000-step budget as
vanilla PPO, adding:

  1. 0.4 s (10-step) consecutive steady-hold criterion with exit-rebound penalty (-1.5)
  2. Global action smoothing + terminal damping inside d_t <= 0.038 m + 0.20 rad soft
     joint-limit safety margins on joint1..joint4
  3. Two-stage progressive curriculum:
       - Stage 1 (0 .. 140k steps): 5-step hold under mild disturbance (0.5x)
       - Stage 2 (140k .. 400k steps): 10-step hold with 25% clean (0x) and 75%
         continuous composite disturbance sampled uniformly from [0.5x, 1.5x]

Usage:
    python experiments/train_dsc_ppo.py
    python experiments/train_dsc_ppo.py --seeds 20260817 20260818 20260819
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
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from common import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SEED,
    DEFAULT_TRAIN_TARGETS,
    DEFAULT_VAL_TARGETS,
    ROOT,
    TRAIN_ENV_STEP_BUDGET,
    make_fixed_env,
    summarize_errors,
    write_csv,
    write_json,
)
from ppo_training import PPO_KWARGS, VAL_CONDITIONS, ppo_hyperparameters
from pure_mujoco_env import (
    DSC_DAMPING_RADIUS_M,
    DSC_EXIT_PENALTY,
    DSC_SOFT_MARGIN_RAD,
    DSC_STEADY_HOLD_STEPS,
    DisturbanceConfig,
)
from validation import DEFAULT_VAL_SEEDS, selection_key


class SteadyHoldValidator:
    """Runs full 80-step steady-hold validation without single-step early termination."""

    def __init__(
        self,
        disturbance: DisturbanceConfig = DisturbanceConfig(),
        target_file: str | Path = DEFAULT_VAL_TARGETS,
        seeds=DEFAULT_VAL_SEEDS,
        settle_steps: int = 20,
        max_steps: int = 80,
        hold_steps: int = DSC_STEADY_HOLD_STEPS,
    ):
        self.disturbance = disturbance
        self.seeds = tuple(seeds) if disturbance.scale > 0.0 else tuple(seeds)[:1]
        self.env = make_fixed_env(
            target_file=target_file,
            seed=0,
            disturbance_scale=disturbance.scale,
            use_visual_noise=disturbance.visual_noise,
            use_joint_zero_offset=disturbance.joint_zero_offset,
            use_link_length_error=disturbance.link_length_error,
            use_exec_noise=disturbance.exec_noise,
            settle_steps=settle_steps,
            max_steps=max_steps,
            hold_steps=hold_steps,
            terminate_on_success=False,
            use_dsc_reward=False,
        )
        self.env_steps = 0
        self.episode_count = 0

    def run(self, policy) -> dict:
        errors_mm, steady_ok, reached, rebounded, hit_limit = [], [], [], [], []
        for seed in self.seeds:
            for index in range(len(self.env.targets)):
                obs, _ = self.env.reset(seed=seed + index, options={"target_index": index})
                done = False
                info = {}
                while not done:
                    obs, _reward, terminated, truncated, info = self.env.step(policy(obs))
                    done = bool(terminated or truncated)
                self.env_steps += int(info["steps"])
                self.episode_count += 1
                errors_mm.append(float(info["final_error_mm"]))
                steady_ok.append(bool(info["steady_hold_success"]))
                reached.append(bool(info["ever_reached"]))
                rebounded.append(bool(info["rebounded"]))
                hit_limit.append(bool(info["ever_hit_joint_limit"]))
        metrics = summarize_errors(errors_mm, steady_ok)
        metrics.update(
            {
                "episodes": len(errors_mm),
                "first_arrival_rate": float(np.mean(reached)),
                "rebound_rate": float(np.mean([r for r, e in zip(rebounded, reached) if e])) if any(reached) else 0.0,
                "limit_sat_rate": float(np.mean(hit_limit)),
                "disturbance": self.disturbance.label,
            }
        )
        return metrics


class DSCCurriculumAndValCallback(BaseCallback):
    """Switches from Stage 1 to Stage 2 curriculum at stage1_steps and logs validation."""

    def __init__(
        self,
        validators: dict[str, SteadyHoldValidator],
        select_on: str,
        eval_freq: int,
        output_dir: Path,
        stage1_steps: int,
        stage2_hold_steps: int,
        stage2_scale_range: tuple[float, float],
        stage2_clean_prob: float,
        snapshot_freq: int = 0,
    ):
        super().__init__()
        self.validators = validators
        self.select_on = select_on
        self.eval_freq = int(eval_freq)
        self.output_dir = Path(output_dir)
        self.stage1_steps = int(stage1_steps)
        self.stage2_hold_steps = int(stage2_hold_steps)
        self.stage2_scale_range = tuple(stage2_scale_range)
        self.stage2_clean_prob = float(stage2_clean_prob)
        self.snapshot_freq = int(snapshot_freq)

        self.stage2_started = False
        self.stage2_timestep = None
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
        if (not self.stage2_started) and self.num_timesteps >= self.stage1_steps:
            self.stage2_started = True
            self.stage2_timestep = int(self.num_timesteps)
            self.training_env.env_method(
                "set_curriculum_stage",
                hold_steps=self.stage2_hold_steps,
                random_scale_range=self.stage2_scale_range,
                clean_prob=self.stage2_clean_prob,
            )

        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is not None and infos is not None and dones[0]:
            info = infos[0]
            episode = info.get("episode")
            if episode is not None:
                self.episode_rows.append(
                    {
                        "timestep": int(self.num_timesteps),
                        "stage": 2 if self.stage2_started else 1,
                        "reward": float(episode["r"]),
                        "length": int(episode["l"]),
                        "final_error_mm": float(info["final_error_mm"]),
                        "min_error_mm": float(info["min_error_mm"]),
                        "success": bool(info["success"]),
                        "steady_hold_success": bool(info["steady_hold_success"]),
                        "ever_reached": bool(info["ever_reached"]),
                        "rebounded": bool(info["rebounded"]),
                        "hit_joint_limit": bool(info["hit_joint_limit"]),
                        "ever_hit_joint_limit": bool(info["ever_hit_joint_limit"]),
                        "target_region": info["target_region"],
                        "disturbance": info["disturbance"],
                    }
                )
        if self.num_timesteps >= self._next_eval:
            self._next_eval += self.eval_freq
            self.evaluate()
        if self.snapshot_freq and self.num_timesteps >= self._next_snapshot:
            self.model.save(str(self.output_dir / f"snapshot_{int(self.num_timesteps):09d}.zip"))
            self.snapshots.append(int(self.num_timesteps))
            self._next_snapshot += self.snapshot_freq
        return True

    def _on_training_end(self):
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
                "first_arrival_rate": float(metrics["first_arrival_rate"]),
                "rebound_rate": float(metrics["rebound_rate"]),
                "limit_sat_rate": float(metrics["limit_sat_rate"]),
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


def train_dsc_ppo(
    seed: int,
    total_timesteps: int = TRAIN_ENV_STEP_BUDGET,
    stage1_steps: int = 140_000,
    stage1_scale: float = 0.5,
    stage2_min_scale: float = 0.5,
    stage2_max_scale: float = 1.5,
    stage2_clean_prob: float = 0.25,
    eval_freq: int = 2500,
    snapshot_freq: int = 50_000,
    settle_steps: int = 20,
    max_steps: int = 80,
    model_path: str = DEFAULT_MODEL_PATH,
    train_targets: str = DEFAULT_TRAIN_TARGETS,
    val_targets: str = DEFAULT_VAL_TARGETS,
    results_root: str | Path | None = None,
    verbose: int = 0,
) -> Path:
    output_dir = Path(results_root or ROOT / "results") / "dsc_ppo" / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    def factory():
        env = make_fixed_env(
            target_file=train_targets,
            model_path=model_path,
            seed=seed,
            disturbance_scale=stage1_scale,
            settle_steps=settle_steps,
            max_steps=max_steps,
            hold_steps=5,
            terminate_on_success=True,
            use_dsc_reward=True,
            damping_radius_m=DSC_DAMPING_RADIUS_M,
            soft_margin_rad=DSC_SOFT_MARGIN_RAD,
            exit_penalty=DSC_EXIT_PENALTY,
        )
        return Monitor(env, filename=str(output_dir / "train.monitor.csv"))

    env = DummyVecEnv([factory])
    ppo_kwargs = dict(PPO_KWARGS)
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=verbose, **ppo_kwargs)

    validators = {
        name: SteadyHoldValidator(
            disturbance=spec,
            target_file=val_targets,
            settle_steps=settle_steps,
            max_steps=max_steps,
            hold_steps=DSC_STEADY_HOLD_STEPS,
        )
        for name, spec in VAL_CONDITIONS.items()
    }
    callback = DSCCurriculumAndValCallback(
        validators=validators,
        select_on="composite",
        eval_freq=eval_freq,
        output_dir=output_dir,
        stage1_steps=stage1_steps,
        stage2_hold_steps=DSC_STEADY_HOLD_STEPS,
        stage2_scale_range=(stage2_min_scale, stage2_max_scale),
        stage2_clean_prob=stage2_clean_prob,
        snapshot_freq=snapshot_freq,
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
        best_row = [row for row in rows if row["is_best"]][-1]
        val_summary[name] = {
            "select": name == "composite",
            "best_timestep": best_row["timestep"],
            "best_success_rate": best_row["success_rate"],
            "best_mean_error_mm": best_row["mean_error_mm"],
            "final_timestep": rows[-1]["timestep"],
            "final_success_rate": rows[-1]["success_rate"],
            "final_mean_error_mm": rows[-1]["mean_error_mm"],
        }

    write_json(
        output_dir / "run_config.json",
        {
            "method": "DSC-PPO (Ours)",
            "variant": "dsc_ppo",
            "seed": int(seed),
            "model_path": model_path,
            "train_targets": train_targets,
            "val_targets": val_targets,
            "curriculum": {
                "stage1_steps": int(stage1_steps),
                "stage1_hold_steps": 5,
                "stage1_disturbance_scale": float(stage1_scale),
                "stage2_actual_transition_timestep": callback.stage2_timestep,
                "stage2_hold_steps": DSC_STEADY_HOLD_STEPS,
                "stage2_clean_prob": float(stage2_clean_prob),
                "stage2_scale_range": [float(stage2_min_scale), float(stage2_max_scale)],
            },
            "dsc_reward": {
                "damping_radius_m": DSC_DAMPING_RADIUS_M,
                "soft_margin_rad": DSC_SOFT_MARGIN_RAD,
                "exit_penalty": DSC_EXIT_PENALTY,
                "global_delta_action_coef": 0.02,
                "terminal_delta_action_coef": 0.20,
                "terminal_action_coef": 0.12,
                "soft_margin_linear_coef": 3.0,
                "soft_margin_quad_coef": 10.0,
            },
            "hyperparameters": ppo_hyperparameters(model),
            "requested_timesteps": int(total_timesteps),
            "train_env_steps": int(model.num_timesteps),
            "snapshots": callback.snapshots,
            "model_selection": {
                "rule": "highest 10-step steady-hold success rate, lowest terminal error on ties",
                "select_on": "composite",
                "eval_freq": eval_freq,
                "val_seeds": list(DEFAULT_VAL_SEEDS),
                "validation_env_steps": int(sum(v.env_steps for v in validators.values())),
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--total-timesteps", type=int, default=TRAIN_ENV_STEP_BUDGET)
    parser.add_argument("--stage1-steps", type=int, default=140_000)
    parser.add_argument("--stage1-scale", type=float, default=0.5)
    parser.add_argument("--stage2-min-scale", type=float, default=0.5)
    parser.add_argument("--stage2-max-scale", type=float, default=1.5)
    parser.add_argument("--stage2-clean-prob", type=float, default=0.25)
    parser.add_argument("--eval-freq", type=int, default=2500)
    parser.add_argument("--snapshot-freq", type=int, default=50_000)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(int(os.environ.get("JETARM_TORCH_THREADS", "1")))
    for seed in args.seeds if args.seeds else [args.seed]:
        out = train_dsc_ppo(
            seed=seed,
            total_timesteps=args.total_timesteps,
            stage1_steps=args.stage1_steps,
            stage1_scale=args.stage1_scale,
            stage2_min_scale=args.stage2_min_scale,
            stage2_max_scale=args.stage2_max_scale,
            stage2_clean_prob=args.stage2_clean_prob,
            eval_freq=args.eval_freq,
            snapshot_freq=args.snapshot_freq,
            results_root=args.results_root,
            verbose=args.verbose,
        )
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
