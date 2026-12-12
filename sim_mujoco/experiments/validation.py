"""Validation rollouts shared by every learned method (PPO, same-task CEM).

The validation split is used for one thing only: choosing which checkpoint of a training
run is tested. Test targets never enter anything in this module.

Episode i under validation seed s is reset with ``default_rng(s + i)`` on target i, the same
pairing the test evaluation uses with its own seeds, so the disturbance realisations of the
validation set are fixed: two evaluations of the same policy give the same numbers, and two
policies are compared on identical episodes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common import DEFAULT_VAL_TARGETS, make_fixed_env, summarize_errors
from pure_mujoco_env import DisturbanceConfig

# Fixed validation seeds; disjoint from EVAL_SEEDS of the test split.
DEFAULT_VAL_SEEDS = (500, 600)


def selection_key(metrics: dict) -> tuple[float, float]:
    """Lower is better: validation success rate first, mean final error as the tie-break."""
    return (-float(metrics["success_rate"]), float(metrics["mean_error_mm"]))


class Validator:
    """Runs a policy on the validation targets under one disturbance condition."""

    def __init__(
        self,
        disturbance: DisturbanceConfig = DisturbanceConfig(),
        target_file: str | Path = DEFAULT_VAL_TARGETS,
        seeds=DEFAULT_VAL_SEEDS,
        settle_steps: int = 20,
        max_steps: int = 80,
    ):
        self.disturbance = disturbance
        # without disturbances an episode is deterministic, so one pass over the targets is enough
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
        )
        self.env_steps = 0
        self.episode_count = 0

    def run(self, policy) -> dict:
        """Deterministic rollouts of ``policy(obs) -> action``; returns the summary metrics."""
        errors_mm, successes, failures = [], [], {}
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
                successes.append(bool(info["success"]))
                if not info["success"]:
                    failures[info["failure_category"]] = failures.get(info["failure_category"], 0) + 1
        metrics = summarize_errors(errors_mm, successes)
        metrics.update(
            {
                "episodes": len(errors_mm),
                "failure_categories": failures,
                "disturbance": self.disturbance.label,
            }
        )
        return metrics


def build_validators(conditions: dict[str, DisturbanceConfig], **kwargs) -> dict[str, Validator]:
    return {name: Validator(disturbance=spec, **kwargs) for name, spec in conditions.items()}
