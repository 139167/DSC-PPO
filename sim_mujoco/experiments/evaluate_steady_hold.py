"""Steady-hold evaluation (0.4 s / 10 consecutive steps) across scales 0x..2.0x.

Reproduces the steady-hold comparison protocol (Vanilla Undisturbed PPO, Vanilla
Disturbed PPO, and DSC-PPO) on ``test_targets_100.csv`` with full 80-step episodes
(no single-step early termination), writing:

  results/steady_hold_per_episode.csv
  results/steady_hold_summary.csv
  results/steady_hold_target36_traj.csv

Usage:
    python experiments/evaluate_steady_hold.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    DEFAULT_TEST_TARGETS,
    DISTURBANCE_SCALES,
    EVAL_SEEDS,
    ROOT,
    TRAIN_SEEDS,
    make_fixed_env,
    write_csv,
)
from pure_mujoco_env import DSC_STEADY_HOLD_STEPS

MODELS = (
    ("Vanilla Undisturbed PPO", "ppo_no_disturbance"),
    ("Vanilla Disturbed PPO", "ppo_with_disturbance"),
    ("DSC-PPO (Ours)", "dsc_ppo"),
)


def evaluate_steady_hold(
    results_root: Path,
    scales: tuple[float, ...] = DISTURBANCE_SCALES,
    target36_id: int = 36,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from stable_baselines3 import PPO

    per_ep_rows = []
    traj_rows = []

    for method_label, dir_name in MODELS:
        for train_seed in TRAIN_SEEDS:
            ckpt = results_root / dir_name / f"seed_{train_seed}" / "best_model.zip"
            if not ckpt.exists():
                print(f"[skip missing] {ckpt}")
                continue
            model = PPO.load(str(ckpt), device="cpu")
            for scale in scales:
                eval_seeds = EVAL_SEEDS[:1] if scale == 0.0 else EVAL_SEEDS
                for eval_seed in eval_seeds:
                    env = make_fixed_env(
                        target_file=DEFAULT_TEST_TARGETS,
                        seed=eval_seed,
                        disturbance_scale=scale,
                        hold_steps=DSC_STEADY_HOLD_STEPS,
                        terminate_on_success=False,
                        use_dsc_reward=False,
                    )
                    for target_id in range(len(env.targets)):
                        obs, _ = env.reset(seed=eval_seed + target_id, options={"target_index": target_id})
                        done = False
                        info = {}
                        step_idx = 0
                        record_traj = (
                            train_seed == TRAIN_SEEDS[0]
                            and eval_seed == EVAL_SEEDS[0]
                            and np.isclose(scale, 1.0)
                            and target_id == target36_id
                        )
                        while not done:
                            action, _ = model.predict(obs, deterministic=True)
                            obs, _r, terminated, truncated, info = env.step(action)
                            step_idx += 1
                            if record_traj:
                                traj_rows.append(
                                    {
                                        "method": method_label,
                                        "target_id": target_id,
                                        "step": step_idx,
                                        "error_mm": float(info["final_error_mm"]),
                                        "hold_streak": int(info["hold_streak"]),
                                    }
                                )
                            done = bool(terminated or truncated)
                        per_ep_rows.append(
                            {
                                "method": method_label,
                                "train_seed": int(train_seed),
                                "eval_seed": int(eval_seed),
                                "scale": float(scale),
                                "target_id": int(target_id),
                                "steady_hold_success": bool(info["steady_hold_success"]),
                                "first_arrival": bool(info["ever_reached"]),
                                "rebounded": bool(info["rebounded"]),
                                "limit_saturation": bool(info["ever_hit_joint_limit"]),
                                "terminal_error_mm": float(info["final_error_mm"]),
                            }
                        )
                    env.close()

    per_ep_df = pd.DataFrame(per_ep_rows)
    if per_ep_df.empty:
        raise SystemExit(f"No trained checkpoints found under {results_root}")

    seed_df = (
        per_ep_df.groupby(["method", "scale", "train_seed"], as_index=False)
        .agg(
            steady_hold_pct=("steady_hold_success", lambda s: 100.0 * float(np.mean(s))),
            first_arrival_pct=("first_arrival", lambda s: 100.0 * float(np.mean(s))),
            rebound_pct=("rebounded", lambda s: 100.0 * float(np.mean(s))),
            limit_sat_pct=("limit_saturation", lambda s: 100.0 * float(np.mean(s))),
            terminal_err_mm=("terminal_error_mm", "mean"),
        )
    )
    summary_df = (
        seed_df.groupby(["method", "scale"], as_index=False)
        .agg(
            steady_hold_mean=("steady_hold_pct", "mean"),
            steady_hold_sd=("steady_hold_pct", "std"),
            first_arrival_mean=("first_arrival_pct", "mean"),
            rebound_mean=("rebound_pct", "mean"),
            limit_sat_mean=("limit_sat_pct", "mean"),
            terminal_err_mean=("terminal_err_mm", "mean"),
            terminal_err_sd=("terminal_err_mm", "std"),
        )
    )
    traj_df = pd.DataFrame(traj_rows)
    write_csv(results_root / "steady_hold_per_episode.csv", per_ep_rows)
    write_csv(results_root / "steady_hold_summary.csv", summary_df.to_dict("records"))
    if not traj_df.empty:
        write_csv(results_root / "steady_hold_target36_traj.csv", traj_rows)
    return per_ep_df, summary_df, traj_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    args = parser.parse_args()
    _ep, summary, _traj = evaluate_steady_hold(Path(args.results_root))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
