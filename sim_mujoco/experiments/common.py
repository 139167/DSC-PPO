from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SEED = 20260817
DEFAULT_X_RANGE = (0.16, 0.26)
DEFAULT_Y_RANGE = (-0.08, 0.08)
DEFAULT_Z_RANGE = (0.025, 0.05)
DEFAULT_MODEL_PATH = str(ROOT / "sim_mujoco" / "assets" / "jetarm_real" / "jetarm_compiled_scene.xml")
DEFAULT_TRAIN_TARGETS = str(ROOT / "data" / "target_splits" / "train_targets.csv")
DEFAULT_VAL_TARGETS = str(ROOT / "data" / "target_splits" / "val_targets.csv")
DEFAULT_TEST_TARGETS = str(ROOT / "data" / "target_splits" / "test_targets_100.csv")
SUCCESS_THRESHOLD_M = 0.025

# Training budget shared by every learned or searched method, in high-level env steps. The
# original 100,000 steps left PPO mid-learning (validation success rate 27-43% at 100k);
# with the original hyper-parameters both variants reach the 100% plateau near 250k steps,
# so every method now gets 400,000 steps.
TRAIN_ENV_STEP_BUDGET = 400_000
# Independent training seeds, shared by PPO and the same-task CEM.
TRAIN_SEEDS = (20260817, 20260818, 20260819)
# A test episode draws its disturbances from default_rng(eval_seed + target_index), so every
# policy faces the same realisations for a given (eval seed, target).
EVAL_SEEDS = (1000, 2000, 3000)
# Global multipliers of the standard (1.0x) disturbance used by the robustness sweep.
DISTURBANCE_SCALES = (0.0, 0.5, 1.0, 1.5, 2.0)

# Magnitudes of the four disturbance sources at the standard 1.0x intensity.
STANDARD_DISTURBANCE = {
    "target_noise_xy_m": 0.005,
    "target_noise_z_m": 0.003,
    "joint_zero_offset_deg": 1.5,
    "link_length_error_m": 0.002,
    "control_noise_std": 0.01,
    "init_joint_noise_std": 0.03,
}

REGION_ORDER = ("center", "left", "right", "edge")


@dataclass(frozen=True)
class TargetSplitConfig:
    seed: int = DEFAULT_SEED
    train_count: int = 200
    val_count: int = 60
    test_count: int = 100
    x_range: tuple[float, float] = DEFAULT_X_RANGE
    y_range: tuple[float, float] = DEFAULT_Y_RANGE
    z_range: tuple[float, float] = DEFAULT_Z_RANGE


def load_targets(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists() and not path.is_absolute():
        path = ROOT / path
    rows = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append([float(row["x_m"]), float(row["y_m"]), float(row["z_m"])])
    return np.asarray(rows, dtype=np.float64)


def write_targets(path: str | Path, targets: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target_id", "x_m", "y_m", "z_m"])
        for index, target in enumerate(targets):
            writer.writerow([index, f"{target[0]:.9f}", f"{target[1]:.9f}", f"{target[2]:.9f}"])


def write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict], fields=None) -> None:
    """Write dict rows to CSV. List values are stored as JSON text."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps([float(value) for value in item]) if isinstance(item, (list, tuple)) else item
                    for key, item in row.items()
                }
            )


def sample_targets(rng, count, x_range, y_range, z_range):
    return np.column_stack(
        [
            rng.uniform(*x_range, size=count),
            rng.uniform(*y_range, size=count),
            rng.uniform(*z_range, size=count),
        ]
    )


def ensure_default_target_splits() -> None:
    required = [
        Path(DEFAULT_TRAIN_TARGETS),
        Path(DEFAULT_VAL_TARGETS),
        Path(DEFAULT_TEST_TARGETS),
    ]
    if all(path.exists() for path in required):
        return

    config = TargetSplitConfig()
    rng = np.random.default_rng(config.seed)
    out_dir = ROOT / "data" / "target_splits"
    train = sample_targets(rng, config.train_count, config.x_range, config.y_range, config.z_range)
    val = sample_targets(rng, config.val_count, config.x_range, config.y_range, config.z_range)
    test = sample_targets(rng, config.test_count, config.x_range, config.y_range, config.z_range)

    write_targets(out_dir / "train_targets.csv", train)
    write_targets(out_dir / "val_targets.csv", val)
    write_targets(out_dir / "test_targets_100.csv", test)
    write_json(
        out_dir / "split_config.json",
        {
            "seed": config.seed,
            "sampling_ranges_m": {
                "x": list(config.x_range),
                "y": list(config.y_range),
                "z": list(config.z_range),
            },
            "splits": {
                "train": {
                    "count": config.train_count,
                    "path": str((out_dir / "train_targets.csv").relative_to(ROOT)),
                    "usage": "PPO training only",
                },
                "validation": {
                    "count": config.val_count,
                    "path": str((out_dir / "val_targets.csv").relative_to(ROOT)),
                    "usage": "model/configuration selection only",
                },
                "test": {
                    "count": config.test_count,
                    "path": str((out_dir / "test_targets_100.csv").relative_to(ROOT)),
                    "usage": "final evaluation only; not used in training or model selection",
                },
            },
        },
    )


def target_region(target) -> str:
    """Workspace region of a target. The rules are applied in the order center, left,
    right, edge and the first match wins, so the four regions partition the workspace."""
    x, y = float(target[0]), float(target[1])
    if abs(y) <= 0.04 and 0.18 <= x <= 0.24:
        return "center"
    if y > 0.04:
        return "left"
    if y < -0.04:
        return "right"
    return "edge"


def make_fixed_env(
    target_file: str | Path,
    model_path: str = DEFAULT_MODEL_PATH,
    seed: int = DEFAULT_SEED,
    target_noise_std: float = 0.005,
    control_noise_std: float = 0.0,
    init_joint_noise_std: float = 0.0,
    settle_steps: int = 20,
    max_steps: int = 80,
    target_noise_xy_m: float = 0.0,
    target_noise_z_m: float = 0.0,
    joint_zero_offset_deg: float = 0.0,
    link_length_error_m: float = 0.0,
    disturbance_scale: float | None = None,
    use_visual_noise: bool = True,
    use_joint_zero_offset: bool = True,
    use_link_length_error: bool = True,
    use_exec_noise: bool = True,
    **env_kwargs,
):
    """Build the reaching env. Without ``disturbance_scale`` the magnitudes are used as
    passed (legacy behaviour); with it, every enabled source is injected at the standard
    magnitude times the scale."""
    ensure_default_target_splits()
    from pure_mujoco_env import JetArmPureMujocoReachEnv

    return JetArmPureMujocoReachEnv(
        model_path=model_path,
        seed=seed,
        target_file=target_file,
        # the legacy Gaussian noise is meaningless once magnitudes come from the scale
        target_noise_std=0.0 if disturbance_scale is not None else target_noise_std,
        control_noise_std=control_noise_std,
        init_joint_noise_std=init_joint_noise_std,
        target_noise_xy_m=target_noise_xy_m,
        target_noise_z_m=target_noise_z_m,
        joint_zero_offset_deg=joint_zero_offset_deg,
        link_length_error_m=link_length_error_m,
        disturbance_scale=disturbance_scale,
        use_visual_noise=use_visual_noise,
        use_joint_zero_offset=use_joint_zero_offset,
        use_link_length_error=use_link_length_error,
        use_exec_noise=use_exec_noise,
        settle_steps=settle_steps,
        max_steps=max_steps,
        **env_kwargs,
    )


def summarize_errors(errors_mm: list[float], successes: list[bool]) -> dict:
    values = np.asarray(errors_mm, dtype=float)
    if len(values) == 0:
        return {
            "episode_count": 0,
            "success_rate": np.nan,
            "mean_error_mm": np.nan,
            "mean_success_error_mm": np.nan,
            "median_error_mm": np.nan,
            "p90_error_mm": np.nan,
            "max_error_mm": np.nan,
            "std_error_mm": np.nan,
            "failure_count": 0,
        }
    flags = np.asarray(successes, dtype=bool)
    success_values = values[flags]
    return {
        "episode_count": int(len(values)),
        "success_rate": float(np.mean(flags)),
        "mean_error_mm": float(np.mean(values)),
        "mean_success_error_mm": float(np.mean(success_values)) if success_values.size else float("nan"),
        "median_error_mm": float(np.median(values)),
        "p90_error_mm": float(np.percentile(values, 90)),
        "max_error_mm": float(np.max(values)),
        "std_error_mm": float(np.std(values)),
        "failure_count": int(len(values) - np.sum(flags)),
    }


# Per-episode diagnostics written by JetArmPureMujocoReachEnv.step() and forwarded to CSV.
EPISODE_DIAGNOSTIC_FIELDS = (
    "final_error_mm",
    "min_error_mm",
    "steps",
    "hit_joint_limit",
    "limit_joints",
    "limit_streak",
    "target_region",
    "failure_category",
    "disturbance",
    "visual_bias_mm",
    "joint_zero_offset_deg",
    "link_length_error_mm",
)


def evaluate_action_provider(
    *,
    method: str,
    train_disturbance: str,
    action_provider: Callable[[np.ndarray], np.ndarray],
    test_file: str | Path,
    model_path: str = DEFAULT_MODEL_PATH,
    seed: int = DEFAULT_SEED,
    settle_steps: int = 20,
    max_steps: int = 80,
    target_noise_std: float = 0.0,
    control_noise_std: float = 0.0,
    init_joint_noise_std: float = 0.0,
    target_noise_xy_m: float = 0.0,
    target_noise_z_m: float = 0.0,
    joint_zero_offset_deg: float = 0.0,
    link_length_error_m: float = 0.0,
    disturbance_scale: float | None = None,
    use_visual_noise: bool = True,
    use_joint_zero_offset: bool = True,
    use_link_length_error: bool = True,
    use_exec_noise: bool = True,
    object_count: int | None = None,
) -> tuple[dict, list[dict]]:
    """Run one episode per target and return (summary, per-episode rows).

    Episode i is seeded with ``seed + i`` and always uses target i, so the disturbances of
    an episode are fully determined by (seed, target_index) and are shared by every policy.
    """
    env = make_fixed_env(
        target_file=test_file,
        model_path=model_path,
        seed=seed,
        target_noise_std=target_noise_std,
        control_noise_std=control_noise_std,
        init_joint_noise_std=init_joint_noise_std,
        target_noise_xy_m=target_noise_xy_m,
        target_noise_z_m=target_noise_z_m,
        joint_zero_offset_deg=joint_zero_offset_deg,
        link_length_error_m=link_length_error_m,
        disturbance_scale=disturbance_scale,
        use_visual_noise=use_visual_noise,
        use_joint_zero_offset=use_joint_zero_offset,
        use_link_length_error=use_link_length_error,
        use_exec_noise=use_exec_noise,
        settle_steps=settle_steps,
        max_steps=max_steps,
    )
    targets = load_targets(test_file)
    if object_count is not None:
        targets = targets[:object_count]
    errors_mm = []
    successes = []
    per_target = []

    for index, target in enumerate(targets):
        obs, _ = env.reset(seed=seed + index, options={"target_index": index})
        done = False
        total_reward = 0.0
        info = {}
        while not done:
            action = np.asarray(action_provider(obs), dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            done = bool(terminated or truncated)
        error_mm = float(info["error_m"]) * 1000.0
        success = bool(info["success"])
        errors_mm.append(error_mm)
        successes.append(success)
        per_target.append(
            {
                "method": method,
                "train_disturbance": train_disturbance,
                "target_id": index,
                "target_x_m": target[0],
                "target_y_m": target[1],
                "target_z_m": target[2],
                "success": success,
                "error_mm": error_mm,
                "reward": float(total_reward),
                "remote_error": info.get("remote_error", ""),
                **{key: info[key] for key in EPISODE_DIAGNOSTIC_FIELDS if key in info},
            }
        )

    env.close()
    summary = summarize_errors(errors_mm, successes)
    summary["env_steps"] = int(sum(int(row["steps"]) for row in per_target))
    summary.update(
        {
            "method": method,
            "train_disturbance": train_disturbance,
            "test_set": str(test_file),
        }
    )
    return summary, per_target
