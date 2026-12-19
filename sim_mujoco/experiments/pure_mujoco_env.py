"""JetArm reaching environment running on plain MuJoCo (no ROS 2, no IK service).

The task is closed-loop Cartesian reaching: a 21-dimensional observation is mapped to a
6-dimensional joint-position increment, and an episode succeeds as soon as the tcp site is
within ``success_threshold_m`` (25 mm) of the *true* target.

Disturbance interface
---------------------
Four independent sources, each switchable on its own and all of them scaled by one global
multiplier ``disturbance_scale`` (see :class:`DisturbanceConfig`):

* visual target-observation noise ``target_noise_xy_m`` / ``target_noise_z_m``: a uniform
  bias drawn once per episode and added to the observed target. The error of an episode is
  always measured against the true target, never against the observed one.
* joint zero-offset ``joint_zero_offset_deg``: the physical servo target of the five arm
  joints is shifted by a per-episode offset while the observation keeps the uncalibrated
  encoder reading, i.e. the physical angle minus the offset.
* link-length error ``link_length_error_m``: the attachment offsets of link2..link5 along
  their z axes are resampled every episode; the nominal geometry is restored first.
* execution noise ``control_noise_std`` (per step) and ``init_joint_noise_std`` (reset).

The legacy absolute-magnitude keywords of the first handoff version keep working: without
``disturbance_scale`` every magnitude is used exactly as passed, so the default argument
set reproduces the legacy environment step for step.

Every step's ``info`` carries the diagnostics used by the failure analysis of the report:
``final_error_mm``, ``min_error_mm``, ``hit_joint_limit``, ``target_region`` and, once an
episode has failed, ``failure_category``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from common import (
    DEFAULT_MODEL_PATH,
    DEFAULT_TRAIN_TARGETS,
    ROOT,
    STANDARD_DISTURBANCE,
    SUCCESS_THRESHOLD_M,
    load_targets,
    target_region,
)

# Bodies whose attachment offset along the parent z axis carries the link-length error:
# link2 -> shoulder height, link3 -> upper arm, link4 -> forearm, link5 -> wrist offset.
LINK_LENGTH_BODIES = ("link2", "link3", "link4", "link5")
# Joints whose angle moves the tcp site. joint5 rotates about the tool axis, which passes
# through the site, so it cannot end a reach and is not watched for limit hits.
POSITION_JOINTS = ("joint1", "joint2", "joint3", "joint4")

ZERO_OFFSET_JOINTS = 5  # the five arm joints carry a zero offset; the gripper does not
LIMIT_BAND_RAD = 0.03  # a command this close to ctrl_low / ctrl_high is at the limit
LIMIT_STREAK_STEPS = 3  # ... and only counts after this many consecutive steps
NEAR_MISS_MM = 35.0  # failure-class thresholds, see classify_failure()
REBOUND_MM = 5.0
TAIL_STEPS = 10
PLATEAU_MM = 2.0

# Damped Safety-Constrained PPO (DSC-PPO) steady-hold defaults
DSC_DAMPING_RADIUS_M = 0.038
DSC_SOFT_MARGIN_RAD = 0.20
DSC_EXIT_PENALTY = 1.5
DSC_STEADY_HOLD_STEPS = 10


@dataclass(frozen=True)
class DisturbanceConfig:
    """One global scale times four independent on/off switches.

    At scale ``s`` every enabled source is injected at ``s`` times its standard (1.0x)
    magnitude, so ``DisturbanceConfig(0.0)`` is the clean environment whatever the
    switches are.
    """

    scale: float = 0.0
    visual_noise: bool = True
    joint_zero_offset: bool = True
    link_length_error: bool = True
    exec_noise: bool = True

    SOURCE_MAGNITUDES = {
        "visual_noise": ("target_noise_xy_m", "target_noise_z_m"),
        "joint_zero_offset": ("joint_zero_offset_deg",),
        "link_length_error": ("link_length_error_m",),
        "exec_noise": ("control_noise_std", "init_joint_noise_std"),
    }

    @property
    def magnitudes(self) -> dict[str, float]:
        out = {}
        for source, keys in self.SOURCE_MAGNITUDES.items():
            enabled = getattr(self, source)
            for key in keys:
                out[key] = STANDARD_DISTURBANCE[key] * self.scale if enabled else 0.0
        return out

    @property
    def active_sources(self) -> tuple[str, ...]:
        if self.scale <= 0.0:
            return ()
        return tuple(source for source in self.SOURCE_MAGNITUDES if getattr(self, source))

    @property
    def label(self) -> str:
        active = self.active_sources
        if not active:
            return "clean"
        return f"{self.scale:g}x[" + "+".join(active) + "]"


# Named test conditions of the report: clean, one source at 1.0x, or all of them.
CONDITIONS = {
    "clean": DisturbanceConfig(),
    "visual": DisturbanceConfig(1.0, joint_zero_offset=False, link_length_error=False, exec_noise=False),
    "joint_zero_offset": DisturbanceConfig(1.0, visual_noise=False, link_length_error=False, exec_noise=False),
    "link_length_error": DisturbanceConfig(1.0, visual_noise=False, joint_zero_offset=False, exec_noise=False),
    "exec_noise": DisturbanceConfig(1.0, visual_noise=False, joint_zero_offset=False, link_length_error=False),
    "composite": DisturbanceConfig(1.0),
}


def condition(name: str, scale: float = 1.0) -> DisturbanceConfig:
    return replace(CONDITIONS[name], scale=float(scale))


def classify_failure(tail_error_mm, min_error_mm: float, hit_joint_limit: bool) -> str:
    """Failure class of an unsuccessful episode.

    ``tail_error_mm`` holds the episode's final errors, oldest first and at least two
    entries long (the env keeps the last TAIL_STEPS + 1). Reaching the threshold
    terminates an episode, so a failed episode always ends by timeout and the tail is its
    last ten steps.
    """
    if hit_joint_limit:
        return "joint_limit_reachability"
    final = float(tail_error_mm[-1])
    if min_error_mm <= NEAR_MISS_MM and final > min_error_mm + REBOUND_MM:
        return "transient_overshoot_or_oscillation"
    change = final - float(tail_error_mm[0])
    if abs(change) <= PLATEAU_MM:
        return "steady_state_bias"
    if change < 0.0:
        return "slow_convergence_timeout"
    return "divergence"


class JetArmPureMujocoReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        target_file: str | Path = DEFAULT_TRAIN_TARGETS,
        seed: int | None = None,
        settle_steps: int = 20,
        max_steps: int = 80,
        action_scale: float = 0.08,
        target_noise_std: float = 0.0,
        control_noise_std: float = 0.0,
        init_joint_noise_std: float = 0.0,
        success_threshold_m: float = SUCCESS_THRESHOLD_M,
        target_noise_xy_m: float = 0.0,
        target_noise_z_m: float = 0.0,
        joint_zero_offset_deg: float = 0.0,
        link_length_error_m: float = 0.0,
        disturbance_scale: float | None = None,
        use_visual_noise: bool = True,
        use_joint_zero_offset: bool = True,
        use_link_length_error: bool = True,
        use_exec_noise: bool = True,
        hold_steps: int = 1,
        terminate_on_success: bool = True,
        use_dsc_reward: bool = False,
        damping_radius_m: float = DSC_DAMPING_RADIUS_M,
        soft_margin_rad: float = DSC_SOFT_MARGIN_RAD,
        exit_penalty: float = DSC_EXIT_PENALTY,
        random_scale_range: tuple[float, float] | None = None,
        clean_prob: float = 0.0,
    ):
        """``disturbance_scale`` switches between the two magnitude conventions: left at
        ``None`` the magnitudes below are used as passed (legacy behaviour), otherwise they
        are ignored and every enabled source is injected at the standard magnitude times
        the scale. ``target_noise_std`` is the legacy isotropic Gaussian observation noise.
        """
        super().__init__()
        self.rng = np.random.default_rng(seed)
        model_path = Path(model_path)
        if not model_path.exists() and not model_path.is_absolute():
            model_path = ROOT / model_path
        if not model_path.exists():
            raise FileNotFoundError(
                f"MuJoCo model file does not exist: {model_path}. "
                "Run scripts from the project root or pass --model-path with an absolute path."
            )
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.targets = load_targets(target_file)
        self.tcp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        if self.tcp_id < 0:
            raise RuntimeError("MuJoCo model is missing tcp site")

        self.settle_steps = int(settle_steps)
        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self.success_threshold_m = float(success_threshold_m)

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].astype(np.float64)
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].astype(np.float64)
        self.nu = int(self.model.nu)
        joint_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in POSITION_JOINTS
        ]
        self.position_actuator_ids = np.asarray(
            [self.model.actuator_trnid[:, 0].tolist().index(joint_id) for joint_id in joint_ids], dtype=int
        )
        self.link_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in LINK_LENGTH_BODIES
        ]
        if min(self.link_body_ids) < 0:
            raise RuntimeError(f"MuJoCo model is missing one of {LINK_LENGTH_BODIES}")
        self._nominal_body_pos = self.model.body_pos.copy()

        self.target_noise_std = float(target_noise_std)
        self.disturbance_scale = None if disturbance_scale is None else float(disturbance_scale)
        if self.disturbance_scale is None:
            self.disturbance = None
            magnitudes = {
                "target_noise_xy_m": target_noise_xy_m,
                "target_noise_z_m": target_noise_z_m,
                "joint_zero_offset_deg": joint_zero_offset_deg,
                "link_length_error_m": link_length_error_m,
                "control_noise_std": control_noise_std,
                "init_joint_noise_std": init_joint_noise_std,
            }
            self.disturbance_label = "legacy"
        else:
            if self.target_noise_std != 0.0:
                raise ValueError("target_noise_std cannot be combined with disturbance_scale")
            self.disturbance = DisturbanceConfig(
                self.disturbance_scale,
                use_visual_noise,
                use_joint_zero_offset,
                use_link_length_error,
                use_exec_noise,
            )
            magnitudes = self.disturbance.magnitudes
            self.disturbance_label = self.disturbance.label
        for key, value in magnitudes.items():
            setattr(self, key, float(value))
        if self.disturbance is None and any(float(value) != 0.0 for value in magnitudes.values()):
            self.disturbance_label = "legacy[" + "+".join(key for key, value in magnitudes.items() if value) + "]"

        self.step_count = 0
        self.target_index = 0
        self.target = np.zeros(3, dtype=np.float64)
        self.observed_target = np.zeros(3, dtype=np.float64)
        self.cmd = np.zeros(self.nu, dtype=np.float64)
        self._zero_offset = np.zeros(ZERO_OFFSET_JOINTS, dtype=np.float64)
        self._link_error = np.zeros(len(LINK_LENGTH_BODIES), dtype=np.float64)
        self._limit_streak = np.zeros(len(POSITION_JOINTS), dtype=int)
        self._tail = deque(maxlen=TAIL_STEPS + 1)

        # DSC-PPO steady-hold & reward-shaping state (defaults preserve exact vanilla behavior)
        self.hold_steps = max(1, int(hold_steps))
        self.terminate_on_success = bool(terminate_on_success)
        self.use_dsc_reward = bool(use_dsc_reward)
        self.damping_radius_m = float(damping_radius_m)
        self.soft_margin_rad = float(soft_margin_rad)
        self.exit_penalty = float(exit_penalty)
        self.random_scale_range = None if random_scale_range is None else (float(random_scale_range[0]), float(random_scale_range[1]))
        self.clean_prob = float(clean_prob)
        self._prev_action = np.zeros(self.nu, dtype=np.float64)
        self._hold_streak = 0
        self._max_hold_streak = 0
        self._ever_in_tol = False
        self._was_in_tol = False
        self._exit_count = 0
        self._ever_hit_joint_limit = False
        self._recent_in_tol = deque(maxlen=DSC_STEADY_HOLD_STEPS)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.nu,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(21,), dtype=np.float32)

    def set_curriculum_stage(
        self,
        *,
        hold_steps: int | None = None,
        disturbance_scale: float | None = None,
        random_scale_range: tuple[float, float] | None = None,
        clean_prob: float | None = None,
    ) -> None:
        """Update stage-dependent curriculum parameters cleanly between/at episodes."""
        if hold_steps is not None:
            self.hold_steps = max(1, int(hold_steps))
        if random_scale_range is not None:
            self.random_scale_range = (float(random_scale_range[0]), float(random_scale_range[1]))
        elif disturbance_scale is not None:
            self.random_scale_range = None
            self.disturbance_scale = float(disturbance_scale)
            self._apply_episode_scale(self.disturbance_scale)
        if clean_prob is not None:
            self.clean_prob = float(clean_prob)

    def _apply_episode_scale(self, scale: float) -> None:
        base_sources = (
            self.disturbance.visual_noise if self.disturbance else True,
            self.disturbance.joint_zero_offset if self.disturbance else True,
            self.disturbance.link_length_error if self.disturbance else True,
            self.disturbance.exec_noise if self.disturbance else True,
        )
        self.disturbance = DisturbanceConfig(float(scale), *base_sources)
        self.disturbance_label = self.disturbance.label
        for key, value in self.disturbance.magnitudes.items():
            setattr(self, key, float(value))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        if options and "target_index" in options:
            index = int(options["target_index"]) % len(self.targets)
        else:
            index = self.target_index % len(self.targets)
            self.target_index += 1

        self.target = self.targets[index].copy()
        if self.random_scale_range is not None:
            if self.rng.random() < self.clean_prob:
                ep_scale = 0.0
            else:
                ep_scale = float(self.rng.uniform(*self.random_scale_range))
            self._apply_episode_scale(ep_scale)

        bias = np.zeros(3, dtype=np.float64)
        if self.disturbance is None:
            # legacy draw order: target noise, then the initial joint noise
            self.observed_target = self.target + self.rng.normal(0.0, self.target_noise_std, size=3)
            if self.target_noise_xy_m > 0.0 or self.target_noise_z_m > 0.0:
                bias = self.rng.uniform(-1.0, 1.0, size=3) * (
                    self.target_noise_xy_m,
                    self.target_noise_xy_m,
                    self.target_noise_z_m,
                )
            if self.joint_zero_offset_deg > 0.0:
                self._zero_offset = np.deg2rad(self.rng.uniform(-1.0, 1.0, size=ZERO_OFFSET_JOINTS) * self.joint_zero_offset_deg)
            else:
                self._zero_offset = np.zeros(ZERO_OFFSET_JOINTS, dtype=np.float64)
            if self.link_length_error_m > 0.0:
                self._link_error = self.rng.uniform(-1.0, 1.0, size=len(LINK_LENGTH_BODIES)) * self.link_length_error_m
            else:
                self._link_error = np.zeros(len(LINK_LENGTH_BODIES), dtype=np.float64)
        else:
            # fixed draw order, so a (seed, target) episode is the same for every policy
            bias = self.rng.uniform(-1.0, 1.0, size=3) * (
                self.target_noise_xy_m,
                self.target_noise_xy_m,
                self.target_noise_z_m,
            )
            self._zero_offset = np.deg2rad(self.rng.uniform(-1.0, 1.0, size=ZERO_OFFSET_JOINTS) * self.joint_zero_offset_deg)
            self._link_error = self.rng.uniform(-1.0, 1.0, size=len(LINK_LENGTH_BODIES)) * self.link_length_error_m
            self.observed_target = self.target + bias
        self.visual_bias = bias
        self._apply_link_lengths(self._link_error)
        init_noise = self.rng.normal(0.0, self.init_joint_noise_std, size=self.nu)

        self.cmd = np.clip(np.zeros(self.nu) + init_noise, self.ctrl_low, self.ctrl_high)
        self._apply_ctrl()
        self.data.qpos[: self.nu] = self.data.ctrl[: self.nu]
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        self.min_error_m = float("inf")
        self._limit_streak = np.zeros(len(POSITION_JOINTS), dtype=int)
        self._tail.clear()
        self._prev_action = np.zeros(self.nu, dtype=np.float64)
        self._hold_streak = 0
        self._max_hold_streak = 0
        self._ever_in_tol = False
        self._was_in_tol = False
        self._exit_count = 0
        self._ever_hit_joint_limit = False
        self._recent_in_tol.clear()
        return self._obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        noise = self.rng.normal(0.0, self.control_noise_std, size=self.nu)
        self.cmd = np.clip(self.cmd + action * self.action_scale + noise, self.ctrl_low, self.ctrl_high)
        self._apply_ctrl()
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1

        tcp = self._tcp()
        error = float(np.linalg.norm(tcp - self.target))
        self.min_error_m = min(self.min_error_m, error)
        self._tail.append(error * 1000.0)
        at_limit = (self.cmd[self.position_actuator_ids] <= self.ctrl_low[self.position_actuator_ids] + LIMIT_BAND_RAD) | (
            self.cmd[self.position_actuator_ids] >= self.ctrl_high[self.position_actuator_ids] - LIMIT_BAND_RAD
        )
        self._limit_streak = np.where(at_limit, self._limit_streak + 1, 0)
        limit_streak = int(np.max(self._limit_streak)) if len(self._limit_streak) else 0
        hit_joint_limit = limit_streak >= LIMIT_STREAK_STEPS
        limit_joints = [POSITION_JOINTS[i] for i in np.flatnonzero(self._limit_streak >= LIMIT_STREAK_STEPS)]
        self._ever_hit_joint_limit = self._ever_hit_joint_limit or bool(hit_joint_limit)

        in_tol = error <= self.success_threshold_m
        self._hold_streak = self._hold_streak + 1 if in_tol else 0
        self._max_hold_streak = max(self._max_hold_streak, self._hold_streak)
        self._recent_in_tol.append(bool(in_tol))
        exited = bool(self._was_in_tol and not in_tol)
        if exited:
            self._exit_count += 1
        self._ever_in_tol = self._ever_in_tol or bool(in_tol)
        self._was_in_tol = bool(in_tol)

        pos_cmd = self.cmd[self.position_actuator_ids]
        joint_margins = np.minimum(
            pos_cmd - self.ctrl_low[self.position_actuator_ids],
            self.ctrl_high[self.position_actuator_ids] - pos_cmd,
        )
        min_margin_rad = float(np.min(joint_margins)) if len(joint_margins) else float("inf")

        if self.terminate_on_success:
            success = self._hold_streak >= self.hold_steps
        else:
            success = len(self._recent_in_tol) >= self.hold_steps and all(
                list(self._recent_in_tol)[-self.hold_steps :]
            )
        steady_hold_success = (
            len(self._recent_in_tol) >= DSC_STEADY_HOLD_STEPS
            and all(self._recent_in_tol)
        )

        reward = -10.0 * error - 0.01 * float(np.linalg.norm(action))
        if success and (self.terminate_on_success or not self.use_dsc_reward):
            reward += 5.0
        elif in_tol and self.use_dsc_reward and not self.terminate_on_success:
            reward += 5.0

        if self.use_dsc_reward:
            delta_a = action - self._prev_action
            da_norm = float(np.linalg.norm(delta_a))
            a_norm = float(np.linalg.norm(action))
            reward -= 0.02 * da_norm
            if error <= self.damping_radius_m:
                reward -= (0.20 * da_norm + 0.12 * a_norm)
            violations = np.maximum(0.0, self.soft_margin_rad - joint_margins)
            if np.any(violations > 0.0):
                reward -= float(np.sum(3.0 * violations + 10.0 * (violations ** 2)))
            if exited:
                reward -= self.exit_penalty

        self._prev_action = action.copy()
        terminated = bool(success) if self.terminate_on_success else False
        truncated = self.step_count >= self.max_steps
        info = {
            "success": bool(success),
            "error_m": error,
            "final_error_mm": error * 1000.0,
            "min_error_mm": self.min_error_m * 1000.0,
            "steps": self.step_count,
            "hit_joint_limit": bool(hit_joint_limit),
            "ever_hit_joint_limit": bool(self._ever_hit_joint_limit),
            "limit_joints": ";".join(limit_joints),
            "limit_streak": limit_streak,
            "min_joint_margin_rad": min_margin_rad,
            "hold_streak": int(self._hold_streak),
            "max_hold_streak": int(self._max_hold_streak),
            "ever_reached": bool(self._ever_in_tol),
            "rebounded": bool(self._ever_in_tol and self._exit_count > 0),
            "exit_count": int(self._exit_count),
            "steady_hold_success": bool(steady_hold_success),
            "target_region": target_region(self.target),
            "failure_category": "" if success else classify_failure(self._tail, self.min_error_m * 1000.0, hit_joint_limit),
            "disturbance": self.disturbance_label,
            "visual_bias_mm": (self.observed_target - self.target) * 1000.0,
            "joint_zero_offset_deg": np.rad2deg(self._zero_offset),
            "link_length_error_mm": self._link_error * 1000.0,
            "target": self.target.tolist(),
            "observed_target": self.observed_target.tolist(),
            "tcp": tcp.tolist(),
            "ctrl": self.cmd.tolist(),
            "remote_error": "",
        }
        return self._obs(), float(reward), terminated, truncated, info

    def _apply_link_lengths(self, error_m):
        # restore the nominal geometry first, so errors never accumulate over episodes
        self.model.body_pos[:] = self._nominal_body_pos
        if np.any(error_m):
            body_ids = np.asarray(self.link_body_ids)
            self.model.body_pos[body_ids, 2] += error_m

    def _apply_ctrl(self):
        ctrl = self.cmd.copy()
        if np.any(self._zero_offset):
            # the servo tracks command + offset, while the controller believes it tracks the command
            ctrl[:ZERO_OFFSET_JOINTS] += self._zero_offset
        self.data.ctrl[: self.nu] = np.clip(ctrl, self.ctrl_low, self.ctrl_high)

    def _tcp(self):
        return self.data.site_xpos[self.tcp_id].copy()

    def _obs(self):
        tcp = self._tcp()
        qpos = self.data.qpos[: self.nu].copy()
        if np.any(self._zero_offset):
            # uncalibrated encoder reading: the physical angle minus the unknown offset
            n = ZERO_OFFSET_JOINTS
            qpos[:n] = np.clip(qpos[:n] - self._zero_offset, self.ctrl_low[:n], self.ctrl_high[:n])
        err = self.observed_target - tcp
        return np.concatenate([self.observed_target, tcp, qpos, self.cmd, err]).astype(np.float32)
