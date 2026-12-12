"""Runtime checks of the upgraded reaching environment, used by audit_environment.py.

5. every disturbance source injects what it claims, at every scale
6. the default (legacy) arguments reproduce the handoff environment step for step
7. the conditions under which the legacy evaluation tested its PPO models
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

from common import DEFAULT_MODEL_PATH, DEFAULT_TEST_TARGETS, DISTURBANCE_SCALES, ROOT, load_targets, make_fixed_env
from pure_mujoco_env import JetArmPureMujocoReachEnv

LEGACY_PPO_DISTURBANCE = {"target_noise_std": 0.005, "control_noise_std": 0.01, "init_joint_noise_std": 0.03}


def _round(value, digits=6):
    return float(np.round(float(value), digits))


def _std_ratio(values, bound):
    """Empirical std of a uniform sample divided by its expected bound / sqrt(3)."""
    return _round(np.std(np.asarray(values)) / (bound / np.sqrt(3.0)), 4) if bound > 0 else None


def _joint5_tcp_displacement(model_path) -> dict:
    """How far the tcp moves when joint5 (a roll about the tool axis through the tcp) or,
    for comparison, joint4 turns by 0.1 rad in random configurations."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    rng = np.random.default_rng(0)
    moved = {"joint5": 0.0, "joint4": 0.0}
    for _ in range(200):
        base = rng.uniform(-2.09, 2.09, size=5)
        for joint in moved:
            mujoco.mj_resetData(model, data)
            data.qpos[:5] = base
            mujoco.mj_forward(model, data)
            before = data.site_xpos[tcp_id].copy()
            data.qpos[4 if joint == "joint5" else 3] += 0.1
            mujoco.mj_forward(model, data)
            moved[joint] = max(moved[joint], float(np.linalg.norm(data.site_xpos[tcp_id] - before)))
    return {"tcp_displacement_m": {joint: _round(value, 9) for joint, value in moved.items()}}


def audit_disturbance_injection(target_file=DEFAULT_TEST_TARGETS, samples=4000) -> dict:
    """Draw ``samples`` resets at every scale and check each source against its definition."""
    targets = load_targets(target_file)
    out = {"per_scale": {}, "joint5_check": _joint5_tcp_displacement(DEFAULT_MODEL_PATH)}

    for scale in DISTURBANCE_SCALES:
        env = make_fixed_env(target_file=target_file, seed=0, disturbance_scale=scale)
        visual, offsets, link, initial, increments = [], [], [], [], []
        for k in range(samples):
            obs, _ = env.reset(seed=k, options={"target_index": k % len(targets)})
            visual.append((env.observed_target - env.target) * 1000.0)
            offsets.append(np.rad2deg(env._zero_offset))
            link.append(env._link_error * 1000.0)
            initial.append(env.cmd.copy())
            previous = env.cmd.copy()
            env.step(np.zeros(6))
            increments.append(env.cmd - previous)
        visual, offsets, link, initial, increments = map(np.asarray, (visual, offsets, link, initial, increments))
        # steps clipped at a command limit hide the noise; keep the unclipped ones
        unclipped = np.abs(increments) < 5.0 * max(env.control_noise_std, 1e-12)
        out["per_scale"][f"{scale:g}"] = {
            "disturbance_label": env.disturbance_label,
            "visual_bias_bound_mm": [5.0 * scale, 5.0 * scale, 3.0 * scale],
            "visual_bias_max_abs_mm": [_round(np.abs(visual[:, j]).max()) for j in range(3)],
            "visual_bias_mean_mm": [_round(value) for value in visual.mean(axis=0)],
            "visual_bias_std_ratio": [
                _std_ratio(visual[:, 0], 5.0 * scale),
                _std_ratio(visual[:, 1], 5.0 * scale),
                _std_ratio(visual[:, 2], 3.0 * scale),
            ],
            "zero_offset_bound_deg": 1.5 * scale,
            "zero_offset_max_abs_deg": _round(np.abs(offsets).max()),
            "zero_offset_std_ratio": _std_ratio(offsets, 1.5 * scale),
            "link_error_bound_mm": 2.0 * scale,
            "link_error_max_abs_mm": _round(np.abs(link).max()),
            "link_error_std_ratio": _std_ratio(link, 2.0 * scale),
            "init_noise_std_rad": _round(initial.std(), 6),
            "control_noise_std_rad": _round(increments[unclipped].std(), 6) if unclipped.any() else None,
        }
        env.close()

    # zero-offset semantics: the servo tracks command + offset while the observation does not know
    env = make_fixed_env(
        target_file=target_file, seed=0, disturbance_scale=1.0, use_visual_noise=False, use_link_length_error=False, use_exec_noise=False
    )
    physical, observed = [], []
    for k in range(300):
        obs, _ = env.reset(seed=k, options={"target_index": k % len(targets)})
        for _ in range(40):
            obs, *_ = env.step(np.zeros(6))
        physical.append(np.rad2deg(env.data.qpos[:5] - env.cmd[:5] - env._zero_offset))
        observed.append(np.rad2deg(obs[6:11] - obs[12:17]))
    out["zero_offset_semantics"] = {
        "physical_minus_command_plus_offset_deg_max_abs": _round(np.abs(physical).max(), 4),
        "observed_qpos_minus_command_deg_max_abs": _round(np.abs(observed).max(), 4),
    }
    env.close()

    # link-length error: at the zero pose every offset points up, so the tcp shifts by their sum
    clean = make_fixed_env(target_file=target_file, seed=0, disturbance_scale=0.0)
    obs, _ = clean.reset(seed=0, options={"target_index": 0})
    zero_pose_tcp_z = float(obs[5])
    clean.close()
    env = make_fixed_env(
        target_file=target_file, seed=0, disturbance_scale=1.0, use_visual_noise=False, use_joint_zero_offset=False, use_exec_noise=False
    )
    residuals, accumulated = [], 0.0
    for k in range(300):
        obs, _ = env.reset(seed=k, options={"target_index": k % len(targets)})
        residuals.append(obs[5] - (zero_pose_tcp_z + env._link_error.sum()))
        # the model must carry this episode's error only, never the previous one
        applied = env.model.body_pos[env.link_body_ids, 2] - env._nominal_body_pos[env.link_body_ids, 2]
        accumulated = max(accumulated, float(np.abs(applied - env._link_error).max()))
    out["link_length_error_semantics"] = {
        "zero_pose_tcp_shift_minus_sum_of_errors_mm_max_abs": _round(np.abs(residuals).max() * 1000.0, 6),
        "applied_minus_sampled_error_m_max_abs": _round(accumulated, 12),
    }
    env.close()

    # the same (seed, target) gives the same realisation in any environment instance
    first = make_fixed_env(target_file=target_file, seed=0, disturbance_scale=1.0)
    second = make_fixed_env(target_file=target_file, seed=0, disturbance_scale=1.0)
    gap = 0.0
    for k in range(500):
        left, _ = first.reset(seed=k, options={"target_index": k % len(targets)})
        right, _ = second.reset(seed=k, options={"target_index": k % len(targets)})
        gap = max(gap, float(np.abs(left - right).max()))
        for _ in range(5):
            left, *_ = first.step(np.zeros(6))
            right, *_ = second.step(np.zeros(6))
        gap = max(gap, float(np.abs(first.cmd - second.cmd).max()))
    out["same_seed_same_realisation_max_abs_diff"] = _round(gap, 12)
    first.close()
    second.close()
    return out


def _legacy_trace(model_path, target, seed, actions, magnitudes):
    """reset() and step() of pure_mujoco_env.py as shipped in the handoff, copied verbatim.
    Returns the observation / reward / flags of every step until the episode ends."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    ctrl_low = model.actuator_ctrlrange[:, 0].astype(np.float64)
    ctrl_high = model.actuator_ctrlrange[:, 1].astype(np.float64)
    nu = int(model.nu)

    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(model, data)
    observed_target = target + rng.normal(0.0, magnitudes["target_noise_std"], size=3)
    init_noise = rng.normal(0.0, magnitudes["init_joint_noise_std"], size=nu)
    init_ctrl = np.clip(np.zeros(nu) + init_noise, ctrl_low, ctrl_high)
    data.ctrl[:nu] = init_ctrl
    data.qpos[:nu] = init_ctrl
    mujoco.mj_forward(model, data)

    def obs():
        tcp = data.site_xpos[tcp_id].copy()
        return np.concatenate(
            [observed_target, tcp, data.qpos[:nu].copy(), data.ctrl[:nu].copy(), observed_target - tcp]
        ).astype(np.float32)

    trace = [obs().copy()]
    step_count = 0
    for action in actions:
        noise = rng.normal(0.0, magnitudes["control_noise_std"], size=nu)
        ctrl = data.ctrl[:nu] + action * 0.08 + noise
        data.ctrl[:nu] = np.clip(ctrl, ctrl_low, ctrl_high)
        for _ in range(20):
            mujoco.mj_step(model, data)
        step_count += 1
        tcp = data.site_xpos[tcp_id].copy()
        error = float(np.linalg.norm(tcp - target))
        success = error <= 0.025
        reward = -10.0 * error - 0.01 * float(np.linalg.norm(action))
        if success:
            reward += 5.0
        trace.append((obs().copy(), reward, bool(success), step_count >= 80))
        if success or step_count >= 80:
            break
    return trace


def audit_legacy_equivalence(target_file=DEFAULT_TEST_TARGETS, episodes=40) -> dict:
    """Default and legacy-magnitude arguments of the upgraded env against the verbatim
    reference, with identical action sequences."""
    targets = load_targets(target_file)
    out = {}
    for label, magnitudes in {
        "default_arguments": {"target_noise_std": 0.0, "control_noise_std": 0.0, "init_joint_noise_std": 0.0},
        "legacy_disturbance": LEGACY_PPO_DISTURBANCE,
    }.items():
        env = JetArmPureMujocoReachEnv(
            target_file=target_file,
            model_path=DEFAULT_MODEL_PATH,
            target_noise_std=magnitudes["target_noise_std"],
            control_noise_std=magnitudes["control_noise_std"],
            init_joint_noise_std=magnitudes["init_joint_noise_std"],
        )
        actions_rng = np.random.default_rng(12345)
        action_bank = [actions_rng.uniform(-1.0, 1.0, size=6) for _ in range(episodes * 80)]
        max_obs, max_reward, compared, same_length = 0.0, 0.0, 0, True
        for episode in range(episodes):
            index = episode % len(targets)
            seed = 7000 + episode
            actions = action_bank[episode * 80 : (episode + 1) * 80]
            reference = _legacy_trace(DEFAULT_MODEL_PATH, targets[index], seed, actions, magnitudes)
            obs, _ = env.reset(seed=seed, options={"target_index": index})
            current = [obs.copy()]
            for action in actions:
                obs, reward, terminated, truncated, _ = env.step(action)
                current.append((obs.copy(), float(reward), bool(terminated), bool(truncated)))
                if terminated or truncated:
                    break
            same_length = same_length and len(current) == len(reference)
            for mine, theirs in zip(current[1:], reference[1:]):
                max_obs = max(max_obs, float(np.abs(mine[0] - theirs[0]).max()))
                max_reward = max(max_reward, abs(mine[1] - theirs[1]))
                compared += 1
            max_obs = max(max_obs, float(np.abs(current[0] - reference[0]).max()))
        env.close()
        out[label] = {
            "magnitudes": magnitudes,
            "episodes": episodes,
            "steps_compared": compared,
            "same_episode_lengths": same_length,
            "max_abs_observation_diff": max_obs,
            "max_abs_reward_diff": max_reward,
            "identical": bool(same_length and max_obs == 0.0 and max_reward == 0.0),
        }
    return out


def audit_legacy_conditions() -> dict:
    """Static facts of the legacy scripts that the revision responds to."""
    evaluate = ROOT / "experiments" / "evaluate_all_methods.py"
    lines = evaluate.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("def evaluate_ppo"))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("def ")), len(lines))
    zero_noise = [
        {"line": i + 1, "text": lines[i].strip()}
        for i in range(start, end)
        if re.search(r"(target_noise_std|control_noise_std|init_joint_noise_std)\s*=\s*0\.0", lines[i])
    ]
    cem = ROOT / "experiments" / "cem_direct.py"
    cem_text = cem.read_text(encoding="utf-8")
    lift = re.search(r"DEFAULT_SUCCESS_HEIGHT_GAIN_M\s*=\s*([0-9.]+)", cem_text)
    return {
        "legacy_ppo_test_noise": {
            "file": "experiments/evaluate_all_methods.py",
            "function": "evaluate_ppo",
            "zero_noise_lines": zero_noise,
            "note": "both PPO variants were tested with target/control/initial noise set to 0",
        },
        "legacy_cem_task": {
            "file": "experiments/cem_direct.py",
            "success_rule": "two-sided finger contact with the cube and a lift of at least lift_height_m",
            "lift_height_m": float(lift.group(1)) if lift else None,
            "ppo_success_rule": "tcp within 0.025 m of the target (reaching, no gripper)",
        },
    }
