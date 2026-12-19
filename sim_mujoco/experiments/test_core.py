"""Regression tests of the pieces the revision's conclusions rest on.

    python experiments/test_core.py

Covers the CEM update rule, the disturbance semantics and legacy compatibility of the
environment, the failure classifier, the statistics convention of the suite and the
real-robot record parsing. Runtime is under a minute.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from common import DEFAULT_MODEL_PATH, DEFAULT_TEST_TARGETS, DISTURBANCE_SCALES, ROOT, load_targets, make_fixed_env
from pure_mujoco_env import LIMIT_STREAK_STEPS, classify_failure, condition
from suite_reports import mean_std_table
from train_cem_reaching import select_elites, update_distribution


class CemUpdateTests(unittest.TestCase):
    def test_elites_are_the_best_candidates(self):
        fitness = [-500.0, -300.0, -410.0, -250.0, -420.0]
        thetas = np.arange(5.0)[:, None]
        elites, best, best_return = select_elites(fitness, thetas, 2)
        self.assertEqual(best_return, -250.0)
        self.assertEqual(best[0], 3.0)
        self.assertEqual(sorted(elites[:, 0].tolist()), [1.0, 3.0])

    def test_plain_update_is_the_elite_statistics(self):
        mean, std = np.full(3, 9.0), np.full(3, 0.5)
        elites = np.array([[0.0, 0.2, 0.4], [0.2, 0.4, 0.6], [0.4, 0.6, 0.8]])
        new_mean, new_std = update_distribution(mean, std, elites, 0.01, smoothing=0.0)
        np.testing.assert_allclose(new_mean, elites.mean(axis=0))
        np.testing.assert_allclose(new_std, elites.std(axis=0))
        self.assertFalse(np.allclose(new_mean, mean), "the distribution must move")

    def test_smoothing_keeps_a_share_of_the_old_distribution(self):
        mean, std = np.full(2, 9.0), np.full(2, 0.5)
        elites = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        new_mean, new_std = update_distribution(mean, std, elites, 0.01, smoothing=0.3)
        np.testing.assert_allclose(new_mean, 0.7 * elites.mean(axis=0) + 0.3 * mean)
        np.testing.assert_allclose(new_std, 0.7 * elites.std(axis=0) + 0.3 * std)

    def test_std_floor(self):
        elites = np.full((3, 2), 0.4)
        _, new_std = update_distribution(np.zeros(2), np.full(2, 0.5), elites, 0.05, smoothing=0.0)
        np.testing.assert_allclose(new_std, 0.05)


class EnvironmentTests(unittest.TestCase):
    def test_disturbance_magnitudes_follow_the_scale(self):
        for scale in DISTURBANCE_SCALES:
            env = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=scale)
            self.assertEqual(env.target_noise_xy_m, 0.005 * scale)
            self.assertEqual(env.target_noise_z_m, 0.003 * scale)
            self.assertEqual(env.joint_zero_offset_deg, 1.5 * scale)
            self.assertEqual(env.link_length_error_m, 0.002 * scale)
            self.assertEqual(env.control_noise_std, 0.01 * scale)
            self.assertEqual(env.init_joint_noise_std, 0.03 * scale)
            self.assertEqual(env.disturbance_label, "clean" if scale == 0 else f"{scale:g}x[visual_noise+joint_zero_offset+link_length_error+exec_noise]")

    def test_single_source_switches(self):
        all_off = {"use_visual_noise": False, "use_joint_zero_offset": False, "use_link_length_error": False, "use_exec_noise": False}
        env = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=1.0, **all_off)
        self.assertEqual(env.disturbance.active_sources, ())
        self.assertEqual(env.disturbance.label, "clean")
        only_visual = condition("visual", 1.5)
        self.assertEqual(only_visual.magnitudes["target_noise_xy_m"], 0.0075)
        self.assertEqual(only_visual.magnitudes["link_length_error_m"], 0.0)
        self.assertEqual(only_visual.label, "1.5x[visual_noise]")

    def test_error_is_measured_against_the_true_target(self):
        env = make_fixed_env(
            target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=2.0,
            use_joint_zero_offset=False, use_link_length_error=False, use_exec_noise=False,
        )
        obs, _ = env.reset(seed=3, options={"target_index": 3})
        bias = env.observed_target - env.target
        self.assertLessEqual(np.abs(bias[:2]).max(), 0.010)
        self.assertLessEqual(abs(bias[2]), 0.006)
        _, _, _, _, info = env.step(np.zeros(6))
        np.testing.assert_allclose(info["error_m"], np.linalg.norm(np.asarray(info["tcp"]) - env.target))
        self.assertFalse(np.isclose(info["error_m"], np.linalg.norm(np.asarray(info["tcp"]) - env.observed_target)))

    def test_same_seed_same_realisation(self):
        first = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=1.5)
        second = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=1.5)
        for index in range(5):
            left, _ = first.reset(seed=index, options={"target_index": index})
            right, _ = second.reset(seed=index, options={"target_index": index})
            np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(first._zero_offset, second._zero_offset)
            np.testing.assert_array_equal(first._link_error, second._link_error)

    def test_link_error_does_not_accumulate(self):
        env = make_fixed_env(
            target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=1.0,
            use_visual_noise=False, use_joint_zero_offset=False, use_exec_noise=False,
        )
        nominal = env._nominal_body_pos.copy()
        for index in range(6):
            obs, _ = env.reset(seed=index, options={"target_index": index})
            applied = env.model.body_pos[env.link_body_ids, 2] - nominal[env.link_body_ids, 2]
            np.testing.assert_allclose(applied, env._link_error, atol=1e-15)
            self.assertLessEqual(np.abs(env._link_error).max(), 0.002)
            # at the zero pose all four offsets point up, so the tcp shifts by their sum
            # (the observation is float32, hence the 1e-6 m tolerance)
            self.assertAlmostEqual(obs[5] - (0.5073922872543335 + env._link_error.sum()), 0.0, places=6)

    def test_joint_limit_flag_needs_a_sustained_saturated_command(self):
        env = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=0.0)
        env.reset(seed=0, options={"target_index": 0})
        for _ in range(LIMIT_STREAK_STEPS - 1):
            _, _, _, _, info = env.step(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
            self.assertFalse(info["hit_joint_limit"])
        env.reset(seed=0, options={"target_index": 0})
        env.cmd[:4] = env.ctrl_high[:4]
        for _ in range(LIMIT_STREAK_STEPS):
            _, _, _, _, info = env.step(np.zeros(6))
        self.assertTrue(info["hit_joint_limit"])
        for joint in ("joint1", "joint2", "joint3", "joint4"):
            self.assertIn(joint, info["limit_joints"])
        # joint5 is on the tool axis: saturating it must not raise the flag
        env.reset(seed=0, options={"target_index": 0})
        env.cmd[:5] = 0.0
        env.cmd[4] = env.ctrl_high[4]
        for _ in range(LIMIT_STREAK_STEPS):
            _, _, _, _, info = env.step(np.zeros(6))
        self.assertFalse(info["hit_joint_limit"])

    def test_legacy_equivalence(self):
        from audit_runtime import _legacy_trace

        targets = load_targets(DEFAULT_TEST_TARGETS)
        settings = (
            {"target_noise_std": 0.0, "control_noise_std": 0.0, "init_joint_noise_std": 0.0},
            {"target_noise_std": 0.005, "control_noise_std": 0.01, "init_joint_noise_std": 0.03},
        )
        actions = np.random.default_rng(7).uniform(-1.0, 1.0, size=(80, 6))
        for magnitudes in settings:
            env = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, **magnitudes)
            for episode in range(3):
                reference = _legacy_trace(DEFAULT_MODEL_PATH, targets[episode], 900 + episode, actions, magnitudes)
                obs, _ = env.reset(seed=900 + episode, options={"target_index": episode})
                np.testing.assert_array_equal(obs, reference[0])
                for step, action in enumerate(actions):
                    obs, reward, terminated, truncated, _ = env.step(action)
                    np.testing.assert_array_equal(obs, reference[step + 1][0])
                    self.assertEqual(reward, reference[step + 1][1])
                    self.assertEqual(terminated, reference[step + 1][2])
                    if terminated or truncated:
                        break
                self.assertEqual(env.step_count, len(reference) - 1)


class ClassifierTests(unittest.TestCase):
    def test_categories(self):
        flat_far = [400.0] * 11
        self.assertEqual(classify_failure(flat_far, 400.0, True), "joint_limit_reachability")
        self.assertEqual(classify_failure(flat_far, 400.0, False), "steady_state_bias")
        self.assertEqual(classify_failure([60.0] * 10 + [70.0], 60.0, False), "divergence")
        self.assertEqual(classify_failure(list(np.linspace(120.0, 80.0, 11)), 80.0, False), "slow_convergence_timeout")
        rebound = [30.0, 34.0, 40.0, 48.0, 52.0, 50.0, 49.0, 48.0, 47.0, 46.0, 45.0]
        self.assertEqual(classify_failure(rebound, 30.0, False), "transient_overshoot_or_oscillation")
        # a joint-limit hit dominates the other classes
        self.assertEqual(classify_failure(rebound, 30.0, True), "joint_limit_reachability")


class StatisticsTests(unittest.TestCase):
    def test_mean_and_std_over_training_seeds(self):
        def row(method, family, variant, seed, rate, error):
            return {
                "method": method, "family": family, "variant": variant, "checkpoint": "best", "seed": seed,
                "condition": "clean", "scale": 0.0, "sources": "none", "success_rate": rate, "mean_error_mm": error,
                "mean_success_error_mm": error, "median_error_mm": error, "p90_error_mm": error + 2.0, "max_error_mm": error + 5.0,
            }

        per_seed = pd.DataFrame(
            [row("PPO w/o Dist.", "ppo", "no_disturbance", 1, 0.8, 10.0), row("PPO w/o Dist.", "ppo", "no_disturbance", 2, 0.9, 11.0),
             row("PPO w/o Dist.", "ppo", "no_disturbance", 3, 1.0, 12.0), row("Original", "baseline", None, "single", 0.0, 500.0)]
        )
        table = mean_std_table(per_seed, ["method", "condition"])
        learned = table[table["method"] == "PPO w/o Dist."].iloc[0]
        self.assertAlmostEqual(learned["success_rate"], 0.9)
        self.assertAlmostEqual(learned["success_rate_std"], float(np.std([0.8, 0.9, 1.0], ddof=1)))
        self.assertEqual(int(learned["n_seeds"]), 3)
        baseline = table[table["method"] == "Original"].iloc[0]
        self.assertEqual(baseline["success_rate"], 0.0)
        self.assertTrue(np.isnan(baseline["success_rate_std"]))


class RealRobotRecordTests(unittest.TestCase):
    def test_counts(self):
        from analyze_real_robot_trials import parse_trials

        trials = parse_trials(ROOT.parent / "real_robot_data" / "real_robot_40_trials.csv")
        valid = [row for row in trials if row["valid"]]
        self.assertEqual(len(trials), 40)
        self.assertEqual([row["trial"] for row in trials if not row["valid"]], ["G26"])
        self.assertEqual(len(valid), 39)
        self.assertEqual(sum(row["success"] for row in valid), 23)
        self.assertEqual(sum(row["success"] for row in valid if row["condition"] == "without"), 13)
        self.assertEqual(sum(row["success"] for row in valid if row["condition"] == "with"), 10)
        self.assertEqual(sum(row["image_reference"] for row in trials), 4)
        self.assertLessEqual(max(row["deviation_cm"] for row in valid if row["success"]), 3.0)
        self.assertGreaterEqual(min(row["deviation_cm"] for row in valid if not row["success"]), 3.5)


class DSCPpoTests(unittest.TestCase):
    def test_dsc_defaults_match_vanilla_step_for_step(self):
        env_a = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=42, disturbance_scale=1.0)
        env_b = make_fixed_env(
            target_file=DEFAULT_TEST_TARGETS,
            seed=42,
            disturbance_scale=1.0,
            hold_steps=1,
            terminate_on_success=True,
            use_dsc_reward=False,
        )
        obs_a, _ = env_a.reset(seed=7, options={"target_index": 2})
        obs_b, _ = env_b.reset(seed=7, options={"target_index": 2})
        np.testing.assert_array_equal(obs_a, obs_b)
        rng = np.random.default_rng(123)
        for _ in range(10):
            act = rng.uniform(-1.0, 1.0, size=6)
            oa, ra, ta, tra, _ = env_a.step(act)
            ob, rb, tb, trb, _ = env_b.step(act)
            np.testing.assert_array_equal(oa, ob)
            self.assertEqual(ra, rb)
            self.assertEqual(ta, tb)
            self.assertEqual(tra, trb)

    def test_dsc_hold_counter_and_exit_penalty(self):
        env = make_fixed_env(
            target_file=DEFAULT_TEST_TARGETS,
            seed=0,
            disturbance_scale=0.0,
            hold_steps=5,
            terminate_on_success=True,
            use_dsc_reward=True,
        )
        env.reset(seed=0, options={"target_index": 0})
        # Simulate TCP exactly at target then leaving tolerance
        original_tcp = env._tcp
        target = env.target.copy()
        env._tcp = lambda: target.copy()
        try:
            _, r1, t1, _, info1 = env.step(np.zeros(6))
            self.assertFalse(t1)
            self.assertEqual(info1["hold_streak"], 1)
            self.assertTrue(info1["ever_reached"])
            _, _, t2, _, info2 = env.step(np.zeros(6))
            self.assertFalse(t2)
            self.assertEqual(info2["hold_streak"], 2)
            # Now force TCP outside 25 mm tolerance to trigger exit rebound penalty (-1.5)
            far = target + np.array([0.05, 0.0, 0.0])
            env._tcp = lambda: far.copy()
            _, r_exit, t_exit, _, info_exit = env.step(np.zeros(6))
            self.assertFalse(t_exit)
            self.assertEqual(info_exit["hold_streak"], 0)
            self.assertEqual(info_exit["exit_count"], 1)
            self.assertTrue(info_exit["rebounded"])
            self.assertLess(r_exit, -1.5)
        finally:
            env._tcp = original_tcp

    def test_dsc_damping_and_soft_margin_penalties(self):
        env_base = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=0.0, use_dsc_reward=False)
        env_dsc = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=0.0, use_dsc_reward=True)
        env_base.reset(seed=0, options={"target_index": 0})
        env_dsc.reset(seed=0, options={"target_index": 0})
        # Place TCP inside 38 mm damping zone (e.g. 30 mm away) and saturate joint1 near ctrl_high
        close_pt = env_base.target + np.array([0.030, 0.0, 0.0])
        env_base._tcp = lambda: close_pt.copy()
        env_dsc._tcp = lambda: close_pt.copy()
        env_base.cmd[0] = env_base.ctrl_high[0] - 0.05  # margin = 0.05 < 0.20 => violation 0.15
        env_dsc.cmd[0] = env_dsc.ctrl_high[0] - 0.05
        act = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0])
        _, rb, _, _, _ = env_base.step(act)
        _, rd, _, _, info_d = env_dsc.step(act)
        # Expected DSC extra penalty: 0.02*0.5 + (0.20*0.5 + 0.12*0.5) + (3*0.15 + 10*0.15^2) > 0.8
        self.assertGreater(rb - rd, 0.75)
        self.assertLess(info_d["min_joint_margin_rad"], 0.20)

    def test_dsc_curriculum_stage_switch_and_multiscale_sampling(self):
        env = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, seed=0, disturbance_scale=0.5, hold_steps=5)
        env.set_curriculum_stage(hold_steps=10, random_scale_range=(0.5, 1.5), clean_prob=0.25)
        self.assertEqual(env.hold_steps, 10)
        labels = set()
        for idx in range(30):
            env.reset(seed=100 + idx, options={"target_index": idx})
            labels.add(env.disturbance_label)
        self.assertIn("clean", labels)
        self.assertGreater(len(labels), 3)

    def test_steady_hold_eval_mode_runs_full_80_steps(self):
        env = make_fixed_env(
            target_file=DEFAULT_TEST_TARGETS,
            seed=0,
            disturbance_scale=0.0,
            hold_steps=10,
            terminate_on_success=False,
            max_steps=80,
        )
        env.reset(seed=0, options={"target_index": 0})
        target = env.target.copy()
        env._tcp = lambda: target.copy()
        steps = 0
        done = False
        while not done:
            _, _, term, trunc, info = env.step(np.zeros(6))
            steps += 1
            done = bool(term or trunc)
        self.assertEqual(steps, 80)
        self.assertTrue(info["steady_hold_success"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
