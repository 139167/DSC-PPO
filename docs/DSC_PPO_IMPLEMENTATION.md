# DSC-PPO VARIANT: IMPLEMENTATION NOTES

[**English**](DSC_PPO_IMPLEMENTATION.md) | [简体中文](DSC_PPO_IMPLEMENTATION.zh-CN.md)

This document describes the **DSC-PPO** (Damped Safety-Constrained PPO) implementation in `experiments/pure_mujoco_env.py`, `experiments/train_dsc_ppo.py`, and `experiments/evaluate_steady_hold.py`.

---

## 1. Three differences from vanilla PPO

| Item | Vanilla (implemented in the repo) | DSC-PPO (paper §2.2) |
|---|---|---|
| Success criterion | Single step with `d_t ≤ 25 mm` succeeds and terminates | Success only after 10 consecutive steps (0.4 s) with `d_t ≤ 25 mm` |
| Reward | `r_t = -10 d_t - 0.01‖a_t‖₂ + 5·1[success]` | Adds terminal damping, anti-rebound, soft-limit and out-of-tolerance terms |
| Training curriculum | Fixed disturbance (0× or 1.0×), fixed criterion | Two stages: first 140k steps with 5-step hold + light disturbance; last 260k with 10-step hold + mixed 0×/0.5–1.5× disturbance |

## 2. Reward (expanded manuscript Eq. (6); earlier report Eq. 2.5)

```
r'_t = r_t
       - 0.02 * ||da_t||_2                                  # global action smoothing
       - 1[d_t <= 0.038 m] * (0.20 * ||da_t||_2 + 0.12 * ||a_t||_2)   # terminal damping
       - sum_i (3 * v_i + 10 * v_i^2)                       # soft-limit margin (i = 1..4)
       - 1.5 * 1[exit]                                      # out-of-tolerance rebound penalty
```

where:

- Base reward in `pure_mujoco_env.py`: `r_t = -10.0 * d_t - 0.01 * ||a_t||_2 + 5.0 * 1[success]` (where `d_t` is TCP error in meters; normalized summary notation in prose omits the constant `-10` / `5` scaling weights).
- `da_t = a_t - a_{t-1}` with `a_{-1} = 0`; `a_t` is the normalized action (`[-1,1]^6`), using L2 norms `||da_t||_2` and `||a_t||_2` consistently across both `r_t` and `r'_t`.
- `v_i = max(0, 0.20 - m_i)`, and `m_i` is the minimum distance from joint `i` to its actuator ctrl limit (rad), for `joint1..joint4` (`DSC_SOFT_MARGIN_RAD = 0.20`).
- `1[exit]` triggers (`exit_penalty = 1.5`) when an episode has already entered the 25 mm tolerance (`ever_reached=True`) and transitions out (`d_t > 0.025 m` after being inside on the prior step); `info["exit_count"]` logs cumulative exits and `info["rebounded"]` records whether an episode exited tolerance after reaching.
- The physical MuJoCo model and the 11,597-parameter MLP policy/value architecture remain identical to vanilla PPO.

## 3. Hold criterion

Maintain a counter inside `step()`:

```python
in_tolerance = error <= self.success_threshold_m      # 25 mm
self.hold_count = self.hold_count + 1 if in_tolerance else 0
success = self.hold_count >= self.hold_steps          # 5 or 10 during training, 10 at evaluation
terminated = bool(success)
```

Notes:

- Vanilla terminates immediately on success; DSC-PPO terminates only when `hold_count` reaches the threshold.
- Failed episodes are still truncated at `max_steps`, and the terminal error uses the last 10 steps (`TAIL_STEPS`), consistent with the existing failure classification.
- All four metrics of expanded Table 8 (earlier report Table 3.5) can be aggregated from the existing `info`: steady-hold success (`hold_count` reached), post-arrival rebound (entered tolerance then left), limit saturation (`hit_joint_limit`), and terminal error (`final_error_mm`).

## 4. Two-stage curriculum

Schedule given in the paper:

| Stage | Steps | Hold | Disturbance |
|---|---:|---:|---|
| Stage 1 | 0–140k | 5 steps (0.2 s) | `0.5x` composite disturbance |
| Stage 2 | 140k–400k | 10 steps (0.4 s) | per-episode sampled: `25%` clean (`0.0x`), `75%` `U(0.5, 1.5)x` composite |

Implemented in `experiments/train_dsc_ppo.py`:

1. `JetArmPureMujocoReachEnv` exposes `hold_steps`, `terminate_on_success`, `use_dsc_reward`, and `set_curriculum_stage(...)` (defaults match vanilla PPO step-for-step).
2. `DSCCurriculumAndValCallback` switches the environment at `stage1_steps = 140_000` to `hold_steps = 10` and `random_scale_range = (0.5, 1.5)` with `clean_prob = 0.25`.
3. `SteadyHoldValidator` evaluates full 80-step rollouts across validation conditions and saves `best_model.zip`, `final_model.zip`, `val_log.csv`, `train_episodes.csv`, and `run_config.json` under `results/dsc_ppo/seed_<seed>/`.
4. `experiments/evaluate_steady_hold.py` runs 80-step steady-hold evaluation (`terminate_on_success=False`) across `Vanilla Undisturbed PPO`, `Vanilla Disturbed PPO`, and `DSC-PPO (Ours)` over `DISTURBANCE_SCALES` and `EVAL_SEEDS`, writing `steady_hold_per_episode.csv`, `steady_hold_summary.csv`, and `steady_hold_target36_traj.csv`.

## 5. Evaluation protocol (expanded Table 8 / Fig. 9; earlier report Table 3.5 / Fig. 3.6)

- Test set: `data/target_splits/test_targets_100.csv`, 3 evaluation seeds (1000/2000/3000).
- Each episode runs the full 80 steps (no early stop at "first arrival") so that rebound and terminal error can be observed.
- Metric definitions:
  - **0.4 s steady-hold success**: all of the last 10 steps are within 25 mm;
  - **first-arrival rate**: the episode was within 25 mm at some point;
  - **post-arrival rebound rate**: entered 25 mm at least once and later exited at least once during the 80 steps (reported over all evaluation episodes in Table 8's CSV; the validation callback also stores a conditional-on-arrival variant);
  - **limit saturation rate**: any of joints 1–4 stays in the limit band (`LIMIT_BAND_RAD=0.03`) for ≥3 consecutive steps;
  - **terminal error**: `final_error_mm` of the last step.

## 6. Verification & regression checks

`experiments/test_core.py` (`DSCPpoTests`) verifies:

1. Default arguments (`hold_steps=1`, `terminate_on_success=True`, `use_dsc_reward=False`) match vanilla PPO step-for-step.
2. Hold-streak counter resets on exit, triggers `info["rebounded"]`, increments `info["exit_count"]`, and subtracts `exit_penalty = 1.5`.
3. Terminal damping activates inside `0.038 m` and `joint1..joint4` soft-limit penalties activate inside `0.20 rad` margin.
4. `set_curriculum_stage(...)` updates `hold_steps` and Stage-2 mixed clean (`0.0x`) + random (`0.5..1.5x`) scale sampling.
5. Steady-hold evaluation (`terminate_on_success=False`) always completes the full 80 steps so steady holding, rebound, and terminal error are measured cleanly.
