# DSC-PPO VARIANT: IMPLEMENTATION SPEC

[**English**](DSC_PPO_IMPLEMENTATION.md) | [简体中文](DSC_PPO_IMPLEMENTATION.zh-CN.md)

This document specifies how to implement the **DSC-PPO** (Damped Safety-Constrained PPO) training variant from paper §2.2 on top of the released `experiments/pure_mujoco_env.py`. It is a **reference spec** assembled from Eq. 2.5, not the original training code behind Table 3.5; the paper does not disclose every implementation detail, so known and open choices are marked separately.

---

## 1. Three differences from vanilla PPO

| Item | Vanilla (implemented in the repo) | DSC-PPO (paper §2.2) |
|---|---|---|
| Success criterion | Single step with `d_t ≤ 25 mm` succeeds and terminates | Success only after 10 consecutive steps (0.4 s) with `d_t ≤ 25 mm` |
| Reward | `r_t = -10 d_t - 0.01‖a_t‖₂ + 5·1[success]` | Adds terminal damping, anti-rebound, soft-limit and out-of-tolerance terms |
| Training curriculum | Fixed disturbance (0× or 1.0×), fixed criterion | Two stages: first 140k steps with 5-step hold + light disturbance; last 260k with 10-step hold + mixed 0×/0.5–1.5× disturbance |

## 2. Reward (paper Eq. 2.5)

```
r'_t = r_t
       - 0.02 * ||da_t||^2                                  # global action smoothing
       - 1[d_t <= 38 mm] * (0.20 * ||da_t||^2 + 0.12 * ||a_t||^2)   # terminal damping
       - sum_i (3 * v_i + 10 * v_i^2)                       # soft-limit margin (i = 1..4)
       - 1.5 * 1[exit]                                      # out-of-tolerance penalty
```

where:

- `da_t = a_t - a_{t-1}` with `a_{-1} = 0`; `a_t` is the normalized action (`[-1,1]^6`).
- `v_i = max(0, 0.20 - m_i)`, and `m_i` is the minimum distance from joint `i` to its actuator limit (rad), for joints 1–4 only.
- The trigger for `1[exit]` is not fully specified. The paper only says "out-of-tolerance rebound penalty". A reasonable choice is to record 1 on the step where the TCP leaves the 25 mm tolerance after having entered it (optionally count the number of exits); log the count in `info` for ablation.
- The paper states that the physical model and the 11,597-parameter network are unchanged, so do not change the network or PPO hyper-parameters.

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
- All four metrics of Table 3.5 can be aggregated from the existing `info`: steady-hold success (`hold_count` reached), post-arrival rebound (entered tolerance then left), limit saturation (`hit_joint_limit`), and terminal error (`final_error_mm`).

## 4. Two-stage curriculum

Schedule given in the paper:

| Stage | Steps | Hold | Disturbance |
|---|---:|---:|---|
| Stage 1 | 0–140k | 5 steps (0.2 s) | light composite disturbance (magnitude not given; 0.5× suggested) |
| Stage 2 | 140k–400k | 10 steps (0.4 s) | one scale sampled per episode from {0×, 0.5×, 1.0×, 1.5×} |

Implementation (SB3 callback):

1. Expose mutable `hold_steps` and `disturbance_scale` (or a per-episode scale sampler) on the environment.
2. Customize `BaseCallback._on_step`: when `num_timesteps` crosses 140k, update the attributes of `training_env.envs[0].unwrapped` and reset that episode.
3. Reuse `ppo_training.train_ppo()` for everything else, swapping only the reward and the criterion for the DSC versions.

## 5. Evaluation protocol (paper Table 3.5)

- Test set: `data/target_splits/test_targets_100.csv`, 3 evaluation seeds (1000/2000/3000).
- Each episode runs the full 80 steps (no early stop at "first arrival") so that rebound and terminal error can be observed.
- Metric definitions:
  - **0.4 s steady-hold success**: all of the last 10 steps are within 25 mm;
  - **first-arrival rate**: the episode was within 25 mm at some point;
  - **post-arrival rebound rate**: was within 25 mm but the last step is outside;
  - **limit saturation rate**: any of joints 1–4 stays in the limit band (`LIMIT_BAND_RAD=0.03`) for ≥3 consecutive steps;
  - **terminal error**: `final_error_mm` of the last step.

## 6. Known uncertainties

| Item | Paper information | Suggestion |
|---|---|---|
| Definition of `1[exit]` | Only "out-of-tolerance rebound penalty 1_exit" | Implement as in section 2 and ablate with/without it |
| Stage-1 "light disturbance" magnitude | Not given | 0.5×, or sample 0×–0.5× |
| Normalization of `m_i` | Only "0.20 rad joint soft-limit margin" | Use actuator ctrl limits (rad), excluding joint5/gripper |
| Whether joint5 is damped | Not stated | Apply action smoothing to all 6 dims; apply the soft-limit term to joints 1–4 only |

## 7. Verification suggestions

After implementing, check at least:

1. With `hold_steps=1` and the new reward terms disabled, results should match the vanilla evaluation protocol (regression guard).
2. Under clean conditions, DSC-PPO terminal error should be much lower than vanilla (paper: 7.7 mm vs 51.2 mm).
3. Limit saturation should approach 0 (paper: 0.0%).
4. If clean steady-hold success is below 95%, first check that the hold counter is reset per episode and that the termination does not fall back to the single-step criterion.

> Again: this is a **specification**, not the original training code behind Table 3.5; reproduced absolute numbers may differ from the paper.
