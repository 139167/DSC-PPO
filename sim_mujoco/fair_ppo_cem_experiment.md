# Legacy note: CEM budget alignment without retraining PPO

[**English**](fair_ppo_cem_experiment.md) | [简体中文](fair_ppo_cem_experiment.zh-CN.md)

> This is an **archived note** from the earlier 100k-step pipeline. It documents how the CEM baseline was budget-aligned to PPO. The full parameter tables, fitness formula and statistics are in the [Chinese original](fair_ppo_cem_experiment.zh-CN.md). The final paper replaced this grasp-and-lift CEM with a same-task CEM (`experiments/train_cem_reaching.py`).

## Summary

- **PPO is not retrained and not redefined.** The original `JetArmPureMujocoReachEnv` and its hyper-parameters stay unchanged: `n_steps=256`, `batch_size=256`, `n_epochs=8`, `gamma=0.95`, `learning_rate=3e-4`, `clip_range=0.2`, `total_timesteps=100000`, `settle_steps=20`, `max_steps=80`, `action_scale=0.08`.
- **Only the CEM baseline parameters are adjusted** so that its high-level environment-step budget matches PPO's 100k:

```text
population_size 25 x iterations 10 x train_batch_size 5 x max_steps 80 = 100,000
```

- CEM defaults: `population_size=25`, `elite_frac=0.2` (5 elites), `iterations=10`, `train_batch_size=5`, `max_steps=80`, `settle_steps=20`, `action_scale=0.08`, `init_std=0.5`, `min_std=0.03`; disturbance variants reuse PPO's `target_noise_std=0.005`, `control_noise_std=0.01`, `init_joint_noise_std=0.03`.
- **What was aligned:** seed, train/test splits, episode horizon, settle steps and action scale.
- **What remained unfair:** the CEM baseline solves grasp-and-lift while PPO solves reaching, with different observation/action spaces and a fitness that rewards grasp distance and lift height. Equal budget therefore does **not** make the two success rates comparable; the early "PPO is 25x better" claim was invalid for exactly this reason. The final paper uses a same-task CEM instead.

## Running the legacy CEM

```bash
python experiments/cem_direct.py all --variant both --object-count 100
python experiments/plot_cem_direct.py
```

This writes to `results/cem_direct_grasp/` and `figures/cem_direct_grasp/`; it is not part of `run_all.sh` and not used in the final paper.
