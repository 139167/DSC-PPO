# DSC-PPO 变体实现说明

[English](DSC_PPO_IMPLEMENTATION.md) | **简体中文**

本文件说明仓库中 `experiments/pure_mujoco_env.py`、`experiments/train_dsc_ppo.py` 与 `experiments/evaluate_steady_hold.py` 对论文 §2.2 **DSC-PPO**（Damped Safety-Constrained PPO）训练变体的完整实现。

---

## 1. 与原版 PPO 的三处差异

| 项目 | 原版（仓库已实现） | DSC-PPO（论文 §2.2） |
|---|---|---|
| 成功判据 | 单步 `d_t ≤ 25 mm` 即成功并终止 | 连续 10 步（0.4 s）都满足 `d_t ≤ 25 mm` 才成功 |
| 奖励 | `r_t = -10 d_t - 0.01‖a_t‖₂ + 5·1[success]` | 在原奖励上增加末段阻尼、抗反弹、软限位与出界四项 |
| 训练课程 | 固定扰动（0× 或 1.0×），固定判据 | 两阶段：前 140k 步 5 步保持 + 轻扰动；后 260k 步 10 步保持 + 0×/0.5–1.5× 混合扰动 |

## 2. 奖励（扩展稿式 (6)；早期报告式 2.5）

```
r'_t = r_t
       - 0.02 * ||Δa_t||_2                                  # 全局动作平滑
       - 1[d_t <= 0.038 m] * (0.20 * ||Δa_t||_2 + 0.12 * ||a_t||_2)   # 末段阻尼
       - Σ_i (3 * v_i + 10 * v_i²)                          # 软限位裕度（i = 1..4）
       - 1.5 * 1[exit]                                      # 出界反弹惩罚
```

其中：

- `pure_mujoco_env.py` 的基础奖励为 `r_t = -10.0 * d_t - 0.01 * ||a_t||_2 + 5.0 * 1[success]`（`d_t` 为米制末端误差；文稿中以归一化简记形式展示，省略了 `-10` 与 `5` 常数权重）。
- `Δa_t = a_t - a_{t-1}`，`a_{-1} = 0`；`a_t` 是归一化动作（`[-1,1]^6`），`r_t` 与 `r'_t` 统一使用 L2 范数 `||Δa_t||_2`、`||a_t||_2`。
- `v_i = max(0, 0.20 - m_i)`，`m_i` 是 `joint1..joint4` 到执行器 ctrl 限位的最小距离（rad，`DSC_SOFT_MARGIN_RAD = 0.20`）。
- `1[exit]`（惩罚 `exit_penalty = 1.5`）在回合曾进入 25 mm 容差（`ever_reached=True`）后从容差内越界离开（`d_t > 0.025 m`）的当步触发，`info["exit_count"]` 记录出界次数，`info["rebounded"]` 记录是否发生到达后反弹。
- 物理 MuJoCo 模型与 11,597 参数 MLP 网络结构与原版 PPO 完全一致。

## 3. 保持判据

在 `step()` 内维护一个计数器：

```python
in_tolerance = error <= self.success_threshold_m      # 25 mm
self.hold_count = self.hold_count + 1 if in_tolerance else 0
success = self.hold_count >= self.hold_steps          # 训练期 5 或 10，评估期 10
terminated = bool(success)
```

注意：

- 原版在 `success` 时立即终止；DSC-PPO 要等 `hold_count` 达标才终止。
- 失败回合仍以 `max_steps` 截断，末段误差取最后 10 步（`TAIL_STEPS`），与仓库现有的失效分类一致。
- 扩展稿表 8（早期报告表 3.5）的四个指标可由现有 `info` 直接汇总：稳态成功率（`hold_count` 达标）、到达后反弹率（曾进入容差又离开）、限位饱和率（`hit_joint_limit`）、末段误差（`final_error_mm`）。

## 4. 两阶段课程

论文给出的日程：

| 阶段 | 步数 | 保持步数 | 扰动 |
|---|---:|---:|---|
| 阶段 1 | 0–140k | 5 步（0.2 s） | `0.5×` 复合扰动 |
| 阶段 2 | 140k–400k | 10 步（0.4 s） | 每回合采样：`25%` 无扰动（`0.0×`），`75%` `U(0.5, 1.5)×` 复合扰动 |

在 `experiments/train_dsc_ppo.py` 中已实现：

1. `JetArmPureMujocoReachEnv` 暴露 `hold_steps`、`terminate_on_success`、`use_dsc_reward` 与 `set_curriculum_stage(...)`（默认参数下与原版 PPO 逐位一致）。
2. `DSCCurriculumAndValCallback` 在步数越过 `stage1_steps = 140_000` 时切换至 `hold_steps = 10`、`random_scale_range = (0.5, 1.5)`、`clean_prob = 0.25`。
3. `SteadyHoldValidator` 在完整 80 步验证回合上选优，输出 `results/dsc_ppo/seed_<seed>/` 下的 `best_model.zip`、`final_model.zip`、`val_log.csv`、`train_episodes.csv` 与 `run_config.json`。
4. `experiments/evaluate_steady_hold.py` 对 `Vanilla Undisturbed PPO`、`Vanilla Disturbed PPO` 与 `DSC-PPO (Ours)` 在全倍率与全评估种子下执行 80 步评估，生成 `steady_hold_per_episode.csv`、`steady_hold_summary.csv` 与 `steady_hold_target36_traj.csv`。

## 5. 评估协议（扩展稿表 8 / 图 9；早期报告表 3.5 / 图 3.6）

- 测试集：`data/target_splits/test_targets_100.csv`，3 个评估种子（1000/2000/3000）。
- 每个回合固定跑满 80 步（不因"首次到达"提前终止），这样才能观察反弹与末段误差。
- 指标定义：
  - **0.4 s 稳态成功率**：最后 10 步全部 ≤25 mm；
  - **首次到达率**：回合内曾 ≤25 mm；
  - **到达后反弹率**：80 步内曾进入 25 mm、之后至少离开一次（表 8 所用评估 CSV 以全部回合为分母；验证回调另存过“到达回合条件反弹率”）；
  - **限位饱和率**：任一 joint1–joint4 连续 ≥3 步处于限位带（`LIMIT_BAND_RAD=0.03`）；
  - **末段误差**：最后一步的 `final_error_mm`。

## 6. 回归测试与校验

`experiments/test_core.py`（`DSCPpoTests`）验证以下行为：

1. 默认参数（`hold_steps=1`、`terminate_on_success=True`、`use_dsc_reward=False`）与原版 PPO 环境逐步一致。
2. 连续保持计数在离开 25 mm 容差时归零，触发 `info["rebounded"]`、递增 `info["exit_count"]`，并施加 `exit_penalty = 1.5`。
3. 末端误差进入 `0.038 m` 激活阻尼惩罚，`joint1..joint4` 进入 `0.20 rad` 裕度带激活软限位惩罚。
4. `set_curriculum_stage(...)` 正确切换 `hold_steps` 与阶段 2 的混合扰动采样（`0.0×` + `0.5..1.5×`）。
5. 稳态评估模式（`terminate_on_success=False`）强制跑满 80 步，便于统计稳态保持成功率、反弹率与末段误差。
