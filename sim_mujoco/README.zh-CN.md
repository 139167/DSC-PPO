# sim_mujoco

[English](README.md) | **简体中文**

MuJoCo 上的 JetArm 可达任务仿真工程：环境、训练、基线、鲁棒性评估、实机记录统计与作图。本目录包含论文仿真实验的全部脚本与流程。仓库导航见根目录 [`../README.md`](../README.md)，逐文件说明见 [`../docs/CODE_MAP.md`](../docs/CODE_MAP.md)，复现步骤见 [`../docs/REPRODUCTION.md`](../docs/REPRODUCTION.md)。报告生成脚本期望 `../docs/src/` 的正文源文件（本发布未包含，缺失时会跳过）。

## 一键复现

```bash
pip install -r requirements.txt          # 版本见 requirements.txt，CPU 即可
bash run_all.sh                          # 体检 → 训练 → 评估 → 实机统计 → 作图 → 报告 → 复核（约 1 小时，12 核）
python experiments/verify_report.py      # 只做复核：报告是否与 results/ 中的数据一致
```

`run_all.sh` 会覆盖 `results/` 和 `figures/`，已有结果时会先询问。各步也可以单独运行（都在本目录下执行）：

| 步骤 | 命令 | 产出 |
|---|---|---|
| 回归测试 | `python experiments/test_core.py` | 19 项测试（CEM 更新规则、扰动语义、与原环境的逐位兼容、DSC-PPO 奖励/保持/课程、失效分类、统计口径、实机记录） |
| 体检 | `python experiments/audit_environment.py` | `results/environment_audit.json`、`.md`、`environment_audit_reachability.csv` |
| PPO 训练 | `python experiments/train_ppo_no_disturbance.py --seed 20260817`（`..._with_disturbance.py` 同理；种子 20260817 / 20260818 / 20260819） | `results/ppo_<variant>/seed_<seed>/`：`best_model.zip`、`final_model.zip`、每 5 万步一个快照、`val_log.csv`、`train_episodes.csv`、`run_config.json` |
| DSC-PPO 训练 | `python experiments/train_dsc_ppo.py --seed 20260817`（种子 20260817 / 20260818 / 20260819） | `results/dsc_ppo/seed_<seed>/`：`best_model.zip`、`final_model.zip`、`val_log.csv`、`train_episodes.csv`、`run_config.json` |
| 同任务 CEM | `python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817` | `results/cem_reaching_<variant>/seed_<seed>/`：`cem_policy.json`、`training_log.csv`、`run_config.json` |
| 固定构型随机搜索 | `python experiments/train_numeric_optimization.py` | `results/numeric_optimization_config.json`、`numeric_optimization_search.csv` |
| 评估套件（实验 A–E） | `python experiments/evaluate_robustness_suite.py --workers 12`（`--reuse` 只重建表格） | `results/main_baseline_comparison.csv`、`robustness_curve_summary.csv`、`single_vs_composite_ablation.csv`、`failure_breakdown.csv`、`region_success.csv`、`paired_comparison.csv`、`checkpoint_sensitivity.csv`、`cem_configuration_sensitivity.csv`、`training_budget_snapshots.csv`、`training_convergence.csv`、`suite_per_episode.csv` |
| 稳态保持评估（80 步） | `python experiments/evaluate_steady_hold.py` | `results/steady_hold_per_episode.csv`、`steady_hold_summary.csv`、`steady_hold_target36_traj.csv` |
| 实机记录（实验 F） | `python experiments/analyze_real_robot_trials.py` | `results/real_robot_summary.csv`、`.md`、`.json`、`real_robot_trials.csv`、`real_robot_failure_modes.csv` |
| 作图 | `python experiments/plot_revised_figures.py`（`--only convergence robustness diagrams`） | `figures/`，300 DPI；示意图含中文，需要一个中文字体 |
| 报告 | `python experiments/build_report.py` | `../docs/REVISED_PAPER_REPORT.md`、`../docs/tables/*.md`、`../docs/paper_numbers.json` |
| 复核 | `python experiments/verify_report.py` | 从原始数据重算关键数字并与报告逐格比对 |

补充实验不在 `run_all.sh` 中重跑：`extended_budget_check.py`（80 万步延长检查）、`results/cem_configurations/`（CEM 替代配置）、`results/legacy_pipeline_rerun/`（原始脚本的重跑核对）。它们生成的结果不在本 git 检出中，需要在本机重跑。

## 报告的生成方式

报告正文在 `../docs/src/*.md`，其中不含手工录入的实验数值：表格用 `{{table:名称}}`、数字用 `{{n:名称}}`、原报告中未改动的段落用 `{{keep:章节号}}` 标记，由 `build_report.py` 在生成时从 `results/` 填入。修改报告请编辑 `docs/src/`，然后重新运行 `build_report.py` 和 `verify_report.py`；不要直接编辑 `REVISED_PAPER_REPORT.md`。

## 环境接口（`experiments/pure_mujoco_env.py`）

```python
from common import make_fixed_env

# 复合扰动，倍率 s（0 为无扰动）；四类扰动可各自关闭
env = make_fixed_env(target_file=..., seed=0, disturbance_scale=1.0,
                     use_visual_noise=True, use_joint_zero_offset=True,
                     use_link_length_error=True, use_exec_noise=True)
```

1.0× 对应的强度：视觉观测偏置 XY ±5 mm、Z ±3 mm；关节零位偏差 ±1.5°；连杆长度误差 ±2 mm；控制噪声 0.01 rad、初始位形噪声 0.03 rad。回合 i 在评估种子 s 下的扰动由 `default_rng(s + i)` 产生，与策略无关。不传 `disturbance_scale` 时环境与交接版逐位一致（直接使用传入的幅值）。

每个回合的 `info` 带有 `final_error_mm`、`min_error_mm`、`hit_joint_limit`、`limit_joints`、`target_region`、`failure_category` 以及当回合的扰动实现。

---

# 以下为交接包的原有说明（旧流程，保留备查）

# sim_mujoco

一个用于 MuJoCo 仿真与实验的项目目录，包含机器人模型验证、场景编译、控制实验和结果分析脚本。

## 目录结构

- `sim_mujoco/`：MuJoCo 模型、验证脚本和相关资源。
- `experiments/`：训练、评估、绘图和实验报告脚本。

## 快速开始

进入项目目录后，可以根据需要运行对应脚本：

```bash
python sim_mujoco/verify_mujoco.py
```

或运行实验相关脚本：

```bash
python experiments/evaluate_all_methods.py
```

## CEM 直接抓取实验

CEM 实验是独立流程，不和 PPO / Original / Numerical Opt. 四组实验混在一起。它不调用 IK，也不训练 PPO；CEM 在训练集上搜索一个直接控制策略。训练时，每个 episode 中策略会根据目标物体位置、当前 tcp 位置、物体位置、关节状态、当前控制量和阶段信息，逐步输出 MuJoCo actuator action。

为控制 CEM 与原 PPO 的训练交互预算差异，CEM 默认参数已调整为：`population_size=25`、`elite_frac=0.2`、`iterations=10`、`train_batch_size=5`、`max_steps=80`，因此单个 variant 的高层环境步预算为 `25 × 10 × 5 × 80 = 100000`，与 PPO 默认 `total_timesteps=100000` 对齐。CEM 仍使用与 PPO 一致的基础实验参数：`seed=20260817`、同一 train/test split、`max_steps=80`、`settle_steps=20`、`action_scale=0.08`。扰动组也使用和 PPO 扰动训练一致的噪声：`target_noise_std=0.005`、`control_noise_std=0.01`、`init_joint_noise_std=0.03`。需要注意的是，该调整只保证训练预算对齐；PPO 原始环境是 reaching 任务，CEM 是 grasp-and-lift 基线，二者成功率和误差指标不应解释为严格同任务算法对比。

训练 CEM 无扰动和扰动两组策略：

```bash
python experiments/cem_direct.py train --variant both
```

用训练好的两组 CEM 策略评估 100 个测试目标物体：

```bash
python experiments/cem_direct.py eval --variant both --object-count 100
```

也可以训练后立刻评估两组：

```bash
python experiments/cem_direct.py all --variant both --object-count 100
```

运行多个独立 CEM run，并把多个 run 的结果合并到同一个输出目录：

```bash
python experiments/cem_direct.py all --variant both --object-count 100 --runs 5
```

多 run 时会自动使用 `seed + run_id`，例如默认 seed 下 run 0/1/2 分别使用 `20260817`、`20260818`、`20260819`。

只运行单组实验：

```bash
python experiments/cem_direct.py all --variant no_disturbance --object-count 100
python experiments/cem_direct.py all --variant with_disturbance --object-count 100
```

生成 CEM 扰动/无扰动对比图像：

```bash
python experiments/plot_cem_direct.py
```

可视化单个目标的抓取过程：

```bash
python experiments/cem_direct.py view --target-index 0
```

默认会把完整 episode 慢放到约 6 秒。也可以手动调整播放时长或循环回放：

```bash
python experiments/cem_direct.py view --target-index 0 --view-seconds 10
python experiments/cem_direct.py view --target-index 0 --loop-view
```

如果在 WSL2 中运行，需要启用 WSLg 或配置可用的 X server / OpenGL 显示环境。CEM 脚本主要使用 MuJoCo 物理仿真和 NumPy 采样，训练默认走 CPU；`--cuda` 对这个 CEM 实现没有实际加速作用。CUDA 更适用于 `stable-baselines3` / PyTorch PPO 训练。

主要输出：

- `results/cem_direct_grasp/no_disturbance/cem_policy.json`：无扰动 CEM 策略参数。
- `results/cem_direct_grasp/with_disturbance/cem_policy.json`：扰动训练 CEM 策略参数。
- `results/cem_direct_grasp/no_disturbance/training_log.csv`：无扰动 CEM 训练日志。
- `results/cem_direct_grasp/with_disturbance/training_log.csv`：扰动 CEM 训练日志。
- `results/cem_direct_grasp/no_disturbance/summary.json`：无扰动 CEM 在 100 个测试目标上的汇总指标。
- `results/cem_direct_grasp/with_disturbance/summary.json`：扰动 CEM 在 100 个测试目标上的汇总指标。
- `results/cem_direct_grasp/cem_disturbance_summary.csv`：两组 CEM 的成功率、平均误差、中位数误差、p90、最大误差、标准差和失败数对比；多 run 时包含 `run_id` 和 `seed`。
- `results/cem_direct_grasp/cem_disturbance_per_object_results.csv`：两组 CEM 的逐物体评估结果；多 run 时包含所有 run 的逐目标结果。
- `results/cem_direct_grasp/cem_error_consistency_per_target.csv`：按 `(run_id, target_id)` 配对后的正负误差差值。
- `results/cem_direct_grasp/cem_error_consistency_summary.csv`：每个 run 和所有 run 合并后的正负误差、一致性统计表。
- `results/cem_direct_grasp/cem_error_consistency_summary.json`：一致性统计的 JSON 版本。
- `figures/cem_direct_grasp/cem_success_rate_mean_bar.png`：两种方法的平均抓取成功率柱状图，两个柱子分别表示无扰动 CEM 和扰动 CEM。
- `figures/cem_direct_grasp/cem_success_rate_boxplot.png`：两种方法的成功率箱线图，每个箱子的数据为多个 run 的抓取成功率，并标出 5 数统计和 outliers。
- `figures/cem_direct_grasp/cem_grasp_error_boxplot.png`：两种方法的抓取误差箱线图，每个箱子的数据为逐目标抓取误差，并标出 5 数统计和 outliers。
- `figures/cem_direct_grasp/cem_no_disturbance_error_distribution_overlay.png`：无扰动 CEM 的多 run 误差分布叠加直方图。
- `figures/cem_direct_grasp/cem_with_disturbance_error_distribution_overlay.png`：扰动 CEM 的多 run 误差分布叠加直方图。
- `figures/cem_direct_grasp/cem_no_disturbance_grasp_error_by_object.png`：无扰动 CEM 每个目标的抓取误差图。
- `figures/cem_direct_grasp/cem_with_disturbance_grasp_error_by_object.png`：扰动 CEM 每个目标的抓取误差图。

## SAC 强化学习实验

SAC 实验使用 `stable_baselines3.SAC`，环境参数与 PPO 保持一致：`seed=20260817`、同一 train/test split、`total_timesteps=100000`、`max_steps=80`、`settle_steps=20`、`action_scale=0.08`。扰动组使用与 PPO 相同的训练扰动：`target_noise_std=0.005`、`control_noise_std=0.01`、`init_joint_noise_std=0.03`。最终评估默认在无扰动 test set 上进行。

训练 SAC 无扰动和扰动两组模型：

```bash
/usr/bin/python3 experiments/train_sac.py train --variant both
```

评估两组 SAC 模型：

```bash
/usr/bin/python3 experiments/train_sac.py eval --variant both
```

快速只评估前 20 个测试目标：

```bash
/usr/bin/python3 experiments/train_sac.py eval --variant both --object-count 20
```

也可以训练后立刻评估：

```bash
/usr/bin/python3 experiments/train_sac.py all --variant both
```

只运行单组实验：

```bash
/usr/bin/python3 experiments/train_sac.py all --variant no_disturbance
/usr/bin/python3 experiments/train_sac.py all --variant with_disturbance
```

如需指定 CUDA：

```bash
/usr/bin/python3 experiments/train_sac.py all --variant both --device cuda
```

如果只是快速试跑，可以先降低训练步数、环境 episode 长度和网络更新频率：

```bash
/usr/bin/python3 experiments/train_sac.py train --variant with_disturbance --total-timesteps 20000 --max-steps 50 --train-freq 4 --gradient-steps 1
```

生成 SAC 扰动/无扰动对比图像：

```bash
/usr/bin/python3 experiments/plot_sac.py
```

查看指定 target 的评估数据或最大误差目标：

```bash
/usr/bin/python3 experiments/plot_sac.py --target-index 0
/usr/bin/python3 experiments/plot_sac.py --variant with_disturbance --top-failures 10
```

可视化单个测试目标的 SAC 回放：

```bash
/usr/bin/python3 experiments/train_sac.py view --variant with_disturbance --target-index 0
```

默认会把完整 episode 慢放到约 6 秒。也可以手动调整播放时长或循环回放：

```bash
/usr/bin/python3 experiments/train_sac.py view --variant with_disturbance --target-index 0 --view-seconds 10
/usr/bin/python3 experiments/train_sac.py view --variant with_disturbance --target-index 0 --loop-view
```

主要输出：

- `results/sac_no_disturbance/final_model.zip`：无扰动 SAC 模型。
- `results/sac_with_disturbance/final_model.zip`：扰动 SAC 模型。
- `results/sac_no_disturbance/run_config.json`：无扰动 SAC 训练配置。
- `results/sac_with_disturbance/run_config.json`：扰动 SAC 训练配置。
- `results/sac_disturbance_summary.csv`：两组 SAC 的成功率、平均误差、中位数误差、p90、最大误差、标准差和失败数对比。
- `results/sac_per_target_results.csv`：两组 SAC 的逐目标评估结果。
- `figures/sac/sac_disturbance_success_rate.png`：SAC 扰动/无扰动成功率对比图。
- `figures/sac/sac_disturbance_error_metrics.png`：SAC 平均误差、中位数误差、p90 和最大误差对比图。
- `figures/sac/sac_disturbance_per_target_error.png`：SAC 两组逐目标误差曲线。
- `figures/sac/sac_no_disturbance_error_by_target.png`：无扰动 SAC 每个目标的末端误差图。
- `figures/sac/sac_with_disturbance_error_by_target.png`：扰动 SAC 每个目标的末端误差图。

## 说明

本项目主要用于 MuJoCo 环境下的机器人仿真验证与算法实验。运行前请确保已经安装 Python、MuJoCo 以及项目所需的依赖。
