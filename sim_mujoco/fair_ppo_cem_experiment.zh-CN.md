# PPO 不重训条件下的 CEM 基线参数对齐与公平性说明

[English](fair_ppo_cem_experiment.md) | **简体中文**

本文档说明当前实验设置下，**PPO 保持原训练流程不变**，仅通过调整 **CEM 基线参数**，使 CEM 的训练评估预算与 PPO 默认训练预算一致。

核心结论：

- PPO 不改、不重新定义任务、不新增 grasp-lift PPO 环境。
- PPO 默认训练预算仍为 `100000` 个高层环境交互步。
- CEM 默认参数已调整为：
  - `population_size = 25`
  - `elite_frac = 0.2`
  - `iterations = 10`
  - `train_batch_size = 5`
  - `max_steps = 80`
- 因此 CEM 默认高层环境步预算为：

```text
25 × 10 × 5 × 80 = 100000
```

这与 PPO 的 `total_timesteps=100000` 对齐。

## 1. 相关代码文件

| 文件 | 作用 |
| --- | --- |
| `experiments/train_ppo_no_disturbance.py` | 无扰动 PPO 训练脚本，保持原始 reaching 任务。 |
| `experiments/train_ppo_with_disturbance.py` | 扰动 PPO 训练脚本，保持原始 reaching 任务。 |
| `experiments/pure_mujoco_env.py` | PPO 使用的原始 Gym 环境。 |
| `experiments/cem_direct.py` | CEM 直接抓取训练、评估、fitness、阶段策略和接触检测。 |
| `experiments/common.py` | 默认 seed、target split、模型路径、PPO 环境创建和统一评估函数。 |
| `experiments/evaluate_all_methods.py` | 原始 PPO / Original / Numerical Opt. 的统一 reaching 评估脚本。 |

## 2. PPO 训练参数：保持不变

PPO 参数来源于：

- `experiments/train_ppo_no_disturbance.py`
- `experiments/train_ppo_with_disturbance.py`
- `experiments/pure_mujoco_env.py`
- `experiments/common.py`

### PPO 算法参数

| 参数 | 当前默认值 | 来源 | 说明 |
| --- | ---: | --- | --- |
| `policy` | `MlpPolicy` | 两个 PPO 训练脚本中的 `PPO("MlpPolicy", env, ...)` | 使用 Stable-Baselines3 的 MLP 策略。 |
| `env` | `DummyVecEnv([factory])` | 两个 PPO 训练脚本中的 `env = DummyVecEnv([factory])` | 单环境向量化封装。 |
| `verbose` | `1` | `PPO(..., verbose=1, ...)` | 输出训练日志。 |
| `tensorboard_log` | `log_dir / "tb"` | `PPO(..., tensorboard_log=str(log_dir / "tb"), ...)` | TensorBoard 日志目录。 |
| `n_steps` | `256` | `PPO(..., n_steps=256, ...)` | 每轮更新前收集 256 个环境步。 |
| `batch_size` | `256` | `PPO(..., batch_size=256, ...)` | 每次梯度更新的 batch 大小。 |
| `n_epochs` | `8` | `PPO(..., n_epochs=8, ...)` | 每批 rollout 数据重复优化 8 个 epoch。 |
| `gamma` | `0.95` | `PPO(..., gamma=0.95, ...)` | 折扣因子，保持原始 PPO 设置。 |
| `learning_rate` | `3e-4` | `PPO(..., learning_rate=3e-4, ...)` | PPO 学习率。 |
| `clip_range` | `0.2` | `PPO(..., clip_range=0.2, ...)` | PPO clipped objective 裁剪范围。 |
| `seed` | `20260817` | `PPO(..., seed=args.seed, ...)`，默认来自 `common.DEFAULT_SEED` | PPO 随机种子。 |

### PPO 环境和训练步数参数

| 参数 | 无扰动 PPO | 扰动 PPO | 来源 | 说明 |
| --- | ---: | ---: | --- | --- |
| `total_timesteps` | `100000` | `100000` | 两个 PPO 训练脚本的 `--total-timesteps` 默认值 | PPO 默认训练预算，不改。 |
| `settle_steps` | `20` | `20` | 两个 PPO 训练脚本的 `--settle-steps` 默认值 | 每个高层动作内部执行 20 次 MuJoCo `mj_step`。 |
| `max_steps` | `80` | `80` | `common.make_fixed_env(..., max_steps=80)` 默认值 | 每个 episode 最多 80 个高层环境步。 |
| `action_scale` | `0.08` | `0.08` | `pure_mujoco_env.JetArmPureMujocoReachEnv(..., action_scale=0.08)` 默认值 | 动作缩放系数。 |
| `target_noise_std` | `0.0` | `0.005` | 无扰动脚本固定为 `0.0`；扰动脚本参数默认 `0.005` | 目标观测噪声。 |
| `control_noise_std` | `0.0` | `0.01` | 无扰动脚本固定为 `0.0`；扰动脚本参数默认 `0.01` | 控制噪声。 |
| `init_joint_noise_std` | `0.0` | `0.03` | 无扰动脚本固定为 `0.0`；扰动脚本参数默认 `0.03` | 初始关节噪声。 |
| `log_dir` | `results/ppo_no_disturbance` | `results/ppo_with_disturbance` | 两个 PPO 训练脚本的 `--log-dir` 默认值 | 保持原始 PPO 输出目录。 |

### PPO 原始任务定义

PPO 使用 `experiments/pure_mujoco_env.py` 中的 `JetArmPureMujocoReachEnv`。

| 项目 | 当前定义 | 来源 |
| --- | --- | --- |
| 任务 | reaching | `JetArmPureMujocoReachEnv` |
| 成功条件 | `||tcp - target||_2 <= 0.025` | `pure_mujoco_env.py` 中 `success = error <= self.success_threshold_m` |
| reward | `-10.0 * error - 0.01 * ||action||_2 + 5.0 * I(success)` | `pure_mujoco_env.py` 中 `step()` |
| 误差指标 | tcp 与 target 的欧氏距离 | `info["error_m"]` |

## 3. CEM 参数：按 PPO 预算调整

CEM 参数来源于 `experiments/cem_direct.py` 中的：

- `CemTrainingConfig`
- `parse_args()`

### CEM 当前默认训练参数

| 参数 | 当前默认值 | 来源 | 说明 |
| --- | ---: | --- | --- |
| `population_size` | `25` | `CemTrainingConfig.population_size` / `--population-size` | 每一代采样 25 个候选策略。 |
| `elite_frac` | `0.2` | `CemTrainingConfig.elite_frac` / `--elite-frac` | 每代保留前 20% 候选作为 elite。 |
| `elite_count` | `5` | `max(1, round(population_size × elite_frac))` | `round(25 × 0.2) = 5`。 |
| `iterations` | `10` | `CemTrainingConfig.iterations` / `--iterations` | CEM 分布更新 10 代。 |
| `train_batch_size` | `5` | `CemTrainingConfig.train_batch_size` / `--train-batch-size` | 每个候选在 5 个训练目标上 rollout 并取平均 score。 |
| `max_steps` | `80` | `CemTrainingConfig.max_steps` / `--max-steps` | 每条 rollout 最多 80 个高层控制步，与 PPO episode horizon 一致。 |
| `settle_steps` | `20` | `CemTrainingConfig.settle_steps` / `--settle-steps` | 每个高层控制步执行 20 次 MuJoCo `mj_step`，与 PPO 一致。 |
| `action_scale` | `0.08` | `CemTrainingConfig.action_scale` / `--action-scale` | 策略动作缩放系数，与 PPO 一致。 |
| `init_std` | `0.5` | `CemTrainingConfig.init_std` | CEM 初始采样标准差。 |
| `min_std` | `0.03` | `CemTrainingConfig.min_std` | CEM 每维采样标准差下限。 |
| `grasp_distance_weight` | `1.0` | `CemTrainingConfig.grasp_distance_weight` | CEM fitness 中抓取距离项权重。 |
| `lift_height_weight` | `1.5` | `CemTrainingConfig.lift_height_weight` | CEM fitness 中抬升高度项权重。 |
| `ctrl_penalty` | `1e-4` | `CemTrainingConfig.ctrl_penalty` | CEM fitness 中动作惩罚项权重。 |
| `success_bonus` | `1.0` | `CemTrainingConfig.success_bonus` | CEM 成功时 score 减去 1.0。 |
| `success_height_gain_m` | `0.03` | `DEFAULT_SUCCESS_HEIGHT_GAIN_M` | CEM 抓取成功所需最小抬升高度。 |
| `runs` | `1` | `--runs` | 独立 CEM run 次数。`--runs > 1` 时会使用 `seed + run_id` 训练/评估多次，并写出合并结果。 |
| `out_dir` | `results/cem_direct_grasp` | `--out-dir` | CEM 输出目录。 |

### CEM 无扰动 / 扰动参数

| variant | `target_noise_std` | `control_noise_std` | `init_joint_noise_std` | 来源 |
| --- | ---: | ---: | ---: | --- |
| `no_disturbance` | `0.0` | `0.0` | `0.0` | `CEM_VARIANTS["no_disturbance"]` |
| `with_disturbance` | `0.005` | `0.01` | `0.03` | `CEM_VARIANTS["with_disturbance"]` |

## 4. CEM 与 PPO 训练预算对齐

### PPO 默认预算

PPO 原训练脚本中：

```text
total_timesteps = 100000
```

含义：Stable-Baselines3 统计的高层环境交互步数，即每次 `env.step(action)` 计 1 步。

### CEM 当前默认预算

CEM 单个 variant 的预算为：

```text
候选 fitness 评估次数 = population_size × iterations
                     = 25 × 10
                     = 250

训练 rollout 数 = population_size × iterations × train_batch_size
               = 25 × 10 × 5
               = 1,250

高层环境步预算 = population_size × iterations × train_batch_size × max_steps
              = 25 × 10 × 5 × 80
              = 100,000

MuJoCo 物理步预算 = 100,000 × settle_steps
                 = 100,000 × 20
                 = 2,000,000
```

### 预算对比

| 方法 | 高层环境步预算 | MuJoCo 物理步预算 | 比例 |
| --- | ---: | ---: | ---: |
| PPO | `100,000` | `2,000,000` | `1.0` |
| CEM | `100,000` | `2,000,000` | `1.0` |

因此在 **训练交互预算** 这个维度上，当前 CEM 已经和 PPO 默认设置一致。

## 5. CEM fitness 完整公式

CEM 对每个候选策略参数 \(\theta\) 进行 rollout，并最小化平均 score。对单个训练目标：

- \(T = 80\)：最大高层控制步数。
- \(a_t\)：第 \(t\) 步归一化动作。
- \(p^{tcp}_t\)：第 \(t\) 步 tcp 位置。
- \(p^{cube}_t\)：第 \(t\) 步 cube 位置。
- \(z^{cube}_0\)：初始 cube 高度。
- \(z^{cube}_t\)：第 \(t\) 步 cube 高度。
- \(e_{min} = \min_t \lVert p^{tcp}_t - p^{cube}_t \rVert_2\)：rollout 内 tcp-cube 最小距离。
- \(h_{max} = \max_t (z^{cube}_t - z^{cube}_0)\)：rollout 内 cube 最大抬升高度。
- \(c = \sum_{t=1}^{T} \lVert a_t \rVert_2\)：动作范数累计。
- \(\mathbb{1}_{success}\)：成功指示函数，成功条件为双侧接触且 \(h_{max} \ge 0.03\)。

单目标 score：

\[
score(\theta)
= 1.0 \cdot e_{min}
- 1.5 \cdot \max(0, h_{max})
+ 10^{-4} \cdot \frac{c}{T}
- 1.0 \cdot \mathbb{1}_{success}
\]

候选策略在一个 batch 上的 fitness：

\[
F(\theta) = \frac{1}{5}\sum_{i=1}^{5} score_i(\theta)
\]

CEM 按 \(F(\theta)\) 从小到大排序，选取前 5 个 elite 更新采样分布。

## 6. 公平性说明

当前设置的公平性应这样描述：

> PPO 不重新训练、不改任务定义；CEM 通过调整 `population_size` 和 `train_batch_size`，使其训练高层环境步预算与 PPO 默认 `100000` steps 一致。因此，当前对比在训练交互预算、随机种子、训练/测试划分、episode 长度、settle steps、动作尺度和扰动参数上是对齐的。

### 已对齐的部分

| 维度 | 当前状态 | 说明 |
| --- | --- | --- |
| 训练预算 | 已对齐 | PPO 和 CEM 单组均为 `100000` 高层环境步。 |
| MuJoCo 物理步预算 | 已对齐 | PPO 和 CEM 单组均约为 `2,000,000` 次 `mj_step`。 |
| 随机种子 | 已对齐 | 都使用 `20260817`。 |
| 训练目标集 | 已对齐 | 都使用 `data/target_splits/train_targets.csv`。 |
| 测试目标集 | 已对齐 | 都使用 `data/target_splits/test_targets_100.csv`。 |
| episode 最大步数 | 已对齐 | 都是 `80` 个高层步。 |
| settle steps | 已对齐 | 都是 `20`。 |
| action scale | 已对齐 | 都是 `0.08`。 |
| 扰动参数 | 已对齐 | 扰动组均为 `target=0.005, control=0.01, init_joint=0.03`。 |

### 仍未完全公平的部分

必须明确说明：**只改 CEM 参数并不能让任务定义完全公平**。

| 维度 | 当前状态 | 说明 |
| --- | --- | --- |
| 任务目标 | 未完全对齐 | PPO 原始环境是 reaching：优化 tcp 到 target 的距离；CEM 是 grasp-and-lift：优化接近方块、夹取和抬升。 |
| 成功条件 | 未完全对齐 | PPO 成功是 `||tcp-target|| <= 0.025`；CEM 成功是双侧接触且抬升 ≥ `0.03 m`。 |
| 误差指标 | 未完全对齐 | PPO error 是 tcp-target 距离；CEM error 是 tcp-cube 最小距离。 |
| 策略先验 | 不同 | CEM 内置 approach/close/lift 阶段和夹爪开合逻辑；PPO 原始 reaching 环境没有同样的抓取阶段目标。 |
| 算法形式 | 不同 | CEM 是黑盒种群优化；PPO 是策略梯度强化学习。 |

因此，当前结果应表述为：

> CEM 的训练交互预算已与 PPO 默认预算对齐，可以作为“同预算 CEM 基线”与原 PPO 结果进行参考比较；但由于 PPO 仍是 reaching 任务、CEM 是 grasp-and-lift 任务，两者不是严格同任务公平比较。若报告中直接比较成功率，需要说明成功定义不同；更适合比较的是预算消耗、趋势和工程参考结果，而不是严格算法优劣结论。

## 7. CEM 正负误差与一致性统计

当前不再计算 CEM 的 p 值，也不再维护 multi-seed p 检验脚本。CEM 扰动/无扰动结果改为直接报告逐目标配对的正负误差差值和多 run 一致性。

配对方式：在同一个 `run_id` 内，对同一个 `target_id` 同时取：

```text
no_disturbance
with_disturbance
```

误差差值定义为：

\[
diff = error^{with}_{run,target} - error^{no}_{run,target}
\]

其中 `error` 使用 `grasp_error_mm`。

解释规则：

| `diff` | 含义 |
| ---: | --- |
| `< 0` | 扰动 CEM 的误差更低，即 `with_disturbance` 在该 target 上更好。 |
| `> 0` | 无扰动 CEM 的误差更低，即 `no_disturbance` 在该 target 上更好。 |
| `= 0` | 两组误差相同。 |

同时记录成功率方向差值：

\[
success\_diff = I(success^{with}) - I(success^{no})
\]

解释规则：

| `success_diff` | 含义 |
| ---: | --- |
| `1` | 只有扰动 CEM 成功。 |
| `-1` | 只有无扰动 CEM 成功。 |
| `0` | 两组成功状态一致，可能都是成功或都是失败。 |

输出文件：

```text
results/cem_direct_grasp/cem_error_consistency_per_target.csv
results/cem_direct_grasp/cem_error_consistency_summary.csv
results/cem_direct_grasp/cem_error_consistency_summary.json
figures/cem_direct_grasp/cem_success_rate_mean_bar.png
figures/cem_direct_grasp/cem_success_rate_boxplot.png
figures/cem_direct_grasp/cem_grasp_error_boxplot.png
figures/cem_direct_grasp/cem_no_disturbance_error_distribution_overlay.png
figures/cem_direct_grasp/cem_with_disturbance_error_distribution_overlay.png
```

`cem_error_consistency_summary.*` 中包含：

| 字段 | 说明 |
| --- | --- |
| `paired_target_count` | 成功配对的 `(run_id, target_id)` 数量。 |
| `with_disturbance_lower_error_count` | `diff < 0` 的数量。 |
| `with_disturbance_higher_error_count` | `diff > 0` 的数量。 |
| `equal_error_count` | `diff = 0` 的数量。 |
| `lower_error_fraction` | 扰动 CEM 误差更低的比例。 |
| `higher_error_fraction` | 扰动 CEM 误差更高的比例。 |
| `mean_signed_error_diff_mm` | `diff` 的均值。负数表示扰动 CEM 平均误差更低。 |
| `median_signed_error_diff_mm` | `diff` 的中位数。 |
| `mean_abs_error_diff_mm` | `abs(diff)` 的均值。 |
| `with_disturbance_success_only_count` | 只有扰动 CEM 成功的配对数量。 |
| `no_disturbance_success_only_count` | 只有无扰动 CEM 成功的配对数量。 |
| `same_success_count` | 两组成功状态一致的配对数量。 |
| `mean_success_diff` | 成功差值均值。正数偏向扰动 CEM，负数偏向无扰动 CEM。 |
| `consistency_direction` | 按正负误差数量给出的整体方向：`with_disturbance_better`、`no_disturbance_better` 或 `mixed`。 |

当前图像输出更强调直观对比：

1. `cem_success_rate_mean_bar.png`：两种方法的平均抓取成功率，两个柱子分别是无扰动 CEM 和扰动 CEM。
2. `cem_success_rate_boxplot.png`：两种方法的成功率箱线图，每个箱子的数据是多个 run 的抓取成功率，并在图中标出 min、Q1、median、Q3、max 和 outlier 数量。
3. `cem_grasp_error_boxplot.png`：两种方法的抓取误差箱线图，每个箱子的数据是逐目标抓取误差，并标出 5 数统计和 outliers。
4. `cem_no_disturbance_error_distribution_overlay.png`：无扰动 CEM 的多个 run 误差数据分布叠加图。
5. `cem_with_disturbance_error_distribution_overlay.png`：扰动 CEM 的多个 run 误差数据分布叠加图。

因此当前报告不应写“p 值显著”或“统计显著”。更合适的表述是：

> 扰动/无扰动 CEM 的差异通过逐目标配对的 signed error diff 描述。若多个 run 中 `mean_signed_error_diff_mm` 方向一致，且 `with_disturbance_lower_error_count` 或 `with_disturbance_higher_error_count` 持续占优，可以说明结果方向具有一致性；但不报告 p 值，也不做方法层面的统计显著性结论。

## 8. 推荐运行命令

训练 CEM 两个 variant 的单次默认 run：

```bash
/usr/bin/python3 experiments/cem_direct.py train --variant both
```

评估 CEM 两个 variant 的单次默认 run：

```bash
/usr/bin/python3 experiments/cem_direct.py eval --variant both --object-count 100
```

也可以训练后立刻评估两组：

```bash
/usr/bin/python3 experiments/cem_direct.py all --variant both --object-count 100
```

运行多个独立 CEM run，并在同一个输出目录下生成合并 CSV：

```bash
/usr/bin/python3 experiments/cem_direct.py all --variant both --object-count 100 --runs 5
```

多 run 时会使用：

```text
run 0: seed = 20260817
run 1: seed = 20260818
run 2: seed = 20260819
...
```

并写出类似目录：

```text
results/cem_direct_grasp/run_00_seed_20260817
results/cem_direct_grasp/run_01_seed_20260818
results/cem_direct_grasp/run_02_seed_20260819
```

同时在父目录写出合并表：

```text
results/cem_direct_grasp/cem_disturbance_summary.csv
results/cem_direct_grasp/cem_disturbance_per_object_results.csv
```

生成图像、正负误差差值和一致性统计：

```bash
/usr/bin/python3 experiments/plot_cem_direct.py
```

PPO 不需要重新训练；如需复现实验，仍使用原命令：

```bash
/usr/bin/python3 experiments/train_ppo_no_disturbance.py
/usr/bin/python3 experiments/train_ppo_with_disturbance.py
```

统一评估原 PPO / Original / Numerical Opt.：

```bash
/usr/bin/python3 experiments/evaluate_all_methods.py
```

## 9. 报告推荐表述

建议在报告中写：

> 为避免 CEM 基线使用明显更多环境交互，本实验将 CEM 默认预算调整为与 PPO 默认训练预算一致。PPO 保持原始训练设置 `total_timesteps=100000` 不变；CEM 设置为 `population_size=25`、`iterations=10`、`train_batch_size=5`、`max_steps=80`，因此 CEM 单组训练预算为 `25 × 10 × 5 × 80 = 100000` 个高层环境步，与 PPO 一致。CEM 扰动/无扰动差异不再报告 p 值，而是通过多 run 的直观图表说明：平均成功率柱状图直接比较两种方法的平均抓取成功率，成功率箱线图展示各 run 成功率分布，抓取误差箱线图展示逐目标误差分布并标注 5 数统计和 outliers，两张误差分布叠加直方图分别展示无扰动/扰动 CEM 在多个 run 下的误差分布特征。同时保留 `diff = with_disturbance_error_mm - no_disturbance_error_mm` 的正负误差统计作为表格补充。需要注意的是，该预算调整和 CEM 内部一致性分析只保证 CEM 基线自身设置更严谨；PPO 原始环境仍是 reaching 任务，而 CEM 是 grasp-and-lift 基线，因此二者成功率和误差指标不应被解释为严格同任务算法对比。
