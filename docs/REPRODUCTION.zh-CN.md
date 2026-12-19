# 复现手册（REPRODUCTION）

[English](REPRODUCTION.md) | **简体中文**

本手册给出从零复现论文仿真结果、实机统计与图表的完整步骤，以及每一步的预期产出和常见问题。

---

## 0. 版本与耗时

论文结果产生环境（`sim_mujoco/requirements.txt` 的固定版本）：

| 组件 | 版本 |
|---|---|
| OS | Linux x86_64（macOS 亦可，见排错） |
| Python | 3.10+（`run_config.json` 记录实际版本） |
| MuJoCo | 3.3.7 |
| Gymnasium | 1.1.1 |
| Stable-Baselines3 | 2.6.0 |
| PyTorch | 2.7.1（CPU） |
| NumPy / pandas | 2.2.6 / 2.2.3 |
| Matplotlib | 3.10.1 |

- 不需要 GPU。
- `run_all.sh`（6 条 PPO + 6 条 CEM + 随机搜索 + 评估 + 实机 + 作图）在 12 核 CPU 上约 **1 小时**。
- 单条 400k 步 PPO 在单核上约 10–20 分钟（取决于 CPU）。

---

## 1. 目录前提

所有命令都在 `sim_mujoco/` 下执行：

```bash
cd DSC-PPO/sim_mujoco
```

`common.ROOT` 由 `experiments/` 的父目录推出，默认路径全部相对它解析。**不要在 `experiments/` 目录里直接运行脚本**，否则模型/数据路径会找不到。

---

## 2. 安装

```bash
# 建议使用虚拟环境
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

只想跑环境与评估（不训练）时，可只装 `mujoco`、`gymnasium`、`numpy`、`pandas`、`scipy`；`torch` 与 `stable-baselines3` 只在训练/加载 PPO 模型时需要。

验证：

```bash
python -c "import mujoco, gymnasium, stable_baselines3; print(mujoco.__version__, stable_baselines3.__version__)"
```

---

## 3. 目标数据

`data/target_splits/` 已包含论文使用的划分（种子 20260817）：

| 文件 | 数量 | 用途 |
|---|---:|---|
| `train_targets.csv` | 200 | PPO / CEM 训练 |
| `val_targets.csv` | 60 | 检查点选择 |
| `test_targets_100.csv` | 100 | 最终评估（训练与选模均不读取） |
| `split_config.json` | — | 采样范围与用途声明 |

重新生成（会覆盖）：

```bash
python experiments/split_targets.py --seed 20260817
```

> 测试集按工作区分布为：中心 25、左侧 25、右侧 37、边缘 13。分区规则在 `common.target_region()`：`|y|<=0.04 且 0.18<=x<=0.24` 为中心，`y>0.04` 左侧，`y<-0.04` 右侧，其余边缘。

---

## 4. 冒烟测试

```bash
python experiments/test_core.py
```

预期：**19 项全部通过**。覆盖内容：

- CEM 精英选择方向、平滑参数更新（两处历史 bug 的回归）
- 扰动的"全局倍率 × 开关"语义、0× 等价于干净环境
- 升级后环境与基准环境逐步一致（40 回合 3,200 步，观测/奖励差为 0）
- DSC-PPO 默认参数兼容性、保持计数器与出界惩罚、末段阻尼、软限位裕度、两阶段课程切换及 80 步稳态评估模式
- 失效分类（限位、超调、稳态偏差、收敛超时、发散）
- 统计口径（均值/标准差/配对差）
- 实机记录解析（39 条、G26 缺失）

再跑体检：

```bash
python experiments/audit_environment.py
```

预期：360 个目标全部位于关节限位内可达（最小裕度约 21.7°–23.9°，取决于扰动倍率），升级后环境与旧环境逐步一致。

---

## 5. 训练

### 5.1 单条 PPO

```bash
# 无扰动
python experiments/train_ppo_no_disturbance.py --seed 20260817
# 扰动（1.0× composite）
python experiments/train_ppo_with_disturbance.py --seed 20260817
# DSC-PPO 两阶段课程稳态保持变体（0–140k 5步保持 -> 140k–400k 10步保持）
python experiments/train_dsc_ppo.py --seed 20260817
```

产出：`results/ppo_<variant>/seed_<seed>/`

| 文件 | 内容 |
|---|---|
| `best_model.zip` | 主条件验证最优检查点（无扰动版按 clean，扰动版按 1.0× composite） |
| `best_model_<condition>.zip` | 另一条件下的最优检查点（敏感性分析用） |
| `final_model.zip` | 400k 步最终模型 |
| `snapshot_<step>.zip` | 每 50k 步快照（预算消融用） |
| `val_log.csv` | 每 2,500 步的 clean / composite 验证成功率与误差 |
| `train_episodes.csv` | 逐回合回报、末段误差、成功率、失效类别 |
| `run_config.json` | 全部超参、种子、版本、目标文件 |

### 5.2 三条种子

```bash
python experiments/train_ppo_no_disturbance.py --seeds 20260817 20260818 20260819
python experiments/train_ppo_with_disturbance.py --seeds 20260817 20260818 20260819
python experiments/train_dsc_ppo.py --seeds 20260817 20260818 20260819
```

### 5.3 CEM 与随机搜索

```bash
python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817
python experiments/train_cem_reaching.py --variant with_disturbance --seed 20260817
python experiments/train_numeric_optimization.py
```

CEM 预算按"种群 25 × 迭代 × 每候选回合 × 80 步"对齐 400k；随机搜索输出一组固定关节目标。

### 5.4 CPU 线程

训练脚本默认单线程 BLAS（`JETARM_TORCH_THREADS=1`），多进程并行训练时避免线程超卖。想限制总线程数：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

---

## 6. 评估（实验 A–E 与 80 步稳态保持）

```bash
python experiments/evaluate_robustness_suite.py --workers 12
python experiments/evaluate_steady_hold.py
```

- `--reuse`：复用已有 `suite_per_episode.csv`，只重建汇总表（改统计口径时用）。
- `--workers`：并行进程数，建议 = 物理核数。

产出（`results/`）：

| 文件 | 内容 |
|---|---|
| `suite_per_episode.csv` | 每个回合一行：方法、种子、检查点、条件、倍率、目标、成功、误差、失效类别、分区、限位标志 |
| `main_baseline_comparison.csv` | A：0×/1.0× 下全方法对比 |
| `main_baseline_per_seed.csv` | A：逐种子明细 |
| `robustness_curve_summary.csv` | B：0×–2.0× 成功率/误差曲线 |
| `single_vs_composite_ablation.csv` | C：6 种工况 × 1.0×/1.5× |
| `failure_breakdown.csv` | D：失效类别占比 |
| `region_success.csv` | D：四分区成功率 |
| `paired_comparison.csv` | 扰动训练 − 无扰动训练的逐种子配对差 |
| `checkpoint_sensitivity.csv` | 主检查点 / 另一条件 / 最终检查点对比 |
| `cem_configuration_sensitivity.csv` | CEM 替代配置（补充） |
| `training_budget_snapshots.csv` | E：100k–400k 快照 |
| `training_convergence.csv` | E：验证与训练曲线 |
| `training_runs.csv` | 所有训练运行的事实表 |

评估的设计要点：测试集只在 `evaluate_robustness_suite.py` 中读取；同一 `(eval_seed, target)` 的扰动实现与策略无关，因此不同方法可逐回合配对比较。

---

## 7. 实机统计（实验 F）

```bash
python experiments/analyze_real_robot_trials.py
```

读取仓库根目录 `real_robot_data/real_robot_40_trials.csv`，产出：

- `results/real_robot_summary.csv`：8 组 + 两工况合计 + 总体
- `results/real_robot_summary.md` / `.json`
- `results/real_robot_trials.csv`：逐条长表
- `results/real_robot_failure_modes.csv`：每条失败记录与失效模式

规则：G26 缺失保持缺失，不插补；不虚构 `G08`/`G10` 的图片或日志。

---

## 8. 作图

```bash
python experiments/plot_revised_figures.py
# 只画部分：--only convergence robustness diagrams
```

产出到 `figures/`，300 DPI。数据图标注用英文（不依赖中文字体）；5 张架构/流程图用中文，需要系统中有 Noto Sans CJK、黑体或微软雅黑之一。

---

## 9. 报告生成与独立复核

`build_report.py` 从 `docs/src/*.md` 读取正文，用 `{{table:名称}}`、`{{n:名称}}`、`{{keep:章节}}` 占位符填入 `results/` 中的数字，生成 `docs/REVISED_PAPER_REPORT.md`、`docs/tables/*.md` 与 `docs/paper_numbers.json`。

> **本发布未包含 `docs/src/` 正文源文件**，因此该步骤在干净克隆中不可用；`run_all.sh` 会自动跳过。若你有正文源文件，放入 `docs/src/` 后运行：

```bash
python experiments/build_report.py
python experiments/verify_report.py     # 24 项逐格复核
```

`verify_report.py` 不复用生成代码：它直接读 `suite_per_episode.csv` 与实机原始记录重算成功率、误差与分组统计，再与报告逐格比对，并检查各章图号连续、训练脚本不读取测试集。

---

## 10. 一键复现

```bash
bash run_all.sh          # 有旧结果时会询问是否覆盖
bash run_all.sh --yes    # 不询问
```

步骤：体检 → 6 条 PPO（2 变体 × 3 种子，并行）→ 6 条 CEM（并行）→ 随机搜索 → 评估套件 → 实机统计 → 作图 →（如存在 `docs/src`）报告 + 复核。

---

## 11. 验收清单

| 检查 | 预期 |
|---|---|
| `test_core.py` | 14/14 通过 |
| `audit_environment.py` | 360 目标全部可达，限位裕度 ≥ ~21°；新旧环境逐步一致 |
| `verify_report.py`（有 docs/src 时） | 24/24 通过 |
| 无扰动 PPO 0× 测试成功率 | 100.0%（3 种子） |
| 扰动 PPO 1.0× 测试成功率 | 97.1 ± 3.8% |
| CEM 1.0× | 78.3 ± 18.2%（无扰动训练） |
| 实机总成功率 | 59.0%（23/39） |

> 硬件与 BLAS 的微小差异可能让个别数字在第 3 位小数上不同；成功率与趋势应一致。

---

## 12. 排错

| 现象 | 原因 / 处理 |
|---|---|
| `FileNotFoundError: MuJoCo model file does not exist` | 不在 `sim_mujoco/` 下运行；或 `--model-path` 给的是相对路径 |
| MuJoCo 导入失败 / `libGL` 缺失（Linux 服务器） | 安装 `libgl1 libglew-dev libosmesa6`；纯训练不需要渲染，可忽略 viewer |
| macOS 上 viewer 打不开 | 使用 `mujoco.viewer` 需要图形会话；训练/评估不需要 |
| 中文示意图出现方框 | 安装中文字体（Noto Sans CJK / 苹方 / 微软雅黑），脚本会自动查找 |
| 训练很慢 | 确认没有开 `OMP_NUM_THREADS` >1 的多进程超卖；`run_all.sh` 已设 1 |
| `evaluate_robustness_suite` 报缺少模型 | 先训练；或 `--reuse` 只重建表格 |
| 结果与论文差很多 | 检查种子（20260817–19）、预算（400k）、是否误改 `common.py` 的扰动幅值/阈值 |
| `build_report.py` 报缺少 `docs/src` | 本发布未包含正文源文件；跳过即可 |

---

## 13. 产出目录

```
sim_mujoco/
├── results/
│   ├── ppo_no_disturbance/seed_*/…
│   ├── ppo_with_disturbance/seed_*/…
│   ├── cem_reaching_no_disturbance/seed_*/…
│   ├── cem_reaching_with_disturbance/seed_*/…
│   ├── numeric_optimization_config.json
│   ├── suite_per_episode.csv
│   └── …（见第 6 节）
└── figures/
    ├── fig_*.png
    └── real_robot_region_deviation.png
```

`results/` 与 `figures/` 已在 `.gitignore` 中忽略：它们是生成物，不入库。
