# DSC-PPO

[English](README.md) | **简体中文**

**Damped Safety-Constrained PPO · 阻尼安全约束近端策略优化**
桌面机械臂的抗扰动到达（reaching）与稳态保持（steady holding）

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#环境)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.3.7-1f6feb)](https://mujoco.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.6.0-2ea44f)](https://github.com/DLR-RM/stable-baselines3)
[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros)](https://docs.ros.org/en/humble/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **随库技术报告**：*Damped Safety-Constrained PPO for Disturbance-Resistant Reaching and Steady Holding on a Desktop Manipulator*（[PDF](docs/DSC-PPO-paper.pdf)，9 页，2026-12-08）
>
> 2026-12-19 的扩展稿加入了实机总线舵机误差辨识研究；相应代码、原始测量与分析已收入 [`hardware/servo_characterization/`](hardware/servo_characterization/README.md)。随库 9 页 PDF 的公式与图表编号早于扩展稿，扩展稿对应关系见 [`docs/MANUSCRIPT_CODE_MAP.zh-CN.md`](docs/MANUSCRIPT_CODE_MAP.zh-CN.md)。
>
> **中文课题**：基于 PPO 的机械臂抗扰动系统配置优化研究
>
> **作者**：宓孝同（Xiaotong Mi），上海星河湾双语学校
>
> **硬件**：Hiwonder JetArm 五自由度桌面机械臂 + 二指平行夹爪 / Jetson Orin Nano / Orbbec Gemini Plus RGB-D / ROS 2 Humble

本仓库是上述研究的**可复现资料与代码包**，包括：（i）MuJoCo 到达/稳态保持环境，PPO、CEM、IK 基线与扰动扫描、失效分类、分区统计、训练预算消融和实机记录统计；（ii）实机开环抓取链路的 ROS 2 参考代码与标定参数；（iii）五轴总线舵机的单指令标定数据、实验脚本和分析报告。实机**没有运行学习策略**：仿真与实机由误差量级分析与一个尚待验证的接口设计衔接，并未完成端到端 sim-to-real 迁移。

---

## 目录

- [1. 研究背景与问题](#1-研究背景与问题)
- [2. 方法概览](#2-方法概览)
- [3. 关键结果](#3-关键结果)
- [4. 仓库结构](#4-仓库结构)
- [5. 代码结构](#5-代码结构)
- [6. 环境接口与训练配置](#6-环境接口与训练配置)
- [7. 快速开始](#7-快速开始)
- [8. 复现实验](#8-复现实验)
- [9. 代码与论文的对应关系](#9-代码与论文的对应关系)
- [10. 实机部分](#10-实机部分)
- [11. 外部文献与相关工作](#11-外部文献与相关工作)
- [12. 局限与后续工作](#12-局限与后续工作)
- [13. 引用、许可与致谢](#13-引用许可与致谢)

---

## 1. 研究背景与问题

家庭服务、助老取物等非理想场景中，桌面微幅晃动、RGB-D 观测噪声、关节零位偏差与连杆几何误差会让机械臂末端对准偏位，导致抓取失败。传统"视觉定位 → 手眼变换 → 逆运动学 → 舵机插值"的开环链路无法在线补偿这些偏差；而直接端到端强化学习在五自由度接触任务上样本开销大、且难以保证末段稳定。

本文在 MuJoCo 仿真与 ROS 2 实机上研究三个问题：

1. 与开环对照和 CEM 相比，带实时末端反馈的闭环 PPO 在多源复合扰动下能带来多大提升？
2. 已有实时末端反馈时，额外做扰动训练是否必然更优？
3. 原版 PPO 在"单步首次到达"判据下会末段超调、反弹并触及关节限位；DSC-PPO 能否在更接近真实抓取的 **0.4 s 稳态保持**判据下解决该问题？

对应假设：**H1** 闭环 PPO 显著优于开环与线性 CEM；**H2** 阻尼制动 + 抗反弹惩罚 + 关节软限位裕度训练的 DSC-PPO 显著优于原版 PPO。

## 2. 方法概览

| 组件 | 设计 |
|---|---|
| 仿真平台 | MuJoCo 3.3.7，JetArm 六关节 MJCF（由实机 URDF 编译并校正），纯 CPU |
| 任务 | 三维笛卡尔到达：21 维观测 → 6 维关节位置增量，末端 TCP 到真实目标 ≤25 mm 判成功 |
| 回合 | 80 个控制周期 × 20 个物理步（0.04 s/周期，共 3.2 s），每回合按顺序取一个训练目标（循环遍历） |
| 扰动 | 视觉观测偏置、关节零位偏差、连杆长度误差、执行/初始噪声；可单源开关，也可用全局倍率 0×–2.0× 等比缩放 |
| 策略 | Stable-Baselines3 `MlpPolicy`（21→64→64→6，11,597 个参数），PPO clip 目标 |
| 训练预算 | 400,000 环境步，3 个训练种子（20260817/18/19），早停于验证集最优检查点 |
| 基线 | 零动作开环、固定关节目标随机搜索、同任务 CEM（21→6 线性策略，132 参数，种群 25/精英 5） |
| 评价 | 100 点独立测试集 × 3 个评估种子；同一 `(评估种子, 目标)` 下所有策略面对完全相同的扰动实现，可配对比较 |
| DSC-PPO 改进 | 连续 10 步（0.4 s）保持在 25 mm 内才成功；奖励加入末段阻尼、抗反弹惩罚、前 4 轴 0.20 rad 软限位裕度与出界惩罚 |

扰动强度（1.0×）：视觉 XY ±5 mm / Z ±3 mm，关节零位 ±1.5°，连杆长度 ±2 mm，控制噪声 σ=0.01 rad，初始位形噪声 σ=0.03 rad。训练与评估使用同一套标准强度，仅倍率不同。

## 3. 关键结果

所有数字取自论文（3 个训练种子的均值 ± 标准差；仿真为 100 点测试集，实机为 39 次有效记录）。

### 3.1 首次到达：闭环 PPO 显著优于开环与 CEM

| 方法 | 成功率 0× | 成功率 1.0× | 平均误差 0× / mm | 平均误差 1.0× / mm |
|---|---:|---:|---:|---:|
| 未优化对照（零动作） | 0.0 | 0.0 | 517.8 | 516.7 |
| 随机搜索（固定关节目标） | 0.0 | — | 133.5 | — |
| 同任务 CEM，无扰动训练 | 80.7 ± 19.5 | 78.3 ± 18.2 | 30.5 ± 12.6 | 33.6 ± 11.1 |
| 同任务 CEM，扰动训练 | 66.0 ± 21.0 | 66.3 ± 20.0 | 37.8 ± 15.5 | 38.0 ± 15.1 |
| **PPO，无扰动训练** | **100.0 ± 0.0** | **99.6 ± 0.5** | **16.3 ± 0.4** | **17.3 ± 0.3** |
| PPO，扰动训练 | 98.7 ± 2.3 | 97.1 ± 3.8 | 17.0 ± 0.8 | 17.7 ± 1.0 |

- 训练从 10 万步的 19.7% / 23.7%（0×，无扰动/扰动 PPO）升到 20 万步的 81.7% / 91.7%，40 万步达 100.0% / 98.7%；继续训练到 80 万步仍稳定在 95%–100%，说明 40 万步已进入平台期。
- 相对 CEM，PPO 在 1.0× 下成功率 +21.3 个百分点，平均误差接近减半，种子间标准差从 18.2% 降到 0.5%。

### 3.2 扰动扫描：0×–2.0× 下闭环策略保持鲁棒

| 方法 | 0× | 0.5× | 1.0× | 1.5× | 2.0× |
|---|---:|---:|---:|---:|---:|
| 无扰动 CEM | 80.7 ± 19.5 | 80.9 ± 18.8 | 78.3 ± 18.2 | 75.9 ± 16.8 | 70.9 ± 15.1 |
| 扰动 CEM | 66.0 ± 21.0 | 67.0 ± 19.9 | 66.3 ± 20.0 | 65.8 ± 19.5 | 65.9 ± 19.0 |
| **无扰动 PPO** | **100.0 ± 0.0** | 99.8 ± 0.4 | 99.6 ± 0.5 | 98.2 ± 0.8 | 95.2 ± 2.1 |
| 扰动 PPO | 98.7 ± 2.3 | 98.3 ± 2.6 | 97.1 ± 3.8 | 96.7 ± 3.5 | 94.4 ± 2.7 |

**扰动训练没有带来增益**：在所有倍率与四类单源扰动下，扰动 PPO 均不优于无扰动 PPO（差值 −0.8 到 −2.4 个百分点，处于种子波动内）。原因是观测中已含真实 TCP 位置与跟踪误差，闭环反馈本身即可补偿零位偏差与连杆误差，而 2.0× 内的视觉偏置上限（15.4 mm）仍小于 25 mm 容差。这是一个如实报告的负结果，也是论文"分支二"的结论基础。

### 3.3 稳态保持：原版 PPO 的末段反弹与 DSC-PPO 的改进

| 方法 | 倍率 | 0.4 s 稳态成功率 / % | 到达后反弹率 / % | 限位饱和率 / % | 末段误差 / mm |
|---|---:|---:|---:|---:|---:|
| 原版无扰动 PPO | 0× | 27.7 ± 4.0 | 100.0 | 33.3 | 51.2 ± 16.1 |
| 原版无扰动 PPO | 1.0× | 24.9 ± 4.5 | 99.4 | 33.3 | 52.7 ± 17.0 |
| 原版无扰动 PPO | 2.0× | 21.4 ± 5.7 | 94.1 | 34.0 | 55.0 ± 18.4 |
| 原版扰动 PPO | 0× | 22.7 ± 7.2 | 98.7 | 83.0 | 47.2 ± 4.2 |
| 原版扰动 PPO | 1.0× | 24.4 ± 12.3 | 97.0 | 80.4 | 47.2 ± 5.8 |
| 原版扰动 PPO | 2.0× | 24.8 ± 13.8 | 93.7 | 80.1 | 47.8 ± 7.0 |
| **DSC-PPO（本文）** | 0× | **100.0 ± 0.0** | 0.0 | **0.0** | **7.7 ± 0.4** |
| **DSC-PPO（本文）** | 1.0× | **100.0 ± 0.0** | 1.1 | **0.0** | **9.6 ± 0.2** |
| **DSC-PPO（本文）** | 2.0× | **99.2 ± 0.8** | 9.3 | **0.0** | **13.3 ± 0.2** |

判据从"单步首次到达"改成"连续 10 步保持在 25 mm 内"后，原版 PPO 的成功率从 95%–100% 跌到 21%–28%，反弹率高达 94%–100%；DSC-PPO 把稳态成功率提升到 99.2%–100%，末段误差缩小到 7.7–13.3 mm（约 4–6 倍降幅），限位饱和率降到 0。

### 3.4 实机：开环链路的瓶颈在标定与工作区边界

39 次有效记录（G01–G40，右侧无扰动组 G26 整行缺失，未补填）中成功 23 次，总体成功率 **59.0%**；无扰动 13/19（68.4%），有扰动 10/20（50.0%，Fisher 精确检验 p=0.333，差异不显著）。成功样本偏差 0.5–3.0 cm，失败样本 3.5–16.0 cm，在夹爪有效捕获开口处完全分离（Mann–Whitney U，p=1.6×10⁻⁷）。16 次失败中 14 次（87.5%）是手眼外参/深度补偿/平面缩放累积误差，2 次（G08、G10，边缘区）是逆解跳变到另一组关节构型。

## 4. 仓库结构

```
DSC-PPO/
├── README.md                       英文版（默认）
├── README.zh-CN.md                 本文件（中文版）
├── LICENSE                         MIT（作者原创代码）
├── CITATION.cff                    GitHub 引用信息
├── .gitignore
├── docs/
│   ├── DSC-PPO-paper.pdf           早期仿真专题技术报告（9 页）
│   ├── MANUSCRIPT_CODE_MAP.md      扩展稿各节对应的代码/数据索引（英文，zh-CN 镜像）
│   ├── CODE_MAP.md / .zh-CN.md     逐文件代码地图：入口、输入输出、依赖关系
│   ├── RELATED_WORK.md / .zh-CN.md 外部论文综述与本文定位（长版）
│   ├── REPRODUCTION.md / .zh-CN.md 复现手册：环境、命令、产出、排错
│   └── DSC_PPO_IMPLEMENTATION.md / .zh-CN.md  DSC-PPO 实现说明（扩展稿式 (6)；早期报告式 2.5）
├── sim_mujoco/                     仿真主工程（所有实验在此目录下运行）
│   ├── README.md / .zh-CN.md       模块级说明（旧交接文档在中文版）
│   ├── run_all.sh                  一键复现：体检 → 训练 → 评估 → 统计 → 作图
│   ├── requirements.txt            固定版本依赖（mujoco/SB3/torch/...）
│   ├── fair_ppo_cem_experiment.md / .zh-CN.md  CEM 预算对齐与公平性说明（旧流程存档）
│   ├── data/target_splits/         训练 200 / 验证 60 / 测试 100 个目标点
│   ├── experiments/                环境、训练、基线、评估、统计、作图脚本（41 个文件）
│   └── sim_mujoco/                 MuJoCo 模型资产与编译/验证脚本
│       ├── assets/jetarm_real/     MJCF、URDF 源、STL 网格
│       ├── assets/jetarm_minimal.xml
│       ├── compile_urdf_to_mjcf.py
│       ├── build_compiled_scene.py
│       ├── pulse_to_mujoco.py      舵机脉宽 ↔ 关节角的映射
│       ├── verify_mujoco.py
│       ├── validate_jetarm_real.py
│       ├── view_jetarm_real.py
│       ├── inspect_base_height.py
│       └── tests/test_grasp.py
├── ros2_reference/                 ROS 2 实机参考代码（从完整工作空间精选）
│   ├── kinematics/                 Modified-DH 变换、逆解节点、客户端示例
│   ├── app_code/                   标定、抓取、抓放流程
│   ├── app_config/                 calibration/transform/config/positions YAML
│   ├── servo_controller/           6 路舵机参数
│   ├── peripherals/                相机内参与分辨率
│   └── urdf/                       JetArm 6DOF URDF/xacro 与 MoveIt 配置
├── hardware/
│   └── servo_characterization/     五轴一次指令舵机标定（数据 + 脚本 + 报告）
│       ├── README.md               入口与主要结论
│       ├── data/                   按用途归档、未改测量值的原始数据
│       ├── scripts/                机器人端控制/实验脚本；archive/ 为历史版本
│       ├── reports/                分析报告与历史快照
│       └── analysis/               离线数值核验（无需连接机器人）
└── real_robot_data/
    ├── real_robot_40_trials.csv    实机原始记录（G01–G40）
    └── real_robot_analysis_notes.md / .zh-CN.md 数据完整性、统计口径与失效分析
```

> 完整 ROS 2 工作空间（约 615 MB，含 Hiwonder SDK、语音/大模型示例、编译产物）未纳入仓库，只保留与本课题直接相关的 `ros2_reference/`。仿真部分已与 ROS 2 完全解耦，`sim_mujoco/` 可独立运行。

## 5. 代码结构

### 5.1 分层

| 层 | 文件 | 职责 |
|---|---|---|
| **资产/几何** | `sim_mujoco/sim_mujoco/`（`assets/`、`compile_urdf_to_mjcf.py`、`build_compiled_scene.py`、`pulse_to_mujoco.py`） | 把实机 URDF 编译为 MJCF，补齐执行器/阻尼/接触参数，维护脉宽-角度映射 |
| **环境** | `experiments/pure_mujoco_env.py`、`experiments/common.py` | Gymnasium 环境、四类扰动注入、目标划分、指标汇总、统一环境工厂 |
| **训练** | `experiments/ppo_training.py`、`train_ppo_no_disturbance.py`、`train_ppo_with_disturbance.py`、`train_dsc_ppo.py` | SB3 PPO 与 DSC-PPO 两阶段课程训练、周期验证、最优检查点选择、训练日志 |
| **基线** | `experiments/train_cem_reaching.py`、`train_numeric_optimization.py`、`cem_direct.py`、`train_sac.py` | 同任务 CEM、随机搜索；旧流程的抓取-抬升 CEM 与 SAC 存档 |
| **评估** | `experiments/validation.py`、`evaluation_tasks.py`、`evaluate_robustness_suite.py`、`evaluate_steady_hold.py`、`suite_reports.py` | 统一 rollout、模型注册表、实验 A–E、80 步稳态保持评估、逐回合结果聚合为报告表格 |
| **审计/测试** | `experiments/test_core.py`、`audit_environment.py`、`audit_reachability.py`、`audit_report.py`、`audit_runtime.py`、`kinematic_reach.py` | 19 项回归测试；环境/可达性/运行时体检 |
| **实机** | `experiments/analyze_real_robot_trials.py`、`ros2_reference/`、`real_robot_data/` | 39 次记录统计、统计检验、ROS 2 逆解与标定参考 |
| **报告/图表** | `experiments/report_tables*.py`、`build_report.py`、`verify_report.py`、`plot_*.py`、`draw_*.py`、`diagram_kit.py`、`plot_style.py` | 从 CSV 生成 Markdown 表格、300 DPI 图与报告，并做独立复核 |

### 5.2 数据流

```mermaid
flowchart LR
    subgraph DATA[数据与模型]
        T[data/target_splits<br/>train 200 / val 60 / test 100]
        M[sim_mujoco/assets<br/>JetArm MJCF]
    end
    subgraph TRAIN[训练]
        P[PPO 两变体<br/>ppo_training.py]
        C[同任务 CEM<br/>train_cem_reaching.py]
        N[随机搜索<br/>train_numeric_optimization.py]
    end
    subgraph EVAL[评估]
        S[鲁棒性套件 A–E<br/>evaluate_robustness_suite.py]
        R[实机统计 F<br/>analyze_real_robot_trials.py]
    end
    subgraph REPORT[报告与图]
        A[suite_reports.py<br/>聚合 CSV]
        G[report_tables*.py<br/>build_report.py]
        F[plot_*.py<br/>figures/]
    end
    T --> P
    T --> C
    T --> N
    M --> P
    M --> C
    M --> N
    P --> S
    C --> S
    N --> S
    S --> A
    R --> A
    A --> G
    A --> F
    G --> H[docs/REVISED_PAPER_REPORT.md]
    F --> I[figures/]
```

### 5.3 核心模块职责

| 文件 | 说明 |
|---|---|
| `experiments/pure_mujoco_env.py` | 环境核心。`JetArmPureMujocoReachEnv` 实现 21 维观测、6 维增量动作、四类扰动、失效分类与诊断信息；`DisturbanceConfig` 用"全局倍率 × 四个开关"描述扰动；`CONDITIONS` 定义 clean / visual / joint_zero_offset / link_length_error / exec_noise / composite 六种命名工况 |
| `experiments/common.py` | 全局常量（种子、工作区、成功阈值、400k 预算、1.0× 扰动量级）、目标采样与读写、`make_fixed_env()` 工厂、`summarize_errors()` 指标、`target_region()` 四分区规则 |
| `experiments/ppo_training.py` | `train_ppo()`：构建 `DummyVecEnv`、PPO 超参、验证回调、最优检查点（主条件 + 另一条件）、50k 快照、逐回合日志 |
| `experiments/train_ppo_*.py` | 两个薄入口，只负责选择"训练扰动"和"选模条件"：无扰动版在 clean 上选模，扰动版在 1.0× composite 上选模 |
| `experiments/validation.py` | 固定评估种子的 rollout；`selection_key()` 定义"成功率优先、平均误差次之"的选模规则 |
| `experiments/train_cem_reaching.py` | 同任务 CEM：132 参数线性策略，种群 25/精英 5，按与 PPO 相同的高层环境步预算训练 |
| `experiments/train_numeric_optimization.py` | 开环随机搜索：在关节空间搜索一组固定目标构型 |
| `experiments/evaluate_robustness_suite.py` | 实验 A–E 的总入口；加载所有检查点，在测试集上跑 0×–2.0× 扫描、单源消融、失败分类、分区、预算快照与配对比较 |
| `experiments/evaluation_tasks.py` | 模型注册表与单任务 runner；保证不同策略在同一 `(评估种子, 目标)` 下面对相同扰动 |
| `experiments/suite_reports.py` | 逐回合结果 → 逐种子均值/标准差表、失败表、分区表、配对表、预算表 |
| `experiments/analyze_real_robot_trials.py` | 解析 `real_robot_40_trials.csv`，输出分组统计、失效模式、Markdown 摘要；G26 保持缺失，不做插补 |
| `experiments/test_core.py` | 19 项回归测试：CEM 更新规则、扰动语义、旧版逐位兼容、失效分类、统计口径、实机记录，以及 DSC-PPO 奖励/保持/课程行为 |

## 6. 环境接口与训练配置

### 6.1 观测 / 动作 / 奖励

```python
obs = [observed_target(3), tcp(3), qpos(6), cmd(6), err(3)]   # 21 维 float32
action = a_t ∈ [-1, 1]^6                                      # 归一化关节增量
u_{t+1} = clip(u_t + 0.08 * a_t + ε_t, u_min, u_max)           # 执行器位置指令
r_t = -10 * d_t - 0.01 * ||a_t||_2 + 5 * 1[d_t <= 25 mm]
```

- `d_t` 是 TCP 到**真实**目标的欧氏距离；视觉扰动只影响 `observed_target` 与 `err`，不影响评价。
- 每个控制周期执行 20 个物理步；`max_steps=80`。
- 成功即终止（单步首次到达判据，对应论文式 2.3）。
- 诊断信息（`info`）：`final_error_mm`、`min_error_mm`、`hit_joint_limit`、`limit_joints`、`limit_streak`、`target_region`、`failure_category`、当回合扰动的具体实现（`visual_bias_mm`、`joint_zero_offset_deg`、`link_length_error_mm`）。

### 6.2 扰动接口

```python
from common import make_fixed_env

env = make_fixed_env(
    target_file="data/target_splits/test_targets_100.csv",
    seed=0,
    disturbance_scale=1.0,          # 0×–2.0×；不传则按绝对幅值（旧版逐位兼容）
    use_visual_noise=True,
    use_joint_zero_offset=True,
    use_link_length_error=True,
    use_exec_noise=True,
)
```

回合 i 在评估种子 s 下的扰动由 `default_rng(s + i)` 产生，与策略无关，因此所有策略可配对比较。

### 6.3 PPO 超参（`ppo_training.py`）

| 参数 | 取值 |
|---|---|
| 策略网络 | `MlpPolicy`，64×64，Tanh，11,597 参数 |
| `n_steps` / `batch_size` / `n_epochs` | 256 / 256 / 8 |
| `gamma` / `gae_lambda` / `clip_range` | 0.95 / 0.95 / 0.2 |
| 学习率 / 熵系数 | 3×10⁻⁴ / 0 |
| 总步数 | 400,000 |
| 验证 | 每 2,500 步，60 个验证目标 × {clean, 1.0× composite} |
| 检查点 | 每 50,000 步快照 + 验证最优（主条件与另一条件各保留一份） |

## 7. 快速开始

### 环境

- Python 3.10+（论文结果在 Linux x86_64、纯 CPU 上产生；训练脚本会把 Python/MuJoCo/SB3/torch 版本写入 `run_config.json`）
- 无需 GPU；训练时建议 8 核以上（`run_all.sh` 用 12 核约 1 小时）
- 可选：中文字体（生成中文示意图时需要，脚本会自动查找 Noto Sans CJK、黑体、微软雅黑等）

```bash
git clone https://github.com/139167/DSC-PPO.git
cd DSC-PPO
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r sim_mujoco/requirements.txt
```

### 5 分钟冒烟测试

```bash
cd sim_mujoco
python experiments/test_core.py          # 19 项回归测试
python experiments/audit_environment.py  # 环境/可达性/兼容性体检
```

安装 `sim_mujoco/requirements.txt` 后，还可在仓库根目录执行 `bash verify.sh`：
它会先运行离线硬件数字核验（不尝试连接机器人），再运行仿真单元测试。

### 训练与评估

```bash
cd sim_mujoco

# 1) 训练一条无扰动 PPO（约 10–20 分钟 / 400k 步 / 单核）
python experiments/train_ppo_no_disturbance.py --seed 20260817

# 1b) 训练一条 DSC-PPO 两阶段课程稳态保持变体（约 10–20 分钟 / 400k 步）
python experiments/train_dsc_ppo.py --seed 20260817

# 2) 同任务 CEM 基线
python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817

# 3) 在 100 点独立测试集上跑完整鲁棒性套件 + 80 步稳态保持评估
python experiments/evaluate_robustness_suite.py --workers 8
python experiments/evaluate_steady_hold.py
```

结果表写入 `sim_mujoco/results/`，图写入 `sim_mujoco/figures/`。

> `run_all.sh` 会用 3 个种子训练两变体 PPO、两组 CEM、随机搜索，再跑评估、实机统计和作图，**约 1 小时**（12 核 CPU），运行前会询问是否覆盖 `results/`。

## 8. 复现实验

| 实验 | 命令 | 主要产出 |
|---|---|---|
| 回归测试 | `python experiments/test_core.py` | 19 项测试通过 |
| 环境体检 | `python experiments/audit_environment.py` | `results/environment_audit.{json,md}`、可达性 CSV |
| PPO（两变体 × 3 种子） | `python experiments/train_ppo_no_disturbance.py --seeds 20260817 20260818 20260819`（`..._with_disturbance.py` 同理） | `results/ppo_<variant>/seed_<seed>/`：`best_model.zip`、`final_model.zip`、`val_log.csv`、`train_episodes.csv`、`run_config.json`、50k 快照 |
| DSC-PPO（3 种子） | `python experiments/train_dsc_ppo.py --seeds 20260817 20260818 20260819` | `results/dsc_ppo/seed_<seed>/`：`best_model.zip`、`final_model.zip`、`val_log.csv`、`train_episodes.csv`、`run_config.json` |
| 同任务 CEM | `python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817` | `results/cem_reaching_<variant>/seed_<seed>/` |
| 随机搜索 | `python experiments/train_numeric_optimization.py` | `results/numeric_optimization_config.json`、`numeric_optimization_search.csv` |
| 稳态保持评估（80 步） | `python experiments/evaluate_steady_hold.py` | `steady_hold_per_episode.csv`、`steady_hold_summary.csv`、`steady_hold_target36_traj.csv` |
| 鲁棒性套件 A–E | `python experiments/evaluate_robustness_suite.py --workers 12` | `suite_per_episode.csv`、`main_baseline_comparison.csv`、`robustness_curve_summary.csv`、`single_vs_composite_ablation.csv`、`failure_breakdown.csv`、`region_success.csv`、`paired_comparison.csv`、`checkpoint_sensitivity.csv`、`training_budget_snapshots.csv`、`training_convergence.csv` |
| 实机统计 F | `python experiments/analyze_real_robot_trials.py` | `real_robot_summary.{csv,md,json}`、`real_robot_trials.csv`、`real_robot_failure_modes.csv` |
| 作图 | `python experiments/plot_revised_figures.py` | `figures/`（300 DPI） |
| 报告 | `python experiments/build_report.py` | `docs/REVISED_PAPER_REPORT.md`、`docs/tables/*.md`、`docs/paper_numbers.json` |
| 独立复核 | `python experiments/verify_report.py` | 从原始数据重算并与报告逐格比对 |

实验 A–E 的含义：**A** 主对比（0×/1.0× 全方法）、**B** 扰动倍率扫描、**C** 单源 vs 复合消融、**D** 失效分类与工作区分区、**E** 训练预算快照（100k–400k）；**F** 为实机记录。

更细的环境准备、耗时、排错与产出结构见 [docs/REPRODUCTION.zh-CN.md](docs/REPRODUCTION.zh-CN.md)。

## 9. 代码与论文的对应关系

| 论文内容 | 对应代码 | 状态 |
|---|---|---|
| 仿真环境（式 2.1–2.3） | `experiments/pure_mujoco_env.py`、`common.py` | ✅ 完整 |
| 四类扰动建模（表 2.1） | `DisturbanceConfig`、`STANDARD_DISTURBANCE` | ✅ 完整 |
| PPO 训练与选模（表 2.2） | `ppo_training.py` + 两个入口 | ✅ 完整 |
| 同任务 CEM、随机搜索（表 2.2） | `train_cem_reaching.py`、`train_numeric_optimization.py` | ✅ 完整 |
| 收敛与预算（表 3.1、图 3.1） | `training_convergence.csv`、`plot_convergence.py` | ✅ 可由套件重算 |
| 方法对比（表 3.2、图 3.2） | `main_baseline_comparison.csv` | ✅ |
| 扰动扫描与单源消融（表 3.3、图 3.3–3.4） | `robustness_curve_summary.csv`、`single_vs_composite_ablation.csv` | ✅ |
| 失效分类与分区（表 3.4、图 3.5） | `failure_breakdown.csv`、`region_success.csv` | ✅ |
| 实机 39 次统计（表 3.6、图 3.7） | `analyze_real_robot_trials.py`、`real_robot_data/` | ✅ |
| **DSC-PPO 稳态保持（扩展稿式 (6)、表 8、图 9；早期报告式 2.5、表 3.5、图 3.6）** | `experiments/pure_mujoco_env.py`（`use_dsc_reward=True`、`hold_steps=10`）、`experiments/train_dsc_ppo.py`、`experiments/evaluate_steady_hold.py` | ✅ 完整 |
| ROS 2 实机链路（图 2.3、表 2.3） | `ros2_reference/` | ✅ 参考实现（逆解/标定，不含 aarch64 共享库） |

**范围说明**：本仓库涵盖论文完整仿真实验链路，包含原版无扰动/复合扰动 PPO 变体、DSC-PPO 两阶段课程训练变体（`0.038 m` 末端阻尼奖励、`joint1..joint4` 软限位裕度、出界反弹惩罚与连续 10 步稳态保持判据）以及 80 步稳态保持评估脚本 `evaluate_steady_hold.py`。具体实现细节与公式映射见 [docs/DSC_PPO_IMPLEMENTATION.zh-CN.md](docs/DSC_PPO_IMPLEMENTATION.zh-CN.md)。

## 10. 实机部分

实机沿用"RGB-D 视觉定位 → 手眼外参变换 → Modified-DH 逆运动学 → 五次多项式插值舵机控制"的开环链路，**没有在实机上运行 PPO 策略**。`ros2_reference/` 提供该链路的参考实现：

- `kinematics/transform.py`：Modified-DH 参数、真实连杆长度、关节限位、脉宽↔角度映射。
- `kinematics/search_kinematics_solutions_node.py`：逆解选解节点，含多解筛选与五次多项式平滑插值服务。
- `app_config/calibration.yaml`、`transform.yaml`：深度/像素/运动学偏置与手眼外参。
- `servo_controller/servo_controller.yaml`：6 路舵机 ID、脉宽上下限、中位。
- `urdf/`：JetArm 6DOF URDF/xacro 与 MoveIt `joint_limits.yaml`/`kinematics.yaml`。

硬件与标定关键参数：JetArm 五自由度 + 二指夹爪，HTD-35H/HTS-35H/HX-12H/HTS-21H 总线舵机，Jetson Orin Nano（Ubuntu 22.04 + ROS 2 Humble），Orbbec Gemini Plus（640×480，fx=521.889、fy=525.090、cx=339.687、cy=240.343）；Modified-DH 肩至末端 0.4253 m，比仿真 URDF 长 21.9 mm。

实机数据的完整性要求见 [real_robot_data/real_robot_analysis_notes.zh-CN.md](real_robot_data/real_robot_analysis_notes.zh-CN.md)：G26 缺失必须如实标注，禁止补填；`G08`、`G10` 的嵌入图片不可得，不虚构图像。

## 11. 外部文献与相关工作

本节把本工作放进已有文献的坐标系中；更完整的综述与逐条对比见 [docs/RELATED_WORK.zh-CN.md](docs/RELATED_WORK.zh-CN.md)。

| 方向 | 代表性工作 | 核心思想 | 与本文的关系 |
|---|---|---|---|
| 策略梯度 | TRPO [2]、PPO [1] | 信赖域/裁剪的重要性比更新 | 本文基线算法；DSC-PPO 仍用 PPO clip 目标 |
| 最大熵/双 critic | SAC [3]、TD3 [4] | 离策略、稳定 Q 学习 | 早期对照（`train_sac.py`），最终论文以 PPO 为主 |
| 端到端视觉抓取 | Levine et al. [9]、QT-Opt [10] | 大规模视觉-动作数据学习抓取 | 本文为低维状态到达任务，实机仍是传统视觉-IK 链路 |
| 无梯度策略搜索 | CEM [13]、PETS [14]、ES [20] | 采样-精英-分布更新 | 同任务 CEM 基线（132 参数线性策略） |
| 域随机化 / sim-to-real | Tobin [5]、Peng [6]、Muratore 综述 [19] | 训练时随机化动力学与观测 | 本文四类扰动 + 0×–2.0× 倍率扫描是结构化随机化 |
| 先验 + 残差 RL | Johannink [7]、Silver [8]、Kwon [9] | u = u_base + Δu，学习修正量 | 论文展望中的实机迁移路线 |
| 安全约束 | CBF-QP [17] | 用约束优化保证安全集 | DSC-PPO 用软限位裕度惩罚近似，不是严格 CBF |
| 足式机器人鲁棒性 | Hwangbo [16]、RMA [15] | 执行器网络、在线适应、扰动训练 | 方法学参照：扰动训练与在线补偿 |
| 仿真工具链 | MuJoCo [11]、Isaac Gym [18]、SB3 [12] | 物理仿真与 RL 实现 | 本文使用 MuJoCo 3.3.7 + SB3 2.6.0，纯 CPU |

**本文的差异点**

1. **评价口径**：把"单步首次到达"改成"0.4 s 连续保持"，显式量化末段超调、反弹与关节限位饱和——这是已有抓取 RL 文献中常被成功率掩盖的失效模式。
2. **用奖励整形解决稳态问题**：不换网络、不加示范，只用末段阻尼、抗反弹惩罚与软限位裕度，把稳态成功率从 21%–28% 提到 99.2%–100%。
3. **同任务、同预算的 CEM 对照**：指出"PPO 比 CEM 好 25 倍"这类跨任务比较不成立，重做同任务后差距为 21.3 个百分点。
4. **如实报告负结果**：有实时末端反馈时，扰动训练并不优于无扰动训练；并给出机理解释（视觉偏置上限 < 成功阈值）。
5. **低成本硬件与真实数据**：5 自由度桌面臂 + 39 次实机记录，成功/失败在 3.0/3.5 cm 处完全分离，瓶颈定位到标定与工作区边界。

主要参考文献（完整列表见 [docs/RELATED_WORK.zh-CN.md](docs/RELATED_WORK.zh-CN.md#参考文献)）：

1. Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
2. Schulman et al., *Trust Region Policy Optimization*, arXiv:1502.05477, 2015.
3. Haarnoja et al., *Soft Actor-Critic*, arXiv:1801.01290, 2018.
4. Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods*, arXiv:1802.09477, 2018.
5. Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*, arXiv:1703.06907, 2017.
6. Peng et al., *Sim-to-Real Transfer of Robotic Control with Dynamics Randomization*, arXiv:1710.06537, 2018.
7. Johannink et al., *Residual Reinforcement Learning for Robot Control*, arXiv:1812.03201, 2019.
8. Silver et al., *Residual Policy Learning*, arXiv:1812.06298, 2018.
9. Levine et al., *Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection*, arXiv:1703.07176, 2017.
10. Kalashnikov et al., *QT-Opt: Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation*, arXiv:1806.10293, 2018.
11. Todorov et al., *MuJoCo: A Physics Engine for Model-Based Control*, IROS 2012.
12. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 22(268), 2021.
13. de Boer et al., *A Tutorial on the Cross-Entropy Method*, Annals of Operations Research 134(1):19–67, 2005.
14. Chua et al., *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models*, NeurIPS 2018.
15. Kumar et al., *RMA: Rapid Motor Adaptation for Legged Robots*, arXiv:2107.04034, 2021.
16. Hwangbo et al., *Learning Agile and Dynamic Motor Skills for Legged Robots*, Science Robotics 4(26), 2019.
17. Ames et al., *Control Barrier Function Based Quadratic Programs for Safety Critical Systems*, IEEE TAC 62(8), 2017.
18. Makoviychuk et al., *Isaac Gym: High Performance GPU-Based Physics Simulation for Robot Learning*, arXiv:2108.10470, 2021.
19. Muratore et al., *Robot Learning from Randomized Simulations: A Review*, Frontiers in Robotics and AI 9:799893, 2022.
20. Salimans et al., *Evolution Strategies as a Scalable Alternative to Reinforcement Learning*, arXiv:1703.03864, 2017.

## 12. 局限与后续工作

论文明确列出四点局限，本仓库同样适用：

1. 仿真 URDF 与实机 Modified-DH 在肩至末端相差 21.9 mm，尚未做跨模型真机策略迁移。
2. 仿真观测直接读取 MuJoCo 的真实 TCP，实机若只用带偏置的编码器正运动学推算末端，闭环补偿效果会下降。
3. 仿真只做末端位置到达与稳态保持，未引入夹爪接触、物体抓持与摩擦变化；3 个种子对微小差值的检验能力有限。
4. 实机 39 次样本量偏小，且"有扰动"是人工轻晃桌面，未做定量加速度标定。

后续方向：运动学对齐 + 残差 RL（`u = u_base + Δu`）的真机闭环迁移、接触力学抓取、扩大种子与实机样本、把 `ros2_reference` 的逆解跳变检查纳入自动回归。

## 13. 引用、许可与致谢

### 引用

```bibtex
@misc{mi2026dscppo,
  author       = {Mi, Xiaotong},
  title        = {Damped Safety-Constrained PPO for Disturbance-Resistant
                  Reaching and Steady Holding on a Desktop Manipulator},
  year         = {2026},
  howpublished = {Shanghai Science Seed International Exchange Program},
  url          = {https://github.com/139167/DSC-PPO}
}
```

代码引用信息同时写在 [CITATION.cff](CITATION.cff)。

### 许可

- 作者原创代码以 **MIT License** 发布，见 [LICENSE](LICENSE)。
- `ros2_reference/` 中的 URDF/xacro、STL 网格、舵机与相机配置来自幻尔（Hiwonder）JetArm SDK 及项目原有工作空间，版权归原厂商/原作者，遵循其原始许可；如涉版权问题请联系仓库维护者删除。
- 论文 PDF 仅供学术交流与评审引用。

### 致谢

感谢指导教师在选题、运动学与强化学习思路、论文结构上的指导；感谢上海科学种子国际交流项目提供的支持。写作阶段曾将生成式 AI 工具用于英文语法润色与校对；全部研究设计、实验、代码与指标均由作者独立验证并核对确认。
