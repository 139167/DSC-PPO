# 扩展稿—代码—证据对应表（2026-12-19 版稿件）

[English](MANUSCRIPT_CODE_MAP.md) | **简体中文**

随库的 `DSC-PPO-paper.pdf` 是较早的 9 页仿真专题报告，公式、表、图编号不同。本页对应 **扩展稿**《基于强化学习的抗干扰机械臂抓取系统》。

| 扩展稿位置 | 仓库证据 | 状态与边界 |
|---|---|---|
| 第 3 章、图 1–3、表 3 | `ros2_reference/`、`real_robot_data/`、`hardware/servo_characterization/` | 参考实现与已记录参数；实机运行的是传统开环链路，不是 PPO |
| 4.1 节、式 (1)–(5)、表 4 | `sim_mujoco/experiments/pure_mujoco_env.py`、`common.py`、`ppo_training.py` | 已实现；仿真观测含理想真实末端坐标，未直接建模舵机迟滞或桌面振动 |
| 4.2 节、式 (6)、表 4 | `sim_mujoco/experiments/pure_mujoco_env.py`（`use_dsc_reward`、hold 计数、软裕度）、`train_dsc_ppo.py` | 已实现的是组合训练方案；同目标的标准 PPO 对照和单组件消融尚未实现/报告 |
| 4.3 节、式 (7)–(9)、表 3 | `ros2_reference/`、`hardware/servo_characterization/scripts/`、`data/` | 测量脚本与数据在库；式 (9) 只是变量结构归纳，不是已拟合的参数化模型 |
| 4.4 节、式 (10) | 尚无实现 | 明确是后续的“前馈 + 上下文多臂赌博机残差”接口，未在实机验证 |
| 5.1–5.3 节、表 5–8、图 4–9 | `evaluate_robustness_suite.py`、`evaluate_steady_hold.py`、`suite_reports.py`、`plot_revised_figures.py` | PPO/CEM 流程已实现。**本检出中没有 Open-Loop Nominal IK 与 Feedback DLS-IK 的实现**，尽管扩展稿表 6、表 8 列有这两条基线。生成的 `sim_mujoco/results/`、`figures/` 与模型检查点被 git 忽略，**未随库发布**，需重跑 |
| 5.4–5.5 节、表 9–10、图 10–15 | `real_robot_data/`、`sim_mujoco/experiments/analyze_real_robot_trials.py`、`hardware/servo_characterization/` | 原始 CSV 与派生汇总在库；可在 `hardware/servo_characterization/` 下运行 `analysis/verify_hardware_numbers.py` 做离线算术复核 |

## 证据说明

- **仿真结果**：发布包含代码、目标划分与随库报告，但未包含逐回合仿真 CSV、训练日志或检查点；因此仿真数字需要重跑，不能只靠提交的原始产物复算。
- **缺失基线代码**：扩展稿中的 Open-Loop Nominal IK 与 Feedback DLS-IK 两行没有实现、配置或原始结果；其数字无法由本发布复现，投稿前应删除或补齐代码。
- **实机抓取记录**：保留 40 条计划记录和唯一缺失的 G26，未做插补。`analyze_real_robot_trials.py` 用偏差阈值将 G08、G10 两次大偏差与普通失误分开；原始 CSV 没有同步逆解诊断日志，所以这些失效机理标签属于事后解释，不是直接观测到的根因。
- **硬件标定数据**：原始测量未改；`data/DATA_MANIFEST.csv` 记录字节数与 SHA-256。`reports/legacy/` 是历史快照，部分链接沿用重组前路径；当前目录以本索引与 `data/README.md` 为准。
- **许可**：MIT，见根目录 `LICENSE`。第三方 ROS 2/URDF 资产保留各自已有的来源说明。

## 一条命令做离线硬件复核

```bash
cd hardware/servo_characterization
python -m pip install -r requirements-analysis.txt
python analysis/verify_hardware_numbers.py
```

复核只读 CSV，不打开串口，不需要 ROS 2，也不会驱动机器人。
