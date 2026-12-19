# 代码地图（CODE MAP）

[English](CODE_MAP.md) | **简体中文**

本文件逐个说明仓库中的文件：它解决什么问题、从哪里读数据、把结果写到哪里、被谁调用。第一次读代码时建议按 **入口速查 → 分层依赖 → 阅读顺序** 走。

---

## 1. 入口速查

| 想做什么 | 运行（在 `sim_mujoco/` 下） | 产出位置 |
|---|---|---|
| 跑回归测试 | `python experiments/test_core.py` | 终端（19 项） |
| 检查环境/可达性/兼容性 | `python experiments/audit_environment.py` | `results/environment_audit.*` |
| 训练无扰动 PPO | `python experiments/train_ppo_no_disturbance.py --seed 20260817` | `results/ppo_no_disturbance/seed_<seed>/` |
| 训练扰动 PPO | `python experiments/train_ppo_with_disturbance.py --seed 20260817` | `results/ppo_with_disturbance/seed_<seed>/` |
| 训练 DSC-PPO | `python experiments/train_dsc_ppo.py --seed 20260817` | `results/dsc_ppo/seed_<seed>/` |
| 训练同任务 CEM | `python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817` | `results/cem_reaching_<variant>/seed_<seed>/` |
| 训练随机搜索基线 | `python experiments/train_numeric_optimization.py` | `results/numeric_optimization_*.{json,csv}` |
| 评估全部方法 | `python experiments/evaluate_robustness_suite.py --workers 12` | `results/*.csv`（见第 2 节） |
| 评估 80 步稳态保持 | `python experiments/evaluate_steady_hold.py` | `results/steady_hold_*.csv` |
| 统计实机记录 | `python experiments/analyze_real_robot_trials.py` | `results/real_robot_*` |
| 画数据图 | `python experiments/plot_revised_figures.py` | `figures/` |
| 生成报告 | `python experiments/build_report.py` | `docs/REVISED_PAPER_REPORT.md` 等 |
| 复核报告 | `python experiments/verify_report.py` | 终端（逐格比对） |
| 一键全流程 | `bash run_all.sh` | 以上全部 |

> 所有脚本都假定**当前工作目录是 `sim_mujoco/`**。`common.ROOT` 由 `experiments/` 的父目录推出，所有默认路径都相对它解析，因此换机器只需保持目录结构。

---

## 2. `sim_mujoco/experiments/`（41 个文件）

### 2.1 环境与公共设施

| 文件 | 用途 | 关键接口 / 产出 |
|---|---|---|
| `common.py` | 全局常量、目标划分、环境工厂、指标汇总 | `DEFAULT_SEED=20260817`、`TRAIN_ENV_STEP_BUDGET=400_000`、`STANDARD_DISTURBANCE`、`make_fixed_env()`、`summarize_errors()`、`target_region()`；`ROOT` 指向 `sim_mujoco/` |
| `pure_mujoco_env.py` | Gymnasium 环境（纯 MuJoCo，无 ROS 2） | `JetArmPureMujocoReachEnv`、`DisturbanceConfig`、`CONDITIONS`、`condition()`、`classify_failure()`；`info` 带完整诊断量 |
| `validation.py` | 固定种子的验证 rollout 与选模规则 | `build_validators()`、`selection_key()` |
| `split_targets.py` | 重新生成 200/60/100 目标划分 | `data/target_splits/*.csv`、`split_config.json` |

### 2.2 训练

| 文件 | 用途 | 说明 |
|---|---|---|
| `ppo_training.py` | 共享 PPO 训练流程 | `train_ppo()`：`DummyVecEnv` + `PPO` + `ValModelSelectionCallback`；验证频率 2,500 步；保存最优/最终/50k 快照；日志 `val_log.csv`、`train_episodes.csv`、`run_config.json` |
| `train_ppo_no_disturbance.py` | 无扰动 PPO 入口 | 训练在 clean；按 clean 验证成功率选模；保留 composite 最优作为对照 |
| `train_ppo_with_disturbance.py` | 扰动 PPO 入口 | 训练在 1.0× composite；按 composite 验证成功率选模 |
| `train_dsc_ppo.py` | DSC-PPO 两阶段课程入口 | 阶段 1（0–140k）：5 步保持、`0.5×` 扰动；阶段 2（140k–400k）：10 步保持、`25%` 无扰动 + `75% U(0.5,1.5)×`；`SteadyHoldValidator` |
| `train_cem_reaching.py` | 同任务 CEM 基线 | `LinearReachPolicy`（21→6，132 参数）、`select_elites()`、`update_distribution()`；种群 25 / 精英 5 / 400k 步 |
| `train_numeric_optimization.py` | 开环随机搜索基线 | 搜索一组固定关节目标；`joint_target_provider()`、`constant_action_provider()` |
| `train_sac.py` | SAC 早期对照（存档） | 旧流程的 100k 步 SAC，最终论文未使用 |
| `cem_direct.py` | 抓取-抬升 CEM（旧流程，存档） | 与 PPO 任务不同（grasp-and-lift），仅作历史对照，不用于论文同任务比较 |

### 2.3 评估与聚合

| 文件 | 用途 | 关键产出 |
|---|---|---|
| `evaluation_tasks.py` | 模型注册表 + 单任务 runner | `model_entries()`、`build_jobs()`、`run_job()`；保证同 `(eval_seed, target)` 下扰动一致 |
| `evaluate_robustness_suite.py` | 实验 A–E 总入口 | 见第 1 节命令；生成 11 个 CSV |
| `evaluate_steady_hold.py` | 80 步稳态保持评估（扩展稿表 8 / 图 9；早期报告表 3.5 / 图 3.6） | 运行原版无扰动/扰动 PPO 与 DSC-PPO 完整 80 步；生成 `steady_hold_{per_episode,summary,target36_traj}.csv` |
| `suite_reports.py` | 逐回合结果 → 汇总表 | `mean_std_table()`、`failure_table()`、`region_table()`、`paired_comparison()`、`training_budget_table()`、`training_convergence()` |
| `evaluate_all_methods.py` | 旧版无扰动评估（存档） | 已被套件取代；`train_disturbance` 只是标签，不能用于 1.0× 对比 |
| `extended_budget_check.py` | 80 万步延长检查（补充实验） | 论证 400k 已平台期 |

### 2.4 审计与测试

| 文件 | 用途 |
|---|---|
| `test_core.py` | 19 项回归测试：CEM 更新方向/平滑、扰动语义、与旧环境逐位兼容、DSC-PPO 奖励/保持/课程、失效分类、统计口径、实机记录解析 |
| `audit_environment.py` | 体检总入口：可达性 + 运行时 + 与旧环境逐步一致性 |
| `audit_reachability.py` | 360 个目标在关节限位内的可达性与最小裕度 |
| `audit_runtime.py` | 环境逐步一致性（40 回合 × 3,200 步，观测/奖励差值为 0） |
| `audit_report.py` | 体检结果渲染成 Markdown |
| `kinematic_reach.py` | 平面 3 俯仰关节的阻尼高斯-牛顿逆解与限位裕度（审计用） |

### 2.5 实机记录

| 文件 | 用途 |
|---|---|
| `analyze_real_robot_trials.py` | 读 `real_robot_data/real_robot_40_trials.csv`，输出 8 组统计、总表、失效模式、Markdown/JSON；G26 保持缺失 |

### 2.6 报告与图表

| 文件 | 用途 |
|---|---|
| `report_tables.py` | 报告中的通用 Markdown 表与引用数字（从 `results/` 读） |
| `report_tables_results.py` | 实验 A–E 与补充实验的表 |
| `report_tables_real.py` | 实机参数表与 39 次记录表 |
| `build_report.py` | 用 `docs/src/*.md` 的 `{{table:}}`/`{{n:}}`/`{{keep:}}` 占位符生成全文报告；数字全部来自 `results/` |
| `verify_report.py` | 不复用生成代码，直接从原始数据重算并与报告逐格比对（24 项） |
| `write_report.py` | 早期报告生成器（存档） |
| `plot_style.py` | 统一配色、面板、300 DPI 输出 |
| `plot_revised_figures.py` | 全部数据图的一键入口 |
| `plot_robustness.py` | A–E 的曲线/柱状/失败构成/分区热图 |
| `plot_convergence.py` | 训练/验证收敛曲线与目标划分图 |
| `plot_results.py`、`plot_sac.py`、`plot_cem_direct.py` | 旧流程图表（存档） |
| `diagram_kit.py`、`draw_diagrams.py`、`draw_deployment.py` | 系统结构/流程/部署示意图（中文标注） |

---

## 3. `sim_mujoco/sim_mujoco/`：模型与几何

| 文件 | 用途 |
|---|---|
| `assets/jetarm_real/jetarm_compiled_scene.xml` | **默认仿真场景**（机器人 + 桌面 + 光照），`common.DEFAULT_MODEL_PATH` 指向它 |
| `assets/jetarm_real/jetarm_compiled.xml` | 编译后的机器人 MJCF（不含场景） |
| `assets/jetarm_real/jetarm_mujoco_source.urdf` | 由实机 URDF 清洗得到的 MJCF 源 |
| `assets/jetarm_real/jetarm_visual_source.urdf`、`jetarm_visual_compiled.xml` | 仅视觉几何版本（渲染用） |
| `assets/jetarm_real/meshes/` | JetArm 6DOF 与夹爪的 STL 网格 |
| `assets/jetarm_minimal.xml` | 最小可行性场景（关节/执行器验证） |
| `compile_urdf_to_mjcf.py` | URDF → MJCF：补执行器、阻尼、接触参数；跳过 `gazebo`/`transmission` |
| `build_compiled_scene.py` | 给 MJCF 加桌面、光照、相机等场景元素，并生成 `jetarm_compiled_scene.xml` |
| `pulse_to_mujoco.py` | 舵机脉宽 ↔ 弧度 ↔ 执行器指令的换算（`arm_pulses_to_rad()`、`command_to_qpos()`、`qpos_to_ctrl()`） |
| `verify_mujoco.py` | 检查模型可加载、关节名齐全、位置执行器可控 |
| `validate_jetarm_real.py` | 用实机初始脉宽验证模型位形 |
| `view_jetarm_real.py` | MuJoCo viewer 交互查看 |
| `inspect_base_height.py` | 检查基座/网格高度，排查初始穿模 |
| `tests/test_grasp.py` | 夹爪抓取的手动可视化测试（阻尼最小二乘 IK） |

---

## 4. `ros2_reference/`：实机参考实现

| 路径 | 内容 |
|---|---|
| `kinematics/transform.py` | Modified-DH 参数、真实连杆长度、5 轴限位、脉宽↔角度映射 |
| `kinematics/search_kinematics_solutions_node.py` | 逆解选解节点：多解筛选 + 五次多项式平滑插值服务 |
| `kinematics/kinematics_control.py` / `kinematics_demo.py` | 客户端调用示例 |
| `app_code/calibration.py` | 视觉/深度/像素偏置标定 |
| `app_code/grasp.py` / `pick_and_place.py` | 抓取与抓放执行流程 |
| `app_config/calibration.yaml` | depth / kinematics / pixel 三类偏置与尺度补偿 |
| `app_config/transform.yaml` | 手眼外参、桌面平面方程、白区标定 |
| `app_config/config.yaml` / `positions.yaml` | 标定区尺寸、预设位姿 |
| `servo_controller/servo_controller.yaml` | 6 路舵机 ID、脉宽上下限、中位 |
| `peripherals/camera_info.yaml` | 640×480 内参与畸变 |
| `urdf/*.xacro`、`joint_limits.yaml`、`kinematics.yaml` | JetArm 6DOF 描述与 MoveIt 配置 |

> `forward_kinematics.so` / `inverse_kinematics.so` 是 Jetson（aarch64）编译产物，未纳入仓库；在 x86 上不能直接导入。

---

## 5. `real_robot_data/`

| 文件 | 内容 |
|---|---|
| `real_robot_40_trials.csv` | G01–G40 原始记录：编号、区域+工况、偏差（cm）、结果（0/1）；G26 为空 |
| `real_robot_analysis_notes.zh-CN.md` | 数据完整性、8 组统计、成功/失败分界、失效分析、写作口径 |

---

## 6. 依赖关系

```mermaid
graph TD
    common --> pure_mujoco_env
    common --> validation
    pure_mujoco_env --> validation
    validation --> ppo_training
    ppo_training --> train_ppo_no_disturbance
    ppo_training --> train_ppo_with_disturbance
    pure_mujoco_env --> train_dsc_ppo
    ppo_training --> train_dsc_ppo
    validation --> train_dsc_ppo
    common --> train_cem_reaching
    common --> train_numeric_optimization
    validation --> train_cem_reaching
    pure_mujoco_env --> evaluation_tasks
    train_cem_reaching --> evaluation_tasks
    evaluation_tasks --> evaluate_robustness_suite
    suite_reports --> evaluate_robustness_suite
    pure_mujoco_env --> evaluate_steady_hold
    evaluate_robustness_suite --> plot_robustness
    suite_reports --> report_tables_results
    report_tables_results --> build_report
    report_tables --> build_report
    report_tables_real --> build_report
    build_report --> verify_report
```

---

## 7. 建议阅读顺序

1. `experiments/common.py`（常量与路径）→ `experiments/pure_mujoco_env.py`（环境与扰动）
2. `experiments/ppo_training.py` + 两个训练入口（训练与选模）
3. `experiments/evaluate_robustness_suite.py` + `evaluation_tasks.py` + `suite_reports.py`（评估与聚合）
4. `experiments/analyze_real_robot_trials.py`（实机统计）
5. `sim_mujoco/compile_urdf_to_mjcf.py`、`build_compiled_scene.py`、`pulse_to_mujoco.py`（模型从哪来）
6. `ros2_reference/kinematics/`（实机链路）

---

## 8. 新旧流程区分

- **当前流程（论文使用）**：`pure_mujoco_env` + `ppo_training` + `train_cem_reaching` + `evaluate_robustness_suite`（预算 400k，单步首次到达判据），以及 `train_dsc_ppo` + `evaluate_steady_hold`（400k 两阶段课程，10 步 / 0.4 s 稳态保持判据）。
- **旧流程（存档，不在 `run_all.sh` 中）**：`cem_direct.py`（抓取-抬升）、`train_sac.py`、`evaluate_all_methods.py`、`plot_sac.py`、`plot_cem_direct.py`、`write_report.py`。旧流程的 CEM 与 PPO 任务不同，成功率不可直接相减；`fair_ppo_cem_experiment.md` 记录了 100k 预算下的对齐尝试。
- **报告生成**：`build_report.py` 需要 `docs/src/` 正文源文件；本发布未包含这些源文件，因此 `run_all.sh` 在缺少 `docs/src` 时会跳过报告步骤（见 `run_all.sh` 第 7 步）。
