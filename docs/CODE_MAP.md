# CODE MAP

[**English**](CODE_MAP.md) | [简体中文](CODE_MAP.zh-CN.md)

This file explains every file in the repository: what it solves, which data it reads, where it writes results, and who calls it. If you are reading the code for the first time, follow **entry points → layered dependencies → reading order**.

---

## 1. Entry points

| Goal | Command (from `sim_mujoco/`) | Output |
|---|---|---|
| Run regression tests | `python experiments/test_core.py` | Terminal (19 tests) |
| Audit environment/reachability/compatibility | `python experiments/audit_environment.py` | `results/environment_audit.*` |
| Train clean PPO | `python experiments/train_ppo_no_disturbance.py --seed 20260817` | `results/ppo_no_disturbance/seed_<seed>/` |
| Train disturbance PPO | `python experiments/train_ppo_with_disturbance.py --seed 20260817` | `results/ppo_with_disturbance/seed_<seed>/` |
| Train DSC-PPO | `python experiments/train_dsc_ppo.py --seed 20260817` | `results/dsc_ppo/seed_<seed>/` |
| Train same-task CEM | `python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817` | `results/cem_reaching_<variant>/seed_<seed>/` |
| Train random-search baseline | `python experiments/train_numeric_optimization.py` | `results/numeric_optimization_*.{json,csv}` |
| Evaluate all methods | `python experiments/evaluate_robustness_suite.py --workers 12` | `results/*.csv` (see section 2) |
| Evaluate 80-step steady-hold | `python experiments/evaluate_steady_hold.py` | `results/steady_hold_*.csv` |
| Analyze real trials | `python experiments/analyze_real_robot_trials.py` | `results/real_robot_*` |
| Plot data figures | `python experiments/plot_revised_figures.py` | `figures/` |
| Build report | `python experiments/build_report.py` | `docs/REVISED_PAPER_REPORT.md` etc. |
| Verify report | `python experiments/verify_report.py` | Terminal (cell-by-cell comparison) |
| One-shot pipeline | `bash run_all.sh` | Everything above |

> All scripts assume the **current working directory is `sim_mujoco/`**. `common.ROOT` is derived from the parent of `experiments/`, and every default path resolves against it, so moving the repository only requires keeping the directory layout.

---

## 2. `sim_mujoco/experiments/` (41 files)

### 2.1 Environment and shared utilities

| File | Purpose | Key interfaces / outputs |
|---|---|---|
| `common.py` | Global constants, target splits, environment factory, metric summary | `DEFAULT_SEED=20260817`, `TRAIN_ENV_STEP_BUDGET=400_000`, `STANDARD_DISTURBANCE`, `make_fixed_env()`, `summarize_errors()`, `target_region()`; `ROOT` points to `sim_mujoco/` |
| `pure_mujoco_env.py` | Gymnasium environment (plain MuJoCo, no ROS 2) | `JetArmPureMujocoReachEnv`, `DisturbanceConfig`, `CONDITIONS`, `condition()`, `classify_failure()`; `info` carries full diagnostics |
| `validation.py` | Fixed-seed validation rollouts and selection rule | `build_validators()`, `selection_key()` |
| `split_targets.py` | Regenerate the 200/60/100 target splits | `data/target_splits/*.csv`, `split_config.json` |

### 2.2 Training

| File | Purpose | Notes |
|---|---|---|
| `ppo_training.py` | Shared PPO training routine | `train_ppo()`: `DummyVecEnv` + `PPO` + `ValModelSelectionCallback`; validation every 2,500 steps; best/final/50k snapshots; `val_log.csv`, `train_episodes.csv`, `run_config.json` |
| `train_ppo_no_disturbance.py` | Clean PPO entry | Trains on clean; selects on clean validation success; keeps the composite best as an alternate |
| `train_ppo_with_disturbance.py` | Disturbance PPO entry | Trains on 1.0× composite; selects on composite validation success |
| `train_dsc_ppo.py` | DSC-PPO two-stage curriculum entry | Stage 1 (0–140k): 5-step hold, `0.5×` disturbance; Stage 2 (140k–400k): 10-step hold, `25%` clean + `75% U(0.5,1.5)×`; `SteadyHoldValidator` |
| `train_cem_reaching.py` | Same-task CEM baseline | `LinearReachPolicy` (21→6, 132 parameters), `select_elites()`, `update_distribution()`; population 25 / elites 5 / 400k steps |
| `train_numeric_optimization.py` | Open-loop random-search baseline | Searches one fixed joint target; `joint_target_provider()`, `constant_action_provider()` |
| `train_sac.py` | Early SAC comparison (archived) | Legacy 100k-step SAC; not used in the final paper |
| `cem_direct.py` | Grasp-and-lift CEM (legacy flow, archived) | A different task from PPO (grasp-and-lift); kept for history, not used for the same-task comparison |

### 2.3 Evaluation and aggregation

| File | Purpose | Key outputs |
|---|---|---|
| `evaluation_tasks.py` | Model registry + single-job runner | `model_entries()`, `build_jobs()`, `run_job()`; ensures identical disturbances for the same `(eval_seed, target)` |
| `evaluate_robustness_suite.py` | Entry point of experiments A–E | See commands above; produces 11 CSVs |
| `evaluate_steady_hold.py` | 80-step steady-hold evaluator (expanded Table 8 / Fig. 9; earlier report Table 3.5 / Fig. 3.6) | Runs Vanilla Undisturbed/Disturbed PPO and DSC-PPO for full 80 steps; outputs `steady_hold_{per_episode,summary,target36_traj}.csv` |
| `suite_reports.py` | Per-episode results → summary tables | `mean_std_table()`, `failure_table()`, `region_table()`, `paired_comparison()`, `training_budget_table()`, `training_convergence()` |
| `evaluate_all_methods.py` | Legacy no-disturbance evaluation (archived) | Superseded by the suite; `train_disturbance` is only a label and must not be used for 1.0× comparisons |
| `extended_budget_check.py` | 800k-step extension check (supplementary) | Shows the 400k budget is on the plateau |

### 2.4 Audits and tests

| File | Purpose |
|---|---|
| `test_core.py` | 19 regression tests: CEM elite direction/smoothing, disturbance semantics, bit-for-bit compatibility with the legacy environment, DSC-PPO reward/hold/curriculum, failure classification, statistics, real-trial parsing |
| `audit_environment.py` | Audit entry point: reachability + runtime + step-by-step legacy consistency |
| `audit_reachability.py` | Reachability and minimum joint-limit margin of the 360 targets |
| `audit_runtime.py` | Step-by-step consistency (40 episodes × 3,200 steps, observation/reward difference = 0) |
| `audit_report.py` | Renders audit results to Markdown |
| `kinematic_reach.py` | Damped Gauss-Newton IK and limit margins for the three pitch joints (auditing) |

### 2.5 Real-robot records

| File | Purpose |
|---|---|
| `analyze_real_robot_trials.py` | Reads `real_robot_data/real_robot_40_trials.csv`, writes 8-group statistics, totals, failure modes, Markdown/JSON; G26 stays missing |

### 2.6 Reports and figures

| File | Purpose |
|---|---|
| `report_tables.py` | Shared Markdown tables and quoted numbers (read from `results/`) |
| `report_tables_results.py` | Tables for experiments A–E and supplementary checks |
| `report_tables_real.py` | Real-robot parameter tables and the 39-trial table |
| `build_report.py` | Fills `{{table:}}`/`{{n:}}`/`{{keep:}}` placeholders in `docs/src/*.md`; all numbers come from `results/` |
| `verify_report.py` | Independent verification (24 checks): recomputes from raw data instead of reusing generator code |
| `write_report.py` | Early report generator (archived) |
| `plot_style.py` | Shared colors, panels and 300 DPI output |
| `plot_revised_figures.py` | One-shot entry for all data figures |
| `plot_robustness.py` | A–E curves, bars, failure composition, region heatmaps |
| `plot_convergence.py` | Training/validation convergence and the target-split map |
| `plot_results.py`, `plot_sac.py`, `plot_cem_direct.py` | Legacy figures (archived) |
| `diagram_kit.py`, `draw_diagrams.py`, `draw_deployment.py` | System/flow/deployment diagrams (Chinese labels) |

---

## 3. `sim_mujoco/sim_mujoco/`: models and geometry

| File | Purpose |
|---|---|
| `assets/jetarm_real/jetarm_compiled_scene.xml` | **Default simulation scene** (robot + table + lighting); `common.DEFAULT_MODEL_PATH` points to it |
| `assets/jetarm_real/jetarm_compiled.xml` | Compiled robot MJCF (without the scene) |
| `assets/jetarm_real/jetarm_mujoco_source.urdf` | MJCF source cleaned from the real URDF |
| `assets/jetarm_real/jetarm_visual_source.urdf`, `jetarm_visual_compiled.xml` | Visual-only geometry (for rendering) |
| `assets/jetarm_real/meshes/` | STL meshes of the JetArm 6DOF arm and gripper |
| `assets/jetarm_minimal.xml` | Minimal feasibility scene (joint/actuator checks) |
| `compile_urdf_to_mjcf.py` | URDF → MJCF: adds actuators, damping and contact parameters; skips `gazebo`/`transmission` |
| `build_compiled_scene.py` | Adds table, lighting, camera and other scene elements to produce `jetarm_compiled_scene.xml` |
| `pulse_to_mujoco.py` | Servo pulse ↔ radians ↔ actuator command (`arm_pulses_to_rad()`, `command_to_qpos()`, `qpos_to_ctrl()`) |
| `verify_mujoco.py` | Checks that the model loads, joints exist and position actuators respond |
| `validate_jetarm_real.py` | Validates the model pose against the real robot's initial pulses |
| `view_jetarm_real.py` | Interactive MuJoCo viewer |
| `inspect_base_height.py` | Checks base/mesh heights to detect initial interpenetration |
| `tests/test_grasp.py` | Manual visual grasp test (damped least-squares IK) |

---

## 4. `ros2_reference/`: real-robot reference implementation

| Path | Content |
|---|---|
| `kinematics/transform.py` | Modified-DH parameters, real link lengths, 5-axis limits, pulse↔angle mapping |
| `kinematics/search_kinematics_solutions_node.py` | IK selection node: multi-solution filtering + quintic-polynomial smoothing service |
| `kinematics/kinematics_control.py` / `kinematics_demo.py` | Client call examples |
| `app_code/calibration.py` | Visual/depth/pixel offset calibration |
| `app_code/grasp.py` / `pick_and_place.py` | Grasp and pick-and-place execution |
| `app_config/calibration.yaml` | depth / kinematics / pixel offsets and scale compensation |
| `app_config/transform.yaml` | Hand-eye extrinsics, table plane equation, white-region calibration |
| `app_config/config.yaml` / `positions.yaml` | Calibration-area size and preset poses |
| `servo_controller/servo_controller.yaml` | 6 servo IDs, pulse limits and neutral positions |
| `peripherals/camera_info.yaml` | 640×480 intrinsics and distortion |
| `urdf/*.xacro`, `joint_limits.yaml`, `kinematics.yaml` | JetArm 6DOF description and MoveIt configuration |

> `forward_kinematics.so` / `inverse_kinematics.so` are Jetson (aarch64) build artefacts and are not included; they cannot be imported on x86.

---

## 5. `real_robot_data/`

| File | Content |
|---|---|
| `real_robot_40_trials.csv` | Raw G01–G40 records: ID, region + condition, deviation (cm), result (0/1); G26 is empty |
| `real_robot_analysis_notes.md` | Data completeness, 8-group statistics, success/failure boundary, failure analysis, reporting conventions |

---

## 6. Dependencies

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

## 7. Suggested reading order

1. `experiments/common.py` (constants and paths) → `experiments/pure_mujoco_env.py` (environment and disturbances)
2. `experiments/ppo_training.py` + the two training entry points (training and model selection)
3. `experiments/evaluate_robustness_suite.py` + `evaluation_tasks.py` + `suite_reports.py` (evaluation and aggregation)
4. `experiments/analyze_real_robot_trials.py` (real-robot statistics)
5. `sim_mujoco/compile_urdf_to_mjcf.py`, `build_compiled_scene.py`, `pulse_to_mujoco.py` (where the model comes from)
6. `ros2_reference/kinematics/` (the real-robot pipeline)

---

## 8. Current vs legacy flows

- **Current flow (used in the paper)**: `pure_mujoco_env` + `ppo_training` + `train_cem_reaching` + `evaluate_robustness_suite` (400k budget, single-step first-arrival criterion) plus `train_dsc_ppo` + `evaluate_steady_hold` (400k two-stage curriculum, 10-step / 0.4 s steady-hold criterion).
- **Legacy flow (archived, not in `run_all.sh`)**: `cem_direct.py` (grasp-and-lift), `train_sac.py`, `evaluate_all_methods.py`, `plot_sac.py`, `plot_cem_direct.py`, `write_report.py`. The legacy CEM and PPO solve different tasks, so their success rates cannot be subtracted; `fair_ppo_cem_experiment.md` records the 100k-budget alignment attempt.
- **Report generation**: `build_report.py` needs the prose sources in `docs/src/`; this release does not include them, so `run_all.sh` skips the report step when `docs/src` is absent (see step 7 of `run_all.sh`).
