# DSC-PPO

[**English**](README.md) | [简体中文](README.zh-CN.md)

**Damped Safety-Constrained PPO**
Disturbance-resistant reaching and steady holding on a desktop manipulator

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#prerequisites)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.3.7-1f6feb)](https://mujoco.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.6.0-2ea44f)](https://github.com/DLR-RM/stable-baselines3)
[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros)](https://docs.ros.org/en/humble/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Bundled technical report**: *Damped Safety-Constrained PPO for Disturbance-Resistant Reaching and Steady Holding on a Desktop Manipulator* ([PDF](docs/DSC-PPO-paper.pdf), 9 pp., 8 Dec 2026)
>
> The expanded 19 Dec 2026 manuscript adds the physical servo-characterization study. Its hardware code, raw measurements and analysis live in [`hardware/servo_characterization/`](hardware/servo_characterization/README.md). Equation/table numbers in the bundled 9-page report predate that expansion; see [`docs/MANUSCRIPT_CODE_MAP.md`](docs/MANUSCRIPT_CODE_MAP.md) for the mapping to the expanded manuscript.
>
> **Chinese project title**: 基于 PPO 的机械臂抗扰动系统配置优化研究
>
> **Author**: Xiaotong Mi (宓孝同), Shanghai Starriver Bilingual School
>
> **Hardware**: Hiwonder JetArm 5-DOF desktop arm with a two-finger parallel gripper / Jetson Orin Nano / Orbbec Gemini Plus RGB-D / ROS 2 Humble

This repository is the **reproducibility package for the study**. It contains (i) the MuJoCo reaching/steady-hold environment, PPO/CEM/IK baselines, disturbance sweep, failure analysis and real-robot trial statistics; (ii) ROS 2 reference code for the deployed open-loop grasp pipeline; and (iii) the five-axis bus-servo characterization data, scripts and reports. The physical arm does **not** run a learned policy; the simulation and hardware parts are linked through the error-scale analysis and a proposed future interface, not by a completed sim-to-real transfer.

---

## Table of contents

- [1. Background and research questions](#1-background-and-research-questions)
- [2. Method overview](#2-method-overview)
- [3. Key results](#3-key-results)
- [4. Repository layout](#4-repository-layout)
- [5. Code structure](#5-code-structure)
- [6. Environment interface and training configuration](#6-environment-interface-and-training-configuration)
- [7. Quick start](#7-quick-start)
- [8. Reproducing the experiments](#8-reproducing-the-experiments)
- [9. Code-paper mapping](#9-code-paper-mapping)
- [10. Real-robot part](#10-real-robot-part)
- [11. Related work](#11-related-work)
- [12. Limitations and future work](#12-limitations-and-future-work)
- [13. Citation, license and acknowledgements](#13-citation-license-and-acknowledgements)

---

## 1. Background and research questions

In home-service and elderly-care scenarios, small table vibrations, RGB-D observation noise, joint zero-offset errors and link-geometry mismatch push the end effector away from its target and make grasps fail. The conventional "visual detection → hand-eye transform → inverse kinematics → servo interpolation" pipeline is open-loop and cannot compensate for these deviations online. End-to-end reinforcement learning, on the other hand, is sample-hungry on a 5-DOF contact task and gives no guarantee of terminal stability.

The study asks three questions in MuJoCo simulation and on a ROS 2 real robot:

1. With real-time end-effector feedback, how much does closed-loop PPO improve over open-loop control and CEM under multi-source composite disturbances?
2. When real-time end-effector feedback is already available, is disturbance training necessarily better?
3. Vanilla PPO overshoots, rebounds and saturates joint limits near the target under the "single-step first arrival" criterion. Can DSC-PPO solve this under a **0.4 s steady-hold** criterion that is closer to a real grasp?

Hypotheses: **H1** closed-loop PPO is significantly better than open-loop control and a linear CEM; **H2** DSC-PPO trained with terminal damping, an anti-rebound penalty and joint soft-limit margins is significantly better than vanilla PPO.

## 2. Method overview

| Component | Design |
|---|---|
| Simulator | MuJoCo 3.3.7, JetArm 6-joint MJCF compiled from the real URDF and corrected; CPU only |
| Task | 3-D Cartesian reaching: 21-D observation → 6-D joint-position increment; success when the TCP is within 25 mm of the true target |
| Episode | 80 control periods × 20 physics steps (0.04 s per period, 3.2 s in total); targets are taken from the training split in order, cycling |
| Disturbances | Visual observation bias, joint zero offset, link-length error, execution/initial noise; each switchable, and all scaled by a global 0×–2.0× multiplier |
| Policy | Stable-Baselines3 `MlpPolicy` (21→64→64→6, 11,597 parameters) with the PPO clipped objective |
| Training budget | 400,000 environment steps, 3 seeds (20260817/18/19), best validation checkpoint |
| Baselines | Zero-action open loop, random search over a fixed joint target, same-task CEM (21→6 linear policy, 132 parameters, population 25 / elites 5) |
| Evaluation | 100-point held-out test set × 3 evaluation seeds; every policy faces identical disturbance realizations for the same `(eval seed, target)`, enabling paired comparisons |
| DSC-PPO changes | Success requires 10 consecutive steps (0.4 s) within 25 mm; the reward adds terminal damping, an anti-rebound penalty, a 0.20 rad soft-limit margin on joints 1–4 and an out-of-tolerance penalty |

Disturbance magnitudes at 1.0×: visual bias XY ±5 mm / Z ±3 mm, joint zero offset ±1.5°, link-length error ±2 mm, control noise σ=0.01 rad, initial joint noise σ=0.03 rad. Training and evaluation use the same standard magnitudes, only the multiplier differs.

## 3. Key results

All numbers are taken from the paper (mean ± s.d. over 3 training seeds; simulation on the 100-target test set, real robot over 39 valid trials).

### 3.1 First arrival: closed-loop PPO clearly beats open-loop control and CEM

| Method | Success 0× | Success 1.0× | Mean error 0× / mm | Mean error 1.0× / mm |
|---|---:|---:|---:|---:|
| Untuned control (zero action) | 0.0 | 0.0 | 517.8 | 516.7 |
| Random search (fixed joint target) | 0.0 | — | 133.5 | — |
| Same-task CEM, trained clean | 80.7 ± 19.5 | 78.3 ± 18.2 | 30.5 ± 12.6 | 33.6 ± 11.1 |
| Same-task CEM, trained with disturbance | 66.0 ± 21.0 | 66.3 ± 20.0 | 37.8 ± 15.5 | 38.0 ± 15.1 |
| **PPO, trained clean** | **100.0 ± 0.0** | **99.6 ± 0.5** | **16.3 ± 0.4** | **17.3 ± 0.3** |
| PPO, trained with disturbance | 98.7 ± 2.3 | 97.1 ± 3.8 | 17.0 ± 0.8 | 17.7 ± 1.0 |

- Success rises from 19.7% / 23.7% at 100k steps (0×, clean/disturbance-trained PPO) to 81.7% / 91.7% at 200k, and reaches 100.0% / 98.7% at 400k. Training to 800k keeps success within 95%–100%, so 400k is already on the plateau.
- Against CEM at 1.0×, PPO gains 21.3 percentage points, roughly halves the mean error, and cuts the across-seed standard deviation from 18.2% to 0.5%.

### 3.2 Disturbance sweep: the closed-loop policy stays robust from 0× to 2.0×

| Method | 0× | 0.5× | 1.0× | 1.5× | 2.0× |
|---|---:|---:|---:|---:|---:|
| Clean-trained CEM | 80.7 ± 19.5 | 80.9 ± 18.8 | 78.3 ± 18.2 | 75.9 ± 16.8 | 70.9 ± 15.1 |
| Disturbance-trained CEM | 66.0 ± 21.0 | 67.0 ± 19.9 | 66.3 ± 20.0 | 65.8 ± 19.5 | 65.9 ± 19.0 |
| **Clean-trained PPO** | **100.0 ± 0.0** | 99.8 ± 0.4 | 99.6 ± 0.5 | 98.2 ± 0.8 | 95.2 ± 2.1 |
| Disturbance-trained PPO | 98.7 ± 2.3 | 98.3 ± 2.6 | 97.1 ± 3.8 | 96.7 ± 3.5 | 94.4 ± 2.7 |

**Disturbance training brings no gain.** At every multiplier and for each of the four single-source conditions, the disturbance-trained PPO is no better than the clean-trained one (−0.8 to −2.4 percentage points, within seed noise). The reason is that the observation already contains the true TCP position and the tracking error, so the closed loop itself compensates for zero-offset and link-length errors; the visual bias at 2.0× peaks at 15.4 mm, still below the 25 mm tolerance. This negative result is reported as-is and is the basis of the paper's "branch two" conclusion.

### 3.3 Steady holding: terminal rebound of vanilla PPO and the DSC-PPO improvement

| Method | Scale | 0.4 s steady-hold success / % | Post-arrival rebound / % | Limit saturation / % | Terminal error / mm |
|---|---:|---:|---:|---:|---:|
| Vanilla clean-trained PPO | 0× | 27.7 ± 4.0 | 100.0 | 33.3 | 51.2 ± 16.1 |
| Vanilla clean-trained PPO | 1.0× | 24.9 ± 4.5 | 99.4 | 33.3 | 52.7 ± 17.0 |
| Vanilla clean-trained PPO | 2.0× | 21.4 ± 5.7 | 94.1 | 34.0 | 55.0 ± 18.4 |
| Vanilla disturbance-trained PPO | 0× | 22.7 ± 7.2 | 98.7 | 83.0 | 47.2 ± 4.2 |
| Vanilla disturbance-trained PPO | 1.0× | 24.4 ± 12.3 | 97.0 | 80.4 | 47.2 ± 5.8 |
| Vanilla disturbance-trained PPO | 2.0× | 24.8 ± 13.8 | 93.7 | 80.1 | 47.8 ± 7.0 |
| **DSC-PPO (ours)** | 0× | **100.0 ± 0.0** | 0.0 | **0.0** | **7.7 ± 0.4** |
| **DSC-PPO (ours)** | 1.0× | **100.0 ± 0.0** | 1.1 | **0.0** | **9.6 ± 0.2** |
| **DSC-PPO (ours)** | 2.0× | **99.2 ± 0.8** | 9.3 | **0.0** | **13.3 ± 0.2** |

When the criterion changes from "single-step first arrival" to "10 consecutive steps within 25 mm", vanilla PPO drops from 95%–100% to 21%–28% success, with a rebound rate of 94%–100%. DSC-PPO raises steady-hold success to 99.2%–100%, reduces the terminal error to 7.7–13.3 mm (a 4–6× reduction) and drives joint-limit saturation to 0.

### 3.4 Real robot: the bottleneck of the open-loop pipeline is calibration and workspace edges

Of the 39 valid trials (G01–G40; the right-region no-disturbance row G26 is entirely missing and was not imputed), 23 succeeded, for an overall success rate of **59.0%**: 13/19 (68.4%) without disturbance and 10/20 (50.0%) with disturbance (Fisher exact test, p=0.333, not significant). Successful trials deviate 0.5–3.0 cm while failures deviate 3.5–16.0 cm, a clean separation at the gripper's effective capture opening (Mann–Whitney U, p=1.6×10⁻⁷). Of the 16 failures, 14 (87.5%) come from accumulated hand-eye/depth/plane-scale calibration error and 2 (G08, G10, edge region) from IK jumping to another joint configuration.

## 4. Repository layout

```
DSC-PPO/
├── README.md                       English (this file)
├── README.zh-CN.md                 Chinese
├── LICENSE                         MIT (original author code)
├── CITATION.cff                    GitHub citation metadata
├── .gitignore
├── docs/
│   ├── DSC-PPO-paper.pdf           Earlier simulation-focused report (9 pp.)
│   ├── MANUSCRIPT_CODE_MAP.md      Map from the expanded manuscript to repo evidence
│   ├── CODE_MAP.md / .zh-CN.md     File-by-file map: entry points, inputs/outputs, dependencies
│   ├── RELATED_WORK.md / .zh-CN.md Literature review and positioning
│   ├── REPRODUCTION.md / .zh-CN.md Setup, commands, outputs, troubleshooting
│   └── DSC_PPO_IMPLEMENTATION.md / .zh-CN.md  DSC-PPO specification (expanded Eq. (6); earlier report Eq. 2.5)
├── sim_mujoco/                     Simulation project (run every experiment from here)
│   ├── README.md / README.zh-CN.md  Module notes (legacy notes in the Chinese file)
│   ├── run_all.sh                  One-shot reproduction: audit → train → evaluate → statistics → figures
│   ├── requirements.txt            Pinned dependencies (mujoco/SB3/torch/...)
│   ├── fair_ppo_cem_experiment.md / .zh-CN.md  CEM budget alignment notes (legacy flow, archived)
│   ├── data/target_splits/         Train 200 / validation 60 / test 100 targets
│   ├── experiments/                Environment, training, baselines, evaluation, statistics, plotting (41 files)
│   └── sim_mujoco/                 MuJoCo assets and URDF/MJCF tooling
│       ├── assets/jetarm_real/     MJCF, URDF sources, STL meshes
│       ├── assets/jetarm_minimal.xml
│       ├── compile_urdf_to_mjcf.py
│       ├── build_compiled_scene.py
│       ├── pulse_to_mujoco.py      Servo pulse ↔ joint angle mapping
│       ├── verify_mujoco.py
│       ├── validate_jetarm_real.py
│       ├── view_jetarm_real.py
│       ├── inspect_base_height.py
│       └── tests/test_grasp.py
├── ros2_reference/                 ROS 2 real-robot reference code (curated)
│   ├── kinematics/                 Modified-DH transform, IK node, client examples
│   ├── app_code/                   Calibration, grasp, pick-and-place
│   ├── app_config/                 calibration/transform/config/positions YAML
│   ├── servo_controller/           6-channel servo parameters
│   ├── peripherals/                Camera intrinsics and resolution
│   └── urdf/                       JetArm 6DOF URDF/xacro and MoveIt config
├── hardware/
│   └── servo_characterization/     Five-axis one-shot servo study (data + scripts + reports)
│       ├── README.md               Entry point and headline findings
│       ├── data/                   Immutable raw records, ordered by purpose
│       ├── scripts/                Robot-side controllers/experiments; archive/ is historical
│       ├── reports/                Analysis reports and legacy snapshots
│       └── analysis/               Offline arithmetic verification (no robot required)
└── real_robot_data/
    ├── real_robot_40_trials.csv    Raw trials (G01–G40)
    └── real_robot_analysis_notes.md / .zh-CN.md  Data completeness and failure analysis
```

> The full ROS 2 workspace (about 615 MB, including the Hiwonder SDK, speech/LLM examples and build artefacts) is not vendored; only the project-relevant `ros2_reference/` is kept. The simulator is fully decoupled from ROS 2 and `sim_mujoco/` runs on its own.

## 5. Code structure

### 5.1 Layers

| Layer | Files | Responsibility |
|---|---|---|
| **Assets/geometry** | `sim_mujoco/sim_mujoco/` (`assets/`, `compile_urdf_to_mjcf.py`, `build_compiled_scene.py`, `pulse_to_mujoco.py`) | Compile the real URDF into MJCF, add actuators/damping/contact parameters, maintain the pulse–angle mapping |
| **Environment** | `experiments/pure_mujoco_env.py`, `experiments/common.py` | Gymnasium environment, four disturbance injectors, target splits, metric summary, environment factory |
| **Training** | `experiments/ppo_training.py`, `train_ppo_no_disturbance.py`, `train_ppo_with_disturbance.py`, `train_dsc_ppo.py` | SB3 PPO and DSC-PPO curriculum training, periodic validation, best-checkpoint selection, training logs |
| **Baselines** | `experiments/train_cem_reaching.py`, `train_numeric_optimization.py`, `cem_direct.py`, `train_sac.py` | Same-task CEM, random search; archived grasp-and-lift CEM and SAC |
| **Evaluation** | `experiments/validation.py`, `evaluation_tasks.py`, `evaluate_robustness_suite.py`, `evaluate_steady_hold.py`, `suite_reports.py` | Common rollouts, model registry, experiments A–E, 80-step steady-hold eval, per-episode aggregation into tables |
| **Audit/tests** | `experiments/test_core.py`, `audit_environment.py`, `audit_reachability.py`, `audit_report.py`, `audit_runtime.py`, `kinematic_reach.py` | 19 regression tests; environment/reachability/runtime audits |
| **Real robot** | `experiments/analyze_real_robot_trials.py`, `ros2_reference/`, `real_robot_data/` | Statistics over 39 trials, hypothesis tests, ROS 2 IK/calibration reference |
| **Report/figures** | `experiments/report_tables*.py`, `build_report.py`, `verify_report.py`, `plot_*.py`, `draw_*.py`, `diagram_kit.py`, `plot_style.py` | CSV → Markdown tables, 300 DPI figures, report assembly and independent verification |

### 5.2 Data flow

```mermaid
flowchart LR
    subgraph DATA[Data and models]
        T[data/target_splits<br/>train 200 / val 60 / test 100]
        M[sim_mujoco/assets<br/>JetArm MJCF]
    end
    subgraph TRAIN[Training]
        P[PPO variants<br/>ppo_training.py]
        C[Same-task CEM<br/>train_cem_reaching.py]
        N[Random search<br/>train_numeric_optimization.py]
    end
    subgraph EVAL[Evaluation]
        S[Robustness suite A-E<br/>evaluate_robustness_suite.py]
        R[Real trials F<br/>analyze_real_robot_trials.py]
    end
    subgraph REPORT[Report and figures]
        A[suite_reports.py<br/>aggregate CSV]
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

### 5.3 Core modules

| File | Description |
|---|---|
| `experiments/pure_mujoco_env.py` | Environment core. `JetArmPureMujocoReachEnv` implements the 21-D observation, 6-D incremental action, four disturbances, failure classification and diagnostics; `DisturbanceConfig` describes disturbances as "global scale × four switches"; `CONDITIONS` defines the named clean / visual / joint_zero_offset / link_length_error / exec_noise / composite conditions |
| `experiments/common.py` | Global constants (seeds, workspace, success threshold, 400k budget, 1.0× magnitudes), target sampling and I/O, `make_fixed_env()` factory, `summarize_errors()` metrics, `target_region()` four-region rule |
| `experiments/ppo_training.py` | `train_ppo()`: `DummyVecEnv`, PPO hyper-parameters, validation callback, best checkpoints (primary + alternate condition), 50k snapshots, per-episode logs |
| `experiments/train_ppo_*.py` | Two thin entry points that only choose the training disturbance and the model-selection condition: the clean variant selects on clean, the disturbance variant selects on 1.0× composite |
| `experiments/validation.py` | Fixed-seed rollouts; `selection_key()` implements "success rate first, mean error as tie-break" |
| `experiments/train_cem_reaching.py` | Same-task CEM: a 132-parameter linear policy, population 25 / elites 5, trained under the same high-level environment-step budget as PPO |
| `experiments/train_numeric_optimization.py` | Open-loop random search over one fixed joint configuration |
| `experiments/evaluate_robustness_suite.py` | Entry point of experiments A–E; loads every checkpoint and runs the 0×–2.0× sweep, single-source ablation, failure taxonomy, regions, budget snapshots and paired comparisons on the test set |
| `experiments/evaluation_tasks.py` | Model registry and single-job runner; guarantees that different policies face identical disturbances for the same `(eval seed, target)` |
| `experiments/suite_reports.py` | Per-episode results → per-seed mean/s.d. tables, failure table, region table, paired table, budget table |
| `experiments/analyze_real_robot_trials.py` | Parses `real_robot_40_trials.csv`, writes grouped statistics, failure modes and a Markdown summary; G26 stays missing, no imputation |
| `experiments/test_core.py` | 19 regression tests: CEM update rule, disturbance semantics, bit-for-bit compatibility with the legacy environment, failure classification, statistics, real-trial parsing, and DSC-PPO reward/hold/curriculum behaviour |

## 6. Environment interface and training configuration

### 6.1 Observation / action / reward

```python
obs = [observed_target(3), tcp(3), qpos(6), cmd(6), err(3)]   # 21-D float32
action = a_t in [-1, 1]^6                                     # normalized joint increment
u_{t+1} = clip(u_t + 0.08 * a_t + eps_t, u_min, u_max)         # actuator position command
r_t = -10 * d_t - 0.01 * ||a_t||_2 + 5 * 1[d_t <= 25 mm]
```

- `d_t` is the Euclidean distance from the TCP to the **true** target; visual disturbances only affect `observed_target` and `err`, never the evaluation.
- Each control period advances 20 physics steps; `max_steps=80`.
- Success terminates the episode (single-step first-arrival criterion, paper Eq. 2.3).
- Diagnostics (`info`): `final_error_mm`, `min_error_mm`, `hit_joint_limit`, `limit_joints`, `limit_streak`, `target_region`, `failure_category`, and the realized disturbance of the episode (`visual_bias_mm`, `joint_zero_offset_deg`, `link_length_error_mm`).

### 6.2 Disturbance interface

```python
from common import make_fixed_env

env = make_fixed_env(
    target_file="data/target_splits/test_targets_100.csv",
    seed=0,
    disturbance_scale=1.0,          # 0x-2.0x; omit to use absolute magnitudes (legacy compatibility)
    use_visual_noise=True,
    use_joint_zero_offset=True,
    use_link_length_error=True,
    use_exec_noise=True,
)
```

For episode `i` under evaluation seed `s`, disturbances are drawn from `default_rng(s + i)`, independent of the policy, so all policies can be compared pairwise.

### 6.3 PPO hyper-parameters (`ppo_training.py`)

| Parameter | Value |
|---|---|
| Policy network | `MlpPolicy`, 64×64, Tanh, 11,597 parameters |
| `n_steps` / `batch_size` / `n_epochs` | 256 / 256 / 8 |
| `gamma` / `gae_lambda` / `clip_range` | 0.95 / 0.95 / 0.2 |
| Learning rate / entropy coefficient | 3×10⁻⁴ / 0 |
| Total steps | 400,000 |
| Validation | Every 2,500 steps, 60 validation targets × {clean, 1.0× composite} |
| Checkpoints | Snapshot every 50,000 steps + best validation (primary and alternate condition) |

## 7. Quick start

### Prerequisites

- Python 3.10+ (the paper's results were produced on Linux x86_64, CPU only; the training scripts record the Python/MuJoCo/SB3/torch versions in `run_config.json`)
- No GPU; 8+ cores recommended (`run_all.sh` takes about 1 hour on 12 cores)
- Optional: a CJK font for the Chinese system diagrams (the scripts look for Noto Sans CJK, SimHei, Microsoft YaHei, etc.)

```bash
git clone https://github.com/139167/DSC-PPO.git
cd DSC-PPO
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r sim_mujoco/requirements.txt
```

### Five-minute smoke test

```bash
cd sim_mujoco
python experiments/test_core.py          # 19 regression tests
python experiments/audit_environment.py  # environment / reachability / compatibility audit
```

With `sim_mujoco/requirements.txt` installed, the repository-level `bash verify.sh`
also runs the offline hardware-number checks (no robot connection is attempted).

### Training and evaluation

```bash
cd sim_mujoco

# 1) Train one clean PPO run (~10-20 min for 400k steps on one core)
python experiments/train_ppo_no_disturbance.py --seed 20260817

# 1b) Train DSC-PPO steady-hold two-stage curriculum variant (~10-20 min for 400k steps)
python experiments/train_dsc_ppo.py --seed 20260817

# 2) Same-task CEM baseline
python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817

# 3) Full robustness suite on the 100-target test set + 80-step steady-hold evaluation
python experiments/evaluate_robustness_suite.py --workers 8
python experiments/evaluate_steady_hold.py
```

Result tables are written to `sim_mujoco/results/` and figures to `sim_mujoco/figures/`.

> `run_all.sh` trains both PPO variants for 3 seeds, both CEM variants and the random-search baseline, then runs the evaluation, real-robot statistics and plotting. It takes about **1 hour** on 12 CPU cores and asks before overwriting `results/`.

## 8. Reproducing the experiments

| Experiment | Command | Main outputs |
|---|---|---|
| Regression tests | `python experiments/test_core.py` | 19 tests passing |
| Environment audit | `python experiments/audit_environment.py` | `results/environment_audit.{json,md}`, reachability CSV |
| PPO (2 variants × 3 seeds) | `python experiments/train_ppo_no_disturbance.py --seeds 20260817 20260818 20260819` (same for `..._with_disturbance.py`) | `results/ppo_<variant>/seed_<seed>/`: `best_model.zip`, `final_model.zip`, `val_log.csv`, `train_episodes.csv`, `run_config.json`, 50k snapshots |
| DSC-PPO (3 seeds) | `python experiments/train_dsc_ppo.py --seeds 20260817 20260818 20260819` | `results/dsc_ppo/seed_<seed>/`: `best_model.zip`, `final_model.zip`, `val_log.csv`, `train_episodes.csv`, `run_config.json` |
| Same-task CEM | `python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817` | `results/cem_reaching_<variant>/seed_<seed>/` |
| Random search | `python experiments/train_numeric_optimization.py` | `results/numeric_optimization_config.json`, `numeric_optimization_search.csv` |
| Steady-hold evaluation (80 steps) | `python experiments/evaluate_steady_hold.py` | `steady_hold_per_episode.csv`, `steady_hold_summary.csv`, `steady_hold_target36_traj.csv` |
| Robustness suite A–E | `python experiments/evaluate_robustness_suite.py --workers 12` | `suite_per_episode.csv`, `main_baseline_comparison.csv`, `robustness_curve_summary.csv`, `single_vs_composite_ablation.csv`, `failure_breakdown.csv`, `region_success.csv`, `paired_comparison.csv`, `checkpoint_sensitivity.csv`, `training_budget_snapshots.csv`, `training_convergence.csv` |
| Real-robot statistics F | `python experiments/analyze_real_robot_trials.py` | `real_robot_summary.{csv,md,json}`, `real_robot_trials.csv`, `real_robot_failure_modes.csv` |
| Figures | `python experiments/plot_revised_figures.py` | `figures/` at 300 DPI |
| Report | `python experiments/build_report.py` | `docs/REVISED_PAPER_REPORT.md`, `docs/tables/*.md`, `docs/paper_numbers.json` |
| Independent verification | `python experiments/verify_report.py` | Recomputes from raw data and compares cell by cell |

Experiments A–E are: **A** main comparison (all methods at 0×/1.0×), **B** disturbance-scale sweep, **C** single-source vs composite ablation, **D** failure taxonomy and workspace regions, **E** training-budget snapshots (100k–400k); **F** is the real-robot records.

Environment setup, runtimes, output schemas and troubleshooting are in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## 9. Code-paper mapping

| Paper content | Code | Status |
|---|---|---|
| Simulation environment (Eq. 2.1–2.3) | `experiments/pure_mujoco_env.py`, `common.py` | ✅ Complete |
| Four-source disturbance model (Table 2.1) | `DisturbanceConfig`, `STANDARD_DISTURBANCE` | ✅ Complete |
| PPO training and model selection (Table 2.2) | `ppo_training.py` + two entry points | ✅ Complete |
| Same-task CEM, random search (Table 2.2) | `train_cem_reaching.py`, `train_numeric_optimization.py` | ✅ Complete |
| Convergence and budget (Table 3.1, Fig. 3.1) | `training_convergence.csv`, `plot_convergence.py` | ✅ Recomputed by the suite |
| Method comparison (Table 3.2, Fig. 3.2) | `main_baseline_comparison.csv` | ✅ |
| Disturbance sweep and single-source ablation (Table 3.3, Figs. 3.3–3.4) | `robustness_curve_summary.csv`, `single_vs_composite_ablation.csv` | ✅ |
| Failure taxonomy and regions (Table 3.4, Fig. 3.5) | `failure_breakdown.csv`, `region_success.csv` | ✅ |
| 39 real trials (Table 3.6, Fig. 3.7) | `analyze_real_robot_trials.py`, `real_robot_data/` | ✅ |
| **DSC-PPO steady holding (expanded Eq. (6), Table 8, Fig. 9; earlier report Eq. 2.5, Table 3.5, Fig. 3.6)** | `experiments/pure_mujoco_env.py` (`use_dsc_reward=True`, `hold_steps=10`), `experiments/train_dsc_ppo.py`, `experiments/evaluate_steady_hold.py` | ✅ Complete |
| ROS 2 pipeline (Fig. 2.3, Table 2.3) | `ros2_reference/` | ✅ Reference implementation (no aarch64 shared libraries) |

**Scope note**: this repository covers the full MuJoCo simulation pipeline of the paper, including both vanilla PPO variants, the DSC-PPO two-stage curriculum training variant (damping reward inside `0.038 m`, `joint1..joint4` soft margins, exit-rebound penalty, and 10-step steady-hold criterion), and the 80-step steady-hold evaluation (`evaluate_steady_hold.py`). Implementation details and symbol mappings are documented in [docs/DSC_PPO_IMPLEMENTATION.md](docs/DSC_PPO_IMPLEMENTATION.md).

## 10. Real-robot part

The real robot keeps the open-loop "RGB-D detection → hand-eye transform → Modified-DH inverse kinematics → quintic-interpolated servo control" pipeline; **PPO is not executed on the arm**. `ros2_reference/` provides the reference implementation:

- `kinematics/transform.py`: Modified-DH parameters, real link lengths, joint limits, pulse↔angle mapping.
- `kinematics/search_kinematics_solutions_node.py`: IK selection node with multi-solution filtering and a quintic-polynomial smoothing service.
- `app_config/calibration.yaml`, `transform.yaml`: depth/pixel/kinematic offsets and hand-eye extrinsics.
- `servo_controller/servo_controller.yaml`: 6 servo IDs, pulse limits and neutral positions.
- `urdf/`: JetArm 6DOF URDF/xacro and MoveIt `joint_limits.yaml`/`kinematics.yaml`.

Key hardware and calibration parameters: JetArm 5-DOF + two-finger gripper, HTD-35H/HTS-35H/HX-12H/HTS-21H bus servos, Jetson Orin Nano (Ubuntu 22.04 + ROS 2 Humble), Orbbec Gemini Plus (640×480; fx=521.889, fy=525.090, cx=339.687, cy=240.343). The Modified-DH shoulder-to-tip length is 0.4253 m, 21.9 mm longer than the simulated URDF.

Data-integrity rules are in [real_robot_data/real_robot_analysis_notes.md](real_robot_data/real_robot_analysis_notes.md): G26 must be reported as missing and never imputed; the embedded images of G08/G10 are unavailable and no images or logs are fabricated.

## 11. Related work

This section places the work in the existing literature; a longer review and point-by-point comparison are in [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

| Direction | Representative work | Core idea | Relation to this work |
|---|---|---|---|
| Policy gradient | TRPO [2], PPO [1] | Trust-region / clipped importance-ratio updates | Baseline optimizer; DSC-PPO still uses the PPO clipped objective |
| Max-entropy / twin critics | SAC [3], TD3 [4] | Off-policy, stabilized Q-learning | Early comparison (`train_sac.py`); the paper focuses on PPO |
| End-to-end visual grasping | Levine et al. [9], QT-Opt [10] | Large-scale visual-motor data | This work uses low-dimensional state reaching; the real robot keeps the vision-IK pipeline |
| Gradient-free search | CEM [13], PETS [14], ES [20] | Sample → elite → distribution update | Same-task CEM baseline (132-parameter linear policy) |
| Domain randomization / sim-to-real | Tobin [5], Peng [6], Muratore review [19] | Randomize dynamics and observations during training | Four disturbances + 0×–2.0× sweep are structured randomization |
| Prior + residual RL | Johannink [7], Silver [8], Kwon [9] | u = u_base + Δu, learn the correction | Follow-up route for real-robot transfer |
| Safety constraints | CBF-QP [17] | Constrained optimization guarantees a safe set | DSC-PPO approximates this with a soft-limit penalty, not a strict CBF |
| Legged-robot robustness | Hwangbo [16], RMA [15] | Actuator networks, online adaptation, disturbance training | Methodological reference for disturbance training |
| Simulation toolchain | MuJoCo [11], Isaac Gym [18], SB3 [12] | Physics simulation and RL implementations | MuJoCo 3.3.7 + SB3 2.6.0, CPU only |

**What is different here**

1. **Evaluation criterion**: moving from "single-step first arrival" to "0.4 s continuous holding" makes terminal overshoot, rebound and joint-limit saturation explicit — failure modes usually hidden by success rate in grasping RL.
2. **Reward shaping instead of a new network**: terminal damping, an anti-rebound penalty and soft-limit margins raise steady-hold success from 21%–28% to 99.2%–100% without changing the network or adding demonstrations.
3. **Same-task, same-budget CEM comparison**: a cross-task "PPO is 25× better" claim is invalid; after matching the task, the gap is 21.3 percentage points.
4. **Honest negative result**: with real-time end-effector feedback, disturbance training does not beat clean training, with a mechanistic explanation (visual bias below the tolerance).
5. **Low-cost hardware and real records**: 5-DOF desktop arm, 39 real trials, success/failure separated exactly at 3.0/3.5 cm, with the bottleneck traced to calibration and workspace edges.

Main references (full list in [docs/RELATED_WORK.md](docs/RELATED_WORK.md#references)):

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

## 12. Limitations and future work

The paper lists four limitations, which also apply to this repository:

1. The simulated URDF and the real Modified-DH model differ by 21.9 mm from shoulder to tip; no cross-model policy transfer has been attempted.
2. Simulation reads the true TCP from MuJoCo; on the real robot, using only biased encoder forward kinematics would weaken closed-loop compensation.
3. The simulation covers end-effector reaching and steady holding only — no gripper contact, object grasping or friction variation; 3 seeds have limited power for small differences.
4. The 39 real trials are a small sample, and the "disturbance" was a manual table shake without quantitative acceleration calibration.

Future work: real-robot closed-loop transfer with kinematic alignment and residual RL (`u = u_base + Δu`), contact-rich grasping, more seeds and trials, and turning the IK-jump checks in `ros2_reference` into automated regression tests.

## 13. Citation, license and acknowledgements

### Citation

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

Citation metadata is also provided in [CITATION.cff](CITATION.cff).

### License

- Original author code is released under the **MIT License**, see [LICENSE](LICENSE).
- URDF/xacro files, STL meshes and servo/camera configuration under `ros2_reference/` come from the Hiwonder JetArm SDK and the original robot workspace. Their copyright belongs to the original vendor/author and they follow their original terms; contact the maintainer if anything must be removed.
- The paper PDF is provided for academic reference only.

### Acknowledgements

Thanks to the advisor for guidance on topic selection, kinematics and RL ideas, and paper structure; thanks to the Shanghai Science Seed International Exchange Program for support. During manuscript preparation, generative AI tools were used strictly for English grammar polishing and proofreading; all study design, experiments, code, and reported metrics were independently verified by the author.
