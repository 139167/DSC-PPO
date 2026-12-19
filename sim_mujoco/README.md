# sim_mujoco

[**English**](README.md) | [简体中文](README.zh-CN.md)

JetArm reaching experiments on MuJoCo: environment, training, baselines, robustness evaluation, real-robot statistics and plotting. This directory contains every simulation script and the full pipeline of the paper. Repository navigation is in [`../README.md`](../README.md), the file-by-file map in [`../docs/CODE_MAP.md`](../docs/CODE_MAP.md), and the reproduction guide in [`../docs/REPRODUCTION.md`](../docs/REPRODUCTION.md). The report generator expects prose sources in `../docs/src/` (not included in this release and skipped when absent).

## One-shot reproduction

```bash
pip install -r requirements.txt          # pinned versions, CPU is enough
bash run_all.sh                          # audit -> training -> evaluation -> real trials -> figures -> report -> verification (~1 h on 12 cores)
python experiments/verify_report.py      # verification only: does the report match results/?
```

`run_all.sh` overwrites `results/` and `figures/` and asks for confirmation when results already exist. Individual steps can also be run separately (always from this directory):

| Step | Command | Output |
|---|---|---|
| Regression tests | `python experiments/test_core.py` | 19 tests (CEM update rule, disturbance semantics, bit-for-bit legacy compatibility, DSC-PPO reward/hold/curriculum, failure classification, statistics conventions, real-trial parsing) |
| Audit | `python experiments/audit_environment.py` | `results/environment_audit.json`, `.md`, `environment_audit_reachability.csv` |
| PPO training | `python experiments/train_ppo_no_disturbance.py --seed 20260817` (`..._with_disturbance.py` likewise; seeds 20260817 / 20260818 / 20260819) | `results/ppo_<variant>/seed_<seed>/`: `best_model.zip`, `final_model.zip`, a snapshot every 50k steps, `val_log.csv`, `train_episodes.csv`, `run_config.json` |
| DSC-PPO training | `python experiments/train_dsc_ppo.py --seed 20260817` (seeds 20260817 / 20260818 / 20260819) | `results/dsc_ppo/seed_<seed>/`: `best_model.zip`, `final_model.zip`, `val_log.csv`, `train_episodes.csv`, `run_config.json` |
| Same-task CEM | `python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817` | `results/cem_reaching_<variant>/seed_<seed>/`: `cem_policy.json`, `training_log.csv`, `run_config.json` |
| Random search | `python experiments/train_numeric_optimization.py` | `results/numeric_optimization_config.json`, `numeric_optimization_search.csv` |
| Evaluation suite (A–E) | `python experiments/evaluate_robustness_suite.py --workers 12` (`--reuse` rebuilds tables only) | `results/main_baseline_comparison.csv`, `robustness_curve_summary.csv`, `single_vs_composite_ablation.csv`, `failure_breakdown.csv`, `region_success.csv`, `paired_comparison.csv`, `checkpoint_sensitivity.csv`, `cem_configuration_sensitivity.csv`, `training_budget_snapshots.csv`, `training_convergence.csv`, `suite_per_episode.csv` |
| Steady-hold evaluation (80 steps) | `python experiments/evaluate_steady_hold.py` | `results/steady_hold_per_episode.csv`, `steady_hold_summary.csv`, `steady_hold_target36_traj.csv` |
| Real trials (F) | `python experiments/analyze_real_robot_trials.py` | `results/real_robot_summary.csv`, `.md`, `.json`, `real_robot_trials.csv`, `real_robot_failure_modes.csv` |
| Figures | `python experiments/plot_revised_figures.py` (`--only convergence robustness diagrams`) | `figures/` at 300 DPI; the diagrams contain Chinese and need a CJK font |
| Report | `python experiments/build_report.py` | `../docs/REVISED_PAPER_REPORT.md`, `../docs/tables/*.md`, `../docs/paper_numbers.json` |
| Verification | `python experiments/verify_report.py` | Recomputes key numbers from raw data and compares cell by cell |

Supplementary experiments are not re-run by `run_all.sh`: `extended_budget_check.py` (800k-step extension), `results/cem_configurations/` (alternative CEM configurations), and `results/legacy_pipeline_rerun/` (re-run of the original scripts). Their generated results are not shipped in this git checkout; rerun them locally.

## How the report is generated

The report prose lives in `../docs/src/*.md` and contains no hand-typed numbers: tables use `{{table:name}}`, numbers use `{{n:name}}`, and unchanged passages from the original report use `{{keep:section}}`. `build_report.py` fills them from `results/` at build time. To change the report, edit `docs/src/`, then re-run `build_report.py` and `verify_report.py`; do not edit `REVISED_PAPER_REPORT.md` directly.

## Environment interface (`experiments/pure_mujoco_env.py`)

```python
from common import make_fixed_env

# composite disturbance at scale s (0 = clean); the four sources can be switched off individually
env = make_fixed_env(target_file=..., seed=0, disturbance_scale=1.0,
                     use_visual_noise=True, use_joint_zero_offset=True,
                     use_link_length_error=True, use_exec_noise=True)
```

Magnitudes at 1.0×: visual XY ±5 mm / Z ±3 mm; joint zero offset ±1.5°; link-length error ±2 mm; control noise 0.01 rad; initial pose noise 0.03 rad. For episode `i` under evaluation seed `s`, the disturbance is drawn from `default_rng(s + i)`, independent of the policy. Without `disturbance_scale` the environment is bit-for-bit identical to the handoff version (magnitudes are used as passed).

Every episode's `info` contains `final_error_mm`, `min_error_mm`, `hit_joint_limit`, `limit_joints`, `target_region`, `failure_category`, and the realized disturbance of that episode.

---

## Legacy notes

The original Chinese handoff notes of the old pipeline (100k-budget CEM/SAC, directory conventions) are kept verbatim in [`README.zh-CN.md`](README.zh-CN.md) for reference.
