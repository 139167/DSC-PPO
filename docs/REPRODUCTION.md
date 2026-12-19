# REPRODUCTION

[**English**](REPRODUCTION.md) | [简体中文](REPRODUCTION.zh-CN.md)

This guide reproduces the paper's simulation results, real-robot statistics and figures from a clean clone, with expected outputs and troubleshooting.

---

## 0. Versions and runtimes

Environment that produced the paper results (pinned in `sim_mujoco/requirements.txt`):

| Component | Version |
|---|---|
| OS | Linux x86_64 (macOS also works; see troubleshooting) |
| Python | 3.10+ (`run_config.json` records the actual version) |
| MuJoCo | 3.3.7 |
| Gymnasium | 1.1.1 |
| Stable-Baselines3 | 2.6.0 |
| PyTorch | 2.7.1 (CPU) |
| NumPy / pandas | 2.2.6 / 2.2.3 |
| Matplotlib | 3.10.1 |

- No GPU is required.
- `run_all.sh` (6 PPO runs + 6 CEM runs + random search + evaluation + real-robot statistics + figures) takes about **1 hour** on 12 CPU cores.
- A single 400k-step PPO run takes 10–20 minutes on one core, depending on the CPU.

---

## 1. Working directory

Run every command from `sim_mujoco/`:

```bash
cd DSC-PPO/sim_mujoco
```

`common.ROOT` is derived from the parent of `experiments/`, and all default paths resolve against it. **Do not run scripts from inside `experiments/`**, otherwise the model/data paths will not resolve.

---

## 2. Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

To run only the environment and evaluation (no training), installing `mujoco`, `gymnasium`, `numpy`, `pandas` and `scipy` is enough; `torch` and `stable-baselines3` are needed for training and for loading PPO models.

Verify:

```bash
python -c "import mujoco, gymnasium, stable_baselines3; print(mujoco.__version__, stable_baselines3.__version__)"
```

---

## 3. Target data

`data/target_splits/` already contains the splits used in the paper (seed 20260817):

| File | Count | Use |
|---|---:|---|
| `train_targets.csv` | 200 | PPO / CEM training |
| `val_targets.csv` | 60 | Checkpoint selection |
| `test_targets_100.csv` | 100 | Final evaluation (never read during training or selection) |
| `split_config.json` | — | Sampling ranges and usage declaration |

To regenerate (overwrites existing files):

```bash
python experiments/split_targets.py --seed 20260817
```

> The test split is distributed over the workspace as: center 25, left 25, right 37, edge 13. The region rule in `common.target_region()` is: `|y|<=0.04 and 0.18<=x<=0.24` → center; `y>0.04` → left; `y<-0.04` → right; otherwise edge.

---

## 4. Smoke test

```bash
python experiments/test_core.py
```

Expected: **19 tests pass**. Coverage:

- CEM elite direction and smoothing update (regressions for two historical bugs)
- Disturbance "global scale × switches" semantics; 0× equals the clean environment
- Step-by-step consistency with the legacy handoff environment (40 episodes × 3,200 steps, observation/reward difference = 0)
- DSC-PPO defaults compatibility, hold-streak exit penalty, terminal damping, soft-limit margin, curriculum transition, and 80-step steady-hold eval mode
- Failure classification (limit, overshoot, steady-state bias, convergence timeout, divergence)
- Statistics conventions (mean/s.d./paired difference)
- Real-trial parsing (39 records, G26 missing)

Then run the audit:

```bash
python experiments/audit_environment.py
```

Expected: all 360 targets are reachable within joint limits (minimum margin about 21.7°–23.9°, depending on the disturbance scale), and the upgraded environment matches the legacy environment step by step.

---

## 5. Training

### 5.1 One PPO run

```bash
# clean
python experiments/train_ppo_no_disturbance.py --seed 20260817
# disturbance (1.0x composite)
python experiments/train_ppo_with_disturbance.py --seed 20260817
# DSC-PPO steady-hold two-stage curriculum (0-140k 5-step hold -> 140k-400k 10-step hold)
python experiments/train_dsc_ppo.py --seed 20260817
```

Outputs: `results/ppo_<variant>/seed_<seed>/`

| File | Content |
|---|---|
| `best_model.zip` | Best checkpoint on the primary condition (clean for the clean variant, 1.0× composite for the disturbance variant) |
| `best_model_<condition>.zip` | Best checkpoint under the other condition (for sensitivity analysis) |
| `final_model.zip` | Final model at 400k steps |
| `snapshot_<step>.zip` | Snapshot every 50k steps (budget ablation) |
| `val_log.csv` | Clean/composite validation success and error every 2,500 steps |
| `train_episodes.csv` | Per-episode return, terminal error, success, failure class |
| `run_config.json` | All hyper-parameters, seed, versions, target files |

### 5.2 Three seeds

```bash
python experiments/train_ppo_no_disturbance.py --seeds 20260817 20260818 20260819
python experiments/train_ppo_with_disturbance.py --seeds 20260817 20260818 20260819
python experiments/train_dsc_ppo.py --seeds 20260817 20260818 20260819
```

### 5.3 CEM and random search

```bash
python experiments/train_cem_reaching.py --variant no_disturbance --seed 20260817
python experiments/train_cem_reaching.py --variant with_disturbance --seed 20260817
python experiments/train_numeric_optimization.py
```

The CEM budget is aligned to 400k through "population 25 × iterations × episodes per candidate × 80 steps"; the random search outputs one fixed joint target.

### 5.4 CPU threads

Training scripts default to single-threaded BLAS (`JETARM_TORCH_THREADS=1`) to avoid oversubscription when several runs execute in parallel. To cap the total:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

---

## 6. Evaluation (experiments A–E & steady-hold)

```bash
python experiments/evaluate_robustness_suite.py --workers 12
python experiments/evaluate_steady_hold.py
```

- `--reuse`: reuse the existing `suite_per_episode.csv` and only rebuild summary tables (useful when changing statistics conventions).
- `--workers`: number of parallel processes; set it to the number of physical cores.

Outputs (`results/`):

| File | Content |
|---|---|
| `suite_per_episode.csv` | One row per episode: method, seed, checkpoint, condition, scale, target, success, error, failure class, region, limit flag |
| `main_baseline_comparison.csv` | A: all methods at 0×/1.0× |
| `main_baseline_per_seed.csv` | A: per-seed details |
| `robustness_curve_summary.csv` | B: success/error curve for 0×–2.0× |
| `single_vs_composite_ablation.csv` | C: 6 conditions × 1.0×/1.5× |
| `failure_breakdown.csv` | D: failure-class proportions |
| `region_success.csv` | D: success rate per region |
| `paired_comparison.csv` | Disturbance-trained minus clean-trained, per seed |
| `checkpoint_sensitivity.csv` | Primary / alternate / final checkpoint comparison |
| `cem_configuration_sensitivity.csv` | Alternative CEM configurations (supplementary) |
| `training_budget_snapshots.csv` | E: snapshots at 100k–400k |
| `training_convergence.csv` | E: validation and training curves |
| `training_runs.csv` | Facts of every training run |

Design note: the test split is read only by `evaluate_robustness_suite.py`; for a given `(eval_seed, target)` the disturbance realization does not depend on the policy, so different methods can be compared episode by episode.

---

## 7. Real-robot statistics (experiment F)

```bash
python experiments/analyze_real_robot_trials.py
```

Reads `real_robot_data/real_robot_40_trials.csv` from the repository root and writes:

- `results/real_robot_summary.csv`: 8 groups + two condition totals + overall
- `results/real_robot_summary.md` / `.json`
- `results/real_robot_trials.csv`: long-format per-trial table
- `results/real_robot_failure_modes.csv`: every failed trial with its failure mode

Rules: G26 stays missing (no imputation); no images or logs are fabricated for G08/G10.

---

## 8. Figures

```bash
python experiments/plot_revised_figures.py
# partial: --only convergence robustness diagrams
```

Outputs go to `figures/` at 300 DPI. Data figures use English labels (no CJK font needed); the five architecture/flow diagrams use Chinese and require Noto Sans CJK, SimHei or Microsoft YaHei.

---

## 9. Report generation and independent verification

`build_report.py` reads the prose in `docs/src/*.md`, fills `{{table:name}}`, `{{n:name}}` and `{{keep:section}}` placeholders with numbers from `results/`, and writes `docs/REVISED_PAPER_REPORT.md`, `docs/tables/*.md` and `docs/paper_numbers.json`.

> **This release does not include the `docs/src/` prose sources**, so this step is unavailable in a clean clone; `run_all.sh` skips it automatically. If you have the sources, put them in `docs/src/` and run:

```bash
python experiments/build_report.py
python experiments/verify_report.py     # 24 cell-by-cell checks
```

`verify_report.py` does not reuse the generator: it reads `suite_per_episode.csv` and the real-trial records directly, recomputes success rates, errors and grouped statistics, compares them cell by cell against the report, and checks that chapter figure numbers are consecutive and that training scripts never read the test split.

---

## 10. One-shot reproduction

```bash
bash run_all.sh          # asks before overwriting existing results
bash run_all.sh --yes    # no prompt
```

Steps: audit → 6 PPO runs (2 variants × 3 seeds, parallel) → 6 CEM runs (parallel) → random search → evaluation suite → real-robot statistics → figures → (if `docs/src` exists) report + verification.

---

## 11. Acceptance checklist

| Check | Expected |
|---|---|
| `test_core.py` | 14/14 pass |
| `audit_environment.py` | 360 targets reachable, margin ≥ ~21°; legacy consistency |
| `verify_report.py` (with `docs/src`) | 24/24 pass |
| Clean PPO success at 0× | 100.0% (3 seeds) |
| Disturbance PPO success at 1.0× | 97.1 ± 3.8% |
| CEM at 1.0× | 78.3 ± 18.2% (clean-trained) |
| Real-robot overall success | 59.0% (23/39) |

> Hardware and BLAS differences may change the third decimal place; success rates and trends should match.

---

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `FileNotFoundError: MuJoCo model file does not exist` | Not running from `sim_mujoco/`, or `--model-path` is relative |
| MuJoCo import fails / `libGL` missing (Linux server) | Install `libgl1 libglew-dev libosmesa6`; rendering is not needed for training |
| Viewer does not open on macOS | `mujoco.viewer` needs a graphical session; training/evaluation does not |
| CJK diagram labels show as boxes | Install a CJK font (Noto Sans CJK / PingFang / Microsoft YaHei); scripts search automatically |
| Training is slow | Check for CPU oversubscription from `OMP_NUM_THREADS` > 1 with parallel runs; `run_all.sh` sets 1 |
| `evaluate_robustness_suite` reports missing models | Train first, or use `--reuse` to rebuild tables only |
| Results differ largely from the paper | Check seeds (20260817–19), budget (400k), and whether `common.py` disturbance magnitudes/thresholds were changed |
| `build_report.py` reports missing `docs/src` | Prose sources are not part of this release; skip this step |

---

## 13. Output layout

```
sim_mujoco/
├── results/
│   ├── ppo_no_disturbance/seed_*/…
│   ├── ppo_with_disturbance/seed_*/…
│   ├── cem_reaching_no_disturbance/seed_*/…
│   ├── cem_reaching_with_disturbance/seed_*/…
│   ├── numeric_optimization_config.json
│   ├── suite_per_episode.csv
│   └── … (see section 6)
└── figures/
    ├── fig_*.png
    └── real_robot_region_deviation.png
```

`results/` and `figures/` are generated artefacts and are ignored by `.gitignore`.
