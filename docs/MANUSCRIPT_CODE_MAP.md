# Manuscript–code–evidence map (expanded 19 Dec 2026 manuscript)

[**English**](MANUSCRIPT_CODE_MAP.md) | [简体中文](MANUSCRIPT_CODE_MAP.zh-CN.md)

The bundled `DSC-PPO-paper.pdf` is the earlier 9-page simulation report and uses different equation/table/figure numbers. This page maps the **expanded** manuscript, *A Reinforcement-Learning-Based Disturbance-Resistant Robotic Grasping System*, to this repository.

| Expanded manuscript | Repository evidence | Status / boundary |
|---|---|---|
| §3, Fig. 1–3, Table 3 | `ros2_reference/`, `real_robot_data/`, `hardware/servo_characterization/` | Reference implementation and recorded parameters; the real arm runs the conventional open-loop pipeline, not PPO |
| §4.1, Eq. (1)–(5), Table 4 | `sim_mujoco/experiments/pure_mujoco_env.py`, `common.py`, `ppo_training.py` | Implemented; the simulator exposes privileged true TCP coordinates and does not directly simulate servo hysteresis or table vibration |
| §4.2, Eq. (6), Table 4 | `sim_mujoco/experiments/pure_mujoco_env.py` (`use_dsc_reward`, hold counter, soft margins), `train_dsc_ppo.py` | Implemented composite training recipe. A same-objective vanilla PPO and single-component ablations are not implemented/reported |
| §4.3, Eq. (7)–(9), Table 3 | `ros2_reference/`, `hardware/servo_characterization/scripts/`, `data/` | Measurement scripts and records included; Eq. (9) is a structural summary, not a fitted parametric model |
| §4.4, Eq. (10) | no implementation | Explicitly a proposed feedforward-plus-contextual-bandit interface for future work; it has not been validated on hardware |
| §5.1–5.3, Tables 5–8, Figs. 4–9 | `evaluate_robustness_suite.py`, `evaluate_steady_hold.py`, `suite_reports.py`, `plot_revised_figures.py` | PPO/CEM pipeline implemented. **Open-Loop Nominal IK and Feedback DLS-IK are not implemented in this checkout**, although their rows appear in manuscript Tables 6 and 8. Generated `sim_mujoco/results/`, `figures/` and model checkpoints are ignored by git and are **not shipped**; rerun the pipeline to regenerate them |
| §5.4–5.5, Tables 9–10, Figs. 10–15 | `real_robot_data/`, `sim_mujoco/experiments/analyze_real_robot_trials.py`, `hardware/servo_characterization/` | Raw CSVs and derived summaries included. Run `hardware/servo_characterization/analysis/verify_hardware_numbers.py` for offline arithmetic checks |

## Evidence notes

- **Simulation results:** the release contains code, target splits and the bundled report, but no per-episode simulation CSV, training log or checkpoint. Numerical simulation claims therefore require a rerun; they cannot be recomputed from committed raw artifacts alone.
- **Missing baseline code:** the expanded manuscript's Open-Loop Nominal IK and Feedback DLS-IK rows have no implementation, configuration or raw result in this repository. Their numbers are not reproducible from this release and should be removed or accompanied by code before submission.
- **Real-robot trial data:** the 40 planned rows and the single missing row G26 are preserved. No missing row is imputed. The two high-deviation failures (G08, G10) are separated from ordinary misses by a deviation threshold in `analyze_real_robot_trials.py`; the raw file does not contain synchronous IK diagnostics, so the mechanistic labels are post-hoc interpretations rather than recorded root-cause measurements.
- **Hardware calibration data:** the raw measurements are unchanged. `data/DATA_MANIFEST.csv` records byte counts and SHA-256 digests. The reports under `reports/legacy/` are historical snapshots and may use pre-reorganisation paths; the index and `data/README.md` define the current locations.
- **License:** MIT (see repository root `LICENSE`). Third-party ROS 2/URDF assets retain their upstream provenance notes where provided.

## One-command offline hardware checks

```bash
cd hardware/servo_characterization
python -m pip install -r requirements-analysis.txt
python analysis/verify_hardware_numbers.py
```

No serial port, ROS 2 installation, or robot connection is used by this check.
