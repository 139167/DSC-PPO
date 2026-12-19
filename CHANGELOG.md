# Changelog

## 1.1.1 — 2026-12-19

### Fixed

- Removed the unverified “howpublished” venue from both README BibTeX entries.
  The project has not been selected or published; no journal, conference or
  program venue is asserted by the citation metadata.

## 1.1.0 — 2026-12-19

### Added

- **Simulation:** DSC-PPO two-stage steady-hold training (`train_dsc_ppo.py`) and
  full 80-step steady-hold evaluation (`evaluate_steady_hold.py`), with regression
  tests for the reward, hold counter and curriculum.
- **Hardware:** the five-axis one-shot bus-servo characterization package under
  `hardware/servo_characterization/`: immutable measurements, robot-side scripts,
  analysis reports and the original SHA-256 data manifest.
- **Verification:** `verify.sh` and `hardware/servo_characterization/analysis/verify_hardware_numbers.py`
  for offline numerical checks; `docs/MANUSCRIPT_CODE_MAP.md` and its Chinese
  mirror map the expanded manuscript to repository evidence.

### Changed

- Updated the simulation snapshot, tests and documentation to include the
  DSC-PPO recipe evaluated in the expanded study.
- Added hardware links to both top-level README files and the citation metadata.
- Replaced machine-specific paths in target-split metadata with repository-relative
  paths and corrected stale test counts in the README files.
- Kept the original 9-page technical report for provenance; the top-level README
  now explains that its numbering predates the expanded manuscript.

### Notes

- Generated simulation results, figures and checkpoints remain untracked and
  must be regenerated with `sim_mujoco/run_all.sh`.
- Hardware raw files in `data/` were not edited; `data/DATA_MANIFEST.csv`
  continues to validate them.
