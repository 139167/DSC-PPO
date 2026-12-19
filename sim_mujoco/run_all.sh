#!/usr/bin/env bash
# Reproduce the whole revision from the handoff package: audit, training, evaluation,
# figures and the report. Roughly one hour on a 12-core CPU; nothing needs a GPU.
#
#     bash sim_mujoco/run_all.sh            # everything (asks before replacing existing results)
#     bash sim_mujoco/run_all.sh --yes      # same, without the question
#
# Every step writes into sim_mujoco/results/ and sim_mujoco/figures/, replacing what is
# there. To try the pipeline on smaller budgets, copy the project first and pass
# --total-timesteps / --budget to the individual training scripts. PYTHON may point at the
# interpreter of a virtual environment that has requirements.txt.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
SEEDS=(20260817 20260818 20260819)
export JETARM_TORCH_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread per training run

step() { printf '\n=== %s ===\n' "$*"; }

cd "$HERE"
if [[ -d results/ppo_no_disturbance && "${1:-}" != "--yes" ]]; then
  echo "results/ already holds trained models; this script replaces them."
  read -r -p "Continue? [y/N] " answer
  [[ "$answer" == "y" || "$answer" == "Y" ]] || { echo "aborted"; exit 1; }
fi

step "0  regression tests and environment audit"
"$PYTHON" experiments/test_core.py 2>&1 | tail -n 3
"$PYTHON" experiments/audit_environment.py | tail -n 6

step "1  PPO + DSC-PPO, three variants x three seeds, 400,000 steps each"
for seed in "${SEEDS[@]}"; do
  "$PYTHON" experiments/train_ppo_no_disturbance.py --seed "$seed" &
  "$PYTHON" experiments/train_ppo_with_disturbance.py --seed "$seed" &
  "$PYTHON" experiments/train_dsc_ppo.py --seed "$seed" &
done
wait

step "2  same-task CEM, two variants x three seeds, 400,000 steps each"
for seed in "${SEEDS[@]}"; do
  "$PYTHON" experiments/train_cem_reaching.py --variant no_disturbance --seed "$seed" &
  "$PYTHON" experiments/train_cem_reaching.py --variant with_disturbance --seed "$seed" &
done
wait

step "3  fixed-configuration random-search baseline"
"$PYTHON" experiments/train_numeric_optimization.py | tail -n 2

step "4  robustness evaluation suite (experiments A-E) + steady-hold evaluation"
"$PYTHON" experiments/evaluate_robustness_suite.py --workers 12 | tail -n 3
"$PYTHON" experiments/evaluate_steady_hold.py | tail -n 12

step "5  real-robot records (experiment F)"
"$PYTHON" experiments/analyze_real_robot_trials.py | tail -n 2

step "6  figures"
"$PYTHON" experiments/plot_revised_figures.py | tail -n 1

step "7  report and independent verification (optional)"
# The report generator needs the prose sources in ../docs/src, which are not part of
# this release; the step is skipped when they are absent. The supplementary runs
# (legacy re-run, 800k-step check, alternative CEM configurations) are quoted by the
# report and are not re-created here.
if [[ -d ../docs/src ]]; then
  "$PYTHON" experiments/build_report.py | tail -n 1
  "$PYTHON" experiments/verify_report.py | tail -n 2
else
  echo "docs/src not found: skipping report assembly and verification"
fi

step "done"
echo "figures: $HERE/figures"
echo "results: $HERE/results"
if [[ -f ../docs/REVISED_PAPER_REPORT.md ]]; then
  echo "report : $HERE/../docs/REVISED_PAPER_REPORT.md"
fi
