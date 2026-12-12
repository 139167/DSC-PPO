"""All data figures of the revision (300 DPI) from the CSV tables in results/.

    python experiments/plot_revised_figures.py            # every figure
    python experiments/plot_revised_figures.py --only robustness diagrams

Convergence (experiment E), main baseline table (A), robustness curves (B), ablation (C),
failure causes and workspace regions (D), the training-budget check, and the redrawn
system / deployment diagrams. The real-robot figure is written by
analyze_real_robot_trials.py. Run evaluate_robustness_suite.py first.
"""

from __future__ import annotations

import argparse

from plot_convergence import convergence_table, plot_cem_val_convergence, plot_ppo_reward_convergence, plot_ppo_val_convergence, plot_target_splits
from plot_robustness import (
    plot_ablation,
    plot_budget_snapshots,
    plot_failure_causes,
    plot_main_baseline,
    plot_region_heatmap,
    plot_robustness_curves,
)
from plot_style import apply_style

GROUPS = {
    "convergence": lambda: (
        plot_ppo_reward_convergence(convergence_table()),
        plot_ppo_val_convergence(convergence_table()),
        plot_cem_val_convergence(convergence_table()),
        plot_target_splits(),
    ),
    "robustness": lambda: (
        plot_main_baseline(),
        plot_robustness_curves(),
        plot_ablation(),
        plot_failure_causes(),
        plot_region_heatmap(),
        plot_budget_snapshots(),
    ),
    "diagrams": lambda: __import__("draw_diagrams").draw_all(),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(GROUPS), default=None, help="figure groups to draw (default: all)")
    return parser.parse_args()


def main():
    args = parse_args()
    apply_style()
    for group in args.only or list(GROUPS):
        GROUPS[group]()
        print(f"wrote {group} figures")
    from plot_style import FIGURES

    print(f"figures directory: {FIGURES}")


if __name__ == "__main__":
    main()
