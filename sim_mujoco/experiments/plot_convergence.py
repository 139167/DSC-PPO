"""Experiment E figures: training / validation convergence, and the target-split map.

Reads results/training_convergence.csv (written by evaluate_robustness_suite.py) and the
target files; writes figures/ppo_reward_convergence_unified.png,
ppo_val_error_convergence_unified.png, cem_val_convergence.png and dataset_split_workspace.png.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

from common import DEFAULT_TEST_TARGETS, DEFAULT_TRAIN_TARGETS, DEFAULT_VAL_TARGETS
from plot_style import band, clean_axes, save
from suite_reports import RESULTS, training_convergence

TRAIN_BUDGET = 400_000
ORIGINAL_BUDGET = 100_000
SMOOTHING_POINTS = 7  # validation moving average, 7 x 2,500 steps = 17.5k steps
VARIANT_COLOURS = {"no_disturbance": "#2a9d8f", "with_disturbance": "#264653"}


def convergence_table() -> pd.DataFrame:
    path = RESULTS / "training_convergence.csv"
    return pd.read_csv(path) if path.exists() else training_convergence()


def budget_lines(ax, top: float) -> None:
    """Mark the original 100k budget; the x axis is in thousands of steps."""
    original = ORIGINAL_BUDGET / 1000.0
    ax.axvline(original, color="#b23a1e", ls="--", lw=1.0)
    ax.text(original * 1.04, top, "original budget\n100k steps", color="#b23a1e", fontsize=8.5, va="top")


def plot_ppo_reward_convergence(table: pd.DataFrame) -> None:
    frame = table[(table["family"] == "ppo") & (table["metric"] == "train_return")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for variant, part in frame.groupby("variant"):
        part = part.sort_values("step")
        steps = part["step"].to_numpy() / 1000.0
        band(ax, steps, part["mean"], part["std"], VARIANT_COLOURS[variant], label=f"PPO {'w/' if variant == 'with_disturbance' else 'w/o'} dist. (mean $\\pm$ std, 3 seeds)")
    budget_lines(ax, ax.get_ylim()[1])
    ax.set_xlabel("training env steps (thousands)")
    ax.set_ylabel("episode return (training, exploratory actions)")
    ax.set_title("PPO training return, 5,000-step bins", fontsize=10.5)
    ax.set_xlim(0, TRAIN_BUDGET / 1000.0)
    clean_axes(ax)
    ax.legend(loc="lower right")
    save(fig, "ppo_reward_convergence_unified.png")


def plot_ppo_val_convergence(table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    panels = (("val_success_rate", "validation success rate (%)", 100.0), ("val_mean_error_mm", "validation mean final TCP error (mm)", 1.0))
    for ax, (prefix, ylabel, factor) in zip(axes, panels):
        for variant in VARIANT_COLOURS:
            for condition, style in (("clean", "-"), ("composite", "--")):
                part = table[(table["family"] == "ppo") & (table["variant"] == variant) & (table["metric"] == f"{prefix}_{condition}")]
                part = part.sort_values("step").set_index("step")
                if part.empty:
                    continue
                mean = part["mean"].rolling(SMOOTHING_POINTS, center=True, min_periods=1).mean()
                std = part["std"].rolling(SMOOTHING_POINTS, center=True, min_periods=1).mean()
                label = f"PPO {'w/' if variant == 'with_disturbance' else 'w/o'} dist., {condition}"
                band(ax, part.index.to_numpy() / 1000.0, mean.to_numpy() * factor, std.to_numpy() * factor, VARIANT_COLOURS[variant], label=label, ls=style, lw=1.6)
        budget_lines(ax, ax.get_ylim()[1])
        ax.set_xlim(0, TRAIN_BUDGET / 1000.0)
        ax.set_xlabel("training env steps (thousands)")
        ax.set_ylabel(ylabel)
        clean_axes(ax)
    axes[0].set_title("Validation success rate on the 60 validation targets", fontsize=10.5)
    axes[1].set_title("Validation mean final TCP error (17.5k-step moving average)", fontsize=10.5)
    axes[0].set_ylim(-3, 108)
    axes[1].legend(loc="upper right", ncol=1)
    save(fig, "ppo_val_error_convergence_unified.png")


def plot_cem_val_convergence(table: pd.DataFrame) -> None:
    frame = table[table["family"] == "cem"]
    if frame.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    for ax, (prefix, ylabel, factor) in zip(axes, (("val_success_rate", "validation success rate (%)", 100.0), ("val_mean_error_mm", "validation mean final TCP error (mm)", 1.0))):
        for variant in VARIANT_COLOURS:
            for condition, style in (("clean", "-"), ("composite", "--")):
                part = frame[(frame["variant"] == variant) & (frame["metric"] == f"{prefix}_{condition}")].sort_values("step")
                if part.empty:
                    continue
                band(ax, part["step"].to_numpy() / 1000.0, part["mean"].to_numpy() * factor, part["std"].to_numpy() * factor, VARIANT_COLOURS[variant],
                     label=f"CEM {'w/' if variant == 'with_disturbance' else 'w/o'} dist., {condition}", ls=style, lw=1.6)
        ax.set_xlim(0, TRAIN_BUDGET / 1000.0)
        ax.set_xlabel("training env steps (thousands)")
        ax.set_ylabel(ylabel)
        clean_axes(ax)
    axes[0].set_title("Same-task CEM: validation success rate per generation", fontsize=10.5)
    axes[1].set_title("Same-task CEM: validation mean final TCP error", fontsize=10.5)
    axes[0].set_ylim(-3, 108)
    axes[1].legend(loc="upper right")
    save(fig, "cem_val_convergence.png")


def plot_target_splits() -> None:
    train = pd.read_csv(DEFAULT_TRAIN_TARGETS)
    val = pd.read_csv(DEFAULT_VAL_TARGETS)
    test = pd.read_csv(DEFAULT_TEST_TARGETS)
    audit = pd.read_csv(RESULTS / "environment_audit_reachability.csv")
    margins = audit[audit["split"] == "test"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    for frame, label, colour, size in ((train, f"train (n = {len(train)})", "#9aa5b1", 14), (val, f"validation (n = {len(val)})", "#e9c46a", 26), (test, f"test (n = {len(test)})", "#2a9d8f", 26)):
        left.scatter(frame["x_m"], frame["y_m"], s=size, c=colour, label=label, edgecolors="white", linewidths=0.4, alpha=0.9)
    left.add_patch(Rectangle((0.18, -0.04), 0.06, 0.08, fill=False, ec="#264653", lw=1.1, ls="--", zorder=4))
    for y in (-0.04, 0.04):
        left.axhline(y, color="#264653", lw=0.85, ls=":", zorder=2)
    label_box = dict(facecolor="white", alpha=0.78, edgecolor="none", pad=1.2)
    left.text(0.21, 0.0, "center", ha="center", va="center", fontsize=9, color="#264653", bbox=label_box, zorder=5)
    left.text(0.21, 0.062, "left", ha="center", va="center", fontsize=9, color="#264653", bbox=label_box, zorder=5)
    left.text(0.21, -0.062, "right", ha="center", va="center", fontsize=9, color="#264653", bbox=label_box, zorder=5)
    left.text(0.170, 0.0, "edge", ha="center", va="center", rotation=90, fontsize=8.5, color="#264653", bbox=label_box, zorder=5)
    left.text(0.250, 0.0, "edge", ha="center", va="center", rotation=90, fontsize=8.5, color="#264653", bbox=label_box, zorder=5)
    left.set_xlabel("x (m)")
    left.set_ylabel("y (m)")
    left.set_title("Target splits and 4 workspace regions (top view)", fontsize=10.5)
    left.set_aspect("equal")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    left.grid(False)

    scatter = right.scatter(test["x_m"], test["y_m"], c=margins["limit_margin_deg"], s=42, cmap="viridis", edgecolors="white", linewidths=0.4)
    colourbar = fig.colorbar(scatter, ax=right, pad=0.02)
    colourbar.set_label("joint-limit margin of the best solution (deg)")
    right.set_xlabel("x (m)")
    right.set_ylabel("y (m)")
    right.set_title(f"Test targets: all {len(test)} reachable, margin {margins['limit_margin_deg'].min():.1f}-{margins['limit_margin_deg'].max():.1f} deg", fontsize=10.5)
    right.set_aspect("equal")
    right.grid(False)
    save(fig, "dataset_split_workspace.png")
