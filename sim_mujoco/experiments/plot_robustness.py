"""Experiments A-E figures: main table, robustness curves, ablation, failure causes,
workspace regions and the training-budget check.

Reads the CSV tables written by evaluate_robustness_suite.py from results/ and writes
300 DPI figures to figures/:
  main_baseline_comparison.png, robustness_curves.png, disturbance_ablation_breakdown.png,
  failure_cause_breakdown.png, region_success_heatmap.png, training_budget_snapshots.png
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from plot_style import (
    FAILURE_COLOURS,
    FAILURE_LABELS,
    METHOD_ORDER,
    METHOD_STYLE,
    REGION_LABELS,
    ROBUSTNESS_METHODS,
    SOURCE_LABELS,
    clean_axes,
    save,
    scale_label,
)
from suite_reports import ABLATION_CONDITIONS, RESULTS

VARIANT_COLOURS = {"no_disturbance": "#2a9d8f", "with_disturbance": "#264653"}
BASELINE_COLOUR = "#adb5bd"
MAIN_CONDITIONS = ["clean", "composite@1.0"]
FAILURE_SCALES = [0.0, 1.0, 1.5, 2.0]
# x labels of the main figure, broken after the policy family so that six groups fit on one axis
MAIN_TICK_LABELS = {
    "Original": "Original\n(zero action)",
    "Numerical Opt.": "Numerical Opt.",
    "Same-Task CEM w/o Dist.": "Same-task\nCEM w/o dist.",
    "Same-Task CEM w/ Dist.": "Same-task\nCEM w/ dist.",
    "PPO w/o Dist.": "PPO\nw/o dist.",
    "PPO w/ Dist.": "PPO\nw/ dist.",
}


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


def plot_main_baseline() -> None:
    table = load("main_baseline_comparison.csv")
    table = table[table["condition"].isin(MAIN_CONDITIONS)]
    conditions = [("clean", "Clean (0x)"), ("composite@1.0", "Composite (1.0x)")]
    colours = ["#c8d3dc", "#264653"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    width = 0.36
    for ax, (metric, std_column, ylabel, factor, title) in zip(
        axes,
        (
            ("success_rate", "success_rate_std", "success rate (%)", 100.0, "Success rate on the 100 test targets"),
            ("mean_error_mm", "mean_error_mm_std", "mean final TCP error (mm)", 1.0, "Mean final TCP error, all episodes"),
        ),
    ):
        for offset, (key, label), colour in zip((-width / 2, width / 2), conditions, colours):
            rows = [table[(table["method"] == method) & (table["condition"] == key)].iloc[0] for method in METHOD_ORDER]
            values = [row[metric] * factor for row in rows]
            errors = [0.0 if not np.isfinite(row[std_column]) else row[std_column] * factor for row in rows]
            bars = ax.bar(np.arange(len(METHOD_ORDER)) + offset, values, width, color=colour, label=label, edgecolor="white")
            for bar, value, error in zip(bars, values, errors):
                centre = bar.get_x() + bar.get_width() / 2
                if np.isfinite(error) and error > 0:
                    ax.errorbar(centre, value, yerr=error, color="#34495e", capsize=2.5, lw=1.0)
                # above the top of the error bar, so that the bar never runs through the label; the gap is
                # given in points, which leaves the same room on the log axis as on the linear one. The
                # white background hides the light grid line that some labels straddle.
                ax.annotate(f"{value:.0f}" if factor > 1 else f"{value:.1f}", xy=(centre, value + error), xytext=(0, 3.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.6, rotation=0 if factor > 1 else 90,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.set_xticks(np.arange(len(METHOD_ORDER)))
        # two short slanted lines per label keep neighbouring methods apart
        ax.set_xticklabels([MAIN_TICK_LABELS[method] for method in METHOD_ORDER], rotation=35, ha="right", rotation_mode="anchor", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        clean_axes(ax)
    axes[0].set_ylim(0, 118)
    axes[0].legend(loc="upper left", ncol=2)
    # the unoptimised baselines are 30x less accurate than PPO, so errors go on a log axis
    axes[1].set_yscale("log")
    axes[1].set_ylim(10, 1000)
    axes[1].set_yticks([10, 20, 50, 100, 200, 500])
    axes[1].set_yticklabels(["10", "20", "50", "100", "200", "500"])
    axes[1].set_title("Mean final TCP error, all episodes (log scale)", fontsize=10.5)
    save(fig, "main_baseline_comparison.png")


def plot_robustness_curves() -> None:
    table = load("robustness_curve_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for method in ROBUSTNESS_METHODS:
        part = table[table["method"] == method].sort_values("scale")
        x = part["scale"].to_numpy()
        _, colour = METHOD_STYLE[method]
        axes[0].plot(x, part["success_rate"] * 100.0, color=colour, marker="o", ms=4.5, lw=1.7, label=METHOD_STYLE[method][0])
        std = part["success_rate_std"].fillna(0.0).to_numpy() * 100.0
        axes[0].fill_between(x, part["success_rate"] * 100.0 - std, part["success_rate"] * 100.0 + std, color=colour, alpha=0.16, linewidth=0)
        axes[1].plot(x, part["mean_error_mm"], color=colour, marker="o", ms=4.5, lw=1.7, label=METHOD_STYLE[method][0])
        std = part["mean_error_mm_std"].fillna(0.0).to_numpy()
        axes[1].fill_between(x, part["mean_error_mm"] - std, part["mean_error_mm"] + std, color=colour, alpha=0.16, linewidth=0)
    for ax in axes:
        ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax.set_xticklabels([scale_label(s) for s in (0.0, 0.5, 1.0, 1.5, 2.0)])
        ax.set_xlabel("disturbance scale (composite)")
        clean_axes(ax)
    axes[0].set_ylabel("success rate (%)")
    axes[0].set_ylim(-3, 104)
    axes[0].set_title("Success rate against the disturbance scale", fontsize=10.5)
    axes[1].set_ylabel("mean final TCP error (mm, log scale)")
    axes[1].set_yscale("log")
    axes[1].set_title("Mean final TCP error against the disturbance scale", fontsize=10.5)
    axes[1].set_yticks([10, 20, 30, 50, 100, 200, 500])
    axes[1].set_yticklabels(["10", "20", "30", "50", "100", "200", "500"])
    axes[1].set_ylim(10, 800)
    axes[0].legend(loc="lower left", fontsize=8)
    save(fig, "robustness_curves.png")


def plot_ablation() -> None:
    table = load("single_vs_composite_ablation.csv")
    table = table[table["condition"].isin(ABLATION_CONDITIONS)]
    methods = ["Original", "Same-Task CEM w/o Dist.", "Same-Task CEM w/ Dist.", "PPO w/o Dist.", "PPO w/ Dist."]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    width = 0.16
    for ax, (metric, ylabel, factor, title) in zip(
        axes,
        (
            ("success_rate", "success rate (%)", 100.0, "Success rate per disturbance condition (1.0x)"),
            ("mean_error_mm", "mean final TCP error (mm)", 1.0, "Mean final TCP error per disturbance condition (1.0x, log scale)"),
        ),
    ):
        for index, method in enumerate(methods):
            part = table[table["method"] == method].set_index("condition").reindex(ABLATION_CONDITIONS)
            values = part[metric].to_numpy() * factor
            std = part[f"{metric}_std"].fillna(0.0).to_numpy() * factor
            _, colour = METHOD_STYLE[method]
            ax.bar(np.arange(len(ABLATION_CONDITIONS)) + (index - 2) * width, values, width, color=colour, label=METHOD_STYLE[method][0], edgecolor="white", linewidth=0.4)
            ax.errorbar(np.arange(len(ABLATION_CONDITIONS)) + (index - 2) * width, values, yerr=std, fmt="none", ecolor="#34495e", capsize=1.8, lw=0.8)
        ax.set_xticks(np.arange(len(ABLATION_CONDITIONS)))
        ax.set_xticklabels([SOURCE_LABELS[name] for name in ABLATION_CONDITIONS])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.5)
        clean_axes(ax)
    axes[0].set_ylim(0, 112)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.24), ncol=5)
    # Original is 30x less accurate than the learned policies, so errors go on a log axis
    axes[1].set_yscale("log")
    axes[1].set_ylim(10, 1000)
    axes[1].set_yticks([10, 20, 50, 100, 200, 500])
    axes[1].set_yticklabels(["10", "20", "50", "100", "200", "500"])
    axes[1].set_ylabel("mean final TCP error (mm, log scale)")
    save(fig, "disturbance_ablation_breakdown.png")


def plot_failure_causes() -> None:
    """Stacked failure classes per scale. Left: all four learned policies; right: the two
    PPO policies on a zoomed axis, because their failure share is an order of magnitude
    smaller. The bar order inside a scale group is written in words under each panel."""
    table = load("failure_breakdown.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.2, 1]})
    panels = (
        (left, ["Same-Task CEM w/o Dist.", "Same-Task CEM w/ Dist.", "PPO w/o Dist.", "PPO w/ Dist."], "All learned policies"),
        (right, ["PPO w/o Dist.", "PPO w/ Dist."], "PPO policies only (zoomed axis)"),
    )
    categories = [
        name
        for name in FAILURE_COLOURS
        if (table["failure_category"] == name).any() and (table.loc[table["failure_category"] == name, "count_per_seed"] > 0).any()
    ]
    positions = np.arange(len(FAILURE_SCALES))
    for ax, methods, title in panels:
        width = 0.8 / len(methods)
        for index, method in enumerate(methods):
            part = table[table["method"] == method]
            offset = positions + (index - (len(methods) - 1) / 2.0) * width
            bottom = np.zeros(len(FAILURE_SCALES))
            for category in categories:
                share = np.asarray(
                    [
                        float(part[np.isclose(part["scale"], scale) & (part["failure_category"] == category)]["share_of_episodes"].iloc[0]) * 100.0
                        if len(part[np.isclose(part["scale"], scale) & (part["failure_category"] == category)])
                        else 0.0
                        for scale in FAILURE_SCALES
                    ]
                )
                ax.bar(offset, share, width * 0.92, bottom=bottom, color=FAILURE_COLOURS[category], edgecolor="white", linewidth=0.5)
                bottom += share
            for px, total in zip(offset, bottom):
                if total == 0.0:
                    ax.text(px, 0.0, "0", ha="center", va="bottom", fontsize=8, color=METHOD_STYLE[method][1])
        ax.set_xticks(positions)
        ax.set_xticklabels([scale_label(scale) for scale in FAILURE_SCALES])
        ax.set_xlabel("composite disturbance scale")
        ax.set_ylabel("failed episodes (% of all test episodes)")
        ax.set_title(title, fontsize=10.5)
        # the bar order is stated in words; identical neutral swatches would not show it, and the
        # bar colours encode the failure class
        ax.text(0.5, -0.175, "Bars left to right: " + " | ".join(METHOD_STYLE[item][0] for item in methods),
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#3d4a5c")
        clean_axes(ax)
    # the PPO bars stay below 6 %, so the zoomed panel has room above its tallest stack
    right.set_ylim(0, 6.5)
    class_handles = [plt.Rectangle((0, 0), 1, 1, color=FAILURE_COLOURS[name]) for name in categories]
    fig.legend(class_handles, [FAILURE_LABELS[name] for name in categories], loc="lower center", ncol=len(categories), fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "failure_cause_breakdown.png")


def plot_region_heatmap() -> None:
    table = load("region_success.csv")
    scales = [0.0, 1.0, 1.5, 2.0]
    conditions = ["clean" if scale == 0.0 else f"composite@{scale:.1f}" for scale in scales]
    regions = ["center", "left", "right", "edge"]
    methods = METHOD_ORDER[2:]  # the learned policies; the two baselines fail everywhere
    filtered = table[table["condition"].isin(conditions) & table["method"].isin(methods)]
    fig, axes = plt.subplots(1, len(scales), figsize=(11.6, 3.9), sharey=True)
    lowest = min(100.0, float(filtered["success_rate"].min()) * 100.0)
    floor = max(0.0, np.floor(lowest / 10.0) * 10.0 - 10.0)
    for ax, scale, condition in zip(axes, scales, conditions):
        part = filtered[filtered["condition"] == condition]
        assert len(part) == len(regions) * len(methods), f"unexpected row count for {condition}: {len(part)}"
        grid = np.full((len(regions), len(methods)), np.nan)
        for _, row in part.iterrows():
            grid[regions.index(row["region"]), methods.index(row["method"])] = row["success_rate"] * 100.0
        image = ax.imshow(grid, cmap="YlGnBu", vmin=floor, vmax=100, aspect="auto")
        for r_index, c_index in np.ndindex(grid.shape):
            if np.isfinite(grid[r_index, c_index]):
                colour = "white" if grid[r_index, c_index] > floor + 0.72 * (100.0 - floor) else "#1b2631"
                ax.text(c_index, r_index, f"{grid[r_index, c_index]:.1f}", ha="center", va="center", fontsize=7.6, color=colour)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHOD_STYLE[method][0].replace("Same-task ", "") for method in methods], rotation=35, ha="right")
        ax.set_yticks(range(len(regions)))
        ax.set_yticklabels([REGION_LABELS[region] for region in regions])
        ax.set_title(f"Composite {scale_label(scale)}", fontsize=10)
        ax.grid(False)
    colourbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    colourbar.set_label(f"success rate (%)  [colour scale from {floor:.0f}%]")
    save(fig, "region_success_heatmap.png")


def plot_budget_snapshots() -> None:
    table = load("training_budget_snapshots.csv")
    if table.empty:
        print("no training snapshots were evaluated; training_budget_snapshots.png is not drawn")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), sharey=True)
    panels = (("clean", "Clean (0x)"), ("composite@1.0", "Composite (1.0x)"))
    for ax, (condition, title) in zip(axes, panels):
        rates_by_variant = {
            v: table[(table["variant"] == v) & (table["condition"] == condition)].set_index("budget_label")["success_rate"] * 100.0
            for v in VARIANT_COLOURS
        }
        for variant, colour in VARIANT_COLOURS.items():
            other_variant = "with_disturbance" if variant == "no_disturbance" else "no_disturbance"
            part = table[(table["variant"] == variant) & (table["condition"] == condition)].sort_values("budget_label")
            budgets = part["budget_label"].to_numpy()
            x = budgets / 1000.0
            x_plot = x - 2.5 if variant == "no_disturbance" else x + 2.5
            y_vals = part["success_rate"].to_numpy() * 100.0
            ax.errorbar(x_plot, y_vals, yerr=part["success_rate_std"].fillna(0.0) * 100.0, color=colour, marker="o", ms=5, lw=1.7, capsize=3,
                        label=f"PPO {'w/' if variant == 'with_disturbance' else 'w/o'} dist.")
            dx = -15 if variant == "no_disturbance" else 15
            for budget, px, py in zip(budgets, x_plot, y_vals):
                other_y = float(rates_by_variant[other_variant].loc[budget])
                dy = 7 if py >= other_y else -11
                ax.annotate(
                    f"{py:.0f}", xy=(px, py), xytext=(dx, dy), textcoords="offset points",
                    ha="center", va="center", fontsize=8, color=colour,
                    bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.8),
                )
        ax.set_xticks([100, 200, 300, 400])
        ax.set_xticklabels(["100k", "200k", "300k", "400k"])
        ax.set_xlim(76, 426)
        ax.set_xlabel("training budget (env steps)")
        ax.set_title(f"Test success rate vs training budget, {title}", fontsize=10.5)
        ax.set_ylim(-5, 114)
        clean_axes(ax)
    axes[0].set_ylabel("test success rate (%), mean $\\pm$ std over 3 seeds")
    axes[0].legend(loc="lower right")
    save(fig, "training_budget_snapshots.png")
