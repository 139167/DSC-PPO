import argparse
import csv
from pathlib import Path


COLORS = {
    "success": "#166534",
    "failure": "#b45309",
    "no_disturbance": "#1d4ed8",
    "with_disturbance": "#991b1b",
    "dark": "#374151",
}


def load_plot_modules():
    global np, plt
    import matplotlib.pyplot as plt
    import numpy as np


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_bool(value):
    return str(value).lower() in {"true", "1", "yes"}


def write_placeholder(path, text):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=14)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def method_label(row):
    return row.get("method") or row.get("variant", "SAC")


def filter_variant(rows, variant):
    if variant == "both":
        return rows
    return [row for row in rows if row.get("variant") == variant]


def plot_combined_success(summary_rows, fig_dir):
    labels = [method_label(row) for row in summary_rows]
    values = [float(row["success_rate"]) for row in summary_rows]
    colors = [COLORS.get(row.get("variant"), COLORS["no_disturbance"]) for row in summary_rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("success rate")
    ax.set_title("SAC disturbance ablation: success rate")
    ax.bar_label(bars, labels=[f"{value:.1%}" for value in values])
    fig.tight_layout()
    fig.savefig(fig_dir / "sac_disturbance_success_rate.png", dpi=200)
    plt.close(fig)


def plot_combined_error_metrics(summary_rows, fig_dir):
    labels = [method_label(row) for row in summary_rows]
    x = np.arange(len(labels))
    metrics = ["mean_error_mm", "median_error_mm", "p90_error_mm", "max_error_mm"]
    metric_labels = ["mean", "median", "p90", "max"]
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for index, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [float(row[metric]) for row in summary_rows]
        ax.bar(x + (index - 1.5) * width, values, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("end error / mm")
    ax.set_title("SAC disturbance ablation: error metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "sac_disturbance_error_metrics.png", dpi=200)
    plt.close(fig)


def plot_combined_per_target(rows, fig_dir):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for variant, variant_rows in grouped.items():
        variant_rows = sorted(variant_rows, key=lambda item: int(item["target_id"]))
        x = [int(row["target_id"]) for row in variant_rows]
        y = [float(row["error_mm"]) for row in variant_rows]
        ax.plot(x, y, marker="o", markersize=3, linewidth=1.2, label=variant.replace("_", " "), color=COLORS.get(variant))
    ax.set_xlabel("target id")
    ax.set_ylabel("end error / mm")
    ax.set_title("SAC disturbance ablation: per-target error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "sac_disturbance_per_target_error.png", dpi=200)
    plt.close(fig)


def plot_variant_success(rows, summary, fig_dir, variant):
    success_count = int(sum(as_bool(row["success"]) for row in rows))
    failure_count = len(rows) - success_count
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["success", "failure"], [success_count, failure_count], color=[COLORS["success"], COLORS["failure"]])
    ax.set_ylabel("target count")
    ax.set_title(f"{summary['method']} success rate: {float(summary['success_rate']):.1%}")
    ax.bar_label(bars)
    fig.tight_layout()
    fig.savefig(fig_dir / f"sac_{variant}_success_rate.png", dpi=200)
    plt.close(fig)


def plot_variant_error_by_target(rows, summary, fig_dir, variant):
    target_ids = [int(row["target_id"]) for row in rows]
    errors = [float(row["error_mm"]) for row in rows]
    colors = [COLORS["success"] if as_bool(row["success"]) else COLORS["failure"] for row in rows]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(target_ids, errors, color=colors, width=0.85)
    ax.axhline(float(summary["mean_error_mm"]), color=COLORS["no_disturbance"], linestyle="--", linewidth=1.8, label=f"mean = {float(summary['mean_error_mm']):.2f} mm")
    ax.axhline(float(summary["median_error_mm"]), color=COLORS["dark"], linestyle=":", linewidth=1.8, label=f"median = {float(summary['median_error_mm']):.2f} mm")
    ax.set_xlabel("target id")
    ax.set_ylabel("end error / mm")
    ax.set_title(f"{summary['method']} error over {len(rows)} targets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"sac_{variant}_error_by_target.png", dpi=200)
    plt.close(fig)


def plot_variant_error_distribution(rows, summary, fig_dir, variant):
    errors = np.asarray([float(row["error_mm"]) for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(errors, bins=16, color=COLORS.get(variant, COLORS["no_disturbance"]), alpha=0.85)
    ax.axvline(float(summary["mean_error_mm"]), color=COLORS["dark"], linestyle="--", linewidth=1.8, label=f"mean = {float(summary['mean_error_mm']):.2f} mm")
    ax.axvline(float(summary["max_error_mm"]), color=COLORS["failure"], linestyle=":", linewidth=1.8, label=f"max = {float(summary['max_error_mm']):.2f} mm")
    ax.set_xlabel("end error / mm")
    ax.set_ylabel("target count")
    ax.set_title(f"{summary['method']} error distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"sac_{variant}_error_distribution.png", dpi=200)
    plt.close(fig)


def print_target_rows(rows, target_index):
    if target_index is None:
        return
    selected = [row for row in rows if int(row["target_id"]) == target_index]
    if not selected:
        print(f"target {target_index} not found")
        return
    for row in selected:
        print(
            f"{row['variant']} target={row['target_id']} "
            f"success={row['success']} error_mm={float(row['error_mm']):.2f} "
            f"reward={float(row['reward']):.3f} "
            f"pos=({float(row['target_x_m']):.4f}, {float(row['target_y_m']):.4f}, {float(row['target_z_m']):.4f})"
        )


def print_top_failures(rows, limit):
    if limit <= 0:
        return
    ranked = sorted(rows, key=lambda row: float(row["error_mm"]), reverse=True)[:limit]
    print(f"top {len(ranked)} SAC error targets:")
    for row in ranked:
        print(
            f"{row['variant']} target={row['target_id']} "
            f"success={row['success']} error_mm={float(row['error_mm']):.2f}"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="results/sac_disturbance_summary.csv")
    parser.add_argument("--per-target", default="results/sac_per_target_results.csv")
    parser.add_argument("--fig-dir", default="figures/sac")
    parser.add_argument("--variant", choices=["no_disturbance", "with_disturbance", "both"], default="both")
    parser.add_argument("--target-index", type=int, default=None)
    parser.add_argument("--top-failures", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    fig_dir = Path(args.fig_dir)
    summary_path = Path(args.summary)
    per_target_path = Path(args.per_target)
    if not summary_path.exists() or not summary_path.stat().st_size or not per_target_path.exists() or not per_target_path.stat().st_size:
        print(f"missing SAC results: {summary_path} or {per_target_path}")
        return

    load_plot_modules()
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = filter_variant(read_csv(summary_path), args.variant)
    per_target_rows = filter_variant(read_csv(per_target_path), args.variant)
    if not summary_rows or not per_target_rows:
        write_placeholder(fig_dir / "sac_results_pending.png", f"No SAC rows for variant={args.variant}")
        print(f"no SAC rows for variant={args.variant}")
        return

    if args.variant == "both":
        plot_combined_success(summary_rows, fig_dir)
        plot_combined_error_metrics(summary_rows, fig_dir)
        plot_combined_per_target(per_target_rows, fig_dir)

    for summary in summary_rows:
        variant = summary["variant"]
        variant_rows = [row for row in per_target_rows if row["variant"] == variant]
        if not variant_rows:
            continue
        variant_rows = sorted(variant_rows, key=lambda row: int(row["target_id"]))
        plot_variant_success(variant_rows, summary, fig_dir, variant)
        plot_variant_error_by_target(variant_rows, summary, fig_dir, variant)
        plot_variant_error_distribution(variant_rows, summary, fig_dir, variant)

    print_target_rows(per_target_rows, args.target_index)
    print_top_failures(per_target_rows, args.top_failures)
    print(f"wrote SAC figures under {fig_dir}")


if __name__ == "__main__":
    main()
