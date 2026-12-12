import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import ROOT


VARIANTS = ["no_disturbance", "with_disturbance"]
VARIANT_LABELS = {
    "no_disturbance": "No disturbance",
    "with_disturbance": "With disturbance",
}
COLORS = {
    "success": "#166534",
    "failure": "#b45309",
    "no_disturbance": "#1d4ed8",
    "with_disturbance": "#991b1b",
    "reference": "#6b7280",
    "dark": "#111827",
    "better": "#166534",
    "worse": "#b45309",
    "same": "#6b7280",
}


CONSISTENCY_FIELDS = [
    "run_id",
    "paired_target_count",
    "with_disturbance_lower_error_count",
    "with_disturbance_higher_error_count",
    "equal_error_count",
    "lower_error_fraction",
    "higher_error_fraction",
    "mean_signed_error_diff_mm",
    "median_signed_error_diff_mm",
    "mean_abs_error_diff_mm",
    "with_disturbance_success_only_count",
    "no_disturbance_success_only_count",
    "same_success_count",
    "mean_success_diff",
    "consistency_direction",
]


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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
    return row.get("method") or row.get("variant", "CEM")


def variant_label(variant):
    return VARIANT_LABELS.get(variant, variant.replace("_", " "))


def run_id_for_row(row):
    return int(row.get("run_id", 0) or 0)


def safe_float(value, default=0.0):
    if value is None or value == "":
        return default
    return float(value)


def five_number_stats(values):
    values = np.asarray(values, dtype=float)
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    inlier_values = values[(values >= lower_fence) & (values <= upper_fence)]
    outliers = values[(values < lower_fence) | (values > upper_fence)]
    whisker_min = float(np.min(inlier_values)) if len(inlier_values) else float(np.min(values))
    whisker_max = float(np.max(inlier_values)) if len(inlier_values) else float(np.max(values))
    return {
        "min": float(np.min(values)),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "max": float(np.max(values)),
        "whisker_min": whisker_min,
        "whisker_max": whisker_max,
        "outlier_count": int(len(outliers)),
    }


def annotate_boxplot_stats(ax, data, positions, unit=""):
    y_min, y_max = ax.get_ylim()
    y_span = y_max - y_min if y_max > y_min else 1.0
    for values, x in zip(data, positions):
        stats = five_number_stats(values)
        text = (
            f"min {stats['min']:.2f}{unit}\n"
            f"Q1 {stats['q1']:.2f}{unit}\n"
            f"med {stats['median']:.2f}{unit}\n"
            f"Q3 {stats['q3']:.2f}{unit}\n"
            f"max {stats['max']:.2f}{unit}\n"
            f"out {stats['outlier_count']}"
        )
        ax.text(
            x + 0.18,
            stats["q3"] + 0.03 * y_span,
            text,
            ha="left",
            va="bottom",
            fontsize=8,
            color=COLORS["dark"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": COLORS["reference"], "alpha": 0.85},
        )


def rows_by_variant(rows):
    grouped = {variant: [] for variant in VARIANTS}
    for row in rows:
        variant = row.get("variant")
        if variant in grouped:
            grouped[variant].append(row)
    return grouped


def rows_by_variant_and_run(rows):
    grouped = {variant: {} for variant in VARIANTS}
    for row in rows:
        variant = row.get("variant")
        if variant in grouped:
            grouped[variant].setdefault(run_id_for_row(row), []).append(row)
    return grouped


def collect_summary_rows(result_dir):
    combined_summary = result_dir / "cem_disturbance_summary.csv"
    if combined_summary.exists() and combined_summary.stat().st_size:
        rows = read_csv(combined_summary)
        if rows:
            return rows

    rows = []
    for variant in VARIANTS:
        summary_path = result_dir / variant / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary.setdefault("variant", variant)
            summary.setdefault("run_id", 0)
            rows.append(summary)
    return rows


def collect_per_object_rows(result_dir):
    combined_per_object = result_dir / "cem_disturbance_per_object_results.csv"
    if combined_per_object.exists() and combined_per_object.stat().st_size:
        rows = read_csv(combined_per_object)
        if rows:
            return rows

    rows = []
    for variant in VARIANTS:
        result_path = result_dir / variant / "per_object_results.csv"
        if result_path.exists() and result_path.stat().st_size:
            for row in read_csv(result_path):
                row.setdefault("variant", variant)
                row.setdefault("run_id", 0)
                rows.append(row)
    return rows


def plot_variant_success(rows, summary, fig_dir, prefix):
    success_count = int(sum(as_bool(row["success"]) for row in rows))
    failure_count = len(rows) - success_count
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["success", "failure"], [success_count, failure_count], color=[COLORS["success"], COLORS["failure"]])
    ax.set_ylabel("object count")
    ax.set_title(f"{summary['method']} success rate: {float(summary['success_rate']):.1%}")
    ax.bar_label(bars)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{prefix}_success_rate.png", dpi=200)
    plt.close(fig)


def plot_variant_error_by_object(rows, summary, fig_dir, prefix):
    target_ids = [int(row["target_id"]) for row in rows]
    errors = [float(row["grasp_error_mm"]) for row in rows]
    colors = [COLORS["success"] if as_bool(row["success"]) else COLORS["failure"] for row in rows]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(target_ids, errors, color=colors, width=0.85)
    ax.axhline(float(summary["mean_error_mm"]), color=COLORS["no_disturbance"], linestyle="--", linewidth=1.8, label=f"mean = {float(summary['mean_error_mm']):.2f} mm")
    ax.axhline(float(summary["median_error_mm"]), color=COLORS["dark"], linestyle=":", linewidth=1.8, label=f"median = {float(summary['median_error_mm']):.2f} mm")
    ax.set_xlabel("object / target id")
    ax.set_ylabel("grasp error / mm")
    ax.set_title(f"{summary['method']} error over {len(rows)} objects")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"{prefix}_grasp_error_by_object.png", dpi=200)
    plt.close(fig)


def plot_variant_height_gain(rows, fig_dir, prefix, method):
    target_ids = [int(row["target_id"]) for row in rows]
    gains = [float(row["height_gain_m"]) * 1000.0 for row in rows]
    colors = [COLORS["success"] if as_bool(row["success"]) else COLORS["failure"] for row in rows]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(target_ids, gains, color=colors, width=0.85)
    ax.axhline(30.0, color=COLORS["reference"], linestyle=":", linewidth=1.8, label="success threshold = 30 mm")
    ax.set_xlabel("object / target id")
    ax.set_ylabel("cube height gain / mm")
    ax.set_title(f"{method} lift height over {len(rows)} objects")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"{prefix}_height_gain_by_object.png", dpi=200)
    plt.close(fig)


def plot_variant_error_distribution(rows, summary, fig_dir, prefix):
    errors = np.asarray([float(row["grasp_error_mm"]) for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(errors, bins=16, color=COLORS["no_disturbance"], alpha=0.85)
    ax.axvline(float(summary["mean_error_mm"]), color=COLORS["dark"], linestyle="--", linewidth=1.8, label=f"mean = {float(summary['mean_error_mm']):.2f} mm")
    ax.axvline(float(summary["max_error_mm"]), color=COLORS["failure"], linestyle=":", linewidth=1.8, label=f"max = {float(summary['max_error_mm']):.2f} mm")
    ax.set_xlabel("grasp error / mm")
    ax.set_ylabel("object count")
    ax.set_title(f"{summary['method']} error distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"{prefix}_grasp_error_distribution.png", dpi=200)
    plt.close(fig)


def plot_success_rate_mean_bar(summary_rows, fig_dir):
    grouped = rows_by_variant(summary_rows)
    labels = []
    means = []
    stds = []
    colors = []
    for variant in VARIANTS:
        values = [safe_float(row.get("success_rate")) for row in grouped[variant]]
        if not values:
            continue
        labels.append(variant_label(variant))
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
        colors.append(COLORS[variant])

    if not labels:
        return False

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, means, yerr=stds, capsize=6, color=colors, alpha=0.9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean success rate")
    ax.set_title("Mean CEM grasp success rate across runs")
    ax.bar_label(bars, labels=[f"{value:.1%}" for value in means], padding=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "cem_success_rate_mean_bar.png", dpi=200)
    plt.close(fig)
    return True


def plot_success_rate_boxplot(summary_rows, fig_dir):
    grouped = rows_by_variant(summary_rows)
    data = []
    labels = []
    colors = []
    for variant in VARIANTS:
        values = [safe_float(row.get("success_rate")) for row in grouped[variant]]
        if values:
            data.append(values)
            labels.append(variant_label(variant))
            colors.append(COLORS[variant])

    if not data:
        return False

    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(1, len(data) + 1)
    box = ax.boxplot(data, positions=positions, tick_labels=labels, patch_artist=True, showmeans=True, showfliers=True)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.28)
        patch.set_edgecolor(color)
    for median in box["medians"]:
        median.set_color(COLORS["dark"])
        median.set_linewidth(1.8)
    for mean in box["means"]:
        mean.set_marker("D")
        mean.set_markerfacecolor("white")
        mean.set_markeredgecolor(COLORS["dark"])
    jitter_rng = np.random.default_rng(0)
    for x, values, color in zip(positions, data, colors):
        jitter = jitter_rng.uniform(-0.045, 0.045, size=len(values))
        ax.scatter(np.full(len(values), x) + jitter, values, color=color, edgecolor="white", linewidth=0.5, s=36, zorder=3)
    ax.set_ylim(-0.03, 1.08)
    ax.set_ylabel("success rate per run")
    ax.set_title("CEM success rate boxplot by method")
    annotate_boxplot_stats(ax, data, positions)
    fig.tight_layout()
    fig.savefig(fig_dir / "cem_success_rate_boxplot.png", dpi=200)
    plt.close(fig)
    return True


def plot_error_boxplot(per_object_rows, fig_dir):
    grouped = rows_by_variant(per_object_rows)
    data = []
    labels = []
    colors = []
    for variant in VARIANTS:
        values = [safe_float(row.get("grasp_error_mm")) for row in grouped[variant]]
        if values:
            data.append(values)
            labels.append(variant_label(variant))
            colors.append(COLORS[variant])

    if not data:
        return False

    fig, ax = plt.subplots(figsize=(9, 5.5))
    positions = np.arange(1, len(data) + 1)
    flierprops = {"marker": "o", "markersize": 4, "markerfacecolor": "white", "markeredgecolor": COLORS["failure"], "alpha": 0.85}
    box = ax.boxplot(data, positions=positions, tick_labels=labels, patch_artist=True, showmeans=True, showfliers=True, flierprops=flierprops)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.28)
        patch.set_edgecolor(color)
    for median in box["medians"]:
        median.set_color(COLORS["dark"])
        median.set_linewidth(1.8)
    for mean in box["means"]:
        mean.set_marker("D")
        mean.set_markerfacecolor("white")
        mean.set_markeredgecolor(COLORS["dark"])
    ax.set_ylabel("grasp error / mm")
    ax.set_title("CEM grasp error boxplot by method")
    annotate_boxplot_stats(ax, data, positions, unit=" mm")
    fig.tight_layout()
    fig.savefig(fig_dir / "cem_grasp_error_boxplot.png", dpi=200)
    plt.close(fig)
    return True


def plot_error_distribution_overlays(per_object_rows, fig_dir):
    grouped = rows_by_variant_and_run(per_object_rows)
    wrote_any = False
    all_errors = [safe_float(row.get("grasp_error_mm")) for row in per_object_rows]
    if not all_errors:
        return False
    bins = np.histogram_bin_edges(np.asarray(all_errors, dtype=float), bins=18)

    for variant in VARIANTS:
        run_groups = grouped[variant]
        if not run_groups:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        run_count = len(run_groups)
        for run_id, rows in sorted(run_groups.items()):
            errors = [safe_float(row.get("grasp_error_mm")) for row in rows]
            alpha = 0.32 if run_count > 1 else 0.78
            ax.hist(
                errors,
                bins=bins,
                alpha=alpha,
                color=COLORS[variant],
                edgecolor="white",
                linewidth=0.7,
                label=f"run {run_id}",
            )
            ax.axvline(float(np.mean(errors)), color=COLORS[variant], linestyle="--", linewidth=1.2, alpha=0.75)
        ax.set_xlabel("grasp error / mm")
        ax.set_ylabel("object count")
        ax.set_title(f"{variant_label(variant)} error distributions overlaid by run")
        if run_count <= 12:
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"cem_{variant}_error_distribution_overlay.png", dpi=200)
        plt.close(fig)
        wrote_any = True
    return wrote_any


def plot_requested_summary_figures(summary_rows, per_object_rows, fig_dir):
    wrote_any = False
    if summary_rows:
        wrote_any = plot_success_rate_mean_bar(summary_rows, fig_dir) or wrote_any
        wrote_any = plot_success_rate_boxplot(summary_rows, fig_dir) or wrote_any
    if per_object_rows:
        wrote_any = plot_error_boxplot(per_object_rows, fig_dir) or wrote_any
        wrote_any = plot_error_distribution_overlays(per_object_rows, fig_dir) or wrote_any
    return wrote_any


def build_consistency_rows(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((run_id_for_row(row), int(row["target_id"])), {})[row["variant"]] = row

    per_pair = []
    for (run_id, target_id), pair in sorted(grouped.items()):
        if "no_disturbance" not in pair or "with_disturbance" not in pair:
            continue
        no_row = pair["no_disturbance"]
        with_row = pair["with_disturbance"]
        no_error = float(no_row["grasp_error_mm"])
        with_error = float(with_row["grasp_error_mm"])
        diff = with_error - no_error
        no_success = as_bool(no_row["success"])
        with_success = as_bool(with_row["success"])
        if diff < -1e-12:
            direction = "with_disturbance_lower_error"
        elif diff > 1e-12:
            direction = "with_disturbance_higher_error"
        else:
            direction = "equal_error"
        per_pair.append(
            {
                "run_id": run_id,
                "seed": with_row.get("seed", no_row.get("seed", "")),
                "target_id": target_id,
                "no_disturbance_error_mm": no_error,
                "with_disturbance_error_mm": with_error,
                "signed_error_diff_mm": diff,
                "abs_error_diff_mm": abs(diff),
                "error_direction": direction,
                "no_disturbance_success": no_success,
                "with_disturbance_success": with_success,
                "success_diff": int(with_success) - int(no_success),
            }
        )
    return per_pair


def summarize_consistency(per_pair):
    if not per_pair:
        return []
    summaries = []
    run_ids = sorted({row["run_id"] for row in per_pair})
    for run_id in run_ids + ["all"]:
        rows = per_pair if run_id == "all" else [row for row in per_pair if row["run_id"] == run_id]
        diffs = np.asarray([row["signed_error_diff_mm"] for row in rows], dtype=float)
        success_diffs = np.asarray([row["success_diff"] for row in rows], dtype=float)
        negative = int(np.count_nonzero(diffs < -1e-12))
        positive = int(np.count_nonzero(diffs > 1e-12))
        zero = int(len(diffs) - negative - positive)
        with_success_only = int(np.count_nonzero(success_diffs > 0))
        no_success_only = int(np.count_nonzero(success_diffs < 0))
        same_success = int(np.count_nonzero(success_diffs == 0))
        summaries.append(
            {
                "run_id": run_id,
                "paired_target_count": len(rows),
                "with_disturbance_lower_error_count": negative,
                "with_disturbance_higher_error_count": positive,
                "equal_error_count": zero,
                "lower_error_fraction": float(negative / len(rows)),
                "higher_error_fraction": float(positive / len(rows)),
                "mean_signed_error_diff_mm": float(np.mean(diffs)),
                "median_signed_error_diff_mm": float(np.median(diffs)),
                "mean_abs_error_diff_mm": float(np.mean(np.abs(diffs))),
                "with_disturbance_success_only_count": with_success_only,
                "no_disturbance_success_only_count": no_success_only,
                "same_success_count": same_success,
                "mean_success_diff": float(np.mean(success_diffs)),
                "consistency_direction": "with_disturbance_better" if negative > positive else "no_disturbance_better" if positive > negative else "mixed",
            }
        )
    return summaries


def write_consistency_outputs(result_dir, per_pair, summaries):
    if not per_pair:
        return
    write_csv(result_dir / "cem_error_consistency_per_target.csv", per_pair)
    write_csv(result_dir / "cem_error_consistency_summary.csv", summaries, CONSISTENCY_FIELDS)
    (result_dir / "cem_error_consistency_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {result_dir / 'cem_error_consistency_per_target.csv'}")
    print(f"wrote {result_dir / 'cem_error_consistency_summary.csv'}")
    print(f"wrote {result_dir / 'cem_error_consistency_summary.json'}")


def plot_variant_outputs(result_dir, fig_dir, variant):
    result_path = result_dir / variant / "per_object_results.csv"
    summary_path = result_dir / variant / "summary.json"
    if not result_path.exists() or not summary_path.exists():
        return False
    rows = read_csv(result_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not rows:
        return False
    prefix = f"cem_{variant}"
    plot_variant_success(rows, summary, fig_dir, prefix)
    plot_variant_error_by_object(rows, summary, fig_dir, prefix)
    plot_variant_height_gain(rows, fig_dir, prefix, summary["method"])
    plot_variant_error_distribution(rows, summary, fig_dir, prefix)
    return True


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", default=str(ROOT / "results" / "cem_direct_grasp"))
    parser.add_argument("--fig-dir", default=str(ROOT / "figures" / "cem_direct_grasp"))
    return parser.parse_args()


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = collect_summary_rows(result_dir)
    per_object_rows = collect_per_object_rows(result_dir)
    wrote_any = plot_requested_summary_figures(summary_rows, per_object_rows, fig_dir)

    if per_object_rows:
        per_pair = build_consistency_rows(per_object_rows)
        summaries = summarize_consistency(per_pair)
        write_consistency_outputs(result_dir, per_pair, summaries)

    for variant in VARIANTS:
        wrote_any = plot_variant_outputs(result_dir, fig_dir, variant) or wrote_any

    if not wrote_any:
        write_placeholder(fig_dir / "cem_results_pending.png", "Run experiments/cem_direct.py all first")
        print(f"missing CEM results under {result_dir}")
        return
    print(f"wrote CEM figures under {fig_dir}")


if __name__ == "__main__":
    main()
