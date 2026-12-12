import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from common import DEFAULT_TEST_TARGETS, DEFAULT_TRAIN_TARGETS, DEFAULT_VAL_TARGETS, ROOT, load_targets


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-targets", default=DEFAULT_TRAIN_TARGETS)
    parser.add_argument("--val-targets", default=DEFAULT_VAL_TARGETS)
    parser.add_argument("--test-targets", default=DEFAULT_TEST_TARGETS)
    parser.add_argument("--summary", default=str(ROOT / "results" / "baseline_ablation_summary.csv"))
    parser.add_argument("--fig-dir", default=str(ROOT / "figures"))
    return parser.parse_args()


def read_summary(path):
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_dataset(args, fig_dir):
    train = load_targets(args.train_targets)
    val = load_targets(args.val_targets)
    test = load_targets(args.test_targets)
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(train[:, 0], train[:, 1], train[:, 2], s=10, label="train", alpha=0.65)
    ax.scatter(val[:, 0], val[:, 1], val[:, 2], s=18, label="validation", alpha=0.8)
    ax.scatter(test[:, 0], test[:, 1], test[:, 2], s=18, label="test", alpha=0.8)
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_zlabel("z / m")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "dataset_split_workspace.png", dpi=200)
    plt.close(fig)


def plot_success(rows, fig_dir):
    if not rows:
        write_placeholder(fig_dir / "baseline_success_rate.png", "Evaluation pending")
        return
    labels = [row["method"] for row in rows]
    values = [float(row["success_rate"]) for row in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values)
    ax.set_ylim(0, 1)
    ax.set_ylabel("success rate")
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_success_rate.png", dpi=200)
    plt.close(fig)


def plot_errors(rows, fig_dir):
    if not rows:
        write_placeholder(fig_dir / "baseline_error_metrics.png", "Evaluation pending")
        return
    labels = [row["method"] for row in rows]
    x = range(len(labels))
    mean = [float(row["mean_error_mm"]) for row in rows]
    median = [float(row["median_error_mm"]) for row in rows]
    p90 = [float(row["p90_error_mm"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.25
    ax.bar([i - width for i in x], mean, width=width, label="mean")
    ax.bar(list(x), median, width=width, label="median")
    ax.bar([i + width for i in x], p90, width=width, label="p90")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("end error / mm")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "baseline_error_metrics.png", dpi=200)
    plt.close(fig)


def plot_disturbance(rows, fig_dir):
    selected = [row for row in rows if row["method"] in {"PPO w/o Dist.", "PPO w/ Dist."}]
    if len(selected) < 2:
        write_placeholder(fig_dir / "disturbance_ablation.png", "PPO ablation pending")
        return
    labels = [row["method"] for row in selected]
    success = [float(row["success_rate"]) for row in selected]
    error = [float(row["mean_error_mm"]) for row in selected]
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax2 = ax1.twinx()
    ax1.bar(labels, success, alpha=0.65, label="success")
    ax2.plot(labels, error, color="black", marker="o", label="mean error")
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("success rate")
    ax2.set_ylabel("mean end error / mm")
    fig.tight_layout()
    fig.savefig(fig_dir / "disturbance_ablation.png", dpi=200)
    plt.close(fig)


def write_placeholder(path, text):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=14)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_dataset(args, fig_dir)
    rows = read_summary(args.summary) if Path(args.summary).exists() and Path(args.summary).stat().st_size else []
    plot_success(rows, fig_dir)
    plot_errors(rows, fig_dir)
    plot_disturbance(rows, fig_dir)
    print(f"wrote figures under {fig_dir}")


if __name__ == "__main__":
    main()
