"""Real-robot trials: full summary of the 39 valid records and the deviation figure.

    python experiments/analyze_real_robot_trials.py

Reads real_robot_data/real_robot_40_trials.csv (G01-G40, 4 regions x 2 conditions x 5
trials; G26 is an empty record) and writes to results/:

  real_robot_trials.csv          parsed long format, one row per trial id
  real_robot_summary.csv         8 groups, both condition totals and the overall row
  real_robot_summary.md          the same numbers as Markdown tables
  real_robot_failure_modes.csv   every failed trial with its failure mode

and figures/real_robot_region_deviation.png. Nothing is imputed: G26 stays missing and the
DISPIMG references of the original spreadsheet are counted, not reproduced.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import ROOT, write_csv

DATA = ROOT.parent / "real_robot_data" / "real_robot_40_trials.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REGIONS = (("center", "中心"), ("right", "右侧"), ("left", "左侧"), ("edge", "边缘"))
CONDITIONS = (("without", "无扰动"), ("with", "有扰动"))
# Successful and failed trials are separated by a gap with no record in it; the two failure
# modes below are split inside that gap (regular misses end at 7.4 cm, the IK outliers start at 15.0 cm).
OUTLIER_THRESHOLD_CM = 10.0
MODE_LABELS = {
    "perception_or_calibration_miss": "偏差超出夹爪捕获容差（感知/标定级误差）",
    "workspace_boundary_outlier": "边缘工作区 IK 限位越界或构型跳变",
}


def parse_trials(path: Path) -> list[dict]:
    rows = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for line in csv.reader(handle):
            if not line or not line[0].strip().upper().startswith("G") or not line[0].strip()[1:].isdigit():
                continue
            padded = line + [""] * (8 - len(line))
            group = padded[1].strip()
            region = next(code for code, name in REGIONS if group.startswith(name))
            condition = next(code for code, name in CONDITIONS if group.endswith(name))
            deviation = float(padded[2]) if padded[2].strip() else None
            result = int(padded[3]) if padded[3].strip() else None
            rows.append(
                {
                    "trial": padded[0].strip(),
                    "group": group,
                    "region": region,
                    "condition": condition,
                    "deviation_cm": deviation,
                    "success": result,
                    "valid": deviation is not None and result is not None,
                    "image_reference": "DISPIMG" in padded[6],
                    "note": padded[7].strip(),
                }
            )
    return rows


def summarize(frame: list[dict]) -> dict:
    valid = [row for row in frame if row["valid"]]
    deviations = np.asarray([row["deviation_cm"] for row in valid], dtype=float)
    ok = np.asarray([bool(row["success"]) for row in valid])
    good, bad = deviations[ok], deviations[~ok]
    return {
        "planned": len(frame),
        "valid": len(valid),
        "missing": len(frame) - len(valid),
        "successes": int(ok.sum()),
        "failures": int((~ok).sum()),
        "success_rate": float(ok.mean()) if len(valid) else float("nan"),
        "mean_deviation_cm": float(deviations.mean()) if len(valid) else float("nan"),
        "median_deviation_cm": float(np.median(deviations)) if len(valid) else float("nan"),
        "max_deviation_cm": float(deviations.max()) if len(valid) else float("nan"),
        "success_deviation_min_cm": float(good.min()) if good.size else float("nan"),
        "success_deviation_max_cm": float(good.max()) if good.size else float("nan"),
        "success_deviation_mean_cm": float(good.mean()) if good.size else float("nan"),
        "failure_deviation_min_cm": float(bad.min()) if bad.size else float("nan"),
        "failure_deviation_max_cm": float(bad.max()) if bad.size else float("nan"),
        "failure_deviation_mean_cm": float(bad.mean()) if bad.size else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--figures", default=str(FIGURES))
    args = parser.parse_args()
    results, figures = Path(args.results), Path(args.figures)
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    trials = parse_trials(Path(args.data))
    valid = [row for row in trials if row["valid"]]
    assert [row["trial"] for row in trials if not row["valid"]] == ["G26"]

    summary_rows = []
    for region, _ in REGIONS:
        for condition, _ in CONDITIONS:
            summary_rows.append({"scope": "group", "region": region, "condition": condition, **summarize([r for r in trials if r["region"] == region and r["condition"] == condition])})
    for condition, _ in CONDITIONS:
        summary_rows.append({"scope": "condition", "region": "all", "condition": condition, **summarize([r for r in trials if r["condition"] == condition])})
    summary_rows.append({"scope": "overall", "region": "all", "condition": "all", **summarize(trials)})
    write_csv(results / "real_robot_summary.csv", summary_rows)

    failures = []
    for row in valid:
        if row["success"]:
            continue
        mode = "workspace_boundary_outlier" if row["deviation_cm"] >= OUTLIER_THRESHOLD_CM else "perception_or_calibration_miss"
        failures.append({"trial": row["trial"], "region": row["region"], "condition": row["condition"], "deviation_cm": row["deviation_cm"], "failure_mode": mode, "note": row["note"]})
    write_csv(results / "real_robot_failure_modes.csv", failures)
    write_csv(results / "real_robot_trials.csv", trials)

    ok = np.asarray([bool(r["success"]) for r in valid])
    dev = np.asarray([r["deviation_cm"] for r in valid])
    without = np.asarray([bool(r["success"]) for r in valid if r["condition"] == "without"])
    with_ = np.asarray([bool(r["success"]) for r in valid if r["condition"] == "with"])
    table = [[int(without.sum()), int((~without).sum())], [int(with_.sum()), int((~with_).sum())]]
    odds, p_value = stats.fisher_exact(table)
    modes = {}
    for failure in failures:
        modes[failure["failure_mode"]] = modes.get(failure["failure_mode"], 0) + 1
    extra = {
        "valid_records": len(valid),
        "missing_trials": [row["trial"] for row in trials if not row["valid"]],
        "image_references": [row["trial"] for row in trials if row["image_reference"]],
        "success_deviation_max_cm": float(dev[ok].max()),
        "failure_deviation_min_cm": float(dev[~ok].min()),
        "zero_overlap": bool(dev[ok].max() < dev[~ok].min()),
        "mann_whitney_p": float(stats.mannwhitneyu(dev[ok], dev[~ok], alternative="two-sided").pvalue),
        "fisher_without_vs_with": {"table": table, "odds_ratio": float(odds), "p_value": float(p_value)},
        "failure_modes": modes,
        "failure_mode_share": {mode: count / len(failures) for mode, count in modes.items()},
        "outlier_trials": [f["trial"] for f in failures if f["failure_mode"] == "workspace_boundary_outlier"],
    }
    import json

    (results / "real_robot_summary.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Markdown ----
    lines = [
        "# 实机抓取实验全量统计（有效记录 39 次，G26 记录缺失）",
        "",
        "数据来源：`real_robot_data/real_robot_40_trials.csv`，由 `experiments/analyze_real_robot_trials.py` 逐行计算。"
        f"原计划 4 区域 × 2 工况 × 5 次 = 40 次；有效记录 {extra['valid_records']} 次，{'、'.join('`' + t + '`' for t in extra['missing_trials'])} 的偏差与结果均为空，不计入任何统计，未做任何补填。",
        "",
        "## 1. 分区域 × 工况明细（8 组）",
        "",
        "| 区域 | 工况 | 计划 | 有效 | 成功 | 成功率 | 平均偏差 / cm | 中位偏差 / cm | 最大偏差 / cm |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"center": "中心", "left": "左侧", "right": "右侧", "edge": "边缘"}
    for row in summary_rows:
        if row["scope"] == "group":
            lines.append(
                f"| {names[row['region']]} | {'无扰动' if row['condition'] == 'without' else '有扰动'} | {row['planned']} | {row['valid']} | {row['successes']} | {row['success_rate'] * 100:.1f}% | "
                f"{row['mean_deviation_cm']:.2f} | {row['median_deviation_cm']:.2f} | {row['max_deviation_cm']:.1f} |"
            )
    lines += ["", "## 2. 按工况与总体", "", "| 汇总 | 有效 | 成功 | 成功率 | 平均偏差 / cm | 中位偏差 / cm | 成功样本偏差范围 / cm | 失败样本偏差范围 / cm |", "|---|---:|---:|---:|---:|---:|---|---|"]
    for row in summary_rows:
        if row["scope"] != "group":
            label = "全部有效样本" if row["scope"] == "overall" else ("无扰动合计" if row["condition"] == "without" else "有扰动合计")
            lines.append(
                f"| {label} | {row['valid']} | {row['successes']} | {row['success_rate'] * 100:.1f}% | {row['mean_deviation_cm']:.2f} | {row['median_deviation_cm']:.2f} | "
                f"{row['success_deviation_min_cm']:.1f}–{row['success_deviation_max_cm']:.1f}（均值 {row['success_deviation_mean_cm']:.2f}） | {row['failure_deviation_min_cm']:.1f}–{row['failure_deviation_max_cm']:.1f}（均值 {row['failure_deviation_mean_cm']:.2f}） |"
            )
    lines += [
        "",
        "## 3. 两类失效模式",
        "",
        f"{extra['valid_records']} 次有效记录中，成功样本的偏差范围为 {extra['success_deviation_max_cm']:.1f} cm 以内，失败样本不小于 {extra['failure_deviation_min_cm']:.1f} cm，"
        f"两类样本{'完全分离、无交叠' if extra['zero_overlap'] else '存在交叠'}。失败样本按偏差的自然断档（{OUTLIER_THRESHOLD_CM:.0f} cm）分为两类：",
        "",
        "| 失效模式 | 次数 | 占失败比例 | 样本 |",
        "|---|---:|---:|---|",
    ]
    for mode, count in modes.items():
        members = [f["trial"] for f in failures if f["failure_mode"] == mode]
        lines.append(f"| {MODE_LABELS[mode]} | {count} | {count / len(failures) * 100:.1f}% | {'、'.join(members)} |")
    lines += [
        "",
        f"## 4. 统计说明",
        "",
        f"- 无扰动 {table[0][0]}/{table[0][0] + table[0][1]} 对有扰动 {table[1][0]}/{table[1][0] + table[1][1]}：Fisher 精确检验 p = {p_value:.3f}（双侧），每组仅 4–5 次，该差异不具统计显著性，实机结果只用于可部署性与失效机理分析。",
        f"- 成功与失败样本的偏差分布：Mann–Whitney U 检验 p = {extra['mann_whitney_p']:.2e}（双侧）。",
        f"- 原始表格中带 DISPIMG 图片引用的记录：{'、'.join('`' + t + '`' for t in extra['image_references'])}（原 .xlsx 未归档，图片不可得）。",
        "",
    ]
    (results / "real_robot_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {results / 'real_robot_summary.csv'} and real_robot_summary.md/json, real_robot_trials.csv, real_robot_failure_modes.csv")
    plot_region_deviation(trials, figures / "real_robot_region_deviation.png")
    print(f"wrote {figures / 'real_robot_region_deviation.png'}")


REGION_NAMES = {"center": "Center", "left": "Left", "right": "Right", "edge": "Edge"}


def plot_region_deviation(trials: list[dict], path: Path) -> None:
    """Deviations of every valid trial by region and condition (left) and the success rate
    of each group (right). The shaded band is the empty range between the largest deviation
    of a successful trial and the smallest of a failed one."""
    groups = [(region, condition) for region, _ in REGIONS for condition, _ in CONDITIONS]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [2.3, 1]})
    rng = np.random.default_rng(0)
    for index, (region, condition) in enumerate(groups):
        rows = [row for row in trials if row["valid"] and row["region"] == region and row["condition"] == condition]
        deviations = np.asarray([row["deviation_cm"] for row in rows], dtype=float)
        ok = np.asarray([bool(row["success"]) for row in rows], dtype=bool)
        x = index + rng.uniform(-0.2, 0.2, len(rows))
        left.boxplot(deviations, positions=[index], widths=0.55, showfliers=False, patch_artist=True,
                     boxprops=dict(facecolor="#dfe6ec", edgecolor="#7a8a99"), whiskerprops=dict(color="#7a8a99"),
                     capprops=dict(color="#7a8a99"), medianprops=dict(color="#34495e"))
        left.scatter(x[ok], deviations[ok], s=34, c="#2a9d8f", edgecolors="white", linewidths=0.6, zorder=3,
                     label="success" if index == 0 else None)
        left.scatter(x[~ok], deviations[~ok], s=46, c="#e76f51", marker="x", linewidths=1.6, zorder=3,
                     label="failure" if index == 1 else None)
        outliers = sorted(
            ((row, px, py) for row, px, py in zip(rows, x, deviations) if not row["success"] and py >= OUTLIER_THRESHOLD_CM),
            key=lambda item: -item[2],
        )
        for order, (row, px, py) in enumerate(outliers):
            if index >= len(groups) - 2:
                dx, dy = (-0.55, 1.0) if order % 2 == 0 else (-0.65, -1.3)
                ha = "right"
            else:
                dx, dy = (0.15, 1.7) if order % 2 == 0 else (-1.25, 1.0)
                ha = "left"
            left.annotate(f"{row['trial']} ({py:.1f} cm)", xy=(px, py), xytext=(px + dx, py + dy), ha=ha,
                          fontsize=9, color="#b23a1e", arrowprops=dict(arrowstyle="-", color="#b23a1e", lw=0.8))

    success_max = max(row["deviation_cm"] for row in trials if row["valid"] and row["success"])
    failure_min = min(row["deviation_cm"] for row in trials if row["valid"] and not row["success"])
    left.axhspan(success_max, failure_min, color="#8d99ae", alpha=0.28, zorder=0)
    left.annotate(
        f"zero-overlap gap\n{success_max:.1f}-{failure_min:.1f} cm",
        xy=(-0.05, (success_max + failure_min) / 2.0),
        xytext=(-0.44, 5.4),
        ha="left", va="bottom", fontsize=8.8, color="#3d4a5c",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.2),
        arrowprops=dict(arrowstyle="-|>", color="#3d4a5c", lw=0.8, shrinkA=1, shrinkB=2),
    )
    left.axhline(success_max, color="#3d4a5c", ls="--", lw=0.9)
    left.axhline(failure_min, color="#3d4a5c", ls="--", lw=0.9)
    left.set_xticks(range(len(groups)))
    left.set_xticklabels([f"{REGION_NAMES[region]}\n{'w/o dist.' if condition == 'without' else 'w/ dist.'}" for region, condition in groups])
    left.set_ylabel("TCP deviation (cm)")
    left.set_title("Deviation of every valid trial by region and condition (n = 39)", fontsize=10)
    left.set_ylim(-0.8, 18.5)
    left.legend(loc="upper left", frameon=False)
    left.spines[["top", "right"]].set_visible(False)

    width = 0.36
    for offset, condition, color, label in ((-width / 2, "without", "#8ecae6", "w/o disturbance"), (width / 2, "with", "#219ebc", "w/ disturbance")):
        rates, counts = [], []
        for region, _ in REGIONS:
            rows = [row for row in trials if row["valid"] and row["region"] == region and row["condition"] == condition]
            rates.append(np.mean([bool(row["success"]) for row in rows]))
            counts.append(f"{sum(bool(row['success']) for row in rows)}/{len(rows)}")
        bars = right.bar(np.arange(len(REGIONS)) + offset, rates, width, color=color, label=label)
        right.bar_label(bars, labels=counts, fontsize=9, padding=2)
    right.set_xticks(range(len(REGIONS)))
    right.set_xticklabels([REGION_NAMES[region] for region, _ in REGIONS])
    right.set_ylim(0, 1.2)
    right.set_ylabel("success rate")
    right.set_title("Success rate per region (successes / valid trials)", fontsize=10)
    right.legend(loc="upper right", frameon=False, fontsize=9)
    right.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
