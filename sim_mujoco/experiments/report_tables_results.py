"""Result tables of the revised report (experiments A-E and the supplementary checks).

Companion of report_tables.py: same helpers, same convention of mean and sample standard
deviation over the three training seeds, pooled over the evaluation seeds.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import DISTURBANCE_SCALES, TRAIN_SEEDS
from report_tables import (
    CEM,
    CONDITION_CN,
    FAILURE_CN,
    FAILURE_ORDER,
    LEARNED,
    METHOD_ORDER,
    PPO,
    RESULTS,
    SOURCE_CN,
    SWEEP,
    fixed,
    load,
    mm,
    minus,
    pct,
    pick,
    pm,
    table,
    thousands,
)

# the failure statistics use the scales of the ablation (0.5x only belongs to the curve)
FAILURE_SCALES = (0.0, 1.0, 1.5, 2.0)
REGION_CN = {"center": "中心区", "left": "左侧区", "right": "右侧区", "edge": "边缘区"}
ABLATION_AT_1 = ["clean", "visual@1.0", "joint_zero_offset@1.0", "link_length_error@1.0", "exec_noise@1.0", "composite@1.0"]
ABLATION_CN = {
    "clean": "无扰动",
    "visual@1.0": "仅视觉观测噪声",
    "joint_zero_offset@1.0": "仅关节零位偏差",
    "link_length_error@1.0": "仅连杆长度误差",
    "exec_noise@1.0": "仅执行与初始位形噪声",
    "composite@1.0": "复合扰动（全部）",
}


def condition_cn(condition: str) -> str:
    if condition == "clean":
        return "无扰动（0×）"
    if condition.startswith("composite@"):
        return f"复合扰动（{float(condition.split('@')[1]):.1f}×）"
    return f"{SOURCE_CN[condition.split('@')[0]]}（{float(condition.split('@')[1]):.1f}×）"


def table_main() -> str:
    """Experiment A: every method at 0x and 1.0x."""
    frame = load("main_baseline_comparison.csv")
    rows = []
    for method in METHOD_ORDER:
        for condition in ("clean", "composite@1.0"):
            row = pick(frame, method, condition)
            rows.append((
                method, CONDITION_CN[condition],
                pm(row["success_rate"], row["success_rate_std"], lambda v: pct(v)),
                pm(row["mean_error_mm"], row["mean_error_mm_std"], lambda v: mm(v)),
                mm(row["mean_success_error_mm"]),
                mm(row["median_error_mm"]),
                mm(row["p90_error_mm"]),
                mm(row["max_error_mm"], 1),
            ))
    return table(["方法", "测试工况", "成功率 / %", "全样本平均误差 / mm", "成功样本平均误差 / mm", "中位误差 / mm", "P90 误差 / mm", "最大误差 / mm"], rows)


def table_budget() -> str:
    """Experiment E: what a shorter training budget would have produced (test split)."""
    frame = load("training_budget_snapshots.csv")
    rows = []
    for variant, label in (("no_disturbance", "PPO w/o Dist."), ("with_disturbance", "PPO w/ Dist.")):
        for step in (100_000, 200_000, 300_000, 400_000):
            part = frame[(frame["variant"] == variant) & (frame["budget_label"] == step)].set_index("condition")
            cells = []
            for condition in ("clean", "composite@1.0", "composite@2.0"):
                cells += [pm(part.loc[condition, "success_rate"], part.loc[condition, "success_rate_std"], lambda v: pct(v)),
                          mm(part.loc[condition, "mean_error_mm"], 1)]
            rows.append((label, f"{step // 1000}k", *cells))
    return table(["方法", "训练步数", "无扰动：成功率 / %", "误差 / mm", "1.0×：成功率 / %", "误差 / mm", "2.0×：成功率 / %", "误差 / mm"], rows)


def table_curves() -> str:
    """Experiment B: success rate and mean error against the disturbance scale."""
    frame = load("robustness_curve_summary.csv")
    rows = []
    for method in ["Original"] + CEM + PPO:
        rates, errors = [], []
        for condition in SWEEP:
            row = pick(frame, method, condition)
            rates.append(pm(row["success_rate"], row["success_rate_std"], lambda v: pct(v)))
            errors.append(pm(row["mean_error_mm"], row["mean_error_mm_std"], lambda v: mm(v, 1)))
        rows.append((method, *rates, *errors))
    scales = [f"{scale:g}×" for scale in DISTURBANCE_SCALES]
    return table(["方法", *(f"成功率 / %（{scale}）" for scale in scales), *(f"平均误差 / mm（{scale}）" for scale in scales)], rows)


def paired_summary() -> pd.DataFrame:
    """Disturbance-trained minus disturbance-free policy, averaged over the training seeds."""
    frame = load("paired_comparison.csv")
    order = SWEEP + [f"{name}@1.0" for name in ("visual", "joint_zero_offset", "link_length_error", "exec_noise")]
    rows = []
    for family in ("ppo", "cem"):
        for condition in order:
            part = frame[(frame["family"] == family) & (frame["condition"] == condition)]
            if part.empty:
                continue
            rows.append({
                "family": family,
                "condition": condition,
                "without": part["success_rate_without"].mean(),
                "with_rate": part["success_rate_with"].mean(),
                "delta": part["success_rate_delta"].mean(),
                "delta_min": part["success_rate_delta"].min(),
                "delta_max": part["success_rate_delta"].max(),
                "err_without": part["mean_error_without_mm"].mean(),
                "err_with": part["mean_error_with_mm"].mean(),
                "only_with": int(part["only_with_success"].sum()),
                "only_without": int(part["only_without_success"].sum()),
                "episodes": int(part["episodes"].sum()),
            })
    return pd.DataFrame(rows)


def table_paired() -> str:
    frame = paired_summary()
    rows = []
    for family, label in (("ppo", "PPO"), ("cem", "Same-Task CEM")):
        for row in frame[frame["family"] == family].itertuples():
            rows.append((
                label, condition_cn(row.condition),
                pct(row.without), pct(row.with_rate), pct(row.delta),
                f"{pct(row.delta_min)} ~ {pct(row.delta_max)}",
                row.only_with, row.only_without,
                f"{mm(row.err_without, 1)} → {mm(row.err_with, 1)}",
            ))
    return table(["方法族", "测试工况", "w/o Dist. 成功率 / %", "w/ Dist. 成功率 / %", "平均差值 / 百分点", "各种子差值范围", "仅 w/ 成功的配对数", "仅 w/o 成功的配对数", "平均误差 / mm（w/o → w/）"], rows)


def table_ablation(conditions=ABLATION_AT_1, title_conditions=None) -> str:
    """Experiment C: one disturbance source at a time against the composite."""
    frame = load("single_vs_composite_ablation.csv")
    rows = []
    for method in ["Original"] + CEM + PPO:
        rates, errors = [], []
        for condition in conditions:
            row = pick(frame, method, condition)
            rates.append(pm(row["success_rate"], row["success_rate_std"], lambda v: pct(v)))
            errors.append(pm(row["mean_error_mm"], row["mean_error_mm_std"], lambda v: mm(v, 1)))
        rows.append((method, *rates, *errors))
    names = [(title_conditions or ABLATION_CN)[condition] for condition in conditions]
    return table(["方法", *(f"成功率 / %（{name}）" for name in names), *(f"平均误差 / mm（{name}）" for name in names)], rows)


def failure_summary() -> pd.DataFrame:
    frame = load("failure_breakdown.csv")
    rows = []
    for method in LEARNED:
        for scale in FAILURE_SCALES:
            part = frame[(frame["method"] == method) & np.isclose(frame["scale"], scale)].set_index("failure_category")
            row = {"method": method, "scale": scale, "failure_rate": part["failures_per_seed"].sum() / part["episodes_per_seed"].sum()}
            for category in FAILURE_ORDER:
                row[category] = float(part.loc[category, "share_of_episodes"]) if category in part.index else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def table_failure() -> str:
    frame = failure_summary()
    rows = []
    for method in LEARNED:
        for scale in FAILURE_SCALES:
            row = frame[(frame["method"] == method) & np.isclose(frame["scale"], scale)].iloc[0]
            rows.append((method, f"{scale:g}×", pct(row["failure_rate"]), *(pct(row[category]) for category in FAILURE_ORDER)))
    return table(["方法", "复合扰动倍率", "失败回合占比 / %", *(FAILURE_CN[category] for category in FAILURE_ORDER)], rows)


def table_region(scales=(0.0, 1.0, 1.5, 2.0)) -> str:
    frame = load("region_success.csv")
    rows = []
    for method in LEARNED:
        for region in ("center", "left", "right", "edge"):
            found = [
                frame[
                    (frame["method"] == method)
                    & (frame["region"] == region)
                    & (frame["condition"] == ("clean" if scale == 0.0 else f"composite@{scale:.1f}"))
                ].iloc[0]
                for scale in scales
            ]
            rows.append((method, REGION_CN[region], *(pct(row["success_rate"]) for row in found), *(mm(row["mean_error_mm"], 1) for row in found)))
    names = [f"{scale:g}×" for scale in scales]
    return table(["方法", "区域", *(f"成功率 / %（{name}）" for name in names), *(f"误差 / mm（{name}）" for name in names)], rows)


def table_checkpoint() -> str:
    frame = load("checkpoint_sensitivity.csv")
    frame = frame[frame["checkpoint"].isin(["best", "alternate", "final"])]
    names = {"best": "选定规则（训练分布）", "alternate": "另一验证条件择优", "final": "训练结束时的最终策略"}
    rows = []
    for method in CEM + PPO:
        for checkpoint in ("best", "alternate", "final"):
            cells = []
            for condition in ("clean", "composite@1.0"):
                row = frame[(frame["method"] == method) & (frame["checkpoint"] == checkpoint) & (frame["condition"] == condition)].iloc[0]
                cells += [pm(row["success_rate"], row["success_rate_std"], lambda v: pct(v)), mm(row["mean_error_mm"], 1)]
            rows.append((method, names[checkpoint], *cells))
    return table(["方法", "检查点", "无扰动：成功率 / %", "误差 / mm", "1.0×：成功率 / %", "误差 / mm"], rows)


def table_cem_configuration() -> str:
    # "@" is not allowed in itertuples() attribute names, so the columns get plain names first
    frame = load("cem_configuration_sensitivity.csv").rename(columns={
        "test_composite@1.0_success_rate": "test_composite_success_rate",
        "test_composite@1.0_success_rate_std": "test_composite_success_rate_std",
    })
    rows = []
    for row in frame.itertuples():
        describe = (
            f"{'全观测' if row.features == 'full' else '仅跟踪误差'}线性策略，{row.policy_parameters} 参数；"
            f"种群 {row.population_size} × 每候选 {row.train_batch_size} 回合"
            + ("" if row.smoothing_old_share == 0 else f"，保留旧分布 {row.smoothing_old_share:.0%}")
        )
        rows.append((
            "无扰动训练" if row.variant == "no_disturbance" else "1.0× 扰动训练", describe, row.seeds, str(row.generations).replace("-", "–"),
            pm(row.validation_success_rate, row.validation_success_rate_std, lambda v: pct(v)), mm(row.validation_mean_error_mm, 1),
            pm(row.test_clean_success_rate, row.test_clean_success_rate_std, lambda v: pct(v)),
            pm(row.test_composite_success_rate, row.test_composite_success_rate_std, lambda v: pct(v)),
        ))
    return table(["训练工况", "配置", "种子数", "代数", "验证成功率 / %", "验证误差 / mm", "测试成功率 / %（无扰动）", "测试成功率 / %（1.0×）"], rows)


def table_legacy() -> str:
    """The handoff pipeline re-run with its own scripts (isolated copy), 100k steps."""
    frame = pd.read_csv(RESULTS / "legacy_pipeline_rerun" / "baseline_ablation_summary.csv")
    rows = []
    for row in frame.itertuples():
        rows.append((row.method, pct(row.success_rate), mm(row.mean_error_mm), mm(row.median_error_mm), mm(row.p90_error_mm), mm(row.max_error_mm)))
    return table(["方法", "成功率 / %", "平均误差 / mm", "中位误差 / mm", "P90 误差 / mm", "最大误差 / mm"], rows)


def table_extended_budget() -> str:
    """Single seed trained to 800k steps: test success rate of every snapshot from 300k on."""
    frame = load("extended_budget_snapshots.csv")
    names = {"PPO w/o Dist.": "no_disturbance", "PPO w/ Dist.": "with_disturbance"}
    conditions = (("clean", "无扰动"), ("composite@1.0", "1.0×"), ("composite@2.0", "2.0×"))
    rows = []
    for label, variant in names.items():
        for step in range(300_000, 800_001, 100_000):
            found = [frame[(frame["variant"] == variant) & (frame["condition"] == condition) & (frame["train_env_steps"] == step)].iloc[0] for condition, _ in conditions]
            rows.append((label, f"{step // 1000}k", *(pct(row["success_rate"]) for row in found), *(mm(row["mean_error_mm"], 1) for row in found)))
    return table(["方法", "训练步数", *(f"成功率 / %（{label}）" for _, label in conditions), *(f"误差 / mm（{label}）" for _, label in conditions)], rows)

