"""Independent check that docs/REVISED_PAPER_REPORT.md agrees with the data.

    python experiments/verify_report.py

Does not reuse the report's table code: the numbers are recomputed here from the raw
result files with separate pandas code and compared cell by cell with the tables of the
report. It also checks that the report is reproducible from its sources, that no placeholder
is left, that every table is well formed, and that no training script reads the test split.
Exit status is non-zero on the first failed check.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from build_report import DRAFT, REPORT, SOURCES, build, keep_from_draft
from common import DEFAULT_TEST_TARGETS, ROOT

RESULTS = ROOT / "results"
CHECKS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok)))
    print(f"[{'ok' if ok else 'FAILED'}] {name}" + (f" -- {detail}" if detail and not ok else ""))


def table_after(text: str, caption_prefix: str) -> list[list[str]]:
    """Cells of the Markdown table that follows a caption line."""
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(caption_prefix))
    first = next(index for index in range(start, len(lines)) if lines[index].startswith("|"))
    rows = []
    for line in lines[first + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def mean_std(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else float("nan")


def per_seed(episodes: pd.DataFrame, method: str, condition: str, family: str) -> pd.DataFrame:
    part = episodes[(episodes["method"] == method) & (episodes["condition"] == condition) & (episodes["checkpoint"] == "best")]
    rows = []
    for seed, frame in part.groupby("train_seed", dropna=False):
        error = frame["error_mm"].astype(float)
        ok = frame["success"].astype(bool)
        rows.append({"seed": seed, "sr": ok.mean(), "err": error.mean(), "succ": error[ok].mean() if ok.any() else np.nan,
                     "median": error.median(), "p90": error.quantile(0.9), "max": error.max()})
    return pd.DataFrame(rows)


def cell(values, digits: int, with_std: bool) -> str:
    mean, std = mean_std(values)
    return f"{mean:.{digits}f}" + (f" ± {std:.{digits}f}" if with_std else "")


def main() -> int:
    report = REPORT.read_text(encoding="utf-8")

    check("report has no unresolved placeholder", "{{" not in report and "}}" not in report)
    check("report is reproducible from docs/src and results/", build(write_files=False) == report)

    lines = report.splitlines()
    tables = 0
    malformed = []
    index = 0
    while index < len(lines):
        if lines[index].startswith("|") and index + 1 < len(lines) and re.match(r"^\|[-| :]+\|$", lines[index + 1]):
            tables += 1
            if index and lines[index - 1].strip():
                malformed.append(index + 1)
            width = lines[index].count("|")
            index += 1
            while index < len(lines) and lines[index].startswith("|"):
                if lines[index].count("|") != width:
                    malformed.append(index + 1)
                index += 1
        else:
            index += 1
    check(f"all {tables} tables are well formed", not malformed, f"lines {malformed}")

    # passages claimed to be unchanged must be in the report line for line
    kept = set()
    for source in SOURCES.glob("*.md"):
        kept.update(re.findall(r"\{\{keep:(.+?)\}\}", source.read_text(encoding="utf-8")))
    report_lines = set(line.strip() for line in lines)
    altered = []
    for reference in sorted(kept):
        for line in keep_from_draft(reference).splitlines():
            if line.strip() and line.strip() not in report_lines:
                altered.append((reference, line[:40]))
    check(f"{len(kept)} passages kept from the original draft are unchanged", not altered, str(altered[:3]))

    # ---- experiment A / B tables against a fresh recomputation from the episode log
    episodes = pd.read_csv(RESULTS / "suite_per_episode.csv", low_memory=False)
    main_rows = {(row[0], row[1]): row for row in table_after(report, "表4.9")}
    curve_rows = {row[0]: row for row in table_after(report, "表4.10")}
    conditions = {"无扰动（0×）": "clean", "复合扰动（0.5×）": "composite@0.5", "复合扰动（1.0×）": "composite@1.0",
                  "复合扰动（1.5×）": "composite@1.5", "复合扰动（2.0×）": "composite@2.0"}
    learned = ["Same-Task CEM w/o Dist.", "Same-Task CEM w/ Dist.", "PPO w/o Dist.", "PPO w/ Dist."]
    baselines = ["Original", "Numerical Opt."]
    mismatches = []
    compared = 0
    for method in learned + baselines:
        with_std = method in learned
        for label, condition in conditions.items():
            stats = per_seed(episodes, method, condition, "x")
            expected_rate = cell(stats["sr"] * 100, 1, with_std)
            expected_error = cell(stats["err"], 2 if condition in ("clean", "composite@1.0") else 1, with_std)
            main = main_rows.get((method, label))
            # table 4.10 has one row per method: the success rates are cells 1 to 5
            curve = curve_rows.get(method)
            curve_rate = None if curve is None else curve[1 + list(conditions).index(label)]
            if condition in ("clean", "composite@1.0"):
                compared += 1
                if main is None or main[2] != expected_rate or main[3] != expected_error:
                    mismatches.append(("表4.9", method, label, None if main is None else (main[2], main[3]), (expected_rate, expected_error)))
            compared += 1
            if method not in curve_rows:  # table 4.10 and figure 4.7 show five methods, Numerical Opt. is not one of them
                continue
            if curve_rate != expected_rate:
                mismatches.append(("表4.10", method, label, curve_rate, expected_rate))
    compared -= sum(1 for method in baselines if method not in curve_rows) * len(conditions)
    check(f"tables 4.9 / 4.10: {compared} cells recomputed from suite_per_episode.csv", not mismatches, str(mismatches[:3]))

    # per training seed, quoted in section 4.4
    for method, seeds in (("PPO w/o Dist.", "100.0、100.0、100.0"), ("PPO w/ Dist.", "100.0、96.0、100.0"),
                          ("Same-Task CEM w/o Dist.", "100.0、61.0、81.0"), ("Same-Task CEM w/ Dist.", "90.0、57.0、51.0")):
        stats = per_seed(episodes, method, "clean", "x").sort_values("seed")
        check(f"per-seed clean success rate of {method}", "、".join(f"{value * 100:.1f}" for value in stats["sr"]) == seeds)

    # every policy faced the same episodes: one row per (eval seed, target) and condition
    duplicates = episodes.duplicated(subset=["method", "checkpoint", "variant", "train_seed", "condition", "eval_seed", "target_id"]).sum()
    check("no duplicated (policy, condition, eval seed, target) episode", duplicates == 0, f"{duplicates} duplicates")
    counts = episodes[(episodes["checkpoint"] == "best") & episodes["method"].isin(learned + baselines)].groupby(["method", "condition"]).size()
    wrong = []
    for (method, condition), value in counts.items():
        expected = (100 if condition == "clean" else 300) * (1 if method in baselines else 3)
        if value != expected:
            wrong.append((method, condition, int(value), expected))
    check("each policy has 100 (clean) or 3 x 300 (disturbed) test episodes per condition; baselines a third",
          not wrong, str(wrong[:3]))

    # ---- tables 4.12 & B.2 (1.0x and 1.5x single-source vs composite ablation)
    ablation_specs = (
        ("表4.12", ["clean", "visual@1.0", "joint_zero_offset@1.0", "link_length_error@1.0", "exec_noise@1.0", "composite@1.0"]),
        ("表B.2", ["visual@1.5", "joint_zero_offset@1.5", "link_length_error@1.5", "exec_noise@1.5", "composite@1.5"]),
    )
    for caption, conds in ablation_specs:
        rows_map = {row[0]: row for row in table_after(report, caption)}
        ab_bad = []
        ab_cells = 0
        for method in ["Original"] + learned:
            with_std = method in learned
            row = rows_map.get(method)
            expected_rates, expected_errs = [], []
            for cond in conds:
                stats = per_seed(episodes, method, cond, "x")
                expected_rates.append(cell(stats["sr"] * 100, 1, with_std))
                expected_errs.append(cell(stats["err"], 1, with_std))
                ab_cells += 2
            expected_all = expected_rates + expected_errs
            if row is None or row[1:] != expected_all:
                ab_bad.append((method, None if row is None else row[1:], expected_all))
        check(f"{caption}: {ab_cells} cells recomputed from suite_per_episode.csv", not ab_bad, str(ab_bad[:2]))

    # ---- table 4.13 (failure cause breakdown from suite_per_episode.csv)
    fail_rows = {(row[0], row[1]): row for row in table_after(report, "表4.13")}
    fail_cats = [
        "joint_limit_reachability",
        "transient_overshoot_or_oscillation",
        "steady_state_bias",
        "slow_convergence_timeout",
        "divergence",
    ]
    fail_bad = []
    fail_cells = 0
    for method in learned:
        for scale in (0.0, 1.0, 1.5, 2.0):
            cond = "clean" if scale == 0.0 else f"composite@{scale:.1f}"
            part = episodes[(episodes["checkpoint"] == "best") & (episodes["method"] == method) & (episodes["condition"] == cond)]
            seeds = part.groupby("train_seed", dropna=False)
            fail_rate = seeds.apply(lambda g: (~g["success"].astype(bool)).mean() * 100, include_groups=False).mean()
            expected = [f"{fail_rate:.1f}"]
            for cat in fail_cats:
                share = seeds.apply(
                    lambda g, c=cat: ((~g["success"].astype(bool)) & (g["failure_category"] == c)).mean() * 100,
                    include_groups=False,
                ).mean()
                expected.append(f"{share:.1f}")
            fail_cells += len(expected)
            row = fail_rows.get((method, f"{scale:g}×"))
            if row is None or row[2:8] != expected:
                fail_bad.append((method, cond, None if row is None else row[2:8], expected))
    check(f"table 4.13: {fail_cells} cells recomputed from suite_per_episode.csv", not fail_bad, str(fail_bad[:2]))

    # ---- table 4.14 (workspace region success under composite disturbance)
    reg_rows = {(row[0], row[1]): row for row in table_after(report, "表4.14")}
    region_cn = {"center": "中心区", "left": "左侧区", "right": "右侧区", "edge": "边缘区"}
    reg_bad = []
    reg_cells = 0
    for method in learned:
        for region_key, region_name in region_cn.items():
            rates, errs = [], []
            for scale in (0.0, 1.0, 1.5, 2.0):
                cond = "clean" if scale == 0.0 else f"composite@{scale:.1f}"
                part = episodes[
                    (episodes["checkpoint"] == "best")
                    & (episodes["method"] == method)
                    & (episodes["target_region"] == region_key)
                    & (episodes["condition"] == cond)
                ]
                seeds = part.groupby("train_seed", dropna=False)
                sr = seeds["success"].apply(lambda s: s.astype(bool).mean() * 100).mean()
                err = seeds["error_mm"].apply(lambda s: s.astype(float).mean()).mean()
                rates.append(f"{sr:.1f}")
                errs.append(f"{err:.1f}")
                reg_cells += 2
            expected = rates + errs
            row = reg_rows.get((method, region_name))
            if row is None or row[2:10] != expected:
                reg_bad.append((method, region_name, None if row is None else row[2:10], expected))
    check(f"table 4.14: {reg_cells} cells recomputed from suite_per_episode.csv", not reg_bad, str(reg_bad[:2]))

    # ---- per-chapter figure captions are sequentially numbered 1..N without gaps or duplicates
    fig_by_chap: dict[int, list[int]] = {}
    for match in re.finditer(r"^\[图(\d+)\.(\d+)\s", report, re.MULTILINE):
        fig_by_chap.setdefault(int(match.group(1)), []).append(int(match.group(2)))
    bad_figs = {chap: nums for chap, nums in fig_by_chap.items() if nums != list(range(1, len(nums) + 1))}
    check("figure captions are sequentially numbered within each chapter", not bad_figs, str(bad_figs))

    # ---- real robot records against a plain re-count of the raw sheet
    raw = RESULTS.parent.parent / "real_robot_data" / "real_robot_40_trials.csv"
    valid, success = [], []
    groups = {}
    with raw.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if len(row) < 4 or not re.fullmatch(r"G\d+", row[0].strip()):
                continue
            if row[2].strip() and row[3].strip():
                deviation, result = float(row[2]), int(row[3])
                valid.append(deviation)
                success.append(result == 1)
                groups.setdefault(row[1].strip(), []).append((deviation, result == 1))
    real_rows = {row[0] + row[1]: row for row in table_after(report, "表5.5")}
    names = {"中心": "中心", "右侧": "右侧", "左侧": "左侧", "边缘": "边缘"}
    bad = []
    for group, trials in groups.items():
        region = next(value for key, value in names.items() if group.startswith(key))
        condition = "无扰动" if group.endswith("无扰动") else "有扰动"
        deviations = np.asarray([item[0] for item in trials])
        ok = np.asarray([item[1] for item in trials])
        row = real_rows.get(region + condition)
        expected = [str(len(trials)), str(int(ok.sum())), f"{ok.mean() * 100:.1f}%", f"{deviations.mean():.2f}", f"{np.median(deviations):.2f}", f"{deviations.max():.1f}"]
        if row is None or row[3:9] != expected:
            bad.append((group, None if row is None else row[3:9], expected))
    check("table 5.5: 8 groups re-counted from real_robot_40_trials.csv", not bad, str(bad[:2]))
    sheet = [row for row in csv.reader(raw.open("r", newline="", encoding="utf-8-sig")) if len(row) >= 4 and re.fullmatch(r"G\d+", row[0].strip())]
    missing = [row[0].strip() for row in sheet if not (row[2].strip() and row[3].strip())]
    check("real robot: 40 trial ids, 39 valid records, 23 successes, G26 is the only missing record",
          len(sheet) == 40 and len(valid) == 39 and sum(success) == 23 and missing == ["G26"], f"{len(sheet)} ids, {len(valid)} valid, {sum(success)} successes, missing {missing}")
    check("real robot: successful deviations <= 3.0 cm, failed deviations >= 3.5 cm",
          max(value for value, ok in zip(valid, success) if ok) <= 3.0 and min(value for value, ok in zip(valid, success) if not ok) >= 3.5)
    check("report quotes 59.0% (23/39)", "59.0%（23/39）" in report and f"{sum(success) / len(valid) * 100:.1f}" == "59.0")

    # ---- the test split is read by the evaluation scripts only
    readers = []
    for name in ("ppo_training.py", "train_ppo_no_disturbance.py", "train_ppo_with_disturbance.py", "validation.py",
                 "train_cem_reaching.py", "train_numeric_optimization.py", "train_dsc_ppo.py"):
        text = (ROOT / "experiments" / name).read_text(encoding="utf-8")
        if re.search(r"DEFAULT_TEST_TARGETS|test_targets_100|test_targets\.csv", text):
            readers.append(name)
    check("none of the seven training / search / selection scripts mentions the test split", not readers, str(readers))

    # ---- the environment is the legacy one when no scale is given
    audit = __import__("json").loads((RESULTS / "environment_audit.json").read_text(encoding="utf-8"))
    equivalence = audit["legacy_equivalence"]
    check("upgraded environment equals the handoff environment step by step (legacy arguments)",
          all(item["identical"] for item in equivalence.values()))
    reach = audit["reachability"]
    check("all 360 targets reachable inside the joint limits",
          sum(item["status"].get("interior", 0) for item in reach["by_split"].values()) == 360
          and sum(item["status"].get("unreachable", 0) for item in reach["by_split"].values()) == 0)

    # ---- the original draft is still there for the kept passages
    check("original draft present for comparison", DRAFT.exists() and len(DRAFT.read_text(encoding="utf-8")) > 30_000)

    failed = [name for name, ok in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
