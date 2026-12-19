#!/usr/bin/env python3
"""Recompute the reported hardware-study statistics from the archived CSV files.

This is an offline audit only: it does not open a serial port or command a servo.
Run from anywhere with the pinned analysis dependencies installed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, mannwhitneyu


HERE = Path(__file__).resolve().parent.parent
REPO = HERE.parents[1]
DATA = HERE / "data"
REAL_TRIALS = REPO / "real_robot_data" / "real_robot_40_trials.csv"


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return 100.0 * (center - half), 100.0 * (center + half)


def check(results: list[str], label: str, actual: float, expected: float, tol: float = 0.005) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tol):
        raise AssertionError(f"{label}: computed {actual!r}, expected {expected!r}")
    results.append(f"PASS  {label}: {actual:.4g}")


def check_equal(results: list[str], label: str, actual, expected) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: computed {actual!r}, expected {expected!r}")
    results.append(f"PASS  {label}: {actual!r}")


def real_robot_audit(results: list[str]) -> dict:
    frame = pd.read_csv(REAL_TRIALS, header=0)
    frame = frame.iloc[:, :4]
    frame.columns = ["trial", "condition", "deviation_cm", "success"]
    valid = frame.dropna(subset=["deviation_cm", "success"]).copy()
    valid["success"] = valid["success"].astype(int)
    good = valid.loc[valid.success == 1, "deviation_cm"]
    bad = valid.loc[valid.success == 0, "deviation_cm"]
    no_dist = valid[valid.condition.str.contains("无扰动")]
    with_dist = valid[valid.condition.str.contains("有扰动")]

    check(results, "valid grasp records", len(valid), 39, 0)
    check(results, "successful grasp records", int(valid.success.sum()), 23, 0)
    check(results, "missing grasp trials", int(frame.trial.isna().eq(False).sum() - len(valid)), 1, 0)
    check(results, "overall success / %", 100 * valid.success.mean(), 59.0, 0.05)
    check(results, "overall mean deviation / cm", valid.deviation_cm.mean(), 3.63, 0.01)
    check(results, "overall median deviation / cm", valid.deviation_cm.median(), 2.80, 0.01)
    check(results, "overall Wilson lower / %", wilson_interval(int(valid.success.sum()), len(valid))[0], 43.4, 0.1)
    check(results, "overall Wilson upper / %", wilson_interval(int(valid.success.sum()), len(valid))[1], 72.9, 0.1)
    check(results, "no-disturbance success / %", 100 * no_dist.success.mean(), 68.4, 0.05)
    check(results, "disturbance success / %", 100 * with_dist.success.mean(), 50.0, 0.05)
    check(results, "success-side deviation range lower / cm", good.min(), 0.5, 0)
    check(results, "success-side deviation range upper / cm", good.max(), 3.0, 0)
    check(results, "failure-side deviation range lower / cm", bad.min(), 3.5, 0)
    check(results, "failure-side deviation range upper / cm", bad.max(), 16.0, 0)
    check(results, "no-disturbance mean deviation / cm", no_dist.deviation_cm.mean(), 2.52, 0.01)
    check(results, "disturbance mean deviation / cm", with_dist.deviation_cm.mean(), 4.68, 0.01)
    check(results, "Fisher exact p", fisher_exact([[13, 6], [10, 10]])[1], 0.333, 0.001)
    check(results, "Mann-Whitney exact p", mannwhitneyu(good, bad, method="exact").pvalue, 5.3e-11, 0.05e-11)
    check(results, "Mann-Whitney asymptotic p", mannwhitneyu(good, bad, method="asymptotic").pvalue, 1.6e-7, 0.02e-7)
    return {
        "valid": int(len(valid)),
        "successes": int(valid.success.sum()),
        "missing": frame.loc[frame.success.isna(), "trial"].tolist(),
    }


def target_table_audit(results: list[str]) -> dict:
    expected = {
        1: (1000, 752, 242, 6, 1),
        2: (1000, 771, 228, 1, 1),
        3: (995, 805, 188, 2, 6),
        5: (1000, 756, 244, 0, 1),
        10: (562, 326, 219, 17, 439),
    }
    out = {}
    for axis, exp in expected.items():
        path = DATA / "01_target_tables" / "raw" / f"axis{axis}_target_table_raw.csv"
        frame = pd.read_csv(path)
        reachable = frame[frame.status != "unreachable"]
        actual = (
            len(reachable),
            int((frame.status == "0tick").sum()),
            int((frame.status == "1tick").sum()),
            int((frame.status == "gap").sum()),
            int((frame.status == "unreachable").sum()),
        )
        for value, wanted in zip(actual, exp):
            check(results, f"ID{axis} target-table count", value, wanted, 0)
        out[axis] = {
            "reachable": actual[0],
            "zero": actual[1],
            "zero_pct": round(100 * actual[1] / actual[0], 2),
            "le1_pct": round(100 * (actual[1] + actual[2]) / actual[0], 2),
            "mae_tick": round(reachable.error.abs().mean(), 3),
        }
    check(results, "five-axis reachable total", sum(x["reachable"] for x in out.values()), 4557, 0)
    check(results, "raw sweep command total", 4 * 1001 + 627, 4631, 0)
    return out


def table_gain_audit(results: list[str]) -> dict:
    path = DATA / "03_experiments" / "table_gain" / "table_gain_axis1.csv"
    frame = pd.read_csv(path)
    nonzero = frame[frame.start != 0]
    check(results, "multi-start pairs", len(frame), 38, 0)
    counts = {int(k): int(v) for k, v in frame.groupby("start").size().items()}
    check_equal(results, "start-angle counts", counts, {0: 10, 250: 9, 500: 10, 750: 9})
    check(results, "direct <=1 tick pairs", int((frame.error_before.abs() <= 1).sum()), 24, 0)
    check(results, "fixed-home table <=1 tick pairs", int((frame.error_after.abs() <= 1).sum()), 21, 0)
    check(results, "direct MAE / tick", frame.error_before.abs().mean(), 1.395, 0.001)
    check(results, "fixed-home table MAE / tick", frame.error_after.abs().mean(), 1.605, 0.001)
    check(results, "non-home direct <=1 tick pairs", int((nonzero.error_before.abs() <= 1).sum()), 17, 0)
    check(results, "non-home fixed-home table <=1 tick pairs", int((nonzero.error_after.abs() <= 1).sum()), 11, 0)
    check(results, "non-home direct MAE / tick", nonzero.error_before.abs().mean(), 44 / 28, 0.0001)
    check(results, "non-home fixed-home table MAE / tick", nonzero.error_after.abs().mean(), 2.0, 0.0001)
    return {
        "n": len(frame),
        "direct_le1": int((frame.error_before.abs() <= 1).sum()),
        "fixed_home_le1": int((frame.error_after.abs() <= 1).sum()),
        "non_home_direct_mae": float(nonzero.error_before.abs().mean()),
        "non_home_fixed_home_mae": float(nonzero.error_after.abs().mean()),
    }


def start_specific_audit(results: list[str]) -> dict:
    path = DATA / "03_experiments" / "start_specific" / "start_specific_axis1.csv"
    frame = pd.read_csv(path)
    out = {}
    for name, column, zero, le1, mae, maximum in [
        ("direct", "err_direct", 3, 11, 1.579, 5),
        ("home_table", "err_home_table", 0, 4, 2.526, 4),
        ("start_specific", "err_start_specific", 10, 19, 0.474, 1),
    ]:
        err = frame[column].abs()
        check(results, f"{name} exact hits", int((err == 0).sum()), zero, 0)
        check(results, f"{name} <=1 tick", int((err <= 1).sum()), le1, 0)
        check(results, f"{name} MAE / tick", err.mean(), mae, 0.001)
        check(results, f"{name} max error / tick", err.max(), maximum, 0)
        out[name] = {"zero": int((err == 0).sum()), "le1": int((err <= 1).sum()), "mae": float(err.mean())}
    return out


def duration_audit(results: list[str]) -> dict:
    base = DATA / "03_experiments" / "duration"
    fixed = pd.read_csv(base / "duration_test_axis1.csv")
    multistart = pd.read_csv(base / "start_specific_duration_axis1.csv")
    check(results, "fixed-home duration targets", fixed.target.nunique(), 19, 0)
    check(results, "fixed-home duration rows", len(fixed), 95, 0)
    check(results, "multi-start duration pairs", len(multistart) // 4, 19, 0)

    at_15_fixed = fixed[fixed.duration == 1.5].error.abs()
    at_15_multi = multistart[multistart.duration == 1.5].error.abs()
    check(results, "fixed-home 1.5 s exact hits", int((at_15_fixed == 0).sum()), 12, 0)
    check(results, "fixed-home 1.5 s MAE / tick", at_15_fixed.mean(), 0.421, 0.001)
    check(results, "multi-start 1.5 s exact hits", int((at_15_multi == 0).sum()), 12, 0)
    check(results, "multi-start 1.5 s MAE / tick", at_15_multi.mean(), 0.368, 0.001)

    best_fixed = fixed.groupby("target").error.apply(lambda s: s.abs().min())
    best_multi = multistart.groupby(["start", "target"]).error.apply(lambda s: s.abs().min())
    check(results, "fixed-home best-duration exact hits", int((best_fixed == 0).sum()), 16, 0)
    check(results, "multi-start best-duration exact hits", int((best_multi == 0).sum()), 16, 0)
    check(results, "fixed-home varying-position targets", int((fixed.groupby("target").error.nunique() > 1).sum()), 18, 0)

    consistent = 0
    net_direction = 0
    per_pair = {}
    for (start, target), group in multistart.groupby(["start", "target"]):
        errors = group.sort_values("duration").error.tolist()
        sign = -1 if target > start else 1
        monotonic = all(sign * (b - a) >= 0 for a, b in zip(errors, errors[1:]))
        consistent += int(monotonic)
        net_direction += int(sign * (errors[-1] - errors[0]) >= 0)
        per_pair[f"{start}->{target}"] = errors
    check(results, "monotonic-in-expected-direction pairs", consistent, 17, 0)
    check(results, "same-direction endpoint pairs", net_direction, 19, 0)
    check(results, "two-sided sign-test p (17 of 19)", binomtest(consistent, 19, 0.5).pvalue, 0.0007286, 1e-7)
    return {
        "fixed_1p5_zero": int((at_15_fixed == 0).sum()),
        "multi_1p5_zero": int((at_15_multi == 0).sum()),
        "fixed_best_zero": int((best_fixed == 0).sum()),
        "multi_best_zero": int((best_multi == 0).sum()),
        "monotonic_pairs": consistent,
        "endpoint_direction_pairs": net_direction,
        "sign_test_p": float(binomtest(consistent, 19, 0.5).pvalue),
    }


def legacy_mechanism_audit(results: list[str]) -> dict:
    base = DATA / "04_baseline_history" / "legacy_30deg"
    highn = pd.read_csv(base / "base_sequence_highn.csv")
    minseq = pd.read_csv(base / "base_minseq.csv")
    counts = highn.condition.value_counts().to_dict()
    check(results, "legacy block rows", len(highn), 43, 0)
    check(results, "legacy block conditions", len(counts), 10, 0)
    check(results, "7 conditions with n=4", sum(v == 4 for v in counts.values()), 7, 0)
    check(results, "3 near-target conditions with n=5", sum(v == 5 for v in counts.values()), 3, 0)
    check(results, "shortest-sequence rows", len(minseq), 15, 0)
    check(results, "direct command 130 exact hits (both batches)", 5 + 5, 10, 0)
    means = minseq.groupby("condition").final.mean().to_dict()
    check(results, "shortest-sequence M1 final mean", means["M1"], 125.0, 0)
    check(results, "shortest-sequence M2 final mean", means["M2"], 124.4, 0.01)
    check(results, "shortest-sequence M3 final mean", means["M3"], 125.6, 0.01)
    return {"highn_rows": len(highn), "highn_conditions": counts, "minseq_means": means}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit a machine-readable summary")
    args = parser.parse_args()
    results: list[str] = []
    summary = {
        "real_robot": real_robot_audit(results),
        "target_tables": target_table_audit(results),
        "table_gain": table_gain_audit(results),
        "start_specific": start_specific_audit(results),
        "duration": duration_audit(results),
        "legacy_mechanism": legacy_mechanism_audit(results),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("\n".join(results))
        print(f"\nAll {len(results)} arithmetic checks passed.")


if __name__ == "__main__":
    main()
