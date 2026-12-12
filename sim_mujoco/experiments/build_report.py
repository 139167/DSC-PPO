"""Assemble docs/REVISED_PAPER_REPORT.md from the prose sources and the result files.

    python experiments/build_report.py

The prose lives in docs/src/*.md (concatenated in file-name order). Nothing numeric is typed
there: a placeholder is filled from results/ at build time, so the report cannot drift from
the data.

    {{table:NAME}}   a Markdown table (also written on its own to docs/tables/NAME.md)
    {{n:NAME}}       a formatted number (all of them are written to docs/paper_numbers.json)
    {{keep:SECTION}} a passage of docs/current_paper_draft.md, unchanged (see keep_from_draft)

An unknown placeholder stops the build.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import DISTURBANCE_SCALES, EVAL_SEEDS, ROOT, TRAIN_ENV_STEP_BUDGET, TRAIN_SEEDS, SUCCESS_THRESHOLD_M
from evaluation_tasks import suite_conditions
from pure_mujoco_env import LIMIT_BAND_RAD, LIMIT_STREAK_STEPS, NEAR_MISS_MM, PLATEAU_MM, REBOUND_MM, TAIL_STEPS
from report_tables import (
    CEM,
    LEARNED,
    METHOD_ORDER,
    PPO,
    RESULTS,
    audit,
    fixed,
    mm,
    minus,
    pct,
    pick,
    table_disturbance,
    table_env,
    table_methods,
    table_ppo_hyper,
    table_reachability,
    table_reachability_under_disturbance,
    table_splits,
    thousands,
)
from report_tables_real import (
    real_extra,
    real_link_lengths,
    real_summary,
    table_calibration,
    table_dh,
    table_geometry,
    table_hardware,
    table_real_groups,
    table_real_modes,
    table_real_totals,
)
from report_tables_results import (
    ABLATION_AT_1,
    failure_summary,
    paired_summary,
    table_ablation,
    table_budget,
    table_cem_configuration,
    table_checkpoint,
    table_curves,
    table_extended_budget,
    table_failure,
    table_legacy,
    table_main,
    table_paired,
    table_region,
)

DOCS = ROOT.parent / "docs"
SOURCES = DOCS / "src"
DRAFT = DOCS / "current_paper_draft.md"
REPORT = DOCS / "REVISED_PAPER_REPORT.md"
SHORT = {"Original": "original", "Numerical Opt.": "numeric", "Same-Task CEM w/o Dist.": "cem_no", "Same-Task CEM w/ Dist.": "cem_with",
         "PPO w/o Dist.": "ppo_no", "PPO w/ Dist.": "ppo_with"}
SCALE_KEY = {0.0: "0", 0.5: "05", 1.0: "10", 1.5: "15", 2.0: "20"}
COND_KEY = {"clean": "clean", "composite@0.5": "c05", "composite@1.0": "c10", "composite@1.5": "c15", "composite@2.0": "c20",
            "visual@1.0": "v10", "joint_zero_offset@1.0": "z10", "link_length_error@1.0": "l10", "exec_noise@1.0": "e10"}


def load(name: str) -> pd.DataFrame:
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"{path} is missing: the report quotes it, so the experiment that writes it has to be run first")
    return pd.read_csv(path, low_memory=False)


def signed(value, digits: int = 1, scale: float = 100.0) -> str:
    return f"{float(value) * scale:+.{digits}f}"


def collect_numbers() -> dict:
    out = {}

    def put(name, value):
        value = minus(value)
        if name in out and out[name] != value:
            raise ValueError(f"number {name} defined twice with different values: {out[name]} vs {value}")
        out[name] = value

    # ---- audit
    report = audit()
    original = report["original_baseline"]
    reach = report["reachability"]
    put("audit_original_tcp_z", f"{original['tcp_at_reset_m'][2]:.4f}")
    put("audit_original_initial_mean", mm(original["initial_error_mm"]["mean"]))
    put("audit_original_initial_min", mm(original["initial_error_mm"]["min"]))
    put("audit_original_initial_max", mm(original["initial_error_mm"]["max"]))
    put("audit_original_test_mean", mm(original["final_error_mm"]["mean"]))
    put("audit_planar_error", f"{reach['planar_model_max_abs_error_m']:.1e}")
    put("audit_total_reach", f"{reach['chain']['total_reach_m']:.4f}")
    put("audit_reach_interior", str(sum(item["status"].get("interior", 0) for item in reach["by_split"].values())))
    put("audit_reach_unreachable", str(sum(item["status"].get("unreachable", 0) for item in reach["by_split"].values())))
    for split, key in (("train", "train"), ("validation", "val"), ("test", "test")):
        item = reach["by_split"][split]
        put(f"audit_margin_min_{key}", f"{item['limit_margin_deg_min']:.1f}")
        put(f"audit_margin_median_{key}", f"{item['limit_margin_deg_median']:.1f}")
    under = reach["under_disturbance"]
    put("audit_perturbed_unreachable_max", f"{max(item['unreachable_fraction'] for item in under.values()) * 100:.2f}")
    put("audit_perturbed_margin_min", f"{min(item['best_solution_margin_deg_min'] for item in under.values()):.1f}")
    equivalence = report["legacy_equivalence"]
    put("audit_equiv_episodes", str(equivalence["default_arguments"]["episodes"]))
    put("audit_equiv_steps", thousands(equivalence["default_arguments"]["steps_compared"]))
    put("audit_equiv_identical", "是" if all(item["identical"] for item in equivalence.values()) else "否")
    joint5 = report["disturbance_injection"]["joint5_check"]["tcp_displacement_m"]
    put("audit_joint5_tcp_shift", "0" if joint5["joint5"] == 0 else f"{joint5['joint5']:.1e}")
    put("audit_joint4_tcp_shift", f"{joint5['joint4']:.1e}")
    scene = report["scene"]
    put("audit_control_period", f"{20 * scene['timestep_s']:.2f}")
    defect = report["legacy_conditions"]["legacy_ppo_test_noise"]["zero_noise_lines"]
    put("audit_legacy_zero_noise_lines", "、".join(str(line["line"]) for line in defect))

    # ---- geometry
    geometry = report["sim_vs_real_geometry"]
    segment = {row["segment"].split(" ")[0]: row for row in geometry["segments"]}
    for key, name in (("shoulder", "base"), ("upper", "upper"), ("forearm", "forearm"), ("wrist", "wrist"), ("tool", "tool")):
        put(f"geom_{name}_mm", f"{segment[key]['difference_mm']:+.2f}".replace("-", "−"))
        put(f"geom_{name}_sim", f"{segment[key]['mujoco_m']:.3f}")
        put(f"geom_{name}_real", f"{segment[key]['real_dh_m']:.3f}")
    put("geom_total_sim", f"{geometry['shoulder_to_tcp_m']['mujoco']:.4f}")
    put("geom_total_real", f"{geometry['shoulder_to_tcp_m']['real_dh']:.4f}")

    # ---- budgets and runs
    put("budget", thousands(TRAIN_ENV_STEP_BUDGET))
    put("original_budget", "100,000")
    runs = load("training_runs.csv")
    ppo_runs = runs[runs["family"] == "ppo"]
    put("ppo_train_steps", thousands(int(ppo_runs["train_env_steps"].iloc[0])))
    put("ppo_val_steps_min", f"{ppo_runs['validation_env_steps'].min() / 1000:.0f}k")
    put("ppo_val_steps_max", f"{ppo_runs['validation_env_steps'].max() / 1000:.0f}k")
    cem_runs = runs[runs["family"] == "cem"]
    put("cem_val_steps_min", f"{cem_runs['validation_env_steps'].min() / 1000:.0f}k")
    put("cem_val_steps_max", f"{cem_runs['validation_env_steps'].max() / 1000:.0f}k")
    for variant, key in (("no_disturbance", "no"), ("with_disturbance", "with")):
        part = cem_runs[cem_runs["variant"] == variant]
        low, high = int(part["generations"].min()), int(part["generations"].max())
        put(f"cem_generations_{key}", str(low) if low == high else f"{low}–{high}")
    numeric = json.loads((RESULTS / "numeric_optimization_config.json").read_text(encoding="utf-8"))
    put("numeric_candidates", str(numeric["candidates_evaluated"]))
    put("numeric_steps", thousands(numeric["env_steps_used"]))
    put("numeric_val_error", mm(numeric["validation_mean_error_mm"]))
    hyper = json.loads((RESULTS / "ppo_no_disturbance" / f"seed_{TRAIN_SEEDS[0]}" / "run_config.json").read_text(encoding="utf-8"))["hyperparameters"]
    put("ppo_parameters", thousands(hyper["policy_parameter_count"]))
    put("train_seeds", "、".join(str(seed) for seed in TRAIN_SEEDS))
    put("eval_seeds", "、".join(str(seed) for seed in EVAL_SEEDS))
    put("success_threshold_mm", f"{SUCCESS_THRESHOLD_M * 1000:.0f}")
    put("suite_episodes", thousands(len(load("suite_per_episode.csv"))))
    put("test_targets", "100")

    # ---- experiment A
    main = load("main_baseline_comparison.csv")
    for method, key in SHORT.items():
        for condition, ckey in (("clean", "clean"), ("composite@1.0", "comp")):
            row = pick(main, method, condition)
            put(f"{key}_{ckey}_sr", pct(row["success_rate"]))
            put(f"{key}_{ckey}_sr_std", pct(row["success_rate_std"]))
            put(f"{key}_{ckey}_err", mm(row["mean_error_mm"]))
            put(f"{key}_{ckey}_err_std", mm(row["mean_error_mm_std"]))
            put(f"{key}_{ckey}_succ_err", mm(row["mean_success_error_mm"]))
            put(f"{key}_{ckey}_median", mm(row["median_error_mm"]))
            put(f"{key}_{ckey}_max", mm(row["max_error_mm"], 1))
    for ckey, condition in (("clean", "clean"), ("comp", "composite@1.0")):
        with_ = float(pick(main, "PPO w/ Dist.", condition)["success_rate"])
        without = float(pick(main, "PPO w/o Dist.", condition)["success_rate"])
        put(f"ppo_delta_{ckey}_pp", signed(with_ - without))

    # ---- experiment B
    curves = load("robustness_curve_summary.csv")
    for method, key in SHORT.items():
        for scale in DISTURBANCE_SCALES:
            condition = "clean" if scale == 0.0 else f"composite@{scale:.1f}"
            row = pick(curves, method, condition)
            put(f"{key}_sr_{SCALE_KEY[scale]}", pct(row["success_rate"]))
            put(f"{key}_sr_{SCALE_KEY[scale]}_std", pct(row["success_rate_std"]))
            put(f"{key}_err_{SCALE_KEY[scale]}", mm(row["mean_error_mm"], 1))
            put(f"{key}_err_{SCALE_KEY[scale]}_std", mm(row["mean_error_mm_std"], 1))
    for key in ("ppo_no", "ppo_with", "cem_no", "cem_with"):
        method = next(name for name, short in SHORT.items() if short == key)
        part = curves[curves["method"] == method].set_index("scale")["success_rate"]
        put(f"{key}_drop_0_to_2_pp", f"{(float(part.loc[0.0]) - float(part.loc[2.0])) * 100:.1f}")

    # ---- paired comparison
    paired = paired_summary()
    for family, key in (("ppo", "ppo"), ("cem", "cem")):
        for row in paired[paired["family"] == family].itertuples():
            ckey = COND_KEY[row.condition]
            put(f"{key}_paired_{ckey}_delta_pp", signed(row.delta))
            put(f"{key}_paired_{ckey}_min_pp", signed(row.delta_min))
            put(f"{key}_paired_{ckey}_max_pp", signed(row.delta_max))
            put(f"{key}_paired_{ckey}_only_with", str(row.only_with))
            put(f"{key}_paired_{ckey}_only_without", str(row.only_without))
            put(f"{key}_paired_{ckey}_episodes", thousands(row.episodes))

    # ---- experiment C
    ablation = load("single_vs_composite_ablation.csv")
    for method, key in SHORT.items():
        for condition in ABLATION_AT_1:
            row = pick(ablation, method, condition)
            put(f"{key}_abl_{COND_KEY[condition]}_sr", pct(row["success_rate"]))
            put(f"{key}_abl_{COND_KEY[condition]}_err", mm(row["mean_error_mm"], 1))

    # ---- experiment E
    budget = load("training_budget_snapshots.csv")
    if budget.empty:
        raise SystemExit(
            "results/training_budget_snapshots.csv is empty: no training snapshot was evaluated "
            "(the training runs are shorter than the 50,000-step snapshot interval)"
        )
    for variant, key in (("no_disturbance", "ppo_no"), ("with_disturbance", "ppo_with")):
        for step in (100_000, 200_000, 300_000, 400_000):
            part = budget[(budget["variant"] == variant) & (budget["budget_label"] == step)].set_index("condition")
            for condition, ckey in (("clean", "clean"), ("composite@1.0", "c10"), ("composite@2.0", "c20")):
                put(f"{key}_at{step // 1000}_{ckey}_sr", pct(part.loc[condition, "success_rate"]))
                put(f"{key}_at{step // 1000}_{ckey}_sr_std", pct(part.loc[condition, "success_rate_std"]))
                put(f"{key}_at{step // 1000}_{ckey}_err", mm(part.loc[condition, "mean_error_mm"], 1))
    convergence = load("training_convergence.csv")
    for variant, key in (("no_disturbance", "ppo_no"), ("with_disturbance", "ppo_with")):
        for metric, mkey in (("val_success_rate_clean", "clean_sr"), ("val_mean_error_mm_clean", "clean_err"),
                             ("val_success_rate_composite", "c10_sr"), ("val_mean_error_mm_composite", "c10_err"), ("train_return", "return")):
            part = convergence[(convergence["family"] == "ppo") & (convergence["variant"] == variant) & (convergence["metric"] == metric)].sort_values("step").set_index("step")["mean"]
            smooth = part.rolling(7, center=True, min_periods=1).mean()
            put(f"{key}_val100k_{mkey}", pct(smooth.loc[100_000]) if "sr" in mkey else (mm(smooth.loc[100_000], 1) if "err" in mkey else f"{smooth.loc[100_000]:.1f}"))
            put(f"{key}_val400k_{mkey}", pct(smooth.loc[400_000]) if "sr" in mkey else (mm(smooth.loc[400_000], 1) if "err" in mkey else f"{smooth.loc[400_000]:.1f}"))
            put(f"{key}_val300k_{mkey}", pct(smooth.loc[300_000]) if "sr" in mkey else (mm(smooth.loc[300_000], 1) if "err" in mkey else f"{smooth.loc[300_000]:.1f}"))
        for metric, mkey in (("val_success_rate_clean", "clean"), ("val_success_rate_composite", "c10")):
            part = convergence[(convergence["family"] == "ppo") & (convergence["variant"] == variant) & (convergence["metric"] == metric)].sort_values("step").set_index("step")["mean"]
            smooth = part.rolling(7, center=True, min_periods=1).mean()
            # first step from which the smoothed validation success rate stays at or above 95 % to the end
            stays = [step for step in smooth.index if (smooth.loc[step:] >= 0.95).all()]
            put(f"{key}_plateau_step_{mkey}", f"{min(stays) / 1000:.0f}k" if stays else "—")
        cem_part = convergence[(convergence["family"] == "cem") & (convergence["variant"] == variant) & (convergence["metric"] == "val_success_rate_clean")].sort_values("step")
        put(f"cem_{'no' if key == 'ppo_no' else 'with'}_val400k_clean_sr", pct(cem_part[cem_part["step"] == 400000]["mean"].iloc[0]))

    # ---- experiment D
    failure = failure_summary()
    for method, key in SHORT.items():
        if key in ("original", "numeric"):
            continue
        for scale in (0.0, 1.0, 1.5, 2.0):
            row = failure[(failure["method"] == method) & np.isclose(failure["scale"], scale)].iloc[0]
            put(f"{key}_fail_{SCALE_KEY[scale]}", pct(row["failure_rate"]))
            for category in ("joint_limit_reachability", "transient_overshoot_or_oscillation", "steady_state_bias"):
                put(f"{key}_fail_{SCALE_KEY[scale]}_{category.split('_')[0]}", pct(row[category]))
    region = load("region_success.csv")
    for method, key in SHORT.items():
        if key in ("original", "numeric"):
            continue
        for region_name in ("center", "left", "right", "edge"):
            for scale in (0.0, 1.0, 2.0):
                condition = "clean" if scale == 0.0 else f"composite@{scale:.1f}"
                row = region[(region["method"] == method) & (region["region"] == region_name) & (region["condition"] == condition)].iloc[0]
                put(f"{key}_region_{region_name}_{SCALE_KEY[scale]}", pct(row["success_rate"]))

    # ---- supplementary
    checkpoint = load("checkpoint_sensitivity.csv")
    for method, key in (("PPO w/o Dist.", "ppo_no"), ("PPO w/ Dist.", "ppo_with"), ("Same-Task CEM w/o Dist.", "cem_no"), ("Same-Task CEM w/ Dist.", "cem_with")):
        for name, nkey in (("best", "best"), ("alternate", "alt"), ("final", "final")):
            for condition, ckey in (("clean", "clean"), ("composite@1.0", "c10")):
                row = checkpoint[(checkpoint["method"] == method) & (checkpoint["checkpoint"] == name) & (checkpoint["condition"] == condition)].iloc[0]
                put(f"{key}_ckpt_{nkey}_{ckey}_sr", pct(row["success_rate"]))
    cem_config = load("cem_configuration_sensitivity.csv").rename(columns={
        "test_composite@1.0_success_rate": "test_composite_success_rate",
    })
    for row in cem_config[~cem_config["configuration"].str.startswith("planned")].itertuples():
        name = row.configuration
        put(f"cemalt_{name}_clean_sr", pct(row.test_clean_success_rate))
        put(f"cemalt_{name}_c10_sr", pct(row.test_composite_success_rate))
        put(f"cemalt_{name}_val_sr", pct(row.validation_success_rate))
    legacy = pd.read_csv(RESULTS / "legacy_pipeline_rerun" / "baseline_ablation_summary.csv")
    for row, key in zip(legacy.itertuples(), ("original", "numeric", "ppo_no", "ppo_with")):
        put(f"legacy_{key}_sr", pct(row.success_rate))
        put(f"legacy_{key}_err", mm(row.mean_error_mm))
        put(f"legacy_{key}_median", mm(row.median_error_mm))
        put(f"legacy_{key}_max", mm(row.max_error_mm))
    put("legacy_numeric_candidates", "41")

    # ---- real robot
    summary = real_summary()
    extra = real_extra()
    for scope, condition, key in (("condition", "without", "without"), ("condition", "with", "with"), ("overall", "all", "overall")):
        item = summary.loc[(scope, "all", condition)]
        put(f"real_{key}_valid", str(int(item["valid"])))
        put(f"real_{key}_success", str(int(item["successes"])))
        put(f"real_{key}_rate", f"{item['success_rate'] * 100:.1f}")
        put(f"real_{key}_mean", f"{item['mean_deviation_cm']:.2f}")
        put(f"real_{key}_median", f"{item['median_deviation_cm']:.2f}")
        put(f"real_{key}_succ_min", f"{item['success_deviation_min_cm']:.1f}")
        put(f"real_{key}_succ_max", f"{item['success_deviation_max_cm']:.1f}")
        put(f"real_{key}_succ_mean", f"{item['success_deviation_mean_cm']:.2f}")
        put(f"real_{key}_fail_min", f"{item['failure_deviation_min_cm']:.1f}")
        put(f"real_{key}_fail_max", f"{item['failure_deviation_max_cm']:.1f}")
        put(f"real_{key}_fail_mean", f"{item['failure_deviation_mean_cm']:.2f}")
    for region_name, rkey in (("center", "center"), ("right", "right"), ("left", "left"), ("edge", "edge")):
        for condition, ckey in (("without", "without"), ("with", "with")):
            item = summary.loc[("group", region_name, condition)]
            put(f"real_{rkey}_{ckey}_success", str(int(item["successes"])))
            put(f"real_{rkey}_{ckey}_valid", str(int(item["valid"])))
            put(f"real_{rkey}_{ckey}_rate", f"{item['success_rate'] * 100:.1f}")
            put(f"real_{rkey}_{ckey}_mean", f"{item['mean_deviation_cm']:.2f}")
            put(f"real_{rkey}_{ckey}_max", f"{item['max_deviation_cm']:.1f}")
    put("real_fisher_p", f"{extra['fisher_without_vs_with']['p_value']:.3f}")
    put("real_fisher_odds", f"{extra['fisher_without_vs_with']['odds_ratio']:.2f}")
    mantissa, exponent = f"{extra['mann_whitney_p']:.1e}".split("e")
    superscript = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    put("real_mannwhitney_p", f"{mantissa} × 10" + f"{int(exponent):d}".translate(superscript))
    put("real_type1_share", f"{extra['failure_mode_share']['perception_or_calibration_miss'] * 100:.1f}")
    put("real_type2_share", f"{extra['failure_mode_share']['workspace_boundary_outlier'] * 100:.1f}")
    put("real_type1_count", str(extra["failure_modes"]["perception_or_calibration_miss"]))
    put("real_type2_count", str(extra["failure_modes"]["workspace_boundary_outlier"]))
    put("real_failures_total", str(sum(extra["failure_modes"].values())))
    put("real_image_refs", "、".join(f"`{trial}`" for trial in extra["image_references"]))
    trials = pd.read_csv(RESULTS / "real_robot_trials.csv", low_memory=False).set_index("trial")
    for trial in ("G07", "G08", "G09", "G10", "G14", "G25", "G26"):
        put(f"real_trial_{trial}_cm", "—" if pd.isna(trials.loc[trial, "deviation_cm"]) else f"{trials.loc[trial, 'deviation_cm']:.1f}")
    modes = pd.read_csv(RESULTS / "real_robot_failure_modes.csv", low_memory=False)
    first = modes[modes["failure_mode"] == "perception_or_calibration_miss"]["deviation_cm"]
    second = modes[modes["failure_mode"] == "workspace_boundary_outlier"]["deviation_cm"]
    put("real_type1_range", f"{first.min():.1f}～{first.max():.1f}")
    put("real_type2_range", f"{second.min():.1f}～{second.max():.1f}")

    # ---- definitions quoted in the text
    put("limit_band_rad", f"{LIMIT_BAND_RAD:.2f}")
    put("limit_streak_steps", str(LIMIT_STREAK_STEPS))
    put("near_miss_mm", f"{NEAR_MISS_MM:.0f}")
    put("rebound_mm", f"{REBOUND_MM:.0f}")
    put("tail_steps", str(TAIL_STEPS))
    put("plateau_mm", f"{PLATEAU_MM:.0f}")
    put("ppo_rollouts", thousands(ppo_runs["train_env_steps"].iloc[0] // hyper["n_steps"]))
    put("n_conditions", str(len(suite_conditions())))
    put("n_scales", str(len(DISTURBANCE_SCALES)))
    put("visual_bias_max_1x_mm", f"{np.hypot(0.005 * np.sqrt(2), 0.003) * 1000:.1f}")
    put("visual_bias_max_2x_mm", f"{2 * np.hypot(0.005 * np.sqrt(2), 0.003) * 1000:.1f}")
    put("split_seed", str(report["target_splits"]["seed"]))
    put("train_targets", str(report["target_splits"]["splits"]["train"]["count"]))
    for key, name in (("shoulder", "base"), ("upper", "upper"), ("forearm", "forearm"), ("wrist", "wrist"), ("tool", "tool")):
        put(f"geom_{name}_abs_mm", f"{abs(segment[key]['difference_mm']):.2f}")
    put("geom_total_abs_mm", f"{abs(geometry['shoulder_to_tcp_m']['mujoco'] - geometry['shoulder_to_tcp_m']['real_dh']) * 1000:.1f}")
    put("ppo_val_ratio_min", f"{ppo_runs['validation_env_steps'].min() / ppo_runs['train_env_steps'].max():.1f}")
    put("ppo_val_ratio_max", f"{ppo_runs['validation_env_steps'].max() / ppo_runs['train_env_steps'].min():.1f}")
    put("cem_val_ratio_min", f"{cem_runs['validation_env_steps'].min() / cem_runs['train_env_steps'].max():.1f}")
    put("cem_val_ratio_max", f"{cem_runs['validation_env_steps'].max() / cem_runs['train_env_steps'].min():.1f}")
    extended = load("extended_budget_snapshots.csv")
    for variant, key in (("no_disturbance", "ppo_no"), ("with_disturbance", "ppo_with")):
        for condition, ckey in (("clean", "clean"), ("composite@1.0", "c10"), ("composite@2.0", "c20")):
            rates = extended[(extended["variant"] == variant) & (extended["condition"] == condition)]["success_rate"] * 100
            put(f"ext_{key}_{ckey}_min", f"{rates.min():.1f}")
            put(f"ext_{key}_{ckey}_max", f"{rates.max():.1f}")
    put("ext_steps", "30 万～80 万")
    put("val_targets", str(report["target_splits"]["splits"]["validation"]["count"]))
    put("test_region_counts", "/".join(str(report["target_splits"]["splits"]["test"]["regions"][region]) for region in ("center", "left", "right", "edge")))

    # ---- per training seed, for the sentences about seed-to-seed variation
    per_seed = load("main_baseline_per_seed.csv")
    episodes = load("suite_per_episode.csv")
    snapshots = episodes[episodes["family"].isin(["ppo", "cem"]) & episodes["budget_label"].notna() & (episodes["condition"] == "clean") & (episodes["budget_label"] == 100_000)]
    for variant, key in (("no_disturbance", "ppo_no"), ("with_disturbance", "ppo_with")):
        part = snapshots[snapshots["variant"] == variant].groupby("train_seed")["success"].mean().sort_index()
        put(f"{key}_at100_seeds_clean_sr", "、".join(pct(value) for value in part))
    for method, key in SHORT.items():
        if key in ("original", "numeric"):
            continue
        for condition, ckey in (("clean", "clean"), ("composite@1.0", "c10")):
            part = per_seed[(per_seed["method"] == method) & (per_seed["condition"] == condition)].sort_values("seed")
            put(f"{key}_seeds_{ckey}_sr", "、".join(pct(value) for value in part["success_rate"]))

    # ---- failed episodes of the learned policies under the composite sweep (0x-2x)
    composite = episodes[
        (episodes["checkpoint"] == "best") & episodes["family"].isin(["ppo", "cem"])
        & episodes["sources"].isin(["none", "visual_noise+joint_zero_offset+link_length_error+exec_noise"])
    ]
    for method, key in SHORT.items():
        if key in ("original", "numeric"):
            continue
        part = composite[(composite["method"] == method) & ~composite["success"].astype(bool)]
        put(f"{key}_fail_count", thousands(len(part)))
        put(f"{key}_fail_min_err", mm(part["min_error_mm"].mean(), 1))
        put(f"{key}_fail_final_err", mm(part["error_mm"].mean(), 1))
        # empty cells are read as NaN, so they have to be filled before the comparison
        put(f"{key}_fail_limit_share", pct(part["limit_joints"].fillna("").astype(str).ne("").mean()))
        put(f"{key}_fail_joint4_share", pct(part["limit_joints"].fillna("").astype(str).eq("joint4").mean()))
        put(f"{key}_fail_right_share", pct((part["target_region"] == "right").mean()))
        put(f"{key}_fail_left_share", pct((part["target_region"] == "left").mean()))
        for region_name in ("center", "left", "right", "edge"):
            put(f"{key}_fail_by_{region_name}", str(int((part["target_region"] == region_name).sum())))
        for scale, skey in ((0.0, "0"), (1.0, "10"), (1.5, "15"), (2.0, "20")):
            at_scale = part[np.isclose(part["scale"], scale)]
            put(f"{key}_fail{skey}_count", str(len(at_scale)))
            for category, ckey in (("joint_limit_reachability", "joint"), ("transient_overshoot_or_oscillation", "transient")):
                put(f"{key}_fail{skey}_{ckey}_count", str(int((at_scale["failure_category"] == category).sum())))
    put("ppo_with_fail0_other_seeds", str(int((composite[(composite["method"] == "PPO w/ Dist.") & ~composite["success"].astype(bool) & np.isclose(composite["scale"], 0.0) & (composite["train_seed"] != 20260818)]).shape[0])))
    put("composite_episodes_per_policy", thousands(int((composite[(composite["method"] == "PPO w/o Dist.")]).shape[0])))
    return out


def table_registry() -> dict:
    return {
        "env": table_env,
        "disturbance": table_disturbance,
        "splits": table_splits,
        "reachability": table_reachability,
        "reachability_under_disturbance": table_reachability_under_disturbance,
        "ppo_hyper": table_ppo_hyper,
        "methods": table_methods,
        "main": table_main,
        "budget": table_budget,
        "curves": table_curves,
        "paired": table_paired,
        "ablation": table_ablation,
        "ablation_1p5": lambda: table_ablation([f"{name}@1.5" for name in ("visual", "joint_zero_offset", "link_length_error", "exec_noise", "composite")],
                                              {f"{name}@1.5": label.replace("1.0×", "1.5×") for name, label in (("visual", "仅视觉观测噪声"), ("joint_zero_offset", "仅关节零位偏差"), ("link_length_error", "仅连杆长度误差"), ("exec_noise", "仅执行与初始位形噪声"), ("composite", "复合扰动（全部）"))}),
        "failure": table_failure,
        "region": table_region,
        "checkpoint": table_checkpoint,
        "cem_configuration": table_cem_configuration,
        "legacy": table_legacy,
        "extended_budget": table_extended_budget,
        "hardware": table_hardware,
        "dh": table_dh,
        "geometry": table_geometry,
        "calibration": table_calibration,
        "real_groups": table_real_groups,
        "real_totals": table_real_totals,
        "real_modes": table_real_modes,
    }


def _join_lines(lines: list[str]) -> str:
    """Rejoin draft lines for Markdown: table rows and list items stay on consecutive lines,
    everything else is separated by a blank line so that paragraphs render as paragraphs."""
    out = lines[0]
    for previous, line in zip(lines, lines[1:]):
        glued = (line.startswith("|") and previous.startswith("|")) or (line.startswith("- ") and previous.startswith("- "))
        out += ("\n" if glued else "\n\n") + line
    return out


def separate_tables(lines: list[str]) -> list[str]:
    """Blank line between a caption (or any text) and the table that follows it."""
    out = []
    for index, line in enumerate(lines):
        if line.startswith("|") and out and out[-1].strip() and not out[-1].startswith("|"):
            out.append("")
        out.append(line)
    return out


def curly_quotes(line: str) -> str:
    """Chinese typographic quotes in lines that contain Chinese: the original draft uses “ ”,
    while the revised passages are typed with straight quotes."""
    if not any("\u4e00" <= character <= "\u9fff" for character in line) or '"' not in line:
        return line
    if line.count('"') % 2:
        print(f"warning: unbalanced straight quote left as is: {line[:60]}")
        return line
    out, opening = [], True
    for character in line:
        if character == '"':
            out.append("\u201c" if opening else "\u201d")
            opening = not opening
        else:
            out.append(character)
    return "".join(out)


def keep_from_draft(reference: str) -> str:
    """A passage of the original draft, unchanged.

    ``{{keep:1.2.3}}`` returns the section whose heading starts with "1.2.3" (heading line
    included, up to the next heading of the same or a higher level). ``{{keep:1.1.1#1-5}}``
    returns only paragraphs 1 to 5 of that section (the draft separates paragraphs by single
    newlines, so a paragraph is a non-empty line; the heading is not counted), which lets
    one paragraph be rewritten and the rest kept.
    """
    text = DRAFT.read_text(encoding="utf-8")
    heading = re.compile(r"^(#{1,6}) (.+?)\s*$", re.MULTILINE)
    key, _, block_range = reference.partition("#")
    match = next((m for m in heading.finditer(text) if m.group(2) == key or m.group(2).startswith(key + " ")), None)
    if match is None:
        raise SystemExit(f"section {key!r} not found in {DRAFT.name}")
    level = len(match.group(1))
    end = len(text)
    for following in heading.finditer(text, match.end()):
        if len(following.group(1)) <= level:
            end = following.start()
            break
    lines = [line for line in text[match.end():end].splitlines() if line.strip() and line.strip() != "---"]
    if block_range:
        first, last = (int(value) for value in block_range.split("-"))
        lines = lines[first - 1:last]
        if len(lines) != last - first + 1:
            raise SystemExit(f"paragraphs {block_range} of section {key!r} do not exist")
        return _join_lines(lines)
    return match.group(0) + "\n\n" + _join_lines(lines)


def build(write_files: bool = True) -> str:
    numbers = collect_numbers()
    registry = table_registry()
    tables = {name: function() for name, function in registry.items()}
    sources = sorted(SOURCES.glob("*.md"))
    if not sources:
        raise SystemExit(f"no prose sources in {SOURCES}")
    text = "\n\n".join(path.read_text(encoding="utf-8").strip() for path in sources) + "\n"

    pattern = re.compile(r"\{\{(table|n|keep):(.+?)\}\}")

    def resolve(match):
        kind, name = match.group(1), match.group(2)
        if kind == "keep":
            return keep_from_draft(name)
        if kind == "table":
            if name not in tables:
                raise SystemExit(f"unknown table placeholder: {name}")
            # a table only renders as a table when a blank line separates it from its caption
            return "\n" + tables[name]
        if name not in numbers:
            raise SystemExit(f"unknown number placeholder: {name}")
        return numbers[name]

    report_text = pattern.sub(resolve, text)
    report_text = "\n".join(curly_quotes(line) for line in separate_tables(report_text.splitlines())) + "\n"
    if "{{" in report_text or "}}" in report_text:
        raise SystemExit("unresolved placeholder left in the report:\n" + "\n".join(line for line in report_text.splitlines() if "{{" in line or "}}" in line))
    if write_files:
        (DOCS / "tables").mkdir(parents=True, exist_ok=True)
        for name, markdown in tables.items():
            (DOCS / "tables" / f"{name}.md").write_text(markdown + "\n", encoding="utf-8")
        (DOCS / "paper_numbers.json").write_text(json.dumps(dict(sorted(numbers.items())), indent=2, ensure_ascii=False), encoding="utf-8")
        REPORT.write_text(report_text, encoding="utf-8")
    return report_text


if __name__ == "__main__":
    build()
    print(f"wrote {REPORT}")
    print(f"wrote {DOCS / 'paper_numbers.json'} and {len(table_registry())} tables to {DOCS / 'tables'}")
