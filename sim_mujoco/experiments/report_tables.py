"""Markdown tables and quoted numbers of the revised report, read from results/ at build time.

Used by build_report.py. Every table function returns Markdown text built from the CSV / JSON
files an experiment wrote, and collect_numbers() returns the formatted values the prose refers
to by name, so that no number in the report is typed by hand.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    DISTURBANCE_SCALES,
    EVAL_SEEDS,
    REGION_ORDER,
    ROOT,
    STANDARD_DISTURBANCE,
    SUCCESS_THRESHOLD_M,
    TRAIN_ENV_STEP_BUDGET,
    TRAIN_SEEDS,
)
from pure_mujoco_env import LIMIT_BAND_RAD, LIMIT_STREAK_STEPS, NEAR_MISS_MM, PLATEAU_MM, REBOUND_MM, TAIL_STEPS
from suite_reports import ABLATION_CONDITIONS, ABLATION_LABELS, FAILURE_ORDER, METHOD_ORDER, RESULTS

LEARNED = METHOD_ORDER[2:]
PPO = ["PPO w/o Dist.", "PPO w/ Dist."]
CEM = ["Same-Task CEM w/o Dist.", "Same-Task CEM w/ Dist."]
SWEEP = ["clean"] + [f"composite@{scale:.1f}" for scale in DISTURBANCE_SCALES[1:]]
CONDITION_CN = {"clean": "无扰动（0×）", "composite@1.0": "复合扰动（1.0×）"}
FAILURE_CN = {
    "joint_limit_reachability": "关节指令饱和于限位",
    "transient_overshoot_or_oscillation": "超调 / 振荡",
    "steady_state_bias": "稳态偏差",
    "slow_convergence_timeout": "收敛过慢（超时）",
    "divergence": "误差发散",
}
SOURCE_CN = {
    "visual": "视觉观测噪声",
    "joint_zero_offset": "关节零位偏差",
    "link_length_error": "连杆长度误差",
    "exec_noise": "执行与初始位形噪声",
}


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, low_memory=False)


def audit() -> dict:
    return json.loads((RESULTS / "environment_audit.json").read_text(encoding="utf-8"))


def fixed(value, digits: int, scale: float = 1.0) -> str:
    if value is None or not np.isfinite(float(value)):
        return "—"
    return f"{float(value) * scale:.{digits}f}"


def pct(value, digits: int = 1) -> str:
    return fixed(value, digits, 100.0)


def mm(value, digits: int = 2) -> str:
    return fixed(value, digits)


def pm(mean, std, fmt) -> str:
    """mean, or mean ± std when a standard deviation exists."""
    if std is None or not np.isfinite(float(std)):
        return fmt(mean)
    return f"{fmt(mean)} ± {fmt(std)}"


def minus(text) -> str:
    """Typographic minus sign in front of a digit ("−1.3"), leaving ranges and rules alone."""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", str(text))


def table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(minus(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def pick(frame: pd.DataFrame, method: str, condition: str) -> pd.Series:
    return frame[(frame["method"] == method) & (frame["condition"] == condition)].iloc[0]


def thousands(value) -> str:
    return f"{int(value):,}"


# ---------------------------------------------------------------- chapter 3 / 4 setup


def table_env() -> str:
    scene = audit()["scene"]
    joint = scene["joint_ranges_rad"]
    actuator = scene["actuator_details"][0]
    rows = [
        ("物理步长", f"{scene['timestep_s']:.3f} s", "MuJoCo option timestep"),
        ("控制周期", f"{20 * scene['timestep_s']:.2f} s", "每个高层动作执行 20 个物理步"),
        ("回合上限", "80 个高层步（1.6 s 仿真时间）", "超时记为失败"),
        ("观测维度 / 动作维度", "21 / 6", "见 3.3 节"),
        ("动作缩放", "0.08 rad", "动作 × 0.08 叠加到舵机指令"),
        ("成功阈值", f"{SUCCESS_THRESHOLD_M * 1000:.0f} mm", "TCP 与真实目标的欧氏距离"),
        ("位置伺服增益", f"kp = {actuator['kp']:.0f}，kv = {actuator['kv']:.0f}", "6 个 position 执行器相同"),
        ("关节范围", "、".join(f"{name} [{low:.2f}, {high:.2f}]" for name, (low, high) in (("joint1–joint5", joint["joint1"]), ("r_joint", joint["r_joint"]))), "rad；joint1–joint5 相同"),
        ("关节阻尼 / 电枢惯量", "1.0 / 0.01", "mjModel dof_damping / dof_armature"),
        ("TCP 标记点", f"({scene['tcp_site']['pos_in_body_m'][0]:.0f}, {scene['tcp_site']['pos_in_body_m'][1]:.0f}, {scene['tcp_site']['pos_in_body_m'][2]:.2f}) m（link5 坐标系）", "site “tcp”"),
        ("机械臂碰撞检测", "关闭", "各连杆 geom 的 contype / conaffinity 为 0"),
    ]
    return table(["参数", "取值", "说明"], rows)


def table_disturbance() -> str:
    scene_audit = audit()["disturbance_injection"]["per_scale"]
    measured = scene_audit["1"]
    rows = [
        ("视觉观测噪声（XY）", f"U(−{STANDARD_DISTURBANCE['target_noise_xy_m'] * 1000:.0f}, +{STANDARD_DISTURBANCE['target_noise_xy_m'] * 1000:.0f}) mm", "每回合一次，叠加到目标观测", f"{measured['visual_bias_max_abs_mm'][0]:.2f} mm"),
        ("视觉观测噪声（Z）", f"U(−{STANDARD_DISTURBANCE['target_noise_z_m'] * 1000:.0f}, +{STANDARD_DISTURBANCE['target_noise_z_m'] * 1000:.0f}) mm", "同上（深度方向）", f"{measured['visual_bias_max_abs_mm'][2]:.2f} mm"),
        ("关节零位偏差", f"U(−{STANDARD_DISTURBANCE['joint_zero_offset_deg']:.1f}°, +{STANDARD_DISTURBANCE['joint_zero_offset_deg']:.1f}°)", "joint1–joint5，每回合一次；加在物理执行端", f"{measured['zero_offset_max_abs_deg']:.2f}°"),
        ("连杆长度误差", f"U(−{STANDARD_DISTURBANCE['link_length_error_m'] * 1000:.0f}, +{STANDARD_DISTURBANCE['link_length_error_m'] * 1000:.0f}) mm", "link2–link5 的安装偏置，每回合重采样", f"{measured['link_error_max_abs_mm']:.2f} mm"),
        ("控制噪声", f"N(0, {STANDARD_DISTURBANCE['control_noise_std']:.2f}²) rad", "每步叠加到指令", f"std {measured['control_noise_std_rad']:.4f} rad"),
        ("初始位形噪声", f"N(0, {STANDARD_DISTURBANCE['init_joint_noise_std']:.2f}²) rad", "回合开始时的关节指令", f"std {measured['init_noise_std_rad']:.4f} rad"),
    ]
    return table(["扰动源", "1.0× 标准强度", "注入方式", "体检实测（4000 次重置）"], rows)


def table_splits() -> str:
    splits = audit()["target_splits"]
    names = {"train": "训练集", "validation": "验证集", "test": "测试集"}
    uses = {"train": "训练（PPO 采样、CEM 适应度评估）", "validation": "模型选择（验证择优）", "test": "最终评估，仅使用一次"}
    rows = []
    for key, item in splits["splits"].items():
        rows.append((
            names[key],
            item["count"],
            f"[{item['min_m'][0]:.3f}, {item['max_m'][0]:.3f}]",
            f"[{item['min_m'][1]:.3f}, {item['max_m'][1]:.3f}]",
            f"[{item['min_m'][2]:.3f}, {item['max_m'][2]:.3f}]",
            "/".join(str(item["regions"][region]) for region in REGION_ORDER),
            f"{item['min_distance_to_other_splits_mm']:.1f}",
            uses[key],
        ))
    return table(["划分", "点数", "x / m", "y / m", "z / m", "中心/左/右/边缘", "与其他划分最小间距 / mm", "用途"], rows)


def table_reachability() -> str:
    reach = audit()["reachability"]
    names = {"train": "训练集", "validation": "验证集", "test": "测试集"}
    rows = [
        (names[key], item["count"], item["status"].get("interior", 0), item["status"].get("boundary", 0), item["status"].get("unreachable", 0),
         f"{item['limit_margin_deg_min']:.1f}", f"{item['limit_margin_deg_median']:.1f}")
        for key, item in reach["by_split"].items()
    ]
    return table(["划分", "点数", "内部可达", "边界可达", "不可达", "限位裕度最小值 / °", "限位裕度中位数 / °"], rows)


def table_reachability_under_disturbance() -> str:
    reach = audit()["reachability"]["under_disturbance"]
    rows = [
        (f"{SOURCE_CN[key.split('@')[0]]} @ {float(key.split('@')[1]):.1f}×", f"{item['unreachable_fraction'] * 100:.2f}%", f"{item['interior_fraction'] * 100:.1f}%",
         "—" if item["best_solution_margin_deg_min"] is None else f"{item['best_solution_margin_deg_min']:.1f}")
        for key, item in reach.items()
    ]
    return table(["工况", "不可达比例", "内部可达比例", "最优解限位裕度最小值 / °"], rows)


def table_ppo_hyper() -> str:
    config = json.loads((RESULTS / "ppo_no_disturbance" / f"seed_{TRAIN_SEEDS[0]}" / "run_config.json").read_text(encoding="utf-8"))
    hyper = config["hyperparameters"]
    net = hyper["net_arch"]
    rows = [
        ("算法 / 实现", f"PPO（stable-baselines3 {config['versions']['stable_baselines3']}）", "on-policy，Actor-Critic"),
        ("Actor 网络", " × ".join(str(unit) for unit in net["pi"]) + " 全连接，Tanh", f"{hyper['policy_parameter_count']:,} 个参数（Actor + Critic 合计）"),
        ("Critic 网络", " × ".join(str(unit) for unit in net["vf"]) + " 全连接，Tanh", "与 Actor 不共享参数"),
        ("每轮采样步数 n_steps", str(hyper["n_steps"]), "单个环境"),
        ("批大小 / 训练轮数", f"{hyper['batch_size']} / {hyper['n_epochs']}", ""),
        ("学习率", f"{hyper['learning_rate']:.0e}", "常数"),
        ("折扣因子 γ", str(hyper["gamma"]), ""),
        ("GAE λ", str(hyper["gae_lambda"]), ""),
        ("裁剪系数", str(hyper["clip_range"]), ""),
        ("熵系数 / 价值系数 / 梯度范数上限", f"{hyper['ent_coef']} / {hyper['vf_coef']} / {hyper['max_grad_norm']}", ""),
        ("初始探索标准差 log_std_init", str(hyper["log_std_init"]), "σ = 1.0，随训练自行更新"),
    ]
    return table(["超参数", "取值", "说明"], rows)


def table_methods() -> str:
    runs = load("training_runs.csv")
    numeric = json.loads((RESULTS / "numeric_optimization_config.json").read_text(encoding="utf-8"))
    rows = [("Original", "无（每步零动作）", "—", "—", "—", "—")]
    rows.append(("Numerical Opt.", f"固定关节目标 q* ∈ U(−2.09, 2.09)⁵ 的随机搜索，共 {numeric['candidates_evaluated']} 个候选",
                  thousands(numeric["env_steps_used"]), "1（20260817）", "验证集平均误差最小", f"验证集：{numeric['validation_mean_error_mm']:.2f} mm"))
    for method in CEM + PPO:
        part = runs[runs["method"] == method]
        family_folder = ("cem_reaching_" if "CEM" in method else "ppo_") + ("with_disturbance" if "w/ " in method else "no_disturbance")
        config = json.loads((RESULTS / family_folder / f"seed_{TRAIN_SEEDS[0]}" / "run_config.json").read_text(encoding="utf-8"))
        if "CEM" in method:
            search = (f"线性策略 {config['policy_parameter_count']} 参数；种群 {config['population_size']}，精英 {config['elite_count']}，"
                      f"每候选 {config['train_batch_size']} 个回合；{int(part['generations'].min())}–{int(part['generations'].max())} 代")
        else:
            search = "PPO，超参数见表 4.5"
        rows.append((
            method, search,
            f"{thousands(part['train_env_steps'].min())}" if part["train_env_steps"].min() == part["train_env_steps"].max() else f"{thousands(part['train_env_steps'].min())}–{thousands(part['train_env_steps'].max())}",
            f"{len(part)}（{'、'.join(str(seed) for seed in TRAIN_SEEDS)}）",
            "验证集成功率最高（并列取误差最小）",
            f"约 {thousands(int(round(part['validation_env_steps'].mean())))} 验证步/运行",
        ))
    return table(["方法", "搜索 / 训练方式", "训练交互步数", "训练种子数", "检查点选择", "其他"], rows)
