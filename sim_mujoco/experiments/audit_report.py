"""Markdown rendering of the environment audit (results/environment_audit.md)."""

from __future__ import annotations

from pathlib import Path


def _table(headers, rows) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def write_markdown_report(path: Path, report: dict) -> None:
    scene, splits = report["scene"], report["target_splits"]
    reach, geometry = report["reachability"], report["sim_vs_real_geometry"]
    original, injection = report["original_baseline"], report["disturbance_injection"]
    legacy, conditions = report["legacy_equivalence"], report["legacy_conditions"]

    lines = [
        "# 仿真环境与几何口径体检报告",
        "",
        "> 由 `experiments/audit_environment.py` 自动生成，数值与 `environment_audit.json` 一致。",
        "",
        "## 1. 模型加载与资产核验",
        "",
    ]
    lines += _table(
        ["项目", "结果"],
        [
            ["模型文件", scene["model_path"]],
            ["MuJoCo 版本", scene["mujoco_version"]],
            ["位置执行器", ", ".join(scene["actuators_found"]) + ("（与预期一致）" if scene["actuators_ok"] else "（与预期不一致）")],
            ["`tcp` site", f"位于 {scene['tcp_site']['body']}，局部位置 {scene['tcp_site']['pos_in_body_m']} m"],
            ["关节限位", "、".join(f"{k} [{v[0]:.2f}, {v[1]:.2f}]" for k, v in scene["joint_ranges_rad"].items())],
            ["位置伺服参数", "、".join(f"{a['name']} kp={a['kp']:.0f} kv={a['kv']:.0f}" for a in scene["actuator_details"])],
            ["物理步长", f"{scene['timestep_s']} s"],
            ["桌面顶面高度", f"{scene['table_top_z_m']:.3f} m"],
            [
                "碰撞设置",
                "机械臂各连杆 geom 均关闭碰撞（contype = conaffinity = 0）；保留碰撞的只有静态场景几何体："
                + ", ".join(scene["scenery_geoms_with_collision"])
                + "。机械臂与桌面、地面、方块之间不产生接触，可达性只受关节限位约束。",
            ],
            ["红色方块", f"位置 {scene['red_cube']['pos_m']} m，" + ("自由体" if scene["red_cube"]["has_freejoint"] else "固连于世界（静态装饰，不参与可达任务）")],
        ],
    )
    lines += ["", "## 2. 目标点划分（train / validation / test）", ""]
    lines += _table(
        ["划分", "点数", "x 范围 / m", "y 范围 / m", "z 范围 / m", "中心/左/右/边缘", "离桌面上表面最小高度 / mm", "与其他划分最小间距 / mm", "按种子重生成最大偏差 / m"],
        [
            [
                name,
                item["count"],
                f"[{item['min_m'][0]:.3f}, {item['max_m'][0]:.3f}]",
                f"[{item['min_m'][1]:.3f}, {item['max_m'][1]:.3f}]",
                f"[{item['min_m'][2]:.3f}, {item['max_m'][2]:.3f}]",
                "/".join(str(item["regions"][region]) for region in ("center", "left", "right", "edge")),
                f"{item['min_height_above_table_mm']:.1f}",
                f"{item['min_distance_to_other_splits_mm']:.1f}",
                f"{item['regenerated_from_seed_max_abs_diff_m']:.1e}",
            ]
            for name, item in splits["splits"].items()
        ],
    )
    lines += [
        "",
        f"三个划分共 {splits['target_count_total']} 个目标点，均在采样范围内、高于桌面且互不重叠；按种子 {splits['seed']} 重新生成的最大偏差为文件 9 位小数舍入量级，划分可复现。",
        "",
        "## 3. 运动学可达性（关节限位内，标称模型）",
        "",
        f"平面链模型与 MuJoCo 正运动学的最大偏差：{reach['planar_model_max_abs_error_m']:.1e} m。肩部高度 {reach['chain']['shoulder_z_m']:.6f} m，三段连杆 {', '.join(f'{v:.6f}' for v in reach['chain']['link_lengths_m'])} m，总臂长 {reach['chain']['total_reach_m']:.4f} m。"
        f"判定：误差 ≤ {reach['criteria']['solution_tolerance_mm']:.0f} mm 记为有解；存在所有关节离限位 ≥ {reach['criteria']['interior_margin_deg']:.0f}° 的解记为 interior。",
        "",
    ]
    lines += _table(
        ["划分", "点数", "interior", "boundary", "unreachable", "限位裕度最小值 / °", "限位裕度中位数 / °"],
        [
            [name, item["count"], item["status"].get("interior", 0), item["status"].get("boundary", 0), item["status"].get("unreachable", 0), f"{item['limit_margin_deg_min']:.1f}", f"{item['limit_margin_deg_median']:.1f}"]
            for name, item in reach["by_split"].items()
        ],
    )
    lines += ["", "按工作区分区：", ""]
    lines += _table(
        ["分区", "点数", "interior", "boundary", "unreachable", "限位裕度最小值 / °"],
        [
            [region, item["count"], item["status"].get("interior", 0), item["status"].get("boundary", 0), item["status"].get("unreachable", 0), f"{item['limit_margin_deg_min']:.1f}"]
            for region, item in reach["by_region"].items()
        ],
    )
    lines += ["", "模型扰动下的可达性（每个目标 100 次随机实现；裕度先取每个（目标 × 实现）的最优解，再取全体最小值）：", ""]
    lines += _table(
        ["工况", "不可达比例", "interior 比例", "最优解限位裕度最小值 / °"],
        [
            [
                key,
                f"{item['unreachable_fraction']:.4f}",
                f"{item['interior_fraction']:.4f}",
                "—" if item["best_solution_margin_deg_min"] is None else f"{item['best_solution_margin_deg_min']:.1f}",
            ]
            for key, item in reach["under_disturbance"].items()
        ],
    )
    lines += ["", "## 4. 仿真模型与真机 Modified-DH 几何差异", ""]
    lines += _table(
        ["部件", "MuJoCo / m", "真机 DH / m", "差值 / mm"],
        [[row["segment"], f"{row['mujoco_m']:.6f}", f"{row['real_dh_m']:.6f}", f"{row['difference_mm']:+.3f}"] for row in geometry["segments"]],
    )
    lines += [
        "",
        f"肩部到 tcp 的总长：MuJoCo {geometry['shoulder_to_tcp_m']['mujoco']:.4f} m，真机 DH {geometry['shoulder_to_tcp_m']['real_dh']:.4f} m。"
        "仿真几何取自厂家 URDF（`jetarm_mujoco_source.urdf`），而实机 IK 使用 `transform.py` 中的 Modified-DH 参数："
        "同一台机械臂的两套标称模型在大臂、小臂上各相差约 5 mm，工具段相差 32 mm。"
        "关节范围不能直接比较：URDF 对 5 个关节统一使用对称的 ±2.09 rad，DH 模型使用以舵机中位为零点的非对称范围。",
        "真机 DH 关节限位（°）：" + "；".join(f"{k} [{v[0]}, {v[1]}]" for k, v in geometry["real_joint_limits_deg"].items()) + "。",
        "",
        "## 5. Original 基线（零动作）",
        "",
        f"策略：每步输出零动作 `np.zeros(6)`，无扰动环境。回合开始时 tcp 位于 ({original['tcp_at_reset_m'][0]:.4f}, {original['tcp_at_reset_m'][1]:.4f}, {original['tcp_at_reset_m'][2]:.4f}) m；"
        f"对 {original['targets']} 个测试目标的初始误差均值 {original['initial_error_mm']['mean']:.2f} mm（范围 {original['initial_error_mm']['min']:.2f}–{original['initial_error_mm']['max']:.2f} mm），"
        f"回合结束误差均值 {original['final_error_mm']['mean']:.2f} mm，成功 {original['successes']} 次。",
        "",
        "## 6. 扰动注入检查",
        "",
        f"只让 joint5 转动 0.1 rad 时 tcp 位移为 {injection['joint5_check']['tcp_displacement_m']['joint5']:.1e} m（joint4 同样转动时为 {injection['joint5_check']['tcp_displacement_m']['joint4']:.1e} m），"
        "即 joint5 绕通过 tcp 的工具轴自转、不改变 tcp 位置，因此关节限位监测只针对 joint1–joint4。各倍率下 4000 次重置的实测：",
        "",
    ]
    lines += _table(
        ["倍率", "视觉偏置 abs(xy) 最大 / mm（界）", "abs(z) 最大 / mm（界）", "零位偏置最大 / °（界）", "连杆误差最大 / mm（界）", "初始噪声 std / rad", "控制噪声 std / rad"],
        [
            [
                scale,
                f"{item['visual_bias_max_abs_mm'][0]:.3f}（{item['visual_bias_bound_mm'][0]:.1f}）",
                f"{item['visual_bias_max_abs_mm'][2]:.3f}（{item['visual_bias_bound_mm'][2]:.1f}）",
                f"{item['zero_offset_max_abs_deg']:.3f}（{item['zero_offset_bound_deg']:.2f}）",
                f"{item['link_error_max_abs_mm']:.3f}（{item['link_error_bound_mm']:.2f}）",
                f"{item['init_noise_std_rad']:.4f}",
                "—" if item["control_noise_std_rad"] is None else f"{item['control_noise_std_rad']:.4f}",
            ]
            for scale, item in injection["per_scale"].items()
        ],
    )
    semantics = injection["zero_offset_semantics"]
    link = injection["link_length_error_semantics"]
    lines += [
        "",
        "零位偏置语义：稳态下物理关节角与（指令 + 偏置）之差最大 "
        f"{semantics['physical_minus_command_plus_offset_deg_max_abs']:.4f}°，而策略看到的关节角与指令之差最大 "
        f"{semantics['observed_qpos_minus_command_deg_max_abs']:.4f}°，即执行端按“指令 + 偏置”跟踪、观测端并不知道偏置。"
        f"连杆误差语义：零位下 tcp 位移与各段误差之和的残差最大 {link['zero_pose_tcp_shift_minus_sum_of_errors_mm_max_abs']:.1e} mm，"
        f"模型中实际施加的误差与当回合采样值之差最大 {link['applied_minus_sampled_error_m_max_abs']:.1e} m（每回合先恢复标称值，无累积）。"
        f"相同 (seed, target) 在两个环境实例中的实现差异最大 {injection['same_seed_same_realisation_max_abs_diff']:.1e}，"
        "因此同一工况下不同策略面对的是完全相同的扰动实现（配对评估）。",
        "",
        "## 7. 与交接版环境的逐位回归",
        "",
        "把交接版 `pure_mujoco_env.py` 的 `reset()` / `step()` 原样抄入参考实现，在相同随机动作序列下逐步比较：",
        "",
    ]
    lines += _table(
        ["参数", "比较回合数", "比较步数", "回合长度一致", "观测最大差", "奖励最大差", "逐位一致"],
        [
            [
                "默认参数（无扰动）" if name == "default_arguments" else "旧扰动参数（高斯目标噪声 0.005、控制噪声 0.01、初始噪声 0.03）",
                item["episodes"],
                item["steps_compared"],
                item["same_episode_lengths"],
                item["max_abs_observation_diff"],
                item["max_abs_reward_diff"],
                item["identical"],
            ]
            for name, item in legacy.items()
        ],
    )
    defect = conditions["legacy_ppo_test_noise"]
    lines += [
        "",
        "## 8. 旧评估脚本的测试条件",
        "",
        f"`{defect['file']}` 的 `{defect['function']}()` 把两类 PPO 模型都放在**零噪声**测试集上评估，对应代码位置："
        + "；".join(f"第 {line['line']} 行 `{line['text']}`" for line in defect["zero_noise_lines"])
        + "。原表 4.7 中“无扰动 PPO 64.0% 对比扰动 PPO 61.0%”的比较双方都没有面对扰动，不能说明抗扰动能力。",
        "",
        f"旧 CEM 基线（`{conditions['legacy_cem_task']['file']}`）的成功判据是“夹爪两侧接触方块并抬升至少 "
        f"{conditions['legacy_cem_task']['lift_height_m']} m”，而 PPO 的判据是“tcp 进入目标 25 mm 范围（纯可达，不闭合夹爪）”，"
        "二者不是同一任务，成功率不可直接相除。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
