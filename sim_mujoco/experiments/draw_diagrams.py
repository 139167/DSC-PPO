"""Redrawn system and flow diagrams of the revised report (Chinese labels, 300 DPI).

    python experiments/plot_revised_figures.py --only diagrams

Chapter 3 / 4 (this module):
  fig3_2_closed_loop_control.png   closed-loop reaching task: what the policy sees and does,
                                   where the four disturbances act, what "success" measures
  fig4_3_training_pipeline.png     training, validation-based model selection, one-shot test
Chapter 5 (draw_deployment.py):
  fig5_2_ros2_architecture.png     ROS 2 node / topic / service architecture of the real arm
  fig5_3_deployment_flow.png       data flow of one grasp on the real arm
  fig5_4_grasp_sequence.png        pick sequence executed by the grasp node
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from diagram_kit import CRITERION, DATA, DISTURBANCE, FEEDBACK, LINE, PROCESS, arrow, box, cjk_font, canvas, note
from plot_style import save


def use_cjk() -> None:
    plt.rcParams["font.family"] = [cjk_font(), "DejaVu Sans"]


def draw_closed_loop() -> None:
    """Figure 3.1: the reaching task as a closed loop and the four disturbance entry points."""
    fig, ax = canvas(13.2, 6.8)
    top, bottom = 64.0, 36.0
    height = 16.0
    box(ax, 2, top, 23, height, "状态观测 $o_t$（21 维）", ["目标观测(3) · TCP(3)", "关节角(6) · 指令(6) · 误差(3)"])
    box(ax, 31, top, 17, height, "Actor 策略 $\\pi_\\theta$", ["PPO：MLP 64-64", "CEM：线性策略"])
    box(ax, 54, top, 18, height, "动作 $a_t \\in [-1, 1]^6$", ["× 0.08 rad 叠加到指令", "再限幅到关节范围"])
    box(ax, 78, top, 20, height, "位置舵机", ["kp = 70，kv = 9", "跟踪（指令 + 零位偏置）"])
    arrow(ax, (25, top + 8), (31, top + 8))
    arrow(ax, (48, top + 8), (54, top + 8))
    arrow(ax, (72, top + 8), (78, top + 8))

    box(ax, 78, bottom, 20, 14, "MuJoCo JetArm 模型", ["五自由度 + 夹爪", "连杆误差改变几何"])
    box(ax, 54, bottom, 18, 14, "TCP 位置", ["tcp site 的真实位置"])
    box(ax, 31, bottom, 17, 14, "跟踪误差", ["$e$ = 目标观测 − TCP"])
    arrow(ax, (88, top), (88, bottom + 14))
    arrow(ax, (78, bottom + 7), (72, bottom + 7))
    arrow(ax, (54, bottom + 7), (48, bottom + 7))
    arrow(ax, (31, bottom + 7), (24, top), rad=0.25, color=FEEDBACK[1], label="闭环反馈", label_at=0.45, label_offset=(-3.0, -1.0))

    # the four disturbance sources and where they enter
    note_y = 92.5
    box(ax, 2, note_y - 4, 23, 9, "", ["视觉观测噪声 U(±5 mm, ±3 mm)"], style=DISTURBANCE, line_size=9.0, dashed=True)
    box(ax, 50, note_y - 4, 26, 9, "", ["执行噪声 0.01 rad / 初始位形噪声 0.03 rad"], style=DISTURBANCE, line_size=9.0, dashed=True)
    box(ax, 78, note_y - 4, 20, 9, "", ["关节零位偏差 U(±1.5°)"], style=DISTURBANCE, line_size=9.0, dashed=True)
    box(ax, 78, 19, 20, 9, "", ["连杆长度误差 U(±2 mm)"], style=DISTURBANCE, line_size=9.0, dashed=True)
    for start, end in (((13.5, note_y - 4), (13.5, top + height)), ((63, note_y - 4), (63, top + height)), ((88, note_y - 4), (88, top + height)), ((88, 28), (88, bottom))):
        arrow(ax, start, end, color=DISTURBANCE[1], lw=1.1, ls="--")
    note(ax, 36.5, 93.0, "四类扰动", color=DISTURBANCE[1], size=10.5, ha="center")

    # what is measured
    box(ax, 2, 19, 21, 9, "", ["真实目标 $p^{*}$（不含噪声）"], style=DATA, line_size=9.0)
    box(ax, 2, 4.5, 96, 9.5, "", ["成功判据：$\\|\\mathrm{TCP} - p^{*}\\|_2 \\leq 25$ mm　（误差始终对真实目标计算，而不是对带噪声的观测）"], style=CRITERION, line_size=9.6)
    arrow(ax, (12.5, 19), (12.5, 14), color=CRITERION[1], lw=1.1, ls="--")
    arrow(ax, (63, bottom), (63, 14), color=CRITERION[1], lw=1.1, ls="--")
    save(fig, "fig3_2_closed_loop_control.png")


def draw_training_pipeline() -> None:
    """Figure 4.2: training, validation-based selection and the single final test."""
    fig, ax = canvas(13.2, 6.4)
    box(ax, 2, 70, 22, 16, "训练目标集（200 点）", ["train_targets.csv"], style=DATA)
    box(ax, 30, 66, 34, 24, "训练：统一预算 40 万步", ["PPO：每轮采样 256 步，共 1,563 轮", "CEM：种群 25 × 每候选 5 个回合", "种子 20260817 / 18 / 19 各训一次"])
    box(ax, 70, 70, 28, 16, "训练扰动", ["w/o Dist.：无扰动", "w/ Dist.：1.0× 复合扰动"], style=DISTURBANCE)
    arrow(ax, (24, 78), (30, 78))
    arrow(ax, (70, 78), (64, 78))

    box(ax, 30, 40, 34, 18, "定期验证", ["每 2,500 步（CEM：每代）", "60 个验证目标 × {无扰动, 1.0×}"])
    box(ax, 70, 40, 28, 18, "模型选择", ["验证成功率最高者", "并列时取平均误差最小者"], style=DATA)
    arrow(ax, (47, 66), (47, 58))
    arrow(ax, (64, 49), (70, 49))
    arrow(ax, (36, 58), (36, 66), rad=-0.5, color=FEEDBACK[1], label="继续训练", label_at=0.5, label_offset=(-6.5, 0.0))
    box(ax, 2, 40, 22, 18, "验证目标集（60 点）", ["val_targets.csv", "只用于模型选择"], style=DATA)
    arrow(ax, (24, 49), (30, 49))

    box(ax, 30, 8, 34, 18, "独立测试（只做一次）", ["100 个测试目标 × 13 种工况", "× 3 个评估种子"])
    box(ax, 70, 8, 28, 18, "结果表与图", ["主表 · 鲁棒性曲线", "消融 · 失效分类"])
    box(ax, 2, 8, 22, 18, "测试目标集（100 点）", ["test_targets_100.csv", "不参与训练与模型选择"], style=DATA)
    ax.plot([84, 84, 47], [40, 33, 33], color=LINE, lw=1.25, solid_joinstyle="round")
    arrow(ax, (47, 33), (47, 26))
    ax.text(
        65.5, 33.0, "选定检查点（best_model.zip / cem_policy.json）",
        ha="center", va="center", fontsize=8.4, color=LINE,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.8),
    )
    arrow(ax, (24, 17), (30, 17))
    arrow(ax, (64, 17), (70, 17))
    save(fig, "fig4_3_training_pipeline.png")


def draw_all() -> None:
    from draw_deployment import draw_deployment_flow, draw_grasp_sequence, draw_ros2_architecture

    use_cjk()
    draw_closed_loop()
    draw_training_pipeline()
    draw_ros2_architecture()
    draw_deployment_flow()
    draw_grasp_sequence()
