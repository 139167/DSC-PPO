"""Chapter 5 diagrams: the real JetArm as it is actually built (no PPO inference on the arm).

Everything drawn here is taken from the files of ros2_reference/: the topics and services
used by grasp.py / pick_and_place.py / calibration.py, the selection logic of
search_kinematics_solutions_node.py, and the values of app_config/*.yaml.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from diagram_kit import DATA, DISTURBANCE, FEEDBACK, INK, LINE, MUTED, PROCESS, arrow, box, canvas, note
from plot_style import save

# three columns of 19 units with 9-unit gaps, wide enough for the topic labels
COLUMN_X = (23.0, 51.0, 79.0)
WIDTH = 19.0
HEIGHT = 17.0


def _polyline_arrow(ax, points, color=LINE, lw=1.2, ls="-"):
    """Arrow through a polyline, for routes that have to go round other boxes."""
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round")
    ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=13))


def _topic(ax, x, y, lines, size=6.5):
    """Topic name in two lines, the first above and the second below the arrow at height y."""
    for index, line in enumerate(lines):
        note(ax, x, y + 2.6 - index * 5.2, line, color=LINE, size=size, ha="center")


def draw_ros2_architecture() -> None:
    """Figure 5.2: nodes, topics and services of the ROS 2 deployment."""
    fig, ax = canvas(13.6, 7.6)
    row1, row2, row3 = 72.0, 42.0, 11.0
    left, right, mid = COLUMN_X[0], COLUMN_X[2], COLUMN_X[1]
    box(ax, 2, row1, 14, HEIGHT, "Orbbec Gemini Plus", ["RGB-D 相机", "640 × 480"], style=DATA, line_size=8.4)
    box(ax, left, row1, WIDTH, HEIGHT, "目标检测与三维定位", ["颜色阈值 · ROI · 透视变换", "config.yaml"])
    box(ax, mid, row1, WIDTH, HEIGHT, "手眼坐标变换", ["外参 extristric · 桌面平面 plane", "transform.yaml"])
    box(ax, right, row1, WIDTH, HEIGHT, "固化标定补偿", ["pixel / depth 偏置与尺度", "calibration.yaml"])
    arrow(ax, (16, row1 + 8.5), (left, row1 + 8.5))
    _topic(ax, (16 + left) / 2, row1 + 8.5, ["/depth_cam/", "rgb · depth"])
    arrow(ax, (left + WIDTH, row1 + 8.5), (mid, row1 + 8.5))
    arrow(ax, (mid + WIDTH, row1 + 8.5), (right, row1 + 8.5))

    box(ax, left, row2, WIDTH, HEIGHT, "抓取流程节点", ["grasp.py / pick_and_place.py", "上方 → 目标 → 上方"])
    box(ax, mid, row2, WIDTH, HEIGHT, "逆运动学节点", ["Modified-DH 解析解（transform.py）", "俯仰角搜索，取脉宽变化最小的解"])
    box(ax, right, row2, WIDTH, HEIGHT, "平滑插值", ["五次多项式", "set_pose_target_smooth"])
    arrow(ax, (left + WIDTH, row2 + 8.5), (mid, row2 + 8.5))
    _topic(ax, (left + WIDTH + mid) / 2, row2 + 8.5, ["/kinematics/", "set_pose_target"])
    arrow(ax, (mid + WIDTH, row2 + 8.5), (right, row2 + 8.5))

    box(ax, left, row3, WIDTH, HEIGHT, "总线舵机", ["HTD-35H ×3 · HTS-35H", "HX-12H · HTS-21H（夹爪）"], style=DATA, line_size=8.4)
    box(ax, mid, row3, WIDTH, HEIGHT, "STM32 Mini 拓展板", ["总线舵机协议转换", "底层硬件接口"])
    box(ax, right, row3, WIDTH, HEIGHT, "舵机控制节点", ["/servo_controller", "ServosPosition（脉宽）"])
    column_left, column_right = left + WIDTH / 2, right + WIDTH / 2
    arrow(ax, (column_right, row2), (column_right, row3 + HEIGHT))
    arrow(ax, (right, row3 + 8.5), (mid + WIDTH, row3 + 8.5))
    arrow(ax, (mid, row3 + 8.5), (left + WIDTH, row3 + 8.5))

    # the target point goes from the calibration stage down to the grasp node
    _polyline_arrow(ax, [(column_right, row1), (column_right, 65.0), (column_left, 65.0), (column_left, row2 + HEIGHT)])
    # written over the right half of that route, clear of where the dashed arrow below turns up
    note(ax, 71, 66.8, "基坐标系下的目标点 (x, y, z)", color=LINE, size=8.3, ha="center")
    # the current servo positions feed the solution selection of the IK node
    _polyline_arrow(ax, [(right + 4, row3 + HEIGHT), (right + 4, 35.5), (mid + 15, 35.5), (mid + 15, row2)], color=FEEDBACK[1], ls="--")
    note(ax, (right + 4 + mid + 15) / 2, 34.0, "当前舵机位置", color=FEEDBACK[1], size=7.8, ha="center")
    # the calibration node writes the extrinsics used by the hand-eye transform
    box(ax, 2, row2, 14, HEIGHT, "标定节点", ["calibration.py", "AprilTag + solvePnP"], style=DISTURBANCE, line_size=8.2)
    # routed through the gap between the rows so that it crosses no box; it turns up at the left end
    # of the hand-eye box, away from the label of the target point. It runs high enough for its own
    # label to clear the top of the grasp node.
    _polyline_arrow(ax, [(9, row2 + HEIGHT), (9, 62.5), (mid + 2.5, 62.5), (mid + 2.5, row1)], color=DISTURBANCE[1], lw=1.1, ls="--")
    note(ax, 22, 60.9, "写入 transform.yaml", color=DISTURBANCE[1], size=7.8, ha="center")
    note(ax, 2, 98.5, "实机 ROS 2 链路：传统视觉定位 + 逆运动学 + 舵机位置控制，不加载 PPO 策略", color=INK, size=10.8, ha="left")
    note(ax, 2, 94.6, "依据 ros2_reference 中的节点代码与 app_config 配置绘制", color=MUTED, size=8.8, ha="left")
    save(fig, "fig5_2_ros2_architecture.png")


def draw_deployment_flow() -> None:
    """Figure 5.3: data flow of one grasp, with the parameters that are actually configured."""
    fig, ax = canvas(13.6, 4.9)
    steps = (
        ("① RGB-D 视觉定位", ["Orbbec Gemini Plus", "$f_x$ = 521.9，$f_y$ = 525.1 px", "$c_x$ = 339.7，$c_y$ = 240.3 px"]),
        ("② 手眼坐标变换", ["外参 extristric（transform.yaml）", "AprilTag + solvePnP 标定", "桌面平面 plane 方程"]),
        ("③ 固化标定偏置补偿", ["calibration.yaml", "pixel [−12, −6] mm，y × 0.97", "depth [9, −3] mm"]),
        ("④ 逆运动学选解与限位校验", ["Modified-DH（transform.py）", "限位含 0.2° 裕量", "取脉宽变化最小的解"]),
        ("⑤ 平滑插值与舵机执行", ["五次多项式插值", "STM32 Mini 总线舵机", "脉宽 [0, 1000]"]),
    )
    width, gap, y, height = 16.6, 3.5, 40.0, 30.0
    for index, (title, lines) in enumerate(steps):
        x = 2 + index * (width + gap)
        box(ax, x, y, width, height, title, lines, title_size=9.6, line_size=7.8)
        if index:
            arrow(ax, (x - gap, y + height / 2), (x, y + height / 2))
    note(ax, 2, 84, "实机单次抓取的数据流（固定参数链路，不含策略在线推理）", color=INK, size=11.0, ha="left")
    box(ax, 2, 10, 96, 16, "两类参数的区别", [
        "固化的标定参数：③ 中的偏置与尺度、④ 中的 DH 长度与关节限位 —— 写在配置文件里，运行时不更新；",
        "PPO 策略：只在 MuJoCo 仿真中训练与评估（第 4 章），未部署到实机。",
    ], style=DISTURBANCE, line_size=9.4)
    save(fig, "fig5_3_deployment_flow.png")


def draw_grasp_sequence() -> None:
    """Figure 5.4: the pick sequence of grasp.py, in the order the node executes it."""
    fig, ax = canvas(13.6, 4.3)
    stages = (
        ("① 转向目标", ["move_toward", "关节 1 对准目标", "夹爪到预抓取位"]),
        ("② 移到上方", ["move_approach", "目标上方 +5 cm", "关节 1–4"]),
        ("③ 夹爪对齐", ["gripper_align", "关节 5 按目标", "角度转动"]),
        ("④ 下降到目标", ["move_target", "目标点逆解", "pitch ∈ [−90°, 90°]"]),
        ("⑤ 夹爪闭合", ["gripper_move", "夹爪舵机 10", "到抓取位"]),
        ("⑥ 提升撤离", ["move_retreat", "回到上方 +5 cm", "完成提升"]),
        ("⑦ 返回初始位", ["move_toward_init", "关节 2/3/4/5", "回预设位"]),
    )
    width, gap, y, height = 11.6, 2.5, 44.0, 32.0
    for index, (title, lines) in enumerate(stages):
        x = 2 + index * (width + gap)
        box(ax, x, y, width, height, title, lines, title_size=9.2, line_size=7.2)
        if index:
            arrow(ax, (x - gap, y + height / 2), (x, y + height / 2))
    arrow(ax, (4, 31), (96, 31), lw=1.4)
    note(ax, 50, 24.5, "一次抓取-提升的时间顺序（grasp.py 的 execute_pick_sequence）", color=INK, size=10.0, ha="center")
    note(ax, 2, 84, "实机抓取-提升执行流程：由抓取流程节点按固定顺序调用逆运动学与舵机指令完成", color=INK, size=11.0, ha="left")
    note(ax, 2, 11, "任一路径点无逆解时，IK 节点返回空脉宽且不下发指令，机械臂保持原位；平滑插值服务会跳过无解的路径点。",
         color=DISTURBANCE[1], size=9.0, ha="left")
    note(ax, 2, 5, "第 5.7 节对 G08 的排查正是从这一行为入手的。", color=DISTURBANCE[1], size=9.0, ha="left")
    save(fig, "fig5_4_grasp_sequence.png")
