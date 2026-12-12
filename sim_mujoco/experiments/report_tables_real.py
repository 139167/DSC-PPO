"""Chapter 5 tables of the revised report: real-arm parameters and the 39 recorded trials.

The hardware list is quoted from docs/hardware_specs_jetarm.md; every kinematic or
calibration value is read from ros2_reference/ or from the environment audit, and the trial
statistics from the files analyze_real_robot_trials.py wrote.
"""

from __future__ import annotations

import json

import pandas as pd
import yaml

from common import ROOT
from report_tables import RESULTS, table

ROS2 = ROOT.parent / "ros2_reference"
REGION_CN = {"center": "中心", "left": "左侧", "right": "右侧", "edge": "边缘"}
# the order of the original record sheet
REGION_ORDER_CN = ["center", "right", "left", "edge"]
SEGMENT_CN = {
    "shoulder height (base to joint2)": "底座高度（基座到 joint2）",
    "upper arm (joint2 to joint3)": "大臂（joint2 到 joint3）",
    "forearm (joint3 to joint4)": "小臂（joint3 到 joint4）",
    "wrist offset (joint4 to joint5)": "腕部偏置（joint4 到 joint5）",
    "tool (joint5 to tcp / fingertip)": "工具段（joint5 到 tcp / 指尖）",
}
LINK_KEYS = ("base_link", "link1", "link2", "link3", "tool_link")


def calibration_values() -> dict:
    """depth / kinematics / pixel offsets and scales of app_config/calibration.yaml."""
    return yaml.safe_load((ROS2 / "app_config" / "calibration.yaml").read_text(encoding="utf-8"))


def table_hardware() -> str:
    rows = [
        ("主控计算单元", "Jetson Orin Nano", "1", "Ubuntu + ROS 2 Humble；视觉检测、坐标变换、IK 求解与控制节点"),
        ("深度视觉传感器", "Orbbec Gemini Plus RGB-D 相机", "1", "彩色图像与深度图，输出目标三维位置"),
        ("底层拓展控制板", "STM32 Mini 拓展板", "1", "总线舵机协议转换、电源管理与底层硬件接口"),
        ("总线舵机（关节 1–3）", "Hiwonder HTD-35H", "3", "基座旋转与大臂、小臂关节"),
        ("总线舵机（关节 4）", "Hiwonder HTS-35H", "1", "腕部俯仰关节"),
        ("总线舵机（关节 5）", "Hiwonder HX-12H", "1", "末端旋转关节"),
        ("总线舵机（夹爪）", "Hiwonder HTS-21H", "1", "二指平行连杆夹爪（ID = 10）"),
        ("电源", "19 V 2.37 A 与 12 V 5 A 适配器", "各 1", "分别为计算单元与舵机驱动板供电"),
    ]
    return table(["模块", "型号 / 规格", "数量", "在系统中的功能"], rows)


def _geometry() -> dict:
    audit = json.loads((RESULTS / "environment_audit.json").read_text(encoding="utf-8"))
    return audit["sim_vs_real_geometry"]


def real_link_lengths() -> dict:
    """Modified-DH lengths of transform.py as the audit read them, by variable name."""
    geometry = _geometry()
    by_segment = {row["segment"]: row["real_dh_m"] for row in geometry["segments"]}
    keys = (
        "shoulder height (base to joint2)", "upper arm (joint2 to joint3)", "forearm (joint3 to joint4)",
        "wrist offset (joint4 to joint5)", "tool (joint5 to tcp / fingertip)",
    )
    return dict(zip(LINK_KEYS, (by_segment[key] for key in keys)))


def table_dh() -> str:
    links = real_link_lengths()
    roles = ("底座到 joint1 坐标系的高度", "大臂长度", "小臂长度", "腕部连杆长度", "末端夹持器长度")
    used = ("base_link", "link1", "link2", "link3", "link3 + tool_link = " + f"{links['link3'] + links['tool_link']:.11f}".rstrip("0").rstrip("."))
    link_rows = [
        (name, f"{links[name]:.11f}".rstrip("0").rstrip("."), role, expression)
        for name, role, expression in zip(LINK_KEYS, roles, used)
    ]
    geometry = _geometry()
    ranges, maps = geometry["real_joint_limits_deg"], geometry["real_servo_pulse_maps"]
    limit_rows = []
    for index in range(1, 6):
        name = f"joint{index}"
        low, high = ranges[name]
        pulse = maps[f"{name}_map"]
        limit_rows.append((name, index, f"[{low}, {high}]", f"[{pulse[3]:.0f}, {pulse[4]:.0f}]", f"{pulse[5]:.0f}", f"[{pulse[0]:.0f}, {pulse[1]:.0f}]"))
    limit_rows.append(("r_joint（夹爪）", 10, "—", "—", "—", "[0, 1000]，初始位 700"))
    return (
        "**连杆长度（Modified-DH，源自 `ros2_reference/kinematics/transform.py`）**\n\n"
        + table(["变量", "数值 / m", "含义", "IK 求解时的取值"], link_rows)
        + "\n\n**关节限位与舵机脉宽映射**\n\n"
        + table(["关节", "舵机 ID", "软件限位 / °（含 0.2° 裕量）", "脉宽两端对应的角度 / °", "脉宽中位对应的角度 / °", "脉宽范围"], limit_rows)
    )


def table_geometry() -> str:
    geometry = _geometry()
    rows = [(SEGMENT_CN[row["segment"]], f"{row['mujoco_m']:.6f}", f"{row['real_dh_m']:.6f}", f"{row['difference_mm']:+.3f}") for row in geometry["segments"]]
    total = geometry["shoulder_to_tcp_m"]
    rows.append(("肩部到 tcp 的总长", f"{total['mujoco']:.4f}", f"{total['real_dh']:.4f}", f"{(total['mujoco'] - total['real_dh']) * 1000:+.1f}"))
    return table(["部件", "MuJoCo 模型 / m", "真机 Modified-DH / m", "差值 / mm"], rows)


def table_calibration() -> str:
    values = calibration_values()
    labels = {"depth": "depth（深度测距）", "kinematics": "kinematics（运动学输出）", "pixel": "pixel（图像像素定位）"}
    rows = []
    for key, label in labels.items():
        offset = "，".join(f"{value:g}" for value in values[key]["offset"])
        scale = "，".join(f"{value:g}" for value in values[key]["scale"])
        scaled = "、".join(f"{axis} 轴 × {value:g}" for axis, value in zip("xyz", values[key]["scale"]) if value != 1.0)
        rows.append((label, offset, scale, scaled or "无尺度补偿"))
    return table(["模块", "offset（x, y, z）/ m", "scale（x, y, z）", "尺度补偿"], rows)


def real_summary() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "real_robot_summary.csv", low_memory=False).set_index(["scope", "region", "condition"])


def real_extra() -> dict:
    return json.loads((RESULTS / "real_robot_summary.json").read_text(encoding="utf-8"))


def table_real_groups() -> str:
    summary = real_summary()
    rows = []
    for region in REGION_ORDER_CN:
        for condition, condition_label in (("without", "无扰动"), ("with", "有扰动")):
            item = summary.loc[("group", region, condition)]
            rows.append((
                REGION_CN[region], condition_label, int(item["planned"]), int(item["valid"]), int(item["successes"]),
                f"{item['success_rate'] * 100:.1f}%", f"{item['mean_deviation_cm']:.2f}", f"{item['median_deviation_cm']:.2f}",
                f"{item['max_deviation_cm']:.1f}", "G26 记录缺失" if (region, condition) == ("right", "without") else "",
            ))
    return table(["区域", "工况", "计划次数", "有效次数", "成功次数", "成功率", "平均偏差 / cm", "中位偏差 / cm", "最大偏差 / cm", "备注"], rows)


def table_real_totals() -> str:
    summary = real_summary()
    rows = []
    for scope, condition, label in (
        ("condition", "without", "无扰动合计"), ("condition", "with", "有扰动合计"), ("overall", "all", "全部有效样本"),
    ):
        item = summary.loc[(scope, "all", condition)]
        rows.append((
            label, int(item["valid"]), int(item["successes"]), f"{item['success_rate'] * 100:.1f}%", f"{item['mean_deviation_cm']:.2f}",
            f"{item['median_deviation_cm']:.2f}",
            f"{item['success_deviation_min_cm']:.1f}–{item['success_deviation_max_cm']:.1f}（均值 {item['success_deviation_mean_cm']:.2f}）",
            f"{item['failure_deviation_min_cm']:.1f}–{item['failure_deviation_max_cm']:.1f}（均值 {item['failure_deviation_mean_cm']:.2f}）",
        ))
    return table(["汇总", "有效次数", "成功次数", "成功率", "平均偏差 / cm", "中位偏差 / cm", "成功样本偏差范围 / cm", "失败样本偏差范围 / cm"], rows)


def table_real_modes() -> str:
    modes = pd.read_csv(RESULTS / "real_robot_failure_modes.csv", low_memory=False)
    labels = {
        "perception_or_calibration_miss": "偏差超出夹爪捕获容差（感知 / 标定级误差）",
        "workspace_boundary_outlier": "边缘工作区 IK 限位越界或构型跳变",
    }
    rows = []
    for mode, label in labels.items():
        part = modes[modes["failure_mode"] == mode].sort_values("trial")
        rows.append((
            label, len(part), f"{len(part) / len(modes) * 100:.1f}%", f"{part['deviation_cm'].min():.1f}–{part['deviation_cm'].max():.1f}",
            "、".join(part["trial"]),
        ))
    return table(["失效模式", "次数", "占失败比例", "偏差范围 / cm", "记录编号"], rows)
