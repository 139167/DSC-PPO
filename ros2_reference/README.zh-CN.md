# ROS2 真机参考代码目录说明

[English](README.md) | **简体中文**

本目录从真机工作空间归档 `ros2_ws.tar.gz` 中精选提取与本课题直接相关的核心控制、运动学、标定配置与 URDF 描述文件（已剥离编译产物 `build/`、`install/`、`log/`、第三方大模型示例及无关传感器节点）。

## 目录内容

- `kinematics/`：JetArm 五自由度机械臂运动学与逆解服务封装：
  - `transform.py`：Modified DH 参数表、真实连杆长度、5 轴关节限位、舵机脉宽↔角度映射函数。
  - `search_kinematics_solutions_node.py`：ROS2 逆运动学选解节点（含多解筛选与五次多项式平滑插值服务 `~/set_pose_target_smooth`）。
  - `kinematics_control.py` / `kinematics_demo.py`：客户端调用接口示例。
- `app_config/`：实机视觉—运动学标定与工作区配置：
  - `calibration.yaml`：`depth`、`kinematics`、`pixel` 三类偏置与尺度补偿参数。
  - `transform.yaml`：手眼外参矩阵、桌面平面方程与白区标定参数。
  - `config.yaml` / `positions.yaml`：相机标定区尺寸与预设目标位姿。
- `app_code/`：`calibration.py`、`grasp.py`、`pick_and_place.py`（实机标定与抓取执行逻辑参考）。
- `servo_controller/servo_controller.yaml`：6 路舵机 ID、脉宽上下限及中位配置。
- `peripherals/camera_info.yaml`：相机分辨率（640×480）、内参矩阵与畸变系数。
- `urdf/`：JetArm 6DOF 机械臂 URDF `.xacro` 模型与 MoveIt `joint_limits.yaml` / `kinematics.yaml`。

## 重要说明

1. 原 ROS2 工作空间中的 `forward_kinematics.so` 和 `inverse_kinematics.so` 为 Jetson Orin Nano（aarch64 Linux）平台编译的 Cython/C++ 共享库，**无法在通用 x86/Windows PC 上直接导入**，因此未打入本交接包。
2. **`sim_mujoco/` 已完全解耦**：当前仿真训练与评估均直接运行于纯 MuJoCo 引擎之上，无需连接真实机械臂或启动 ROS2 IK 服务即可独立执行全部训练、评估与绘图任务。
3. 本目录文件主要用于：
   - 核查真实机械臂几何尺寸、DH 参数、关节限位与标定偏置取值；
   - 支撑报告第 5 章硬件参数表、软件链路图重绘与 `G08` 典型失效案例的工程排查分析。
