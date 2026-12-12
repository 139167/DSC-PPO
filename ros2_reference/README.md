# ROS 2 real-robot reference code

[**English**](README.md) | [简体中文](README.zh-CN.md)

This directory is a curated extract of the real-robot workspace archive (`ros2_ws.tar.gz`): the control, kinematics, calibration and URDF files directly relevant to this project. Build artefacts (`build/`, `install/`, `log/`), third-party LLM examples and unrelated sensor nodes have been removed.

## Contents

- `kinematics/`: JetArm 5-DOF kinematics and IK service wrapper:
  - `transform.py`: Modified-DH parameter table, real link lengths, 5-axis joint limits, servo pulse ↔ angle mapping.
  - `search_kinematics_solutions_node.py`: ROS 2 IK selection node (multi-solution filtering and a quintic-polynomial smoothing service `~/set_pose_target_smooth`).
  - `kinematics_control.py` / `kinematics_demo.py`: client call examples.
- `app_config/`: real-robot vision–kinematics calibration and workspace configuration:
  - `calibration.yaml`: `depth`, `kinematics` and `pixel` offsets plus scale compensation.
  - `transform.yaml`: hand-eye extrinsic matrix, table plane equation and white-region calibration.
  - `config.yaml` / `positions.yaml`: camera calibration-area size and preset target poses.
- `app_code/`: `calibration.py`, `grasp.py`, `pick_and_place.py` (reference for real calibration and grasp execution).
- `servo_controller/servo_controller.yaml`: 6 servo IDs, pulse limits and neutral positions.
- `peripherals/camera_info.yaml`: camera resolution (640×480), intrinsic matrix and distortion coefficients.
- `urdf/`: JetArm 6DOF URDF `.xacro` model and MoveIt `joint_limits.yaml` / `kinematics.yaml`.

## Important notes

1. `forward_kinematics.so` and `inverse_kinematics.so` in the original ROS 2 workspace are Cython/C++ shared libraries built for Jetson Orin Nano (aarch64 Linux). They **cannot be imported directly on a generic x86/Windows PC** and are therefore not included in this handoff package.
2. **`sim_mujoco/` is fully decoupled**: simulation training and evaluation run directly on the plain MuJoCo engine; no real arm or ROS 2 IK service is needed for training, evaluation or plotting.
3. These files are mainly used to:
   - verify the real arm's geometry, DH parameters, joint limits and calibration offsets;
   - support the hardware parameter table and software-pipeline diagram in Chapter 5 of the report, and the engineering analysis of the `G08` failure case.
