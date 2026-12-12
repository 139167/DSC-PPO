# Real-robot grasp trials: data audit and statistics

[**English**](real_robot_analysis_notes.md) | [简体中文](real_robot_analysis_notes.zh-CN.md)

## 1. Data source and completeness

- Raw record file: `real_robot_40_trials.csv` (IDs `G01`–`G40`; planned as 4 regions × 2 conditions × 5 trials = 40).
- **Valid records: 39.** Row `G26` (right region, no disturbance) is entirely empty: both the deviation and the result are missing. **Every downstream analysis and report table must state "39 valid records (G26 missing)". Imputation or guessing of any kind is forbidden.**
- In the original Excel workbook, `G08`, `G10`, `G17` and `G27` contain embedded image references (`=DISPIMG(...)`). The original `.xlsx` was not archived, so the images themselves are unavailable, and there are no other real-robot comparison records or terminal logs. Fabricating real-robot images, run logs or comparison-group data is forbidden.

## 2. Exact statistics by region and condition

All statistics below are computed row by row from `real_robot_40_trials.csv` in Python.

### 2.1 Per-group details (8 groups)

| Region | Condition | Valid | Success | Success rate | Mean deviation (cm) | Median (cm) | Max (cm) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Center | No disturbance | 5 | 5 | 100.0% | 0.88 | 0.80 | 1.4 | G01–G05 all succeeded |
| Center | Disturbance | 5 | 4 | 80.0% | 1.80 | 1.20 | 4.5 | G14 failed at 4.5 cm |
| Right | No disturbance | 4 | 3 | 75.0% | 1.65 | 1.15 | 3.7 | G26 missing; G28 failed at 3.7 cm |
| Right | Disturbance | 5 | 2 | 40.0% | 4.06 | 4.20 | 5.6 | Only G31 and G33 succeeded |
| Left | No disturbance | 5 | 3 | 60.0% | 2.84 | 2.50 | 4.2 | G17 (4.2 cm), G20 (3.5 cm) failed |
| Left | Disturbance | 5 | 2 | 40.0% | 4.54 | 4.00 | 7.4 | G25 deviated by 7.4 cm |
| Edge | No disturbance | 5 | 2 | 40.0% | 4.54 | 4.60 | 7.2 | G36 (7.2 cm), G37 (4.6 cm), G39 (5.3 cm) failed |
| Edge | Disturbance | 5 | 2 | 40.0% | 8.32 | 5.50 | 16.0 | Includes extreme outliers G08 (16.0 cm), G10 (15.0 cm) |

### 2.2 Totals by condition

| Aggregate | Valid | Success | Success rate | Mean deviation (cm) | Median (cm) | Success deviation range (cm) | Failure deviation range (cm) |
|---|---:|---:|---:|---:|---:|---|---|
| No disturbance | 19 | 13 | 68.4% | 2.52 | 2.30 | [0.5, 3.0] | [3.5, 7.2] |
| Disturbance | 20 | 10 | 50.0% | 4.68 | 3.50 | [0.7, 3.0] | [4.0, 16.0] |
| **All valid trials** | **39** | **23** | **59.0%** | **3.63** | **2.80** | **[0.5, 3.0] (mean 1.73)** | **[3.5, 16.0] (mean 6.35)** |

> Note: the overall mean deviation is `(19*2.52 + 20*4.68)/39` ≈ 3.63 cm; the script can recompute it exactly and report two decimals.

## 3. Verified physical findings and failure-analysis material

### 3.1 Zero-overlap physical capture threshold (3.0 cm vs 3.5 cm)

Across the 39 valid trials:

- the **23 successful grasps** deviate **0.5–3.0 cm** (mean **1.73 cm**);
- the **16 failed grasps** deviate **3.5–16.0 cm** (mean **6.35 cm**).

The two sets are completely separated with no overlap. This indicates that the gripper's effective opening and contact-capture tolerance is about **3.0 cm**: once the visual localization error, hand-eye projection error and external disturbance add up beyond 3.0 cm, an offset grasp, empty grasp or knocked-over object is inevitable.

### 3.2 Two distinct real-robot failure modes

1. **Mode 1: ordinary over-tolerance error (3.5–7.4 cm, 14/16 = 87.5% of all failures)**
   - Occurred in center-with-disturbance (`G14`, 4.5 cm), left (`G17` 4.2 cm, `G20` 3.5 cm, `G21` 4.0 cm, `G22` 5.7 cm, `G25` 7.4 cm), right (`G28` 3.7 cm, `G32` 5.2 cm, `G34` 4.2 cm, `G35` 5.6 cm), edge-without-disturbance (`G36` 7.2 cm, `G37` 4.6 cm, `G39` 5.3 cm) and edge-with-disturbance (`G06` 5.5 cm).
   - Characteristics: the target is still inside the IK-reachable workspace, but the end-effector deviation caused by RGB-D depth/pixel error, residual extrinsic calibration error, servo backlash and external disturbance exceeds the 3.0 cm physical capture margin.
2. **Mode 2: edge-workspace IK limit violation / configuration jump (15.0–16.0 cm, 2/16 = 12.5% of all failures)**
   - Concentrated in the edge-with-disturbance group: **`G08` (16.0 cm; original note `ik range record?`)** and **`G10` (15.0 cm)**.
   - Using `ros2_reference/kinematics/transform.py` (5-DOF arm and limits `joint1∈[-120.2°,120.2°]`, `joint2∈[-180.2°,0.2°]`, `joint3∈[-120.2°,120.2°]`, `joint4∈[-200.2°,20.2°]`, `joint5∈[-120.2°,120.2°]`) and the selection logic in `search_kinematics_solutions_node.py`: when the target sits at the workspace edge and the disturbance pushes it further out, some pitch angles have analytic IK solutions that hit joint limits or no feasible solution; the solver then switches to a distant feasible pose or stays at a safe parking pose, producing the 15–16 cm jumps.

### 3.3 Basis for the "single-failure localization" analysis

Chapter 5 uses **`G08` (edge, disturbance, 16.0 cm, original note `ik range record?`)** as the case study and writes a structured investigation based strictly on the real parameters in `ros2_reference/`:

1. **Observation**: the deviation jumps to 16.0 cm, far beyond the ordinary over-tolerance range (3.5–7.4 cm).
2. **Perception and coordinate transform**: using `peripherals/camera_info.yaml`, `app_config/transform.yaml` and `calibration.yaml`, an error caused only by RGB-D depth/pixel offsets (millimetre to centimetre level) should stay within a few centimetres and cannot explain a 16 cm deviation.
3. **Kinematic solution and limits**: using `kinematics/transform.py` (5-DOF structure, `link1=link2=0.1294 m`, wrist pitch `joint4∈[-200.2°, 20.2°]`) and `search_kinematics_solutions_node.py`, an edge target plus disturbance approaches or exceeds the 5-DOF reachable boundary, so IK is constrained by joint limits and cannot reach the target.
4. **Engineering conclusion**: distinguish "perception/calibration-level error (3.5–7.4 cm ordinary failures)" from "kinematic reachability boundary (15–16 cm edge jumps)" and bound the real-robot conclusions accordingly: the real experiments verify deployability, per-region behaviour and physical failure mechanisms, and do not claim that the real statistics prove the superiority of any method.
