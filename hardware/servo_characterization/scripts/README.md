# 脚本说明（scripts/）

这些脚本用于 Hiwonder 总线舵机（`ros_robot_controller` SDK，`/dev/ttyUSB0`）。数据整理没有运行任何脚本。

## 目录

### control/ — 控制、建表、纠偏与安全

| 文件 | 作用 |
|---|---|
| oneshot_controller.py | **一次指令控制器**：用给定原始表查一个目标命令，不做二次闭环；默认先回固定 home（`--no-home` 只发目标命令） |
| controller.py | 单目标闭环定位（表初值+反馈；不是一次指令） |
| coordinated_controller.py | 多舵机协同位姿控制原型（同时下发/读取/纠偏；未做物体抓取验证） |
| build_target_table.py | `sweep` → 原始目标表（0tick/1tick/gap/unreachable） |
| sweep_cmd_settle.py | 带安全 guard 的停稳 sweep（规范版） |
| ramp_probe.py | 0/1000 安全 ramp 探测 |
| goto_standard.py | 回标准 pose（只对超过阈值偏差的轴发命令） |
| plan_corrections.py / lock_targets_settle.py / merge_corrections.py / verify_targets_settle.py | 闭环纠偏计划、执行、合并与核验（非一次指令） |
| finalize_all.py | 计划中的全轴合并工具（ID4 未完成，未用于最终结论） |

### experiments/ — 本轮提升实验与诊断

- `table_gain_axis1.py`：ID1 打表前/后、不同初始角度 38 对。
- `start_specific_axis1.py`：ID1 初始 250/500 按初始角度重标定 19 对。
- `duration_test_axis1.py`：ID1 固定 home，19目标×时长。
- `start_specific_duration_axis1.py`：ID1 初始250/500 + 时长。
- `sweep_cmd_settle_retry.py`：对“目标没生效、仍停 home”的瞬时事故重试一次（ID5 用；仍保留其它保护）。
- `sweep_cmd_settle_limited.py`：对已知低位平台关闭“8 点无位移”保护（ID10 用）；**不应作为其他轴的通用配置**。
- `ramp_range.py`：给定 lo/hi 的安全 ramp。
- `probe_axis.py`、`diag_board.py`、`diag_battery.py`、`read_limits.py`、`home_id10.py`、`retract_id4.py`、`auto_pipeline.py`、`raw_pipeline.py`（历史重复/远程版本在 archive/）。

### archive/ — 历史脚本

早期探测、坏点扫描、序列/拟合、full_table 旧版、sweep_bad、30°实验脚本等。保留供追溯；不要把它们当作最终控制器。

## 运行环境与安全

- 机器人端工作目录 `~/servo_lab`；需 `source /opt/ros/humble/setup.bash` 和 `source ~/ros2_ws/install/setup.bash`。
- 只运行一个控制进程；同时只控制一台串口。
- 先确认其它轴处于标准保持姿态；不要同时对 ID4 做全范围动作（摄像头机械限位未确认）。
- ID10 固件 angle_limit 为 `[0,700]`；实际目标可达131–692；不要命令 0–130/693–1000 作为有效范围。
- 起停稳判断：位置连续5次变化≤1，等0.4s，取5次中位数。温度没有主动恒温。
- ID10 可用 `sweep_cmd_settle_limited.py --start 74 --end 700 --no-stall-guard`（仅此低位平台）；ID5 可用 `sweep_cmd_settle_retry.py --start 41 --end 1000`。这些保护参数只适用于对应的已确认工况。
- 单指令控制器示例：

```bash
python3 scripts/control/oneshot_controller.py \
  --axis 1 --target 500 \
  --table data/01_target_tables/raw/axis1_target_table_raw.csv
```

`--no-home` 表示不再回 home，只发目标命令；表本身是 home→target 表，非 home 起始不保证。

## 边界

- 这些脚本读到的只有位置/温度/电压/限值；没有力/电流反馈。
- `controller.py`/`coordinated_controller.py` 是闭环；不满足一次指令口径。
- `oneshot_controller.py` 只保证用表命令一次动作；是否达到 1 tick 取决于该轴/初始角度/温度条件。
