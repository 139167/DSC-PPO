# 六轴总线舵机精密定位与稳定抓取：当前资料汇总

**快照时间**：2026-12-17 14:25（Asia/Shanghai）  
**硬件**：Hiwonder 总线舵机 ID1/2/3/4/5/10，1000 tick = 240°，1 tick = 0.24°  
**工作目录来源**：`~/servo_lab`（机器人端）与本机 `report_20261215`、当前脚本
**注意**：本快照时机器人正在执行自动流水线（ID3 肘 0–1000 sweep，约到 command 683/1000）；ID4/ID5/ID10 尚未开始。因此文件夹中的 ID3 数据是未完成的快照，不是最终表。

## 先看这三份

1. **[METHODOLOGY.md](METHODOLOGY.md)**：稳定精确抓取的方法论（含单轴标定、多舵机协同、夹爪闭合、温控、安全边界、当前已实现/未验证部分）。
2. **[CURRENT_RESULTS.md](CURRENT_RESULTS.md)**：当前每个轴的结果、可复现数据、端点/温度限制、尚未完成项。
3. **`data/`**：当前所有关键数据（CSV/JSON）；**`scripts/`**：当前控制器与实验脚本；**`reports/`**：过程报告的完整副本。

## 当前结果一句话版

- **ID1 基座 0–1000 全表已完成**：802 个 0 tick、198 个 1 tick、目标 1000 不可达；可达 1000 点 max=1、1-tick=19.8%（按记录数据 A 通过）。
- **ID2 肩 0–1000 表已完成 sweep 与大部分纠偏**：810 个 0 tick、188 个 1 tick、2 个内部 gap（目标 137、141）、目标 1000 不可达；1-tick=18.84%，但 137/141 目前误差 −2/−3（待从上方接近重测修到 ≤1）。
- **ID3 肘**：安全 ramp 已验证 0/1000 可达，停稳 sweep 进行中（快照 command 683/1000）。
- **ID4 腕俯仰 / ID5 腕滚转 / ID10 夹爪**：待自动流水线继续。
- **6 轴共 6006 点全表尚未完成**；当前不能声称全目标完成。

## 多舵机一起运行

可以。SDK 的 `bus_servo_set_position` 支持一次命令多个 ID；**实际抓取/位姿控制**使用六轴同时下发、同时读数、同时纠偏（[scripts/coordinated_controller.py](scripts/coordinated_controller.py) 原型）。  
**为什么表格仍按单轴 sweep**：这是为了隔离每个舵机的静态命令→位置映射（其它关节固定），得到独立 0–1000 表；多轴同时运动时负载、姿态耦合会改变映射，所以运行时必须再用多轴闭环反馈，而不是把单轴表当开环真值。详见 METHODOLOGY 第 2/3 节。



## 最新要求（2026-12-17 14:55）：一次指令、不得二次调整、80% <1 tick

**当前原始单指令数据的结论：**

- ID1 基座：**752/1001 个 0 tick = 75.12%**；242 个 1 tick、6 个 gap、目标 1000 不可达 → **未达 80%**。
- ID2 肩：**771/1001 = 77.02%**；228 个 1 tick、1 个 gap、目标 1000 不可达 → **未达 80%**。
- ID3 肘：**805/1001 = 80.42%**；188 个 1 tick、2 个 gap、6 个不可达 → 达到 80% 统计线，但若其余也要 ≤1 tick 仍不满足。
- ID4/ID5/ID10 尚未完成原始单指令 sweep。
- 之前 final 表 802/810 的“通过 A”使用了闭环/above-approach，**不符合**这次的一次指令要求。

详见 [ONESHOT_RAW_ANALYSIS.md](ONESHOT_RAW_ANALYSIS.md) 与 [ONESHOT_TUNING_PLAN.md](ONESHOT_TUNING_PLAN.md)。

- 单指令控制器：[scripts/oneshot_controller.py](scripts/oneshot_controller.py)（只发一条目标指令，不做二次调整；默认先回固定 home 作定位准备，`--no-home` 可只发目标命令）。
- 单指令优化计划：[ONESHOT_TUNING_PLAN.md](ONESHOT_TUNING_PLAN.md)。
原始单指令表：`data/axis1_target_table_raw.csv`、`axis2_target_table_raw.csv`、`axis3_target_table_raw.csv`。

## 直接查表能保证任意角度吗？

**不能。** 当前通过 A 的基座全表不是一次查表下发一条命令就能复现：原始停稳单命令表为 752/242/6 gap（1-tick 24.35%，max 2），经过闭环/above-approach 纠偏后才达到 802/198/1（1-tick 19.8%）。表是**初值与记录**；运行时必须读取位置并闭环，详见 [METHODOLOGY.md](METHODOLOGY.md) 的“直接查表能否保证”一节。

## 关于 80%<1 tick

- 关于“80%<1 tick”：统计上基座 final 表为 802/1000 个 <1 tick（80.2%）、198 个 1 tick；但原始单命令表只有 752/1000 个 <1 tick（75.2%）且 6 个 >1 tick。80% 是统计验收，不是“任意角度直接查表”的保证。详见 METHODOLOGY。


## 打表前后对比（新增）

- 固定 home：ID1 0-tick 20.1%→75.2%、MAE 1.233→0.254；ID2 23.5%→77.1%；ID3 28.24%→80.9%。
- 不同初始角度（ID1，38对，45–54°C）：home 0 时 ≤1 tick 70%→100%；初始 250/500 时反而变差；初始 750 时 55.6%→77.8%；全体 ≤1 tick 63.2%→55.3%。当前 home 表不能保证任意初始角度。
- 详见 [TABLE_GAIN_REPORT.md](TABLE_GAIN_REPORT.md)。


## 按初始角度重新标定（新增）

- ID1，初始250/500，19对：direct ≤1 57.9%、home表 ≤1 21.1%、按初始角度表 ≤1 **100%**；MAE 1.579→**0.474**；max 5→**1**。
- 但0-tick仅 **52.6%**（47.4%为1 tick），仍达不到80%<1 tick。
- 详见 [START_SPECIFIC_REPORT.md](START_SPECIFIC_REPORT.md)。


## 时长维度（新增）

- ID1固定home，19目标×5时长：1.5s 0-tick 12/19；按目标选时长 **16/19=84.2%**；18/19位置随时长变化。
- 但仅是样本；详见 [DURATION_REPORT.md](DURATION_REPORT.md)。ID4/5/10的原始sweep已在后台启动。


## 安全限位（新增）

- ID4（腕俯仰，带摄像头）全范围 sweep 已停止，固件限位仍为 [0,1000]，摄像头机械安全范围**待用户确认**；ID4 已回到标准位附近。
- ID10 夹爪固件限位 [0,700]，实测机械可动约位置 **132–695**；已改扫 132–700，目标0–131/696–1000 将标不可达。
- 详见 [SAFETY_LIMITS.md](SAFETY_LIMITS.md)。


## ID10 夹爪原始单指令表（新增）

- 可达目标 **131–692**；不可达 0–130、693–1000。
- 0-tick 326、1-tick 219、gap 17（max 3）；可达目标 0-tick **58.0%**，未达 80%。
- 详见 [SAFETY_LIMITS.md](SAFETY_LIMITS.md)；数据 `data/axis10_target_table_raw.csv`。


## 按初始角度标定 + 时长（新增）

- ID1，s=250/500，19对：固定1.5s 0-tick 12/19；选时长后 **16/19=84.2% 0-tick**，**≤1 tick 100%**，max=1。
- 仅19点/2初始角度/1轴；ID10 0-tick 58%，ID4/ID5未完成；完整80%目标未达成。
- 详见 [START_SPECIFIC_DURATION_REPORT.md](START_SPECIFIC_DURATION_REPORT.md)。


## ID5 腕滚转原始表（新增）

- 全范围安全；0-tick 756、1-tick 244、目标0不可达；max=1；0-tick **75.6%**。
- 全 0–1000 完成；期间一次瞬时未生效已重试。详见 [ID5_RESULT.md](ID5_RESULT.md)。

## 快速定位文件

- 基座全表：`data/axis1_target_table_final.csv`，`reports/FULL_TABLE_BASE.md`
- 肩原始表：`data/axis2_target_table.csv`，肩合并表：`data/axis2_target_table_v2.csv`
- 肩纠偏结果：`data/axis2_corrections.csv`
- 基座/肩原始 sweep：`data/cmd_settle_base_*.csv`、`data/cmd_settle_axis2_0_1000.csv`
- 肘当前快照：`data/cmd_settle_axis3_0_1000_partial.csv`
- 控制器：`scripts/controller.py`（单目标闭环定位）、`scripts/coordinated_controller.py`（多舵机协同原型）
- 全表自动处理/汇总：`scripts/auto_pipeline.py`、`build_target_table.py`、`plan_corrections.py`、`lock_targets_settle.py`、`finalize_all.py`
- 过程报告：`reports/`；历史入口可看 `reports/README_20261215.md`、`reports/SUMMARY.md`、`reports/STATUS.md`

## 使用注意

- 不要把这些表当成“只发一次命令就永远准确”的开环表：舵机有回差/死区，且高通位置会随温度变化；精确动作必须使用位置反馈闭环。
- 目标 0–2 并非绝对不可达；低位是硬限位，实测会读 −1…3，需按 ≤1 tick 处理/记录。
- 当前没有力/电流反馈（SDK 可读位置、温度、电压/限位，但无读电流/夹持力接口）；因此“位置精度”不等于“抓取稳定”，稳定抓取必须做物体测试与夹持验证。
