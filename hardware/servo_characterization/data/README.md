# 数据目录说明（data/）

所有数据均为 CSV/JSON。目录按用途分类；**原始测量值未修改**。所有文件的路径、行数和 SHA-256 见 `DATA_MANIFEST.csv`。

## 结构

```text
data/
├── README.md
├── DATA_MANIFEST.csv
├── 01_target_tables/
│   ├── raw/                 # 原始单指令表（本文分析主数据）
│   ├── closed_loop/         # 闭环纠偏对照表（不符合一次指令口径）
│   └── ...
├── 02_sweeps/               # 停稳 home→command sweep；含合并文件
│   └── incomplete_unsafe/   # ID4 部分数据（不完整/不安全，不用于最终表）
├── 03_experiments/          # 打表提升/初始角度/时长/闭环纠偏
├── 04_baseline_history/     # pilot、早期30°、作废/部分数据、重复副本
└── 05_metadata/             # axis1_meta.json
```

## 1. 原始单指令目标表

`01_target_tables/raw/axis{1,2,3,5,10}_target_table_raw.csv`。每行 1001 个目标（0–1000），列为：
`axis,target,command,position,error,status,temp,home_pos,settle_home,settle`。

状态：
- `0tick`：停稳位置 = 目标（误差 0，即 <1 tick）；
- `1tick`：恰好差 1 tick；
- `gap`：可达但原始单命令最小误差 >1；
- `unreachable`：超范围/物理不可达。

原始汇总（与 `raw/summary.csv` 一致）：

| ID | 角色 | home | 可达目标 | 0-tick | 1-tick | gap | 不可达 | 可达 0-tick | 最大可达误差 | 不可达目标 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 基座 | 0 | 1000 | 752 | 242 | 6 | 1 | 75.20% | 2 | 1000 |
| 2 | 肩 | 589 | 1000 | 771 | 228 | 1 | 1 | 77.10% | 2 | 1000 |
| 3 | 肘 | 868 | 995 | 805 | 188 | 2 | 6 | 80.90% | 2 | 6 个端点 |
| 5 | 腕滚转 | 520 | 1000 | 756 | 244 | 0 | 1 | 75.60% | 1 | 0 |
| 10 | 夹爪 | 524 | 562 | 326 | 219 | 17 | 439 | 58.01% | 3 | 0–130、693–1000 |

- `all_available_raw_target_tables.csv`：上述五张原始表合并（5005 行；多了 role/home 列，按 axis,target 排序；不是 6006 行，ID4 未完成）。
- `summary.csv`：逐轴统计。`pct_zero_reachable` 的分母是所有可达目标（含 gap）；如果只按0/1点作分母，个别数字会略有不同。
- **ID4 没有目标表**；其部分 sweep 在 `02_sweeps/incomplete_unsafe/`，不能当结果。

## 2. 闭环对照表（不是一次指令）

`01_target_tables/closed_loop/`：
- `axis1_target_table_final.csv`：802/198/0 gap/1 unreachable，max=1，1-tick 19.8%；闭环 A 记录。
- `axis1_target_table_v2.csv`：801/198/1/1，max=2；闭环中间版。
- `axis2_target_table_v2.csv`：810/188/2/1，max=3；137/141 两个 gap 未修好。
- `summary.csv`：这三张表的统计。**这些表使用了闭环/above-approach，不能用于“一次指令、不二调整”的结论。**

## 3. Sweep 数据

`02_sweeps/`：
- 基座：`cmd_settle_base_0_110.csv` + `cmd_settle_base_111_1000.csv`；合并 `cmd_settle_base_0_1000_combined.csv`（1001 行）。
- 肩：`cmd_settle_axis2_0_1000.csv`（1001）。
- 肘：`cmd_settle_axis3_0_1000.csv`（1001）。
- 腕滚转 ID5：`cmd_settle_axis5_0_1000_partial.csv`（0–40）+ `cmd_settle_axis5_41_1000.csv`（41–1000）；合并 `cmd_settle_axis5_0_1000_combined.csv`（1001）。0–40 后有一次瞬时未生效，从41起用 retry 脚本完成。
- 夹爪 ID10：`cmd_settle_axis10_74_700.csv`（74–700，命令范围受机械reachable限制；不能外推 0–73）。
- `incomplete_unsafe/cmd_settle_axis4_partial_unsafe.csv`：ID4 的部分数据，**不安全/不完整，不进入任何最终统计**。
- sweep 列：`axis,command,home,home_pos,settle_home,position,settle,temp,time`。
- 所有 sweep 为“先回 home，再发命令，停稳取中位数”；固定时长 sweep 不在本目录（时长实验见下）。

## 4. 实验数据（`03_experiments/`）

### table_gain/
- `table_gain_axis1.csv`：ID1，初始0/250/500/750、38对；打表前 direct 与固定 home 表后结果。
- `table_gain_axis1_summary.json`：汇总。
- `fixed_home_direct_vs_table_all_axes.csv`：ID1/2/3/5/10 五轴的固定 home 打表前/后指标（我整理时由 sweep/raw 表推导）。
- 固定 home 提升摘要：ID1 0-tick 20.1→75.2、ID2 23.5→77.1、ID3 28.24→80.9、ID5 21.0→75.6、ID10 19.2→58.0。

### start_specific/
- `start_specific_axis1.csv`：ID1 初始250/500、19对，每个点 direct / 固定home表 / 按初始角度表（1.5s）。
- `start_specific_axis1_summary.json`：汇总（direct 15.8%0tick, home表0%, start_specific 52.6%; ≤1 direct57.9/home21.1/start100）。

### duration/
- `duration_test_axis1.csv`：固定 home，19目标 × 5时长（0.5/1/1.5/2.5/3.0 s）。列含 start/target/command/duration/position/error/temp。
- `start_specific_duration_axis1.csv`：初始250/500、19对 × 4时长（0.5/1/1.5/2.5 s），使用按初始角度标定的命令。
- `duration_by_duration_summary.csv`、`duration_union_summary.csv`：整理时生成的派生汇总（固定home19 与 按初始角度19 分别在1.5s及选时长后的 best 结果）。两者选时长后 union 16/19=84.2% 0-tick，≤1 19/19，max=1。
- 这些数据只有19个目标/2个初始角度/1轴；不能代表全1001或6轴。

### closed_loop_corrections/
- `axis1_corrections.csv`、`axis2_corrections.csv`：闭环纠偏过程记录；不是一次指令数据。

## 5. 历史与作废/部分数据

- `04_baseline_history/pilots/`：`full_table_pilot*.csv`，pilot 1–15（前中期闭环/搜索实验，用于历史对照；pilot15 的 87/11/0 是闭环结果，不是一次指令）。
- `04_baseline_history/legacy_30deg/`：早期30°高样本量/最短序列/all_joint_lock 数据（`base_sequence_*`, `base_minseq`, `all_joint_lock`, `sweep_home`, `tune_bad`）。
- `04_baseline_history/invalid_or_partial/`：固定1.4s waited（作废）或部分数据（`axis1_cmd_111_1000*`, `cmd_sweep_base_0_110`, `sweep_bad*`, partial等），**不进入统计**。
- `04_baseline_history/duplicates/`：`axis1_target_table.csv`、`axis2_target_table.csv`、`axis3_target_table.csv` 与对应 `*_raw.csv` 经 MD5 完全相同；保留作来源核对。
- `05_metadata/axis1_meta.json`：基座全表 metadata（802/198/1、温度、669等）。

## 6. 关键口径

- 1 tick = 0.24°，1000 tick=240°。
- 误差 = 停稳后 5 次位置中位数 − 目标。`<1 tick` 等价于 0 tick；`≤1 tick` 含0/1。
- 温度逐行记录；没有主动恒温；高点结果温度依赖。
- 固定 home 表在换初始角度/姿态后不保证有效；按初始角度/时长实验见上述文件，但只覆盖 ID1 样本。
- ID10 固件 angle_limit `[0,700]`；实测目标可达131–692（0–130、693–1000不可达）；ID4 摄像头安全范围未确认、本轮不处理。

## 7. 数据校验

`DATA_MANIFEST.csv` 列出 data/ 下全部文件（除本清单本身）的相对路径、类别、行列数、字节数和 SHA-256。重新整理前已有重复/历史文件都保留在 `04_baseline_history/`，没有被删除。
