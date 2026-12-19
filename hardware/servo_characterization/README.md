# 六轴总线舵机一次指令标定：资料包（最终整理）

**整理日期**：2026-12-17  
**硬件**：Hiwonder 总线舵机 ID1/2/3/4/5/10；1000 tick = 240°，1 tick = 0.24°  
**状态**：**“6 轴 0–1000、一次指令不二次调整、各轴 80% 目标点 <1 tick”尚未达成**。ID4 因摄像头机械限位未确认、出于安全考虑暂不处理；其余数据与结论见下。

## 离线复核（不连接机器人）

`analysis/verify_hardware_numbers.py` 只读取本包的归档 CSV，重新计算 39 次抓取的区间估计与检验、五轴查表统计、多起始位置/时长实验的关键数字，并逐项断言；不需要 ROS 2 或舵机 SDK。

```bash
python -m pip install -r requirements-analysis.txt
python analysis/verify_hardware_numbers.py          # 逐项 PASS
python analysis/verify_hardware_numbers.py --json   # 机器可读汇总
```

## 先读两个文件

1. **[摘要回报.md](摘要回报.md)** — 一页式正式摘要，适合先看结论。
2. **[完整分析.md](完整分析.md)** — 将本文件夹所有分析报告、数据结果、方法和限制汇总到一个文件；看这一份即可了解全局。

辅助索引：

- **[data/README.md](data/README.md)** — 数据目录、分类说明、统计口径；原始数据都在 `data/` 下。
- **[data/DATA_MANIFEST.csv](data/DATA_MANIFEST.csv)** — 所有数据文件的路径、行数、校验值。
- **[scripts/README.md](scripts/README.md)** — 控制器、实验脚本、历史脚本说明。
- **[reports/README.md](reports/README.md)** — 所有详细报告（`reports/analysis/` 为本次分析，`reports/legacy/` 为早期专项）。

## 最终结论速览

| ID | 角色 | 固定 home 原始单指令 0-tick | 状态 |
|---:|---|---:|---|
| 1 | 基座 | 75.2% | 有全表；未达 80% |
| 2 | 肩 | 77.1% | 有全表；未达 80% |
| 3 | 肘 | 80.9% | 有全表；2 个 gap >1 tick |
| 4 | 腕俯仰 | — | **暂不处理**；摄像头机械限位、安全范围待确认 |
| 5 | 腕滚转 | 75.6% | 全范围安全；完整表 |
| 10 | 夹爪 | 58.0% | 实测可达目标 131–692；0–130/693–1000 不可达 |

- **固定 home 时，查表比直接按目标下发有效得多**：ID1 0-tick 20.1%→75.2%，MAE 1.233→0.254；ID2 23.5%→77.1%；ID3 28.24%→80.9%；ID5 21.0%→75.6%；ID10 19.2%→58.0%。
- **但固定 home 表不能保证任意初始角度**：ID1 在 38 对“初始角度 × 目标”中，固定 home 表的 ≤1 tick 63.2%→55.3%，MAE 1.395→1.605；初始 250/500 反而变差。
- **按初始角度重标 + 同一条指令选择运动时长**后，ID1 的 19 点样本达到 84.2% 0-tick、100% ≤1 tick、max=1；但只覆盖 2 个初始角度/19 个目标/1 轴，且“时长可变”尚未得到用户确认。
- 早期基座闭环表（802 个 0 tick、198 个 1 tick、max=1、1-tick 19.8%）是**闭环/above-approach 纠偏**结果，不是“一次指令、不二次调整”的结果。
- 没有做真实物体抓取验证；SDK 没有力/电流反馈；位置精度不等于稳定抓取。

## 目录结构

```text
precision_arm_20261217/
├── README.md                本索引
├── 摘要回报.md              一页摘要
├── 完整分析.md              所有分析汇总（总结到一个文件）
├── data/                    数据（按用途分类）
│   ├── 01_target_tables/    raw 与 closed_loop 目标表
│   ├── 02_sweeps/           停稳 command sweep
│   ├── 03_experiments/      table_gain / start_specific / duration / corrections
│   ├── 04_baseline_history/ pilot、早期30°专项、无效/部分数据、重复副本
│   ├── 05_metadata/         axis1_meta.json
│   ├── README.md            数据目录说明
│   └── DATA_MANIFEST.csv
├── scripts/                 控制、实验、历史脚本
│   ├── control/             控制器、建表、纠偏、安全脚本
│   ├── experiments/         提升实验、ramp、诊断、retry/limited sweep
│   └── archive/             早期探测与试验脚本
└── reports/                 详细报告
    ├── analysis/            本轮分析报告（METHODOLOGY、TABLE_GAIN…）
    ├── legacy/              早期专项报告、图表、background
    └── README.md
```

## 数据口径

- `data/01_target_tables/raw/` 是**原始单指令表**：固定 home，一个命令后停稳读数，不做二次调整。
- `data/01_target_tables/closed_loop/` 是**闭环纠偏后的表**：会对完成误差、状态等有额外序列；**不满足一次指令口径**，只保留作对照。
- 状态：`0tick` = 误差 0（<1 tick）；`1tick` = 恰好 1 tick；`gap` = 可达但第一步单命令最小误差 >1；`unreachable` = 超出可达范围/机械限位。
- 百分比以各表实际可达点（`status != unreachable`）为分母；`0tick` 与 `1tick` 的具体分母见 `data/README.md`。
- 温度没有主动恒温；每条 sweep 行记录了温度。高点结果依赖温度，不能把单一表跨温度无条件外推。
- ID4 的部分 sweep、ID10 的低位/高位不可达、ID5 的一次瞬时事务重试，均在完整分析中说明。

## 数据来源与整理说明

- 原始数据来自机器人端 `~/servo_lab` 以及本机 `report_20261215`、`reports/` 中的历史报告。
- 本次整理只做**归类、合并、汇总和索引**，没有改动原始测量值；原始副本仍在 `data/04_baseline_history/`。
- `data/04_baseline_history/duplicates/` 中的 `axis1_target_table.csv`、`axis2_target_table.csv`、`axis3_target_table.csv` 与同轴 `*_raw.csv` 经 MD5 确认完全相同，保留作来源核对。
- `data/02_sweeps/incomplete_unsafe/` 中只有 ID4 的部分 sweep，**不可作为完整表**。
- 早期报告里的 `data/...` / `scripts/...` 链接采用的是重组前的目录；当前统一以本文件和 `data/README.md` 的索引为准。

## 当前机械臂状态

最后一次实验结束后返回标准 home 附近；ID4 保持约 997，未再运动。当前没有正在运行的控制任务。整理数据时没有驱动机器人。
