# 报告索引（reports/）

**最终汇总请读上一级 [摘要回报.md](../摘要回报.md) 和 [完整分析.md](../完整分析.md)。** 本目录保存各阶段报告原文，供追溯。

## analysis/ — 本轮分析与过程报告

| 文件 | 说明 |
|---|---|
| METHODOLOGY.md | 稳定精确抓取的方法学；单轴标定、多舵机协同、夹爪闭合、安全边界、未验证项 |
| TABLE_GAIN_REPORT.md | 打表前/后：固定 home 三轴 + ID1 38对初始角度 |
| START_SPECIFIC_REPORT.md | ID1 初始250/500、19对，按初始角度重标定（1.5s） |
| DURATION_REPORT.md | ID1 固定 home、19目标×5时长 |
| START_SPECIFIC_DURATION_REPORT.md | ID1 初始250/500 + 时长、19对 |
| ONESHOT_RAW_ANALYSIS.md | 一次指令原始数据统计（早期1–3轴版本） |
| ONESHOT_TUNING_PLAN.md | 一次指令 80% 的优化计划 |
| ID5_RESULT.md | ID5 全范围原始单指令表结果 |
| SAFETY_LIMITS.md | 安全限位（含 ID4 摄像头、ID10 限位；为过程快照） |
| CURRENT_RESULTS.md | 2026-12-17 14:25 的中间快照（已过期） |
| README_SNAPSHOT_20261217.md | 整理前顶层 README 的快照（已过期） |

**注意**：analysis/ 中部分文件是某一时刻的过程快照（尤其 CURRENT_RESULTS、README_SNAPSHOT、SAFETY_LIMITS 的“当前状态”部分）；最终状态、数据与结论以 [完整分析.md](../完整分析.md) 和 [data/README.md](../data/README.md) 为准。旧报告内的 `data/...`、`scripts/...` 路径是重组前的布局，现在的数据归类见 data/。

## legacy/ — 早期专项报告

| 文件 | 说明 |
|---|---|
| SUMMARY.md | 30°高样本量、第一/第二次、起点、路径、最短序列、0.05°、全轴验证的总汇（早期权威汇总） |
| report_highn.md | 30°高样本量原始报告；旧单次扫描的31°结论已被撤回 |
| report_minseq.md | 最短序列/路径 |
| report.md | 第一批早期报告（其31°结论已被取代） |
| FULL_TABLE_BASE.md | 基座闭环全表 A（802/198/1）与温度/669限制 |
| FULL_TABLE_PILOT.md | 3–100 pilot（闭环87/11/0；停稳单命令88/10） |
| ALL_JOINT_LOCK.md | 单组全臂姿态闭环 6/6 ≤1 tick |
| FAST_PRECISE_MOVE.md | 0.05°/0.5°可行性与硬件分辨率边界 |
| STATUS.md | 过程状态（2026-12-17 12:25/13:45） |
| README_20261215.md | 上一版顶层 README |
| background/、figures/ | 早期背景资料与图；部分报告通过这些相对路径引用 |

*报告原文保留，未改数值；最终归类后的数据请以 `../data/` 为准。*
