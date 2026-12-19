# background — 这条线的背景证据

本子文件夹包含主总结所依据的两部分背景实验；不包含其他轴、长测、差距角扫描。

## 1. 初始 30 次 A/B（29→30 vs 0→30）

- 报告：[30trial_report.md](30trial_report.md)
- 数据：[data/report_data.csv](data/report_data.csv)
- 脚本：[scripts/run_experiment.py](scripts/run_experiment.py)
- 图：[figures/](figures/)
- Excel：[HTD-25H_基座舵机误差实验_20261213.xlsx](HTD-25H_基座舵机误差实验_20261213.xlsx)
- 说明：早期报告标题写 HTD-25H；基座后续核对为 HTD-35H；实验对象是同一物理基座 ID1。本报告误差 = 实测 − 目标（负=低于目标）。
- 这条线的起点证据：A（29→30，更近）低于目标 5.60 tick，B（0→30，更远）5.13 tick；A 反而多低 0.47 tick（p=0.007，<1 tick）。

## 2. 反馈修正

- 最多 3 次：[base_trim_test.md](base_trim_test.md)（10 次，10/10 在 ±1，最终平均绝对 0.60；7 次 1 步、3 次 2 步）
- 最多 5 次：[base_trim_more.md](base_trim_more.md)（10 轮，9/10 精确 0，最终平均绝对 0.10，平均 3.0 次；1 轮 −1）
- 数据：`data/base_trim_test.csv`、`data/base_trim_more.csv`
- 脚本：`scripts/base_trim_test.py`、`scripts/base_trim_more.py`
- 说明：反馈报告误差 = 目标 − 实测（正=低于目标）。这两份是“3–5 次修正”的背景，不是当前最优方法；当前高样本量单次 130（31.2°）共 10/10 精确。

## 3. 说明

- 其他轴（ID2/ID5）、597 次差距角长测在原 `../../report/` 中，不在本专题。
- 本专题的当前结论见 `../SUMMARY.md`、`../report_highn.md`、`../report_minseq.md`。
