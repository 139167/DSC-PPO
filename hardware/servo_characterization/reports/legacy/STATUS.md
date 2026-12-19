# 当前状态与下一步（2026-12-17 12:25）

## 已完成

- 基座 ID1 **0–1000 全表**：802 0 tick / 198 1 tick / 目标 1000 不可达；可达 1000 点 1-tick 19.8%，max 1。报告 [FULL_TABLE_BASE.md](FULL_TABLE_BASE.md)，数据 `data/axis1_target_table_final.csv`。
- 基座 3–100 A：87/11/0（闭环）；停稳单命令表 88/10/0。
- 关键发现：
  - 大行程必须停稳（1.8–3.6 s）；1.4 s 数据作废。
  - 工作温度未固定；基座高点对温度敏感（999 在 50 °C 为 1 tick，40–43 °C 差 3–6）。
  - 低端硬限位读数 −1…3 抖动；目标 0–5 误差 ≤1；0–2 不是绝对不可达。
  - 目标 669 需 home→900→669 从上方接近。
  - 纠偏计划：`plan_corrections.py` 根据可达点数计算所需 0-tick 转化数；`lock_targets_settle.py` 已修复 status/停稳/温度暂停。
  - 已加 sweep 安全 guard：位置偏离命令 >80 tick、连续 8 点不动、home 连续 3 次偏差>20、温度 70/60；异常 `sys.exit(2)`。

## 正在运行

- 肩 ID2 停稳 sweep 已完成（1001 点，home=589，温度 35–55 °C）。原始表 771 0 tick / 228 1 tick / 1 内部 gap / 目标 1000 不可达，1-tick 22.82%；需要至少 29 个 1-tick 转 0。数据：`data/cmd_settle_axis2_0_1000.csv`；原始目标表：`data/axis2_target_table.csv`。
- **自动流水线已启动**（后台作业 `bash-2fad227ac8954697`，`auto_pipeline.py`，13:03:50 开始）：
  - 顺序：肩 ID2 纠偏（stop-after-zeros=39）→ 回到标准姿态 → ID3/ID4/ID5/ID10 逐个“安全 ramp 探测 → 0–1000 停稳 sweep → 反演 → 计划 → 纠偏 → 回标准姿态”；
  - 任一 ramp/sweep 触发安全 guard（位置偏离 >80、8 点不动、温度）会非零退出并停止流水线；
  - 预计需要多小时，当前正在肩纠偏。
  - 结束后：
    1. 取 `cmd_settle_axis2_0_1000.csv`；
    2. `build_target_table.py --axis 2 --files ... --out axis2_target_table.csv`；
    3. `plan_corrections.py --table ... --out-targets axis2_targets.txt`；
    4. `lock_targets_settle.py --axis 2 --home 589 --table ... --targets-file ... --out axis2_corrections.csv --max-steps 5 --local-range 10 --stop-after-zeros <plan stop> --temp-limit 70 --temp-resume 60`；
    5. 合并并检查 A；内部 gap 失败者用从上方两段式（如基座 669）单独修；
    6. `goto_standard.py` 回到标准姿态（`{1:0,2:589,3:868,4:999,5:520,10:524}`）。

## 下一步（其余轴）

- 轴顺序：ID3(肘, home=868)、ID4(腕俯仰, home=999)、ID5(腕滚转, home=520)、ID10(夹爪, home=524)。
- 先做 `ramp_probe.py --axis <id> --home <home> --step 50` 的安全范围探测（从 home 分段到 0/1000，带位置/温度 abort）；确认无碰撞/卡死后再全 sweep。
- 全 sweep 用 `sweep_cmd_settle.py --axis <id> --home <home> --start 0 --end 1000 --out ... --temp-limit 70 --temp-resume 60`。
- 标准保持姿态固定为 `{1:0,2:589,3:868,4:999,5:520,10:524}`（各关节 home 即该姿态的对应值）。
- 每个轴都按 build→plan→correction→merge 流程，目标 max≤1、1-tick≤20%；不可达端点和内部 gap 要单独记录。
- 6 轴共 6006 点的目标表尚未全部完成；不要声称完成。

## 重要文件

- 控制器/采集：`scripts/sweep_cmd_settle.py`、`scripts/lock_targets_settle.py`、`scripts/build_target_table.py`、`scripts/plan_corrections.py`、`scripts/merge_corrections.py`
- 安全探测：`scripts/ramp_probe.py`、`scripts/probe_axis.py`、`scripts/goto_standard.py`
- 报告：`FULL_TABLE_BASE.md`、`FULL_TABLE_PILOT.md`


## 进展补充（2026-12-17 13:45）

- 肩 ID2 纠偏已结束（stop-after-zeros=39）：合并表 **810 0tick / 188 1tick / 2 内部 gap（137,141）/ 目标 1000 不可达**；1-tick=18.84%（可达 1000 点）。max 仍失败，因为 137/141 轨迹温度漂移后落到 −2/−3；之后用新的 above-approach 兜底重跑这两个点。表：`axis2_target_table_v2.csv`；纠偏：`axis2_corrections.csv`。
- 自动流水线已回标准姿态并完成 ID3（肘）安全 ramp：从 home=868 下行到 0（位置 6）、上行到 1000（位置 997），未触发 abort；现在正在运行 ID3 的 0–1000 停稳 sweep（`cmd_settle_axis3_0_1000.csv`）。
- `lock_targets_settle.py` 已加入 **above-approach** 兜底：home→高命令→target（offset 50/100/200/300/500，t/t±1），用于处理停稳单命令死区跳过的内部 gap；axes3–10 的自动纠偏将使用该版本。
- 目标 137/141/669 等内部 gap 的最终表需要在流水线结束后单独补测/重跑；不能把这些点留成 >1 tick。
