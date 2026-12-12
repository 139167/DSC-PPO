import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    path = ROOT / path
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def markdown_table(rows):
    if not rows:
        return "尚未生成统一评估结果。"
    fields = [
        "method",
        "train_disturbance",
        "success_rate",
        "mean_error_mm",
        "median_error_mm",
        "p90_error_mm",
        "max_error_mm",
        "std_error_mm",
        "failure_count",
    ]
    lines = ["|" + "|".join(fields) + "|", "|" + "|".join(["---"] * len(fields)) + "|"]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            if field == "success_rate" and value != "":
                value = f"{float(value):.3f}"
            elif field.endswith("_mm") and value != "":
                value = f"{float(value):.3f}"
            values.append(str(value))
        lines.append("|" + "|".join(values) + "|")
    return "\n".join(lines)


def main():
    split_config_path = ROOT / "data/target_splits/split_config.json"
    split_config = {}
    if split_config_path.exists():
        split_config = json.loads(split_config_path.read_text(encoding="utf-8"))

    summary_rows = read_csv("results/baseline_ablation_summary.csv")
    skipped_path = ROOT / "results/evaluation_skipped.txt"
    skipped = skipped_path.read_text(encoding="utf-8").strip() if skipped_path.exists() else ""

    dependency_lines = []
    for module in ["gymnasium", "stable_baselines3", "mujoco", "numpy", "matplotlib"]:
        try:
            __import__(module)
        except Exception as exc:
            dependency_lines.append(f"- `{module}`：不可用（{exc.__class__.__name__}: {exc}）")
        else:
            dependency_lines.append(f"- `{module}`：可用")

    completed = [
        "- 已部署目标点划分脚本，并生成 train / validation / test 三个独立目标点集合。",
        "- 已部署原始系统、数值优化系统、无扰动 PPO、扰动 PPO 的训练和统一评估脚本。",
        "- 已部署结果绘图脚本，可生成数据集分布图、成功率图、误差指标图和扰动消融图。",
    ]
    if summary_rows:
        completed.append("- 已生成统一评估结果表。")
    else:
        completed.append("- 统一评估结果尚未生成；需要在具备 MuJoCo / PPO 依赖的 WSL 环境中完成四组方法训练/评估。")

    files = [
        "experiments/common.py",
        "experiments/split_targets.py",
        "experiments/train_numeric_optimization.py",
        "experiments/train_ppo_no_disturbance.py",
        "experiments/train_ppo_with_disturbance.py",
        "experiments/evaluate_all_methods.py",
        "experiments/plot_results.py",
        "experiments/write_report.py",
        "data/target_splits/train_targets.csv",
        "data/target_splits/val_targets.csv",
        "data/target_splits/test_targets_100.csv",
        "data/target_splits/split_config.json",
        "results/baseline_ablation_summary.csv",
        "results/per_target_results.csv",
        "figures/dataset_split_workspace.png",
        "figures/baseline_success_rate.png",
        "figures/baseline_error_metrics.png",
        "figures/disturbance_ablation.png",
    ]

    split_lines = []
    if split_config:
        split_lines.extend(
            [
                f"- 随机种子：`{split_config['seed']}`",
                f"- 目标点采样范围：x={split_config['sampling_ranges_m']['x']} m，y={split_config['sampling_ranges_m']['y']} m，z={split_config['sampling_ranges_m']['z']} m",
            ]
        )
        for name, payload in split_config["splits"].items():
            split_lines.append(
                f"- {name}: {payload['count']} 点，路径 `{payload['path']}`，用途：{payload['usage']}"
            )
        split_lines.append("- test set 是否参与训练或模型选择：否。")
    else:
        split_lines.append("- 尚未找到 `data/target_splits/split_config.json`。")

    report = f"""# MuJoCo 数据集划分、基线和消融实验报告

## 1. 实验完成情况

{chr(10).join(completed)}

## 2. 新增/修改文件列表

{chr(10).join(f'- `{item}`' for item in files)}

## 3. 数据集划分说明

{chr(10).join(split_lines)}

## 3.1 当前运行环境依赖状态

{chr(10).join(dependency_lines)}

正式训练和统一评估不再依赖 LK/IK 服务，但需要上述 MuJoCo / PPO 训练依赖可用。

## 4. 方法定义

- 原始系统：不使用 IK，不使用 PPO，MuJoCo position actuator 保持零补偿动作，作为未优化基线。
- 数值优化系统：不使用 PPO，不使用 IK，使用 random search 搜索固定 actuator 动作，并在 validation set 上选择配置，是非强化学习数值优化基线。
- 无扰动 PPO 优化系统：不使用 IK，使用 PPO 直接学习 MuJoCo position actuator 控制策略，训练时关闭目标观测扰动、控制噪声和初始关节扰动。
- 扰动 PPO 优化系统：不使用 IK，使用 PPO 直接学习 MuJoCo position actuator 控制策略，训练时加入目标观测噪声、控制噪声和初始关节扰动，这是本文主方法。

四类方法在最终评估时均使用同一个独立 test set：`data/target_splits/test_targets_100.csv`。

## 5. 统一评估结果

{markdown_table(summary_rows)}

"""
    if skipped:
        report += f"""评估跳过项：

```text
{skipped}
```

"""

    report += """## 6. 图像路径

- `figures/dataset_split_workspace.png`：展示 train / validation / test 目标点在工作空间中的分布。
- `figures/baseline_success_rate.png`：对比四类方法在独立 test set 上的成功率。
- `figures/baseline_error_metrics.png`：对比 mean / median / p90 末端误差。
- `figures/disturbance_ablation.png`：重点比较无扰动 PPO 与扰动 PPO。

## 7. 结论边界

- 当前实验只能说明方法在该 MuJoCo 独立测试集合上的表现。
- 不声称 PPO 优于所有传统标定方法；数值优化基线目前采用 random search，不能代表全部传统标定方法。
- 不声称扰动训练已经严格证明真实机械臂鲁棒性；扰动训练只能说明仿真随机扰动条件下的差异。
- 不声称实机性能提升已经被充分验证；真机部分应表述为闭环部署与功能演示，除非后续补充大规模真机量化对照。

## 8. 后续可写入论文的信息摘要

可用于论文第4章的信息：

- 数据集划分：使用固定随机种子生成 train / validation / test 三个目标点集合，test set 为 100 点且不参与训练和模型选择。
- 基线方法：原始系统和数值优化系统。
- 消融方法：无扰动 PPO 优化系统和扰动 PPO 优化系统。
- 主要结果：以 `results/baseline_ablation_summary.csv` 为准。
- 结论边界：结果限定在 MuJoCo 独立测试集合上，不直接外推到所有传统方法或真实机械臂大规模性能。
"""

    (ROOT / "MUJOCO_DATASET_BASELINE_ABLATION_REPORT.md").write_text(report, encoding="utf-8")
    print("wrote MUJOCO_DATASET_BASELINE_ABLATION_REPORT.md")


if __name__ == "__main__":
    main()
