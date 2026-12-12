# MuJoCo 模型资产与验证脚本

本目录包含 JetArm 6DOF 的 MuJoCo 模型（MJCF/URDF/STL）与一组独立的可行性验证脚本。它不修改 ROS 2 描述、launch、控制器、IK 或 PPO 设计。

## 模型来源

- `assets/jetarm_real/jetarm_compiled_scene.xml`：默认仿真场景（机器人 + 桌面 + 光照），`experiments/common.py` 的 `DEFAULT_MODEL_PATH` 指向它。
- `assets/jetarm_real/jetarm_mujoco_source.urdf`：由实机 ROS 2 URDF 清洗（去掉 `gazebo`/`transmission`、补执行器与阻尼）得到的源文件。
- `compile_urdf_to_mjcf.py` → `jetarm_compiled.xml`；`build_compiled_scene.py` → `jetarm_compiled_scene.xml`。
- `pulse_to_mujoco.py`：舵机脉宽 ↔ 弧度 ↔ 执行器指令换算。

## 验证

```bash
# 仓库根目录下执行；需要先 pip install -r sim_mujoco/requirements.txt
python sim_mujoco/sim_mujoco/verify_mujoco.py        # 模型可加载、关节齐全、位置执行器可控
python sim_mujoco/sim_mujoco/validate_jetarm_real.py # 用实机初始脉宽验证位形
python sim_mujoco/sim_mujoco/view_jetarm_real.py     # 交互查看（需要图形会话）
```

`verify_mujoco.py` 检查 MuJoCo 能否加载模型、找到预期关节、用位置目标驱动，并保持场景中的固定红块。
