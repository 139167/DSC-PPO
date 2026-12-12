from pathlib import Path

import mujoco
import mujoco.viewer

from pulse_to_mujoco import command_to_qpos, qpos_to_ctrl

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "assets" / "jetarm_real" / "jetarm_compiled_scene.xml"

INITIAL_COMMAND = {
    1: 500,
    2: 560,
    3: 130,
    4: 500,
    5: 500,
    10: 200,
}


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    qpos = command_to_qpos(INITIAL_COMMAND)
    data.qpos[:] = qpos
    data.ctrl[:] = qpos_to_ctrl(qpos)
    mujoco.mj_forward(model, data)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
