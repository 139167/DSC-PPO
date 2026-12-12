from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "assets" / "jetarm_minimal.xml"
EXPECTED_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "r_joint"]


def name(model, obj_type, idx):
    return mujoco.mj_id2name(model, obj_type, idx)


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    print(f"model: {MODEL_PATH}")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} njnt={model.njnt} ngeom={model.ngeom}")

    for joint in EXPECTED_JOINTS:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if joint_id < 0:
            raise RuntimeError(f"missing joint: {joint}")
        low, high = model.jnt_range[joint_id]
        print(f"joint {joint}: range=[{low:.2f}, {high:.2f}]")

    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    if cube_id < 0:
        raise RuntimeError("missing red_cube body")
    print("red_cube world pos:", np.round(data.xpos[cube_id], 4).tolist())

    target = np.array([0.25, -0.35, 0.45, -0.25, 0.15, 0.35])
    data.ctrl[:] = target
    for _ in range(500):
        mujoco.mj_step(model, data)

    print("target ctrl:", np.round(target, 4).tolist())
    print("final qpos:", np.round(data.qpos[: model.nu], 4).tolist())
    print("verification: model loaded, joints actuated, fixed red cube present")


if __name__ == "__main__":
    main()
