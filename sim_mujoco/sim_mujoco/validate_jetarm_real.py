from pathlib import Path

import mujoco
import numpy as np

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

MAIN_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5"]
GRIPPER_JOINTS = ["r_joint", "l_joint", "l_in_joint", "l_out_joint", "r_in_joint", "r_out_joint"]
ACTUATORS = ["joint1_pos", "joint2_pos", "joint3_pos", "joint4_pos", "joint5_pos", "gripper_pos"]


def mj_name(model, obj_type, idx):
    return mujoco.mj_id2name(model, obj_type, idx)


def joint_range(model, joint_name):
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise RuntimeError(f"missing joint: {joint_name}")
    return model.jnt_range[joint_id]


def actuator_id(model, actuator_name):
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
    if aid < 0:
        raise RuntimeError(f"missing actuator: {actuator_name}")
    return aid


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    initial_qpos = np.array(command_to_qpos(INITIAL_COMMAND))
    data.qpos[:] = initial_qpos
    data.ctrl[:] = qpos_to_ctrl(initial_qpos)
    mujoco.mj_forward(model, data)

    print(f"model: {MODEL_PATH}")
    print(f"nq: {model.nq}")
    print(f"nv: {model.nv}")
    print(f"nu: {model.nu}")
    print(f"joints: {[mj_name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]}")
    print(f"actuators: {[mj_name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]}")

    for joint in MAIN_JOINTS + GRIPPER_JOINTS:
        low, high = joint_range(model, joint)
        print(f"{joint}: range=[{low:.2f}, {high:.2f}]")

    for actuator in ACTUATORS:
        actuator_id(model, actuator)

    red_cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    if red_cube_id < 0:
        raise RuntimeError("missing red_cube body")
    if tcp_id < 0:
        raise RuntimeError("missing tcp site")

    print("initial pulse command:", INITIAL_COMMAND)
    print("initial qpos:", np.round(initial_qpos, 4).tolist())
    print("red_cube position:", np.round(data.xpos[red_cube_id], 4).tolist())
    print("tcp position at initial command:", np.round(data.site_xpos[tcp_id], 4).tolist())

    data.ctrl[:] = np.array([0.25, -0.35, 0.45, -0.25, 0.15, 0.6])
    for _ in range(500):
        mujoco.mj_step(model, data)

    print("final qpos:", np.round(data.qpos, 4).tolist())
    print("validation: real mesh JetArm model loaded, actuated, and gripper command tested")


if __name__ == "__main__":
    main()
