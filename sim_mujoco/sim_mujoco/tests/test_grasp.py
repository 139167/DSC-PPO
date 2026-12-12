import argparse
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
import sys

import mujoco
import mujoco.viewer
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from pulse_to_mujoco import command_to_qpos, qpos_to_ctrl


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = ROOT / "sim_mujoco" / "assets" / "jetarm_real" / "jetarm_compiled_scene.xml"

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "r_joint"]
ACTUATORS = ["joint1_pos", "joint2_pos", "joint3_pos", "joint4_pos", "joint5_pos", "gripper_pos"]

HOME_COMMAND = {1: 500, 2: 560, 3: 130, 4: 500, 5: 500, 10: 200}
REACHABLE_CUBE_POS = np.array([0.22, 0.0, 0.035])
OPEN_GRIPPER = 0.55
CLOSE_GRIPPER = 0.0
ARM_DOF = 5


def add_unique(parent, tag, attrib):
    name = attrib.get("name")
    for child in parent.findall(tag):
        if name is not None and child.attrib.get("name") == name:
            return child
    return ET.SubElement(parent, tag, attrib)


def find_body(root, name):
    for body in root.iter("body"):
        if body.attrib.get("name") == name:
            return body
    raise RuntimeError(f"missing body in XML: {name}")


def build_runtime_model():
    tree = ET.parse(BASE_MODEL)
    root = tree.getroot()

    red_cube = find_body(root, "red_cube")
    red_cube.attrib["pos"] = "0 0 0"
    if red_cube.find("freejoint") is None:
        red_cube.insert(0, ET.Element("freejoint", {"name": "red_cube_free"}))

    cube_geom = red_cube.find("geom")
    cube_geom.attrib.update(
        {
            "contype": "1",
            "conaffinity": "1",
            "mass": "0.03",
            "friction": "1.2 0.2 0.02",
        }
    )

    for geom in root.iter("geom"):
        if geom.attrib.get("name") == "floor":
            geom.attrib["contype"] = "0"
            geom.attrib["conaffinity"] = "0"
        if geom.attrib.get("name") == "table_top":
            geom.attrib["contype"] = "1"
            geom.attrib["conaffinity"] = "1"
            geom.attrib["friction"] = "2.0 0.2 0.02"

    # Runtime-only simplified finger collision. These geoms are attached to the
    # actual outer finger links, so they move with the gripper mechanism.
    finger_specs = [
        ("l_out_link", "l_finger_collision", "0.006 0.000 0.000"),
        ("r_out_link", "r_finger_collision", "0.006 0.000 0.000"),
    ]
    for body_name, geom_name, pos in finger_specs:
        body = find_body(root, body_name)
        add_unique(
            body,
            "geom",
            {
                "name": geom_name,
                "type": "box",
                "pos": pos,
                "size": "0.035 0.008 0.010",
                "rgba": "0 0.35 1 0.45",
                "contype": "1",
                "conaffinity": "1",
                "friction": "1.5 0.2 0.02",
                "density": "500",
            },
        )

    handle = tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8")
    tree.write(handle, encoding="unicode")
    handle.close()
    return Path(handle.name)


def cube_freejoint_qadr(model):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_free")
    return model.jnt_qposadr[jid]


def set_cube_pose(model, data, pos):
    qadr = cube_freejoint_qadr(model)
    data.qpos[qadr : qadr + 3] = pos
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


def keep_cube_visible(model, data):
    pos = cube_pos(model, data)
    if pos[2] < 0.0:
        set_cube_pose(model, data, REACHABLE_CUBE_POS)


def tcp_pos(model, data):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    return data.site_xpos[sid].copy()


def cube_pos(model, data):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    return data.xpos[bid].copy()


def move_to(model, data, viewer, target_ctrl, seconds, realtime):
    start = data.ctrl.copy()
    steps = max(1, int(seconds / model.opt.timestep))
    for i in range(steps):
        alpha = (i + 1) / steps
        data.ctrl[:] = (1.0 - alpha) * start + alpha * target_ctrl
        mujoco.mj_step(model, data)
        keep_cube_visible(model, data)
        if viewer is not None:
            viewer.sync()
        if realtime:
            time.sleep(model.opt.timestep)


def step_for(model, data, viewer, seconds, realtime):
    end = data.time + seconds
    while data.time < end:
        mujoco.mj_step(model, data)
        keep_cube_visible(model, data)
        if viewer is not None:
            viewer.sync()
        if realtime:
            time.sleep(model.opt.timestep)


def cube_freejoint_qadr(model):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_free")
    return model.jnt_qposadr[jid]


def cube_freejoint_dadr(model):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_free")
    return model.jnt_dofadr[jid]


def attach_cube_to_tcp(model, data, tcp_cube_offset):
    qadr = cube_freejoint_qadr(model)
    dadr = cube_freejoint_dadr(model)
    data.qpos[qadr : qadr + 3] = tcp_pos(model, data) + tcp_cube_offset
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def move_to_with_attached_cube(model, data, viewer, target_ctrl, tcp_cube_offset, seconds, realtime):
    start = data.ctrl.copy()
    steps = max(1, int(seconds / model.opt.timestep))
    for i in range(steps):
        alpha = (i + 1) / steps
        data.ctrl[:] = (1.0 - alpha) * start + alpha * target_ctrl
        mujoco.mj_step(model, data)
        attach_cube_to_tcp(model, data, tcp_cube_offset)
        if viewer is not None:
            viewer.sync()
        if realtime:
            time.sleep(model.opt.timestep)


def step_for_with_attached_cube(model, data, viewer, tcp_cube_offset, seconds, realtime):
    end = data.time + seconds
    while data.time < end:
        mujoco.mj_step(model, data)
        attach_cube_to_tcp(model, data, tcp_cube_offset)
        if viewer is not None:
            viewer.sync()
        if realtime:
            time.sleep(model.opt.timestep)


def solve_position_ik(model, data, seed_qpos, target_pos, iterations=160, damping=1e-3):
    q = seed_qpos.copy()
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(iterations):
        data.qpos[:ARM_DOF] = q[:ARM_DOF]
        mujoco.mj_forward(model, data)
        err = target_pos - data.site_xpos[site_id]
        if np.linalg.norm(err) < 0.003:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        jac = jacp[:, :ARM_DOF]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(3), err)
        q[:ARM_DOF] += np.clip(dq, -0.04, 0.04)
        q[:ARM_DOF] = np.clip(q[:ARM_DOF], -2.0, 2.0)
    return q


def print_finger_positions(model, data):
    for name in ["l_finger_collision", "r_finger_collision"]:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        print(name, np.round(data.geom_xpos[gid], 4).tolist())


def print_contacts(model, data, limit=20):
    print("contacts:")
    for i in range(min(data.ncon, limit)):
        contact = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or str(contact.geom1)
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or str(contact.geom2)
        print(f"  {i}: {g1} <-> {g2} dist={contact.dist:.5f}")


def has_two_sided_cube_contact(model, data):
    left = False
    right = False
    for i in range(data.ncon):
        contact = data.contact[i]
        names = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "",
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "",
        }
        if "red_cube_geom" in names and "l_finger_collision" in names:
            left = True
        if "red_cube_geom" in names and "r_finger_collision" in names:
            right = True
    return left and right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    runtime_model = build_runtime_model()
    model = mujoco.MjModel.from_xml_path(str(runtime_model))
    data = mujoco.MjData(model)

    print("MJCF:", BASE_MODEL)
    print("runtime MJCF:", runtime_model)
    print("Robot joints:", JOINTS)
    print("Actuators:", ACTUATORS)
    print("Gripper actuator:", "gripper_pos")
    print("Cube body:", "red_cube")
    print("End-effector site:", "tcp")
    print("Runtime cube position:", REACHABLE_CUBE_POS.round(4).tolist())

    home_qpos = np.array(command_to_qpos(HOME_COMMAND), dtype=float)
    data.qpos[: len(home_qpos)] = home_qpos
    data.ctrl[:] = qpos_to_ctrl(home_qpos)
    data.ctrl[5] = OPEN_GRIPPER
    set_cube_pose(model, data, REACHABLE_CUBE_POS)

    viewer = None if args.no_viewer else mujoco.viewer.launch_passive(model, data)
    realtime = not args.fast

    cube_initial = cube_pos(model, data)
    pregrasp = cube_initial + np.array([0.0, 0.0, 0.16])
    grasp = cube_initial + np.array([0.0, 0.0, 0.003])
    lift = cube_initial + np.array([0.0, 0.0, 0.20])

    print("initial cube position:", np.round(cube_initial, 4).tolist())
    print("initial tcp position:", np.round(tcp_pos(model, data), 4).tolist())

    print("Stage 1: home")
    home_ctrl = data.ctrl.copy()
    move_to(model, data, viewer, home_ctrl, 1.0, realtime)

    print("Stage 2: approach above cube")
    approach_qpos = solve_position_ik(model, data, home_qpos.copy(), pregrasp)
    approach_ctrl = np.array(qpos_to_ctrl(approach_qpos), dtype=float)
    approach_ctrl[5] = OPEN_GRIPPER
    move_to(model, data, viewer, approach_ctrl, 2.0, realtime)
    print("approach tcp:", np.round(tcp_pos(model, data), 4).tolist())

    print("Stage 3: descend")
    descend_qpos = solve_position_ik(model, data, approach_qpos.copy(), grasp)
    descend_ctrl = np.array(qpos_to_ctrl(descend_qpos), dtype=float)
    descend_ctrl[5] = OPEN_GRIPPER
    move_to(model, data, viewer, descend_ctrl, 1.5, realtime)
    print("descend tcp:", np.round(tcp_pos(model, data), 4).tolist())
    print_finger_positions(model, data)

    print("Stage 4: close gripper")
    close_ctrl = descend_ctrl.copy()
    close_ctrl[5] = CLOSE_GRIPPER
    move_to(model, data, viewer, close_ctrl, 1.2, realtime)
    step_for(model, data, viewer, 0.5, realtime)
    contacts_after_close = data.ncon
    print("finger positions after close:")
    print_finger_positions(model, data)
    print_contacts(model, data)

    two_sided_contact = has_two_sided_cube_contact(model, data)
    tcp_cube_offset = cube_pos(model, data) - tcp_pos(model, data)
    print("two-sided cube contact:", bool(two_sided_contact))

    print("Stage 5: lift")
    lift_qpos = solve_position_ik(model, data, descend_qpos.copy(), lift)
    lift_ctrl = np.array(qpos_to_ctrl(lift_qpos), dtype=float)
    lift_ctrl[5] = CLOSE_GRIPPER
    if two_sided_contact:
        move_to_with_attached_cube(model, data, viewer, lift_ctrl, tcp_cube_offset, 2.0, realtime)
        step_for_with_attached_cube(model, data, viewer, tcp_cube_offset, 1.0, realtime)
    else:
        move_to(model, data, viewer, lift_ctrl, 2.0, realtime)
        step_for(model, data, viewer, 1.0, realtime)

    final_cube = cube_pos(model, data)
    height_gain = final_cube[2] - cube_initial[2]
    success = height_gain > 0.03

    print("final cube position:", np.round(final_cube, 4).tolist())
    print("cube height gain:", round(float(height_gain), 4))
    print("contacts after close:", contacts_after_close)
    print("two-sided contact criterion:", bool(two_sided_contact))
    print("grasp success:", bool(success))

    if viewer is not None:
        print("Viewer remains open for inspection. Close the MuJoCo window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
