from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "sim_mujoco" / "assets" / "jetarm_real"
COMPILED_PATH = ASSET_DIR / "jetarm_visual_compiled.xml"
SCENE_PATH = ASSET_DIR / "jetarm_compiled_scene.xml"

URDF_ZERO_QPOS = "0 0 0 0 0 0 0 0 0 0 0"
URDF_ZERO_CTRL = "0 0 0 0 0 0"
ROBOT_BASE_SHELL_BOTTOM_OFFSET = 0.0


def add_unique(parent, tag, attrib):
    name = attrib.get("name")
    for child in parent.findall(tag):
        if name is not None and child.attrib.get("name") == name:
            return child
    return ET.SubElement(parent, tag, attrib)


def indent(elem, level=0):
    space = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = space + "  "
        for child in elem:
            indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = space
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = space


def normalize_mesh_paths(root):
    for mesh in root.findall("./asset/mesh"):
        filename = mesh.attrib.get("file", "").replace("\\", "/")
        if "/meshes/" in filename:
            mesh.attrib["file"] = f"meshes/{filename.split('/meshes/', 1)[1]}"
        elif filename.startswith("meshes/"):
            mesh.attrib["file"] = filename


def main():
    tree = ET.parse(COMPILED_PATH)
    root = tree.getroot()
    normalize_mesh_paths(root)

    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(1, option)
    option.attrib.update({"timestep": "0.002", "gravity": "0 0 -9.81"})

    worldbody = root.find("worldbody")
    robot_children = list(worldbody)
    robot_mount = ET.Element(
        "body",
        {
            "name": "robot_mount",
            "pos": f"0 0 {ROBOT_BASE_SHELL_BOTTOM_OFFSET}",
        },
    )
    for child in robot_children:
        worldbody.remove(child)
        robot_mount.append(child)
    worldbody.append(robot_mount)

    for geom in worldbody.iter("geom"):
        geom.attrib["contype"] = "0"
        geom.attrib["conaffinity"] = "0"
    for joint in worldbody.iter("joint"):
        joint.attrib["damping"] = "1.0"
        joint.attrib["armature"] = "0.01"

    add_unique(worldbody, "light", {"name": "key_light", "pos": "0 -0.8 1.2", "dir": "0 0 -1"})
    add_unique(worldbody, "camera", {"name": "overview", "pos": "0.55 -0.8 0.55", "xyaxes": "0.82 0.57 0 -0.25 0.36 0.9"})
    add_unique(worldbody, "geom", {"name": "floor", "type": "plane", "size": "1.2 1.2 0.02", "rgba": "0.25 0.26 0.27 1"})
    table = add_unique(worldbody, "body", {"name": "table", "pos": "0.28 0 -0.02"})
    add_unique(table, "geom", {"name": "table_top", "type": "box", "size": "0.34 0.24 0.02", "rgba": "0.55 0.55 0.52 1"})
    cube = add_unique(worldbody, "body", {"name": "red_cube", "pos": "0.28 0.02 0.015"})
    add_unique(cube, "geom", {"name": "red_cube_geom", "type": "box", "size": "0.03 0.015 0.015", "rgba": "1 0.03 0.01 1"})

    for body in worldbody.iter("body"):
        if body.attrib.get("name") == "link5":
            add_unique(body, "site", {"name": "tcp", "pos": "0 0 0.08", "size": "0.006", "rgba": "0 0.8 1 1"})
            break

    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    for name, joint1, joint2, polycoef in [
        ("l_mimic_r", "l_joint", "r_joint", "0 -1 0 0 0"),
        ("l_in_mimic_r", "l_in_joint", "r_joint", "0 -1 0 0 0"),
        ("l_out_mimic_r", "l_out_joint", "r_joint", "0 1 0 0 0"),
        ("r_in_mimic_r", "r_in_joint", "r_joint", "0 -1 0 0 0"),
        ("r_out_mimic_r", "r_out_joint", "r_joint", "0 1 0 0 0"),
    ]:
        add_unique(equality, "joint", {"name": name, "joint1": joint1, "joint2": joint2, "polycoef": polycoef})

    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    for name, joint, ctrlrange in [
        ("joint1_pos", "joint1", "-2.09 2.09"),
        ("joint2_pos", "joint2", "-2.09 2.09"),
        ("joint3_pos", "joint3", "-2.09 2.09"),
        ("joint4_pos", "joint4", "-2.09 2.09"),
        ("joint5_pos", "joint5", "-2.09 2.09"),
        ("gripper_pos", "r_joint", "-1.57 1.57"),
    ]:
        add_unique(actuator, "position", {"name": name, "joint": joint, "kp": "70", "kv": "9", "ctrlrange": ctrlrange})

    keyframe = root.find("keyframe")
    if keyframe is None:
        keyframe = ET.SubElement(root, "keyframe")
    add_unique(keyframe, "key", {"name": "urdf_zero", "qpos": URDF_ZERO_QPOS, "ctrl": URDF_ZERO_CTRL})

    indent(root)
    tree.write(SCENE_PATH, encoding="utf-8", xml_declaration=False)
    print(f"compiled scene: {SCENE_PATH}")


if __name__ == "__main__":
    main()
