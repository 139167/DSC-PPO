from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


ROOT = Path(__file__).resolve().parents[1]
URDF_PATH = ROOT / "rl_project" / "rl_robot_description" / "urdf" / "jetarm_6dof_gemini.urdf"
ASSET_DIR = ROOT / "sim_mujoco" / "assets" / "jetarm_real"
FIXED_URDF_PATH = ASSET_DIR / "jetarm_mujoco_source.urdf"
COMPILED_MJCF_PATH = ASSET_DIR / "jetarm_compiled.xml"


SKIP_TAGS = {"gazebo", "transmission"}
VISUAL_ONLY_URDF_PATH = ASSET_DIR / "jetarm_visual_source.urdf"
VISUAL_COMPILED_MJCF_PATH = ASSET_DIR / "jetarm_visual_compiled.xml"


def strip_unsupported_tags(root):
    for parent in list(root.iter()):
        for child in list(parent):
            tag = child.tag.split("}")[-1]
            if tag in SKIP_TAGS:
                parent.remove(child)


def strip_collision_tags(root):
    for parent in list(root.iter()):
        for child in list(parent):
            tag = child.tag.split("}")[-1]
            if tag == "collision":
                parent.remove(child)


def convert_visuals_to_collisions(root):
    for link in root.findall("link"):
        for child in list(link):
            tag = child.tag.split("}")[-1]
            if tag == "collision":
                link.remove(child)
        for visual in link.findall("visual"):
            visual.tag = "collision"
            material = visual.find("material")
            if material is not None:
                visual.remove(material)


def rewrite_mesh_paths(root):
    package_prefix = "package://rl_robot_description/meshes/"
    for mesh in root.iter("mesh"):
        filename = mesh.attrib.get("filename", "").replace("\\", "/")
        if filename.startswith(package_prefix):
            mesh.attrib["filename"] = f"meshes/{filename[len(package_prefix):]}"
        elif "/meshes/" in filename:
            mesh.attrib["filename"] = f"meshes/{filename.split('/meshes/', 1)[1]}"
        elif filename.startswith("meshes/"):
            mesh.attrib["filename"] = filename


def normalize_mjcf_mesh_paths(path):
    tree = ET.parse(path)
    root = tree.getroot()
    for mesh in root.findall("./asset/mesh"):
        filename = mesh.attrib.get("file", "").replace("\\", "/")
        if "/meshes/" in filename:
            mesh.attrib["file"] = f"meshes/{filename.split('/meshes/', 1)[1]}"
        elif filename.startswith("meshes/"):
            mesh.attrib["file"] = filename
    tree.write(path, encoding="utf-8", xml_declaration=False)


def main():
    tree = ET.parse(URDF_PATH)
    root = tree.getroot()
    strip_unsupported_tags(root)
    rewrite_mesh_paths(root)
    tree.write(FIXED_URDF_PATH, encoding="utf-8", xml_declaration=True)

    model = mujoco.MjModel.from_xml_path(str(FIXED_URDF_PATH))
    mujoco.mj_saveLastXML(str(COMPILED_MJCF_PATH), model)
    normalize_mjcf_mesh_paths(COMPILED_MJCF_PATH)

    print(f"source urdf: {URDF_PATH}")
    print(f"mujoco urdf copy: {FIXED_URDF_PATH}")
    print(f"compiled mjcf: {COMPILED_MJCF_PATH}")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} njnt={model.njnt} ngeom={model.ngeom}")

    visual_tree = ET.parse(URDF_PATH)
    visual_root = visual_tree.getroot()
    strip_unsupported_tags(visual_root)
    convert_visuals_to_collisions(visual_root)
    rewrite_mesh_paths(visual_root)
    visual_tree.write(VISUAL_ONLY_URDF_PATH, encoding="utf-8", xml_declaration=True)

    visual_model = mujoco.MjModel.from_xml_path(str(VISUAL_ONLY_URDF_PATH))
    mujoco.mj_saveLastXML(str(VISUAL_COMPILED_MJCF_PATH), visual_model)
    normalize_mjcf_mesh_paths(VISUAL_COMPILED_MJCF_PATH)
    print(f"visual urdf copy: {VISUAL_ONLY_URDF_PATH}")
    print(f"visual compiled mjcf: {VISUAL_COMPILED_MJCF_PATH}")
    print(
        f"visual nq={visual_model.nq} nv={visual_model.nv} "
        f"nu={visual_model.nu} njnt={visual_model.njnt} ngeom={visual_model.ngeom}"
    )


if __name__ == "__main__":
    main()
