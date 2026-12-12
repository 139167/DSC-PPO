import mujoco
import numpy as np


MODEL_PATH = "sim_mujoco/assets/jetarm_real/jetarm_compiled_scene.xml"


model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

rows = []
for geom_id in range(model.ngeom):
    mesh_id = model.geom_dataid[geom_id]
    if mesh_id < 0:
        continue
    body_id = model.geom_bodyid[geom_id]
    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
    mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or ""
    if "BASE" not in mesh_name.upper():
        continue

    adr = model.mesh_vertadr[mesh_id]
    count = model.mesh_vertnum[mesh_id]
    verts = model.mesh_vert[adr : adr + count]
    rot = data.geom_xmat[geom_id].reshape(3, 3)
    pos = data.geom_xpos[geom_id]
    world = verts @ rot.T + pos
    rows.append((world[:, 2].min(), world[:, 2].max(), geom_id, mesh_name, body_name))

for row in sorted(rows):
    print(
        f"min_z={row[0]:.6f} max_z={row[1]:.6f} "
        f"geom={row[2]} mesh={row[3]} body={row[4]}"
    )

print("lowest_base_z:", f"{min(row[0] for row in rows):.6f}")
