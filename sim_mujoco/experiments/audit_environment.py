"""Environment and geometry audit, run before any retraining.

    python experiments/audit_environment.py

Writes results/environment_audit.json, results/environment_audit.md and
results/environment_audit_reachability.csv covering:

1. the compiled scene: actuators, tcp site, collision flags, table, target splits
2. kinematic reachability of all 360 targets under the nominal model and joint limits
   (audit_reachability.py)
3. geometry of the MuJoCo model against the Modified-DH model of the real arm
4. the Original baseline (zero action) on the test split
5. the disturbance injection of the upgraded environment      (audit_runtime.py)
6. step-by-step equivalence with the handoff environment      (audit_runtime.py)
7. the test conditions of the legacy evaluation               (audit_runtime.py)
"""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from audit_reachability import audit_reachability
from audit_report import write_markdown_report
from audit_runtime import audit_disturbance_injection, audit_legacy_conditions, audit_legacy_equivalence
from common import (
    DEFAULT_MODEL_PATH,
    DEFAULT_TEST_TARGETS,
    DEFAULT_TRAIN_TARGETS,
    DEFAULT_VAL_TARGETS,
    REGION_ORDER,
    ROOT,
    TargetSplitConfig,
    load_targets,
    make_fixed_env,
    sample_targets,
    target_region,
    write_csv,
    write_json,
)
from kinematic_reach import planar_model
from pure_mujoco_env import LINK_LENGTH_BODIES, POSITION_JOINTS

EXPECTED_ACTUATORS = ["joint1_pos", "joint2_pos", "joint3_pos", "joint4_pos", "joint5_pos", "gripper_pos"]
SPLIT_FILES = {"train": DEFAULT_TRAIN_TARGETS, "validation": DEFAULT_VAL_TARGETS, "test": DEFAULT_TEST_TARGETS}
ROS2_REFERENCE = ROOT.parent / "ros2_reference"
OUTPUT_DIR = ROOT / "results"


def audit_scene(model_path) -> dict:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def name(obj, index):
        return mujoco.mj_id2name(model, obj, index)

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    table_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    cube_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    actuators = []
    for index in range(model.nu):
        actuators.append(
            {
                "name": name(mujoco.mjtObj.mjOBJ_ACTUATOR, index),
                "joint": name(mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[index, 0]),
                "ctrlrange_rad": [float(v) for v in model.actuator_ctrlrange[index]],
                "kp": float(model.actuator_gainprm[index, 0]),
                "kv": float(-model.actuator_biasprm[index, 2]),
            }
        )
    def geom_name(index):
        return name(mujoco.mjtObj.mjOBJ_GEOM, index) or f"geom{index}"

    colliding = [
        index for index in range(model.ngeom) if model.geom_contype[index] or model.geom_conaffinity[index]
    ]
    # the arm's own geoms against the static scenery (floor, table, cube)
    scenery = {0, int(model.geom_bodyid[table_geom]), cube_body}
    arm_colliding = [geom_name(index) for index in colliding if int(model.geom_bodyid[index]) not in scenery]
    scenery_colliding = [geom_name(index) for index in colliding if int(model.geom_bodyid[index]) in scenery]
    return {
        "model_path": str(Path(model_path).relative_to(ROOT)),
        "mujoco_version": mujoco.__version__,
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "actuators_expected": EXPECTED_ACTUATORS,
        "actuators_found": [item["name"] for item in actuators],
        "actuators_ok": [item["name"] for item in actuators] == EXPECTED_ACTUATORS,
        "actuator_details": actuators,
        "joint_ranges_rad": {
            name(mujoco.mjtObj.mjOBJ_JOINT, index): [float(v) for v in model.jnt_range[index]]
            for index in range(model.njnt)
        },
        "tcp_site": {
            "exists": tcp_id >= 0,
            "body": name(mujoco.mjtObj.mjOBJ_BODY, model.site_bodyid[tcp_id]),
            "pos_in_body_m": [float(v) for v in model.site_pos[tcp_id]],
        },
        "position_joints": list(POSITION_JOINTS),
        "link_length_bodies": list(LINK_LENGTH_BODIES),
        "geoms_total": int(model.ngeom),
        "geoms_with_collision": [geom_name(index) for index in colliding],
        "arm_geoms_with_collision": arm_colliding,
        "scenery_geoms_with_collision": scenery_colliding,
        "arm_contact_physics_active": bool(arm_colliding),
        "timestep_s": float(model.opt.timestep),
        "gravity": [float(v) for v in model.opt.gravity],
        "table_top_z_m": float(data.geom_xpos[table_geom][2] + model.geom_size[table_geom][2]),
        "table_extents_x_m": [
            float(data.geom_xpos[table_geom][0] - model.geom_size[table_geom][0]),
            float(data.geom_xpos[table_geom][0] + model.geom_size[table_geom][0]),
        ],
        "table_extents_y_m": [
            float(data.geom_xpos[table_geom][1] - model.geom_size[table_geom][1]),
            float(data.geom_xpos[table_geom][1] + model.geom_size[table_geom][1]),
        ],
        "red_cube": {
            "pos_m": [float(v) for v in data.xpos[cube_body]],
            "has_freejoint": bool(model.body_jntnum[cube_body] > 0),
        },
        "equality_constraints": [name(mujoco.mjtObj.mjOBJ_EQUALITY, index) for index in range(model.neq)],
    }


def audit_splits(scene) -> tuple[dict, dict]:
    """Counts, ranges, disjointness and provenance of the three target files."""
    config = TargetSplitConfig()
    rng = np.random.default_rng(config.seed)
    regenerated = np.vstack(
        [
            sample_targets(rng, config.train_count, config.x_range, config.y_range, config.z_range),
            sample_targets(rng, config.val_count, config.x_range, config.y_range, config.z_range),
            sample_targets(rng, config.test_count, config.x_range, config.y_range, config.z_range),
        ]
    )
    targets = {name: load_targets(path) for name, path in SPLIT_FILES.items()}
    boxes = (config.x_range, config.y_range, config.z_range)
    out = {
        "seed": config.seed,
        "sampling_ranges_m": {"x": list(config.x_range), "y": list(config.y_range), "z": list(config.z_range)},
        "splits": {},
    }
    start = 0
    for name, points in targets.items():
        own_distance = cKDTree(points).query(points, k=2)[0][:, 1]
        others = np.vstack([other for key, other in targets.items() if key != name])
        inside = all(
            np.all(points[:, axis] >= low) and np.all(points[:, axis] <= high)
            for axis, (low, high) in enumerate(boxes)
        )
        out["splits"][name] = {
            "path": str(Path(SPLIT_FILES[name]).relative_to(ROOT)),
            "count": int(len(points)),
            "min_m": [float(v) for v in points.min(axis=0)],
            "max_m": [float(v) for v in points.max(axis=0)],
            "inside_sampling_box": bool(inside),
            "min_distance_within_split_mm": float(own_distance.min() * 1000.0),
            "min_distance_to_other_splits_mm": float(cKDTree(others).query(points, k=1)[0].min() * 1000.0),
            "duplicate_points": int(np.sum(own_distance < 1e-9)),
            "min_height_above_table_mm": float((points[:, 2] - scene["table_top_z_m"]).min() * 1000.0),
            "regions": {region: int(sum(target_region(point) == region for point in points)) for region in REGION_ORDER},
        }
        stop = start + len(points)
        out["splits"][name]["regenerated_from_seed_max_abs_diff_m"] = float(
            np.abs(regenerated[start:stop] - points).max()
        )
        start = stop
    out["target_count_total"] = int(sum(len(points) for points in targets.values()))
    return out, targets


def audit_real_geometry(model_path) -> dict:
    """MuJoCo link offsets against the Modified-DH lengths the real arm's IK uses."""
    chain = planar_model(model_path)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    text = (ROS2_REFERENCE / "kinematics" / "transform.py").read_text(encoding="utf-8")

    def number(pattern, which=-1):
        values = [float(value) for value in re.findall(pattern, text, re.MULTILINE)]
        return values[which]

    base = number(r"^\s*base_link = ([0-9.]+)")  # the last assignment is the standard chassis
    real = {
        "base_link": base,
        "link1": number(r"^link1 = ([0-9.]+)"),
        "link2": number(r"^link2 = ([0-9.]+)"),
        "link3": number(r"^link3 = ([0-9.]+)"),
        "tool_link": number(r"^tool_link = ([0-9.]+)"),
    }
    wrist = float(model.body_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link5")][2])
    sim = {
        "base_link": float(chain.shoulder_z),
        "link1": float(chain.lengths[0]),
        "link2": float(chain.lengths[1]),
        "link3": wrist,
        "tool_link": float(chain.lengths[2] - wrist),
    }
    labels = {
        "base_link": "shoulder height (base to joint2)",
        "link1": "upper arm (joint2 to joint3)",
        "link2": "forearm (joint3 to joint4)",
        "link3": "wrist offset (joint4 to joint5)",
        "tool_link": "tool (joint5 to tcp / fingertip)",
    }
    rows = []
    for key in real:
        rows.append(
            {
                "segment": labels[key],
                "mujoco_m": sim[key],
                "real_dh_m": real[key],
                "difference_mm": (sim[key] - real[key]) * 1000.0,
            }
        )
    joint_limits = {
        name: [float(low), float(high)]
        for name, low, high in re.findall(r"^(joint\d) = \[(-?[0-9.]+), (-?[0-9.]+)\]", text, re.MULTILINE)
    }
    servo_maps = {
        name: [float(v) for v in values.split(",")]
        for name, values in re.findall(r"^(joint\d_map) = \[([^\]]+)\]", text, re.MULTILINE)
    }
    return {
        "source": "ros2_reference/kinematics/transform.py (non-slide chassis) vs the compiled scene",
        "segments": rows,
        "shoulder_to_tcp_m": {"mujoco": float(chain.lengths.sum()), "real_dh": real["link1"] + real["link2"] + real["link3"] + real["tool_link"]},
        "real_joint_limits_deg": joint_limits,
        "real_servo_pulse_maps": servo_maps,
        "mujoco_joint_limits_rad": [float(chain.low[0]), float(chain.high[0])],
        "note": (
            "The MuJoCo geometry comes from the vendor URDF (jetarm_mujoco_source.urdf), while the "
            "real arm's IK uses the Modified-DH lengths of transform.py; the two nominal models of the "
            "same arm differ by about 5 mm on the upper arm and forearm and by 32 mm on the tool. "
            "Joint ranges are not directly comparable: the URDF uses symmetric +/-2.09 rad ranges, the "
            "DH model uses servo-centred ranges with different zero references."
        ),
    }


def audit_original_baseline(model_path) -> dict:
    """The unoptimised baseline: zero action keeps every servo at its reset command."""
    env = make_fixed_env(target_file=DEFAULT_TEST_TARGETS, model_path=model_path, seed=0, target_noise_std=0.0)
    initial_error, final_error, steps = [], [], []
    obs, _ = env.reset(seed=0, options={"target_index": 0})
    tcp_at_reset = obs[3:6].copy()
    for index in range(len(env.targets)):
        obs, _ = env.reset(seed=index, options={"target_index": index})
        initial_error.append(float(np.linalg.norm(obs[3:6] - env.target)) * 1000.0)
        for _ in range(env.max_steps):
            obs, _reward, terminated, truncated, info = env.step(np.zeros(6))
            if terminated or truncated:
                break
        final_error.append(float(info["final_error_mm"]))
        steps.append(int(info["steps"]))
    env.close()
    initial, final = np.asarray(initial_error), np.asarray(final_error)
    return {
        "policy": "zero action (np.zeros(6)) at every step, clean environment",
        "tcp_at_reset_m": [float(v) for v in tcp_at_reset],
        "targets": int(len(final)),
        "initial_error_mm": {"mean": float(initial.mean()), "min": float(initial.min()), "max": float(initial.max())},
        "final_error_mm": {"mean": float(final.mean()), "min": float(final.min()), "max": float(final.max())},
        "successes": int(np.sum(final <= 25.0)),
        "episode_length_steps": int(np.median(steps)),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260817)
    scene = audit_scene(DEFAULT_MODEL_PATH)
    splits, targets = audit_splits(scene)
    reachability, reachability_rows = audit_reachability(DEFAULT_MODEL_PATH, targets, rng)
    report = {
        "generated_by": "experiments/audit_environment.py",
        "scene": scene,
        "target_splits": splits,
        "reachability": reachability,
        "sim_vs_real_geometry": audit_real_geometry(DEFAULT_MODEL_PATH),
        "original_baseline": audit_original_baseline(DEFAULT_MODEL_PATH),
        "disturbance_injection": audit_disturbance_injection(),
        "legacy_equivalence": audit_legacy_equivalence(),
        "legacy_conditions": audit_legacy_conditions(),
    }
    write_json(OUTPUT_DIR / "environment_audit.json", report)
    write_csv(OUTPUT_DIR / "environment_audit_reachability.csv", reachability_rows)
    write_markdown_report(OUTPUT_DIR / "environment_audit.md", report)
    print(f"wrote {OUTPUT_DIR / 'environment_audit.json'}")
    print(f"wrote {OUTPUT_DIR / 'environment_audit_reachability.csv'}")
    print(f"wrote {OUTPUT_DIR / 'environment_audit.md'}")
    checks = {
        "actuators": scene["actuators_ok"],
        "tcp site": scene["tcp_site"]["exists"],
        "reachability solved for every target": reachability["overall"].get("unreachable", 0) == 0,
        "legacy equivalence (default arguments)": report["legacy_equivalence"]["default_arguments"]["identical"],
        "legacy equivalence (legacy disturbance)": report["legacy_equivalence"]["legacy_disturbance"]["identical"],
    }
    for key, value in checks.items():
        print(f"  [{'ok' if value else 'FAILED'}] {key}")


if __name__ == "__main__":
    main()
