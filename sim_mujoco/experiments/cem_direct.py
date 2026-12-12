import argparse
import csv
import json
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

from common import DEFAULT_MODEL_PATH, DEFAULT_SEED, DEFAULT_TEST_TARGETS, DEFAULT_TRAIN_TARGETS, ROOT, ensure_default_target_splits, load_targets


OPEN_GRIPPER = 0.55
CLOSE_GRIPPER = 0.0
DEFAULT_SUCCESS_HEIGHT_GAIN_M = 0.03


CEM_VARIANTS = {
    "no_disturbance": {
        "method": "CEM w/o Dist.",
        "train_disturbance": "none",
        "target_noise_std": 0.0,
        "control_noise_std": 0.0,
        "init_joint_noise_std": 0.0,
    },
    "with_disturbance": {
        "method": "CEM w/ Dist.",
        "train_disturbance": "target_noise=0.005, control_noise=0.01, init_joint_noise=0.03",
        "target_noise_std": 0.005,
        "control_noise_std": 0.01,
        "init_joint_noise_std": 0.03,
    },
}


SUMMARY_FIELDS = [
    "method",
    "variant",
    "train_disturbance",
    "train_set",
    "test_set",
    "object_count",
    "max_steps",
    "settle_steps",
    "action_scale",
    "success_rate",
    "mean_error_mm",
    "median_error_mm",
    "p90_error_mm",
    "max_error_mm",
    "std_error_mm",
    "mean_height_gain_mm",
    "max_height_gain_mm",
    "failure_count",
]


@dataclass(frozen=True)
class CemTrainingConfig:
    population_size: int = 25
    elite_frac: float = 0.2
    iterations: int = 10
    train_batch_size: int = 5
    max_steps: int = 80
    settle_steps: int = 20
    action_scale: float = 0.08
    init_std: float = 0.5
    min_std: float = 0.03
    grasp_distance_weight: float = 1.0
    lift_height_weight: float = 1.5
    ctrl_penalty: float = 1e-4
    success_bonus: float = 1.0
    success_height_gain_m: float = DEFAULT_SUCCESS_HEIGHT_GAIN_M
    target_noise_std: float = 0.0
    control_noise_std: float = 0.0
    init_joint_noise_std: float = 0.0

    @property
    def elite_count(self):
        return max(1, int(round(self.population_size * self.elite_frac)))

    @property
    def approach_steps(self):
        return int(self.max_steps * 0.45)

    @property
    def close_steps(self):
        return int(self.max_steps * 0.25)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        fields = cls.__dataclass_fields__
        values = {key: payload[key] for key in fields if key in payload}
        return cls(**values)


@dataclass(frozen=True)
class CemPolicy:
    weights: np.ndarray
    target_center: np.ndarray
    target_scale: np.ndarray
    ctrl_low: np.ndarray
    ctrl_high: np.ndarray

    def action_for_state(self, target, tcp, cube, qpos, ctrl, phase, phase_goal):
        features = make_features(
            target=target,
            tcp=tcp,
            cube=cube,
            qpos=qpos,
            ctrl=ctrl,
            phase=phase,
            phase_goal=phase_goal,
            target_center=self.target_center,
            target_scale=self.target_scale,
            ctrl_low=self.ctrl_low,
            ctrl_high=self.ctrl_high,
        )
        action = np.tanh(self.weights @ features)
        if len(action) >= 6:
            action[5] = 1.0 if phase == 0 else -1.0
        return action

    def to_json(self):
        return {
            "weights": self.weights.tolist(),
            "target_center": self.target_center.tolist(),
            "target_scale": self.target_scale.tolist(),
            "ctrl_low": self.ctrl_low.tolist(),
            "ctrl_high": self.ctrl_high.tolist(),
        }

    @classmethod
    def from_json(cls, payload):
        return cls(
            weights=np.asarray(payload["weights"], dtype=np.float64),
            target_center=np.asarray(payload["target_center"], dtype=np.float64),
            target_scale=np.asarray(payload["target_scale"], dtype=np.float64),
            ctrl_low=np.asarray(payload["ctrl_low"], dtype=np.float64),
            ctrl_high=np.asarray(payload["ctrl_high"], dtype=np.float64),
        )


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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


def find_mesh_file(mesh_root, relative_path):
    relative_path = relative_path.replace("\\", "/")
    parts = [part for part in relative_path.split("/") if part]
    if "meshes" in parts:
        parts = parts[parts.index("meshes") + 1 :]
    candidate = mesh_root.joinpath(*parts)
    if candidate.exists():
        return Path("meshes").joinpath(*parts).as_posix()

    matches = {path.name.lower(): path for path in mesh_root.rglob("*") if path.is_file()}
    filename = parts[-1].lower() if parts else Path(relative_path).name.lower()
    if filename in matches:
        return matches[filename].relative_to(mesh_root.parent).as_posix()
    raise FileNotFoundError(f"missing mesh file referenced by MJCF: {relative_path}")


def rewrite_mesh_paths(root, base_model):
    mesh_root = Path(base_model).resolve().parent / "meshes"
    for mesh in root.findall(".//mesh"):
        file_name = mesh.attrib.get("file")
        if file_name:
            mesh.attrib["file"] = find_mesh_file(mesh_root, file_name)


def build_runtime_model(base_model):
    base_model = Path(base_model).resolve()
    tree = ET.parse(base_model)
    root = tree.getroot()
    rewrite_mesh_paths(root, base_model)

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

    for body_name, geom_name, pos in [
        ("l_out_link", "l_finger_collision", "0.006 0.000 0.000"),
        ("r_out_link", "r_finger_collision", "0.006 0.000 0.000"),
    ]:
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

    handle = tempfile.NamedTemporaryFile(
        "w",
        suffix=".xml",
        prefix="cem_runtime_",
        dir=base_model.parent,
        delete=False,
        encoding="utf-8",
    )
    tree.write(handle, encoding="unicode")
    handle.close()
    return Path(handle.name)


def named_id(model, obj_type, name):
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise RuntimeError(f"MuJoCo model is missing {name}")
    return obj_id


def cube_freejoint_qadr(model):
    joint_id = named_id(model, mujoco.mjtObj.mjOBJ_JOINT, "red_cube_free")
    return model.jnt_qposadr[joint_id]


def set_cube_pose(model, data, pos):
    qadr = cube_freejoint_qadr(model)
    data.qpos[qadr : qadr + 3] = pos
    data.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


def tcp_pos(data, tcp_id):
    return data.site_xpos[tcp_id].copy()


def cube_pos(data, cube_body_id):
    return data.xpos[cube_body_id].copy()


def has_two_sided_cube_contact(model, data):
    left = False
    right = False
    for index in range(data.ncon):
        contact = data.contact[index]
        names = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "",
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "",
        }
        if "red_cube_geom" in names and "l_finger_collision" in names:
            left = True
        if "red_cube_geom" in names and "r_finger_collision" in names:
            right = True
    return left and right


def normalized_to_ctrl(normalized, ctrl_low, ctrl_high):
    normalized = np.asarray(normalized, dtype=np.float64)
    return ctrl_low + 0.5 * (normalized + 1.0) * (ctrl_high - ctrl_low)


def ctrl_to_normalized(ctrl, ctrl_low, ctrl_high):
    ctrl = np.asarray(ctrl, dtype=np.float64)
    span = np.where(ctrl_high > ctrl_low, ctrl_high - ctrl_low, 1.0)
    return np.clip(2.0 * (ctrl - ctrl_low) / span - 1.0, -1.0, 1.0)


def phase_for_step(step, config):
    if step < config.approach_steps:
        return 0
    if step < config.approach_steps + config.close_steps:
        return 1
    return 2


def phase_goal_for_target(target, phase):
    target = np.asarray(target, dtype=np.float64)
    if phase == 0:
        return target + np.array([0.0, 0.0, 0.10], dtype=np.float64)
    if phase == 1:
        return target + np.array([0.0, 0.0, 0.005], dtype=np.float64)
    return target + np.array([0.0, 0.0, 0.16], dtype=np.float64)


def make_features(target, tcp, cube, qpos, ctrl, phase, phase_goal, target_center, target_scale, ctrl_low, ctrl_high):
    target = np.asarray(target, dtype=np.float64)
    tcp = np.asarray(tcp, dtype=np.float64)
    cube = np.asarray(cube, dtype=np.float64)
    phase_goal = np.asarray(phase_goal, dtype=np.float64)
    phase_one_hot = np.zeros(3, dtype=np.float64)
    phase_one_hot[phase] = 1.0
    return np.concatenate(
        [
            np.array([1.0], dtype=np.float64),
            (target - target_center) / target_scale,
            tcp,
            cube,
            phase_goal,
            phase_goal - tcp,
            cube - tcp,
            np.asarray(qpos, dtype=np.float64) / np.pi,
            ctrl_to_normalized(ctrl, ctrl_low, ctrl_high),
            phase_one_hot,
        ]
    )


def feature_dim(nu):
    return 1 + 3 + 3 + 3 + 3 + 3 + 3 + nu + nu + 3


def make_policy(candidate, target_center, target_scale, ctrl_low, ctrl_high):
    weights = np.asarray(candidate, dtype=np.float64).reshape(len(ctrl_low), feature_dim(len(ctrl_low)))
    return CemPolicy(weights, target_center, target_scale, ctrl_low, ctrl_high)


def rollout_policy(
    model,
    tcp_id,
    cube_body_id,
    cube_target,
    policy,
    config,
    rng=None,
    target_noise_std=0.0,
    control_noise_std=0.0,
    init_joint_noise_std=0.0,
    viewer=None,
    realtime=False,
    data=None,
    view_delay=0.02,
):
    if data is None:
        data = mujoco.MjData(model)
    if rng is None:
        rng = np.random.default_rng(0)

    mujoco.mj_resetData(model, data)
    if init_joint_noise_std > 0.0:
        init_noise = rng.normal(0.0, init_joint_noise_std, size=model.nu)
        init_ctrl = np.clip(init_noise, policy.ctrl_low, policy.ctrl_high)
        data.ctrl[: model.nu] = init_ctrl
        data.qpos[: model.nu] = init_ctrl
    set_cube_pose(model, data, cube_target)

    observed_target = np.asarray(cube_target, dtype=np.float64)
    if target_noise_std > 0.0:
        observed_target = observed_target + rng.normal(0.0, target_noise_std, size=3)

    cube_initial = cube_pos(data, cube_body_id)
    min_grasp_error_m = float("inf")
    max_height_gain_m = 0.0
    two_sided_contact = False
    ctrl_cost = 0.0

    for step in range(config.max_steps):
        phase = phase_for_step(step, config)
        phase_goal = phase_goal_for_target(observed_target, phase)
        action = policy.action_for_state(
            target=observed_target,
            tcp=tcp_pos(data, tcp_id),
            cube=cube_pos(data, cube_body_id),
            qpos=data.qpos[: model.nu].copy(),
            ctrl=data.ctrl[: model.nu].copy(),
            phase=phase,
            phase_goal=phase_goal,
        )
        noise = rng.normal(0.0, control_noise_std, size=model.nu)
        ctrl = data.ctrl[: model.nu] + action * config.action_scale + noise
        data.ctrl[: model.nu] = np.clip(ctrl, policy.ctrl_low, policy.ctrl_high)
        for _ in range(config.settle_steps):
            mujoco.mj_step(model, data)

        current_tcp = tcp_pos(data, tcp_id)
        current_cube = cube_pos(data, cube_body_id)
        grasp_error_m = float(np.linalg.norm(current_tcp - current_cube))
        min_grasp_error_m = min(min_grasp_error_m, grasp_error_m)
        max_height_gain_m = max(max_height_gain_m, float(current_cube[2] - cube_initial[2]))
        two_sided_contact = two_sided_contact or has_two_sided_cube_contact(model, data)
        ctrl_cost += float(np.linalg.norm(action))

        if viewer is not None:
            viewer.sync()
            if realtime:
                time.sleep(view_delay)

    final_cube = cube_pos(data, cube_body_id)
    success = bool(two_sided_contact and max_height_gain_m >= config.success_height_gain_m)
    score = (
        config.grasp_distance_weight * min_grasp_error_m
        - config.lift_height_weight * max(0.0, max_height_gain_m)
        + config.ctrl_penalty * ctrl_cost / config.max_steps
    )
    if success:
        score -= config.success_bonus

    return {
        "score": score,
        "success": success,
        "grasp_error_m": min_grasp_error_m,
        "height_gain_m": max_height_gain_m,
        "two_sided_contact": bool(two_sided_contact),
        "final_cube": final_cube.copy(),
    }


def evaluate_policy_score(model, tcp_id, cube_body_id, targets, policy, config, rng):
    scores = []
    successes = []
    for target in targets:
        result = rollout_policy(
            model,
            tcp_id,
            cube_body_id,
            target,
            policy,
            config,
            rng=rng,
            target_noise_std=config.target_noise_std,
            control_noise_std=config.control_noise_std,
            init_joint_noise_std=config.init_joint_noise_std,
        )
        scores.append(result["score"])
        successes.append(result["success"])
    return float(np.mean(scores)), float(np.mean(successes))


def train_cem(model, tcp_id, cube_body_id, ctrl_low, ctrl_high, train_targets, rng, config):
    target_center = train_targets.mean(axis=0)
    target_scale = np.maximum(np.ptp(train_targets, axis=0) * 0.5, 1e-6)
    dim = len(ctrl_low) * feature_dim(len(ctrl_low))
    mean = np.zeros(dim, dtype=np.float64)
    std = np.full(dim, config.init_std, dtype=np.float64)
    best = None
    log_rows = []

    for iteration in range(config.iterations):
        batch_size = min(config.train_batch_size, len(train_targets))
        batch_indices = rng.choice(len(train_targets), size=batch_size, replace=False)
        batch_targets = train_targets[batch_indices]
        samples = rng.normal(mean, std, size=(config.population_size, dim))
        samples[0] = best["candidate"] if best is not None else mean
        samples = np.clip(samples, -3.0, 3.0)

        rows = []
        for candidate in samples:
            policy = make_policy(candidate, target_center, target_scale, ctrl_low, ctrl_high)
            score, success_rate = evaluate_policy_score(model, tcp_id, cube_body_id, batch_targets, policy, config, rng)
            rows.append({"candidate": candidate, "score": score, "success_rate": success_rate})
            if best is None or score < best["score"]:
                best = {"candidate": candidate.copy(), "score": score, "success_rate": success_rate}

        scores = np.asarray([row["score"] for row in rows], dtype=np.float64)
        elite_indices = np.argsort(scores)[: config.elite_count]
        elites = samples[elite_indices]
        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), config.min_std)
        iteration_best = rows[int(elite_indices[0])]
        log_row = {
            "iteration": iteration,
            "batch_score": iteration_best["score"],
            "batch_success_rate": iteration_best["success_rate"],
            "best_score_so_far": best["score"],
            "best_success_rate_so_far": best["success_rate"],
            "mean_std": float(np.mean(std)),
        }
        log_rows.append(log_row)
        print(
            f"iteration {iteration}: score={log_row['batch_score']:.4f} "
            f"success_rate={log_row['batch_success_rate']:.3f} best={log_row['best_score_so_far']:.4f}"
        )

    policy = make_policy(best["candidate"], target_center, target_scale, ctrl_low, ctrl_high)
    return policy, best, log_rows


def summarize_eval(rows, variant, variant_info, train_targets, test_targets, config):
    if not rows:
        return {
            "method": variant_info["method"],
            "variant": variant,
            "train_disturbance": variant_info["train_disturbance"],
            "train_set": train_targets,
            "test_set": test_targets,
            "object_count": 0,
            "max_steps": config.max_steps,
            "settle_steps": config.settle_steps,
            "action_scale": config.action_scale,
            "success_rate": float("nan"),
            "mean_error_mm": float("nan"),
            "median_error_mm": float("nan"),
            "p90_error_mm": float("nan"),
            "max_error_mm": float("nan"),
            "std_error_mm": float("nan"),
            "mean_height_gain_mm": float("nan"),
            "max_height_gain_mm": float("nan"),
            "failure_count": 0,
        }
    errors = np.asarray([row["grasp_error_mm"] for row in rows], dtype=np.float64)
    height_gains = np.asarray([row["height_gain_m"] * 1000.0 for row in rows], dtype=np.float64)
    successes = np.asarray([row["success"] for row in rows], dtype=bool)
    return {
        "method": variant_info["method"],
        "variant": variant,
        "train_disturbance": variant_info["train_disturbance"],
        "train_set": train_targets,
        "test_set": test_targets,
        "object_count": len(rows),
        "max_steps": config.max_steps,
        "settle_steps": config.settle_steps,
        "action_scale": config.action_scale,
        "success_rate": float(np.mean(successes)),
        "mean_error_mm": float(np.mean(errors)),
        "median_error_mm": float(np.median(errors)),
        "p90_error_mm": float(np.percentile(errors, 90)),
        "max_error_mm": float(np.max(errors)),
        "std_error_mm": float(np.std(errors)),
        "mean_height_gain_mm": float(np.mean(height_gains)),
        "max_height_gain_mm": float(np.max(height_gains)),
        "failure_count": int(len(rows) - np.sum(successes)),
    }


def evaluate_cem(model, tcp_id, cube_body_id, targets, policy, config, variant, variant_info, args):
    rows = []
    for index, target in enumerate(targets):
        result = rollout_policy(model, tcp_id, cube_body_id, target, policy, config)
        row = {
            "method": variant_info["method"],
            "variant": variant,
            "train_disturbance": variant_info["train_disturbance"],
            "target_id": index,
            "target_x_m": target[0],
            "target_y_m": target[1],
            "target_z_m": target[2],
            "success": bool(result["success"]),
            "grasp_error_mm": result["grasp_error_m"] * 1000.0,
            "height_gain_m": result["height_gain_m"],
            "two_sided_contact": bool(result["two_sided_contact"]),
            "final_cube_x_m": result["final_cube"][0],
            "final_cube_y_m": result["final_cube"][1],
            "final_cube_z_m": result["final_cube"][2],
        }
        rows.append(row)
        print(
            f"{variant} target {index}: success={row['success']} "
            f"grasp_error_mm={row['grasp_error_mm']:.3f} height_gain_m={row['height_gain_m']:.4f}"
        )
    return summarize_eval(rows, variant, variant_info, args.train_targets, args.test_targets, config), rows


def view_cem(model, tcp_id, cube_body_id, target, policy, config, variant_info, realtime, view_seconds, loop_view):
    import mujoco.viewer

    data = mujoco.MjData(model)
    view_delay = 0.0 if not realtime else max(0.0, view_seconds / max(1, config.max_steps))

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print(f"view method: {variant_info['method']}")
        print(f"view target: {np.round(target, 4).tolist()}")
        print(f"episode steps: {config.max_steps}, playback seconds: {view_seconds:.2f}")
        while viewer.is_running():
            result = rollout_policy(
                model,
                tcp_id,
                cube_body_id,
                target,
                policy,
                config,
                viewer=viewer,
                realtime=realtime,
                data=data,
                view_delay=view_delay,
            )
            print(f"grasp_error_mm={result['grasp_error_m'] * 1000.0:.3f}")
            print(f"height_gain_m={result['height_gain_m']:.4f}")
            print(f"two_sided_contact={result['two_sided_contact']}")
            print(f"success={result['success']}")
            if not loop_view:
                break
            time.sleep(0.5)

        print("Close the MuJoCo viewer window to exit.")
        while viewer.is_running():
            viewer.sync()
            if realtime:
                time.sleep(0.02)


def load_model_bundle(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_model_bundle(path, policy, best, config, args, variant, variant_info, run_id=0, run_seed=None):
    payload = {
        "method": variant_info["method"],
        "variant": variant,
        "train_disturbance": variant_info["train_disturbance"],
        "description": "CEM-trained closed-loop policy. At every MuJoCo step it maps target, tcp, cube, joints, controls, and phase to direct actuator controls. No IK is used.",
        "run_id": run_id,
        "seed": args.seed if run_seed is None else run_seed,
        "base_seed": args.seed,
        "train_targets": args.train_targets,
        "model_path": args.model_path,
        "config": config.to_dict(),
        "best_training_score": best["score"],
        "best_training_success_rate": best["success_rate"],
        "policy": policy.to_json(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_model_context(model_path):
    runtime_model = build_runtime_model(model_path)
    model = mujoco.MjModel.from_xml_path(str(runtime_model))
    tcp_id = named_id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    cube_body_id = named_id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    ctrl_low = model.actuator_ctrlrange[:, 0].astype(np.float64)
    ctrl_high = model.actuator_ctrlrange[:, 1].astype(np.float64)
    return model, tcp_id, cube_body_id, ctrl_low, ctrl_high


def build_config(args, variant_info):
    return CemTrainingConfig(
        population_size=args.population_size,
        elite_frac=args.elite_frac,
        iterations=args.iterations,
        train_batch_size=args.train_batch_size,
        max_steps=args.max_steps,
        settle_steps=args.settle_steps,
        action_scale=args.action_scale,
        target_noise_std=variant_info["target_noise_std"],
        control_noise_std=variant_info["control_noise_std"],
        init_joint_noise_std=variant_info["init_joint_noise_std"],
    )


def selected_variants(args):
    if args.mode == "view" and args.variant == "both":
        return ["with_disturbance"]
    if args.variant == "both":
        return ["no_disturbance", "with_disturbance"]
    return [args.variant]


def variant_dir(args, variant):
    return Path(args.out_dir) / variant


def cem_model_path(args, variant):
    if args.cem_model and args.variant != "both":
        return Path(args.cem_model)
    return variant_dir(args, variant) / "cem_policy.json"


def write_combined_outputs(args, summaries, per_target_rows):
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "cem_disturbance_summary.csv", summaries, SUMMARY_FIELDS)
    write_csv(out_dir / "cem_disturbance_per_object_results.csv", per_target_rows)
    print(f"wrote {out_dir / 'cem_disturbance_summary.csv'}")
    print(f"wrote {out_dir / 'cem_disturbance_per_object_results.csv'}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "eval", "all", "view"], nargs="?", default="all")
    parser.add_argument("--variant", choices=["no_disturbance", "with_disturbance", "both"], default="both")
    parser.add_argument("--train-targets", default=DEFAULT_TRAIN_TARGETS)
    parser.add_argument("--test-targets", default=DEFAULT_TEST_TARGETS)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--object-count", type=int, default=100)
    parser.add_argument("--target-index", type=int, default=0)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--view-seconds", type=float, default=6.0)
    parser.add_argument("--loop-view", action="store_true")
    parser.add_argument("--population-size", type=int, default=25)
    parser.add_argument("--elite-frac", type=float, default=0.2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--train-batch-size", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--action-scale", type=float, default=0.08)
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "cem_direct_grasp"))
    parser.add_argument("--cem-model", default="")
    return parser.parse_args()


def run_once(args, run_id=0):
    run_seed = args.seed + run_id
    original_out_dir = args.out_dir
    if args.runs > 1:
        args.out_dir = str(Path(original_out_dir) / f"run_{run_id:02d}_seed_{run_seed}")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    model, tcp_id, cube_body_id, ctrl_low, ctrl_high = build_model_context(args.model_path)
    summaries = []
    per_target_rows = []

    for variant in selected_variants(args):
        variant_info = CEM_VARIANTS[variant]
        out_dir = variant_dir(args, variant)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = cem_model_path(args, variant)
        config = build_config(args, variant_info)
        policy = None

        if args.mode in {"train", "all"}:
            print(f"training {variant_info['method']} run={run_id} seed={run_seed}")
            train_targets = load_targets(args.train_targets)
            rng = np.random.default_rng(run_seed)
            policy, best, log_rows = train_cem(model, tcp_id, cube_body_id, ctrl_low, ctrl_high, train_targets, rng, config)
            save_model_bundle(model_path, policy, best, config, args, variant, variant_info, run_id=run_id, run_seed=run_seed)
            for row in log_rows:
                row.update({"run_id": run_id, "seed": run_seed})
            write_csv(out_dir / "training_log.csv", log_rows)
            print(f"wrote {model_path}")
            print(f"wrote {out_dir / 'training_log.csv'}")

        if args.mode in {"eval", "view"}:
            bundle = load_model_bundle(model_path)
            policy = CemPolicy.from_json(bundle["policy"])
            config = CemTrainingConfig.from_dict(bundle.get("config", {}))
            run_seed = int(bundle.get("seed", run_seed))
            run_id = int(bundle.get("run_id", run_id))

        if args.mode in {"eval", "all"}:
            targets = load_targets(args.test_targets)[: args.object_count]
            summary, rows = evaluate_cem(model, tcp_id, cube_body_id, targets, policy, config, variant, variant_info, args)
            summary.update({"run_id": run_id, "seed": run_seed, "model_path": args.model_path, "cem_model": str(model_path)})
            for row in rows:
                row.update({"run_id": run_id, "seed": run_seed})
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            write_csv(out_dir / "per_object_results.csv", rows)
            summaries.append(summary)
            per_target_rows.extend(rows)
            print(f"wrote {out_dir / 'summary.json'}")
            print(f"wrote {out_dir / 'per_object_results.csv'}")

        if args.mode == "view":
            targets = load_targets(args.test_targets)
            target = targets[args.target_index % len(targets)]
            view_cem(
                model,
                tcp_id,
                cube_body_id,
                target,
                policy,
                config,
                variant_info,
                realtime=not args.fast,
                view_seconds=args.view_seconds,
                loop_view=args.loop_view,
            )

    if summaries:
        write_combined_outputs(args, summaries, per_target_rows)
    args.out_dir = original_out_dir
    return summaries, per_target_rows


def main():
    args = parse_args()
    ensure_default_target_splits()
    all_summaries = []
    all_per_target_rows = []
    if args.mode == "view" or args.runs == 1:
        summaries, rows = run_once(args)
        all_summaries.extend(summaries)
        all_per_target_rows.extend(rows)
    else:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        for run_id in range(args.runs):
            summaries, rows = run_once(args, run_id=run_id)
            all_summaries.extend(summaries)
            all_per_target_rows.extend(rows)
        if all_summaries:
            write_csv(Path(args.out_dir) / "cem_disturbance_summary.csv", all_summaries, SUMMARY_FIELDS + ["run_id", "seed", "model_path", "cem_model"])
            write_csv(Path(args.out_dir) / "cem_disturbance_per_object_results.csv", all_per_target_rows)
            print(f"wrote {Path(args.out_dir) / 'cem_disturbance_summary.csv'}")
            print(f"wrote {Path(args.out_dir) / 'cem_disturbance_per_object_results.csv'}")


if __name__ == "__main__":
    main()
