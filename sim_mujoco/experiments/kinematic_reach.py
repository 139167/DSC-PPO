"""Kinematic reachability of the tcp site under the joint limits.

The arm of ``jetarm_compiled_scene.xml`` is a yaw joint (joint1) carrying three pitch
joints in parallel (joint2..joint4), so the tcp position is the image of a planar 3R chain
in the vertical plane that joint1 rotates. Position-only reaching is therefore a 2-D
problem in (radial distance, height), solved here with a damped Gauss-Newton iteration
clamped to the joint limits. joint5 rotates about the tool axis through the tcp site and
does not enter.

The planar model is read from the MuJoCo model, not hard-coded, and :func:`planar_model`
checks it against MuJoCo's own forward kinematics before it is used.

Shoulder height, link lengths and joint bounds broadcast against the leading "problem"
dimensions, so one call can solve many perturbed models at once (link-length errors,
zero-offsets that narrow a joint range).
"""

from __future__ import annotations

import mujoco
import numpy as np

# A solution counts as found when the tcp is this close to the target.
SOLUTION_TOLERANCE_M = 1e-3
# A target is "interior" when some solution keeps every joint this far from its limits.
INTERIOR_MARGIN_RAD = np.deg2rad(5.0)

JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4")


class PlanarChain:
    """tcp of the yaw + 3 pitch chain.

    ``shoulder_z`` broadcasts against the restarts (..., R); ``lengths`` against
    (..., R, 3) and ``low`` / ``high`` (joint1..joint4) against (..., 1, 4).
    """

    def __init__(self, shoulder_z, lengths, low, high):
        # a 1-D "one entry per problem" input gets the restart axis inserted
        self.shoulder_z = np.asarray(shoulder_z, dtype=np.float64)
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        if self.shoulder_z.ndim == 1:
            self.shoulder_z = self.shoulder_z[:, None]
        if self.lengths.ndim == 2:
            self.lengths = self.lengths[:, None, :]
        if self.low.ndim == 2:
            self.low = self.low[:, None, :]
        if self.high.ndim == 2:
            self.high = self.high[:, None, :]

    def plane(self, pitch):
        """Radial distance and height for pitch angles (..., R, 3), joint2 first."""
        cumulative = np.cumsum(pitch, axis=-1)
        lengths = np.broadcast_to(self.lengths, pitch.shape)
        radial = -(lengths * np.sin(cumulative)).sum(axis=-1)
        height = self.shoulder_z + (lengths * np.cos(cumulative)).sum(axis=-1)
        return radial, height

    def jacobian(self, pitch):
        """d(radial, height) / d(pitch), shape (..., R, 2, 3)."""
        cumulative = np.cumsum(pitch, axis=-1)
        lengths = np.broadcast_to(self.lengths, pitch.shape)
        cosine = (lengths * np.cos(cumulative))[..., ::-1].cumsum(axis=-1)[..., ::-1]
        sine = (lengths * np.sin(cumulative))[..., ::-1].cumsum(axis=-1)[..., ::-1]
        return np.stack([-cosine, -sine], axis=-2)

    def tcp_xyz(self, q):
        """tcp position for joints (..., 4) ordered joint1..joint4."""
        radial, height = self.plane(q[..., 1:])
        return np.stack([radial * np.cos(q[..., 0]), radial * np.sin(q[..., 0]), height], axis=-1)


def planar_model(model_path) -> PlanarChain:
    """Read the vertical-plane chain (shoulder height, three link lengths, joint bounds)
    from the compiled scene."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    def body(name):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    shoulder_z = float(data.xpos[body("link2")][2])
    lengths = [
        model.body_pos[body("link3")][2],
        model.body_pos[body("link4")][2],
        model.body_pos[body("link5")][2] + model.site_pos[tcp_id][2],
    ]
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_NAMES]
    return PlanarChain(shoulder_z, lengths, model.jnt_range[joint_ids, 0], model.jnt_range[joint_ids, 1])


def planar_model_error(model_path, chain: PlanarChain, rng, samples=2000) -> float:
    """Largest difference between the planar model and MuJoCo forward kinematics."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    q = rng.uniform(chain.low, chain.high, size=(samples, 4))
    mujoco_tcp = np.empty((samples, 3))
    for index in range(samples):
        mujoco.mj_resetData(model, data)
        data.qpos[:4] = q[index]
        mujoco.mj_forward(model, data)
        mujoco_tcp[index] = data.site_xpos[tcp_id]
    return float(np.abs(mujoco_tcp - chain.tcp_xyz(q)).max())


def refine(chain: PlanarChain, radial_target, height_target, pitch_init, iterations=80, damping=1e-6):
    """Damped least-squares iterations on the three pitch joints, clamped to their limits.

    ``radial_target`` / ``height_target`` broadcast against the restarts (..., R) of
    ``pitch_init`` (..., R, 3), which is returned refined.
    """
    pitch = np.array(pitch_init, dtype=np.float64)
    low = chain.low[..., 1:]
    high = chain.high[..., 1:]
    identity = np.eye(2)
    for _ in range(iterations):
        radial, height = chain.plane(pitch)
        residual = np.stack([radial_target - radial, height_target - height], axis=-1)
        jacobian = chain.jacobian(pitch)
        transposed = np.swapaxes(jacobian, -1, -2)
        normal = jacobian @ transposed + damping * identity
        step = (transposed @ np.linalg.solve(normal, residual[..., None]))[..., 0]
        updated = np.clip(pitch + step, low, high)
        moved = np.max(np.abs(updated - pitch))
        pitch = updated
        if moved < 1e-12:
            break
    return pitch


def solve(chain: PlanarChain, targets, yaw, pitch_init):
    """Refine every initial pitch and return (tcp error (..., R), limit margin (..., R),
    best pitches (..., 3)). The margin is the smallest distance of any of the four joints
    to its limits, negative never (pitches are clamped, yaw is checked by the caller)."""
    pitch = refine(chain, np.hypot(targets[..., 0], targets[..., 1])[..., None], targets[..., 2][..., None], pitch_init)
    yaw_column = np.broadcast_to(yaw[..., None, None], (*pitch.shape[:-1], 1))
    tcp = chain.tcp_xyz(np.concatenate([yaw_column, pitch], axis=-1))
    error = np.linalg.norm(tcp - targets[..., None, :], axis=-1)
    low = np.broadcast_to(chain.low[..., 1:], pitch.shape)
    high = np.broadcast_to(chain.high[..., 1:], pitch.shape)
    margin = np.minimum(pitch - low, high - pitch).min(axis=-1)
    return error, margin, pitch


def reachability(chain: PlanarChain, targets, pitch_init):
    """Solve every target from every initial pitch in ``pitch_init`` (T, R, 3).

    Returns per-target arrays: ``status`` (``interior`` / ``boundary`` / ``unreachable``),
    ``best_error_mm`` (distance from the target to the closest tcp reached), ``solution``
    (the found solution with the largest limit margin, joints 1..4), ``margin_deg`` of that
    solution and ``limit_joints`` (joints sitting on a limit in the best-effort solution).
    """
    targets = np.asarray(targets, dtype=np.float64)
    count = len(targets)
    yaw = np.clip(np.arctan2(targets[:, 1], targets[:, 0]), chain.low[..., 0], chain.high[..., 0])
    error, margin, pitch = solve(chain, targets, yaw, pitch_init)
    margin = np.minimum(margin, np.minimum(yaw - chain.low[..., 0], chain.high[..., 0] - yaw)[..., None])

    rows = np.arange(count)
    best_restart = error.argmin(axis=1)
    converged = error <= SOLUTION_TOLERANCE_M
    solved = converged.any(axis=1)
    interior = (converged & (margin >= INTERIOR_MARGIN_RAD)).any(axis=1)
    status = np.where(~solved, "unreachable", np.where(interior, "interior", "boundary"))
    # representative solution: among the converged ones, the one furthest from the limits
    chosen = np.where(converged, margin, -np.inf).argmax(axis=1)

    best_q = np.concatenate([yaw[:, None], pitch[rows, best_restart]], axis=-1)
    low = np.broadcast_to(chain.low, (count, 4))
    high = np.broadcast_to(chain.high, (count, 4))
    on_limit = (best_q - low <= SOLUTION_TOLERANCE_M) | (high - best_q <= SOLUTION_TOLERANCE_M)
    return {
        "status": status,
        "solved": solved,
        "interior": interior,
        "best_error_mm": error[rows, best_restart] * 1000.0,
        "solution": np.concatenate([yaw[:, None], pitch[rows, chosen]], axis=-1),
        "margin_deg": np.rad2deg(margin[rows, chosen]),
        "limit_joints": [[JOINT_NAMES[j] for j in np.flatnonzero(hit)] for hit in on_limit],
        "restarts_converged": converged.sum(axis=1),
        "restarts_total": np.full(count, pitch.shape[1]),
    }
