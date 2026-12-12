"""Kinematic reachability audit of the target splits (used by audit_environment.py).

Every target of train / validation / test is solved with the planar chain of
kinematic_reach.py under the nominal model and joint limits, then again under random
link-length errors and random zero-offsets to see how much those disturbances move the
limit margin.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from common import DISTURBANCE_SCALES, REGION_ORDER, target_region
from kinematic_reach import PlanarChain, planar_model, planar_model_error, reachability, solve

SPLITS = ("train", "validation", "test")
CLOUD_SAMPLES = 600_000
RANDOM_STARTS = 40
DENSE_STARTS = 400
DRAWS = 100


def _status(chain, targets, yaw, pitch_init, low, high):
    error, margin, _ = solve(chain, targets, yaw, pitch_init)
    yaw_margin = np.minimum(yaw - low[:, 0], high[:, 0] - yaw)
    margin = np.minimum(margin, yaw_margin[:, None])
    converged = error <= 1e-3
    solved = converged.any(axis=1)
    interior = (converged & (margin >= np.deg2rad(5.0))).any(axis=1)
    status = np.where(~solved, "unreachable", np.where(interior, "interior", "boundary"))
    # margin of the best solution found for each problem (a restart may also land on a limit)
    best_margin = np.where(converged, margin, np.nan).max(axis=1)
    return status, solved, best_margin


def audit_reachability(model_path, targets_by_split: dict, rng) -> tuple[dict, list[dict]]:
    chain = planar_model(model_path)
    names = [name for name in SPLITS if name in targets_by_split]
    targets = np.vstack([targets_by_split[name] for name in names])
    split_of = np.concatenate([[name] * len(targets_by_split[name]) for name in names])
    split_start = {name: int(np.sum([len(targets_by_split[n]) for n in names[: names.index(name)]])) for name in names}

    # initial pitches: the sampled cloud's nearest points plus random starts
    cloud = rng.uniform(chain.low[1:], chain.high[1:], size=(CLOUD_SAMPLES, 3))
    radial, height = chain.plane(cloud)
    nearest = cKDTree(np.c_[radial, height]).query(
        np.c_[np.hypot(targets[:, 0], targets[:, 1]), targets[:, 2]], k=8
    )[1]
    random_starts = rng.uniform(chain.low[1:], chain.high[1:], (len(targets), RANDOM_STARTS, 3))
    result = reachability(chain, targets, np.concatenate([cloud[nearest], random_starts], axis=1))
    # anything not clearly interior gets a much denser search before it is called unreachable
    doubtful = np.flatnonzero(result["status"] != "interior")
    dense_pass = {"targets": int(len(doubtful)), "starts": DENSE_STARTS}
    if len(doubtful):
        dense = reachability(
            chain, targets[doubtful], rng.uniform(chain.low[1:], chain.high[1:], (len(doubtful), DENSE_STARTS, 3))
        )
        for key, values in dense.items():
            result[key][doubtful] = values

    summary = {
        "planar_model_max_abs_error_m": planar_model_error(model_path, chain, rng),
        "chain": {
            "shoulder_z_m": float(chain.shoulder_z),
            "link_lengths_m": [float(v) for v in chain.lengths],
            "total_reach_m": float(chain.lengths.sum()),
            "joint_limits_rad": [float(chain.low[0]), float(chain.high[0])],
        },
        "criteria": {
            "solution_tolerance_mm": 1.0,
            "interior_margin_deg": 5.0,
            "starts_per_target": f"{8 + RANDOM_STARTS} (dense pass on non-interior targets: {DENSE_STARTS})",
            "dense_pass": dense_pass,
        },
        "by_split": {},
        "by_region": {},
        "overall": dict(Counter(result["status"])),
        "limit_margin_deg_overall": {
            "min": float(result["margin_deg"].min()),
            "median": float(np.median(result["margin_deg"])),
        },
    }
    for name in names:
        mask = split_of == name
        summary["by_split"][name] = {
            "count": int(mask.sum()),
            "status": dict(Counter(result["status"][mask])),
            "limit_margin_deg_min": float(result["margin_deg"][mask].min()),
            "limit_margin_deg_median": float(np.median(result["margin_deg"][mask])),
        }
    regions = np.array([target_region(point) for point in targets])
    for region in REGION_ORDER:
        mask = regions == region
        summary["by_region"][region] = {
            "count": int(mask.sum()),
            "status": dict(Counter(result["status"][mask])),
            "limit_margin_deg_min": float(result["margin_deg"][mask].min()),
        }
    summary["under_disturbance"] = _disturbance_study(chain, targets, split_of, result["solution"], rng)

    rows = []
    for index, point in enumerate(targets):
        rows.append(
            {
                "split": split_of[index],
                "target_id": index - split_start[split_of[index]],
                "x_m": float(point[0]),
                "y_m": float(point[1]),
                "z_m": float(point[2]),
                "region": target_region(point),
                "reachability": str(result["status"][index]),
                "best_error_mm": float(result["best_error_mm"][index]),
                "limit_margin_deg": float(result["margin_deg"][index]),
                "limit_joints": ";".join(result["limit_joints"][index]),
                "solution_q1_q4_rad": [float(v) for v in result["solution"][index]],
            }
        )
    return summary, rows


def _disturbance_study(chain: PlanarChain, targets, split_of, nominal_solution, rng) -> dict:
    """Every target under DRAWS random realisations of each model disturbance."""
    count = len(targets)
    repeat = np.repeat(np.arange(count), DRAWS)
    batch_targets = targets[repeat]
    nominal_pitch = nominal_solution[repeat][:, None, 1:]
    broad_low = np.broadcast_to(chain.low, (count * DRAWS, 4))
    broad_high = np.broadcast_to(chain.high, (count * DRAWS, 4))
    out = {}
    for scale in DISTURBANCE_SCALES[1:]:
        starts = np.concatenate(
            [nominal_pitch, rng.uniform(chain.low[1:], chain.high[1:], (count * DRAWS, 4, 3))], axis=1
        )
        # link-length error: the four attachment offsets of link2..link5 move along z
        link_error = rng.uniform(-1.0, 1.0, (count * DRAWS, 4)) * 0.002 * scale
        link_chain = PlanarChain(
            chain.shoulder_z + link_error[:, 0],
            chain.lengths[None, :] + link_error[:, 1:4],
            broad_low,
            broad_high,
        )
        # zero-offset: the servo tracks command + offset, so a joint loses |offset| of range
        offset = np.deg2rad(rng.uniform(-1.0, 1.0, (count * DRAWS, 5)) * 1.5 * scale)
        low = broad_low.copy()
        high = broad_high.copy()
        low[:, :4] += np.maximum(offset[:, :4], 0.0)
        high[:, :4] += np.minimum(offset[:, :4], 0.0)
        offset_chain = PlanarChain(chain.shoulder_z, chain.lengths, low, high)

        cases = (
            ("link_length_error", link_chain, broad_low, broad_high),
            ("joint_zero_offset", offset_chain, low, high),
        )
        for label, perturbed, perturbed_low, perturbed_high in cases:
            yaw = np.clip(
                np.arctan2(batch_targets[:, 1], batch_targets[:, 0]), perturbed_low[:, 0], perturbed_high[:, 0]
            )
            status, solved, best_margin = _status(
                perturbed, batch_targets, yaw, starts, perturbed_low, perturbed_high
            )
            out[f"{label}@{scale:.1f}"] = {
                "pairs": int(status.size),
                "status": dict(Counter(status)),
                "unreachable_fraction": float(np.mean(status == "unreachable")),
                "interior_fraction": float(np.mean(status == "interior")),
                # smallest limit margin, over all pairs, of the best solution of each pair
                "best_solution_margin_deg_min": float(np.nanmin(np.rad2deg(best_margin))) if solved.any() else None,
                "by_split_unreachable_fraction": {
                    name: float(np.mean(status[split_of[repeat] == name] == "unreachable")) for name in SPLITS
                },
            }
    return out
