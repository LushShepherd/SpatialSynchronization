"""Calibration residual functions."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from lidar_ins_calib.simulation import SimulationResult


def transform_observations_world(x: np.ndarray, sim: SimulationResult) -> np.ndarray:
    """Transform all observed LiDAR points into world coordinates for an x vector."""

    rot_il = Rotation.from_rotvec(np.asarray(x[:3], dtype=float)).as_matrix()
    trans_il = np.asarray(x[3:6], dtype=float)
    points_i = sim.lidar_points_m @ rot_il.T + trans_il
    mats = sim.ins_rotation_matrices[sim.frame_indices]
    return np.einsum("nij,nj->ni", mats, points_i) + sim.ins_positions_m[sim.frame_indices]


def calibration_residuals(x: np.ndarray, sim: SimulationResult) -> np.ndarray:
    """Compute point-to-plane and sphere residuals in meters."""

    if not np.all(np.isfinite(x)):
        return np.full(len(sim.lidar_points_m), 1.0e6, dtype=float)

    try:
        points_w = transform_observations_world(x, sim)
    except ValueError:
        return np.full(len(sim.lidar_points_m), 1.0e6, dtype=float)

    residual = np.zeros(len(points_w), dtype=float)
    plane_mask = sim.target_type == 0
    if np.any(plane_mask):
        diff = points_w[plane_mask] - sim.plane_points[plane_mask]
        residual[plane_mask] = np.einsum("ij,ij->i", sim.plane_normals[plane_mask], diff)

    sphere_mask = sim.target_type == 1
    if np.any(sphere_mask):
        diff = points_w[sphere_mask] - sim.sphere_centers[sphere_mask]
        residual[sphere_mask] = np.linalg.norm(diff, axis=1) - sim.sphere_radii[sphere_mask]
    return residual
