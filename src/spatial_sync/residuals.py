"""Calibration residual functions."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from spatial_sync.simulation import Dataset


Array = np.ndarray


def transform_observations_world(vector: Array, dataset: Dataset) -> Array:
    """Transform retained measured LiDAR points to world coordinates."""

    rot_il = Rotation.from_rotvec(np.asarray(vector[:3], dtype=float))
    trans_il = np.asarray(vector[3:6], dtype=float)
    points_i = rot_il.apply(dataset.lidar_points_m) + trans_il
    mats = dataset.ins_rotations_wi[dataset.scan_indices]
    return np.einsum("nij,nj->ni", mats, points_i) + dataset.ins_positions_wi_m[dataset.scan_indices]


def calibration_residuals(vector: Array, dataset: Dataset) -> Array:
    """Point-to-plane and point-to-sphere residuals in meters."""

    if dataset.retained_point_count == 0 or not np.all(np.isfinite(vector)):
        return np.full(max(dataset.retained_point_count, 1), 1.0e6, dtype=float)
    try:
        points_w = transform_observations_world(vector, dataset)
    except ValueError:
        return np.full(dataset.retained_point_count, 1.0e6, dtype=float)
    residual = np.zeros(dataset.retained_point_count, dtype=float)
    plane_mask = dataset.target_type == 0
    if np.any(plane_mask):
        offset = points_w[plane_mask] - dataset.plane_points_w[plane_mask]
        residual[plane_mask] = np.einsum("ij,ij->i", dataset.plane_normals_w[plane_mask], offset)
    sphere_mask = dataset.target_type == 1
    if np.any(sphere_mask):
        offset = points_w[sphere_mask] - dataset.sphere_centers_w[sphere_mask]
        residual[sphere_mask] = np.linalg.norm(offset, axis=1) - dataset.sphere_radii_m[sphere_mask]
    return residual
