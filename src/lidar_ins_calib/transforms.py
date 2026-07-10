"""Coordinate transforms and extrinsic parameter utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


ArrayLike = np.ndarray


@dataclass(frozen=True)
class Extrinsic:
    """LiDAR-to-INS spatial extrinsic.

    The convention is column-vector active rotation:
    p_W = R_WI @ (R_IL @ p_L + t_IL) + t_WI.
    """

    rotation: Rotation
    translation_m: ArrayLike

    def as_vector(self) -> ArrayLike:
        """Return [rotvec_IL, t_IL] for optimization."""

        return np.concatenate([self.rotation.as_rotvec(), self.translation_m.astype(float)])

    @classmethod
    def from_vector(cls, x: ArrayLike) -> "Extrinsic":
        """Build an extrinsic from [rotvec, translation]."""

        arr = np.asarray(x, dtype=float)
        if arr.shape != (6,):
            raise ValueError(f"Expected a 6-vector, got shape {arr.shape}.")
        return cls(Rotation.from_rotvec(arr[:3]), arr[3:6].copy())


def true_extrinsic_from_config(config: dict) -> Extrinsic:
    """Create the configured ground-truth LiDAR-to-INS extrinsic."""

    euler = np.asarray(config["extrinsic_true"]["euler_xyz_deg"], dtype=float)
    t = np.asarray(config["extrinsic_true"]["translation_m"], dtype=float)
    return Extrinsic(Rotation.from_euler("xyz", euler, degrees=True), t)


def transform_lidar_to_world(
    points_lidar: ArrayLike,
    extrinsic: Extrinsic,
    rotation_world_ins: Rotation,
    translation_world_ins_m: ArrayLike,
) -> ArrayLike:
    """Transform LiDAR points into the world frame."""

    p_i = extrinsic.rotation.apply(points_lidar) + extrinsic.translation_m
    return rotation_world_ins.apply(p_i) + np.asarray(translation_world_ins_m, dtype=float)


def transform_world_to_lidar(
    points_world: ArrayLike,
    extrinsic: Extrinsic,
    rotation_world_ins: Rotation,
    translation_world_ins_m: ArrayLike,
) -> ArrayLike:
    """Transform world points into the LiDAR frame."""

    p_i = rotation_world_ins.inv().apply(points_world - np.asarray(translation_world_ins_m, dtype=float))
    return extrinsic.rotation.inv().apply(p_i - extrinsic.translation_m)


def rotation_error_deg(estimated: Rotation, truth: Rotation) -> float:
    """Return total angle error in degrees, with acos input clipped."""

    delta = estimated.as_matrix().T @ truth.as_matrix()
    value = (float(np.trace(delta)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(value, -1.0, 1.0))))


def rotation_component_error_deg(estimated: Rotation, truth: Rotation) -> ArrayLike:
    """Return roll/pitch/yaw component error in degrees using xyz Euler increments."""

    delta = estimated * truth.inv()
    return delta.as_euler("xyz", degrees=True)


def assert_rotation_matrix(matrix: ArrayLike, atol: float = 1.0e-10) -> None:
    """Validate that a matrix is a proper rotation matrix."""

    m = np.asarray(matrix, dtype=float)
    if m.shape != (3, 3):
        raise ValueError(f"Rotation matrix must be 3x3, got {m.shape}.")
    if not np.allclose(m.T @ m, np.eye(3), atol=atol):
        raise ValueError("Rotation matrix is not orthogonal.")
    if not np.isclose(np.linalg.det(m), 1.0, atol=atol):
        raise ValueError("Rotation matrix determinant is not close to 1.")
