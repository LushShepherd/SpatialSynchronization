"""Coordinate conventions and LiDAR-INS transform helpers.

Convention used everywhere in this package:

* active rotations acting on column vectors;
* ``R_IL`` maps LiDAR coordinates into INS coordinates;
* ``R_WI`` maps INS coordinates into world coordinates;
* ``p_W = R_WI @ (R_IL @ p_L + t_IL) + t_WI``;
* Euler configuration values use SciPy ``xyz`` order in degrees;
* internal angular increments and rotation vectors are radians;
* translations are meters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


Array = np.ndarray


@dataclass(frozen=True)
class Extrinsic:
    """LiDAR-to-INS extrinsic parameters."""

    rotation: Rotation
    translation_m: Array

    def as_vector(self) -> Array:
        """Return the optimizer vector ``[rotvec_IL, t_IL]``."""

        return np.concatenate([self.rotation.as_rotvec(), np.asarray(self.translation_m, dtype=float)])

    @classmethod
    def from_vector(cls, vector: Array) -> "Extrinsic":
        arr = np.asarray(vector, dtype=float)
        if arr.shape != (6,):
            raise ValueError(f"Expected 6-vector extrinsic, got {arr.shape}.")
        return cls(Rotation.from_rotvec(arr[:3]), arr[3:6].copy())

    @classmethod
    def from_config(cls, config: dict) -> "Extrinsic":
        data = config["extrinsic_true"]
        rotation = Rotation.from_euler("xyz", data["euler_xyz_deg"], degrees=True)
        translation = np.asarray(data["translation_m"], dtype=float)
        return cls(rotation, translation)


def assert_rotation_matrix(matrix: Array, atol: float = 1.0e-10) -> None:
    mat = np.asarray(matrix, dtype=float)
    if mat.shape != (3, 3):
        raise ValueError(f"Rotation matrix must be 3x3, got {mat.shape}.")
    if not np.allclose(mat.T @ mat, np.eye(3), atol=atol):
        raise ValueError("Rotation matrix is not orthonormal.")
    if not np.isclose(np.linalg.det(mat), 1.0, atol=atol):
        raise ValueError("Rotation matrix determinant is not +1.")


def transform_lidar_to_world(
    points_l: Array,
    extrinsic: Extrinsic,
    rotation_wi: Rotation,
    translation_wi_m: Array,
) -> Array:
    """Transform LiDAR-frame points into world coordinates."""

    points_i = extrinsic.rotation.apply(points_l) + np.asarray(extrinsic.translation_m, dtype=float)
    return rotation_wi.apply(points_i) + np.asarray(translation_wi_m, dtype=float)


def transform_world_to_lidar(
    points_w: Array,
    extrinsic: Extrinsic,
    rotation_wi: Rotation,
    translation_wi_m: Array,
) -> Array:
    """Transform world-frame points into LiDAR coordinates."""

    points_i = rotation_wi.inv().apply(np.asarray(points_w, dtype=float) - np.asarray(translation_wi_m, dtype=float))
    return extrinsic.rotation.inv().apply(points_i - np.asarray(extrinsic.translation_m, dtype=float))


def lidar_origin_world(extrinsic: Extrinsic, rotation_wi: Rotation, translation_wi_m: Array) -> Array:
    """Return the LiDAR origin in world coordinates for one INS pose."""

    return rotation_wi.apply(extrinsic.translation_m) + np.asarray(translation_wi_m, dtype=float)


def lidar_direction_world(directions_l: Array, extrinsic: Extrinsic, rotation_wi: Rotation) -> Array:
    """Rotate LiDAR-frame unit directions into the world frame."""

    return (rotation_wi * extrinsic.rotation).apply(directions_l)


def rotation_error_deg(estimated: Rotation, truth: Rotation) -> float:
    """Return total geodesic rotation error in degrees."""

    delta = estimated * truth.inv()
    return float(np.degrees(np.linalg.norm(delta.as_rotvec())))


def rotation_component_error_deg(estimated: Rotation, truth: Rotation) -> Array:
    """Return roll, pitch, yaw error components using xyz Euler increments."""

    return (estimated * truth.inv()).as_euler("xyz", degrees=True)


def convention_summary() -> dict[str, str]:
    """Machine-readable convention record written into outputs."""

    return {
        "rotation_action": "active column-vector rotation",
        "transform_formula": "p_W = R_WI @ (R_IL @ p_L + t_IL) + t_WI",
        "extrinsic_rotation": "R_IL maps LiDAR frame L to INS frame I",
        "ins_rotation": "R_WI maps INS frame I to world frame W",
        "euler_order": "xyz",
        "euler_units": "degrees in YAML; radians internally",
        "translation_units": "meters",
        "rotation_vector_units": "radians",
        "quaternion_order": "SciPy [x, y, z, w]",
    }
