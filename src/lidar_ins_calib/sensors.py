"""LiDAR and INS measurement error models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class NoiseConfig:
    lidar_range_std_mm: float = 0.0
    lidar_azimuth_std_deg: float = 0.0
    lidar_elevation_std_deg: float = 0.0
    lidar_outlier_ratio: float = 0.0
    ins_position_std_mm: float = 0.0
    ins_attitude_std_deg: float = 0.0
    ins_position_bias_std_mm: float = 0.0
    ins_attitude_bias_std_deg: float = 0.0
    time_offset_ms: float = 0.0

    @classmethod
    def from_mapping(cls, values: dict) -> "NoiseConfig":
        return cls(**{field: float(values.get(field, 0.0)) for field in cls.__dataclass_fields__})


def add_lidar_noise_spherical(
    points_lidar_m: np.ndarray,
    noise: NoiseConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add LiDAR noise in spherical measurement coordinates."""

    points = np.asarray(points_lidar_m, dtype=float)
    radius = np.linalg.norm(points, axis=1)
    safe_radius = np.maximum(radius, 1.0e-12)
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    elevation = np.arcsin(np.clip(points[:, 2] / safe_radius, -1.0, 1.0))

    radius = radius + rng.normal(0.0, noise.lidar_range_std_mm * 1.0e-3, size=len(points))
    azimuth = azimuth + rng.normal(0.0, np.deg2rad(noise.lidar_azimuth_std_deg), size=len(points))
    elevation = elevation + rng.normal(0.0, np.deg2rad(noise.lidar_elevation_std_deg), size=len(points))

    noisy = np.column_stack(
        [
            radius * np.cos(elevation) * np.cos(azimuth),
            radius * np.cos(elevation) * np.sin(azimuth),
            radius * np.sin(elevation),
        ]
    )

    if noise.lidar_outlier_ratio > 0.0:
        mask = rng.random(len(noisy)) < noise.lidar_outlier_ratio
        noisy[mask] += rng.normal(0.0, 0.3, size=(int(mask.sum()), 3))
    return noisy


def add_ins_noise(
    positions_m: np.ndarray,
    rotations_world_ins: Rotation,
    query_times_s: np.ndarray,
    noise: NoiseConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, Rotation]:
    """Add INS position and attitude noise."""

    positions = np.asarray(positions_m, dtype=float).copy()
    rotations = rotations_world_ins
    count = len(positions)

    if noise.ins_position_bias_std_mm > 0.0:
        bias = rng.normal(0.0, noise.ins_position_bias_std_mm * 1.0e-3, size=3)
        low_freq = np.sin(2.0 * np.pi * 0.08 * query_times_s[:, None] + np.array([0.0, 1.1, 2.2]))
        positions += bias * low_freq
    if noise.ins_position_std_mm > 0.0:
        positions += rng.normal(0.0, noise.ins_position_std_mm * 1.0e-3, size=positions.shape)

    rot_error = np.zeros((count, 3), dtype=float)
    if noise.ins_attitude_bias_std_deg > 0.0:
        bias_rad = rng.normal(0.0, np.deg2rad(noise.ins_attitude_bias_std_deg), size=3)
        low_freq = np.sin(2.0 * np.pi * 0.06 * query_times_s[:, None] + np.array([0.4, 1.5, 2.6]))
        rot_error += bias_rad * low_freq
    if noise.ins_attitude_std_deg > 0.0:
        rot_error += rng.normal(0.0, np.deg2rad(noise.ins_attitude_std_deg), size=(count, 3))

    if np.any(rot_error):
        rotations = rotations * Rotation.from_rotvec(rot_error)
    return positions, rotations
