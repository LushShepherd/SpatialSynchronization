"""Raw INS sample generation and scan-level averaging."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


Array = np.ndarray


@dataclass(frozen=True)
class InsNoise:
    """Raw 200 Hz INS sample noise settings."""

    sample_hz: float
    position_std_m: Array
    attitude_std_rad: Array

    @classmethod
    def from_config(cls, config: dict) -> "InsNoise":
        data = config["noise"]["ins"]
        pos_std_mm = data.get("position_std_mm", 0.0)
        att_std_deg = data.get("attitude_std_deg", 0.0)
        return cls(
            sample_hz=float(data.get("sample_hz", 200.0)),
            position_std_m=_std_vector(pos_std_mm, 1.0e-3),
            attitude_std_rad=_std_vector(att_std_deg, np.pi / 180.0),
        )


@dataclass(frozen=True)
class InsAverage:
    """Averaged INS pose and raw-sample diagnostics for one LiDAR scan."""

    raw_position_m: Array
    raw_rotation: Rotation
    average_position_m: Array
    average_rotation: Rotation
    empirical_position_std_m: float
    empirical_attitude_std_deg: float


def raw_sample_count(sample_hz: float, scan_duration_s: float) -> int:
    return max(1, int(round(float(sample_hz) * float(scan_duration_s))))


def average_scan_ins(
    true_position_wi_m: Array,
    true_rotation_wi: Rotation,
    scan_duration_s: float,
    noise: InsNoise,
    rng: np.random.Generator,
) -> InsAverage:
    """Generate raw INS samples during one static LiDAR scan and average them."""

    count = raw_sample_count(noise.sample_hz, scan_duration_s)
    true_position = np.asarray(true_position_wi_m, dtype=float)
    if np.any(noise.position_std_m > 0.0):
        raw_pos = true_position + rng.normal(0.0, noise.position_std_m, size=(count, 3))
    else:
        raw_pos = np.repeat(true_position[None, :], count, axis=0)

    if np.any(noise.attitude_std_rad > 0.0):
        eps = rng.normal(0.0, noise.attitude_std_rad, size=(count, 3))
        raw_rot = true_rotation_wi * Rotation.from_rotvec(eps)
    else:
        raw_rot = Rotation.from_quat(np.repeat(true_rotation_wi.as_quat()[None, :], count, axis=0))

    mean_rot = rotation_mean(raw_rot)
    rel = mean_rot.inv() * raw_rot
    att_std_deg = float(np.degrees(np.std(np.linalg.norm(rel.as_rotvec(), axis=1), ddof=0)))
    return InsAverage(
        raw_position_m=raw_pos,
        raw_rotation=raw_rot,
        average_position_m=np.mean(raw_pos, axis=0),
        average_rotation=mean_rot,
        empirical_position_std_m=float(np.mean(np.std(raw_pos, axis=0, ddof=0))),
        empirical_attitude_std_deg=att_std_deg,
    )


def rotation_mean(rotations: Rotation) -> Rotation:
    """Quaternion Markley mean with sign consistency and normalization."""

    quats = rotations.as_quat()
    if quats.ndim == 1:
        return Rotation.from_quat(quats)
    ref = quats[0]
    signed = quats.copy()
    dots = signed @ ref
    signed[dots < 0.0] *= -1.0
    accumulator = signed.T @ signed
    values, vectors = np.linalg.eigh(accumulator)
    quat = vectors[:, int(np.argmax(values))]
    if quat @ ref < 0.0:
        quat *= -1.0
    quat /= np.linalg.norm(quat)
    return Rotation.from_quat(quat)


def _std_vector(value: object, scale: float) -> Array:
    if isinstance(value, list | tuple):
        arr = np.asarray(value, dtype=float)
        if arr.shape != (3,):
            raise ValueError("Axis-wise standard deviation must be a 3-vector.")
        return arr * scale
    return np.repeat(float(value) * scale, 3)
