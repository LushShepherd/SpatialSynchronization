"""Programmable raster-scanning LiDAR model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class RasterScan:
    """All emitted rays for one complete raster scan."""

    ray_index: Array
    scan_index: int
    pose_index: int
    line_index: Array
    sample_index: Array
    timestamps_s: Array
    nominal_horizontal_rad: Array
    nominal_vertical_rad: Array
    noisy_horizontal_rad: Array
    noisy_vertical_rad: Array
    directions_l: Array
    horizontal_phase_rad: float
    vertical_phase_rad: float


@dataclass(frozen=True)
class RasterScanner:
    """Configurable same-direction horizontal raster scanner."""

    horizontal_fov_deg: tuple[float, float]
    vertical_fov_deg: tuple[float, float]
    horizontal_interval_deg: float
    vertical_interval_deg: float
    scan_duration_s: float
    horizontal_sample_count: int
    vertical_line_count: int
    scan_direction: str = "left_to_right"
    fixed_horizontal_phase_deg: float | None = None
    fixed_vertical_phase_deg: float | None = None

    @classmethod
    def from_config(cls, config: dict) -> "RasterScanner":
        data = config["scanner"]
        h_fov = tuple(float(v) for v in data["horizontal_fov_deg"])
        v_fov = tuple(float(v) for v in data["vertical_fov_deg"])
        h_interval = float(data["horizontal_interval_deg"])
        v_interval = float(data["vertical_interval_deg"])
        if h_interval <= 0.0 or v_interval <= 0.0:
            raise ValueError("Angular intervals must be positive.")
        h_count = int(data.get("horizontal_sample_count") or _auto_count(h_fov, h_interval))
        v_count = int(data.get("vertical_line_count") or _auto_count(v_fov, v_interval))
        scanner = cls(
            horizontal_fov_deg=h_fov,
            vertical_fov_deg=v_fov,
            horizontal_interval_deg=h_interval,
            vertical_interval_deg=v_interval,
            scan_duration_s=float(data["scan_duration_s"]),
            horizontal_sample_count=h_count,
            vertical_line_count=v_count,
            scan_direction=str(data.get("scan_direction", "left_to_right")),
            fixed_horizontal_phase_deg=_optional_float(data.get("fixed_horizontal_phase_deg")),
            fixed_vertical_phase_deg=_optional_float(data.get("fixed_vertical_phase_deg")),
        )
        scanner.validate()
        return scanner

    def validate(self) -> None:
        if self.horizontal_fov_deg[0] > self.horizontal_fov_deg[1]:
            raise ValueError("Horizontal FOV min exceeds max.")
        if self.vertical_fov_deg[0] > self.vertical_fov_deg[1]:
            raise ValueError("Vertical FOV min exceeds max.")
        if self.horizontal_sample_count < 1 or self.vertical_line_count < 1:
            raise ValueError("Raster must contain at least one horizontal sample and one line.")
        if self.scan_duration_s <= 0.0:
            raise ValueError("scan_duration_s must be positive.")
        if self.scan_direction not in {"left_to_right", "right_to_left"}:
            raise ValueError("scan_direction must be left_to_right or right_to_left.")
        _validate_axis_extent(self.horizontal_fov_deg, self.horizontal_interval_deg, self.horizontal_sample_count)
        _validate_axis_extent(self.vertical_fov_deg, self.vertical_interval_deg, self.vertical_line_count)

    @property
    def ray_count(self) -> int:
        return self.horizontal_sample_count * self.vertical_line_count

    def generate_scan(
        self,
        scan_index: int,
        pose_index: int,
        start_time_s: float,
        rng: np.random.Generator,
        horizontal_noise_std_rad: float,
        vertical_noise_std_rad: float,
    ) -> RasterScan:
        h_phase = self._sample_phase_rad(rng, self.horizontal_interval_deg, self.fixed_horizontal_phase_deg)
        v_phase = self._sample_phase_rad(rng, self.vertical_interval_deg, self.fixed_vertical_phase_deg)
        h_angles = self._axis_angles_rad(self.horizontal_fov_deg, self.horizontal_interval_deg, self.horizontal_sample_count, h_phase)
        if self.scan_direction == "right_to_left":
            h_angles = h_angles[::-1]
        v_angles = self._axis_angles_rad(self.vertical_fov_deg, self.vertical_interval_deg, self.vertical_line_count, v_phase)
        h_grid = np.tile(h_angles, self.vertical_line_count)
        v_grid = np.repeat(v_angles, self.horizontal_sample_count)
        line_index = np.repeat(np.arange(self.vertical_line_count, dtype=np.int32), self.horizontal_sample_count)
        sample_index = np.tile(np.arange(self.horizontal_sample_count, dtype=np.int32), self.vertical_line_count)
        if horizontal_noise_std_rad > 0.0:
            noisy_h = h_grid + rng.normal(0.0, horizontal_noise_std_rad, size=h_grid.shape)
        else:
            noisy_h = h_grid.copy()
        if vertical_noise_std_rad > 0.0:
            noisy_v = v_grid + rng.normal(0.0, vertical_noise_std_rad, size=v_grid.shape)
        else:
            noisy_v = v_grid.copy()
        directions = angles_to_unit_vectors(noisy_h, noisy_v)
        line_duration = self.scan_duration_s / self.vertical_line_count
        sample_duration = line_duration / self.horizontal_sample_count
        timestamps = start_time_s + line_index * line_duration + sample_index * sample_duration
        return RasterScan(
            ray_index=np.arange(self.ray_count, dtype=np.int64),
            scan_index=int(scan_index),
            pose_index=int(pose_index),
            line_index=line_index,
            sample_index=sample_index,
            timestamps_s=timestamps,
            nominal_horizontal_rad=h_grid,
            nominal_vertical_rad=v_grid,
            noisy_horizontal_rad=noisy_h,
            noisy_vertical_rad=noisy_v,
            directions_l=directions,
            horizontal_phase_rad=h_phase,
            vertical_phase_rad=v_phase,
        )

    @staticmethod
    def _sample_phase_rad(
        rng: np.random.Generator,
        interval_deg: float,
        fixed_phase_deg: float | None,
    ) -> float:
        if fixed_phase_deg is not None:
            return float(np.deg2rad(fixed_phase_deg))
        return float(rng.uniform(0.0, np.deg2rad(interval_deg)))

    @staticmethod
    def _axis_angles_rad(fov_deg: tuple[float, float], interval_deg: float, count: int, phase_rad: float) -> Array:
        start = np.deg2rad(float(fov_deg[0])) + phase_rad
        angles = start + np.arange(count, dtype=float) * np.deg2rad(interval_deg)
        max_rad = np.deg2rad(float(fov_deg[1]))
        if np.any(angles > max_rad + 1.0e-12):
            raise ValueError("Generated raster angle exceeds configured field of view.")
        return angles


def angles_to_unit_vectors(horizontal_rad: Array, vertical_rad: Array) -> Array:
    """Construct LiDAR-frame unit rays from horizontal and vertical beam angles."""

    alpha = np.asarray(horizontal_rad, dtype=float)
    beta = np.asarray(vertical_rad, dtype=float)
    vectors = np.column_stack(
        [
            np.cos(beta) * np.cos(alpha),
            np.cos(beta) * np.sin(alpha),
            np.sin(beta),
        ]
    )
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _auto_count(fov_deg: tuple[float, float], interval_deg: float) -> int:
    width = float(fov_deg[1]) - float(fov_deg[0])
    if abs(width) <= 1.0e-12:
        return 1
    return max(1, int(np.floor(width / interval_deg)))


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _validate_axis_extent(fov_deg: tuple[float, float], interval_deg: float, count: int) -> None:
    if count == 1:
        if fov_deg[0] > fov_deg[1]:
            raise ValueError("Invalid FOV.")
        return
    max_angle = float(fov_deg[0]) + (count - 1) * float(interval_deg)
    if max_angle > float(fov_deg[1]) + 1.0e-12:
        raise ValueError("Configured sample/line count exceeds field of view.")
