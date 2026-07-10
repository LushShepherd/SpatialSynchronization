"""INS trajectory models and interpolation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class TrajectorySamples:
    times_s: np.ndarray
    positions_m: np.ndarray
    rotations_world_ins: Rotation
    linear_velocity_mps: np.ndarray
    angular_velocity_radps: np.ndarray


def _sin_series(times: np.ndarray, amplitudes: list[float], freqs: list[float], phases: list[float]) -> np.ndarray:
    values = []
    for amp, freq, phase in zip(amplitudes, freqs, phases, strict=True):
        values.append(amp * np.sin(2.0 * np.pi * freq * times + phase))
    return np.column_stack(values)


def analytic_pose(name: str, times_s: np.ndarray) -> tuple[np.ndarray, Rotation]:
    """Return trajectory position and R_WI for arbitrary times."""

    t = np.asarray(times_s, dtype=float)
    base = np.array([0.0, 0.0, 1.4], dtype=float)

    if name == "static":
        pos = np.repeat(base[None, :], len(t), axis=0)
        euler_deg = np.zeros((len(t), 3), dtype=float)
    elif name == "translation_only":
        pos = base + _sin_series(t, [0.8, 0.6, 0.35], [0.37, 0.53, 0.71], [0.1, 1.1, 2.0])
        euler_deg = np.zeros((len(t), 3), dtype=float)
    elif name == "single_axis_rotation":
        pos = np.repeat(base[None, :], len(t), axis=0)
        euler_deg = np.column_stack(
            [
                np.zeros(len(t)),
                np.zeros(len(t)),
                12.0 * np.sin(2.0 * np.pi * 0.47 * t + 0.3),
            ]
        )
    elif name == "three_axis_rotation":
        pos = np.repeat(base[None, :], len(t), axis=0)
        euler_deg = _sin_series(t, [8.0, 6.0, 10.0], [0.41, 0.59, 0.73], [0.2, 1.0, 2.1])
    elif name == "strong_6dof":
        pos = base + _sin_series(t, [1.0, 0.8, 0.5], [0.31, 0.47, 0.67], [0.1, 1.2, 2.3])
        euler_deg = _sin_series(t, [10.0, 8.0, 15.0], [0.43, 0.61, 0.79], [0.4, 1.5, 2.6])
    elif name == "sea_state_2":
        pos = base + _sin_series(t, [0.15, 0.10, 0.30], [0.22, 0.31, 0.42], [0.2, 1.3, 2.2])
        euler_deg = _sin_series(t, [3.0, 2.0, 1.0], [0.28, 0.36, 0.49], [0.5, 1.6, 2.7])
    else:
        raise ValueError(f"Unknown trajectory: {name}")

    rotations = Rotation.from_euler("xyz", euler_deg, degrees=True)
    return pos, rotations


def sample_trajectory(name: str, times_s: np.ndarray) -> TrajectorySamples:
    """Sample a trajectory and compute finite-difference velocities."""

    times = np.asarray(times_s, dtype=float)
    if len(times) < 2:
        raise ValueError("At least two trajectory samples are required.")
    positions, rotations = analytic_pose(name, times)
    linear_velocity = np.gradient(positions, times, axis=0, edge_order=1)

    rotvec = rotations.as_rotvec()
    angular_velocity = np.gradient(rotvec, times, axis=0, edge_order=1)
    return TrajectorySamples(times, positions, rotations, linear_velocity, angular_velocity)


def interpolate_poses(samples: TrajectorySamples, query_times_s: np.ndarray) -> tuple[np.ndarray, Rotation]:
    """Interpolate sampled INS poses with linear position and SLERP rotation."""

    query = np.asarray(query_times_s, dtype=float)
    clipped = np.clip(query, samples.times_s[0], samples.times_s[-1])
    positions = np.column_stack(
        [
            np.interp(clipped, samples.times_s, samples.positions_m[:, axis])
            for axis in range(3)
        ]
    )
    slerp = Slerp(samples.times_s, samples.rotations_world_ins)
    rotations = slerp(clipped)
    return positions, rotations
