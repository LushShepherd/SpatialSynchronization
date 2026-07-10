"""End-to-end synthetic observation generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lidar_ins_calib.scene import (
    CalibrationScene,
    create_scene,
    equal_total_point_counts,
    sample_scene_points,
    scene_metadata,
)
from lidar_ins_calib.sensors import NoiseConfig, add_ins_noise, add_lidar_noise_spherical
from lidar_ins_calib.trajectory import interpolate_poses, sample_trajectory
from lidar_ins_calib.transforms import Extrinsic, transform_world_to_lidar, true_extrinsic_from_config


@dataclass(frozen=True)
class SimulationResult:
    scene_name: str
    trajectory_name: str
    scene: CalibrationScene
    noise: NoiseConfig
    seed: int
    lidar_times_s: np.ndarray
    lidar_points_m: np.ndarray
    frame_indices: np.ndarray
    ins_positions_m: np.ndarray
    ins_rotation_matrices: np.ndarray
    target_type: np.ndarray
    target_index: np.ndarray
    plane_normals: np.ndarray
    plane_points: np.ndarray
    sphere_centers: np.ndarray
    sphere_radii: np.ndarray
    source_points_world_m: np.ndarray
    sampling_mode: str
    points_per_frame: int
    plane_count: int
    unique_plane_normal_count: int
    sphere_count: int
    target_count: int


def _make_time_grid(start: float, stop: float, hz: float) -> np.ndarray:
    step = 1.0 / hz
    count = int(np.floor((stop - start) * hz)) + 1
    return start + np.arange(count, dtype=float) * step


def _target_arrays(scene: CalibrationScene, target_type: np.ndarray, target_index: np.ndarray) -> tuple[np.ndarray, ...]:
    n = len(target_type)
    plane_normals = np.zeros((n, 3), dtype=float)
    plane_points = np.zeros((n, 3), dtype=float)
    sphere_centers = np.zeros((n, 3), dtype=float)
    sphere_radii = np.zeros(n, dtype=float)

    for row, (kind, index) in enumerate(zip(target_type, target_index, strict=True)):
        if kind == 0:
            plane = scene.planes[int(index)]
            plane_normals[row] = plane.normal
            plane_points[row] = plane.point
        else:
            sphere = scene.spheres[int(index)]
            sphere_centers[row] = sphere.center
            sphere_radii[row] = sphere.radius
    return plane_normals, plane_points, sphere_centers, sphere_radii


def _child_seeds(seed: int) -> dict[str, int]:
    labels = ("scene_sampling", "lidar_noise", "ins_noise")
    spawned = np.random.SeedSequence(int(seed)).spawn(len(labels))
    return {
        label: int(sequence.generate_state(1, dtype=np.uint32)[0])
        for label, sequence in zip(labels, spawned, strict=True)
    }


def _sampling_counts(config: dict, scene: CalibrationScene, sampling_mode: str) -> tuple[int, ...]:
    sim = config["simulation"]
    if sampling_mode == "per_target":
        return tuple(
            [int(sim["points_per_plane"])] * scene.plane_count
            + [int(sim["points_per_sphere"])] * scene.sphere_count
        )
    if sampling_mode == "equal_total":
        sampling = config.get("geometry_sampling", {})
        return equal_total_point_counts(
            scene,
            int(sampling.get("total_points_per_frame", 480)),
            int(sampling.get("min_points_per_target", 8)),
        )
    raise ValueError(f"Unknown sampling mode: {sampling_mode}")


def run_simulation(
    config: dict,
    scene_name: str,
    trajectory_name: str,
    noise: NoiseConfig,
    seed: int,
    sampling_mode: str = "per_target",
    stream_seeds: dict[str, int] | None = None,
) -> SimulationResult:
    """Generate LiDAR points and matched noisy INS poses for one trial."""

    streams = dict(_child_seeds(seed))
    if stream_seeds:
        streams.update({key: int(value) for key, value in stream_seeds.items()})
    sampling_rng = np.random.default_rng(streams["scene_sampling"])
    lidar_rng = np.random.default_rng(streams["lidar_noise"])
    ins_rng = np.random.default_rng(streams["ins_noise"])
    sim = config["simulation"]
    true_ext = true_extrinsic_from_config(config)
    scene = create_scene(scene_name, config)
    points_per_target = _sampling_counts(config, scene, sampling_mode)

    scene_samples = sample_scene_points(
        scene,
        int(sim["points_per_plane"]),
        int(sim["points_per_sphere"]),
        sampling_rng,
        points_per_target=points_per_target,
    )

    duration_s = float(sim["duration_s"])
    lidar_hz = float(sim["lidar_hz"])
    ins_hz = float(sim["ins_hz"])
    frame_count = max(2, int(round(duration_s * lidar_hz)))
    lidar_times = np.arange(frame_count, dtype=float) / lidar_hz

    time_offset_s = noise.time_offset_ms * 1.0e-3
    margin = abs(time_offset_s) + 0.15
    truth_times = _make_time_grid(-margin, duration_s + margin, ins_hz)
    truth_samples = sample_trajectory(trajectory_name, truth_times)

    true_positions_lidar, true_rotations_lidar = interpolate_poses(truth_samples, lidar_times)
    ins_query_times = lidar_times + time_offset_s
    true_positions_ins, true_rotations_ins = interpolate_poses(truth_samples, ins_query_times)
    measured_positions, measured_rotations = add_ins_noise(
        true_positions_ins,
        true_rotations_ins,
        ins_query_times,
        noise,
        ins_rng,
    )

    repeated_points: list[np.ndarray] = []
    repeated_frame_indices: list[np.ndarray] = []
    repeated_target_type: list[np.ndarray] = []
    repeated_target_index: list[np.ndarray] = []
    repeated_source_points: list[np.ndarray] = []

    per_frame_count = len(scene_samples.points_world)
    for frame_index, (pos_wi, rot_wi) in enumerate(zip(true_positions_lidar, true_rotations_lidar, strict=True)):
        points_l = transform_world_to_lidar(scene_samples.points_world, true_ext, rot_wi, pos_wi)
        noisy_points_l = add_lidar_noise_spherical(points_l, noise, lidar_rng)
        repeated_points.append(noisy_points_l)
        repeated_frame_indices.append(np.full(per_frame_count, frame_index, dtype=np.int32))
        repeated_target_type.append(scene_samples.target_type)
        repeated_target_index.append(scene_samples.target_index)
        repeated_source_points.append(scene_samples.points_world)

    lidar_points = np.vstack(repeated_points)
    frame_indices = np.concatenate(repeated_frame_indices)
    target_type = np.concatenate(repeated_target_type)
    target_index = np.concatenate(repeated_target_index)
    source_points = np.vstack(repeated_source_points)
    plane_normals, plane_points, sphere_centers, sphere_radii = _target_arrays(scene, target_type, target_index)
    geometry = scene_metadata(scene)

    return SimulationResult(
        scene_name=scene_name,
        trajectory_name=trajectory_name,
        scene=scene,
        noise=noise,
        seed=seed,
        lidar_times_s=lidar_times,
        lidar_points_m=lidar_points,
        frame_indices=frame_indices,
        ins_positions_m=measured_positions,
        ins_rotation_matrices=measured_rotations.as_matrix(),
        target_type=target_type,
        target_index=target_index,
        plane_normals=plane_normals,
        plane_points=plane_points,
        sphere_centers=sphere_centers,
        sphere_radii=sphere_radii,
        source_points_world_m=source_points,
        sampling_mode=sampling_mode,
        points_per_frame=per_frame_count,
        plane_count=geometry["plane_count"],
        unique_plane_normal_count=geometry["unique_plane_normal_count"],
        sphere_count=geometry["sphere_count"],
        target_count=geometry["target_count"],
    )
