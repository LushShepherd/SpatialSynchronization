"""Deterministic physical-model verification checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from spatial_sync.config import create_run_directory, provenance, write_json, write_yaml
from spatial_sync.ins import average_scan_ins, rotation_mean
from spatial_sync.scanner import RasterScanner
from spatial_sync.simulation import simulate_dataset
from spatial_sync.targets import FinitePlane, Scene, Sphere
from spatial_sync.transforms import Extrinsic, transform_lidar_to_world, transform_world_to_lidar


def run_model_checks(config: dict) -> dict:
    """Run analytic checks for transforms, raster, ray tracing, and INS averaging."""

    checks = {
        "transform_round_trip": _check_transform_round_trip(),
        "plane_intersection": _check_plane_intersection(),
        "sphere_intersection": _check_sphere_intersection(),
        "occlusion": _check_occlusion(),
        "raster_generation": _check_raster_generation(config),
        "ins_averaging": _check_ins_averaging(),
        "deterministic_dataset": _check_deterministic_dataset(config),
    }
    if not all(checks.values()):
        failed = [key for key, value in checks.items() if not value]
        raise AssertionError(f"Model verification failed: {failed}")
    return checks


def write_model_check_outputs(config: dict) -> Path:
    checks = run_model_checks(config)
    run_dir = create_run_directory(config, "model_test")
    write_yaml(run_dir / "resolved_config.yaml", config)
    write_json(run_dir / "provenance.json", provenance(config))
    write_json(run_dir / "model_checks.json", checks)
    return run_dir


def _check_transform_round_trip() -> bool:
    ext = Extrinsic(Rotation.from_euler("xyz", [1.0, -2.0, 3.0], degrees=True), np.array([0.2, -0.1, 0.3]))
    rot_wi = Rotation.from_euler("xyz", [4.0, 2.0, -5.0], degrees=True)
    pos = np.array([1.0, 2.0, 0.5])
    points_l = np.array([[1.0, 0.2, -0.1], [2.0, -0.4, 0.5]])
    points_w = transform_lidar_to_world(points_l, ext, rot_wi, pos)
    return bool(np.allclose(transform_world_to_lidar(points_w, ext, rot_wi, pos), points_l, atol=1.0e-12))


def _check_plane_intersection() -> bool:
    plane = FinitePlane.from_mapping(
        {"id": "front", "center_m": [5, 0, 0], "normal": [-1, 0, 0], "u_axis": [0, 1, 0], "width_m": 2, "height_m": 2}
    )
    hit = plane.intersect(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0)
    miss = plane.intersect(np.zeros(3), np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0), 0)
    return bool(hit is not None and np.isclose(hit.distance_m, 5.0) and miss is None)


def _check_sphere_intersection() -> bool:
    sphere = Sphere.from_mapping({"id": "s", "center_m": [5, 0, 0], "radius_m": 1.0})
    hit = sphere.intersect(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0)
    return bool(hit is not None and np.isclose(hit.distance_m, 4.0))


def _check_occlusion() -> bool:
    near = Sphere.from_mapping({"id": "near", "center_m": [4, 0, 0], "radius_m": 0.5})
    far = Sphere.from_mapping({"id": "far", "center_m": [6, 0, 0], "radius_m": 0.5})
    scene = Scene("occlusion", (), (near, far))
    trace = scene.trace_ray(np.zeros(3), np.array([1.0, 0.0, 0.0]))
    return bool(trace.hit is not None and trace.hit.target_id == "near" and len(trace.occluded) == 1)


def _check_raster_generation(config: dict) -> bool:
    scanner = RasterScanner.from_config(config)
    raster = scanner.generate_scan(0, 0, 0.0, np.random.default_rng(1), 0.0, 0.0)
    inside_h = np.all(raster.nominal_horizontal_rad >= np.deg2rad(scanner.horizontal_fov_deg[0]) - 1.0e-12)
    inside_h = inside_h and np.all(raster.nominal_horizontal_rad <= np.deg2rad(scanner.horizontal_fov_deg[1]) + 1.0e-12)
    inside_v = np.all(raster.nominal_vertical_rad >= np.deg2rad(scanner.vertical_fov_deg[0]) - 1.0e-12)
    inside_v = inside_v and np.all(raster.nominal_vertical_rad <= np.deg2rad(scanner.vertical_fov_deg[1]) + 1.0e-12)
    return bool(len(raster.ray_index) == scanner.ray_count and inside_h and inside_v)


def _check_ins_averaging() -> bool:
    rot = Rotation.from_euler("xyz", [1.0, 2.0, 3.0], degrees=True)
    repeated = Rotation.from_quat(np.repeat(rot.as_quat()[None, :], 4, axis=0))
    same = rotation_mean(repeated)
    flipped_quats = repeated.as_quat()
    flipped_quats[1::2] *= -1.0
    sign_mean = rotation_mean(Rotation.from_quat(flipped_quats))
    avg = average_scan_ins(np.zeros(3), rot, 0.2, _ZeroInsNoise(), np.random.default_rng(2))
    return bool(
        np.allclose(same.as_matrix(), rot.as_matrix(), atol=1.0e-12)
        and np.allclose(sign_mean.as_matrix(), rot.as_matrix(), atol=1.0e-12)
        and np.allclose(avg.average_rotation.as_matrix(), rot.as_matrix(), atol=1.0e-12)
    )


def _check_deterministic_dataset(config: dict) -> bool:
    first = simulate_dataset(config, 123, collect_records=True)
    second = simulate_dataset(config, 123, collect_records=True)
    return bool(
        first.natural_ray_count == second.natural_ray_count
        and first.natural_hit_count == second.natural_hit_count
        and np.array_equal(first.lidar_points_m, second.lidar_points_m)
    )


class _ZeroInsNoise:
    sample_hz = 200.0
    position_std_m = np.zeros(3)
    attitude_std_rad = np.zeros(3)
