"""Static ray-traced LiDAR-INS calibration dataset generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from spatial_sync.ins import InsAverage, InsNoise, average_scan_ins
from spatial_sync.poses import StaticPose, load_static_poses
from spatial_sync.scanner import RasterScanner
from spatial_sync.targets import Intersection, Scene
from spatial_sync.transforms import Extrinsic, lidar_direction_world, lidar_origin_world


Array = np.ndarray


@dataclass(frozen=True)
class Dataset:
    """Calibration observations retained from one simulated static dataset."""

    scene: Scene
    scanner: RasterScanner
    true_extrinsic: Extrinsic
    seed: int
    lidar_points_m: Array
    scan_indices: Array
    pose_indices: Array
    target_type: Array
    target_id: Array
    target_index: Array
    plane_normals_w: Array
    plane_points_w: Array
    sphere_centers_w: Array
    sphere_radii_m: Array
    ins_positions_wi_m: Array
    ins_rotations_wi: Array
    rays: pd.DataFrame
    hits: pd.DataFrame
    natural_ray_count: int
    natural_hit_count: int
    retained_point_count: int
    invalid_range_count: int
    occluded_intersection_count: int
    empirical_avg_position_std_m: float
    empirical_avg_attitude_std_deg: float

    @property
    def hit_rate(self) -> float:
        if self.natural_ray_count == 0:
            return 0.0
        return float(self.natural_hit_count / self.natural_ray_count)

    @property
    def target_coverage(self) -> float:
        if self.scene.target_count == 0 or len(self.target_id) == 0:
            return 0.0
        return float(len(set(self.target_id.tolist())) / self.scene.target_count)


def simulate_dataset(config: dict, seed: int, collect_records: bool = False) -> Dataset:
    """Generate one static multi-pose calibration dataset by physical ray tracing."""

    streams = _streams(seed)
    scanner = RasterScanner.from_config(config)
    scene = Scene.from_config(config)
    poses = load_static_poses(config)
    extrinsic = Extrinsic.from_config(config)
    lidar_noise = config["noise"]["lidar"]
    range_std_m = float(lidar_noise.get("range_std_mm", 0.0)) * 1.0e-3
    h_noise = float(np.deg2rad(lidar_noise.get("horizontal_angle_std_deg", 0.0)))
    v_noise = float(np.deg2rad(lidar_noise.get("vertical_angle_std_deg", 0.0)))
    ins_noise = InsNoise.from_config(config)
    scanner_rng = np.random.default_rng(streams["scanner"])
    range_rng = np.random.default_rng(streams["range"])
    ins_rng = np.random.default_rng(streams["ins"])
    subsample_rng = np.random.default_rng(streams["subsample"])

    point_rows: list[Array] = []
    scan_indices: list[int] = []
    pose_indices: list[int] = []
    target_types: list[int] = []
    target_ids: list[str] = []
    target_indices: list[int] = []
    plane_normals: list[Array] = []
    plane_points: list[Array] = []
    sphere_centers: list[Array] = []
    sphere_radii: list[float] = []
    ray_records: list[dict] = []
    hit_records: list[dict] = []
    ins_positions: list[Array] = []
    ins_rotations: list[Array] = []
    ins_averages: list[InsAverage] = []
    natural_ray_count = 0
    invalid_range_count = 0
    occluded_count = 0

    scan_index = 0
    scan_start = 0.0
    for pose in poses:
        for _ in range(pose.scans):
            raster = scanner.generate_scan(scan_index, pose.pose_index, scan_start, scanner_rng, h_noise, v_noise)
            origin_w = lidar_origin_world(extrinsic, pose.rotation_wi, pose.position_wi_m)
            directions_w = lidar_direction_world(raster.directions_l, extrinsic, pose.rotation_wi)
            ins_avg = average_scan_ins(pose.position_wi_m, pose.rotation_wi, scanner.scan_duration_s, ins_noise, ins_rng)
            ins_averages.append(ins_avg)
            ins_positions.append(ins_avg.average_position_m)
            ins_rotations.append(ins_avg.average_rotation.as_matrix())
            for row in range(scanner.ray_count):
                natural_ray_count += 1
                trace = scene.trace_ray(origin_w, directions_w[row])
                hit = trace.hit
                occluded_count += len(trace.occluded)
                noisy_range = np.nan
                measured_l = None
                valid_range = False
                if hit is not None:
                    noisy_range = hit.distance_m + (range_rng.normal(0.0, range_std_m) if range_std_m > 0.0 else 0.0)
                    valid_range = bool(noisy_range > 0.0)
                    if valid_range:
                        measured_l = noisy_range * raster.directions_l[row]
                        _append_observation(
                            measured_l,
                            hit,
                            scan_index,
                            pose.pose_index,
                            scene,
                            point_rows,
                            scan_indices,
                            pose_indices,
                            target_types,
                            target_ids,
                            target_indices,
                            plane_normals,
                            plane_points,
                            sphere_centers,
                            sphere_radii,
                        )
                    else:
                        invalid_range_count += 1
                if collect_records:
                    ray_records.append(
                        _ray_record(
                            raster,
                            row,
                            hit,
                            trace.occluded,
                            noisy_range,
                            valid_range,
                        )
                    )
                    if hit is not None:
                        hit_records.append(
                            _hit_record(raster, row, hit, noisy_range, valid_range, retained=False)
                        )
            scan_index += 1
            scan_start += scanner.scan_duration_s

    if point_rows:
        points = np.vstack(point_rows)
        retained = _retained_indices(len(points), config, subsample_rng)
    else:
        points = np.empty((0, 3), dtype=float)
        retained = np.empty(0, dtype=np.int64)

    if collect_records and len(hit_records) and len(retained):
        retained_set = set(int(i) for i in retained.tolist())
        valid_hit_counter = 0
        for record in hit_records:
            if record["valid_range"]:
                record["retained"] = valid_hit_counter in retained_set
                valid_hit_counter += 1

    avg_pos_std = 0.0
    avg_att_std = 0.0
    if ins_averages:
        avg_pos_std = float(np.mean([item.empirical_position_std_m for item in ins_averages]))
        avg_att_std = float(np.mean([item.empirical_attitude_std_deg for item in ins_averages]))

    return Dataset(
        scene=scene,
        scanner=scanner,
        true_extrinsic=extrinsic,
        seed=int(seed),
        lidar_points_m=points[retained],
        scan_indices=np.asarray(scan_indices, dtype=np.int32)[retained],
        pose_indices=np.asarray(pose_indices, dtype=np.int32)[retained],
        target_type=np.asarray(target_types, dtype=np.int8)[retained],
        target_id=np.asarray(target_ids, dtype=object)[retained],
        target_index=np.asarray(target_indices, dtype=np.int32)[retained],
        plane_normals_w=np.asarray(plane_normals, dtype=float)[retained],
        plane_points_w=np.asarray(plane_points, dtype=float)[retained],
        sphere_centers_w=np.asarray(sphere_centers, dtype=float)[retained],
        sphere_radii_m=np.asarray(sphere_radii, dtype=float)[retained],
        ins_positions_wi_m=np.asarray(ins_positions, dtype=float),
        ins_rotations_wi=np.asarray(ins_rotations, dtype=float),
        rays=pd.DataFrame(ray_records),
        hits=pd.DataFrame(hit_records),
        natural_ray_count=int(natural_ray_count),
        natural_hit_count=int(len(point_rows)),
        retained_point_count=int(len(retained)),
        invalid_range_count=int(invalid_range_count),
        occluded_intersection_count=int(occluded_count),
        empirical_avg_position_std_m=avg_pos_std,
        empirical_avg_attitude_std_deg=avg_att_std,
    )


def _append_observation(
    measured_l: Array,
    hit: Intersection,
    scan_index: int,
    pose_index: int,
    scene: Scene,
    point_rows: list[Array],
    scan_indices: list[int],
    pose_indices: list[int],
    target_types: list[int],
    target_ids: list[str],
    target_indices: list[int],
    plane_normals: list[Array],
    plane_points: list[Array],
    sphere_centers: list[Array],
    sphere_radii: list[float],
) -> None:
    point_rows.append(np.asarray(measured_l, dtype=float))
    scan_indices.append(scan_index)
    pose_indices.append(pose_index)
    target_ids.append(hit.target_id)
    target_indices.append(hit.target_index)
    if hit.target_type == "plane":
        plane = scene.planes[hit.target_index]
        target_types.append(0)
        plane_normals.append(plane.normal_w)
        plane_points.append(plane.center_w)
        sphere_centers.append(np.zeros(3))
        sphere_radii.append(0.0)
    else:
        sphere = scene.spheres[hit.target_index - scene.plane_count]
        target_types.append(1)
        plane_normals.append(np.zeros(3))
        plane_points.append(np.zeros(3))
        sphere_centers.append(sphere.center_w)
        sphere_radii.append(sphere.radius_m)


def _ray_record(
    raster,
    row: int,
    hit: Intersection | None,
    occluded: tuple[Intersection, ...],
    noisy_range: float,
    valid_range: bool,
) -> dict:
    return {
        "scan_index": raster.scan_index,
        "pose_index": raster.pose_index,
        "ray_index": int(raster.ray_index[row]),
        "line_index": int(raster.line_index[row]),
        "sample_index": int(raster.sample_index[row]),
        "timestamp_s": float(raster.timestamps_s[row]),
        "nominal_horizontal_deg": float(np.degrees(raster.nominal_horizontal_rad[row])),
        "nominal_vertical_deg": float(np.degrees(raster.nominal_vertical_rad[row])),
        "noisy_horizontal_deg": float(np.degrees(raster.noisy_horizontal_rad[row])),
        "noisy_vertical_deg": float(np.degrees(raster.noisy_vertical_rad[row])),
        "hit": hit is not None,
        "target_type": "" if hit is None else hit.target_type,
        "target_id": "" if hit is None else hit.target_id,
        "true_distance_m": np.nan if hit is None else float(hit.distance_m),
        "noisy_range_m": noisy_range,
        "valid_range": bool(valid_range),
        "occluded_target_ids": ";".join(item.target_id for item in occluded),
        "occluded_count": int(len(occluded)),
    }


def _hit_record(raster, row: int, hit: Intersection, noisy_range: float, valid_range: bool, retained: bool) -> dict:
    return {
        "scan_index": raster.scan_index,
        "pose_index": raster.pose_index,
        "ray_index": int(raster.ray_index[row]),
        "target_type": hit.target_type,
        "target_id": hit.target_id,
        "true_x_m": float(hit.point_w[0]),
        "true_y_m": float(hit.point_w[1]),
        "true_z_m": float(hit.point_w[2]),
        "true_distance_m": float(hit.distance_m),
        "noisy_range_m": noisy_range,
        "valid_range": bool(valid_range),
        "retained": bool(retained),
        "local_u_m": np.nan if hit.local_uv is None else float(hit.local_uv[0]),
        "local_v_m": np.nan if hit.local_uv is None else float(hit.local_uv[1]),
    }


def _retained_indices(count: int, config: dict, rng: np.random.Generator) -> Array:
    retain = int(config["dataset"].get("retained_points", 0))
    if retain <= 0 or count <= retain:
        return np.arange(count, dtype=np.int64)
    return np.sort(rng.choice(count, size=retain, replace=False).astype(np.int64))


def _streams(seed: int) -> dict[str, int]:
    labels = ["scanner", "range", "ins", "subsample"]
    seqs = np.random.SeedSequence(int(seed)).spawn(len(labels))
    return {label: int(seq.generate_state(1, dtype=np.uint32)[0]) for label, seq in zip(labels, seqs, strict=True)}
