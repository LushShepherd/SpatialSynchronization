import numpy as np

from spatial_sync.config import resolve_config
from spatial_sync.scanner import RasterScanner
from spatial_sync.targets import FinitePlane, Scene, Sphere


def test_plane_intersection_rejects_outside_finite_bounds():
    plane = FinitePlane.from_mapping(
        {"id": "p", "center_m": [5, 0, 0], "normal": [-1, 0, 0], "u_axis": [0, 1, 0], "width_m": 2, "height_m": 2}
    )
    hit = plane.intersect(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0)
    miss = plane.intersect(np.zeros(3), np.array([1.0, 1.0, 0.0]) / np.sqrt(2), 0)
    assert hit is not None
    assert np.isclose(hit.distance_m, 5.0)
    assert miss is None


def test_sphere_intersection_uses_nearest_positive_root():
    sphere = Sphere.from_mapping({"id": "s", "center_m": [5, 0, 0], "radius_m": 1.0})
    hit = sphere.intersect(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0)
    assert hit is not None
    assert np.isclose(hit.distance_m, 4.0)


def test_scene_records_occluded_farther_intersection():
    scene = Scene(
        "occlusion",
        (),
        (
            Sphere.from_mapping({"id": "near", "center_m": [4, 0, 0], "radius_m": 0.5}),
            Sphere.from_mapping({"id": "far", "center_m": [6, 0, 0], "radius_m": 0.5}),
        ),
    )
    trace = scene.trace_ray(np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert trace.hit is not None
    assert trace.hit.target_id == "near"
    assert [item.target_id for item in trace.occluded] == ["far"]


def test_raster_angles_stay_in_fov_and_preserve_indices():
    config = resolve_config("configs/profiles/smoke.yaml")
    scanner = RasterScanner.from_config(config)
    raster = scanner.generate_scan(3, 2, 1.5, np.random.default_rng(4), 0.0, 0.0)

    assert len(raster.ray_index) == scanner.horizontal_sample_count * scanner.vertical_line_count
    assert raster.scan_index == 3
    assert raster.pose_index == 2
    assert np.all(raster.nominal_horizontal_rad >= np.deg2rad(scanner.horizontal_fov_deg[0]) - 1.0e-12)
    assert np.all(raster.nominal_horizontal_rad <= np.deg2rad(scanner.horizontal_fov_deg[1]) + 1.0e-12)
    assert np.all(raster.timestamps_s >= 1.5)
