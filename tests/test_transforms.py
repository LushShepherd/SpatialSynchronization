import numpy as np
from scipy.spatial.transform import Rotation

from spatial_sync.config import resolve_config
from spatial_sync.transforms import (
    Extrinsic,
    assert_rotation_matrix,
    convention_summary,
    transform_lidar_to_world,
    transform_world_to_lidar,
)


def test_transform_round_trip_and_formula():
    config = resolve_config("configs/profiles/smoke.yaml")
    ext = Extrinsic.from_config(config)
    rot_wi = Rotation.from_euler("xyz", [4.0, -2.0, 8.0], degrees=True)
    t_wi = np.array([1.2, -0.4, 1.7])
    points_l = np.array([[1.0, 0.2, 0.3], [2.0, -0.5, 0.8], [3.5, 0.9, -0.2]])

    points_w = transform_lidar_to_world(points_l, ext, rot_wi, t_wi)
    manual = rot_wi.apply(ext.rotation.apply(points_l) + ext.translation_m) + t_wi

    assert np.allclose(points_w, manual)
    assert np.allclose(transform_world_to_lidar(points_w, ext, rot_wi, t_wi), points_l, atol=1.0e-12)


def test_rotation_matrix_and_convention_summary():
    config = resolve_config("configs/profiles/smoke.yaml")
    ext = Extrinsic.from_config(config)
    assert_rotation_matrix(ext.rotation.as_matrix())
    summary = convention_summary()
    assert "p_W = R_WI" in summary["transform_formula"]
    assert summary["euler_order"] == "xyz"
