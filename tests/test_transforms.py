import numpy as np
from scipy.spatial.transform import Rotation

from lidar_ins_calib.config import load_config
from lidar_ins_calib.transforms import (
    assert_rotation_matrix,
    transform_lidar_to_world,
    transform_world_to_lidar,
    true_extrinsic_from_config,
)


def test_transform_round_trip():
    config = load_config("smoke")
    ext = true_extrinsic_from_config(config)
    rot_wi = Rotation.from_euler("xyz", [4.0, -2.0, 8.0], degrees=True)
    t_wi = np.array([1.2, -0.4, 1.7])
    points_l = np.array([[1.0, 0.2, 0.3], [2.0, -0.5, 0.8], [3.5, 0.9, -0.2]])

    points_w = transform_lidar_to_world(points_l, ext, rot_wi, t_wi)
    recovered = transform_world_to_lidar(points_w, ext, rot_wi, t_wi)

    assert np.allclose(recovered, points_l, atol=1.0e-12)


def test_rotation_matrix_is_proper():
    config = load_config("smoke")
    ext = true_extrinsic_from_config(config)
    matrix = ext.rotation.as_matrix()
    assert_rotation_matrix(matrix)
    assert np.isclose(np.linalg.det(matrix), 1.0, atol=1.0e-12)
