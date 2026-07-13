import numpy as np
from scipy.spatial.transform import Rotation

from spatial_sync.ins import InsNoise, average_scan_ins, raw_sample_count, rotation_mean


def test_raw_sample_count_uses_scan_duration_and_200_hz():
    assert raw_sample_count(200.0, 0.2) == 40
    assert raw_sample_count(200.0, 0.0) == 1


def test_attitude_mean_handles_identical_symmetric_and_sign_flipped_samples():
    base = Rotation.from_euler("xyz", [1.0, 2.0, 3.0], degrees=True)
    identical = Rotation.from_quat(np.repeat(base.as_quat()[None, :], 5, axis=0))
    assert np.allclose(rotation_mean(identical).as_matrix(), base.as_matrix(), atol=1.0e-12)

    eps = Rotation.from_rotvec([[0.001, 0, 0], [-0.001, 0, 0], [0, 0.001, 0], [0, -0.001, 0]])
    symmetric = base * eps
    assert np.allclose(rotation_mean(symmetric).as_matrix(), base.as_matrix(), atol=2.0e-6)

    quats = identical.as_quat()
    quats[1::2] *= -1.0
    assert np.allclose(rotation_mean(Rotation.from_quat(quats)).as_matrix(), base.as_matrix(), atol=1.0e-12)


def test_zero_noise_ins_average_returns_true_pose():
    rot = Rotation.from_euler("xyz", [2.0, -1.0, 5.0], degrees=True)
    noise = InsNoise(sample_hz=200.0, position_std_m=np.zeros(3), attitude_std_rad=np.zeros(3))
    avg = average_scan_ins(np.array([1.0, 2.0, 3.0]), rot, 0.2, noise, np.random.default_rng(5))
    assert np.allclose(avg.average_position_m, [1.0, 2.0, 3.0])
    assert np.allclose(avg.average_rotation.as_matrix(), rot.as_matrix(), atol=1.0e-12)
