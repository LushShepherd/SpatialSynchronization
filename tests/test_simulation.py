import numpy as np

from lidar_ins_calib.config import load_config
from lidar_ins_calib.sensors import NoiseConfig
from lidar_ins_calib.simulation import run_simulation


def test_simulation_reproducible_with_fixed_seed():
    config = load_config("smoke")
    noise = NoiseConfig(lidar_range_std_mm=3.0, ins_attitude_std_deg=0.01, ins_position_std_mm=5.0)

    first = run_simulation(config, "multi_plane_spheres", "strong_6dof", noise, seed=123)
    second = run_simulation(config, "multi_plane_spheres", "strong_6dof", noise, seed=123)

    assert np.array_equal(first.lidar_points_m, second.lidar_points_m)
    assert np.array_equal(first.ins_positions_m, second.ins_positions_m)
    assert np.array_equal(first.ins_rotation_matrices, second.ins_rotation_matrices)
    assert first.lidar_points_m.shape[0] == len(first.frame_indices)


def test_simulation_has_expected_observation_count():
    config = load_config("smoke")
    noise = NoiseConfig()
    sim = run_simulation(config, "multi_plane_spheres", "strong_6dof", noise, seed=456)
    frames = int(round(config["simulation"]["duration_s"] * config["simulation"]["lidar_hz"]))
    per_frame = (
        len(sim.scene.planes) * config["simulation"]["points_per_plane"]
        + len(sim.scene.spheres) * config["simulation"]["points_per_sphere"]
    )
    assert sim.lidar_points_m.shape == (frames * per_frame, 3)
