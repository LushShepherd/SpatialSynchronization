from copy import deepcopy

import numpy as np

from spatial_sync.config import resolve_config
from spatial_sync.simulation import simulate_dataset


def test_simulation_reproducible_and_includes_misses():
    config = resolve_config("configs/profiles/smoke.yaml")
    first = simulate_dataset(config, 42, collect_records=True)
    second = simulate_dataset(config, 42, collect_records=True)

    assert first.natural_ray_count == first.scanner.ray_count * len(first.ins_positions_wi_m)
    assert first.natural_ray_count > first.natural_hit_count
    assert np.array_equal(first.lidar_points_m, second.lidar_points_m)
    assert first.rays["hit"].isin([True, False]).all()
    assert first.retained_point_count <= config["dataset"]["retained_points"]


def test_physical_angular_noise_changes_hit_pattern_before_ray_tracing():
    config = resolve_config("configs/model_test.yaml")
    config["targets"]["planes"][0]["width_m"] = 0.2
    config["targets"]["planes"][0]["height_m"] = 0.2
    clean = simulate_dataset(config, 7, collect_records=True)

    noisy_config = deepcopy(config)
    noisy_config["noise"]["lidar"]["horizontal_angle_std_deg"] = 20.0
    noisy_config["noise"]["lidar"]["vertical_angle_std_deg"] = 20.0
    noisy = simulate_dataset(noisy_config, 7, collect_records=True)

    assert clean.natural_hit_count > noisy.natural_hit_count
    assert not np.allclose(noisy.rays["nominal_horizontal_deg"], noisy.rays["noisy_horizontal_deg"])


def test_range_noise_constructs_points_along_noisy_beam_direction():
    config = resolve_config("configs/model_test.yaml")
    noisy_config = deepcopy(config)
    noisy_config["noise"]["lidar"]["range_std_mm"] = 10.0
    data = simulate_dataset(noisy_config, 8, collect_records=True)
    norms = np.linalg.norm(data.lidar_points_m, axis=1)

    assert len(norms) > 0
    assert not np.allclose(norms, data.hits.loc[data.hits["valid_range"], "true_distance_m"].to_numpy())
