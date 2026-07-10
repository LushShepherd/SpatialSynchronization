from lidar_ins_calib.config import load_config
from lidar_ins_calib.experiments import TrialSpec, run_trial
from lidar_ins_calib.sensors import NoiseConfig


def test_noiseless_ideal_calibration_recovers_truth():
    config = load_config("smoke")
    row = run_trial(
        config,
        TrialSpec(
            experiment="ideal",
            variable="ideal",
            level=0,
            trial=0,
            seed=20260707,
            scene_name="multi_plane_spheres",
            trajectory_name="strong_6dof",
            noise=NoiseConfig(),
        ),
    )

    assert row["optimizer_success"]
    assert not row["degenerate"]
    assert row["rotation_error_deg"] < 1.0e-6
    assert row["translation_error_mm"] < 1.0e-5
