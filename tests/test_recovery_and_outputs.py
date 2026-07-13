import pandas as pd

from spatial_sync.experiments import _run_config_rows
from spatial_sync.config import resolve_config
from spatial_sync.experiments import run_experiment_config
from spatial_sync.metrics import summarize_trials
from spatial_sync.targets import Scene


def test_zero_noise_ideal_recovery_succeeds():
    config = resolve_config("configs/experiments/ideal_recovery.yaml")
    output = run_experiment_config(config)
    trials = pd.read_csv(output / "trials.csv")

    assert len(trials) == 1
    assert bool(trials.loc[0, "optimizer_success"])
    assert not bool(trials.loc[0, "degenerate"])
    assert trials.loc[0, "rotation_error_deg"] < 1.0e-6
    assert trials.loc[0, "translation_error_mm"] < 1.0e-5


def test_degenerate_single_plane_is_flagged():
    config = resolve_config("configs/experiments/ideal_recovery.yaml")
    config["targets"]["planes"] = config["targets"]["planes"][:1]
    output = run_experiment_config(config)
    trials = pd.read_csv(output / "trials.csv")

    assert bool(trials.loc[0, "degenerate"])
    assert not bool(trials.loc[0, "success"])


def test_summary_contains_failure_counts_and_percentiles():
    rows = pd.DataFrame(
        [
            {"experiment": "x", "factor": "f", "level": 0, "success": True, "optimizer_success": True, "degenerate": False, "rotation_error_deg": 1.0, "translation_error_mm": 2.0, "roll_error_deg": 1.0, "pitch_error_deg": 0.0, "yaw_error_deg": 0.0, "tx_error_mm": 1.0, "ty_error_mm": 0.0, "tz_error_mm": 0.0, "residual_rmse_mm": 0.1, "natural_hit_count": 10, "retained_point_count": 10, "target_coverage": 1.0, "scaled_condition_number": 5.0, "scaled_min_singular_value": 0.2},
            {"experiment": "x", "factor": "f", "level": 0, "success": False, "optimizer_success": False, "degenerate": True, "rotation_error_deg": 3.0, "translation_error_mm": 4.0, "roll_error_deg": 3.0, "pitch_error_deg": 0.0, "yaw_error_deg": 0.0, "tx_error_mm": 2.0, "ty_error_mm": 0.0, "tz_error_mm": 0.0, "residual_rmse_mm": 0.2, "natural_hit_count": 8, "retained_point_count": 8, "target_coverage": 0.5, "scaled_condition_number": 9.0, "scaled_min_singular_value": 0.1},
        ]
    )
    summary = summarize_trials(rows)
    assert summary.loc[0, "failed_trial_count"] == 1
    assert summary.loc[0, "rotation_error_deg_p97_5"] > summary.loc[0, "rotation_error_deg_p2_5"]


def test_sphere_radius_level_updates_all_configured_spheres():
    config = resolve_config("configs/experiments/sphere_radius.yaml")
    config["run"]["trials_per_level"] = 1
    config["experiment"]["levels"] = [0.05]
    rows, _dataset = _run_config_rows(config)
    scene_config = config.copy()
    scene_config["targets"] = dict(config["targets"])
    scene_config["targets"]["sphere_radius_m"] = 0.05
    scene = Scene.from_config(scene_config)
    assert rows[0]["level"] == 0.05
    assert scene.sphere_count > 0
    assert {sphere.radius_m for sphere in scene.spheres} == {0.05}


def test_final_suite_run_settings_override_experiment_profiles():
    suite = resolve_config("configs/suites/final.yaml")
    assert suite["run"]["trials_per_level"] == 100
    assert "../experiments/sphere_radius.yaml" in suite["suite"]["experiments"]
