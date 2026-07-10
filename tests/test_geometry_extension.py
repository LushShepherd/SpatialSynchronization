from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lidar_ins_calib.config import load_config
from lidar_ins_calib.experiments import TrialSpec, build_trial_specs, run_experiments, run_trial
from lidar_ins_calib import plotting
from lidar_ins_calib.plotting import (
    FIGURE_NAMES,
    _geometry_error_boxplot_data,
    _plot_geometry_rotation_error_boxplot,
    _plot_geometry_translation_error_boxplot,
    generate_all_plots,
)
from lidar_ins_calib.reporting import generate_report
from lidar_ins_calib.scene import (
    GEOMETRY_FAMILY_SCENES,
    PLANE_GEOMETRY_SCENES,
    SPHERE_GEOMETRY_SCENES,
    create_scene,
)
from lidar_ins_calib.sensors import NoiseConfig
from lidar_ins_calib.simulation import run_simulation


def test_new_scenes_create_with_expected_target_counts():
    config = load_config("smoke")
    expected = {
        "plane_1_front": (1, 0, 1),
        "plane_2_orthogonal": (2, 0, 2),
        "plane_3_orthogonal": (3, 0, 3),
        "plane_4_room": (4, 0, 3),
        "plane_5_room": (5, 0, 3),
        "plane_6_room": (6, 0, 3),
        "plane_8_diverse": (8, 0, 5),
        "sphere_1": (0, 1, 0),
        "sphere_2": (0, 2, 0),
        "sphere_3": (0, 3, 0),
        "sphere_4": (0, 4, 0),
        "sphere_6": (0, 6, 0),
        "sphere_8": (0, 8, 0),
        "plane_6_sphere_8": (6, 8, 3),
    }
    for scene_name, (plane_count, sphere_count, normal_count) in expected.items():
        scene = create_scene(scene_name, config)
        assert scene.plane_count == plane_count
        assert scene.sphere_count == sphere_count
        assert scene.target_count == plane_count + sphere_count
        assert scene.unique_plane_normal_count == normal_count


def test_plane_axes_are_orthonormal_and_spheres_are_valid():
    config = load_config("smoke")
    sim_cfg = config["simulation"]
    radius = sim_cfg["sphere_radius_m"]
    lower = np.array([radius, -0.5 * sim_cfg["scene_width_m"] + radius, radius])
    upper = np.array(
        [
            sim_cfg["scene_length_m"] - radius,
            0.5 * sim_cfg["scene_width_m"] - radius,
            sim_cfg["scene_height_m"] - radius,
        ]
    )

    for scene_name in PLANE_GEOMETRY_SCENES + GEOMETRY_FAMILY_SCENES:
        scene = create_scene(scene_name, config)
        for plane in scene.planes:
            assert np.isclose(np.linalg.norm(plane.normal), 1.0)
            assert np.isclose(np.linalg.norm(plane.u_axis), 1.0)
            assert np.isclose(np.linalg.norm(plane.v_axis), 1.0)
            assert abs(np.dot(plane.normal, plane.u_axis)) < 1.0e-10
            assert abs(np.dot(plane.normal, plane.v_axis)) < 1.0e-10
            assert abs(np.dot(plane.u_axis, plane.v_axis)) < 1.0e-10

    for scene_name in SPHERE_GEOMETRY_SCENES + ("plane_6_sphere_8",):
        scene = create_scene(scene_name, config)
        centers = np.asarray([sphere.center for sphere in scene.spheres])
        assert np.all(centers >= lower)
        assert np.all(centers <= upper)
        if len(centers) > 1:
            distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
            distances += np.eye(len(centers)) * 1.0e9
            assert np.min(distances) > 2.0 * radius


def test_sphere_prefixes_are_not_collinear_or_coplanar():
    config = load_config("smoke")
    sphere3 = create_scene("sphere_3", config)
    centers3 = np.asarray([sphere.center for sphere in sphere3.spheres])
    triangle_area2 = np.linalg.norm(np.cross(centers3[1] - centers3[0], centers3[2] - centers3[0]))
    assert triangle_area2 > 1.0e-6

    sphere4 = create_scene("sphere_4", config)
    centers4 = np.asarray([sphere.center for sphere in sphere4.spheres])
    volume6 = abs(np.linalg.det(np.vstack([centers4[1] - centers4[0], centers4[2] - centers4[0], centers4[3] - centers4[0]])))
    assert volume6 > 1.0e-6


def test_equal_total_sampling_and_default_sampling_modes():
    config = load_config("smoke")
    noise = NoiseConfig()
    scenes = ("plane_1_front", "plane_8_diverse", "sphere_8", "plane_6_sphere_8")
    for scene_name in scenes:
        sim = run_simulation(config, scene_name, "strong_6dof", noise, seed=1234, sampling_mode="equal_total")
        assert sim.points_per_frame == config["geometry_sampling"]["total_points_per_frame"]
        assert sim.sampling_mode == "equal_total"
        assert sim.lidar_points_m.shape[0] == len(sim.lidar_times_s) * sim.points_per_frame

    legacy = run_simulation(config, "multi_plane_spheres", "strong_6dof", noise, seed=1234)
    expected = (
        legacy.scene.plane_count * config["simulation"]["points_per_plane"]
        + legacy.scene.sphere_count * config["simulation"]["points_per_sphere"]
    )
    assert legacy.points_per_frame == expected
    assert legacy.sampling_mode == "per_target"


def test_geometry_trial_specs_are_paired_and_reproducible():
    config = load_config("smoke")
    first = build_trial_specs(config, ["plane_geometry"])
    second = build_trial_specs(config, ["plane_geometry"])
    assert first == second
    assert len(first) == len(PLANE_GEOMETRY_SCENES) * config["run"]["repeats"]

    for trial in range(config["run"]["repeats"]):
        trial_specs = [spec for spec in first if spec.trial == trial]
        assert len({spec.pair_id for spec in trial_specs}) == 1
        assert len({spec.base_trial_seed for spec in trial_specs}) == 1
        assert {spec.scene_name for spec in trial_specs} == set(PLANE_GEOMETRY_SCENES)
        assert {spec.sampling_mode for spec in trial_specs} == {"equal_total"}


def test_single_sphere_degeneracy_is_recorded_reproducibly():
    config = load_config("smoke")
    spec = TrialSpec(
        experiment="sphere_geometry",
        variable="scene",
        level="sphere_1",
        trial=0,
        seed=98765,
        scene_name="sphere_1",
        trajectory_name="strong_6dof",
        noise=NoiseConfig(lidar_range_std_mm=3.0, ins_attitude_std_deg=0.01, ins_position_std_mm=10.0),
        pair_id="sphere_geometry_0000",
        base_trial_seed=98765,
        sampling_mode="equal_total",
    )
    first = run_trial(config, spec)
    second = run_trial(config, spec)
    assert first["scene"] == "sphere_1"
    assert first["points_per_frame"] == config["geometry_sampling"]["total_points_per_frame"]
    assert first["optimizer_success"]
    for key in ["rotation_error_deg", "translation_error_mm", "condition_number", "min_singular_value"]:
        assert np.isclose(first[key], second[key])

    static_spec = TrialSpec(
        experiment="sphere_geometry",
        variable="scene",
        level="sphere_1",
        trial=0,
        seed=98765,
        scene_name="sphere_1",
        trajectory_name="static",
        noise=NoiseConfig(lidar_range_std_mm=3.0, ins_attitude_std_deg=0.01, ins_position_std_mm=10.0),
        pair_id="sphere_geometry_0000",
        base_trial_seed=98765,
        sampling_mode="equal_total",
    )
    static_row = run_trial(config, static_spec)
    assert static_row["degenerate"]
    assert not static_row["success"]
    assert "observability=" in static_row["message"]


def test_single_geometry_experiment_generates_all_figures_and_report(tmp_path: Path):
    config = load_config("smoke")
    run_dir = tmp_path / "plane_only"
    run_experiments(config, run_dir, ["plane_geometry"])
    figures = generate_all_plots(run_dir / "data" / "trials.csv")
    report = generate_report(run_dir / "data")

    assert {path.name for path in figures} == set(FIGURE_NAMES)
    for path in figures:
        assert path.exists()
        assert path.stat().st_size > 0
    text = report.read_text(encoding="utf-8")
    assert "标定场几何结构扩展实验" in text
    assert "固定每帧总观测点数" in text


def test_geometry_boxplot_data_uses_config_order_and_all_finite_trials():
    config = load_config("smoke")
    levels = tuple(config["experiments"]["geometry_family"]["levels"])
    trials = pd.DataFrame(
        [
            {"experiment": "geometry_family", "level": "sphere_4", "success": True, "degenerate": False, "rotation_error_deg": 4.0, "translation_error_mm": 40.0},
            {"experiment": "geometry_family", "level": "plane_3_orthogonal", "success": False, "degenerate": True, "rotation_error_deg": 1.0, "translation_error_mm": 10.0},
            {"experiment": "geometry_family", "level": "plane_3_orthogonal", "success": True, "degenerate": False, "rotation_error_deg": 2.0, "translation_error_mm": 20.0},
            {"experiment": "geometry_family", "level": "plane_6_room", "success": False, "degenerate": True, "rotation_error_deg": np.inf, "translation_error_mm": np.nan},
            {"experiment": "geometry_family", "level": "plane_6_room", "success": False, "degenerate": True, "rotation_error_deg": 3.0, "translation_error_mm": 30.0},
            {"experiment": "plane_geometry", "level": "plane_3_orthogonal", "success": True, "degenerate": False, "rotation_error_deg": 99.0, "translation_error_mm": 99.0},
        ]
    )

    plotted_levels, labels, values = _geometry_error_boxplot_data(trials, "rotation_error_deg", levels)

    assert plotted_levels == ["plane_3_orthogonal", "plane_6_room", "sphere_4"]
    assert labels == ["三正交平面", "六平面", "四球靶"]
    assert [list(value) for value in values] == [[1.0, 2.0], [3.0], [4.0]]


def test_geometry_boxplot_images_are_square_and_have_no_legend(tmp_path: Path, monkeypatch):
    config = load_config("smoke")
    levels = tuple(config["experiments"]["geometry_family"]["levels"])
    rows = []
    for index, level in enumerate(levels):
        rows.append(
            {
                "experiment": "geometry_family",
                "level": level,
                "success": index % 2 == 0,
                "degenerate": index % 3 == 0,
                "rotation_error_deg": 0.01 * (index + 1),
                "translation_error_mm": 1.5 * (index + 1),
            }
        )
        rows.append(
            {
                "experiment": "geometry_family",
                "level": level,
                "success": False,
                "degenerate": True,
                "rotation_error_deg": 0.02 * (index + 1),
                "translation_error_mm": 2.0 * (index + 1),
            }
        )
    trials = pd.DataFrame(rows)
    rotation_path = tmp_path / "17_geometry_rotation_error_boxplot.png"
    translation_path = tmp_path / "18_geometry_translation_error_boxplot.png"

    def fail_placeholder(*_args, **_kwargs):
        raise AssertionError("placeholder should not be used when geometry_family data exists")

    monkeypatch.setattr(plotting, "_placeholder", fail_placeholder)
    monkeypatch.setattr(plt, "close", lambda *_args, **_kwargs: None)

    _plot_geometry_rotation_error_boxplot(trials, rotation_path, levels)
    fig = plt.gcf()
    assert all(ax.get_legend() is None for ax in fig.axes)
    plt.close(fig)

    _plot_geometry_translation_error_boxplot(trials, translation_path, levels)
    fig = plt.gcf()
    assert all(ax.get_legend() is None for ax in fig.axes)
    plt.close(fig)

    for path in [rotation_path, translation_path]:
        image = mpimg.imread(path)
        assert image.shape[0] == image.shape[1]
        assert path.stat().st_size > 0


def test_geometry_boxplot_missing_family_data_generates_square_placeholder(tmp_path: Path):
    trials = pd.DataFrame(
        [
            {
                "experiment": "plane_geometry",
                "level": "plane_3_orthogonal",
                "success": True,
                "degenerate": False,
                "rotation_error_deg": 1.0,
                "translation_error_mm": 10.0,
            }
        ]
    )
    output = tmp_path / "missing_geometry_family.png"
    _plot_geometry_rotation_error_boxplot(trials, output, ("plane_3_orthogonal",))

    image = mpimg.imread(output)
    assert image.shape[0] == image.shape[1]


def test_report_references_geometry_error_boxplots(tmp_path: Path):
    config = load_config("smoke")
    run_dir = tmp_path / "geometry_family"
    run_experiments(config, run_dir, ["geometry_family"])
    generate_all_plots(run_dir / "data" / "trials.csv")
    report = generate_report(run_dir / "data")

    text = report.read_text(encoding="utf-8")
    assert "17_geometry_rotation_error_boxplot.png" in text
    assert "18_geometry_translation_error_boxplot.png" in text
    assert "逐次 Monte Carlo 试验数据" in text
