"""PNG figure generation from experiment CSV data."""

from __future__ import annotations

import json
import logging
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import yaml
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.transform import Rotation

from lidar_ins_calib.residuals import transform_observations_world
from lidar_ins_calib.scene import (
    GEOMETRY_FAMILY_SCENES,
    PLANE_GEOMETRY_SCENES,
    SPHERE_GEOMETRY_SCENES,
    create_scene,
    sample_scene_points,
)
from lidar_ins_calib.sensors import NoiseConfig
from lidar_ins_calib.simulation import run_simulation
from lidar_ins_calib.trajectory import sample_trajectory


LOGGER = logging.getLogger(__name__)

FIGURE_NAMES = [
    "01_scene_and_trajectory.png",
    "02_ideal_convergence.png",
    "03_lidar_range_noise.png",
    "04_ins_attitude_noise.png",
    "05_ins_position_noise.png",
    "06_motion_excitation_comparison.png",
    "07_observability_comparison.png",
    "08_time_offset_coupling.png",
    "09_parameter_correlation.png",
    "10_pointcloud_before_after.png",
    "11_plane_geometry_accuracy.png",
    "12_sphere_geometry_accuracy.png",
    "13_geometry_observability.png",
    "14_geometry_family_comparison.png",
    "15_geometry_scene_layouts.png",
    "16_geometry_component_errors.png",
    "17_geometry_rotation_error_boxplot.png",
    "18_geometry_translation_error_boxplot.png",
]

ERROR_NOISE_FIGURE_NAMES = [
    "15_box_rotation_lidar_range_noise.png",
    "16_box_translation_lidar_range_noise.png",
    "17_box_rotation_ins_attitude_noise.png",
    "18_box_translation_ins_attitude_noise.png",
    "19_line_axis_rotation_lidar_range_noise.png",
    "20_line_axis_translation_lidar_range_noise.png",
    "21_line_axis_rotation_ins_attitude_noise.png",
    "22_line_axis_translation_ins_attitude_noise.png",
    "25_box_rotation_ins_position_noise.png",
    "26_box_translation_ins_position_noise.png",
]

MOTION_ERROR_BOX_FIGURE_NAMES = [
    "27_box_rotation_motion_excitation_without_sea_state_2.png",
    "28_box_translation_motion_excitation_without_sea_state_2.png",
]

MOTION_EXCITATION_ORDER = [
    "static",
    "translation_only",
    "single_axis_rotation",
    "three_axis_rotation",
    "strong_6dof",
]

MOTION_EXCITATION_LABELS = {
    "static": "静止",
    "translation_only": "仅平移",
    "single_axis_rotation": "单轴旋转",
    "three_axis_rotation": "三轴旋转",
    "strong_6dof": "强6自由度",
}

PLOT_RC = {
    "font.family": ["Times New Roman", "SimHei"],
    "font.size": 14,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "axes.unicode_minus": False,
}

GEOMETRY_BOXPLOT_RC = {
    "font.family": ["Times New Roman", "SimHei"],
    "font.size": 18,
    "axes.titlesize": 18,
    "axes.labelsize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
    "axes.unicode_minus": False,
}

SCENE_DISPLAY_NAMES_ZH = {
    "plane_3_orthogonal": "三正交平面",
    "plane_6_room": "六平面",
    "plane_8_diverse": "八多向平面",
    "sphere_4": "四球靶",
    "sphere_8": "八球靶",
    "multi_plane_spheres": "多平面+球靶",
    "plane_6_sphere_8": "六平面+八球靶",
}

FONT_FILE_CANDIDATES = {
    "Times New Roman": (
        Path("C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/timesbd.ttf"),
    ),
    "SimHei": (
        Path("C:/Windows/Fonts/simhei.ttf"),
    ),
}


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _save_square(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _save_square_tight(fig: plt.Figure, path: Path) -> None:
    """Save with tight bounds, then pad to a square canvas for paper boxplots."""

    try:
        from PIL import Image

        buffer = BytesIO()
        fig.savefig(buffer, dpi=300, bbox_inches="tight")
        buffer.seek(0)
        image = Image.open(buffer).convert("RGBA")
        side = max(image.size)
        square = Image.new("RGBA", (side, side), (255, 255, 255, 255))
        square.alpha_composite(image, ((side - image.width) // 2, (side - image.height) // 2))
        square.convert("RGB").save(path, dpi=(300, 300))
    except Exception as exc:  # noqa: BLE001 - plotting should not fail only because padding failed.
        LOGGER.warning("Could not square-pad '%s': %s", path, exc)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def _placeholder(path: Path, title: str, message: str, figsize: tuple[float, float] = (8, 5)) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    ax.text(0.5, 0.55, title, ha="center", va="center", fontsize=16)
    ax.text(0.5, 0.43, message, ha="center", va="center", fontsize=11)
    ax.set_axis_off()
    if abs(figsize[0] - figsize[1]) < 1.0e-9:
        _save_square_tight(fig, path)
    else:
        _save(fig, path)


def check_geometry_boxplot_fonts() -> dict[str, bool]:
    """Check paper boxplot font availability and log explicit warnings."""

    for paths in FONT_FILE_CANDIDATES.values():
        for path in paths:
            if path.exists():
                try:
                    font_manager.fontManager.addfont(path)
                except RuntimeError as exc:
                    LOGGER.warning("Could not register font file '%s': %s", path, exc)
    available = {font.name for font in font_manager.fontManager.ttflist}
    result = {
        "Times New Roman": "Times New Roman" in available,
        "SimHei": "SimHei" in available,
    }
    for font_name, present in result.items():
        if not present:
            LOGGER.warning("Font '%s' is not available; Matplotlib will use fallback fonts.", font_name)
    return result


def _infer_root(input_path: Path) -> Path:
    if input_path.is_dir():
        return input_path.parent if input_path.name == "data" else input_path
    if input_path.name == "trials.csv":
        return input_path.parent.parent
    return input_path.parent


def _load_config(root: Path) -> dict:
    with (root / "config.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _summary_by_level(summary: pd.DataFrame, experiment: str) -> pd.DataFrame:
    data = summary.loc[summary["experiment"] == experiment].copy()
    if data.empty:
        return data
    data["level_numeric"] = pd.to_numeric(data["level"], errors="coerce")
    if data["level_numeric"].notna().all():
        data = data.sort_values("level_numeric")
    return data


def _trials_by_level(trials: pd.DataFrame, experiment: str) -> pd.DataFrame:
    data = trials.loc[(trials["experiment"] == experiment) & (trials["success"])].copy()
    if data.empty:
        data = trials.loc[trials["experiment"] == experiment].copy()
    if data.empty:
        return data
    data["level_numeric"] = pd.to_numeric(data["level"], errors="coerce")
    if data["level_numeric"].notna().all():
        data = data.sort_values(["level_numeric", "trial"])
    else:
        data = data.sort_values(["level", "trial"])
    return data


def _level_groups(data: pd.DataFrame) -> tuple[list[object], list[str], np.ndarray]:
    if data["level_numeric"].notna().all():
        levels = data["level_numeric"].drop_duplicates().to_list()
        labels = [f"{level:g}" for level in levels]
    else:
        levels = data["level"].drop_duplicates().to_list()
        labels = [str(level) for level in levels]
    x_values = np.arange(len(levels), dtype=float)
    return levels, labels, x_values


def _plot_noise_box(
    trials: pd.DataFrame,
    experiment: str,
    metric: str,
    output: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    color: str,
) -> None:
    data = _trials_by_level(trials, experiment)
    if data.empty:
        _placeholder(output, title, f"No {experiment} data")
        return
    levels, labels, _ = _level_groups(data)
    key = "level_numeric" if data["level_numeric"].notna().all() else "level"
    values = [data.loc[data[key] == level, metric].to_numpy(dtype=float) for level in levels]

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        box = ax.boxplot(values, tick_labels=labels, showfliers=False, patch_artist=True)
        for patch in box["boxes"]:
            patch.set(facecolor=color, edgecolor=color, alpha=0.28, linewidth=1.4)
        for element in ["whiskers", "caps", "medians"]:
            for artist in box[element]:
                artist.set(color=color, linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_box_aspect(1)
        _save_square(fig, output)


def _axis_line_values(data: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    key = "level_numeric" if data["level_numeric"].notna().all() else "level"
    levels, _, _ = _level_groups(data)
    values: dict[str, np.ndarray] = {}
    for column in columns:
        series = []
        for level in levels:
            series.append(data.loc[data[key] == level, column].abs().mean())
        values[column] = np.asarray(series, dtype=float)
    return values


def _plot_axis_lines(
    trials: pd.DataFrame,
    experiment: str,
    columns: list[str],
    axis_labels: list[str],
    output: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    color: str,
) -> None:
    data = _trials_by_level(trials, experiment)
    if data.empty:
        _placeholder(output, title, f"No {experiment} data")
        return
    _, labels, x_values = _level_groups(data)
    values = _axis_line_values(data, columns)
    markers = ["o", "s", "^"]
    linestyles = ["-", "--", ":"]

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        for idx, (column, axis_label) in enumerate(zip(columns, axis_labels, strict=True)):
            y_values = values[column]
            ax.plot(
                x_values,
                y_values,
                marker=markers[idx],
                linestyle=linestyles[idx],
                linewidth=2.0,
                markersize=5.5,
                color=color,
            )
            if len(x_values):
                offset = [9, 0, -9][idx]
                ax.annotate(
                    axis_label,
                    xy=(x_values[-1], y_values[-1]),
                    xytext=(6, offset),
                    textcoords="offset points",
                    color=color,
                    va="center",
                    fontsize=14,
                )
        ax.set_xticks(x_values, labels)
        span = x_values[-1] - x_values[0] if len(x_values) > 1 else 1.0
        ax.set_xlim(x_values[0] - 0.04 * span, x_values[-1] + 0.12 * span)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.set_box_aspect(1)
        _save_square(fig, output)


def _plot_scene_and_trajectory(config: dict, output: Path) -> None:
    scene = create_scene("multi_plane_spheres", config)
    rng = np.random.default_rng(int(config["seed"]))
    samples = sample_scene_points(scene, int(config["simulation"]["points_per_plane"]) * 4, 8, rng)
    times = np.linspace(0, float(config["simulation"]["duration_s"]), 120)
    traj = sample_trajectory("strong_6dof", times)

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(samples.points_world[:, 0], samples.points_world[:, 1], samples.points_world[:, 2], s=12, c="#4c78a8", label="targets")
    for sphere in scene.spheres:
        ax.scatter([sphere.center[0]], [sphere.center[1]], [sphere.center[2]], s=55, c="#f58518", marker="o")
    ax.plot(traj.positions_m[:, 0], traj.positions_m[:, 1], traj.positions_m[:, 2], c="#54a24b", lw=2.0, label="INS trajectory")
    every = max(1, len(traj.positions_m) // 8)
    ax.scatter(
        traj.positions_m[::every, 0],
        traj.positions_m[::every, 1],
        traj.positions_m[::every, 2],
        c="#e45756",
        s=30,
        label="LiDAR poses",
    )
    ax.set_title("Calibration Scene and Strong 6DoF Trajectory")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="best")
    _save(fig, output)


def _plot_ideal_convergence(trials: pd.DataFrame, output: Path) -> None:
    data = trials.loc[trials["experiment"] == "ideal"].copy()
    if data.empty:
        _placeholder(output, "Ideal Convergence", "No ideal experiment data")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.array([0, 1], dtype=float)
    for _, row in data.iterrows():
        ax.plot(x, [row["initial_residual_rmse_mm"], row["residual_rmse_mm"]], color="#4c78a8", alpha=0.25)
    mean_initial = data["initial_residual_rmse_mm"].mean()
    mean_final = data["residual_rmse_mm"].mean()
    ax.plot(x, [mean_initial, mean_final], color="#e45756", lw=3, marker="o", label="mean RMSE")
    ax.set_xticks(x, ["Initial", "Estimated"])
    ax.set_ylabel("Point residual RMSE (mm)")
    ax.set_title("Ideal Calibration Residual Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, output)


def _plot_errorbar(summary: pd.DataFrame, experiment: str, output: Path, title: str, xlabel: str) -> None:
    data = _summary_by_level(summary, experiment)
    if data.empty:
        _placeholder(output, title, f"No {experiment} data")
        return
    x = data["level_numeric"] if data["level_numeric"].notna().all() else np.arange(len(data))
    labels = data["level"].astype(str).tolist()
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.errorbar(
        x,
        data["rotation_error_mean_deg"],
        yerr=data["rotation_error_std_deg"],
        marker="o",
        capsize=4,
        color="#4c78a8",
        label="rotation mean +/- std",
    )
    ax1.set_ylabel("Rotation error (deg)", color="#4c78a8")
    ax1.tick_params(axis="y", labelcolor="#4c78a8")
    ax2 = ax1.twinx()
    ax2.errorbar(
        x,
        data["translation_error_mean_mm"],
        yerr=data["translation_error_std_mm"],
        marker="s",
        capsize=4,
        color="#f58518",
        label="translation mean +/- std",
    )
    ax2.set_ylabel("Translation error (mm)", color="#f58518")
    ax2.tick_params(axis="y", labelcolor="#f58518")
    ax1.set_xlabel(xlabel)
    if not data["level_numeric"].notna().all():
        ax1.set_xticks(x, labels, rotation=20, ha="right")
    ax1.set_title(title)
    ax1.grid(True, alpha=0.3)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="best")
    _save(fig, output)


def _plot_position_noise(summary: pd.DataFrame, output: Path) -> None:
    data = _summary_by_level(summary, "ins_position_noise")
    if data.empty:
        _placeholder(output, "INS Position Noise", "No INS position noise data")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    x = data["level_numeric"]
    ax.errorbar(
        x,
        data["translation_error_mean_mm"],
        yerr=data["translation_error_std_mm"],
        marker="o",
        capsize=4,
        color="#f58518",
        label="translation mean +/- std",
    )
    ax.plot(x, data["translation_error_p95_mm"], marker="s", color="#e45756", label="translation p95")
    ax.set_xlabel("INS position noise std (mm)")
    ax.set_ylabel("Translation error (mm)")
    ax.set_title("INS Position Noise vs Lever-arm Error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    _save(fig, output)


def _plot_motion_box(trials: pd.DataFrame, output: Path) -> None:
    data = trials.loc[trials["experiment"] == "motion_excitation"].copy()
    if data.empty:
        _placeholder(output, "Motion Excitation", "No motion experiment data")
        return
    order = ["static", "translation_only", "single_axis_rotation", "three_axis_rotation", "strong_6dof", "sea_state_2"]
    values = [data.loc[data["level"] == level, "translation_error_mm"].to_numpy() for level in order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(values, tick_labels=order, showfliers=False)
    ax.set_yscale("log")
    ax.set_ylabel("Translation error (mm, log scale)")
    ax.set_title("Motion Excitation Comparison")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.3)
    _save(fig, output)


def _motion_excitation_metric_values(trials: pd.DataFrame, metric: str) -> tuple[list[str], list[np.ndarray]]:
    data = trials.loc[(trials["experiment"] == "motion_excitation") & (trials["success"])].copy()
    if data.empty:
        data = trials.loc[trials["experiment"] == "motion_excitation"].copy()
    data = data.loc[data["level"] != "sea_state_2"].copy()
    if data.empty:
        return [], []

    known_levels = [level for level in MOTION_EXCITATION_ORDER if level in set(data["level"])]
    extra_levels = sorted(set(data["level"]) - set(known_levels) - {"sea_state_2"})
    levels = known_levels + extra_levels
    labels = [MOTION_EXCITATION_LABELS.get(level, str(level)) for level in levels]
    values = [data.loc[data["level"] == level, metric].to_numpy(dtype=float) for level in levels]
    return labels, values


def _plot_motion_error_box(
    trials: pd.DataFrame,
    metric: str,
    output: Path,
    title: str,
    ylabel: str,
    color: str,
) -> None:
    labels, values = _motion_excitation_metric_values(trials, metric)
    if not values:
        _placeholder(output, title, "No motion experiment data after excluding sea_state_2")
        return

    with plt.rc_context(PLOT_RC):
        fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
        box = ax.boxplot(values, tick_labels=labels, showfliers=False, patch_artist=True, widths=0.55)
        for patch in box["boxes"]:
            patch.set(facecolor=color, edgecolor=color, alpha=0.28, linewidth=1.4)
        for element in ["whiskers", "caps", "medians"]:
            for artist in box[element]:
                artist.set(color=color, linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel("运动方式")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_box_aspect(1)
        _save_square(fig, output)


def _plot_observability(summary: pd.DataFrame, output: Path) -> None:
    data = pd.concat(
        [
            summary.loc[summary["experiment"] == "motion_excitation"].assign(group="motion"),
            summary.loc[summary["experiment"] == "scene_geometry"].assign(group="scene"),
        ],
        ignore_index=True,
    )
    if data.empty:
        _placeholder(output, "Observability", "No motion or scene data")
        return
    labels = (data["group"] + ":" + data["level"].astype(str)).tolist()
    x = np.arange(len(data))
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.bar(x - 0.18, data["condition_number_median"], width=0.36, color="#4c78a8", label="condition number")
    ax1.set_yscale("log")
    ax1.set_ylabel("Condition number (log)")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, data["min_singular_value_median"], width=0.36, color="#54a24b", label="min singular value")
    ax2.set_yscale("log")
    ax2.set_ylabel("Min singular value (log)")
    ax1.set_xticks(x, labels, rotation=35, ha="right")
    ax1.set_title("Observability Comparison")
    ax1.grid(True, axis="y", alpha=0.3)
    lines = ax1.patches[:1] + ax2.patches[:1]
    ax1.legend(lines, ["condition number", "min singular value"], loc="best")
    _save(fig, output)


def _plot_time_offset(summary: pd.DataFrame, output: Path) -> None:
    data = _summary_by_level(summary, "time_offset")
    if data.empty:
        _placeholder(output, "Time Offset Coupling", "No time offset data")
        return
    x = data["level_numeric"]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(x, data["rotation_error_mean_deg"], marker="o", color="#4c78a8", label="rotation mean")
    ax1.fill_between(x, data["rotation_error_median_deg"], data["rotation_error_p95_deg"], color="#4c78a8", alpha=0.16)
    ax1.set_ylabel("Rotation error (deg)", color="#4c78a8")
    ax1.tick_params(axis="y", labelcolor="#4c78a8")
    ax2 = ax1.twinx()
    ax2.plot(x, data["translation_error_mean_mm"], marker="s", color="#f58518", label="translation mean")
    ax2.set_ylabel("Translation error (mm)", color="#f58518")
    ax2.tick_params(axis="y", labelcolor="#f58518")
    ax1.axvline(0.0, color="black", lw=1, alpha=0.5)
    ax1.set_xlabel("Time offset (ms)")
    ax1.set_title("Time Offset Coupling into Spatial Extrinsic")
    ax1.grid(True, alpha=0.3)
    _save(fig, output)


def _plot_correlation(trials: pd.DataFrame, output: Path) -> None:
    data = trials.loc[(trials["success"]) & (trials["experiment"] == "lidar_range_noise")].copy()
    if data.empty:
        data = trials.loc[trials["success"]].copy()
    if data.empty:
        _placeholder(output, "Parameter Correlation", "No successful trial data")
        return
    row = data.iloc[0]
    matrix = np.asarray(json.loads(row["correlation_matrix"]), dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = ["rx", "ry", "rz", "tx", "ty", "tz"]
    ax.set_xticks(np.arange(6), labels)
    ax.set_yticks(np.arange(6), labels)
    ax.set_title("Six-Parameter Correlation Matrix")
    fig.colorbar(im, ax=ax, label="correlation")
    _save(fig, output)


def _plot_pointcloud(trials: pd.DataFrame, config: dict, output: Path) -> None:
    candidates = trials.loc[(trials["success"]) & (trials["scene"] == "multi_plane_spheres")].copy()
    if candidates.empty:
        candidates = trials.copy()
    if candidates.empty:
        _placeholder(output, "Pointcloud Before/After", "No trial data")
        return
    row = candidates.iloc[0]
    noise = NoiseConfig.from_mapping({key: row[key] for key in NoiseConfig.__dataclass_fields__ if key in row})
    sim = run_simulation(config, str(row["scene"]), str(row["trajectory"]), noise, int(row["seed"]))
    x_initial = np.array(
        [
            row["initial_rotvec_x"],
            row["initial_rotvec_y"],
            row["initial_rotvec_z"],
            row["initial_tx_m"],
            row["initial_ty_m"],
            row["initial_tz_m"],
        ],
        dtype=float,
    )
    x_final = np.array(
        [
            row["estimated_rotvec_x"],
            row["estimated_rotvec_y"],
            row["estimated_rotvec_z"],
            row["estimated_tx_m"],
            row["estimated_ty_m"],
            row["estimated_tz_m"],
        ],
        dtype=float,
    )
    before = transform_observations_world(x_initial, sim)
    after = transform_observations_world(x_final, sim)
    target = sim.source_points_world_m

    fig = plt.figure(figsize=(8, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(target[:, 0], target[:, 1], target[:, 2], s=8, c="#bab0ac", label="target surfaces")
    ax.scatter(before[:, 0], before[:, 1], before[:, 2], s=7, c="#e45756", alpha=0.55, label="initial extrinsic")
    ax.scatter(after[:, 0], after[:, 1], after[:, 2], s=7, c="#4c78a8", alpha=0.55, label="estimated extrinsic")
    ax.set_title("Pointcloud Alignment Before and After Calibration")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="best")
    _save(fig, output)


def _ordered_summary(summary: pd.DataFrame, experiment: str, order: tuple[str, ...]) -> pd.DataFrame:
    data = summary.loc[summary["experiment"] == experiment].copy()
    if data.empty:
        return data
    data["level"] = data["level"].astype(str)
    rank = {level: index for index, level in enumerate(order)}
    data["order"] = data["level"].map(rank)
    return data.loc[data["order"].notna()].sort_values("order")


def _ordered_trials(trials: pd.DataFrame, experiment: str, order: tuple[str, ...]) -> pd.DataFrame:
    data = trials.loc[trials["experiment"] == experiment].copy()
    if data.empty:
        return data
    data["level"] = data["level"].astype(str)
    rank = {level: index for index, level in enumerate(order)}
    data["order"] = data["level"].map(rank)
    return data.loc[data["order"].notna()].sort_values(["order", "trial"])


def _clip_positive(values: pd.Series | np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return np.maximum(arr, eps)


def _plot_plane_geometry_accuracy(summary: pd.DataFrame, output: Path) -> None:
    data = _ordered_summary(summary, "plane_geometry", PLANE_GEOMETRY_SCENES)
    title = "Plane Geometry Accuracy"
    if data.empty:
        _placeholder(output, title, "No plane_geometry data")
        return

    labels = [
        f"{row.level}\nP{int(row.plane_count)}/N{int(row.unique_plane_normal_count)}"
        for row in data.itertuples()
    ]
    x = np.arange(len(data), dtype=float)
    with plt.rc_context(PLOT_RC):
        fig, ax1 = plt.subplots(figsize=(10, 5.8), constrained_layout=True)
        ax1.errorbar(
            x,
            data["rotation_error_mean_deg"],
            yerr=data["rotation_error_std_deg"],
            marker="o",
            capsize=4,
            color="#4c78a8",
            label="rotation mean +/- std",
        )
        ax1.plot(x, data["rotation_error_p95_deg"], "--", color="#4c78a8", alpha=0.65, label="rotation p95")
        ax1.set_ylabel("Rotation error (deg)", color="#4c78a8")
        ax1.tick_params(axis="y", labelcolor="#4c78a8")
        ax2 = ax1.twinx()
        ax2.errorbar(
            x,
            data["translation_error_mean_mm"],
            yerr=data["translation_error_std_mm"],
            marker="s",
            capsize=4,
            color="#f58518",
            label="translation mean +/- std",
        )
        ax2.plot(x, data["translation_error_p95_mm"], "--", color="#f58518", alpha=0.65, label="translation p95")
        ax2.set_ylabel("Translation error (mm)", color="#f58518")
        ax2.tick_params(axis="y", labelcolor="#f58518")
        ax1.set_xticks(x, labels, rotation=25, ha="right")
        ax1.set_xlabel("Scene (P=plane count, N=unique normal directions)")
        ax1.set_title(title)
        ax1.grid(True, alpha=0.3)
        handles, names = [], []
        for ax in (ax1, ax2):
            h, n = ax.get_legend_handles_labels()
            handles.extend(h)
            names.extend(n)
        ax1.legend(handles, names, loc="best")
        _save(fig, output)


def _plot_sphere_geometry_accuracy(summary: pd.DataFrame, output: Path) -> None:
    data = _ordered_summary(summary, "sphere_geometry", SPHERE_GEOMETRY_SCENES)
    title = "Sphere Target Accuracy"
    if data.empty:
        _placeholder(output, title, "No sphere_geometry data")
        return

    x = data["sphere_count"].astype(float).to_numpy()
    with plt.rc_context(PLOT_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, constrained_layout=True)
        ax1.plot(x, _clip_positive(data["rotation_error_mean_deg"]), marker="o", color="#4c78a8", label="rotation mean")
        ax1.plot(x, _clip_positive(data["rotation_error_p95_deg"]), "--", color="#4c78a8", alpha=0.65, label="rotation p95")
        ax1_t = ax1.twinx()
        ax1_t.plot(x, _clip_positive(data["translation_error_mean_mm"]), marker="s", color="#f58518", label="translation mean")
        ax1_t.plot(x, _clip_positive(data["translation_error_p95_mm"]), "--", color="#f58518", alpha=0.65, label="translation p95")
        ax1.set_yscale("log")
        ax1_t.set_yscale("log")
        ax1.set_ylabel("Rotation error (deg, log)")
        ax1_t.set_ylabel("Translation error (mm, log)")
        handles, names = [], []
        for ax in (ax1, ax1_t):
            h, n = ax.get_legend_handles_labels()
            handles.extend(h)
            names.extend(n)
        ax1.legend(handles, names, loc="best")
        ax1.grid(True, alpha=0.3)
        ax1.set_title(title)

        ax2.plot(x, data["success_rate"] * 100.0, marker="o", color="#54a24b", label="combined success rate")
        ax2.plot(x, data["degenerate_rate"] * 100.0, marker="s", color="#e45756", label="degenerate rate")
        ax2.set_ylabel("Rate (%)")
        ax2.set_xlabel("Sphere target count")
        ax2.set_xticks(x, [f"{int(value)}" for value in x])
        ax2.set_ylim(-4, 104)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best")
        _save(fig, output)


def _geometry_summary_data(summary: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for experiment, order in [
        ("plane_geometry", PLANE_GEOMETRY_SCENES),
        ("sphere_geometry", SPHERE_GEOMETRY_SCENES),
        ("geometry_family", GEOMETRY_FAMILY_SCENES),
    ]:
        data = _ordered_summary(summary, experiment, order)
        if not data.empty:
            frames.append(data.assign(source_experiment=experiment))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _plot_geometry_observability(summary: pd.DataFrame, output: Path) -> None:
    data = _geometry_summary_data(summary)
    title = "Geometry Observability"
    if data.empty:
        _placeholder(output, title, "No geometry experiment data")
        return
    labels = [f"{row.source_experiment.replace('_geometry', '')}:{row.level}" for row in data.itertuples()]
    x = np.arange(len(data), dtype=float)

    with plt.rc_context(PLOT_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(9, len(data) * 0.55), 7.2), sharex=True, constrained_layout=True)
        ax1.bar(x - 0.18, _clip_positive(data["condition_number_median"]), width=0.36, color="#4c78a8", label="condition median")
        ax1_t = ax1.twinx()
        ax1_t.bar(x + 0.18, _clip_positive(data["min_singular_value_median"]), width=0.36, color="#54a24b", label="min singular median")
        ax1.set_yscale("log")
        ax1_t.set_yscale("log")
        ax1.set_ylabel("Condition number (log)")
        ax1_t.set_ylabel("Min singular value (log)")
        ax1.set_title(title)
        ax1.grid(True, axis="y", alpha=0.3)
        ax1.legend([ax1.patches[0], ax1_t.patches[0]], ["condition median", "min singular median"], loc="best")

        ax2.plot(x, data["degenerate_rate"] * 100.0, marker="s", color="#e45756", label="degenerate rate")
        ax2.plot(x, data["full_rank_rate"] * 100.0, marker="o", color="#72b7b2", label="full-rank rate")
        ax2.set_ylim(-4, 104)
        ax2.set_ylabel("Rate (%)")
        ax2.set_xticks(x, labels, rotation=35, ha="right")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best")
        _save(fig, output)


def _geometry_family_name(scene: str) -> str:
    if scene.startswith("plane_"):
        return "planes"
    if scene.startswith("sphere_"):
        return "spheres"
    return "mixed"


def _plot_geometry_family_comparison(trials: pd.DataFrame, output: Path) -> None:
    data = _ordered_trials(trials, "geometry_family", GEOMETRY_FAMILY_SCENES)
    title = "Geometry Family Comparison"
    if data.empty:
        _placeholder(output, title, "No geometry_family data")
        return
    labels = [f"{level}\n{_geometry_family_name(level)}" for level in GEOMETRY_FAMILY_SCENES if level in set(data["level"])]
    levels = [level for level in GEOMETRY_FAMILY_SCENES if level in set(data["level"])]
    rot_values = [_clip_positive(data.loc[data["level"] == level, "rotation_error_deg"]) for level in levels]
    trans_values = [_clip_positive(data.loc[data["level"] == level, "translation_error_mm"]) for level in levels]

    with plt.rc_context(PLOT_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
        for ax, values, ylabel, color in [
            (ax1, rot_values, "Rotation error (deg, log)", "#4c78a8"),
            (ax2, trans_values, "Translation error (mm, log)", "#f58518"),
        ]:
            box = ax.boxplot(values, tick_labels=labels, showfliers=False, patch_artist=True)
            for patch in box["boxes"]:
                patch.set(facecolor=color, edgecolor=color, alpha=0.25)
            for element in ["whiskers", "caps", "medians"]:
                for artist in box[element]:
                    artist.set(color=color, linewidth=1.2)
            ax.set_yscale("log")
            ax.set_ylabel(ylabel)
            ax.grid(True, axis="y", alpha=0.3)
        ax1.set_title(title)
        ax2.tick_params(axis="x", rotation=28)
        _save(fig, output)


def _set_scene_axes(ax, config: dict) -> None:
    sim = config["simulation"]
    length = float(sim["scene_length_m"])
    width = float(sim["scene_width_m"])
    height = float(sim["scene_height_m"])
    ax.set_xlim(0.0, length)
    ax.set_ylim(-0.5 * width, 0.5 * width)
    ax.set_zlim(0.0, height)
    ax.set_box_aspect((length, width, height))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")


def _draw_scene(ax, scene) -> None:
    for plane in scene.planes:
        u0, u1 = plane.u_limits
        v0, v1 = plane.v_limits
        corners = np.asarray(
            [
                plane.point + u0 * plane.u_axis + v0 * plane.v_axis,
                plane.point + u1 * plane.u_axis + v0 * plane.v_axis,
                plane.point + u1 * plane.u_axis + v1 * plane.v_axis,
                plane.point + u0 * plane.u_axis + v1 * plane.v_axis,
            ]
        )
        poly = Poly3DCollection([corners], facecolor="#4c78a8", edgecolor="#2f4b7c", alpha=0.18, linewidth=0.8)
        ax.add_collection3d(poly)
    for sphere in scene.spheres:
        ax.scatter([sphere.center[0]], [sphere.center[1]], [sphere.center[2]], s=35, c="#f58518", marker="o")
        u = np.linspace(0.0, 2.0 * np.pi, 12)
        v = np.linspace(0.0, np.pi, 7)
        xs = sphere.center[0] + sphere.radius * np.outer(np.cos(u), np.sin(v))
        ys = sphere.center[1] + sphere.radius * np.outer(np.sin(u), np.sin(v))
        zs = sphere.center[2] + sphere.radius * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(xs, ys, zs, color="#f58518", alpha=0.38, linewidth=0.4)


def _plot_geometry_scene_layouts(config: dict, output: Path) -> None:
    scenes = (
        "plane_3_orthogonal",
        "plane_6_room",
        "plane_8_diverse",
        "sphere_4",
        "sphere_8",
        "plane_6_sphere_8",
    )
    with plt.rc_context(PLOT_RC):
        fig = plt.figure(figsize=(12, 7.5), constrained_layout=True)
        for index, scene_name in enumerate(scenes, start=1):
            ax = fig.add_subplot(2, 3, index, projection="3d")
            scene = create_scene(scene_name, config)
            _draw_scene(ax, scene)
            _set_scene_axes(ax, config)
            ax.set_title(scene_name)
        _save(fig, output)


def _plot_geometry_component_errors(summary: pd.DataFrame, output: Path) -> None:
    data = _ordered_summary(summary, "geometry_family", GEOMETRY_FAMILY_SCENES)
    title = "Geometry Component Errors"
    if data.empty:
        data = _geometry_summary_data(summary)
    if data.empty:
        _placeholder(output, title, "No geometry experiment data")
        return

    labels = data["level"].astype(str).tolist()
    rot_cols = ["roll_error_deg_mean", "pitch_error_deg_mean", "yaw_error_deg_mean"]
    trans_cols = ["tx_error_mm_mean", "ty_error_mm_mean", "tz_error_mm_mean"]
    rot = data[rot_cols].to_numpy(dtype=float).T
    trans = data[trans_cols].to_numpy(dtype=float).T

    with plt.rc_context(PLOT_RC):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(9, len(labels) * 0.65), 6.8), constrained_layout=True)
        im1 = ax1.imshow(rot, aspect="auto", cmap="Blues")
        ax1.set_yticks(np.arange(3), ["roll", "pitch", "yaw"])
        ax1.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
        ax1.set_title("Mean absolute rotation component error (deg)")
        fig.colorbar(im1, ax=ax1, fraction=0.025, pad=0.01)
        im2 = ax2.imshow(trans, aspect="auto", cmap="Oranges")
        ax2.set_yticks(np.arange(3), ["tx", "ty", "tz"])
        ax2.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
        ax2.set_title("Mean absolute translation component error (mm)")
        fig.colorbar(im2, ax=ax2, fraction=0.025, pad=0.01)
        _save(fig, output)


def _geometry_family_levels(config: dict | None = None) -> tuple[str, ...]:
    if config is None:
        return GEOMETRY_FAMILY_SCENES
    levels = config.get("experiments", {}).get("geometry_family", {}).get("levels")
    if not levels:
        return GEOMETRY_FAMILY_SCENES
    return tuple(str(level) for level in levels)


def _geometry_error_boxplot_data(
    trials: pd.DataFrame,
    metric: str,
    levels: tuple[str, ...],
) -> tuple[list[str], list[str], list[np.ndarray]]:
    """Return finite per-trial geometry-family errors without filtering failed trials."""

    data = trials.loc[trials["experiment"] == "geometry_family"].copy()
    if data.empty:
        return [], [], []

    plotted_levels: list[str] = []
    labels: list[str] = []
    values: list[np.ndarray] = []
    for level in levels:
        group = data.loc[data["level"].astype(str) == level]
        if group.empty:
            LOGGER.warning("No geometry_family trial data found for scene '%s'; skipping it.", level)
            continue
        series = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
        finite = series[np.isfinite(series)]
        if len(finite) == 0:
            LOGGER.warning("No finite '%s' data found for scene '%s'; skipping it.", metric, level)
            continue
        plotted_levels.append(level)
        labels.append(SCENE_DISPLAY_NAMES_ZH.get(level, level))
        values.append(finite)
    return plotted_levels, labels, values


def _plot_geometry_error_boxplot(
    trials: pd.DataFrame,
    output: Path,
    metric: str,
    title: str,
    ylabel: str,
    box_color: str,
    levels: tuple[str, ...] = GEOMETRY_FAMILY_SCENES,
) -> None:
    _, labels, values = _geometry_error_boxplot_data(trials, metric, levels)
    if not values:
        with plt.rc_context(GEOMETRY_BOXPLOT_RC):
            check_geometry_boxplot_fonts()
            _placeholder(output, title, "Missing geometry_family data", figsize=(8, 8))
        return

    with plt.rc_context(GEOMETRY_BOXPLOT_RC):
        check_geometry_boxplot_fonts()
        fig, ax = plt.subplots(figsize=(8, 8))
        boxplot = ax.boxplot(
            values,
            tick_labels=labels,
            patch_artist=True,
            widths=0.55,
            showfliers=True,
            medianprops={
                "color": "black",
                "linewidth": 2.0,
            },
            whiskerprops={
                "color": box_color,
                "linewidth": 1.5,
            },
            capprops={
                "color": box_color,
                "linewidth": 1.5,
            },
            flierprops={
                "marker": "o",
                "markersize": 4,
                "markerfacecolor": box_color,
                "markeredgecolor": box_color,
                "alpha": 0.55,
            },
        )
        for patch in boxplot["boxes"]:
            patch.set_facecolor(box_color)
            patch.set_edgecolor(box_color)
            patch.set_alpha(0.65)
            patch.set_linewidth(1.5)
        ax.set_title(title)
        ax.set_xlabel("标定场景")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, axis="y", alpha=0.3)
        ax.grid(False, axis="x")
        ax.tick_params(axis="x", rotation=35)
        for label in ax.get_xticklabels():
            label.set_ha("right")
        fig.tight_layout()
        _save_square_tight(fig, output)


def _plot_geometry_rotation_error_boxplot(trials: pd.DataFrame, output: Path, levels: tuple[str, ...]) -> None:
    _plot_geometry_error_boxplot(
        trials,
        output,
        metric="rotation_error_deg",
        title="不同标定场景的旋转误差分布",
        ylabel="旋转误差（°）",
        box_color="#4C78A8",
        levels=levels,
    )


def _plot_geometry_translation_error_boxplot(trials: pd.DataFrame, output: Path, levels: tuple[str, ...]) -> None:
    _plot_geometry_error_boxplot(
        trials,
        output,
        metric="translation_error_mm",
        title="不同标定场景的平移误差分布",
        ylabel="平移误差（mm）",
        box_color="#F58518",
        levels=levels,
    )


def generate_all_plots(input_path: str | Path) -> list[Path]:
    """Generate all required PNG figures from a trial CSV or output directory."""

    input_path = Path(input_path)
    root = _infer_root(input_path)
    trials_path = root / "data" / "trials.csv"
    summary_path = root / "data" / "summary.csv"
    trials = pd.read_csv(trials_path)
    summary = pd.read_csv(summary_path)
    config = _load_config(root)
    geometry_family_levels = _geometry_family_levels(config)
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs = [fig_dir / name for name in FIGURE_NAMES]
    _plot_scene_and_trajectory(config, outputs[0])
    _plot_ideal_convergence(trials, outputs[1])
    _plot_errorbar(summary, "lidar_range_noise", outputs[2], "LiDAR Range Noise Sweep", "LiDAR range noise std (mm)")
    _plot_errorbar(summary, "ins_attitude_noise", outputs[3], "INS Attitude Noise Sweep", "INS attitude noise std (deg)")
    _plot_position_noise(summary, outputs[4])
    _plot_motion_box(trials, outputs[5])
    _plot_observability(summary, outputs[6])
    _plot_time_offset(summary, outputs[7])
    _plot_correlation(trials, outputs[8])
    _plot_pointcloud(trials, config, outputs[9])
    _plot_plane_geometry_accuracy(summary, outputs[10])
    _plot_sphere_geometry_accuracy(summary, outputs[11])
    _plot_geometry_observability(summary, outputs[12])
    _plot_geometry_family_comparison(trials, outputs[13])
    _plot_geometry_scene_layouts(config, outputs[14])
    _plot_geometry_component_errors(summary, outputs[15])
    _plot_geometry_rotation_error_boxplot(trials, outputs[16], geometry_family_levels)
    _plot_geometry_translation_error_boxplot(trials, outputs[17], geometry_family_levels)
    return outputs


def generate_error_noise_plots(input_path: str | Path) -> list[Path]:
    """Generate square box and per-axis line plots for the requested noise sweeps."""

    input_path = Path(input_path)
    root = _infer_root(input_path)
    trials = pd.read_csv(root / "data" / "trials.csv")
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs = [fig_dir / name for name in ERROR_NOISE_FIGURE_NAMES]
    rotation_color = "#4c78a8"
    translation_color = "#f58518"

    _plot_noise_box(
        trials,
        "lidar_range_noise",
        "rotation_error_deg",
        outputs[0],
        "旋转误差-LiDAR测距噪声箱线图",
        "LiDAR测距噪声标准差 (mm)",
        "旋转误差 (deg)",
        rotation_color,
    )
    _plot_noise_box(
        trials,
        "lidar_range_noise",
        "translation_error_mm",
        outputs[1],
        "平移误差-LiDAR测距噪声箱线图",
        "LiDAR测距噪声标准差 (mm)",
        "平移误差 (mm)",
        translation_color,
    )
    _plot_noise_box(
        trials,
        "ins_attitude_noise",
        "rotation_error_deg",
        outputs[2],
        "旋转误差-INS姿态噪声箱线图",
        "INS姿态噪声标准差 (deg)",
        "旋转误差 (deg)",
        rotation_color,
    )
    _plot_noise_box(
        trials,
        "ins_attitude_noise",
        "translation_error_mm",
        outputs[3],
        "平移误差-INS姿态噪声箱线图",
        "INS姿态噪声标准差 (deg)",
        "平移误差 (mm)",
        translation_color,
    )
    _plot_noise_box(
        trials,
        "ins_position_noise",
        "rotation_error_deg",
        outputs[8],
        "旋转误差-INS位置噪声箱线图",
        "INS位置噪声标准差 (mm)",
        "旋转误差 (deg)",
        rotation_color,
    )
    _plot_noise_box(
        trials,
        "ins_position_noise",
        "translation_error_mm",
        outputs[9],
        "平移误差-INS位置噪声箱线图",
        "INS位置噪声标准差 (mm)",
        "平移误差 (mm)",
        translation_color,
    )
    _plot_axis_lines(
        trials,
        "lidar_range_noise",
        ["roll_error_deg", "pitch_error_deg", "yaw_error_deg"],
        ["X轴", "Y轴", "Z轴"],
        outputs[4],
        "三轴旋转误差-LiDAR测距噪声折线图",
        "LiDAR测距噪声标准差 (mm)",
        "三轴旋转绝对误差均值 (deg)",
        rotation_color,
    )
    _plot_axis_lines(
        trials,
        "lidar_range_noise",
        ["tx_error_mm", "ty_error_mm", "tz_error_mm"],
        ["X轴", "Y轴", "Z轴"],
        outputs[5],
        "三轴平移误差-LiDAR测距噪声折线图",
        "LiDAR测距噪声标准差 (mm)",
        "三轴平移绝对误差均值 (mm)",
        translation_color,
    )
    _plot_axis_lines(
        trials,
        "ins_attitude_noise",
        ["roll_error_deg", "pitch_error_deg", "yaw_error_deg"],
        ["X轴", "Y轴", "Z轴"],
        outputs[6],
        "三轴旋转误差-INS姿态噪声折线图",
        "INS姿态噪声标准差 (deg)",
        "三轴旋转绝对误差均值 (deg)",
        rotation_color,
    )
    _plot_axis_lines(
        trials,
        "ins_attitude_noise",
        ["tx_error_mm", "ty_error_mm", "tz_error_mm"],
        ["X轴", "Y轴", "Z轴"],
        outputs[7],
        "三轴平移误差-INS姿态噪声折线图",
        "INS姿态噪声标准差 (deg)",
        "三轴平移绝对误差均值 (mm)",
        translation_color,
    )
    return outputs


def generate_motion_error_box_plots(input_path: str | Path) -> list[Path]:
    """Generate square motion-excitation error box plots without sea_state_2."""

    input_path = Path(input_path)
    root = _infer_root(input_path)
    trials = pd.read_csv(root / "data" / "trials.csv")
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs = [fig_dir / name for name in MOTION_ERROR_BOX_FIGURE_NAMES]
    _plot_motion_error_box(
        trials,
        "rotation_error_deg",
        outputs[0],
        "不同运动方式旋转误差箱线图",
        "旋转误差 (deg)",
        "#4c78a8",
    )
    _plot_motion_error_box(
        trials,
        "translation_error_mm",
        outputs[1],
        "不同运动方式平移误差箱线图",
        "平移误差 (mm)",
        "#f58518",
    )
    return outputs
