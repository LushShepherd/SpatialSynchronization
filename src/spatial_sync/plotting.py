"""Plot generation for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager


FIGURE_NAMES = (
    "01_total_rotation_error.png",
    "02_total_translation_error.png",
    "03_rotation_components.png",
    "04_translation_components.png",
    "05_rotation_error_boxplot.png",
    "06_translation_error_boxplot.png",
    "07_valid_point_count.png",
    "08_target_coverage.png",
    "09_failure_rate.png",
    "10_scaled_condition_number.png",
    "11_min_singular_value.png",
    "12_predicted_uncertainty_vs_error.png",
    "13_scene_rotation_error_boxplot.png",
    "14_scene_translation_error_boxplot.png",
)


def check_required_fonts() -> dict[str, bool]:
    """Return required-font availability for provenance/reporting."""

    available = {font.name for font in font_manager.fontManager.ttflist}
    return {"SimHei": "SimHei" in available, "Times New Roman": "Times New Roman" in available}


def generate_all_plots(run_dir: Path) -> list[Path]:
    trials = pd.read_csv(run_dir / "trials.csv")
    summaries = pd.read_csv(run_dir / "summaries.csv")
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    _configure_style()
    paths = [figures / name for name in FIGURE_NAMES]
    _line(summaries, "rotation_error_deg_median", "Rotation error (deg)", paths[0], "tab:blue")
    _line(summaries, "translation_error_mm_median", "Translation error (mm)", paths[1], "tab:orange")
    _multi_line(summaries, ["roll_error_deg_median", "pitch_error_deg_median", "yaw_error_deg_median"], "Rotation component error (deg)", paths[2])
    _multi_line(summaries, ["tx_error_mm_median", "ty_error_mm_median", "tz_error_mm_median"], "Translation component error (mm)", paths[3])
    _box(trials, "rotation_error_deg", "Rotation error (deg)", paths[4], "tab:blue")
    _box(trials, "translation_error_mm", "Translation error (mm)", paths[5], "tab:orange")
    _line(summaries, "retained_point_count_median", "Retained valid points", paths[6], "tab:green")
    _line(summaries, "target_coverage_median", "Target coverage", paths[7], "tab:purple")
    _line(summaries, "failure_rate", "Failure rate", paths[8], "tab:red")
    _line(summaries, "scaled_condition_number_median", "Scaled condition number", paths[9], "tab:gray", log_y=True)
    _line(summaries, "scaled_min_singular_value_median", "Scaled minimum singular value", paths[10], "tab:brown")
    _scatter(trials, paths[11])
    _scene_box(trials, "rotation_error_deg", "Scene rotation error (deg)", paths[12], "tab:blue")
    _scene_box(trials, "translation_error_mm", "Scene translation error (mm)", paths[13], "tab:orange")
    return paths


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "SimHei", "DejaVu Sans"],
            "font.size": 18,
            "axes.titlesize": 18,
            "axes.labelsize": 18,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 18,
        }
    )


def _labels(df: pd.DataFrame) -> list[str]:
    return [str(value) for value in df["level"].tolist()]


def _line(summary: pd.DataFrame, column: str, ylabel: str, output: Path, color: str, log_y: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    if column in summary:
        ax.plot(_labels(summary), summary[column].astype(float), marker="o", color=color)
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
    ax.set_xlabel("Factor level")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    if log_y:
        ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _multi_line(summary: pd.DataFrame, columns: list[str], ylabel: str, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for column in columns:
        if column in summary:
            ax.plot(_labels(summary), summary[column].abs().astype(float), marker="o", label=column.replace("_median", ""))
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
    ax.set_xlabel("Factor level")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _box(trials: pd.DataFrame, metric: str, ylabel: str, output: Path, color: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    levels = list(dict.fromkeys(trials["level"].astype(str)))
    values = [trials.loc[trials["level"].astype(str) == level, metric].astype(float).to_numpy() for level in levels]
    if values:
        _colored_boxplot(ax, values, levels, color)
    ax.set_xlabel("Factor level")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _scatter(trials: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=150)
    x = 1.0 / np.maximum(trials["scaled_min_singular_value"].astype(float).to_numpy(), 1.0e-12)
    y = trials["rotation_error_deg"].astype(float).to_numpy()
    ax.scatter(x, y, c="tab:blue", s=20)
    ax.set_xscale("log")
    ax.set_xlabel("Predicted uncertainty proxy")
    ax.set_ylabel("Rotation error (deg)")
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _scene_box(trials: pd.DataFrame, metric: str, ylabel: str, output: Path, color: str) -> None:
    candidates = trials.loc[trials["experiment"].astype(str).str.contains("scene|target|plane|sphere", case=False, regex=True)]
    data = candidates if not candidates.empty else trials
    levels = list(dict.fromkeys(data["level"].astype(str)))
    values = [data.loc[data["level"].astype(str) == level, metric].astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy() for level in levels]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    _colored_boxplot(ax, values, levels, color)
    ax.set_xlabel("Scene")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _colored_boxplot(ax, values: list[np.ndarray], labels: list[str], color: str) -> None:
    box = ax.boxplot(values, tick_labels=labels, patch_artist=True, showfliers=True)
    for key in ["boxes", "whiskers", "caps", "medians", "fliers"]:
        for artist in box[key]:
            if key == "boxes":
                artist.set(facecolor=color, edgecolor=color, alpha=0.28)
            elif key == "fliers":
                artist.set(markerfacecolor=color, markeredgecolor=color, alpha=0.5)
            else:
                artist.set(color=color)
